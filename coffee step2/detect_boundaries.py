#!/usr/bin/env python3
"""Detect Top v2 distributor friction boundaries from LeRobot signals only.

Outputs one JSON record per episode. It never edits annotations or dataset files.
The open boundary starts six consecutive commands < 3 following a sample
in the previous two seconds with command > 86 and original gripper state < 50.
Regrasp requires a sustained closing ramp confirmed by command > 86 and
original gripper state < 60.
"""
from __future__ import annotations

import argparse
import av
import h5py
import hashlib
import io
import json
from pathlib import Path
import re
import random

import numpy as np


COMMAND_KEY = "cartesian_so3_dict.cartesian_pose_command"
ORIGINAL_KEY = "cartesian_so3_dict.cartesian_pose_original_state"
GRIPPER_NAME = "right_gripper_action_0"
MAX_REGRASP_ADVANCE_FRAMES = 40


def find_runs(mask: np.ndarray, minimum: int) -> list[tuple[int, int]]:
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return [(int(a), int(b)) for a, b in zip(starts, ends) if b - a >= minimum]


def detect(command: np.ndarray, original: np.ndarray, fps: float,
           open_threshold: float = 6.0, close_threshold: float = 86.0,
           min_open_sec: float | None = None, min_ramp_sec: float = 0.10,
           min_ramp_rise: float = 10.0,
           max_gap_sec: float = 8.0, state_closed_threshold: float = 60.0) -> dict:
    command = np.asarray(command, dtype=float).reshape(-1)
    original = np.asarray(original, dtype=float).reshape(-1)
    if len(command) != len(original):
        raise ValueError("command and state signals must have equal lengths")
    n = len(command)
    min_open = 6 if min_open_sec is None else max(2, int(round(min_open_sec * fps)))
    min_ramp = max(2, int(round(min_ramp_sec * fps)))
    min_state_closed = max(1, int(round(0.10 * fps)))
    prior_grasp = (command > close_threshold) & (original < 50.0)
    opens = [
        (start, end) for start, end in find_runs(command < open_threshold, min_open)
        if start > 0 and prior_grasp[max(0, start - int(2 * fps)):start].any()
    ]
    # Seed from the signal so CLI, HDF5 and joint review agree across runs.
    seed = hashlib.sha256(command.astype("<f8", copy=False).tobytes()).digest()
    rng = random.Random(seed)
    events = []
    for oi, (oa, ob) in enumerate(opens):
        next_open_start = opens[oi + 1][0] if oi + 1 < len(opens) else n
        # Search from the end of this stable open interval until a new stable
        # open interval or the time cap. Small command jitter is tolerated.
        stop = min(next_open_start, n, ob + int(max_gap_sec * fps))
        candidates = []
        for a, b in find_runs(command[ob:stop] > open_threshold + 0.5, min_ramp):
            start = ob + a
            # A real regrasp ramp must progress and subsequently reach the
            # established closed-command region. Brief nudges are discarded.
            look_end = min(stop, start + int(3.0 * fps))
            if np.nanmax(command[start:look_end]) <= close_threshold:
                continue
            rise_end = min(look_end, start + max(min_ramp, int(fps)))
            rise = command[rise_end - 1] - command[start]
            if not np.isfinite(rise) or rise < min_ramp_rise:
                continue
            closed = command[start:look_end] > close_threshold
            feedback = original[start:look_end]
            strict = find_runs(closed & (feedback < state_closed_threshold), min_state_closed)
            if strict:
                candidates.append((start, start + strict[0][0]))
        if not candidates:
            continue
        close_start, state_confirmed = candidates[0]
        max_advance = min(MAX_REGRASP_ADVANCE_FRAMES, close_start - oa - 1)
        advance = rng.randint(0, max_advance)
        boundary = close_start - advance
        duration_frames = boundary - oa
        events.append({
            "grasp_confirmation": "low_state",
            "open_boundary_index": int(oa),
            "open_boundary_sec": round(oa / fps, 4),
            "open_confirmed_end_index": int(ob - 1),
            "open_confirmed_end_sec": round((ob - 1) / fps, 4),
            "regrasp_onset_index": close_start,
            "regrasp_advance_frames": advance,
            "regrasp_boundary_index": boundary,
            "regrasp_boundary_sec": round(boundary / fps, 4),
            "state_confirmed_index": int(state_confirmed),
            "state_confirmed_sec": round(state_confirmed / fps, 4),
            "event_duration_frames": duration_frames,
            "event_duration_sec": round(duration_frames / fps, 4),
            "open_command": round(float(command[oa]), 4),
            "regrasp_command": round(float(command[boundary]), 4),
            "regrasp_peak_3s": round(float(np.nanmax(command[close_start:stop])), 4),
            "original_state_at_open": round(float(original[oa]), 4) if np.isfinite(original[oa]) else None,
            "original_state_at_regrasp": round(float(original[boundary]), 4) if np.isfinite(original[boundary]) else None,
        })
    # Keep the earliest valid pair when it is long enough. A short pair may
    # be incidental, so search later pairs and choose the longest interval.
    selected = None
    selection_rule = "no_candidate"
    if events:
        selected = events[0]
        selection_rule = "first_candidate"
        def detected_gap(event):
            return event["regrasp_onset_index"] - event["open_boundary_index"]

        if round(detected_gap(selected) / fps, 4) < 3.0:
            selected = max(events, key=detected_gap)
            selection_rule = "longest_interval_after_short_candidate"
    state = "detected" if selected else "no_confirmed_event"
    other_candidates = [event for event in events if event is not selected]
    return {"state": state, "event_count": len(events), "selected_event": selected,
            "selection_rule": selection_rule, "other_candidates": other_candidates,
            "rules": {"fully_open_command_lt": open_threshold,
                      "minimum_regrasp_command_gt": open_threshold + 0.5,
                      "prior_grasp_command_gt": close_threshold,
                      "prior_grasp_original_state_lt": 50.0,
                      "prior_grasp_window_sec": 2.0,
                      "confirmed_regrasp_command_gt": close_threshold,
                      "confirmed_regrasp_state_lt": state_closed_threshold,
                      "minimum_stable_open_frames": min_open,
                      "maximum_regrasp_search_sec": max_gap_sec,
                      "minimum_positive_ramp_sec": min_ramp_sec,
                      "minimum_command_rise_in_1s": min_ramp_rise,
                      "max_regrasp_advance_frames": MAX_REGRASP_ADVANCE_FRAMES,
                      "minimum_preferred_event_duration_sec": 3.0}}


def detect_hdf5(path: Path, max_gap_sec: float) -> dict:
    with h5py.File(path, "r") as source:
        command = np.asarray(source["command_poses_dict/astribot_gripper_right"]).reshape(-1)
        original = np.asarray(source["poses_dict/astribot_gripper_right"]).reshape(-1)
        video_bytes = source["images_dict/head/rgb"][:].tobytes()
    with av.open(io.BytesIO(video_bytes)) as video:
        fps = float(video.streams.video[0].average_rate)
    return detect(command, original, fps, max_gap_sec=max_gap_sec)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path, help="LeRobot root, or a batch directory")
    ap.add_argument("--output", type=Path, default=Path("gripper_boundaries.json"))
    ap.add_argument("--max-gap-sec", type=float, default=8.0)
    args = ap.parse_args()
    nested = sorted(args.dataset.glob("*/lerobot_so3_data_30hz"))
    records = []
    hdf5_files = ([args.dataset] if args.dataset.is_file() and args.dataset.suffix.lower() in (".h5", ".hdf5")
                  else sorted(path for path in args.dataset.rglob("*")
                              if path.is_file() and path.suffix.lower() in (".h5", ".hdf5"))
                  if args.dataset.is_dir() and not (args.dataset / "meta").is_dir() else [])
    if hdf5_files:
        for path in hdf5_files:
            match = re.search(r"_episode_(\d+)$", path.stem)
            episode = int(match.group(1)) if match else path.stem
            try:
                result = detect_hdf5(path, args.max_gap_sec)
                with h5py.File(path, "r") as source:
                    frames = len(source["time"])
                records.append({"dataset": path.parent.parent.name if path.parent.name == "hdf5" else path.parent.name,
                                "episode": episode, "frames": frames, "source": str(path), **result})
            except (OSError, KeyError, ValueError, ZeroDivisionError) as exc:
                records.append({"dataset": path.parent.name, "episode": episode,
                                "source": str(path), "state": "read_error", "error": str(exc)})
    roots = nested if nested else ([args.dataset] if (args.dataset / "meta").is_dir() else [])
    for root in roots:
        meta = root / "meta"
        if not meta.is_dir():
            continue
        info = json.loads((meta / "info.json").read_text())
        feature = info["features"][COMMAND_KEY]
        ci = feature["names"].index(GRIPPER_NAME)
        original_names = info["features"][ORIGINAL_KEY]["names"]
        oi = original_names.index("right_gripper_state_0") if "right_gripper_state_0" in original_names else original_names.index("right_gripper_original_state_0")
        episodes = [json.loads(line) for line in (meta / "episodes.jsonl").read_text().splitlines() if line.strip()]
        for ep in episodes:
            index = int(ep.get("episode_index", ep.get("index")))
            parquet = root / "data" / "chunk-000" / f"episode_{index:06d}.parquet"
            if not parquet.exists():
                records.append({"dataset": root.parent.name, "episode": index, "state": "missing_parquet"})
                continue
            import pyarrow.parquet as pq
            table = pq.read_table(parquet, columns=[COMMAND_KEY, ORIGINAL_KEY])
            command = np.asarray(table[COMMAND_KEY].to_pylist(), dtype=float)[:, ci]
            original = np.asarray(table[ORIGINAL_KEY].to_pylist(), dtype=float)[:, oi]
            result = detect(command, original, float(info["fps"]), max_gap_sec=args.max_gap_sec)
            records.append({"dataset": root.parent.name, "episode": index, "frames": len(command), **result})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, ensure_ascii=False, indent=2))
    counts = {}
    for r in records:
        counts[r["state"]] = counts.get(r["state"], 0) + 1
    print(json.dumps({"episodes": len(records), "states": counts, "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
