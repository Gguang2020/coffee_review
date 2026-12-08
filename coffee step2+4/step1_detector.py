"""Detect the Step1 receive-and-retreat boundary from left-arm state signals."""

import argparse
import json
from pathlib import Path

import numpy as np


def _first_sustained_run(mask, minimum_length):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    for start, end in zip(starts, ends):
        if end - start >= minimum_length:
            return int(start), int(end)
    return None


def detect_step1_retreat(
    left_position,
    left_gripper_state,
    fps,
    gripper_closed_threshold=50.0,
    minimum_extension_m=0.03,
    static_tolerance_m=0.01,
    static_duration_sec=2.0,
    retreat_distance_m=0.03,
    retreat_sustain_frames=3,
    fast_retreat_window_frames=5,
    fast_retreat_distance_m=0.01,
):
    """Return the first retreat after an extended, stable left-hand pose.

    The state may already begin with the left gripper closed. Static windows
    are searched after the gripper closes and the hand has moved at least
    ``minimum_extension_m`` from its close-time pose. A retreat is confirmed
    after the hand remains over ``retreat_distance_m`` from the stable-pose
    median and moves at least ``fast_retreat_distance_m`` within a short
    window for ``retreat_sustain_frames`` samples. Position and gripper data
    come from the measured ``cartesian_pose_state`` feature.
    """
    positions = np.asarray(left_position, dtype=float)
    gripper = np.asarray(left_gripper_state, dtype=float).reshape(-1)
    if positions.ndim != 2 or positions.shape[1] != 3 or len(positions) != len(gripper):
        raise ValueError("left position and gripper state must have aligned Nx3 and N arrays")
    if len(positions) < 3 or fps <= 0:
        return {"state": "too_short", "cut_frame": None}

    closed_run = _first_sustained_run(
        np.isfinite(gripper) & (gripper >= gripper_closed_threshold),
        max(2, round(0.1 * fps)),
    )
    if closed_run is None:
        return {"state": "no_left_gripper_close", "cut_frame": None}
    close_start = closed_run[0]
    close_end = min(len(positions), close_start + max(2, round(0.1 * fps)))
    close_position = np.nanmedian(positions[close_start:close_end], axis=0)
    if not np.all(np.isfinite(close_position)):
        return {"state": "invalid_close_pose", "cut_frame": None}

    extension = np.linalg.norm(positions - close_position, axis=1) >= minimum_extension_m
    extension_reached = np.zeros(len(positions), dtype=bool)
    extension_reached[close_start:] = np.maximum.accumulate(extension[close_start:])
    window_frames = max(3, round(static_duration_sec * fps))
    if window_frames >= len(positions):
        return {"state": "no_extended_static_period", "cut_frame": None}

    fast_window = max(2, int(fast_retreat_window_frames))
    if fast_window >= len(positions):
        return {"state": "no_fast_retreat_after_static", "cut_frame": None}

    for start in range(close_start, len(positions) - window_frames + 1):
        stop = start + window_frames
        window = positions[start:stop]
        if not extension_reached[stop - 1] or not np.all(np.isfinite(window)):
            continue
        static_position = np.median(window, axis=0)
        static_deviation = np.linalg.norm(window - static_position, axis=1)
        if np.max(static_deviation) > static_tolerance_m:
            continue

        displacement = np.linalg.norm(positions - static_position, axis=1)
        fast_motion = np.zeros(len(positions), dtype=bool)
        fast_motion[fast_window:] = (
            np.linalg.norm(positions[fast_window:] - positions[:-fast_window], axis=1)
            >= fast_retreat_distance_m
        )
        retreat_run = _first_sustained_run(
            (displacement[stop:] > retreat_distance_m) & fast_motion[stop:],
            retreat_sustain_frames,
        )
        if retreat_run is None:
            continue
        cut_frame = stop + retreat_run[0]
        return {
            "state": "detected",
            "gripper_close_frame": int(close_start),
            "static_start_frame": int(start),
            "static_end_frame": int(stop - 1),
            "static_position": [float(value) for value in static_position],
            "static_max_deviation_m": float(np.max(static_deviation)),
            "retreat_distance_at_cut_m": float(displacement[cut_frame]),
            "fast_motion_distance_at_cut_m": float(
                np.linalg.norm(positions[cut_frame] - positions[cut_frame - fast_window])
            ),
            "cut_frame": int(cut_frame),
            "cut_sec": round(cut_frame / fps, 4),
            "parameters": {
                "position_source": "cartesian_so3_dict.cartesian_pose_state",
                "gripper_source": "cartesian_so3_dict.cartesian_pose_state",
                "gripper_closed_threshold": gripper_closed_threshold,
                "minimum_extension_m": minimum_extension_m,
                "static_tolerance_m": static_tolerance_m,
                "static_duration_sec": static_duration_sec,
                "retreat_distance_m": retreat_distance_m,
                "retreat_sustain_frames": retreat_sustain_frames,
                "fast_retreat_window_frames": fast_window,
                "fast_retreat_distance_m": fast_retreat_distance_m,
            },
        }

    return {"state": "no_fast_retreat_after_static", "cut_frame": None}


def detect_dataset(dataset, output, **parameters):
    import pyarrow.parquet as pq

    dataset = dataset.resolve()
    info = json.loads((dataset / "meta" / "info.json").read_text())
    episodes = [json.loads(line) for line in
                (dataset / "meta" / "episodes.jsonl").read_text().splitlines() if line.strip()]
    state_key = "cartesian_so3_dict.cartesian_pose_state"
    names = info["features"][state_key]["names"]
    position_indices = [names.index(f"left_arm_state_{axis}") for axis in range(3)]
    gripper_index = names.index("left_gripper_state_0")
    fps = float(info["fps"])
    records = []

    for episode in episodes:
        index = int(episode["episode_index"])
        relative = info["data_path"].format(
            episode_chunk=index // info["chunks_size"], episode_index=index
        )
        table = pq.read_table(dataset / relative, columns=[state_key])
        values = np.asarray(table[state_key].to_pylist(), dtype=float)
        result = detect_step1_retreat(values[:, position_indices], values[:, gripper_index], fps,
                                      **parameters)
        records.append({"dataset": dataset.parent.name, "episode_index": index,
                        "frames": len(values), "fps": fps, **result})

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, ensure_ascii=False, indent=2))
    print(json.dumps({"dataset": str(dataset), "episodes": len(records),
                      "detected": sum(row["cut_frame"] is not None for row in records),
                      "output": str(output)}, ensure_ascii=False))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="LeRobot dataset root containing meta/ and data/")
    parser.add_argument("--output", type=Path, default=Path("step1_boundaries.json"))
    parser.add_argument("--closed-threshold", type=float, default=50.0)
    parser.add_argument("--minimum-extension-mm", type=float, default=30.0)
    parser.add_argument("--static-tolerance-mm", type=float, default=10.0)
    parser.add_argument("--static-duration-sec", type=float, default=2.0)
    parser.add_argument("--retreat-distance-mm", type=float, default=30.0)
    parser.add_argument("--retreat-sustain-frames", type=int, default=3)
    parser.add_argument("--fast-retreat-window-frames", type=int, default=5)
    parser.add_argument("--fast-retreat-distance-mm", type=float, default=10.0)
    args = parser.parse_args()
    detect_dataset(
        args.dataset,
        args.output,
        gripper_closed_threshold=args.closed_threshold,
        minimum_extension_m=args.minimum_extension_mm / 1000,
        static_tolerance_m=args.static_tolerance_mm / 1000,
        static_duration_sec=args.static_duration_sec,
        retreat_distance_m=args.retreat_distance_mm / 1000,
        retreat_sustain_frames=args.retreat_sustain_frames,
        fast_retreat_window_frames=args.fast_retreat_window_frames,
        fast_retreat_distance_m=args.fast_retreat_distance_mm / 1000,
    )


if __name__ == "__main__":
    main()
