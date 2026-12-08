#!/usr/bin/env python3
"""Run the existing Step2 and Step4 detectors on every episode in one LeRobot dataset."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


step2_detector = load_module("coffee_step2_detector", ROOT / "coffee step2" / "detect_boundaries.py")
step4_detector = load_module("coffee_step4_detector", ROOT / "coffee step4" / "step4_detector.py")
step1_detector = load_module("coffee_step1_detector", Path(__file__).with_name("step1_detector.py"))
step3_detector = load_module("coffee_step3_detector", Path(__file__).with_name("step3_detector.py"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def require_feature_names(info, feature_key, names):
    feature = info["features"].get(feature_key)
    if not feature:
        raise ValueError(f"LeRobot 数据集缺少 feature：{feature_key}")
    available = feature["names"]
    missing = [name for name in names if name not in available]
    if missing:
        raise ValueError(f"Feature {feature_key} 缺少字段：{', '.join(missing)}")
    return [available.index(name) for name in names]


def combine_cuts(step1_result, step2_event, step3_result, step3_middle_result,
                 step3_step4_result, step4_cuts, steps=None):
    enabled_steps = set(steps or (1, 2, 3, 4))
    candidates = []
    step1_cut = step1_result.get("cut_frame")
    if 1 in enabled_steps and step1_cut is not None:
        candidates.append((int(step1_cut), "step1_retreat"))
    if 2 in enabled_steps and step2_event:
        candidates.extend([
            (int(step2_event["open_boundary_index"]), "step2_open"),
            (int(step2_event["regrasp_boundary_index"]), "step2_regrasp"),
        ])
    if 3 in enabled_steps and step3_result and step3_result.get("cut_frame") is not None:
        candidates.append((int(step3_result["cut_frame"]), "step3_retract"))
    if 3 in enabled_steps and step3_middle_result and step3_middle_result.get("cut_frame") is not None:
        candidates.append((int(step3_middle_result["cut_frame"]), "step3_middle"))
    refined_step4_cut = step3_step4_result.get("step4_boundary_frame") if step3_step4_result else None
    if 3 in enabled_steps and refined_step4_cut is not None:
        candidates.append((int(refined_step4_cut), "step3_step4_boundary"))
    for index, step4_cut in enumerate(step4_cuts if 4 in enabled_steps else []):
        name = "step4_lift_onset" if index == len(step4_cuts) - 1 else "step4_lift_onset_2"
        candidates.append((int(step4_cut), name))
    combined = {}
    for frame, detector in candidates:
        combined.setdefault(frame, []).append(detector)
    return [
        {"frame": frame, "detectors": combined[frame]}
        for frame in sorted(combined)
    ]


def validate_cut_order(cuts):
    """Flag incomplete stage boundaries and boundaries out of sequence."""
    required = (
        "step1_retreat", "step2_open", "step2_regrasp", "step3_retract",
        "step3_middle", "step3_step4_boundary", "step4_lift_onset_2",
        "step4_lift_onset",
    )
    ordered = [(name, int(cuts[name])) for name in required if cuts.get(name) is not None]
    issues = []
    missing = [name for name in required if cuts.get(name) is None]
    for name in missing:
        issues.append({
            "missing_cut": name,
            "reason": "阶段切点数量不足，需要人工验证",
        })
    for earlier, later in zip(ordered, ordered[1:]):
        if earlier[1] >= later[1]:
            issues.append({
                "earlier_cut": earlier[0],
                "earlier_frame": earlier[1],
                "later_cut": later[0],
                "later_frame": later[1],
                "reason": "切点未按阶段顺序递增",
            })
    return {
        "status": "needs_manual_verification" if issues else "complete",
        "needs_manual_verification": bool(issues),
        "expected_cut_count": len(required),
        "detected_cut_count": len(required) - len(missing),
        "missing_cuts": missing,
        "issues": issues,
    }


def analyze_point_timing(records, steps, step4_lifts):
    """Compare like intervals across episodes; store the limits for manual review."""
    sequence = [
        (1, "step1_retreat"), (2, "step2_open"), (2, "step2_regrasp"),
        (3, "step3_retract"), (3, "step3_middle"), (3, "step3_step4_boundary"),
        (4, "step4_lift_onset_2"), (4, "step4_lift_onset"),
    ]
    sequence = [key for step, key in sequence if step in steps
                and (key != "step4_lift_onset_2" or step4_lifts == 2)]
    intervals = list(zip([None] + sequence, sequence))
    if 3 in steps:
        intervals.append(("step3_switch_lift", "step3_middle"))

    samples = {pair: [] for pair in intervals}
    for row in records:
        row["timing_review"] = {"intervals": [], "outliers": [], "needs_manual_verification": False}
        if "combined_cuts" not in row:
            continue
        cuts = {key: event["frame"] for event in row["combined_cuts"] for key in event["detectors"]}
        cuts["step3_switch_lift"] = row["step3_switch_lift"]["frame"]
        for start, end in intervals:
            first = 0 if start is None else cuts.get(start)
            last = cuts.get(end)
            if first is not None and last is not None and first < last:
                samples[start, end].append((row, (last - first) / row["fps"]))

    for (start, end), group in samples.items():
        if len(group) < 8:
            continue
        durations = [duration for _, duration in group]
        q1, median, q3 = np.percentile(durations, [25, 50, 75])
        # Use the outer Tukey fences and allow a second of operator variation
        # on either side of the quartiles even for very consistent intervals.
        margin = max(3.0 * (q3 - q1), 1.0)
        limits = {"start": start, "end": end, "samples": len(group), "median_sec": float(median),
                  "lower_sec": max(0.0, float(q1 - margin)), "upper_sec": float(q3 + margin)}
        for row in records:
            if "combined_cuts" in row:
                row["timing_review"]["intervals"].append(limits)
        for row, duration in group:
            if not limits["lower_sec"] <= duration <= limits["upper_sec"]:
                review = row["timing_review"]
                review["outliers"].append({**limits, "duration_sec": duration})
                review["needs_manual_verification"] = True


def segment_dataset(dataset, output, max_gap_sec=8.0, limit=None, step4_lifts=2,
                    steps=(1, 2, 3, 4)):
    steps = tuple(sorted(set(steps)))
    if not steps or any(step not in (1, 2, 3, 4) for step in steps):
        raise ValueError("steps must contain one or more of 1, 2, 3, 4")
    dataset = dataset.resolve()
    output = output.resolve()
    info_path = dataset / "meta" / "info.json"
    episodes_path = dataset / "meta" / "episodes.jsonl"
    if not info_path.is_file() or not episodes_path.is_file():
        raise ValueError(f"输入不是 LeRobot 数据集根目录：{dataset}")

    info = json.loads(info_path.read_text())
    episodes = read_jsonl(episodes_path)
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit 必须大于等于 1")
        episodes = episodes[:limit]

    command_key = "cartesian_so3_dict.cartesian_pose_command"
    state_key = "cartesian_so3_dict.cartesian_pose_state"
    original_key = "cartesian_so3_dict.cartesian_pose_original_state"
    command_names = info["features"].get(command_key, {}).get("names", [])
    state_names = info["features"].get(state_key, {}).get("names", [])
    original_names = info["features"].get(original_key, {}).get("names", [])
    gripper_command_name = "right_gripper_action_0"
    gripper_original_name = next(
        (name for name in ("right_gripper_state_0", "right_gripper_original_state_0")
         if name in original_names),
        None,
    )
    if gripper_command_name not in command_names or gripper_original_name is None:
        raise ValueError("LeRobot 数据集缺少 Step2 所需的右夹爪 command/state 字段")
    step2_command_index = command_names.index(gripper_command_name)
    step2_left_gripper_index = require_feature_names(info, command_key, ["left_gripper_action_0"])[0]
    step3_right_position_indices = require_feature_names(
        info, command_key, [f"right_arm_action_{index}" for index in range(3)]
    )
    step3_left_position_indices = require_feature_names(
        info, command_key, [f"left_arm_action_{index}" for index in range(3)]
    )
    step3_right_orientation_indices = require_feature_names(
        info, command_key, [f"right_arm_action_{index}" for index in range(3, 9)]
    )
    step2_original_index = original_names.index(gripper_original_name)
    step4_left_indices = require_feature_names(
        info, command_key, [f"left_arm_action_{index}" for index in range(9)]
    )
    step1_position_indices = [state_names.index(f"left_arm_state_{index}") for index in range(3)]
    step3_right_gripper_state_index = state_names.index("right_gripper_state_0")
    step3_chassis_state_indices = [state_names.index(f"chassis_state_{index}") for index in range(3)]
    step1_gripper_index = state_names.index("left_gripper_state_0")
    fps = float(info["fps"])
    records = []

    for episode in episodes:
        index = int(episode["episode_index"])
        frames = int(episode["length"])
        relative = info["data_path"].format(
            episode_chunk=index // info["chunks_size"], episode_index=index
        )
        parquet_path = dataset / relative
        if not parquet_path.is_file():
            records.append({
                "episode_index": index,
                "frames": frames,
                "state": "missing_parquet",
                "source": str(parquet_path),
            })
            continue

        table = pq.read_table(parquet_path, columns=[command_key, state_key, original_key])
        command_values = np.asarray(table[command_key].to_pylist(), dtype=float)
        state_values = np.asarray(table[state_key].to_pylist(), dtype=float)
        original_values = np.asarray(table[original_key].to_pylist(), dtype=float)
        if len(command_values) != frames or len(state_values) != frames or len(original_values) != frames:
            raise ValueError(f"Episode length mismatch: {dataset.name}/episode_{index:06d}")

        step2 = step2_detector.detect(
            command_values[:, step2_command_index],
            original_values[:, step2_original_index],
            fps,
            max_gap_sec=max_gap_sec,
        )
        step4_frames = step4_detector.infer_sequences(
            command_values[:, step4_left_indices], fps, count=step4_lifts
        )
        step4_frame = step4_frames[-1] if step4_frames else None
        step1 = step1_detector.detect_step1_retreat(
            state_values[:, step1_position_indices],
            state_values[:, step1_gripper_index],
            fps,
        )
        selected_event = step2["selected_event"]
        step3_start = selected_event["regrasp_onset_index"] if selected_event else 0
        step3 = step3_detector.detect_step3_boundary(
            command_values[:, step2_command_index],
            command_values[:, step2_left_gripper_index],
            command_values[:, step3_right_position_indices],
            command_values[:, step3_left_position_indices],
            fps,
            search_start=step3_start,
        )
        step3_step4 = step3_detector.detect_step3_step4_boundary(
            command_values[:, step2_command_index],
            command_values[:, step2_left_gripper_index],
            command_values[:, step3_right_orientation_indices],
            fps,
            step4_start=step4_frame,
        )
        step3_end = step3_step4.get("step4_boundary_frame")
        if step3_end is None:
            step3_end = step4_frame
        step3_middle = step3_detector.detect_step3_middle_boundary(
            state_values[:, step3_right_gripper_state_index],
            state_values[:, step3_chassis_state_indices],
            fps,
            step3_end=step3_end,
        )
        switch_lift = step3_detector.detect_switch_lift(
            command_values[:, step3_right_position_indices], original_values[:, step2_original_index],
            fps, step3.get("cut_frame"), step3_middle.get("cut_frame"), step3_middle.get("grasp_start_frame"),
        ) if 3 in steps else {"state": "disabled", "frame": None}
        combined_cuts = combine_cuts(
            step1, selected_event, step3, step3_middle, step3_step4, step4_frames, steps
        )
        order_cuts = {
            "step1_retreat": step1.get("cut_frame") if 1 in steps else None,
            "step2_open": selected_event.get("open_boundary_index") if 2 in steps and selected_event else None,
            "step2_regrasp": selected_event.get("regrasp_boundary_index") if 2 in steps and selected_event else None,
            "step3_retract": step3.get("cut_frame") if 3 in steps else None,
            "step3_middle": step3_middle.get("cut_frame") if 3 in steps else None,
            "step3_step4_boundary": step3_step4.get("step4_boundary_frame") if 3 in steps else None,
            "step4_lift_onset_2": step4_frames[0] if 4 in steps and len(step4_frames) > 1 else None,
            "step4_lift_onset": step4_frames[-1] if 4 in steps and step4_frames else None,
        }
        order_validation = validate_cut_order(order_cuts)
        records.append({
            "dataset": dataset.parent.name,
            "episode_index": index,
            "frames": frames,
            "fps": fps,
            "state": "detected" if step1["cut_frame"] is not None or selected_event
                      or step3["cut_frame"] is not None or step4_frame is not None else "no_confirmed_cut",
            "step2": step2,
            "step3": step3,
            "step3_middle": step3_middle,
            "step3_switch_lift": switch_lift,
            "step3_step4": step3_step4,
            "step1": step1,
            "step4": {
                "state": "detected" if step4_frames else "no_confirmed_cut",
                "lift_onset_frame": step4_frame,
                "lift_onset_sec": round(step4_frame / fps, 4) if step4_frame is not None else None,
                "lift_onset_frames": step4_frames,
                "requested_lifts": step4_lifts,
                "detection_order": "latest_then_previous",
            },
            "combined_cuts": combined_cuts,
            "cut_order_validation": order_validation,
            "enabled_steps": list(steps),
        })

    analyze_point_timing(records, steps, step4_lifts)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, ensure_ascii=False, indent=2))
    summary = {
        "dataset": str(dataset),
        "episodes": len(records),
        "step2_detected": sum(bool(row.get("step2", {}).get("selected_event")) for row in records),
        "step3_detected": sum(row.get("step3", {}).get("cut_frame") is not None for row in records),
        "step3_switch_lift_detected": sum(row.get("step3_switch_lift", {}).get("frame") is not None for row in records),
        "step3_middle_detected": sum(
            row.get("step3_middle", {}).get("cut_frame") is not None for row in records
        ),
        "step3_step4_detected": sum(row.get("step3_step4", {}).get("step4_boundary_frame") is not None for row in records),
        "step1_detected": sum(row.get("step1", {}).get("cut_frame") is not None for row in records),
        "step4_detected": sum(row.get("step4", {}).get("lift_onset_frame") is not None for row in records),
        "timing_outlier_episodes": sum(row["timing_review"]["needs_manual_verification"] for row in records),
        "cut_order_needs_manual_verification": sum(
            row.get("cut_order_validation", {}).get("needs_manual_verification", False)
            for row in records
        ),
        "enabled_steps": list(steps),
        "output": str(output),
    }
    print(json.dumps(summary, ensure_ascii=False))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="LeRobot dataset root containing meta/, data/ and videos/")
    parser.add_argument("--output", type=Path, required=True, help="JSON file for both detectors' cuts")
    parser.add_argument("--max-gap-sec", type=float, default=8.0,
                        help="Step2 maximum time between open and regrasp candidates")
    parser.add_argument("--limit", type=int, help="Process only the first N episodes")
    parser.add_argument("--step4-lifts", type=int, choices=(1, 2), default=2,
                        help="Detect the last one or last two Step4 lift onsets")
    parser.add_argument("--steps", type=int, nargs="+", choices=(1, 2, 3, 4), default=(1, 2, 3, 4),
                        help="Step methods whose cuts are included in combined_cuts")
    args = parser.parse_args()
    segment_dataset(args.dataset, args.output, args.max_gap_sec, args.limit, args.step4_lifts,
                    args.steps)


if __name__ == "__main__":
    main()
