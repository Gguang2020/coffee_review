"""Build a step4 lift-onset review manifest from LeRobot and optional annotations."""
import argparse
import json
from pathlib import Path

from step4_detector import infer_sequence


def read_json(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="LeRobot dataset root with meta/, data/ and videos/")
    parser.add_argument("--annotations", type=Path, help="Optional step4 annotations directory")
    parser.add_argument("--signals", type=Path, help="Optional precomputed signal_segments directory")
    parser.add_argument("--manual-boundaries", type=Path,
                        help="Saved manual_boundaries.json whose cuts override automatic candidates")
    parser.add_argument("--output", type=Path, required=True, help="Review directory")
    parser.add_argument("--limit", type=int, help="Process only the first N episodes, for detector validation")
    args = parser.parse_args()

    source = args.dataset.resolve()
    output = args.output.resolve()
    manual_boundaries = read_json(args.manual_boundaries) if args.manual_boundaries and args.manual_boundaries.is_file() else {}
    info = read_json(source / "meta" / "info.json")
    episodes = [json.loads(line) for line in (source / "meta" / "episodes.jsonl").read_text().splitlines() if line.strip()]
    video_key = next((key for key, feature in info["features"].items()
                      if feature.get("dtype") == "video" and "head" in key), None)
    if video_key is None:
        raise ValueError("LeRobot 数据集缺少头部相机视频")
    state_key = "cartesian_so3_dict.cartesian_pose_original_state"
    command_key = "cartesian_so3_dict.cartesian_pose_command"
    if state_key not in info["features"] or command_key not in info["features"]:
        raise ValueError("LeRobot 数据集缺少 state 或 command 姿态数据，无法生成 step4 运动轨迹")

    import numpy as np
    import pyarrow.parquet as pq

    state_names = info["features"][state_key]["names"]
    command_names = info["features"][command_key]["names"]
    state_left_indices = [state_names.index(f"left_arm_state_{index}") for index in range(9)]
    state_right_indices = [state_names.index(f"right_arm_state_{index}") for index in range(9)]
    command_left_indices = [command_names.index(f"left_arm_action_{index}") for index in range(9)]
    command_right_indices = [command_names.index(f"right_arm_action_{index}") for index in range(9)]

    def smooth(mask, width=7, minimum=4):
        half = width // 2
        return [sum(mask[max(0, index-half):min(len(mask), index+half+1)]) >= minimum
                for index in range(len(mask))]

    def infer_motion(values, fps):
        active = np.zeros(len(values), dtype=bool)
        for indices in (state_left_indices, state_right_indices):
            arm = values[:, indices]
            translation_speed = np.linalg.norm(np.diff(arm[:, :3], axis=0), axis=1)
            orientation_change = np.linalg.norm(np.diff(arm[:, 3:], axis=0), axis=1)
            arm_active = np.zeros(len(values), dtype=bool)
            arm_active[1:] = (translation_speed > 0.001) | (orientation_change > 0.01)
            active |= arm_active
        return smooth(active.tolist())

    records = []
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be at least 1")
        episodes = episodes[:args.limit]

    for episode in episodes:
        index = int(episode["episode_index"])
        annotation_path = (args.annotations.resolve() / source.parent.name / f"episode_{index:06d}.json"
                           if args.annotations else None)
        signal_path = (args.signals.resolve() / source.parent.name / f"episode_{index:06d}.json"
                       if args.signals else None)
        annotation = read_json(annotation_path) if annotation_path and annotation_path.is_file() else {}
        signals = read_json(signal_path) if signal_path and signal_path.is_file() else None
        relative_data = info["data_path"].format(
            episode_chunk=index // info["chunks_size"], episode_index=index)
        table = pq.read_table(source / relative_data)
        state_values = np.asarray(table[state_key].to_pylist(), dtype=float)
        command_values = np.asarray(table[command_key].to_pylist(), dtype=float)
        if len(state_values) != int(episode["length"]) or len(command_values) != int(episode["length"]):
            raise ValueError(f"Episode length mismatch for {source.parent.name}/{index}")
        if signals:
            if int(signals["frames"]) != int(episode["length"]):
                raise ValueError(f"Signal length mismatch for {source.parent.name}/{index}")
            active = [False] * int(signals["frames"])
            channels = {channel["name"]: channel for channel in signals["channels"]}
            for side in ("left", "right"):
                for segment in channels[f"{side}_original_state_arm"]["segments"]:
                    if segment["motion"] == "静止/微动":
                        continue
                    for frame in range(max(0, segment["start_frame"]), min(len(active), segment["end_frame"] + 1)):
                        active[frame] = True
        else:
            active = infer_motion(state_values, float(info["fps"]))
        video_path = source / info["video_path"].format(
            episode_chunk=index // info["chunks_size"], episode_index=index, video_key=video_key)
        boundary = annotation.get("boundary_review") or {}
        onset = boundary.get("lift_onset_sec") if boundary.get("has_lift") else None
        reference_cut = round(float(onset) * float(info["fps"])) if onset is not None else None
        sequence_cut = infer_sequence(command_values[:, command_left_indices], float(info["fps"]))
        manual = manual_boundaries.get(f"{source.parent.name}:{index}")
        manual_cut = manual.get("frame") if isinstance(manual, dict) else None
        if manual_cut is not None and (type(manual_cut) is not int or not 0 < manual_cut < int(episode["length"])):
            raise ValueError(f"Saved manual cut is out of range for {source.parent.name}/episode_{index:06d}")
        suggested_cut = manual_cut if manual_cut is not None else sequence_cut
        records.append({
            "batch": source.parent.name,
            "episode_index": index,
            "frames": int(episode["length"]),
            "fps": float(info["fps"]),
            "video": str(video_path) if video_path.is_file() else None,
            "annotation": str(annotation_path.resolve()) if annotation_path and annotation_path.is_file() else None,
            "signal": str(signal_path.resolve()) if signal_path and signal_path.is_file() else None,
            "has_lift": bool(boundary.get("has_lift")),
            "reference_cut": reference_cut,
            "suggested_cut": suggested_cut,
            "detected_cut": sequence_cut,
            "suggested_cut_source": "manual" if manual_cut is not None else
                                    "sequence" if sequence_cut is not None else
                                    "signal" if suggested_cut is not None else None,
            "active": active,
        })

    if not records:
        raise ValueError("没有找到匹配的 step4 标注和信号文件")

    detected_rows = [row for row in records if type(row.get("suggested_cut")) is int]

    def summarize(values):
        array = np.asarray(values, dtype=float)
        if not len(array):
            return None, None
        summary = {
            "min": float(np.min(array)),
            "q1": float(np.quantile(array, 0.25)),
            "median": float(np.median(array)),
            "q3": float(np.quantile(array, 0.75)),
            "max": float(np.max(array)),
        }
        if len(array) < 4:
            return summary, None
        q1, q3 = np.quantile(array, [0.25, 0.75])
        spread = q3 - q1
        return summary, (float(q1 - 1.5 * spread), float(q3 + 1.5 * spread))

    cut_seconds = [row["suggested_cut"] / row["fps"] for row in detected_rows]
    episode_fractions = [row["suggested_cut"] / row["frames"] for row in detected_rows]
    seconds_summary, seconds_fences = summarize(cut_seconds)
    fraction_summary, fraction_fences = summarize(episode_fractions)
    outliers = []
    for row, seconds, fraction in zip(detected_rows, cut_seconds, episode_fractions):
        flags = []
        if seconds_fences and not seconds_fences[0] <= seconds <= seconds_fences[1]:
            flags.append("cut_seconds")
        if fraction_fences and not fraction_fences[0] <= fraction <= fraction_fences[1]:
            flags.append("episode_fraction")
        if flags:
            outliers.append({"episode_index": row["episode_index"], "cut_frame": row["suggested_cut"],
                             "cut_seconds": seconds, "episode_fraction": fraction,
                             "source": row.get("suggested_cut_source"), "flags": flags})

    distribution = {
        "batch": source.parent.name,
        "episode_count": len(records),
        "cut_count": len(detected_rows),
        "no_cut_count": len(records) - len(detected_rows),
        "cut_seconds": seconds_summary,
        "episode_fraction": fraction_summary,
        "outlier_method": "1.5 * IQR fences, separately on cut seconds and episode fraction",
        "possible_outliers": outliers,
    }
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "episodes.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records))
    distribution_path = output / "cutpoint_distribution.json"
    distribution_path.write_text(json.dumps(distribution, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"episodes": len(records), "with_video": sum(bool(row["video"]) for row in records),
                      "manifest": str(manifest), "distribution": str(distribution_path),
                      "cut_count": len(detected_rows), "possible_outliers": len(outliers)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
