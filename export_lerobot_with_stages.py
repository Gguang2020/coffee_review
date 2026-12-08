#!/usr/bin/env python3
"""Export a reviewed coffee-task segmentation as per-frame LeRobot stages."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import tempfile

from export_lerobot_with_subtasks import (
    lines,
    write_dataset_metadata,
    write_lines,
    write_subtask_episode,
    write_videos,
)


CUT_ORDER = (
    "step1_retreat",
    "step2_open",
    "step2_regrasp",
    "step3_retract",
    "step3_middle",
    "step3_step4_boundary",
    "step4_lift_onset_2",
    "step4_lift_onset",
)


def stage_labels(extraction_duration, merge_cup_and_handle, merge_shutdown_and_cup=False):
    labels = [
        ("取粉", "Fill the portafilter with coffee grounds"),
        ("压粉", "Tamp the coffee grounds"),
        ("布粉", "Distribute the coffee grounds evenly"),
        ("安装手柄", "Install the portafilter on the espresso machine"),
        (
            f"放置杯子并萃取咖啡（{extraction_duration}秒）",
            f"Place the cup and extract espresso ({extraction_duration} seconds)",
        ),
    ]
    if merge_cup_and_handle:
        labels.extend([
            ("拿走杯子并拆下、刮洗手柄",
             "Remove the cup, then remove, scrape, and rinse the portafilter"),
            ("刷洗手柄", "Brush and rinse the portafilter again"),
            ("完成清洗并放下手柄", "Finish rinsing and set the portafilter down"),
        ])
    else:
        labels.extend([
            ("拿走杯子", "Remove the cup"),
            ("拆下、刮洗手柄", "Remove, scrape, and rinse the portafilter"),
            ("刷洗手柄", "Brush and rinse the portafilter again"),
            ("完成清洗并放下手柄", "Finish rinsing and set the portafilter down"),
        ])
    if merge_shutdown_and_cup:
        labels[5] = (
            ("关咖啡机、放好杯子并拆下、刮洗手柄",
             "Turn off the espresso machine, set the cup down, then remove, scrape, and rinse the portafilter")
            if merge_cup_and_handle else
            ("关咖啡机并放好杯子", "Turn off the espresso machine and set the cup down")
        )
    return [
        {
            "stage_id": index,
            "subtask_index": index,
            "label_zh": chinese,
            "name": english,
        }
        for index, (chinese, english) in enumerate(labels, 1)
    ]


def cuts_for_episode(detected, saved, merge_cup_and_handle, frame_count, episode, merge_shutdown_and_cup=False):
    cuts = {name: None for name in CUT_ORDER}
    cuts["step1_retreat"] = detected.get("step1", {}).get("cut_frame")
    event = detected.get("step2", {}).get("selected_event") or {}
    cuts["step2_open"] = event.get("open_boundary_index")
    cuts["step2_regrasp"] = event.get("regrasp_boundary_index")
    cuts["step3_retract"] = detected.get("step3", {}).get("cut_frame")
    cuts["step3_switch_lift"] = detected.get("step3_switch_lift", {}).get("frame")
    cuts["step3_middle"] = detected.get("step3_middle", {}).get("cut_frame")
    cuts["step3_step4_boundary"] = detected.get("step3_step4", {}).get(
        "step4_boundary_frame"
    )
    lift_frames = detected.get("step4", {}).get("lift_onset_frames", [])
    if len(lift_frames) > 1:
        cuts["step4_lift_onset_2"] = lift_frames[0]
    if lift_frames:
        cuts["step4_lift_onset"] = lift_frames[-1]
    for item in detected.get("combined_cuts", []):
        for name in item.get("detectors", []):
            if name in cuts:
                cuts[name] = int(item["frame"])

    manual = saved.get("cuts", {}) if saved else {}
    for name in cuts:
        if name in manual:
            cuts[name] = manual[name]

    required = tuple("step3_switch_lift" if merge_shutdown_and_cup and key == "step3_middle" else key
                     for key in CUT_ORDER)
    boundaries = [cuts[name] for name in required]

    missing = [name for name in required if cuts[name] is None]
    if missing:
        raise ValueError(
            f"Episode {episode} 缺少阶段切点：{', '.join(missing)}。"
            "请先在复核网页保存切点，或重新运行完整检测。"
        )
    if any(type(frame) is not int or not 0 < frame < frame_count for frame in boundaries):
        raise ValueError(f"Episode {episode} 的阶段切点超出有效帧范围")
    if any(left >= right for left, right in zip(boundaries, boundaries[1:])):
        raise ValueError(f"Episode {episode} 的阶段切点顺序异常，请先人工复核")

    return [cuts[key] for key in required if not (merge_cup_and_handle and key == "step3_step4_boundary")]


def export(args):
    source = args.source.resolve()
    detections_path = args.detections.resolve()
    output = args.output.resolve()
    state_dir = (args.state_dir or detections_path.parent / "review_state").resolve()
    trash_path = args.trash_file or state_dir / "trash.json"
    info = json.loads((source / "meta" / "info.json").read_text())
    episodes = lines(source / "meta" / "episodes.jsonl")
    detections = json.loads(detections_path.read_text())
    detections_by_episode = {int(row["episode_index"]): row for row in detections}
    if set(detections_by_episode) != {int(row["episode_index"]) for row in episodes}:
        raise ValueError("切分结果必须与源数据集 episodes 完整对应")

    manual_path = state_dir / "manual_boundaries.json"
    manual = json.loads(manual_path.read_text()) if manual_path.is_file() else {}
    trash = json.loads(trash_path.read_text()) if Path(trash_path).is_file() else {}
    review_batch = (source.parent.name if source.name == "lerobot_so3_data_30hz"
                    else source.name)
    batch = detections[0].get("dataset", source.parent.name) if detections else source.parent.name
    retained = [
        episode for episode in episodes
        if f"{review_batch}:{int(episode['episode_index'])}" not in trash
    ]
    if not retained:
        raise ValueError("没有可导出的 episode")

    merge_shutdown_and_cup = getattr(args, "merge_shutdown_and_cup", False)
    labels = stage_labels(args.extraction_duration, not args.separate_cup_and_handle, merge_shutdown_and_cup)
    output_root = output
    if output_root.exists():
        raise ValueError(f"输出目录已存在：{output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=output_root.parent) as temporary:
        staging_root = Path(temporary) / "export"
        dataset_name = "lerobot_so3_data_30hz"
        destination = staging_root / dataset_name
        (destination / "meta").mkdir(parents=True)
        records = []
        output_episodes = []
        episode_map = {}
        total_frames = 0

        for output_index, episode in enumerate(retained):
            source_index = int(episode["episode_index"])
            detected = detections_by_episode[source_index]
            key = f"{review_batch}:{source_index}"
            saved = manual.get(key)
            cuts = cuts_for_episode(
                detected,
                saved,
                merge_cup_and_handle=not args.separate_cup_and_handle,
                frame_count=int(episode["length"]),
                episode=source_index,
                merge_shutdown_and_cup=merge_shutdown_and_cup,
            )
            record = write_subtask_episode(
                source,
                destination,
                info,
                episode,
                batch,
                int(episode["length"]),
                cuts,
                labels,
                "combined_stages",
                saved,
                output_index,
                total_frames,
            )
            record["original_detection"] = detected
            record["manual_boundaries"] = saved
            records.append(record)
            output_episodes.append(dict(episode, episode_index=output_index))
            episode_map[source_index] = output_index
            total_frames += int(episode["length"])

        videos = write_videos(source, destination, info, retained, episode_map)
        write_dataset_metadata(
            source, destination, info, output_episodes, total_frames, videos, labels, records
        )
        write_lines(staging_root / "meta/subtask.jsonl", labels)
        write_lines(staging_root / "meta/subtasks.jsonl", records)

        counts = Counter()
        for record in records:
            for segment in record["segments"]:
                counts[segment["stage_id"]] += segment["end_frame"] - segment["start_frame"] + 1
        report = {
            "episodes": len(records),
            "frames": total_frames,
            "manual_boundaries": sum(record["boundary_source"] == "manual" for record in records),
            "skipped_trashed": len(episodes) - len(retained),
            "merge_shutdown_and_cup": merge_shutdown_and_cup,
            "merge_cup_and_handle": not args.separate_cup_and_handle,
            "extraction_duration_seconds": args.extraction_duration,
            "frames_per_stage": dict(counts),
            "path": str(output_root / dataset_name),
        }
        (staging_root / "export.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        staging_root.rename(output_root)
    print(json.dumps(report, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="LeRobot 数据集目录")
    parser.add_argument("--detections", required=True, type=Path,
                        help="联合切分结果 JSON")
    parser.add_argument("--output", required=True, type=Path, help="新导出目录")
    parser.add_argument("--state-dir", type=Path,
                        help="复核状态目录，默认使用切分结果所在目录的 review_state")
    parser.add_argument("--trash-file", type=Path, help="垃圾箱状态 JSON")
    parser.add_argument("--merge-shutdown-and-cup", action="store_true",
                        help="将阶段 6 的起点移至关咖啡机前右臂开始上抬的帧")
    parser.add_argument("--separate-cup-and-handle", action="store_true",
                        help="将拿走杯子与拆洗手柄分为两个阶段，默认合并")
    parser.add_argument("--extraction-duration", type=int, choices=(15, 30), default=30,
                        help="萃取阶段描述时长，默认 30 秒")
    export(parser.parse_args())


if __name__ == "__main__":
    main()
