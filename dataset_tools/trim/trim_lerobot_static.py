#!/usr/bin/env python3
"""Trim static prefixes and suffixes from an existing LeRobot dataset."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import shutil
import tempfile

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from trim_static_prefix import detector_options, trim_bounds, validate_options


POSE_FEATURES = (
    "cartesian_so3_dict.cartesian_pose_original_state",
    "cartesian_so3_dict.cartesian_pose_state",
)


def read_jsonl(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def select_pose_feature(info):
    for name in POSE_FEATURES:
        feature = info.get("features", {}).get(name)
        if feature and feature.get("dtype") != "video" and int(np.prod(feature.get("shape", []))) >= 28:
            return name, feature.get("names") or []
    raise ValueError("LeRobot 数据集需要 cartesian_pose_state 或 cartesian_pose_original_state")


def rotation6_to_matrix(values):
    first = values[:, :3]
    first = first / np.maximum(np.linalg.norm(first, axis=1, keepdims=True), 1e-12)
    second = values[:, 3:6] - np.sum(first * values[:, 3:6], axis=1, keepdims=True) * first
    second = second / np.maximum(np.linalg.norm(second, axis=1, keepdims=True), 1e-12)
    third = np.cross(first, second)
    return np.stack((first, second, third), axis=1)


def detect_cut(values, names, args, reverse=False):
    thresholds = validate_options(args)
    values = np.asarray(values, dtype=np.float64)
    if reverse:
        values = values[::-1]
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("LeRobot 位姿数据为空或包含无效值")
    count = len(values)
    if not count:
        raise ValueError("Episode 为空")

    reference = np.maximum(np.arange(count) - 3, 0)
    scores = np.zeros((2, count))
    name_to_index = {name: index for index, name in enumerate(names)}
    groups = (("torso_state_", 0), ("left_arm_state_", 9), ("right_arm_state_", 19))
    found_pose = False
    for prefix, start in groups:
        indices = [name_to_index.get(f"{prefix}{offset}") for offset in range(9)]
        if any(index is None for index in indices):
            continue
        pose = values[:, indices]
        found_pose = True
        position = np.stack((np.linalg.norm(pose[:, :3] - pose[0, :3], axis=1),
                             np.linalg.norm(pose[:, :3] - pose[reference, :3], axis=1))) * 1000
        rotations = rotation6_to_matrix(pose[:, 3:9])
        initial_delta = rotations @ rotations[0].transpose(1, 0)
        lagged_delta = rotations @ rotations[reference].transpose(0, 2, 1)
        initial_angle = np.degrees(np.arccos(np.clip((np.trace(initial_delta, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        lagged_angle = np.degrees(np.arccos(np.clip((np.trace(lagged_delta, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        rotation = np.stack((initial_angle, lagged_angle))
        np.maximum(scores, position / thresholds[:, 0, None], out=scores)
        np.maximum(scores, rotation / thresholds[:, 1, None], out=scores)

    if not found_pose:
        raise ValueError("位姿字段 names 缺少 torso、left arm 或 right arm 状态分量")

    for name, metric in (("left_gripper_state_0", 2), ("right_gripper_state_0", 2)):
        index = name_to_index.get(name)
        if index is None:
            continue
        opening = values[:, index]
        changes = np.stack((np.abs(opening - opening[0]), np.abs(opening - opening[reference])))
        np.maximum(scores, changes / thresholds[:, metric, None], out=scores)

    combined = scores.min(axis=0) if args.rule == "both" else scores.max(axis=0)
    active = combined >= 1
    edges = np.flatnonzero(np.diff(active, prepend=False, append=False))
    starts = edges[::2][edges[1::2] - edges[::2] >= args.sustain]
    onset = int(starts[0]) if len(starts) else None
    return max(0, onset - args.keep_before) if onset is not None else 0


def trim_video(source, destination, start, stop, fps):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(source)) as reader:
        stream = reader.streams.video[0]
        rate = stream.average_rate or fps
        encoder = av.open(str(destination), "w", format="mp4", options={"movflags": "faststart"})
        try:
            output_stream = encoder.add_stream("libx264", rate=rate)
            output_stream.width = stream.width
            output_stream.height = stream.height
            output_stream.pix_fmt = "yuv420p"
            output_stream.options = {"preset": "ultrafast", "crf": "18"}
            encoded = 0
            decoded = 0
            for frame in reader.decode(stream):
                if start <= decoded < stop:
                    frame = frame.reformat(format="yuv420p")
                    frame.pts = encoded
                    frame.time_base = Fraction(1, 1) / Fraction(str(rate))
                    for packet in output_stream.encode(frame):
                        encoder.mux(packet)
                    encoded += 1
                decoded += 1
            for packet in output_stream.encode():
                encoder.mux(packet)
        finally:
            encoder.close()
    if encoded != stop - start:
        destination.unlink(missing_ok=True)
        raise ValueError(f"视频帧数不匹配：{source}，预期 {stop - start}，实际 {encoded}")


def update_subtask_record(record, start, stop, output_episode, fps):
    old_index = int(record.get("episode_index", output_episode))
    if old_index != output_episode:
        record["source_episode_index"] = old_index
    record["episode_index"] = output_episode
    original_frames = int(record.get("frames", stop))
    record["source_frames"] = original_frames
    record["trim_start_frame"] = start
    record["trim_end_frame"] = max(start, original_frames - stop)
    record["frames"] = stop - start
    if "cut_indices" in record:
        record["cut_indices"] = [cut - start for cut in record["cut_indices"] if start < cut < stop]
    segments = []
    for segment in record.get("segments", []):
        lo = max(start, int(segment.get("start_frame", 0)))
        hi = min(stop - 1, int(segment.get("end_frame", original_frames - 1)))
        if lo > hi:
            continue
        segment = dict(segment)
        segment["start_frame"] = lo - start
        segment["end_frame"] = hi - start
        segment["segment_index"] = len(segments)
        segment["start_sec"] = segment["start_frame"] / fps
        segment["end_sec"] = segment["end_frame"] / fps
        segments.append(segment)
    if "segments" in record:
        record["segments"] = segments
    return record


def trim_dataset(source, destination, args):
    source = source.expanduser().resolve(strict=True)
    destination = destination.expanduser().resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("输入和输出目录不能相同或互相嵌套")
    if destination.exists():
        raise FileExistsError(f"输出目录已存在：{destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)

    metadata = source / "meta"
    info = json.loads((metadata / "info.json").read_text())
    episodes = read_jsonl(metadata / "episodes.jsonl")
    pose_feature, pose_names = select_pose_feature(info)
    fps = float(info["fps"])
    video_keys = [key for key, feature in info["features"].items() if feature.get("dtype") == "video"]
    subtasks = {int(row["episode_index"]): row for row in read_jsonl(metadata / "subtasks.jsonl")
                if "episode_index" in row}

    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temporary:
        staged = Path(temporary) / destination.name
        shutil.copytree(source / "meta", staged / "meta")
        output_episodes = []
        total_frames = 0
        for output_episode, row in enumerate(episodes):
            episode_index = int(row["episode_index"])
            relative = info["data_path"].format(
                episode_chunk=episode_index // int(info.get("chunks_size", 1000)),
                episode_index=episode_index,
            )
            table = pq.read_table(source / relative)
            if len(table) != int(row["length"]):
                raise ValueError(f"Episode 帧数和 parquet 行数不符：{relative}")
            if table.schema.get_field_index(pose_feature) < 0:
                raise ValueError(f"Parquet 缺少位姿字段 {pose_feature}：{relative}")
            pose = np.asarray(table[pose_feature].combine_chunks().to_pylist(), dtype=np.float64)
            count = len(table)
            head = detect_cut(pose, pose_names, args) if args.trim_static_prefix else 0
            tail = detect_cut(pose, pose_names, args, reverse=True) if args.trim_static_suffix else 0
            start, stop = trim_bounds(count, head, tail)
            table = table.slice(start, stop - start)
            if table.schema.get_field_index("frame_index") < 0:
                raise ValueError(f"Parquet 缺少 frame_index：{relative}")
            frame_index = table.schema.get_field_index("frame_index")
            episode_field = table.schema.get_field_index("episode_index")
            global_index = table.schema.get_field_index("index")
            if min(frame_index, episode_field, global_index) < 0:
                raise ValueError(f"Parquet 缺少 frame_index、episode_index 或 index：{relative}")
            table = table.set_column(frame_index, table.schema.field(frame_index),
                                     pa.array(np.arange(stop-start), type=table.schema.field(frame_index).type))
            table = table.set_column(episode_field, table.schema.field(episode_field),
                                     pa.array(np.full(stop-start, output_episode), type=table.schema.field(episode_field).type))
            table = table.set_column(global_index, table.schema.field(global_index),
                                     pa.array(np.arange(total_frames, total_frames+stop-start), type=table.schema.field(global_index).type))
            timestamp_index = table.schema.get_field_index("timestamp")
            if timestamp_index >= 0:
                timestamps = np.asarray(table["timestamp"].to_numpy(), dtype=np.float64)
                timestamps -= timestamps[0]
                table = table.set_column(timestamp_index, table.schema.field(timestamp_index),
                                         pa.array(timestamps, type=table.schema.field(timestamp_index).type))

            for field in ("subtask_start_frame", "subtask_end_frame"):
                field_index = table.schema.get_field_index(field)
                if field_index >= 0:
                    values = np.asarray(table[field].to_numpy(), dtype=np.int64)
                    values = np.clip(values - start, 0, stop - start - 1)
                    table = table.set_column(field_index, table.schema.field(field), pa.array(values, type=pa.int64()))

            output_relative = info["data_path"].format(
                episode_chunk=output_episode // int(info.get("chunks_size", 1000)),
                episode_index=output_episode,
            )
            parquet_destination = staged / output_relative
            parquet_destination.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, parquet_destination, compression="zstd")

            output_row = dict(row, episode_index=output_episode, length=stop-start)
            if "from_index" in output_row:
                output_row["from_index"] = total_frames
            if "to_index" in output_row:
                output_row["to_index"] = total_frames + stop - start
            output_episodes.append(output_row)
            record = subtasks.get(episode_index)
            if record is not None:
                subtasks[episode_index] = update_subtask_record(dict(record), start, stop, output_episode, fps)

            for key in video_keys:
                video_relative = info["video_path"].format(
                    episode_chunk=episode_index // int(info.get("chunks_size", 1000)),
                    episode_index=episode_index,
                    video_key=key,
                )
                output_video_relative = info["video_path"].format(
                    episode_chunk=output_episode // int(info.get("chunks_size", 1000)),
                    episode_index=output_episode,
                    video_key=key,
                )
                video_source = source / video_relative
                video_destination = staged / output_video_relative
                if start == 0 and stop == count:
                    video_destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(video_source, video_destination)
                else:
                    trim_video(video_source, video_destination, start, stop, fps)
            total_frames += stop-start
            print(f"{episode_index:06d} → {output_episode:06d} · 保留 {stop-start}/{count} 帧", flush=True)

        info["total_episodes"] = len(output_episodes)
        info["total_frames"] = total_frames
        info["total_videos"] = len(output_episodes) * len(video_keys)
        info["total_chunks"] = (len(output_episodes) + int(info.get("chunks_size", 1000)) - 1) // int(info.get("chunks_size", 1000))
        info["splits"] = {"train": f"0:{len(output_episodes)}"}
        (staged / "meta" / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2))
        write_jsonl(staged / "meta" / "episodes.jsonl", output_episodes)
        if (staged / "meta" / "subtasks.jsonl").is_file():
            write_jsonl(staged / "meta" / "subtasks.jsonl",
                        [subtasks[int(row["episode_index"])] for row in episodes if int(row["episode_index"]) in subtasks])
        (staged / "meta" / "video_references.jsonl").unlink(missing_ok=True)
        staged.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="包含 meta/info.json、data/ 和 videos/ 的 LeRobot 数据集")
    parser.add_argument("--output", type=Path, required=True, help="新 LeRobot 数据集输出目录")
    parser.add_argument("--trim-static-prefix", action="store_true", help="裁去每条 episode 的开头静止帧")
    parser.add_argument("--trim-static-suffix", action="store_true", help="裁去每条 episode 的结尾静止帧")
    detector_options(parser)
    args = parser.parse_args()
    if not args.trim_static_prefix and not args.trim_static_suffix:
        parser.error("至少指定 --trim-static-prefix 或 --trim-static-suffix")
    trim_dataset(args.input, args.output, args)


if __name__ == "__main__":
    main()
