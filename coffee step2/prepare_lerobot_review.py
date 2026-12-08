"""Build the coffee step2 web-review manifest from a LeRobot dataset."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


COMMAND_KEY = 'cartesian_so3_dict.cartesian_pose_command'
ORIGINAL_KEY = 'cartesian_so3_dict.cartesian_pose_original_state'


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path, help='LeRobot root containing meta/, data/ and videos/')
    parser.add_argument('--boundaries', type=Path, required=True, help='detect_boundaries.py JSON output')
    parser.add_argument('--output', type=Path, required=True, help='Directory for web annotations and episodes.jsonl')
    args = parser.parse_args()

    root = args.dataset.resolve()
    output = args.output.resolve()
    info = json.loads((root / 'meta' / 'info.json').read_text())
    episodes = [json.loads(line) for line in (root / 'meta' / 'episodes.jsonl').read_text().splitlines() if line.strip()]
    boundaries = json.loads(args.boundaries.resolve().read_text())
    by_episode = {int(record['episode']): record for record in boundaries}
    action_names = info['features'][COMMAND_KEY]['names']
    feedback_names = info['features'][ORIGINAL_KEY]['names']
    action_index = action_names.index('right_gripper_action_0')
    feedback_index = feedback_names.index('right_gripper_state_0' if 'right_gripper_state_0' in feedback_names
                                          else 'right_gripper_original_state_0')
    fps = float(info['fps'])
    video_key = next((key for key, feature in info['features'].items()
                      if feature.get('dtype') == 'video' and 'head' in key), None)
    if video_key is None:
        video_key = next((key for key, feature in info['features'].items()
                          if feature.get('dtype') == 'video'), None)
    if video_key is None:
        raise ValueError('LeRobot 数据集缺少视频 feature，无法生成视频复核清单')
    records = []

    for episode in episodes:
        index = int(episode['episode_index'])
        length = int(episode['length'])
        parquet_path = root / info['data_path'].format(
            episode_chunk=index // info['chunks_size'], episode_index=index)
        video_path = root / info['video_path'].format(
            episode_chunk=index // info['chunks_size'], episode_index=index,
            video_key=video_key)
        table = pq.read_table(parquet_path)
        command = np.asarray(table[COMMAND_KEY].to_pylist(), dtype=float)[:, action_index]
        original = np.asarray(table[ORIGINAL_KEY].to_pylist(), dtype=float)[:, feedback_index]
        aligned = len(table) == length == len(command) == len(original)
        boundary = by_episode.get(index, {})
        event = boundary.get('selected_event')
        if event and not (0 <= event['open_boundary_index'] < event['regrasp_boundary_index'] < length):
            event = None

        quality_checks = [
            {'name': 'Parquet 帧数与 episodes 元数据一致', 'passed': aligned,
             'detail': f'{len(table)} / {length} 帧'},
            {'name': '头部相机视频存在', 'passed': video_path.is_file(),
             'detail': str(video_path) if video_path.is_file() else '缺少可用相机视频'},
            {'name': '自动检测到有效切分点', 'passed': event is not None,
             'detail': '已找到打开和重新夹取点' if event else '未找到确认的切分点，需人工复核'},
        ]
        if event:
            opening = int(event['open_boundary_index'])
            regrasp = int(event['regrasp_boundary_index'])
            stages = [
                {'start': 0, 'end': opening, 'label': '压粉', 'color': 0},
                {'start': opening, 'end': regrasp, 'label': '布粉', 'color': 5},
                {'start': regrasp, 'end': length, 'label': '安装手柄', 'color': 2},
            ]
            actions = [
                {'start_sec': 0, 'end_sec': opening / fps, 'stage_id': 2, 'action': '压粉'},
                {'start_sec': opening / fps, 'end_sec': regrasp / fps, 'stage_id': 3, 'action': '布粉'},
                {'start_sec': regrasp / fps, 'end_sec': length / fps, 'stage_id': 4, 'action': '安装手柄'},
            ]
        else:
            opening = max(1, length // 3)
            regrasp = min(length - 1, max(opening + 1, (2 * length) // 3))
            suggested_cuts = [opening, regrasp]
            stages = [
                {'start': 0, 'end': opening, 'label': '压粉', 'color': 0},
                {'start': opening, 'end': regrasp, 'label': '布粉', 'color': 5},
                {'start': regrasp, 'end': length, 'label': '安装手柄', 'color': 2},
            ]
            actions = [
                {'start_sec': 0, 'end_sec': opening / fps, 'stage_id': 2, 'action': '压粉'},
                {'start_sec': opening / fps, 'end_sec': regrasp / fps, 'stage_id': 3, 'action': '布粉'},
                {'start_sec': regrasp / fps, 'end_sec': length / fps, 'stage_id': 4, 'action': '安装手柄'},
            ]

        annotation = {
            'dataset': root.parent.name,
            'episode': index,
            'frames': length,
            'split_method': 'step2',
            'cut_track': '摩擦检测',
            'cut_count': 2,
            'stage_labels': ['2 · 压粉','3 · 布粉','4 · 安装手柄'],
            'gripper_plot': {'fps': fps, 'action': command.tolist(), 'feedback': original.tolist()},
            'selected_event': event,
            'suggested_cuts': suggested_cuts if not event else None,
            'stage_tracks': {'摩擦检测': stages},
            'actions': actions,
            'quality_checks': quality_checks,
        }
        annotation_path = output / 'annotations' / f'episode_{index:06d}.json'
        write_json(annotation_path, annotation)
        review_required = any(not check['passed'] for check in quality_checks)
        records.append({
            'batch': root.parent.name,
            'episode_index': index,
            'video': str(video_path) if video_path.is_file() else None,
            'annotation': str(annotation_path),
            'review_required': review_required,
            'state': 'done' if video_path.is_file() and aligned else 'failed',
            'is_episode_success': episode.get('is_episode_success'),
        })

    manifest = output / 'episodes.jsonl'
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(''.join(json.dumps(record, ensure_ascii=False) + '\n' for record in records))
    print(json.dumps({'episodes': len(records), 'videos': sum(bool(r['video']) for r in records),
                      'review_required': sum(r['review_required'] for r in records),
                      'manifest': str(manifest)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
