"""Export reviewed Step2 or Step4 LeRobot datasets with per-frame subtask labels."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shutil
import tempfile

STEP2_LABELS = [
    {'stage_id': i, 'subtask_index': i, 'label_zh': zh, 'name': en}
    for i, (zh, en) in enumerate([
        ('压粉', 'Tamp the coffee grounds'),
        ('布粉', 'Distribute the coffee grounds evenly'),
        ('安装手柄', 'Install the portafilter on the espresso machine'),
    ], 2)
]
STEP4_LABELS = [
    {"stage_id": 6, "subtask_index": 6, "label_zh": "拆下并清洗手柄", "name": "Remove and rinse the portafilter"},
    {"stage_id": 7, "subtask_index": 7, "label_zh": "结束清洗并放下手柄", "name": "Finish rinsing and set down the portafilter"},
]


FIELDS = ['subtask_index', 'subtask_start_frame', 'subtask_end_frame', 'subtask_segment_index']
RESULTS = Path(__file__).resolve().parents[1] / 'run_results'
DEFAULT_SOURCE = RESULTS / 'Coffee_top_protafilter_command_state_with_original_state_20261103_v2_annotated'


def lines(file):
    return [json.loads(s) for s in file.read_text().splitlines() if s.strip()]


def write_lines(file, items):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in items))


def values_equal(left, right):
    if isinstance(left, float) and isinstance(right, float):
        return left == right or (math.isnan(left) and math.isnan(right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(values_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(values_equal(a, b) for a, b in zip(left, right))
    return left == right


def parquet_tables_equal(left, right):
    if (not left.schema.equals(right.schema, check_metadata=False)
            or left.schema.metadata != right.schema.metadata):
        return False, ["schema/metadata"]
    mismatched_columns = [
        name
        for name in left.column_names
        if not values_equal(left[name].to_pylist(), right[name].to_pylist())
    ]
    return not mismatched_columns, mismatched_columns


def export_episode(src, dst, info, row, display, manual, output_episode=None, index_offset=None,
                   trim_retreat=False):
    ep, n = row['episode_index'], row['length']
    if display['episode'] != ep:
        raise ValueError(f'Episode alignment mismatch at {src}/{ep}')
    event = manual if manual is not None else display['selected_event']
    cuts = event.get('boundary_indices') if manual is not None else [
        event['open_boundary_index'], event['regrasp_boundary_index']]
    if (not isinstance(cuts, list) or len(cuts) != 2 or type(cuts[0]) is not int
            or type(cuts[1]) is not int or not 0 <= cuts[0] < cuts[1] < n):
        raise ValueError(f'Invalid Step2 boundaries for {src}/episode_{ep:06d}')
    return write_subtask_episode(src, dst, info, row, display['dataset'], display['frames'],
                                cuts, STEP2_LABELS, 'step2', manual, output_episode, index_offset,
                                trim_retreat=trim_retreat)


def write_subtask_episode(src, dst, info, row, batch, frames, cuts, labels, method, manual,
                          output_episode, index_offset, *, trim_retreat=False):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    ep, n = row['episode_index'], row['length']
    relative = info['data_path'].format(episode_chunk=ep // info['chunks_size'], episode_index=ep)
    table = pq.read_table(src / relative)
    if (n != len(table) or n != frames
            or not np.array_equal(table['frame_index'].to_numpy(), np.arange(n))
            or not np.all(table['episode_index'].to_numpy() == ep)):
        raise ValueError(f'Episode alignment mismatch at {src / relative}')
    if trim_retreat:
        from step2_retreat import retreat_frame
        cut = retreat_frame(table, info)
        if cut is not None and cut > cuts[-1]:
            n = cut
            table = table.slice(0, n)
    limits = [0, *cuts, n]
    segments = []
    values = np.empty((4, n), dtype='int64')
    for label, lo, stop in zip(labels, limits[:-1], limits[1:]):
        if lo == stop:
            continue
        seg = len(segments)
        values[:, lo:stop] = np.array([label['stage_id'], lo, stop-1, seg])[:, None]
        segments.append(dict(**label, start_frame=lo, end_frame=stop-1, segment_index=seg,
                             start_sec=lo/info['fps'], end_sec=stop/info['fps']))
    out = table
    for field, column in zip(FIELDS, values):
        index = table.schema.get_field_index(field)
        if index < 0:
            out = out.append_column(field, pa.array(column, type=pa.int64()))
        else:
            if table.schema.field(index).type != pa.int64():
                raise ValueError(f'Unexpected type for subtask field {field}')
            out = out.set_column(index, table.schema.field(index), pa.array(column, type=pa.int64()))
    output_episode = ep if output_episode is None else output_episode
    index_offset = int(table['index'][0].as_py()) if index_offset is None else index_offset
    for field, column in (
        ('episode_index', np.full(n, output_episode, dtype='int64')),
        ('index', np.arange(index_offset, index_offset + n, dtype='int64')),
    ):
        field_index = out.schema.get_field_index(field)
        if field_index < 0 or out.schema.field(field_index).type != pa.int64():
            raise ValueError(f'Unexpected or missing LeRobot index field {field}')
        out = out.set_column(field_index, out.schema.field(field_index), pa.array(column, type=pa.int64()))
    output_relative = info['data_path'].format(
        episode_chunk=output_episode // info['chunks_size'], episode_index=output_episode)
    dest = dst / output_relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(out.schema.metadata or {})
    if b'huggingface' in metadata:
        hf = json.loads(metadata[b'huggingface'])
        for field in FIELDS:
            hf['info']['features'][field] = {'dtype': 'int64', '_type': 'Value'}
        metadata[b'huggingface'] = json.dumps(hf).encode()
        out = out.replace_schema_metadata(metadata)
    pq.write_table(out, dest, compression='zstd')
    back = pq.read_table(dest)
    matches, mismatched_columns = parquet_tables_equal(out, back)
    if not matches:
        columns = ', '.join(mismatched_columns)
        raise ValueError(f'Parquet round-trip mismatch at {dest}; differing columns: {columns}')
    record = dict(batch=batch, episode_index=output_episode,
                source_episode_index=ep, frames=n, split_method=method,
                cut_indices=cuts, segments=segments,
                boundary_source='manual' if manual is not None else 'automatic',
                manual_revision=manual['revision'] if manual is not None else None)
    if trim_retreat:
        record.update(source_frames=frames, retreat_frame=n if n < frames else None)
    return record


def write_video_prefix(source, destination, length, fps):
    import av
    from itertools import islice

    with av.open(str(source)) as reader, av.open(str(destination), 'w') as writer:
        stream = reader.streams.video[0]
        if not stream.has_b_frames:
            # With no frame reordering, the first N MP4 samples form a decodable prefix.
            output = writer.add_stream_from_template(stream)
            count = 0
            for packet in reader.demux(stream):
                if packet.dts is None:
                    continue
                packet.stream = output
                writer.mux(packet)
                count += 1
                if count == length:
                    break
        else:
            output = writer.add_stream(stream.codec_context.name, rate=stream.average_rate)
            output.width, output.height = stream.width, stream.height
            output.pix_fmt = stream.codec_context.format.name
            for frame in islice(reader.decode(stream), length):
                for packet in output.encode(frame):
                    writer.mux(packet)
            for packet in output.encode():
                writer.mux(packet)
    with av.open(str(destination)) as reader:
        stream = reader.streams.video[0]
        if stream.frames != length or abs(float(stream.average_rate) - fps) > 0.01:
            raise ValueError(f'裁剪后的视频帧数或帧率不匹配：{source}')


def write_videos(src, dst, info, episodes, episode_map=None, trimmed_lengths=None):
    episode_map = episode_map or {episode['episode_index']: episode['episode_index'] for episode in episodes}
    template = info['video_path']
    video_keys = [k for k,v in info['features'].items() if v['dtype'] == 'video']
    reference_file = src/'meta/video_references.jsonl'
    if trimmed_lengths or not reference_file.is_file():
        copied = 0
        for episode in episodes:
            ep = episode['episode_index']
            output_episode = episode_map[ep]
            for key in video_keys:
                source_relative = template.format(episode_chunk=ep//info['chunks_size'],
                                                  episode_index=ep, video_key=key)
                output_relative = template.format(episode_chunk=output_episode//info['chunks_size'],
                                                  episode_index=output_episode, video_key=key)
                source_video = src/source_relative
                destination_video = dst/output_relative
                if not source_video.is_file():
                    raise ValueError(f'Missing local video at {source_video}')
                destination_video.parent.mkdir(parents=True, exist_ok=True)
                if trimmed_lengths and ep in trimmed_lengths:
                    write_video_prefix(source_video, destination_video, trimmed_lengths[ep], info['fps'])
                else:
                    destination_video.symlink_to(source_video.resolve())
                copied += 1
        return copied
    refs = lines(reference_file)
    expected = {(ep['episode_index'], k) for ep in episodes for k in video_keys}
    prefixes = set()
    output_refs = []
    for ref in refs:
        ep, key = ref['episode_index'], ref['video_key']
        if ep not in episode_map:
            continue
        expected.remove((ep, key))
        relative = template.format(episode_chunk=ep//info['chunks_size'], episode_index=ep, video_key=key)
        uri = ref['source_uri']
        if not uri.startswith('ks3://') or not uri.endswith('/' + relative):
            raise ValueError(f'Invalid video reference for {ep} {key}')
        prefixes.add(uri[:-len(relative)])
        output_refs.append(dict(ref, uri=uri, storage='external_uri', episode_index=episode_map[ep]))
    if expected or len(prefixes) != 1 or len(refs) != info['total_videos']:
        raise ValueError(f'Incomplete video references at {src}')
    info['video_path'] = prefixes.pop() + template
    write_lines(dst/'meta/video_references.jsonl', output_refs)
    return len(output_refs)


def write_dataset_metadata(src, dst, info, output_episodes, total_frames, video_count, labels, records):
    info['total_episodes'] = len(output_episodes)
    info['total_frames'] = total_frames
    info['total_videos'] = video_count
    info['total_chunks'] = (len(output_episodes) + info['chunks_size'] - 1) // info['chunks_size']
    info['splits'] = {'train': f'0:{len(output_episodes)}'}
    for field in FIELDS:
        info['features'].setdefault(field, {'dtype': 'int64', 'shape': [1], 'names': None})
    (dst/'meta/info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2))
    shutil.copy2(src/'meta'/'tasks.jsonl', dst/'meta'/'tasks.jsonl')
    write_lines(dst/'meta'/'episodes.jsonl', output_episodes)
    write_lines(dst/'meta/subtask.jsonl', labels)
    write_lines(dst/'meta/subtasks.jsonl', records)


def build(source, manifest, state_dir, out, trash_file=None, trim_retreat=False):
    listing = lines(manifest)
    all_by_key = {(r['batch'], r.get('episode_index', r.get('episode'))): r for r in listing}
    if not all_by_key or len(listing) != len(all_by_key):
        raise ValueError('Empty manifest or duplicate episodes')
    manual_file = state_dir/'manual_boundaries.json'
    manual = json.loads(manual_file.read_text()) if manual_file.is_file() else {}
    manifest_keys = {f"{batch}:{episode}" for batch, episode in all_by_key}
    manual = {key: value for key, value in manual.items() if key in manifest_keys}
    trash_file = Path(trash_file) if trash_file else state_dir/'trash.json'
    trash = json.loads(trash_file.read_text()) if trash_file.is_file() else {}
    skipped_rows = [row for row in listing
                    if f"{row['batch']}:{row.get('episode_index', row.get('episode'))}" in trash]
    for row in skipped_rows:
        manual.pop(f"{row['batch']}:{row.get('episode_index', row.get('episode'))}", None)
    listing = [row for row in listing
               if f"{row['batch']}:{row.get('episode_index', row.get('episode'))}" not in trash]
    if not listing:
        raise ValueError('所有 episode 都在垃圾箱中，没有可导出的数据')
    by_key = {(r['batch'], r.get('episode_index', r.get('episode'))): r for r in listing}
    if len(by_key) != len(listing):
        raise ValueError('Duplicate episodes in export manifest')
    needs_review = []
    expected_labels = STEP2_LABELS
    for row in listing:
        batch = row['batch']
        episode = row.get('episode_index', row.get('episode'))
        annotation = json.loads((manifest.parent / row['annotation']).read_text())
        if annotation.get('selected_event') is None and f'{batch}:{episode}' not in manual:
            needs_review.append(f'{batch}/episode_{int(episode):06d}')
    if needs_review:
        examples = ', '.join(needs_review[:8])
        suffix = '…' if len(needs_review) > 8 else ''
        raise ValueError(f'{len(needs_review)} 个 episode 没有自动切点或已保存的人工切点，请先在网页中设置并保存：{examples}{suffix}')
    records = []
    videos = 0
    batches = sorted({r['batch'] for r in listing})
    for batch in batches:
        src = source/batch/'lerobot_so3_data_30hz'
        dst = out/src.name if len(batches) == 1 else out/batch/src.name
        info = json.loads((src/'meta/info.json').read_text())
        episodes = lines(src/'meta/episodes.jsonl')
        (dst/'meta').mkdir(parents=True)
        if len(episodes) != info['total_episodes']:
            raise ValueError(f'Batch episode count mismatch at {batch}')
        source_indices = {episode['episode_index'] for episode in episodes}
        manifest_indices = {episode for name, episode in all_by_key if name == batch}
        if source_indices != manifest_indices:
            raise ValueError(f'Manifest episode list mismatch at {batch}')
        retained = [episode for episode in episodes
                    if (batch, episode['episode_index']) in by_key]
        episode_map = {episode['episode_index']: output_index
                       for output_index, episode in enumerate(retained)}
        batch_records = []
        output_episodes = []
        trimmed_lengths = {}
        index_offset = 0
        for episode in retained:
            ep = episode['episode_index']
            row = by_key.pop((batch, ep))
            display = json.loads((manifest.parent/row['annotation']).read_text())
            if display['dataset'] != batch or display['gripper_plot']['fps'] != info['fps']:
                raise ValueError(f'Mismatched annotation {batch}/{ep}')
            output_episode = episode_map[ep]
            record = export_episode(src, dst, info, episode, display, manual.pop(f'{batch}:{ep}', None),
                                    output_episode, index_offset, trim_retreat=trim_retreat)
            batch_records.append(record)
            length = record['frames']
            if length < episode['length']:
                trimmed_lengths[ep] = length
            output_episodes.append(dict(episode, episode_index=output_episode, length=length))
            index_offset += length
        batch_videos = write_videos(src, dst, info, retained, episode_map, trimmed_lengths)
        videos += batch_videos
        write_dataset_metadata(src, dst, info, output_episodes, index_offset, batch_videos,
                               expected_labels, batch_records)
        records.extend(batch_records)
    if by_key or manual:
        raise ValueError('Unmatched episode or manual edit')
    write_lines(out/'meta/subtask.jsonl', expected_labels)
    write_lines(out/'meta/subtasks.jsonl', records)
    summary = dict(episodes=len(records), frames=sum(r['frames'] for r in records),
                   manual=sum(r['boundary_source']=='manual' for r in records), video_references=videos,
                   skipped_trashed=len(skipped_rows),
                   split_method='step2', source_dataset=str(source.resolve()), labels=expected_labels)
    counts = Counter()
    for r in records:
        for s in r['segments']:
            counts[s['stage_id']] += s['end_frame'] - s['start_frame'] + 1
    summary['frames_per_stage'] = dict(counts)
    if trim_retreat:
        summary['trimmed_episodes'] = sum(r['retreat_frame'] is not None for r in records)
        summary['trimmed_frames'] = sum(r['source_frames'] - r['frames'] for r in records)
    (out/'export.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def export_step2(args):
    args.exports.mkdir(parents=True, exist_ok=True)
    if args.name and Path(args.name).name != args.name:
        raise ValueError('--name must be a directory name, not a path')
    if args.name:
        base_name = args.name
    else:
        batches = sorted({str(row['batch']) for row in lines(args.manifest) if row.get('batch')})
        source_name = Path(batches[0]).name if len(batches) == 1 else args.source.name
        base_name = source_name + '_step2'
    version = base_name
    suffix = 2
    while (args.exports / version).exists():
        version = f'{base_name}_{suffix:02d}'
        suffix += 1
    with tempfile.TemporaryDirectory(dir=args.exports) as tmp:
        staging = Path(tmp)/version
        report = build(args.source, args.manifest, args.state_dir or args.manifest.parent/'review_state',
                       staging, args.trash_file, trim_retreat=args.trim_retreat)
        staging.rename(args.exports/version)
    print(json.dumps(dict(**report, path=str((args.exports/version).resolve()))))


def export_step4(args):
    source = args.source.resolve()
    manifest = args.manifest.resolve()
    state_dir = (args.state_dir or manifest.parent / "review_state").resolve()
    edits_path = state_dir / "manual_boundaries.json"
    edits = json.loads(edits_path.read_text()) if edits_path.is_file() else {}
    trash_path = args.trash_file or state_dir / "trash.json"
    trash = json.loads(trash_path.read_text()) if trash_path.is_file() else {}
    rows = lines(manifest)
    info = json.loads((source / "meta" / "info.json").read_text())
    episodes = lines(source / "meta" / "episodes.jsonl")
    by_index = {int(row["episode_index"]): row for row in rows}
    if len(by_index) != len(rows) or set(by_index) != {int(item["episode_index"]) for item in episodes}:
        raise ValueError("复核清单必须与 LeRobot episodes 完整对应")

    batch = source.parent.name
    if any(row["batch"] != batch for row in rows):
        raise ValueError(f"复核清单的批次与源数据集不匹配：{batch}")
    retained_episodes = [episode for episode in episodes
                         if f"{by_index[int(episode['episode_index'])]['batch']}:{int(episode['episode_index'])}" not in trash]
    if not retained_episodes:
        raise ValueError("所有 episode 都在垃圾箱中，没有可导出的数据")
    cuts = {}
    for index, row in by_index.items():
        if f"{row['batch']}:{index}" in trash:
            continue
        saved = edits.get(f"{row['batch']}:{index}")
        cut = saved["frame"] if saved else row.get("reference_cut")
        if cut is None and not saved:
            cut = row.get("suggested_cut")
        if type(cut) is not int or not 0 < cut < int(row["frames"]):
            raise ValueError(f"Episode {index} 缺少有效 lift-onset 切点，请先在复核网页保存")
        cuts[index] = cut

    output_root = args.output.resolve()
    output_dataset = output_root / "lerobot_so3_data_30hz"
    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError(f"输出目录非空：{output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_root.parent) as temp:
        staging = Path(temp) / "export"
        dst = staging / output_dataset.name
        (dst / "meta").mkdir(parents=True)
        records = []
        output_episodes = []
        episode_map = {}
        total_frames = 0
        for output_index, episode in enumerate(retained_episodes):
            index = episode["episode_index"]
            row = by_index[index]
            saved = edits.get(f"{batch}:{index}")
            record = write_subtask_episode(
                source, dst, info, episode, batch, row["frames"], [cuts[index]], STEP4_LABELS,
                "step4", saved, output_index, total_frames,
            )
            records.append(record)
            output_episodes.append(dict(episode, episode_index=output_index))
            episode_map[index] = output_index
            total_frames += record["frames"]
        videos = write_videos(source, dst, info, retained_episodes, episode_map)
        write_dataset_metadata(source, dst, info, output_episodes, total_frames, videos, STEP4_LABELS, records)
        write_lines(staging / "meta/subtask.jsonl", STEP4_LABELS)
        write_lines(staging / "meta/subtasks.jsonl", records)
        staging.rename(output_root)
    print(json.dumps({"episodes": len(records), "frames": sum(row["frames"] for row in records),
                      "manual_boundaries": sum(row["boundary_source"] == "manual" for row in records),
                      "skipped_trashed": len(episodes) - len(retained_episodes),
                      "path": str(output_dataset)}, ensure_ascii=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='step', required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--manifest', required=True, type=Path, help='Review episodes.jsonl')
    common.add_argument('--state-dir', type=Path, help='Directory with saved manual boundaries')
    common.add_argument('--trash-file', type=Path, help='Review trash JSON')
    step2 = modes.add_parser('step2', parents=[common], help='Export two-cut Step2 annotations')
    step2.add_argument('--source', type=Path, default=DEFAULT_SOURCE, help='Parent of the input batches')
    step2.add_argument('--exports', required=True, type=Path, help='Parent of the new export directory')
    step2.add_argument('--name', help='Name for the exported dataset directory')
    step2.add_argument('--trim-retreat', action='store_true', help='从双手末次回撤起点裁去结尾')
    step2.set_defaults(export=export_step2)
    step4 = modes.add_parser('step4', parents=[common], help='Export one-cut Step4 annotations')
    step4.add_argument('--source', required=True, type=Path, help='Input LeRobot dataset directory')
    step4.add_argument('--output', required=True, type=Path, help='New or empty output directory')
    step4.set_defaults(export=export_step4)
    args = parser.parse_args(argv)
    args.export(args)


if __name__ == '__main__':
    main()
