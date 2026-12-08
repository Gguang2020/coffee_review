#!/usr/bin/env python3
"""Serve a manifest of local videos and annotations for human review."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
import mimetypes
import re
import shutil
import subprocess
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

video_locks = {}
video_locks_guard = threading.Lock()


def prepare_browser_video(source, cache_dir):
    """Transcode MPEG-4 Part 2 to H.264 for browsers that cannot decode it."""
    import av

    source = Path(source)
    with av.open(str(source)) as input_video:
        input_stream = input_video.streams.video[0]
        if input_stream.codec_context.name == 'h264':
            return source
        rate = input_stream.average_rate or 30
        width, height = input_stream.width, input_stream.height

    cache_key = sha256(f'h264-ultrafast-crf32:{source.resolve()}:{source.stat().st_size}:{source.stat().st_mtime_ns}'.encode()).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f'{cache_key}.mp4'
    with video_locks_guard:
        lock = video_locks.setdefault(target, threading.Lock())
    with lock:
        if target.is_file():
            return target
        temporary = target.with_name(target.stem + '.tmp.mp4')
        try:
            time_base = Fraction(1, 1) / rate
            with av.open(str(source)) as input_video:
                input_stream = input_video.streams.video[0]
                with av.open(str(temporary), mode='w', format='mp4', options={'movflags': 'faststart'}) as output_video:
                    output_stream = output_video.add_stream('libx264', rate=rate)
                    output_stream.width = width
                    output_stream.height = height
                    output_stream.pix_fmt = 'yuv420p'
                    output_stream.time_base = time_base
                    output_stream.options = {'preset': 'ultrafast', 'crf': '32'}
                    for index, frame in enumerate(input_video.decode(input_stream)):
                        frame = frame.reformat(format='yuv420p')
                        frame.pts = index
                        frame.time_base = time_base
                        for packet in output_stream.encode(frame):
                            output_video.mux(packet)
                    for packet in output_stream.encode():
                        output_video.mux(packet)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        return target


def read_manifest(path, root, lazy_video=False):
    text = path.read_text()
    rows = json.loads(text) if path.suffix == '.json' else [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(rows, list):
        raise ValueError('manifest must contain a list of records')
    normalized, keys = [], set()
    for row in rows:
        batch = row['batch']
        episode = row.get('episode_index', row.get('episode'))
        if not isinstance(batch, str) or type(episode) is not int:
            raise ValueError('batch must be text and episode must be an integer')
        key = (batch, episode)
        if key in keys:
            raise ValueError(f'duplicate episode: {key}')
        keys.add(key)
        item = dict(row, episode_index=episode)
        errors = []
        for field in ('video', 'annotation'):
            value = row.get(field)
            if value:
                value = Path(value).expanduser()
                value = (root / value).resolve() if not value.is_absolute() else value.resolve()
            if not value or not (value.is_file() or (field == "video" and lazy_video and row.get("video_source_uri"))):
                errors.append(f'missing {field}: {value or "not provided"}')
                value = None
            item[field] = value
        item['state'] = row.get('state', 'done')
        item['failed'] = item['state'] == 'failed' or bool(errors)
        item['error'] = '; '.join(filter(None, [str(row.get('error') or ''), *errors]))
        normalized.append(item)
    return normalized


def available_datasets(datasets_root, split_cache_dir=None):
    if not datasets_root or not datasets_root.is_dir():
        return []
    result = []
    direct_lerobot = datasets_root / 'lerobot_so3_data_30hz'
    candidates = ([datasets_root] if (direct_lerobot / 'meta' / 'info.json').is_file()
                  else sorted(datasets_root.iterdir(), key=lambda path: path.name.lower()))
    for candidate in candidates:
        lerobot_root = candidate / 'lerobot_so3_data_30hz'
        info_path = lerobot_root / 'meta' / 'info.json'
        episodes_path = lerobot_root / 'meta' / 'episodes.jsonl'
        if not candidate.is_dir() or not info_path.is_file() or not episodes_path.is_file():
            continue
        try:
            info = json.loads(info_path.read_text())
            cache_key = sha256(str(lerobot_root.resolve()).encode()).hexdigest()[:20]
            cached_review = (split_cache_dir / cache_key / 'review' / 'episodes.jsonl'
                             if split_cache_dir else None)
            cached_boundaries = split_cache_dir / cache_key / 'boundaries.json' if split_cache_dir else None
            legacy_review = candidate / 'coffee_step2_review' / 'episodes.jsonl'
            legacy_boundaries = candidate / 'coffee_step2_boundaries.json'
            expected_episodes = {json.loads(line)['episode_index'] for line in episodes_path.read_text().splitlines()
                                 if line.strip()}
            cached_ready = bool(cached_review and cached_boundaries
                                and split_artifacts_valid(cached_boundaries, cached_review,
                                                          candidate.name, expected_episodes))
            step2_ready = bool(cached_ready or (legacy_review.is_file() and legacy_boundaries.is_file()))
            result.append({'name': candidate.name, 'path': str(candidate.resolve()),
                           'episodes': info.get('total_episodes', 0),
                           'frames': info.get('total_frames', 0), 'step2_ready': step2_ready})
        except (OSError, json.JSONDecodeError):
            continue
    return result


def split_artifacts_valid(report, manifest, batch, expected_episodes):
    try:
        split_rows = json.loads(report.read_text())
        manifest_rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
        if not isinstance(split_rows, list) or len(split_rows) != len(expected_episodes):
            return False
        if any('selection_rule' not in row
               or row.get('rules', {}).get('confirmed_regrasp_state_lt') != 60.0
               or row.get('rules', {}).get('fully_open_command_lt') != 6.0
               or row.get('rules', {}).get('minimum_regrasp_command_gt') != 6.5
               or row.get('rules', {}).get('prior_grasp_original_state_lt') != 50.0
               or row.get('rules', {}).get('minimum_stable_open_frames') != 6
               or row.get('rules', {}).get('maximum_regrasp_search_sec') != 8.0
               or row.get('rules', {}).get('max_regrasp_advance_frames') != 40
               or row.get('rules', {}).get('minimum_command_rise_in_1s') != 10.0
               for row in split_rows):
            return False
        if len(manifest_rows) != len(expected_episodes):
            return False
        split_indices = {row['episode'] for row in split_rows}
        manifest_indices = {row.get('episode_index', row.get('episode')) for row in manifest_rows}
        if split_indices != expected_episodes or manifest_indices != expected_episodes:
            return False
        for row in manifest_rows:
            if row['batch'] != batch:
                return False
            annotation = Path(row['annotation']).expanduser()
            if not annotation.is_absolute():
                annotation = manifest.parent / annotation
            if not annotation.is_file():
                episode = row.get('episode_index', row.get('episode'))
                repaired_annotation = manifest.parent / 'annotations' / f'episode_{episode:06d}.json'
                if repaired_annotation.is_file():
                    annotation = repaired_annotation
            if not annotation.is_file():
                return False
        return True
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        return False


def rebase_review_manifest(lerobot_root, review_dir, manifest):
    info = json.loads((lerobot_root / 'meta' / 'info.json').read_text())
    records = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    video_keys = [key for key, feature in info['features'].items()
                  if feature.get('dtype') == 'video']
    video_key = next((key for key in video_keys if 'head' in key),
                     video_keys[0] if video_keys else None)
    if not video_key:
        raise ValueError('LeRobot 数据集缺少视频 feature，无法加载视频复核')
    changed = False
    for row in records:
        episode = row.get('episode_index', row.get('episode'))
        annotation = review_dir / 'annotations' / f'episode_{episode:06d}.json'
        if not annotation.is_file():
            existing_annotation = Path(row.get('annotation') or '').expanduser()
            if not existing_annotation.is_file():
                raise ValueError(f'切分标注文件缺失：{annotation}')
            annotation = existing_annotation
        if Path(row.get('annotation', '')).resolve() != annotation.resolve():
            row['annotation'] = str(annotation)
            changed = True
        video = (lerobot_root / info['video_path'].format(
            episode_chunk=episode // info['chunks_size'], episode_index=episode,
            video_key=video_key) if video_key else None)
        if video and video.is_file():
            if Path(row.get('video') or '').resolve() != video.resolve():
                row['video'] = str(video)
                changed = True
        elif row.get('video') is not None:
            row['video'] = None
            changed = True
    if changed:
        temporary = manifest.with_suffix('.jsonl.tmp')
        temporary.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in records))
        temporary.replace(manifest)


def create_server(manifest, root, state_dir, host, port, title, prepare_video=None, export_job=None, exports_dir=None,
                  split_results=None, video_cache_dir=Path('/tmp/coffee_step2_browser_video'),
                  datasets_root=None, split_cache_dir=Path('/tmp/coffee_step2_datasets')):
    rows = read_manifest(manifest, root, lazy_video=prepare_video is not None) if manifest else []
    lookup = {(r['batch'], r['episode_index']): r for r in rows}
    state_dir.mkdir(parents=True, exist_ok=True)
    split_cache_dir.mkdir(parents=True, exist_ok=True)
    if exports_dir:
        exports_dir.mkdir(parents=True, exist_ok=True)
    datasets_root_state = {'path': datasets_root}
    exports_dir_state = {'path': exports_dir, 'fixed': exports_dir is not None}
    active_dataset = {'path': None, 'manifest': manifest, 'split_results': split_results,
                      'state_dir': state_dir, 'trash_file': state_dir / 'trash.json', 'method': 'step2'}
    upload_job = {'status': 'idle', 'dataset': None, 'path': None,
                  'destination': None, 'output': [], 'error': None}

    def state_file():
        return active_dataset['state_dir'] / 'reviews.json'

    def boundary_file():
        return active_dataset['state_dir'] / 'manual_boundaries.json'

    def trash_file():
        return active_dataset['trash_file']

    def boundaries():
        path = boundary_file()
        return json.loads(path.read_text()) if path.exists() else {}

    def trashed():
        path = trash_file()
        return json.loads(path.read_text()) if path.exists() else {}

    export_lock = threading.Lock()
    upload_lock = threading.Lock()
    split_lock = threading.Lock()
    lock = threading.Lock()

    def load():
        path = state_file()
        saved = json.loads(path.read_text()) if path.exists() else {}
        dataset_path = active_dataset['path']
        if dataset_path and active_dataset['method'] == 'step2':
            legacy_file = dataset_path / 'coffee_step2_review' / 'episodes_review' / 'reviews.json'
            if legacy_file.is_file():
                saved = {**json.loads(legacy_file.read_text()), **saved}
        return saved

    def episode_retreat(source, info, episode):
        import pyarrow.parquet as pq
        from step2_retreat import POSE_KEY, retreat_frame

        path = source / info['data_path'].format(
            episode_chunk=episode // info['chunks_size'], episode_index=episode)
        table = pq.read_table(path, columns=[POSE_KEY])
        return retreat_frame(table, info)

    def run_export(trim_retreat=False):
        if export_job:
            if trim_retreat:
                raise ValueError('请在本地 LeRobot 数据集复核页导出回撤裁剪')
            return export_job()
        current_root = datasets_root_state['path']
        if not active_dataset['path'] or not active_dataset['manifest']:
            raise ValueError('请先选择数据集并运行一键切分')
        current_exports = (exports_dir_state['path'] if exports_dir_state['fixed'] else
                           active_dataset['path'].parent)
        if not current_exports:
            raise ValueError('无法确定导出目录')
        script = Path(__file__).resolve().parents[1] / 'export_lerobot_with_subtasks.py'
        command = [sys.executable, str(script), 'step2', '--source', str(current_root),
                   '--manifest', str(active_dataset['manifest']), '--state-dir', str(active_dataset['state_dir']),
                   '--trash-file', str(active_dataset['trash_file']), '--exports', str(current_exports),
                   '--name', f"{active_dataset['path'].name}_step2"]
        if trim_retreat:
            command.append('--trim-retreat')
        result = subprocess.run(command, capture_output=True, text=True, timeout=7200)
        if result.returncode:
            detail = result.stderr.strip() or result.stdout.strip() or 'LeRobot 导出失败'
            raise RuntimeError(detail[-2000:])
        return json.loads(result.stdout)

    def latest_export():
        dataset_path = active_dataset['path']
        if not dataset_path:
            return None
        candidates = list(dataset_path.parent.glob(f'{dataset_path.name}_step2*'))
        candidates.extend(dataset_path.glob('coffee_step2_annotated_*'))
        candidates = [path for path in candidates
                      if (path / 'lerobot_so3_data_30hz' / 'meta' / 'info.json').is_file()]
        return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None

    def append_upload_output(line):
        with upload_lock:
            upload_job['output'].append(line.rstrip())
            upload_job['output'] = upload_job['output'][-30:]

    def upload_process(export_path, destination):
        script = Path(__file__).with_name('upload_lerobot_to_ks3.py')
        command = [sys.executable, str(script), '--dataset',
                   str(export_path / 'lerobot_so3_data_30hz'), '--destination',
                   destination.rstrip('/') + '/lerobot_so3_data_30hz/']
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        for line in process.stdout:
            append_upload_output(line)
        return process.wait()

    def run_upload(export_path, destination):
        try:
            return_code = upload_process(export_path, destination)
            with upload_lock:
                upload_job['status'] = 'completed' if return_code == 0 else 'failed'
                upload_job['error'] = None if return_code == 0 else '\n'.join(upload_job['output'][-5:])
        except (OSError, ValueError) as exc:
            with upload_lock:
                upload_job['status'] = 'failed'
                upload_job['error'] = str(exc)

    class Handler(BaseHTTPRequestHandler):
        def json_response(self, value, code=200):
            data = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            if self.path == '/api/upload':
                if not active_dataset['path']:
                    self.json_response({'error': '请先加载 LeRobot 数据集'}, 400)
                    return
                export_path = latest_export()
                if not export_path:
                    self.json_response({'error': '当前数据集还没有已完成的导出结果'}, 400)
                    return
                destination = (f"ks3://stardust/ks3-regular/gg/data/"
                               f"{active_dataset['path'].name}/{export_path.name}/")
                with upload_lock:
                    if upload_job['status'] == 'running':
                        self.json_response({'error': '已有 KS3 上传任务正在运行'}, 409)
                        return
                    upload_job.update(status='running', dataset=active_dataset['path'].name,
                                      path=str(export_path), destination=destination,
                                      output=[], error=None)
                threading.Thread(target=run_upload, args=(export_path, destination), daemon=True).start()
                self.json_response({'status': 'running', 'path': str(export_path),
                                    'destination': destination})
                return
            if self.path == '/api/split':
                current_root = datasets_root_state['path']
                if not current_root:
                    self.json_response({'error': '服务未配置 LeRobot 数据集根目录'}, 400)
                    return
                if not split_lock.acquire(blocking=False):
                    self.json_response({'error': '已有切分任务正在运行'}, 409)
                    return
                try:
                    size = int(self.headers.get('Content-Length', 0))
                    if not 0 < size <= 8192:
                        raise ValueError('无效的请求')
                    data = json.loads(self.rfile.read(size))
                    selected = Path(data['dataset']).expanduser().resolve()
                    selected.relative_to(current_root)
                    if data.get('method', 'step2') != 'step2':
                        raise ValueError('当前只支持 Step2 切分')
                    lerobot_root = selected / 'lerobot_so3_data_30hz'
                    if not (lerobot_root / 'meta' / 'info.json').is_file():
                        raise ValueError('所选目录不是有效的 LeRobot 数据集')
                    info = json.loads((lerobot_root / 'meta' / 'info.json').read_text())
                    if not any(feature.get('dtype') == 'video'
                               for feature in info.get('features', {}).values()):
                        raise ValueError('LeRobot 数据集缺少视频 feature，无法切分和复核')
                    key = sha256(str(lerobot_root).encode()).hexdigest()[:20]
                    output_dir = split_cache_dir / key
                    report = output_dir / 'boundaries.json'
                    review_dir = output_dir / 'review'
                    new_manifest = review_dir / 'episodes.jsonl'
                    source_episodes = [json.loads(line) for line in
                                       (lerobot_root / 'meta' / 'episodes.jsonl').read_text().splitlines()
                                       if line.strip()]
                    expected_episodes = {episode['episode_index'] for episode in source_episodes}
                    force = bool(data.get('force'))
                    reused = (not force and
                              split_artifacts_valid(report, new_manifest, selected.name, expected_episodes))
                    if not reused and not force:
                        legacy_manifest = selected / 'coffee_step2_review' / 'episodes.jsonl'
                        legacy_report = selected / 'coffee_step2_boundaries.json'
                        if legacy_manifest.is_file() and legacy_report.is_file():
                            info = json.loads((lerobot_root / 'meta' / 'info.json').read_text())
                            legacy_rows = [json.loads(line) for line in legacy_manifest.read_text().splitlines()
                                           if line.strip()]
                            video_key = next((name for name, feature in info['features'].items()
                                              if feature.get('dtype') == 'video' and 'head' in name), None)
                            if video_key:
                                for row in legacy_rows:
                                    episode = row.get('episode_index', row.get('episode'))
                                    row['annotation'] = str(selected / 'coffee_step2_review' / 'annotations'
                                                            / f'episode_{episode:06d}.json')
                                    row['video'] = str(lerobot_root / info['video_path'].format(
                                        episode_chunk=episode // info['chunks_size'],
                                        episode_index=episode, video_key=video_key))
                                review_dir.mkdir(parents=True, exist_ok=True)
                                new_manifest.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n'
                                                                for row in legacy_rows))
                                if split_artifacts_valid(legacy_report, new_manifest, selected.name,
                                                         expected_episodes):
                                    shutil.copy2(legacy_report, report)
                                    reused = True
                    if not reused and not data.get('run_if_missing', True):
                        raise ValueError('该数据集还没有有效的切分结果，请点击「一键切分」')
                    if not reused:
                        work_id = uuid4().hex
                        output_dir.parent.mkdir(parents=True, exist_ok=True)
                        staging = output_dir.parent / f'.{output_dir.name}.staging-{work_id}'
                        stage_report = staging / 'boundaries.json'
                        stage_review = staging / 'review'
                        try:
                            detector = Path(__file__).with_name('detect_boundaries.py')
                            prepare = Path(__file__).with_name('prepare_lerobot_review.py')
                            detection = subprocess.run([sys.executable, str(detector), str(lerobot_root),
                                                        '--output', str(stage_report)], capture_output=True,
                                                       text=True, timeout=7200)
                            if detection.returncode:
                                detail = detection.stderr.strip() or detection.stdout.strip() or '自动切分失败'
                                raise RuntimeError(detail[-2000:])
                            preparation = subprocess.run([sys.executable, str(prepare), str(lerobot_root),
                                                          '--boundaries', str(stage_report), '--output', str(stage_review)],
                                                         capture_output=True, text=True, timeout=7200)
                            if preparation.returncode:
                                detail = preparation.stderr.strip() or preparation.stdout.strip() or '复核数据生成失败'
                                raise RuntimeError(detail[-2000:])
                            if not split_artifacts_valid(stage_report, stage_review / 'episodes.jsonl',
                                                         selected.name, expected_episodes):
                                raise RuntimeError('切分结果不完整，episode 清单或标注文件缺失')
                            with lock:
                                for relative in ('review_state', 'review/review_state'):
                                    if (output_dir / relative).is_dir():
                                        shutil.copytree(output_dir / relative, staging / relative, dirs_exist_ok=True)
                                if (output_dir / 'trash.json').is_file():
                                    shutil.copy2(output_dir / 'trash.json', staging / 'trash.json')
                                backup = output_dir.parent / f'.{output_dir.name}.backup-{work_id}'
                                moved_old = False
                                try:
                                    if output_dir.exists():
                                        output_dir.rename(backup)
                                        moved_old = True
                                    staging.rename(output_dir)
                                except OSError:
                                    if moved_old and not output_dir.exists():
                                        backup.rename(output_dir)
                                    raise
                                finally:
                                    if backup.exists():
                                        shutil.rmtree(backup)
                            report = output_dir / 'boundaries.json'
                            review_dir = output_dir / 'review'
                            new_manifest = review_dir / 'episodes.jsonl'
                        finally:
                            if staging.exists():
                                shutil.rmtree(staging, ignore_errors=True)
                    rebase_review_manifest(lerobot_root, review_dir, new_manifest)
                    new_rows = read_manifest(new_manifest, review_dir)
                    with lock:
                        rows[:] = new_rows
                        lookup.clear()
                        lookup.update({(row['batch'], row['episode_index']): row for row in rows})
                        active_dataset.update(path=selected, manifest=new_manifest, split_results=report,
                                             method='step2', state_dir=output_dir / 'review_state',
                                             trash_file=split_cache_dir / key / 'trash.json')
                        active_dataset['state_dir'].mkdir(parents=True, exist_ok=True)
                    records = json.loads(report.read_text())
                    counts = {}
                    for record in records:
                        counts[record['state']] = counts.get(record['state'], 0) + 1
                    self.json_response({'dataset': selected.name, 'episodes': len(records),
                                        'states': counts, 'manifest': str(new_manifest),
                                        'reused': reused, 'method': 'step2'})
                except (ValueError, KeyError, TypeError, OSError, RuntimeError,
                        subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
                    self.json_response({'error': str(exc)}, 400)
                finally:
                    split_lock.release()
                return
            if self.path == '/api/datasets-root':
                try:
                    size = int(self.headers.get('Content-Length', 0))
                    if not 0 < size <= 8192:
                        raise ValueError('无效的请求')
                    data = json.loads(self.rfile.read(size))
                    selected_root = Path(data['path']).expanduser()
                    if not selected_root.is_absolute() and not selected_root.exists():
                        project_relative = Path(__file__).resolve().parents[1] / selected_root
                        if project_relative.exists():
                            selected_root = project_relative
                    selected_root = selected_root.resolve()
                    if not selected_root.is_dir():
                        raise ValueError(f'目录不存在：{selected_root}')
                    if selected_root.name == 'lerobot_so3_data_30hz':
                        selected_root = selected_root.parent
                    datasets_root_state['path'] = selected_root
                    if not exports_dir_state['fixed']:
                        exports_dir_state['path'] = None
                    with lock:
                        rows.clear()
                        lookup.clear()
                        active_dataset.update(path=None, manifest=None, split_results=None)
                    self.json_response({'root': str(selected_root),
                                        'datasets': available_datasets(selected_root, split_cache_dir)})
                except (ValueError, KeyError, TypeError, OSError, json.JSONDecodeError) as exc:
                    self.json_response({'error': str(exc)}, 400)
                return
            if self.path == '/api/export' and (export_job or datasets_root_state['path']):
                try:
                    size = int(self.headers.get('Content-Length', 0))
                    if not 0 <= size <= 8192:
                        raise ValueError('无效的请求长度')
                    options = json.loads(self.rfile.read(size)) if size else {}
                    if not isinstance(options, dict) or type(options.get('trim_retreat', False)) is not bool:
                        raise ValueError('无效的裁剪选项')
                except ValueError as exc:
                    self.json_response({'error': str(exc)}, 400)
                    return
                if not export_lock.acquire(blocking=False):
                    self.json_response({'error': '已有导出任务正在运行'}, 409)
                    return
                try:
                    self.json_response(run_export(options.get('trim_retreat', False)))
                except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
                    self.json_response({'error': str(exc)}, 500)
                finally:
                    export_lock.release()
                return
            if self.path not in ('/api/review', '/api/boundaries', '/api/trash'):
                self.send_error(404); return
            try:
                size = int(self.headers.get('Content-Length', 0))
                if not 0 < size <= 8192:
                    raise ValueError('invalid request size')
                data = json.loads(self.rfile.read(size))
                if self.path == '/api/boundaries':
                    self.save_boundaries(data)
                    return
                batch, episode, status = data['batch'], data['episode'], data['status']
                if self.path == '/api/trash':
                    if type(episode) is not int or not isinstance(batch, str) or (batch, episode) not in lookup:
                        raise ValueError('无效的 episode')
                    if status not in ('trashed', 'restored'):
                        raise ValueError('无效的垃圾箱操作')
                    key = f'{batch}:{episode}'
                    with lock:
                        entries = trashed()
                        if status == 'trashed':
                            entries[key] = {'batch': batch, 'episode_index': episode,
                                            'updated_at': datetime.now().astimezone().isoformat()}
                        else:
                            entries.pop(key, None)
                        trash_path = trash_file()
                        trash_path.parent.mkdir(parents=True, exist_ok=True)
                        tmp = trash_path.with_suffix('.tmp')
                        tmp.write_text(json.dumps(entries, ensure_ascii=False, indent=2))
                        tmp.replace(trash_path)
                    self.json_response({'ok': True, 'trashed': status == 'trashed'})
                    return
                if type(episode) is not int or not isinstance(batch, str) or (batch, episode) not in lookup or status not in ('approved', 'relabel', 'unreviewed'):
                    raise ValueError('invalid episode or status')
                if status == 'approved' and lookup[(batch, episode)]['failed']:
                    raise ValueError('failed annotation cannot be approved')
                with lock:
                    states = load()
                    key = f'{batch}:{episode}'
                    if status == 'unreviewed':
                        states.pop(key, None)
                    else:
                        states[key] = {'status': status, 'batch': batch, 'episode_index': episode, 'updated_at': datetime.now().astimezone().isoformat(), 'annotation': str(lookup[(batch, episode)]['annotation'])}
                    state_path = state_file()
                    state_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = state_path.with_suffix('.tmp')
                    tmp.write_text(json.dumps(states, ensure_ascii=False, indent=2))
                    tmp.replace(state_path)
                self.json_response({'ok': True})
            except (ValueError, KeyError, TypeError) as exc:
                self.json_response({'error': str(exc)}, 400)

        def save_boundaries(self, data):
            batch, episode = data['batch'], data['episode']
            if type(episode) is not int or not isinstance(batch, str):
                raise ValueError('无效的 episode')
            row = lookup.get((batch, episode))
            if row is None:
                raise ValueError('记录不存在')
            if not row['annotation'] or not row['annotation'].is_file():
                raise ValueError('缺少标注文件，无法手动修改切点')
            annotation = json.loads(row['annotation'].read_text())
            cuts = data.get('boundary_indices')
            if (not isinstance(cuts, list) or len(cuts) != 2
                    or any(type(cut) is not int for cut in cuts)
                    or cuts[0] <= 0 or cuts[1] >= annotation['frames'] or cuts[0] >= cuts[1]):
                raise ValueError('切点数量、顺序或帧号无效')
            key = f'{batch}:{episode}'
            with lock:
                entries = boundaries()
                prior = entries.get(key, {})
                if data['revision'] != prior.get('revision', 0):
                    self.json_response({'error': '这条记录已有新修改，请刷新后重新核对'}, 409)
                    return
                fps = annotation['gripper_plot']['fps']
                record = dict(batch=batch, episode=episode, split_method='step2',
                              boundary_indices=cuts,
                              boundary_seconds=[cut / fps for cut in cuts],
                              revision=prior.get('revision', 0) + 1,
                              updated_at=datetime.now().astimezone().isoformat())
                record.update(open_boundary_index=cuts[0], regrasp_boundary_index=cuts[1],
                              open_boundary_sec=cuts[0] / fps, regrasp_boundary_sec=cuts[1] / fps)
                entries[key] = record
                path = boundary_file()
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix('.tmp')
                tmp.write_text(json.dumps(entries, ensure_ascii=False, indent=2))
                tmp.replace(path)
            self.json_response(record)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == '/api/datasets':
                current_root = datasets_root_state['path']
                self.json_response({'root': str(current_root) if current_root else '',
                                    'datasets': available_datasets(current_root, split_cache_dir)})
                return
            if path == '/api/split-results':
                with lock:
                    result_path = active_dataset['split_results']
                if not result_path or not result_path.is_file():
                    self.json_response({'error': '切分结果文件不存在'}, 404)
                    return
                try:
                    self.json_response(json.loads(result_path.read_text()))
                except (OSError, json.JSONDecodeError) as exc:
                    self.json_response({'error': f'切分结果读取失败：{exc}'}, 500)
                return
            if path == '/api/upload-status':
                with upload_lock:
                    self.json_response(dict(upload_job))
                return
            if path == '/api/data':
                with lock:
                    states = load()
                    trash_entries = trashed()
                    current_rows = list(rows)
                public = []
                for i, row in enumerate(current_rows):
                    public.append({'batch': row['batch'], 'episode_index': row['episode_index'], 'review_required': row.get('review_required', False), 'state': row['state'], 'failed': row['failed'], 'error': row['error'], 'failed_step': row.get('failed_step'), 'video': f'/files/{i}/video' if row['video'] else None, 'annotation': f'/files/{i}/annotation' if row['annotation'] else None, 'annotation_editable': bool(row['annotation'] and row['annotation'].is_file())})
                dataset_title = active_dataset['path'].name if active_dataset['path'] else ''
                exported_path = latest_export()
                self.json_response({'title': title, 'dataset': dataset_title, 'rows': public,
                                    'dataset_enabled': True,
                                    'export_enabled': bool(export_job or datasets_root_state['path']),
                                    'retreat_enabled': export_job is None,
                                    'export_path': str(exported_path) if exported_path else None,
                                    'reviews': {k: v for k, v in states.items() if v['status'] == 'approved'},
                                    'relabels': {k: v for k, v in states.items() if v['status'] == 'relabel'},
                                    'trashed': trash_entries})
                return
            retreat_match = re.fullmatch(r'/files/(\d+)/retreat', path)
            if retreat_match:
                with lock:
                    index = int(retreat_match[1])
                    dataset = active_dataset['path']
                    if dataset is None or index >= len(rows):
                        self.json_response({'error': '请先加载数据集'}, 404)
                        return
                    ep = rows[index]['episode_index']
                try:
                    source = dataset / 'lerobot_so3_data_30hz'
                    info = json.loads((source / 'meta/info.json').read_text())
                    self.json_response({'retreat_frame': episode_retreat(source, info, ep)})
                except (KeyError, OSError, ValueError) as exc:
                    self.json_response({'error': str(exc)}, 400)
                return
            archive_match = re.fullmatch(r'/exports/(coffee_step2_annotated_[0-9a-f]{12}\.zip)', path)
            current_exports = (exports_dir_state['path'] if exports_dir_state['fixed'] else
                               active_dataset['path'].parent if active_dataset['path'] else None)
            if archive_match and current_exports:
                file = current_exports / archive_match[1]
            elif path in ('/', '/index.html'):
                file = Path(__file__).with_name('index.html')
            else:
                match = re.fullmatch(r'/files/(\d+)/(video|annotation)', path)
                if not match or int(match[1]) >= len(rows):
                    self.send_error(404); return
                row = rows[int(match[1])]
                file = row[match[2]]
                if match[2] == 'annotation' and file and file.is_file():
                    annotation = json.loads(file.read_text())
                    with lock:
                        annotation['manual_boundaries'] = boundaries().get(f"{row['batch']}:{row['episode_index']}")
                    self.json_response(annotation)
                    return
                if match[2] == 'video' and prepare_video:
                    try:
                        file = prepare_video(row)
                    except (OSError, ValueError, RuntimeError):
                        self.send_error(503, 'Video preparation failed'); return
                elif match[2] == 'video' and file and file.is_file():
                    try:
                        file = prepare_browser_video(file, video_cache_dir)
                    except Exception as exc:
                        self.send_error(503, f'Browser-compatible video preparation failed: {exc}'); return
            if file is None or not file.is_file():
                self.send_error(404); return
            size = file.stat().st_size
            start, end, partial = 0, size - 1, False
            range_header = self.headers.get('Range')
            if range_header:
                match = re.fullmatch(r'bytes=(\d*)-(\d*)', range_header)
                if not match or not any(match.groups()):
                    self.send_error(416); return
                if match[1]:
                    start = int(match[1]); end = min(int(match[2]), end) if match[2] else end
                else:
                    start = max(0, size - int(match[2]))
                if start > end or start >= size:
                    self.send_error(416); return
                partial = True
            self.send_response(206 if partial else 200)
            self.send_header('Content-Type', mimetypes.guess_type(file)[0] or 'application/octet-stream')
            self.send_header('Content-Length', str(end - start + 1))
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Cache-Control', 'no-store')
            if partial:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.end_headers()
            try:
                with file.open('rb') as stream:
                    stream.seek(start)
                    left = end - start + 1
                    while left:
                        chunk = stream.read(min(left, 1024 * 1024))
                        if not chunk: break
                        self.wfile.write(chunk); left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass
    return ThreadingHTTPServer((host, port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--split-results', type=Path, help='Serve step2 detect_boundaries.py JSON in index.html')
    parser.add_argument('--datasets-root', type=Path, help='Directory containing dataset folders with lerobot_so3_data_30hz/')
    parser.add_argument('--exports-dir', type=Path, help='Output directory for exported subtask datasets and ZIP files')
    parser.add_argument('--root', type=Path, help='Base for relative video/annotation paths; default: manifest directory')
    parser.add_argument('--state-dir', type=Path, help='Review state directory; default: <manifest stem>_review')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8770)
    parser.add_argument('--title', default='数据复核')
    parser.add_argument('--check', action='store_true', help='Validate manifest and files without starting a server')
    args = parser.parse_args()
    manifest = args.manifest.resolve() if args.manifest else None
    root = args.root.resolve() if args.root else (manifest.parent if manifest else Path.cwd())
    datasets_root = None
    configured_path = args.datasets_root or Path('data/lerobot_output')
    if configured_path:
        configured_root = configured_path.expanduser()
        if not configured_root.is_absolute() and not configured_root.exists():
            project_relative = Path(__file__).resolve().parents[1] / configured_root
            if project_relative.exists():
                configured_root = project_relative
        datasets_root = configured_root.resolve()
    if args.check:
        if not manifest:
            parser.error('--check 需要 --manifest')
        rows = read_manifest(manifest, root)
        print(f'Valid manifest: {len(rows)} episodes; failed or missing files: {sum(r["failed"] for r in rows)}'); return
    state_dir = args.state_dir.resolve() if args.state_dir else (manifest.parent / (manifest.stem + '_review') if manifest else Path('/tmp/coffee_step2_split_view'))
    split_results = args.split_results.resolve() if args.split_results else None
    exports_dir = args.exports_dir.resolve() if args.exports_dir else None
    server = create_server(manifest, root, state_dir, args.host, args.port, args.title,
                           split_results=split_results, datasets_root=datasets_root, exports_dir=exports_dir)
    dataset_count = len(available_datasets(datasets_root)) if datasets_root else 0
    print(f'Review: http://{args.host}:{server.server_port}/\nState: {state_dir}'
          f'\nLeRobot datasets root: {datasets_root or "not configured"} ({dataset_count} found)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
