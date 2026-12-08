"""Serve the Top v2 raw head camera through the tools review UI."""
import argparse
from functools import partial
import json
import sys
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import threading

from export_lerobot import DEFAULT_SOURCE
from serve import create_server, read_manifest

DEFAULT_MANIFEST = (Path(__file__).resolve().parents[2] / 'run_results' /
                    'coffee_top_v2_gripper_boundary_detector/raw_review/episodes.jsonl')
DEFAULT_SPLIT_RESULTS = (Path(__file__).resolve().parents[1] / 'data cong' / 'lerobot_output' /
                         '20261123_Cognition_demo_coffee_step1_S1_300_1_cloud' /
                         'coffee_step2_boundaries.json')

locks = {}
guard = threading.Lock()
workers = threading.Semaphore(4)


def prepare_video(row, *, root):
    raw = row['video']
    target = root / 'playback' / row['batch'] / raw.name
    with guard:
        lock = locks.setdefault(target, threading.Lock())
    with lock:
        if target.is_file():
            return target
        with workers:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as work:
                if not raw.is_file():
                    raw = Path(work) / 'source.mp4'
                    result = subprocess.run(['/home/xc/ks3/ks3util', 'cp', row['video_source_uri'], str(raw)],
                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    if result.returncode:
                        raise RuntimeError('source download failed')
                converted = Path(work) / 'web.mp4'
                result = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-threads', '2',
                                         '-i', str(raw), '-map', '0:v:0', '-an', '-c:v', 'libx264',
                                         '-preset', 'veryfast', '-crf', '19', '-threads', '3',
                                         '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(converted)])
                if result.returncode:
                    raise RuntimeError('camera video conversion failed')
                expected = json.loads(row['annotation'].read_text())
                result = subprocess.run(['ffprobe','-v','error','-select_streams','v:0',
                                         '-show_entries','stream=nb_frames,duration','-of','json',str(converted)],
                                        capture_output=True, text=True)
                stream = json.loads(result.stdout)['streams'][0]
                frames = expected['frames']
                fps = expected['gripper_plot']['fps']
                if int(stream['nb_frames']) != frames or abs(float(stream['duration']) - frames/fps) > 1/fps:
                    raise ValueError('frame count or duration mismatch')
                converted.replace(target)
                return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--export-python', default=(sys.executable if importlib.util.find_spec('pyarrow')
                                                    else '/tmp/coffee-annotate-py311/bin/python'))
    parser.add_argument('--split-results', type=Path, default=DEFAULT_SPLIT_RESULTS,
                        help='step2 detect_boundaries.py 输出的 JSON 文件')
    parser.add_argument('--port', type=int, default=18814)
    parser.add_argument('--check', action='store_true', help='Validate the manifest and display data')
    args = parser.parse_args()
    manifest = args.manifest.resolve()
    root = manifest.parent
    if args.check:
        rows = read_manifest(manifest, root, lazy_video=True)
        for row in rows:
            if row['failed']:
                parser.error(row['error'])
            display = json.loads(row['annotation'].read_text())
            if not display.get('stage_tracks') or not display.get('gripper_plot'):
                parser.error(f"Missing display data in {row['annotation']}")
        print(f'Validated {len(rows)} episodes')
    else:
        exports = root.parent / 'exports'

        def export_job():
            command = [args.export_python, str(Path(__file__).resolve().parents[1] / 'export_lerobot_with_subtasks.py'), 'step2',
                       '--source', str(args.source), '--manifest', str(manifest), '--exports', str(exports)]
            process = subprocess.run(command, text=True, capture_output=True)
            if process.returncode:
                raise RuntimeError(process.stderr.strip().splitlines()[-1] if process.stderr.strip() else '导出失败')
            return json.loads(process.stdout)

        server = create_server(manifest, root, root/'review_state', '127.0.0.1', args.port,
                               'coffee step2 · 原始头部相机与阶段进度', prepare_video=partial(prepare_video, root=root),
                               export_job=export_job, exports_dir=exports,
                               split_results=args.split_results.resolve())
        print(f'http://127.0.0.1:{server.server_port}/', flush=True)
        server.serve_forever()
