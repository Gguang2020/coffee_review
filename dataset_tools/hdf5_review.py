"""Browse KS3 HDF5 directories and review their camera frames."""
import argparse
from hashlib import sha256
import io
import json
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import subprocess
import sys
import threading
from urllib.parse import parse_qs, urlparse

import av
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'coffee step2'))
from detect_boundaries import detect
from export_lerobot import LABELS


class Stream(io.RawIOBase):
    """Seekable byte view of the embedded MP4 for PyAV."""
    def __init__(self, dataset):
        self.dataset = dataset
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        pos = (0, self.pos, len(self.dataset))[whence] + offset
        if pos < 0:
            raise OSError('negative seek')
        self.pos = pos
        return pos

    def read(self, size=-1):
        end = len(self.dataset) if size < 0 else min(self.pos + size, len(self.dataset))
        raw = self.dataset[self.pos:end].tobytes()
        self.pos += len(raw)
        return raw


class Reader:
    def __init__(self, path):
        self.file = h5py.File(path, 'r')
        self.movie = av.open(Stream(self.file['images_dict/head/rgb']))
        self.video = self.movie.streams.video[0]
        self.rate = self.video.average_rate
        self.frames = self.video.frames
        self.times = np.asarray(self.file['time']).reshape(-1)
        action, state = (np.asarray(self.file[f'{group}/astribot_gripper_right']).reshape(-1)
                         for group in ('command_poses_dict', 'poses_dict'))
        if not (len(action) == len(state) == len(self.times) == self.frames and np.all(np.diff(self.times) >= 0)):
            raise ValueError('Camera, timestamps and gripper rows must align')
        event = detect(action, state, float(self.rate))['selected_event']
        self.auto = [event['open_boundary_index'], event['regrasp_boundary_index']] if event else None
        self.lock = threading.Lock()

    def jpeg(self, index):
        stream = self.video
        start = stream.start_time or 0
        target = start + int(Fraction(index, 1) / self.rate / stream.time_base)
        with self.lock:
            self.movie.seek(target, stream=stream, backward=True)
            for frame in self.movie.decode(stream):
                if frame.pts is None:
                    continue
                actual = round((frame.pts-start)*stream.time_base*self.rate)
                if actual == index:
                    buffer = io.BytesIO()
                    frame.to_image().save(buffer, 'JPEG', quality=85)
                    return buffer.getvalue()
                if actual > index:
                    break
        raise ValueError(f'Frame {index} missing')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=18815)
    parser.add_argument('--cache-dir', type=Path, default=Path('/tmp/coffee_step2_hdf5'))
    parser.add_argument('--ks3util', default='/home/astribot/ks3/ks3util')
    parser.add_argument('--config-file', type=Path, default=Path.home()/'.ks3utilconfig')
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    state_lock = threading.RLock()
    save_lock = threading.Lock()
    active = {'reader': None, 'source': None, 'output': None}
    available = {}
    directory_indexes = {}
    index_lock = threading.Lock()
    jobs = {}
    jobs_lock = threading.Lock()

    def run_ks3(*command):
        result = subprocess.run([args.ks3util, '--config-file', str(args.config_file), *command],
                                capture_output=True, text=True, timeout=1800)
        if result.returncode:
            detail = result.stderr.strip() or result.stdout.strip() or 'KS3 操作失败'
            raise RuntimeError(detail[-1200:])
        return result.stdout

    def valid_path(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError('请输入有效的目录地址')
        if value.startswith('ks3://'):
            if (not re.fullmatch(r'ks3://[^/\s]+(?:/[^\s?#]*)?/?', value) or
                    any(part in ('.', '..') for part in value[6:].split('/'))):
                raise ValueError('请输入有效的 ks3://bucket/path/ 地址')
            return value
        path = Path(value).expanduser().resolve()
        if not path.is_dir():
            raise ValueError(f'本地目录不存在：{path}')
        return str(path)

    def is_ks3(value):
        return value.startswith('ks3://')

    def entries(uri, immediate):
        if not is_ks3(uri):
            directory = Path(uri)
            children = directory.iterdir() if immediate else directory.rglob('*')
            found = []
            for child in children:
                if child.is_dir():
                    found.append({'name': child.name, 'uri': str(child), 'is_dir': True})
                elif child.is_file() and child.suffix.lower() in ('.h5', '.hdf5'):
                    found.append({'name': child.name, 'uri': str(child), 'is_dir': False})
            return sorted(found, key=lambda item: (not item['is_dir'], item['name'].lower()))
        options = ['ls']
        if immediate:
            options.append('--directory')
        output = run_ks3(*options, uri)
        found = {}
        base = uri.rstrip('/') + '/'
        for candidate in re.findall(r'ks3://\S+', output):
            candidate = candidate.rstrip('.,')
            if candidate.rstrip('/') == uri.rstrip('/'):
                continue
            if not candidate.startswith(base):
                continue
            relative = candidate[len(base):]
            is_dir = candidate.endswith('/')
            if immediate and '/' in relative.rstrip('/'):
                continue
            name = relative.rstrip('/').split('/')[-1]
            if not is_dir and not name.lower().endswith(('.h5', '.hdf5')):
                continue
            found[candidate] = {'name': name, 'uri': candidate, 'is_dir': is_dir}
        return sorted(found.values(), key=lambda item: (not item['is_dir'], item['name'].lower()))

    def directory_size(uri):
        if not is_ks3(uri):
            total = sum(item.stat().st_size for item in Path(uri).rglob('*') if item.is_file())
            units = ('B', 'KB', 'MB', 'GB', 'TB')
            size = float(total)
            for unit in units:
                if size < 1024 or unit == units[-1]:
                    return f'{size:.1f} {unit}'
                size /= 1024
        output = run_ks3('du', '--readable', uri.rstrip('/') + '/')
        lines = [line.strip() for line in output.splitlines() if line.strip() and not line.startswith('log path')]
        return '\n'.join(lines) or '大小暂不可用'

    def load_directory(uri):
        uri = valid_path(uri)
        remote_items = entries(uri, immediate=False)
        if not any(not item['is_dir'] for item in remote_items):
            raise ValueError('所选目录中没有 .h5 或 .hdf5 文件')
        if not is_ks3(uri):
            loaded = []
            for file in Path(uri).rglob('*'):
                if file.is_file() and file.suffix.lower() in ('.h5', '.hdf5'):
                    item_id = sha256(str(file).encode()).hexdigest()[:20]
                    item = {'id': item_id, 'name': file.name, 'uri': str(file), 'file': file}
                    available[item_id] = item
                    loaded.append(item)
            return loaded
        identifier = sha256(uri.encode()).hexdigest()[:20]
        destination_dir = args.cache_dir / identifier
        destination_dir.mkdir(parents=True, exist_ok=True)
        run_ks3('cp', '-u', '-r', uri.rstrip('/') + '/', str(destination_dir) + '/', '--parallel', '8', '-j', '8')
        loaded = []
        for file in sorted(destination_dir.rglob('*')):
            if file.is_file() and file.suffix.lower() in ('.h5', '.hdf5'):
                relative = file.relative_to(destination_dir).as_posix()
                item_id = sha256(f'{uri.rstrip("/")}/{relative}'.encode()).hexdigest()[:20]
                item_uri = f'{uri.rstrip("/")}/{relative}'
                item = {'id': item_id, 'name': file.name, 'uri': item_uri, 'file': file}
                available[item_id] = item
                loaded.append(item)
        if not loaded:
            raise ValueError('下载完成，但目录中没有 .h5 或 .hdf5 文件')
        return loaded

    def start_batch(paths):
        job_id = sha256((str(threading.get_ident()) + str(threading.get_native_id()) + str(len(jobs))).encode()).hexdigest()[:16]
        with jobs_lock:
            jobs[job_id] = {'id': job_id, 'state': 'running', 'current': '', 'progress': '准备下载…', 'files': [], 'error': ''}

        def worker():
            seen = set()
            try:
                for index, uri in enumerate(paths, 1):
                    with jobs_lock:
                        jobs[job_id].update(current=uri, progress=f'目录 {index}/{len(paths)}：正在检查文件和大小…')
                    size = directory_size(uri)
                    with jobs_lock:
                        jobs[job_id]['progress'] = f'目录 {index}/{len(paths)} · {size} · 准备下载'
                    uri = valid_path(uri)
                    remote_items = entries(uri, immediate=False)
                    if not any(not item['is_dir'] for item in remote_items):
                        continue
                    if not is_ks3(uri):
                        for file in Path(uri).rglob('*'):
                            if not file.is_file() or file.suffix.lower() not in ('.h5', '.hdf5'):
                                continue
                            item_id = sha256(str(file).encode()).hexdigest()[:20]
                            if item_id in seen:
                                continue
                            seen.add(item_id)
                            item = {'id': item_id, 'name': file.name, 'uri': str(file), 'file': file}
                            with jobs_lock:
                                available[item_id] = item
                                jobs[job_id]['files'].append({'id': item_id, 'name': file.name, 'uri': str(file)})
                        continue
                    identifier = sha256(uri.encode()).hexdigest()[:20]
                    destination_dir = args.cache_dir / identifier
                    destination_dir.mkdir(parents=True, exist_ok=True)
                    command = [args.ks3util, '--config-file', str(args.config_file), '--pb-output-mode=newline', 'cp', '-u', '-r', uri.rstrip('/') + '/', str(destination_dir) + '/', '--parallel', '8', '-j', '8']
                    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                    for line in process.stdout:
                        detail = line.strip()
                        if detail:
                            with jobs_lock:
                                jobs[job_id]['progress'] = detail[-300:]
                    result = process.wait()
                    if result:
                        raise RuntimeError(f'ks3util cp 失败：{uri}')
                    for file in sorted(destination_dir.rglob('*')):
                        if file.is_file() and file.suffix.lower() in ('.h5', '.hdf5'):
                            relative = file.relative_to(destination_dir).as_posix()
                            item_id = sha256(f'{uri.rstrip("/")}/{relative}'.encode()).hexdigest()[:20]
                            if item_id in seen:
                                continue
                            seen.add(item_id)
                            item_uri = f'{uri.rstrip("/")}/{relative}'
                            item = {'id': item_id, 'name': file.name, 'uri': item_uri, 'file': file}
                            with jobs_lock:
                                available[item_id] = item
                                jobs[job_id]['files'].append({'id': item_id, 'name': file.name, 'uri': item_uri})
                with jobs_lock:
                    jobs[job_id].update(state='done', progress=f'下载完成，共 {len(jobs[job_id]["files"])} 个 HDF5 文件')
            except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                with jobs_lock:
                    jobs[job_id].update(state='failed', error=str(exc), progress='下载失败')

        threading.Thread(target=worker, daemon=True).start()
        return job_id

    def find_candidates(uri, keywords):
        uri = valid_path(uri)
        terms = [word.lower() for word in re.split(r'[\s,，;；]+', keywords.strip()) if word]
        if not terms:
            raise ValueError('请输入一个或多个关键词')
        with index_lock:
            indexed = directory_indexes.get(uri)
        if indexed is None:
            indexed = entries(uri, immediate=True)
            with index_lock:
                directory_indexes[uri] = indexed
        candidates = []
        for item in indexed:
            if not item['is_dir']:
                continue
            directory_name = item['name'].lower()
            if all(term in directory_name for term in terms):
                candidates.append(item)
        return candidates

    def select_file(item):
        reader = Reader(item['file'])
        with state_lock:
            active.update(reader=reader, source=item['name'], output=args.cache_dir / f"{item['id']}.annotation.json")
        return dict(source=item['name'], frames=reader.frames, fps=float(reader.rate), auto=reader.auto,
                    cuts=reader.auto)

    class Handler(BaseHTTPRequestHandler):
        def send_data(self, payload, kind, status=200):
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            request = urlparse(self.path)
            if request.path == '/':
                self.send_data(Path(__file__).with_name('hdf5_review.html').read_bytes(), 'text/html; charset=utf-8')
            elif request.path == '/api/progress':
                job_id = parse_qs(request.query).get('id', [''])[0]
                with jobs_lock:
                    job = jobs.get(job_id)
                if job is None:
                    self.send_data(json.dumps({'error': '任务不存在'}, ensure_ascii=False).encode(), 'application/json; charset=utf-8', 404)
                else:
                    self.send_data(json.dumps(job, ensure_ascii=False).encode(), 'application/json; charset=utf-8')
            elif request.path == '/api/browse':
                try:
                    values = parse_qs(request.query).get('path', [''])[0]
                    listing = entries(valid_path(values), True)
                    size = directory_size(values)
                    self.send_data(json.dumps({'entries': listing, 'size': size}, ensure_ascii=False).encode(), 'application/json')
                except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                    self.send_data(json.dumps({'error': str(exc)}, ensure_ascii=False).encode(), 'application/json; charset=utf-8', 400)
            elif request.path == '/api/search':
                try:
                    query = parse_qs(request.query)
                    values = query.get('path', [''])[0]
                    keywords = query.get('keywords', [''])[0]
                    matches = find_candidates(values, keywords)
                    self.send_data(json.dumps({'candidates': matches}, ensure_ascii=False).encode(), 'application/json; charset=utf-8')
                except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                    self.send_data(json.dumps({'error': str(exc)}, ensure_ascii=False).encode(), 'application/json; charset=utf-8', 400)
            elif request.path == '/api/data':
                with state_lock:
                    reader, source, output = active['reader'], active['source'], active['output']
                if reader is None:
                    self.send_data(b'{"loaded":false}', 'application/json')
                    return
                data = dict(loaded=True, source=source, frames=reader.frames, fps=float(reader.rate), auto=reader.auto, cuts=reader.auto)
                if output.exists():
                    saved = json.loads(output.read_text())
                    if saved['source'] != source or saved['frames'] != reader.frames:
                        self.send_error(409, 'Annotation belongs to another recording')
                        return
                    data['cuts'] = saved['cuts']
                self.send_data(json.dumps(data).encode(), 'application/json')
            else:
                match = re.fullmatch(r'/frame/(\d+)', request.path)
                with state_lock:
                    reader = active['reader']
                if reader is None or not match or int(match[1]) >= reader.frames:
                    self.send_error(404)
                    return
                self.send_data(reader.jpeg(int(match[1])), 'image/jpeg')

        def do_POST(self):
            if self.path == '/api/batch-load':
                try:
                    size = int(self.headers.get('Content-Length', 0))
                    if not 0 < size < 65536:
                        raise ValueError('无效的请求')
                    paths = json.loads(self.rfile.read(size)).get('paths')
                    if not isinstance(paths, list) or not paths or len(paths) > 100:
                        raise ValueError('请选择 1 到 100 个候选目录')
                    unique_paths = list(dict.fromkeys(valid_path(path) for path in paths))
                    job_id = start_batch(unique_paths)
                    self.send_data(json.dumps({'job_id': job_id}, ensure_ascii=False).encode(), 'application/json; charset=utf-8')
                except (ValueError, RuntimeError, OSError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
                    self.send_data(json.dumps({'error': str(exc)}, ensure_ascii=False).encode(), 'application/json; charset=utf-8', 400)
                return
            if self.path == '/api/load':
                try:
                    size = int(self.headers.get('Content-Length', 0))
                    if not 0 < size < 4096:
                        raise ValueError('无效的请求')
                    data = json.loads(self.rfile.read(size))
                    loaded = load_directory(data.get('path'))
                    self.send_data(json.dumps({'files': [{'id': f['id'], 'name': f['name'], 'uri': f['uri']} for f in loaded]}, ensure_ascii=False).encode(), 'application/json')
                except (ValueError, RuntimeError, OSError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
                    self.send_data(json.dumps({'error': str(exc)}, ensure_ascii=False).encode(), 'application/json; charset=utf-8', 400)
                return
            if self.path == '/api/select':
                try:
                    size = int(self.headers.get('Content-Length', 0))
                    if not 0 < size < 1024:
                        raise ValueError('无效的请求')
                    identifier = json.loads(self.rfile.read(size))['id']
                    if not re.fullmatch(r'[a-f0-9]{20}', identifier):
                        raise ValueError('无效的文件标识')
                    item = available.get(identifier)
                    if item is None:
                        raise ValueError('文件未加载，请重新加载目录')
                    data = select_file(item)
                    with state_lock:
                        output = active['output']
                    if output.exists():
                        data['cuts'] = json.loads(output.read_text())['cuts']
                    self.send_data(json.dumps(data, ensure_ascii=False).encode(), 'application/json')
                except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
                    self.send_data(json.dumps({'error': str(exc)}, ensure_ascii=False).encode(), 'application/json; charset=utf-8', 400)
                return
            if self.path != '/save':
                self.send_error(404)
                return
            try:
                size = int(self.headers.get('Content-Length', 0))
                if not 0 < size < 1024:
                    raise ValueError
                cuts = json.loads(self.rfile.read(size))['cuts']
                with state_lock:
                    reader, source, output = active['reader'], active['source'], active['output']
                if reader is None:
                    raise ValueError('请先加载 HDF5 数据')
                a,b = cuts
                if type(a) != int or type(b) != int or not 0 <= a < b < reader.frames:
                    raise ValueError
            except (TypeError,ValueError,KeyError):
                self.send_error(400, 'Invalid cuts')
                return
            with save_lock:
                if output.exists() and json.loads(output.read_text())['source'] != source:
                    self.send_error(409)
                    return
                annotation = dict(source=source, frames=reader.frames, fps=float(reader.rate), auto=reader.auto, cuts=cuts,
                                  segments=[dict(**label, start_frame=lo, end_frame=hi-1)
                                            for label,lo,hi in zip(LABELS, [0,*cuts], [*cuts,reader.frames]) if lo < hi])
                tmp = output.with_suffix('.tmp')
                tmp.write_text(json.dumps(annotation, ensure_ascii=False, indent=2))
                tmp.replace(output)
            self.send_data(b'{"ok":true}', 'application/json')

    server = ThreadingHTTPServer(('127.0.0.1',args.port), Handler)
    print(f'http://127.0.0.1:{server.server_port}/', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
