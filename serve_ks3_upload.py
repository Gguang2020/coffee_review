"""Serve the local LeRobot dataset picker and KS3 upload queue."""
import argparse
import json
import os
import re
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / 'coffee step2'))
from upload_lerobot_to_ks3 import (
    DEFAULT_KS3_ROOT, destination_for, run_copy, symlinked_videos, upload_symlinked_videos,
)

from dataset_tools.ks3_progress import record_speed, with_speed

UPLOAD_ROOT = DEFAULT_KS3_ROOT + '/make_coffee'


def datasets(root):
    items = {}
    for parent, dirs, files in os.walk(root):
        path = Path(parent)
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        if 'meta' not in dirs or not (path / 'meta/info.json').is_file() or 'data' not in dirs:
            continue
        dirs.clear()
        info = json.loads((path / 'meta/info.json').read_text())
        key = str(path.relative_to(root))
        target = destination_for(path, DEFAULT_KS3_ROOT)
        items[key] = dict(path=key, episodes=info.get('total_episodes'),
                          suffix=target[len(DEFAULT_KS3_ROOT)+1:],
                          annotated=(path / 'meta/subtask.jsonl').is_file())
    return items


class UploadQueue:
    def __init__(self, root, ks3util, config):
        self.root, self.ks3util, self.config = root, ks3util, config
        self.lock = threading.Lock()
        self.items = []
        self.running = False
        self.paused = False
        self.active_process = None
        self.resume_event = threading.Event()
        self.resume_event.set()

    def status(self):
        with self.lock:
            return dict(running=self.running, paused=self.paused,
                        items=[with_speed(item) for item in self.items])

    def start(self, paths, folder):
        if not isinstance(folder, str) or any(x in {'.', '..'} for x in folder.split('/')) or any(
                ord(c) < 32 or c in '?#\\' for c in folder):
            raise ValueError('请填写有效的 KS3 子目录')
        if not isinstance(paths, list) or not paths or not all(isinstance(p, str) for p in paths):
            raise ValueError('请选择要上传的数据集')
        available = datasets(self.root)
        prefix = '/'.join(filter(None, [UPLOAD_ROOT, folder.strip(' /')]))
        items = []
        for path in dict.fromkeys(paths):
            if path not in available:
                raise ValueError('数据集已变更，请刷新列表')
            items.append(dict(path=path, destination=prefix+'/'+available[path]['suffix'],
                              state='排队中', phase='', percent=None, detail=''))
        if len({i['destination'] for i in items}) != len(items):
            raise ValueError('所选数据集存在相同的 KS3 目标，请分别选择子目录上传')
        with self.lock:
            if self.running:
                raise RuntimeError('有上传任务正在运行')
            self.items = items
            self.running = True
            self.paused = False
            self.resume_event.set()
        threading.Thread(target=self.run, args=(items,), daemon=True).start()

    def set_paused(self, paused):
        if type(paused) is not bool:
            raise ValueError('paused 必须是布尔值')
        with self.lock:
            if not self.running:
                raise RuntimeError('当前没有正在运行的上传任务')
            self.paused = paused
            for item in self.items:
                item.pop("_speed_sample", None)
            process = self.active_process
            if paused:
                self.resume_event.clear()
                if process is not None and process.poll() is None:
                    try:
                        process.send_signal(signal.SIGSTOP)
                    except ProcessLookupError:
                        pass
            else:
                self.resume_event.set()
                if process is not None and process.poll() is None:
                    try:
                        process.send_signal(signal.SIGCONT)
                    except ProcessLookupError:
                        pass

    def track_process(self, process):
        with self.lock:
            self.active_process = process
            if process is not None and self.paused and process.poll() is None:
                try:
                    process.send_signal(signal.SIGSTOP)
                except ProcessLookupError:
                    pass

    def update(self, item, **values):
        with self.lock:
            item.update(values)

    def run(self, items):
        try:
            for item in items:
                self.resume_event.wait()
                path = self.root / item['path']
                try:
                    self.update(item, state='上传中', phase='检查视频')
                    links = symlinked_videos(path)
                    def progress(line):
                        with self.lock:
                            record_speed(item, line)
                        match = re.search(r'\]\s*(\d+(?:\.\d+)?)%', line)
                        if match:
                            detail = line[match.end():].strip().replace('\b', '')
                            self.update(item, percent=float(match[1]), detail=detail[:400])

                    self.update(item, phase='数据文件' if links else '数据集')
                    run_copy(self.ks3util, self.config, path, item['destination'], 8, 8,
                             progress, self.track_process)
                    if links:
                        self.resume_event.wait()
                        self.update(item, phase='视频原文件', percent=None, detail='', _speed_sample=None)
                        upload_symlinked_videos(links, path, item['destination'], path.parent,
                                                self.ks3util, self.config, 8, 8, progress,
                                                self.track_process)
                    self.update(item, state='已完成', phase='', percent=100, detail='')
                except Exception as exc:
                    self.update(item, state='失败', detail=str(exc)[-1000:])
        finally:
            with self.lock:
                self.active_process = None
                self.paused = False
                self.resume_event.set()
                self.running = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=PROJECT/'data')
    parser.add_argument('--port', type=int, default=18819)
    parser.add_argument('--ks3util', type=Path, default=Path('/home/astribot/ks3/ks3util'))
    parser.add_argument('--config-file', type=Path, default=Path.home()/'.ks3utilconfig')
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    queue = UploadQueue(root, args.ks3util, args.config_file)

    class Handler(BaseHTTPRequestHandler):
        def respond(self, payload, code=200):
            html = isinstance(payload, bytes)
            body = payload if html else json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', ('text/html' if html else 'application/json')+'; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/':
                self.respond((PROJECT/'ks3_upload.html').read_bytes())
            elif self.path == '/api/datasets':
                try:
                    self.respond(dict(root=str(root), prefix=UPLOAD_ROOT,
                                      items=sorted(datasets(root).values(), key=lambda r:r['path'])))
                except (ValueError, OSError) as exc:
                    self.respond(dict(error=str(exc)), 400)
            elif self.path == '/api/status':
                self.respond(queue.status())
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path not in {'/api/upload', '/api/pause'}:
                return self.send_error(404)
            if self.headers.get_content_type() != 'application/json':
                return self.respond(dict(error='请求需要 JSON'), 415)
            origin = self.headers.get('Origin')
            if origin and urlsplit(origin).netloc != self.headers.get('Host'):
                return self.respond(dict(error='请求来源无效'), 403)
            try:
                size = int(self.headers.get('Content-Length', 0))
                if not 0 < size <= 1024*1024:
                    raise ValueError('上传请求长度无效')
                data = json.loads(self.rfile.read(size))
                if self.path == '/api/pause':
                    queue.set_paused(data['paused'])
                    self.respond(queue.status())
                    return
                queue.start(data['paths'], data.get('folder', ''))
                self.respond(queue.status(), 202)
            except RuntimeError as exc:
                self.respond(dict(error=str(exc)), 409)
            except (ValueError, OSError, TypeError, KeyError) as exc:
                self.respond(dict(error=str(exc)), 400)

    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
        print(f'http://127.0.0.1:{server.server_port}/', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
