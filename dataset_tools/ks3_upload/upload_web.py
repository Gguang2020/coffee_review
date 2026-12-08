"""Local web interface for uploading LeRobot datasets to KS3."""

import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from upload_lerobot_datasets_to_ks3 import (
    DEFAULT_DATASETS,
    DEFAULT_DATASET_ROOT,
    DEFAULT_DESTINATION_ROOT,
    local_files,
)


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ks3_progress import record_speed, with_speed

PAGE = Path(__file__).with_name("upload.html")
UPLOADER = Path(__file__).with_name("upload_lerobot_datasets_to_ks3.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18821)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--destination-root", default=DEFAULT_DESTINATION_ROOT)
    parser.add_argument("--ks3util", type=Path, default=Path("/home/astribot/ks3/ks3util"))
    parser.add_argument("--config-file", type=Path, default=Path.home() / ".ks3utilconfig")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    args.dataset_root = args.dataset_root.expanduser().resolve()
    args.ks3util = args.ks3util.expanduser().resolve()
    args.config_file = args.config_file.expanduser().resolve()
    if not args.dataset_root.is_dir():
        parser.error(f"数据目录不存在：{args.dataset_root}")
    if not args.ks3util.is_file():
        parser.error(f"ks3util 不存在：{args.ks3util}")
    if not args.config_file.is_file():
        parser.error(f"KS3 配置文件不存在：{args.config_file}")
    if args.retries < 0:
        parser.error("--retries 不能小于 0")

    jobs = {}
    active_processes = {}
    lock = threading.RLock()

    def catalog():
        entries = []
        names = set(DEFAULT_DATASETS)
        names.update(path.name for path in args.dataset_root.iterdir() if path.is_dir())
        for name in sorted(names, key=lambda item: (item not in DEFAULT_DATASETS, item.lower())):
            source = args.dataset_root / name
            if not source.is_dir():
                continue
            files = local_files(source)
            entries.append({
                "name": name,
                "files": len(files),
                "bytes": sum(files.values()),
                "default": name in DEFAULT_DATASETS,
            })
        return entries

    def run_job(job_id, names):
        with lock:
            job = jobs[job_id]
            job["state"] = "running"
        for index, name in enumerate(names):
            with lock:
                job = jobs[job_id]
                if job["cancel_requested"]:
                    for task in job["tasks"][index:]:
                        task["state"] = "stopped"
                    job["state"] = "stopped"
                    return
                task = job["tasks"][index]
                task["state"] = "running"
                job["current"] = index + 1

            command = [
                sys.executable,
                str(UPLOADER),
                "--dataset-root", str(args.dataset_root),
                "--destination-root", args.destination_root,
                "--ks3util", str(args.ks3util),
                "--config-file", str(args.config_file),
                "--retries", str(args.retries),
                name,
            ]
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                start_new_session=(os.name == "posix"),
            )
            with lock:
                active_processes[job_id] = process
            for line in process.stdout:
                clean = line.rstrip()
                with lock:
                    task["log"] = (task["log"] + clean + "\n")[-20000:]
                    record_speed(task, clean)
                    progress = re.search(r"(\d+(?:\.\d+)?)%", clean)
                    if progress and "完成数:" in clean:
                        task["percent"] = min(100, float(progress.group(1)))
                    if "upload attempt" in clean:
                        task.pop("_speed_sample", None)
                        task["phase"] = clean.rsplit("] ", 1)[-1]
                    elif "verified " in clean:
                        task["phase"] = "正在核对云端文件"
            return_code = process.wait()
            with lock:
                active_processes.pop(job_id, None)
                if job["cancel_requested"]:
                    task.update(state="stopped", phase="已停止")
                    for later in job["tasks"][index + 1:]:
                        later["state"] = "stopped"
                    job["state"] = "stopped"
                    return
                if return_code == 0:
                    task.update(state="done", percent=100, phase="上传并核对完成")
                else:
                    task.update(state="failed", phase=f"上传失败，退出码 {return_code}")
                    job["failed"] += 1
        with lock:
            job = jobs[job_id]
            job["state"] = "failed" if job["failed"] else "done"

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, data, status=200):
            payload = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            request = urlparse(self.path)
            if request.path == "/":
                payload = PAGE.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif request.path == "/api/catalog":
                self.send_json({"datasets": catalog(), "destination": args.destination_root})
            elif request.path == "/api/job":
                job_id = parse_qs(request.query).get("id", [""])[-1]
                with lock:
                    job = jobs.get(job_id)
                    if not job:
                        self.send_json({"error": "任务不存在"}, 404)
                    else:
                        self.send_json({**job, "tasks": [with_speed(task) for task in job["tasks"]]})
            else:
                self.send_json({"error": "未找到"}, 404)

        def do_POST(self):
            request = urlparse(self.path)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length > 100000:
                    raise ValueError("请求内容过大")
                data = json.loads(self.rfile.read(length) or b"{}")
                if request.path == "/api/upload":
                    names = data.get("datasets")
                    available = {item["name"] for item in catalog()}
                    if not isinstance(names, list) or not names:
                        raise ValueError("请至少选择一个数据集")
                    if (
                        any(not isinstance(name, str) for name in names)
                        or len(set(names)) != len(names)
                        or any(name not in available for name in names)
                    ):
                        raise ValueError("所选数据集无效")
                    job_id = f"{int(time.time())}-{os.urandom(4).hex()}"
                    with lock:
                        jobs[job_id] = {
                            "id": job_id,
                            "state": "queued",
                            "current": 0,
                            "total": len(names),
                            "failed": 0,
                            "cancel_requested": False,
                            "tasks": [
                                {"name": name, "state": "queued", "percent": 0,
                                 "phase": "等待上传", "log": ""}
                                for name in names
                            ],
                        }
                    threading.Thread(target=run_job, args=(job_id, names), daemon=True).start()
                    self.send_json({"job_id": job_id}, 202)
                elif request.path == "/api/stop":
                    job_id = data.get("job_id", "")
                    with lock:
                        job = jobs.get(job_id)
                        if not job or job["state"] not in ("queued", "running"):
                            raise ValueError("当前没有可停止的上传任务")
                        job["cancel_requested"] = True
                        job["state"] = "stopping"
                        process = active_processes.get(job_id)
                        if process is not None and process.poll() is None:
                            if os.name == "posix":
                                os.killpg(process.pid, signal.SIGTERM)
                            else:
                                process.terminate()
                    self.send_json({"state": "stopping"})
                else:
                    self.send_json({"error": "未找到"}, 404)
            except (ValueError, json.JSONDecodeError) as exc:
                self.send_json({"error": str(exc)}, 400)

        def log_message(self, fmt, *values):
            print(f"{self.address_string()} {fmt % values}")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"KS3 uploader ready at {url}", flush=True)
    if args.open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping KS3 uploader", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
