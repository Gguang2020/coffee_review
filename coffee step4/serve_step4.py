"""Serve the dedicated Step4 lift-onset video review UI."""
import argparse
from fractions import Fraction
import hashlib
import json
import re
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


def read_rows(manifest):
    return [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]


video_locks = {}
video_locks_guard = threading.Lock()


def prepare_browser_video(source, cache_dir):
    """Convert codecs unsupported by browsers to cached H.264 MP4."""
    source = Path(source)
    try:
        import av
        with av.open(str(source)) as input_video:
            input_stream = input_video.streams.video[0]
            if input_stream.codec_context.name == "h264":
                return source
            rate = input_stream.average_rate or 30
            width, height = input_stream.width, input_stream.height
    except ImportError:
        return prepare_browser_video_external(source, cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.sha256(
        f"step4-h264:{source.resolve()}:{source.stat().st_size}:{source.stat().st_mtime_ns}".encode()
    ).hexdigest()
    target = cache_dir / f"{cache_key}.mp4"
    with video_locks_guard:
        lock = video_locks.setdefault(target, threading.Lock())
    with lock:
        if target.is_file():
            return target
        temporary = target.with_suffix(".tmp.mp4")
        try:
            time_base = Fraction(1, 1) / rate
            with av.open(str(source)) as input_video:
                input_stream = input_video.streams.video[0]
                with av.open(str(temporary), mode="w", format="mp4",
                              options={"movflags": "faststart"}) as output_video:
                    output_stream = output_video.add_stream("libx264", rate=rate)
                    output_stream.width = width
                    output_stream.height = height
                    output_stream.pix_fmt = "yuv420p"
                    output_stream.time_base = time_base
                    output_stream.options = {"preset": "ultrafast", "crf": "28"}
                    for index, frame in enumerate(input_video.decode(input_stream)):
                        frame = frame.reformat(format="yuv420p")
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


def prepare_browser_video_external(source, cache_dir):
    """Use the project robot-learning interpreter when the server lacks PyAV."""
    interpreter = Path("/home/astribot/miniconda3/envs/robot_learning/bin/python")
    if not interpreter.is_file():
        return source
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.sha256(
        f"step4-h264-external:{source.resolve()}:{source.stat().st_size}:{source.stat().st_mtime_ns}".encode()
    ).hexdigest()
    target = cache_dir / f"{cache_key}.mp4"
    with video_locks_guard:
        lock = video_locks.setdefault(target, threading.Lock())
    with lock:
        if target.is_file():
            return target
        temporary = target.with_suffix(".tmp.mp4")
        script = r'''import sys
from fractions import Fraction
import av
source, target = sys.argv[1:3]
with av.open(source) as input_video:
    input_stream = input_video.streams.video[0]
    rate = input_stream.average_rate or 30
    with av.open(target, mode="w", format="mp4", options={"movflags": "faststart"}) as output_video:
        output_stream = output_video.add_stream("libx264", rate=rate)
        output_stream.width = input_stream.width
        output_stream.height = input_stream.height
        output_stream.pix_fmt = "yuv420p"
        output_stream.time_base = Fraction(1, 1) / rate
        output_stream.options = {"preset": "ultrafast", "crf": "28"}
        for index, frame in enumerate(input_video.decode(input_stream)):
            frame = frame.reformat(format="yuv420p")
            frame.pts = index
            frame.time_base = output_stream.time_base
            for packet in output_stream.encode(frame):
                output_video.mux(packet)
        for packet in output_stream.encode():
            output_video.mux(packet)
'''
        try:
            result = subprocess.run([str(interpreter), "-c", script, str(source), str(temporary)],
                                    capture_output=True, text=True, timeout=600)
            if result.returncode:
                raise RuntimeError(result.stderr.strip() or "视频转码失败")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        return target


def dataset_root(path):
    if (path / "meta" / "info.json").is_file():
        return path
    nested = path / "lerobot_so3_data_30hz"
    return nested if (nested / "meta" / "info.json").is_file() else None


def list_datasets(root, cache_dir):
    if not root or not root.is_dir():
        return []
    candidates = [root] if dataset_root(root) else sorted(root.iterdir(), key=lambda item: item.name.lower())
    result = []
    for candidate in candidates:
        source = dataset_root(candidate) if candidate.is_dir() else None
        if not source:
            continue
        try:
            info = json.loads((source / "meta" / "info.json").read_text())
            key = hashlib.sha256(str(source.resolve()).encode()).hexdigest()[:20]
            ready = (cache_dir / key / "review" / "episodes.jsonl").is_file()
            result.append({"name": candidate.name, "path": str(candidate.resolve()),
                           "episodes": info.get("total_episodes", 0),
                           "frames": info.get("total_frames", 0), "step4_ready": ready})
        except (OSError, json.JSONDecodeError):
            continue
    return result


def main():
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="Load an existing Step4 review manifest")
    parser.add_argument("--datasets-root", type=Path, default=project_root / "data" / "lerobot_output",
                        help="Directory containing LeRobot datasets")
    parser.add_argument("--exports-dir", type=Path, help="Output directory for Step4 exports")
    parser.add_argument("--export-python", default=sys.executable,
                        help="Python interpreter with NumPy and PyArrow for Step4 export")
    parser.add_argument("--annotations", type=Path, help="Optional Step4 annotation root")
    parser.add_argument("--signals", type=Path, help="Optional precomputed signal_segments root")
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/coffee_step4_datasets"))
    parser.add_argument("--state-dir", type=Path, help="Manual-boundary state directory for --manifest")
    parser.add_argument("--port", type=int, default=18817)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    datasets_root_state = {"path": args.datasets_root.expanduser().resolve()}
    cache_dir = args.cache_dir.expanduser().resolve()
    video_cache_dir = cache_dir / "browser_video"
    exports_dir_state = {"path": args.exports_dir.expanduser().resolve() if args.exports_dir else None}
    prepare_script = Path(__file__).with_name("prepare_step4_review.py")
    rows_lock = threading.RLock()
    load_lock = threading.Lock()
    job_lock = threading.Lock()
    active = {"rows": [], "dataset": None, "source": None, "manifest": None,
              "state_dir": None, "state_file": None, "reviews_file": None, "trash_file": None,
              "export_path": None}
    load_job = {"status": "idle", "dataset": None, "error": None}
    export_lock = threading.Lock()
    upload_lock = threading.Lock()
    upload_job = {"status": "idle", "dataset": None, "path": None,
                  "destination": None, "error": None}

    def load_state():
        path = active["state_file"]
        return json.loads(path.read_text()) if path and path.is_file() else {}

    def make_review(selected, force=False):
        source = dataset_root(selected)
        if not source:
            raise ValueError("所选目录不是有效的 LeRobot 数据集")
        try:
            selected.resolve().relative_to(datasets_root_state["path"])
        except ValueError as exc:
            raise ValueError("数据集必须位于当前扫描根目录内") from exc
        key = hashlib.sha256(str(source.resolve()).encode()).hexdigest()[:20]
        output = cache_dir / key / "review"
        manifest = output / "episodes.jsonl"
        state_dir = cache_dir / key / "review_state"
        manual_boundaries = state_dir / "manual_boundaries.json"
        output.mkdir(parents=True, exist_ok=True)
        state_dir.mkdir(parents=True, exist_ok=True)
        if force or not manifest.is_file():
            command = [sys.executable, str(prepare_script), str(source), "--output", str(output),
                       "--manual-boundaries", str(manual_boundaries)]
            if args.annotations:
                command.extend(["--annotations", str(args.annotations.expanduser().resolve())])
            if args.signals:
                command.extend(["--signals", str(args.signals.expanduser().resolve())])
            result = subprocess.run(command, capture_output=True, text=True, timeout=7200)
            if result.returncode:
                detail = result.stderr.strip() or result.stdout.strip() or "Step4 信号候选生成失败"
                raise RuntimeError(detail[-2000:])
        records = read_rows(manifest)
        if not records:
            raise ValueError("Step4 清单中没有可复核 episode")
        return selected, source, manifest, state_dir, records

    if args.manifest:
        manifest = args.manifest.expanduser().resolve()
        records = read_rows(manifest)
        state_dir = (args.state_dir or manifest.parent / "review_state").expanduser().resolve()
        state_dir.mkdir(parents=True, exist_ok=True)
        active.update(rows=records, dataset=manifest.parent.name, source=None, manifest=manifest,
                      state_dir=state_dir, state_file=state_dir / "manual_boundaries.json",
                      reviews_file=state_dir / "reviews.json", trash_file=state_dir / "trash.json")

    def run_load(selected, force):
        try:
            selected, source, manifest, state_dir, records = make_review(selected, force)
            exports_root = exports_dir_state["path"] or source.parent
            export_candidates = sorted(exports_root.glob(f"{selected.name}_step4*"),
                                        key=lambda path: path.stat().st_mtime if path.exists() else 0)
            export_path = next((path for path in reversed(export_candidates)
                                if (path / "lerobot_so3_data_30hz" / "meta" / "info.json").is_file()), None)
            with rows_lock:
                active.update(rows=records, dataset=selected.name, source=source, manifest=manifest,
                              state_dir=state_dir, state_file=state_dir / "manual_boundaries.json",
                              reviews_file=state_dir / "reviews.json", trash_file=state_dir / "trash.json",
                              export_path=export_path)
            with job_lock:
                load_job.update(status="completed", dataset=selected.name, error=None,
                                episodes=len(records), manifest=str(manifest))
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
            with job_lock:
                load_job.update(status="failed", error=str(exc))
        finally:
            load_lock.release()

    def run_upload(dataset_path):
        try:
            uploader = project_root / "coffee step2" / "upload_lerobot_to_ks3.py"
            destination = (f"ks3://stardust/ks3-regular/gg/data/makecoffee/"
                          f"{dataset_path.parent.name}/{dataset_path.name}/")
            result = subprocess.run([sys.executable, str(uploader), "--dataset", str(dataset_path),
                                     "--destination", destination], capture_output=True, text=True,
                                    timeout=86400)
            if result.returncode:
                detail = result.stderr.strip() or result.stdout.strip() or "KS3 上传失败"
                raise RuntimeError(detail[-2000:])
            with upload_lock:
                upload_job.update(status="completed", destination=destination, error=None)
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            with upload_lock:
                upload_job.update(status="failed", error=str(exc))

    def send(handler, payload, kind="application/json; charset=utf-8", status=200, headers=None):
        body = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode()
        handler.send_response(status)
        handler.send_header("Content-Type", kind)
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Cache-Control", "no-store")
        for name, value in (headers or {}).items():
            handler.send_header(name, value)
        handler.end_headers()
        if handler.command != "HEAD":
            handler.wfile.write(body)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            request = urlparse(self.path)
            if request.path == "/":
                send(self, Path(__file__).with_name("step4_review.html").read_bytes(), "text/html; charset=utf-8")
            elif request.path == "/api/datasets":
                root = datasets_root_state["path"]
                send(self, {"root": str(root), "datasets": list_datasets(root, cache_dir)})
            elif request.path == "/api/episodes":
                with rows_lock:
                    edits = load_state()
                    records = [{**row, "manual_boundary": edits.get(f"{row['batch']}:{row['episode_index']}")}
                               for row in active["rows"]]
                    send(self, {"dataset": active["dataset"], "manifest": str(active["manifest"] or ""),
                                "episodes": records})
            elif request.path == "/api/load-status":
                with job_lock:
                    send(self, dict(load_job))
            elif request.path == "/api/upload-status":
                with upload_lock:
                    send(self, dict(upload_job))
            elif request.path == "/video":
                try:
                    index = int(parse_qs(request.query).get("index", ["-1"])[0])
                    with rows_lock:
                        if index < 0 or index >= len(active["rows"]):
                            raise IndexError
                        video = Path(active["rows"][index]["video"] or "")
                    if not video.is_file():
                        raise FileNotFoundError
                    self.send_video(prepare_browser_video(video, video_cache_dir))
                except (IndexError, OSError, TypeError, ValueError):
                    self.send_error(404)
            elif request.path == "/api/data":
                with rows_lock:
                    reviews = self.read_state_file(active["reviews_file"])
                    trashed = self.read_state_file(active["trash_file"])
                    edits = load_state()
                    public = []
                    for index, row in enumerate(active["rows"]):
                        key = f"{row['batch']}:{row['episode_index']}"
                        error = row.get("error") or ("缺少头部相机视频" if not row.get("video") else "")
                        public.append({"batch": row["batch"], "episode_index": row["episode_index"],
                                       "frames": row["frames"], "fps": row["fps"],
                                       "active": row.get("active", []), "has_lift": row.get("has_lift", False),
                                       "reference_cut": row.get("reference_cut"),
                                       "suggested_cut": row.get("suggested_cut"),
                                       "suggested_cut_source": row.get("suggested_cut_source"),
                                       "manual_boundary": edits.get(key),
                                       "review_required": row.get("review_required", False),
                                       "state": row.get("state", "done"), "failed": bool(error),
                                       "error": error, "video": f"/files/{index}/video" if row.get("video") else None,
                                       "annotation": f"/files/{index}/annotation" if row.get("annotation") else None,
                                       "annotation_editable": False})
                    send(self, {"title": "Step4 · lift onset 复核", "dataset": active["dataset"],
                                "rows": public,
                                "reviews": {key: value for key, value in reviews.items()
                                            if value.get("status") == "approved"},
                                "relabels": {key: value for key, value in reviews.items()
                                             if value.get("status") == "relabel"},
                                "trashed": trashed, "export_path": str(active["export_path"] or ""),
                                "export_enabled": bool(active["source"] and active["manifest"])})
            elif request.path.startswith("/files/"):
                match = re.fullmatch(r"/files/(\d+)/(video|annotation)", request.path)
                if not match or int(match[1]) >= len(active["rows"]):
                    self.send_error(404)
                    return
                row = active["rows"][int(match[1])]
                if match[2] == "annotation":
                    annotation = row.get("annotation")
                    if not annotation or not Path(annotation).is_file():
                        self.send_error(404)
                        return
                    send(self, json.loads(Path(annotation).read_text()))
                    return
                video = Path(row.get("video") or "")
                if not video.is_file():
                    self.send_error(404)
                    return
                try:
                    self.send_video(prepare_browser_video(video, video_cache_dir))
                except (OSError, ValueError, RuntimeError) as exc:
                    self.send_error(503, f"浏览器视频转换失败：{exc}")
            else:
                self.send_error(404)

        def do_HEAD(self):
            self.do_GET()

        def send_video(self, path):
            size = path.stat().st_size
            range_header = self.headers.get("Range")
            start, end, status = 0, size - 1, 200
            if range_header:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
                if not match:
                    self.send_error(416)
                    return
                left, right = match.groups()
                if left:
                    start = int(left)
                    end = min(int(right), size - 1) if right else size - 1
                elif right:
                    start = max(0, size - int(right))
                else:
                    self.send_error(416)
                    return
                if start >= size or end < start:
                    self.send_error(416)
                    return
                status = 206
            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(length))
            self.send_header("Accept-Ranges", "bytes")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Cache-Control", "private, max-age=3600")
            self.end_headers()
            if self.command == "HEAD":
                return
            with path.open("rb") as stream:
                stream.seek(start)
                remaining = length
                while remaining:
                    block = stream.read(min(1024 * 1024, remaining))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)

        def do_POST(self):
            if self.path == "/api/export":
                if not export_lock.acquire(blocking=False):
                    self.json_response({"error": "已有 Step4 导出任务正在运行"}, 409)
                    return
                try:
                    source, manifest = active["source"], active["manifest"]
                    if not source or not manifest:
                        raise ValueError("请先加载 LeRobot 数据集")
                    exports = exports_dir_state["path"] or source.parent
                    exports.mkdir(parents=True, exist_ok=True)
                    base_name = f"{active['dataset']}_step4"
                    name, suffix = base_name, 2
                    while (exports / name).exists():
                        name = f"{base_name}_{suffix:02d}"
                        suffix += 1
                    output = exports / name
                    script = Path(__file__).resolve().parents[1] / 'export_lerobot_with_subtasks.py'
                    result = subprocess.run([args.export_python, str(script), "step4", "--source", str(source),
                                             "--manifest", str(manifest), "--state-dir", str(active["state_dir"]),
                                             "--trash-file", str(active["trash_file"]),
                                             "--output", str(output)], capture_output=True, text=True,
                                            timeout=7200)
                    if result.returncode:
                        detail = result.stderr.strip() or result.stdout.strip() or "Step4 导出失败"
                        raise RuntimeError(detail[-2000:])
                    report = json.loads(result.stdout)
                    with rows_lock:
                        active["export_path"] = output
                    self.json_response(report)
                except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
                    self.json_response({"error": str(exc)}, 500)
                finally:
                    export_lock.release()
                return
            if self.path == "/api/upload":
                with rows_lock:
                    exported = active["export_path"]
                dataset_path = exported / "lerobot_so3_data_30hz" if exported else None
                if not dataset_path or not (dataset_path / "meta" / "info.json").is_file():
                    self.json_response({"error": "当前数据集还没有已完成的 Step4 导出"}, 400)
                    return
                destination = (f"ks3://stardust/ks3-regular/gg/data/makecoffee/"
                               f"{dataset_path.parent.name}/{dataset_path.name}/")
                with upload_lock:
                    if upload_job["status"] == "running":
                        self.json_response({"error": "已有 KS3 上传任务正在运行"}, 409)
                        return
                    upload_job.update(status="running", dataset=active["dataset"],
                                      path=str(exported), destination=destination, error=None)
                threading.Thread(target=run_upload, args=(dataset_path,), daemon=True).start()
                self.json_response({"status": "running", "path": str(exported),
                                    "destination": upload_job["destination"]})
                return
            if self.path == "/api/datasets-root":
                try:
                    data = self.read_json()
                    root = Path(data["path"]).expanduser().resolve()
                    if not root.is_dir():
                        raise ValueError(f"目录不存在：{root}")
                    datasets_root_state["path"] = root
                    with rows_lock:
                        active.update(rows=[], dataset=None, source=None, manifest=None,
                                      state_dir=None, state_file=None, reviews_file=None,
                                      trash_file=None, export_path=None)
                    self.json_response({"root": str(root), "datasets": list_datasets(root, cache_dir)})
                except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                    self.json_response({"error": str(exc)}, 400)
                return
            if self.path == "/api/load":
                try:
                    data = self.read_json()
                    selected = Path(data["dataset"]).expanduser().resolve()
                    if not dataset_root(selected):
                        raise ValueError("所选目录不是有效的 LeRobot 数据集")
                    if not load_lock.acquire(blocking=False):
                        self.json_response({"error": "已有 Step4 数据集加载任务正在运行"}, 409)
                        return
                    with job_lock:
                        load_job.update(status="running", dataset=selected.name, error=None)
                    threading.Thread(target=run_load, args=(selected, bool(data.get("force"))),
                                     daemon=True).start()
                    self.json_response({"status": "running", "dataset": selected.name})
                except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                    self.json_response({"error": str(exc)}, 400)
                return
            if self.path in ("/api/review", "/api/trash"):
                try:
                    data = self.read_json()
                    batch, episode, status = data["batch"], data["episode"], data["status"]
                    with rows_lock:
                        index = next((i for i, row in enumerate(active["rows"])
                                      if row["batch"] == batch and row["episode_index"] == episode), None)
                        if index is None:
                            raise ValueError("episode 不存在")
                        path = active["trash_file"] if self.path == "/api/trash" else active["reviews_file"]
                        entries = self.read_state_file(path)
                        key = f"{batch}:{episode}"
                        if self.path == "/api/trash":
                            if status == "trashed":
                                entries[key] = {"batch": batch, "episode_index": episode}
                            elif status == "restored":
                                entries.pop(key, None)
                            else:
                                raise ValueError("无效的垃圾箱操作")
                        elif status in ("approved", "relabel"):
                            if status == "approved" and not active["rows"][index].get("video"):
                                raise ValueError("缺少视频的 episode 不能审核通过")
                            entries[key] = {"status": status, "batch": batch,
                                            "episode_index": episode}
                        elif status == "unreviewed":
                            entries.pop(key, None)
                        else:
                            raise ValueError("无效的复核状态")
                        self.write_state_file(path, entries)
                    self.json_response({"ok": True})
                except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                    self.json_response({"error": str(exc)}, 400)
                return
            if self.path != "/api/boundary":
                self.send_error(404)
                return
            try:
                data = self.read_json()
                key = f"{data['batch']}:{data['episode']}"
                with rows_lock:
                    row = next((item for item in active["rows"]
                                if f"{item['batch']}:{item['episode_index']}" == key), None)
                    cut = data.get("frame")
                    if row is None or type(cut) is not int or not 0 < cut < row["frames"]:
                        raise ValueError("切点帧号无效")
                    edits = load_state()
                    prior = edits.get(key, {})
                    if data.get("revision", 0) != prior.get("revision", 0):
                        self.json_response({"error": "切点已被其他修改更新，请重新加载 episode"}, 409)
                        return
                    record = {"batch": row["batch"], "episode": row["episode_index"],
                              "frame": cut, "seconds": cut / row["fps"],
                              "revision": prior.get("revision", 0) + 1}
                    edits[key] = record
                    state_file = active["state_file"]
                    temporary = state_file.with_suffix(".tmp")
                    temporary.write_text(json.dumps(edits, ensure_ascii=False, indent=2))
                    temporary.replace(state_file)
                self.json_response(record)
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                self.json_response({"error": str(exc)}, 400)

        def read_json(self):
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 8192:
                raise ValueError("无效的请求")
            return json.loads(self.rfile.read(size))

        @staticmethod
        def read_state_file(path):
            return json.loads(path.read_text()) if path and path.is_file() else {}

        @staticmethod
        def write_state_file(path, entries):
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(entries, ensure_ascii=False, indent=2))
            temporary.replace(path)

        def json_response(self, payload, status=200):
            send(self, payload, status=status)

        def log_message(self, fmt, *values):
            return

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Step4 review: http://{args.host}:{server.server_port}/\nLeRobot root: {datasets_root_state['path']}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
