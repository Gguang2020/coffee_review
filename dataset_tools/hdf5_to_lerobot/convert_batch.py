"""Local web UI for batch conversion with convert_hdf5_to_lerobot.py."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import signal
import sys
import subprocess
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import h5py
from episode_filter import select_hdf5_episodes


TRIM_DIR = Path(__file__).resolve().parents[1] / "trim"
sys.path.insert(0, str(TRIM_DIR))
from serve_trim_review import analyze_episode, camera_frame, send_camera_frames, prefix_statistics, send_prefix_statistics
from trim_static_prefix import detector_options, validate_options


DEFAULT_CONVERTER = Path(__file__).resolve().with_name("convert_hdf5_to_lerobot.py")
DEFAULT_REPO_ROOT = Path("/home/astribot/work/ImitationLearning/robot-learning-framework")


def automatic_dataset_workers(cpu_count=None, available_memory_bytes=None):
    """Choose a conservative dataset concurrency from available CPU and memory."""
    cpu_count = (os.cpu_count() or 1) if cpu_count is None else cpu_count
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            cpu_count = min(cpu_count, max(1, int(quota) // int(period)))
    except (OSError, ValueError, ZeroDivisionError):
        pass
    if available_memory_bytes is None:
        available_memory_bytes = 0
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    available_memory_bytes = int(line.split()[1]) * 1024
                    break
        except (OSError, ValueError, IndexError):
            pass
        for limit_path, usage_path in (
            (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
            (Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
             Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")),
        ):
            try:
                limit_text = limit_path.read_text().strip()
                if limit_text != "max":
                    limit = int(limit_text)
                    if limit < 1 << 60:
                        usage = int(usage_path.read_text().strip())
                        available_memory_bytes = min(available_memory_bytes, max(0, limit - usage))
                        break
            except (OSError, ValueError):
                continue
    cpu_workers = max(1, cpu_count // 4)
    memory_workers = max(1, available_memory_bytes // (8 * 1024**3)) if available_memory_bytes else 1
    return min(8, cpu_workers, memory_workers)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0,
                        help="网页端口，默认自动选择空闲端口")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--open-browser", action="store_true", help="启动服务后打开浏览器")
    parser.add_argument("--converter", type=Path, default=DEFAULT_CONVERTER)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT,
                        help="提供 src 和 LeRobot 依赖模块的 robot-learning-framework 根目录")
    parser.add_argument("--python", default="/home/astribot/miniconda3/envs/robot_learning/bin/python",
                        help="运行转换脚本的 Python 解释器")
    parser.add_argument("--max-parallel-datasets", type=int, default=0,
                        help="同时运行的数据集转换进程数，0 表示根据 CPU 和内存自动设置（默认：自动，最多 8）")
    args = parser.parse_args()
    if args.max_parallel_datasets < 0:
        parser.error("--max-parallel-datasets 必须为 0（自动）或正整数")
    if args.max_parallel_datasets == 0:
        args.max_parallel_datasets = automatic_dataset_workers()
    args.converter = args.converter.expanduser().resolve()
    args.repo_root = args.repo_root.expanduser().resolve()
    jobs = {}
    job_processes = {}
    job_reservations = {}
    jobs_lock = threading.Lock()
    active_dataset_paths = set()
    task_executor = ThreadPoolExecutor(max_workers=args.max_parallel_datasets)
    print(f"最大同时处理数据集数：{args.max_parallel_datasets}", flush=True)

    trim_parser = argparse.ArgumentParser(add_help=False)
    detector_options(trim_parser)
    trim_defaults = vars(trim_parser.parse_args([]))

    def trim_params(values):
        if not isinstance(values, dict):
            raise ValueError("裁剪参数无效")
        params = {k: type(default)(str(values.get(k, default))) for k, default in trim_defaults.items()}
        validate_options(argparse.Namespace(**params))
        return params

    def review_params(query):
        params = trim_params(query)
        side = query.get("side", "head")
        if side not in ("head", "tail"):
            raise ValueError("裁剪端点无效")
        return {**params, "side": side, "both_ends": query.get("both_ends") == "1"}

    def directory(path_value):
        path = Path(path_value).expanduser().resolve()
        if not path.is_dir():
            raise ValueError(f"目录不存在：{path}")
        return path

    def lerobot_dataset_for_source(source):
        expected = source / "lerobot_so3_data_30hz"
        if (expected / "meta" / "episodes.jsonl").is_file():
            return expected
        candidates = sorted({path.parent.parent for path in source.rglob("episodes.jsonl")
                             if path.parent.name == "meta" and path.is_file()})
        if len(candidates) == 1:
            return candidates[0]
        if not candidates:
            raise ValueError(f"数据目录内未找到 LeRobot meta/episodes.jsonl：{source}")
        raise ValueError(f"数据目录内找到多个 LeRobot 数据集，请保留一个：{source}")

    def filter_preview(source):
        hdf5_dir = source / "hdf5"
        hdf5_count = sum(path.is_file() and path.suffix.lower() in (".h5", ".hdf5")
                         for path in hdf5_dir.iterdir())
        lerobot_path = lerobot_dataset_for_source(source)
        selected_count = len(select_hdf5_episodes(hdf5_dir, lerobot_path))
        return {"source": str(source), "lerobot_path": str(lerobot_path),
                "hdf5_count": hdf5_count, "selected_count": selected_count}

    def stop_job(job_id):
        with jobs_lock:
            job = jobs.get(job_id)
            if not job:
                raise ValueError("转换任务不存在")
            if job["state"] in ("done", "failed", "stopped"):
                return {"state": job["state"], "stopping": False}
            job["cancel_requested"] = True
            job["state"] = "stopping"
            processes = tuple(job_processes.get(job_id, {}).values())
        for process in processes:
            if process.poll() is None:
                try:
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGTERM)
                    else:
                        process.terminate()
                except ProcessLookupError:
                    pass
        return {"state": "stopping", "stopping": True}

    def list_dirs(path):
        result = []
        for child in sorted(path.iterdir(), key=lambda item: item.name.lower()):
            if child.is_dir():
                labels_dir = child / "Labels"
                has_hdf5 = (child / "hdf5").is_dir() and any(
                    file.is_file() and file.suffix.lower() in (".h5", ".hdf5")
                    for file in (child / "hdf5").iterdir()
                )
                has_labels = labels_dir.is_dir() and next(labels_dir.rglob("*.json"), None) is not None
                lerobot_path = None
                try:
                    lerobot_path = lerobot_dataset_for_source(child)
                except ValueError:
                    pass
                result.append({"name": child.name, "path": str(child), "has_hdf5": has_hdf5,
                               "has_labels": has_labels, "has_lerobot": lerobot_path is not None,
                               "lerobot_path": str(lerobot_path) if lerobot_path else ""})
        return result

    def output_status(output, dataset_name, source=None):
        output_dir = output / dataset_name / "lerobot_so3_data_30hz"
        info_path = output_dir / "meta" / "info.json"
        if not output_dir.exists():
            return {"state": "new", "episodes": 0, "frames": 0}
        if not info_path.is_file():
            return {"state": "incomplete", "episodes": 0, "frames": 0}
        try:
            info = json.loads(info_path.read_text())
            episodes = int(info.get("total_episodes", 0))
            frames = int(info.get("total_frames", 0))
        except (OSError, ValueError, TypeError):
            return {"state": "incomplete", "episodes": 0, "frames": 0}
        has_parquet = any((output_dir / "data").rglob("*.parquet"))
        expected_video_topics = 0
        if source is not None:
            hdf5_files = sorted(p for p in (source / "hdf5").glob("*") if p.suffix.lower() in (".h5", ".hdf5"))
            if hdf5_files:
                try:
                    with h5py.File(hdf5_files[0], "r") as hdf5_file:
                        video_topics = []

                        def is_exported_video(name, obj):
                            parts = name.split("/")
                            return (
                                isinstance(obj, h5py.Dataset)
                                and name.endswith("/rgb")
                                and len(parts) == 3
                                and parts[0] == "images_dict"
                                and parts[1] in {"head", "left", "right"}
                            )

                        hdf5_file.visititems(
                            lambda name, obj: video_topics.append(name) if is_exported_video(name, obj) else None
                        )
                        expected_video_topics = len(video_topics)
                except OSError:
                    return {"state": "incomplete", "episodes": episodes, "frames": frames}
        actual_videos = int(info.get("total_videos", 0))
        videos_complete = not expected_video_topics or actual_videos >= episodes * expected_video_topics
        if episodes > 0 and frames > 0 and has_parquet and videos_complete:
            return {"state": "converted", "episodes": episodes, "frames": frames}
        return {"state": "incomplete", "episodes": episodes, "frames": frames}

    def start_job(data):
        sources = data.get("sources")
        if not isinstance(sources, list) or not sources or len(sources) > 200:
            raise ValueError("请选择 1 到 200 个数据目录")
        output_value = str(data.get("output_path", "")).strip()
        if not output_value:
            raise ValueError("请输入输出根目录")
        output = Path(output_value).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        fps = int(data.get("fps", 30))
        nproc = int(data.get("nproc", 2))
        nthreads = int(data.get("nthreads", 2))
        episode_workers = int(data.get("episode_workers", 2))
        if not 1 <= episode_workers <= 64:
            raise ValueError("每个数据集的 episode 并发数必须在 1 到 64 之间")
        if not 1 <= fps <= 240 or not 1 <= nproc <= 64 or not 1 <= nthreads <= 64:
            raise ValueError("fps、进程数或线程数超出范围")
        robot_type = str(data.get("robot_type", "S1-stationary")).strip()
        coarse_prompt = str(data.get("coarse_prompt", "")).strip()
        filter_with_lerobot = bool(data.get("filter_with_lerobot"))
        trim_prefix = bool(data.get("trim_static_prefix"))
        trim_suffix = bool(data.get("trim_static_suffix"))
        trim_options = trim_params(data.get("trim_options", {})) if trim_prefix or trim_suffix else None
        trim_flags = []
        if data.get("trim_static_prefix") or data.get("trim_static_suffix"):
            params = trim_params(data.get("trim_options", {}))
            if data.get("trim_static_prefix"):
                trim_flags.append("--trim-static-prefix")
            if data.get("trim_static_suffix"):
                trim_flags.append("--trim-static-suffix")
            for key, value in params.items():
                trim_flags.extend(["--" + key.replace("_", "-"), str(value)])
        tasks = []
        seen = set()
        dataset_names = set()
        for item in sources:
            source = directory(item.get("path", ""))
            if source in seen:
                continue
            seen.add(source)
            hdf5_dir = source / "hdf5"
            has_hdf5 = hdf5_dir.is_dir() and any(
                file.is_file() and file.suffix.lower() in (".h5", ".hdf5") for file in hdf5_dir.iterdir()
            )
            if not has_hdf5:
                try:
                    lerobot_path = lerobot_dataset_for_source(source)
                except ValueError as error:
                    raise ValueError(f"目录中没有 HDF5 文件或有效的 LeRobot 数据集：{source}") from error
                if not (trim_prefix or trim_suffix):
                    raise ValueError("选择 LeRobot 输入时，请勾选开头或结尾静止帧裁剪")
                name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(item.get("dataset_name") or source.name)).strip("_.-")
                if name == "lerobot_so3_data_30hz":
                    name = source.parent.name
                name = name.removesuffix("_trimmed") + "_trimmed"
                if not name or name in dataset_names:
                    raise ValueError(f"无效或重复的 LeRobot 输出名称：{name}")
                dataset_names.add(name)
                trim_output = output / name / lerobot_path.name
                if trim_output.exists():
                    raise ValueError(f"LeRobot 裁剪输出目录已存在：{trim_output}")
                tasks.append({"source": str(lerobot_path), "name": name,
                              "kind": "lerobot_trim", "trim_output": str(trim_output),
                              "trim_static_prefix": trim_prefix, "trim_static_suffix": trim_suffix,
                              "trim_options": trim_options,
                              "episodes_total": len(read_jsonl(lerobot_path / "meta" / "episodes.jsonl")),
                              "coarse_prompt": "", "filter_lerobot_path": "",
                              "force_reconvert": False})
                continue
            filter_lerobot_path = lerobot_dataset_for_source(source) if filter_with_lerobot else None
            if filter_lerobot_path is not None:
                select_hdf5_episodes(hdf5_dir, filter_lerobot_path)
            name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(item.get("dataset_name") or source.name)).strip("_.-")
            if not name:
                raise ValueError(f"无效的数据集名称：{source}")
            if name in dataset_names:
                raise ValueError(f"输出数据集名称重复：{name}")
            dataset_names.add(name)
            labels_dir = source / "Labels"
            has_label_files = labels_dir.is_dir() and next(labels_dir.rglob("*.json"), None) is not None
            task_prompt = coarse_prompt
            if not task_prompt and not has_label_files:
                task_prompt = "Complete the task"
            tasks.append({"source": str(source), "name": name, "kind": "hdf5_convert", "coarse_prompt": task_prompt,
                          "filter_lerobot_path": str(filter_lerobot_path) if filter_lerobot_path else "",
                          "force_reconvert": bool(item.get("force_reconvert", False))})
        if any(task["kind"] == "hdf5_convert" for task in tasks) and not args.converter.is_file():
            raise ValueError(f"转换脚本不存在：{args.converter}")
        job_id = f"{int(time.time())}-{os.urandom(4).hex()}"
        reservations = {}
        for index, task in enumerate(tasks):
            reservations[index] = {
                f"source:{Path(task['source']).resolve()}",
                f"output:{(output / task['name']).resolve()}",
            }
        with jobs_lock:
            conflicts = active_dataset_paths.intersection(
                key for keys in reservations.values() for key in keys
            )
            if conflicts:
                raise ValueError("所选数据集已有转换任务正在运行，请等待任务完成")
            active_dataset_paths.update(key for keys in reservations.values() for key in keys)
            jobs[job_id] = {
                "id": job_id,
                "state": "queued" if tasks else "done",
                "current": 0,
                "total": len(tasks),
                "remaining": len(tasks),
                "tasks": [{**task, "state": "queued", "phase": "等待中", "percent": 0,
                           "episode": 0, "episodes": task.get("episodes_total", 0), "log": ""} for task in tasks],
                "error": "",
                "cancel_requested": False,
            }
            job_processes[job_id] = {}
            job_reservations[job_id] = reservations

        def finish_task(index, state, phase, error="", episodes=None):
            with jobs_lock:
                job = jobs[job_id]
                task_progress = job["tasks"][index]
                task_progress["state"] = state
                task_progress["phase"] = phase
                if state == "done" or phase == "已转换，跳过重转":
                    task_progress["percent"] = 100
                if episodes is not None:
                    task_progress["episodes"] = episodes
                if error:
                    job["error"] = "; ".join(filter(None, (job["error"], error)))
                job["current"] = sum(
                    item["state"] in ("done", "failed", "skipped", "stopped")
                    for item in job["tasks"]
                )
                job["remaining"] -= 1
                reservation_keys = job_reservations[job_id].pop(index, set())
                active_dataset_paths.difference_update(reservation_keys)
                if job["remaining"] == 0:
                    if job["cancel_requested"]:
                        job["state"] = "stopped"
                    elif any(item["state"] == "failed" for item in job["tasks"]):
                        job["state"] = "failed"
                    else:
                        job["state"] = "done"
                    job_processes.pop(job_id, None)
                    job_reservations.pop(job_id, None)

        def run_task(index, task):
            with jobs_lock:
                job = jobs[job_id]
                if job["cancel_requested"]:
                    should_skip = True
                else:
                    should_skip = False
                    job["state"] = "running"
            if should_skip:
                finish_task(index, "skipped", "已停止")
                return

            process = None
            try:
                status = (output_status(output, task["name"], Path(task["source"]))
                          if task["kind"] == "hdf5_convert" else {"state": "new"})
                if status["state"] == "converted" and not task["force_reconvert"]:
                    finish_task(index, "skipped", "已转换，跳过重转", episodes=status["episodes"])
                    return

                with jobs_lock:
                    job = jobs[job_id]
                    if job["cancel_requested"]:
                        should_skip = True
                    else:
                        should_skip = False
                        task_progress = job["tasks"][index]
                        task_progress["state"] = "running"
                        task_progress["phase"] = (
                            "裁剪 LeRobot 数据集" if task["kind"] == "lerobot_trim"
                            else "正在重新转换" if task["force_reconvert"] else "启动转换器"
                        )
                if should_skip:
                    finish_task(index, "skipped", "已停止")
                    return

                if task["kind"] == "lerobot_trim":
                    trim_script = TRIM_DIR / "trim_static_prefix.py"
                    command = [args.python, str(trim_script), task["source"],
                               "--output", task["trim_output"]]
                    if task["trim_static_prefix"]:
                        command.append("--trim-static-prefix")
                    if task["trim_static_suffix"]:
                        command.append("--trim-static-suffix")
                    for key, value in task["trim_options"].items():
                        command.extend(["--" + key.replace("_", "-"), str(value)])
                else:
                    command = [args.python, str(args.converter), "--raw-path", task["source"],
                               "--output-path", str(output), "--dataset-name", task["name"],
                               "--fps", str(fps), "--robot-type", robot_type,
                               "--nproc", str(nproc), "--nthreads", str(nthreads),
                               "--episode-workers", str(episode_workers)]
                    command.extend(trim_flags)
                    if task["filter_lerobot_path"]:
                        command.extend(["--filter-lerobot-path", task["filter_lerobot_path"]])
                    if task["coarse_prompt"]:
                        command.extend(["--coarse-prompt", task["coarse_prompt"]])
                    if data.get("replace_state_with_action"):
                        command.append("--replace-state-with-action")
                    if data.get("save_original_state"):
                        command.append("--save-original-state")

                environment = os.environ.copy()
                python_bin = Path(args.python)
                if python_bin.is_absolute():
                    environment["PATH"] = str(python_bin.parent) + os.pathsep + environment.get("PATH", "")
                environment["HDF5_USE_FILE_LOCKING"] = "FALSE"
                process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True, bufsize=1, cwd=args.repo_root, env=environment,
                                           start_new_session=(os.name == "posix"))
                with jobs_lock:
                    job_processes[job_id][index] = process
                    cancel_requested = jobs[job_id]["cancel_requested"]
                if cancel_requested:
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGTERM)
                    else:
                        process.terminate()

                for line in process.stdout:
                    with jobs_lock:
                        task_progress = jobs[job_id]["tasks"][index]
                        task_progress["log"] = (task_progress["log"] + line)[-30000:]
                        if "Processing JSON Annotations" in line:
                            task_progress["phase"] = "处理标注"
                        if "Successfully processed" in line and "HDF5 files" in line:
                            task_progress["phase"] = "准备转换 episodes"
                            task_progress["percent"] = max(task_progress["percent"], 15)
                        if "Found " in line and " episodes" in line:
                            match = re.search(r"Found\s+(\d+)\s+episodes", line)
                            if match:
                                task_progress["episodes"] = int(match.group(1))
                                task_progress["phase"] = "转换 episodes"
                                task_progress["percent"] = max(task_progress["percent"], 15)
                        episode_match = re.search(r"Processing\s+(\d+)/(\d+):", line)
                        if episode_match and int(episode_match.group(2)) > 0:
                            current_episode, episode_count = map(int, episode_match.groups())
                            task_progress["phase"] = "转换 episodes"
                            task_progress["episode"] = current_episode
                            task_progress["episodes"] = episode_count
                            task_progress["percent"] = 15 + int(80 * (current_episode - 1) / episode_count)
                        if "Conversion completed!" in line:
                            task_progress["phase"] = "整理完成"
                            task_progress["percent"] = max(task_progress["percent"], 97)
                        trim_match = re.search(r"(\d{6}) → (\d{6}) · 保留 (\d+)/(\d+) 帧", line)
                        if trim_match:
                            task_progress["phase"] = "裁剪 LeRobot 视频与 Parquet"
                            task_progress["episode"] += 1
                            count = max(1, task_progress["episodes"])
                            task_progress["percent"] = min(99, int(task_progress["episode"] * 100 / count))
                return_code = process.wait()
                with jobs_lock:
                    job_processes[job_id].pop(index, None)
                    cancel_requested = jobs[job_id]["cancel_requested"]
                if cancel_requested:
                    finish_task(index, "stopped", "已停止")
                elif return_code == 0:
                    finish_task(index, "done", "完成")
                else:
                    finish_task(index, "failed", "失败",
                                f"{task['name']} 转换失败，退出码 {return_code}")
            except Exception as exc:
                if process is not None:
                    if process.poll() is None:
                        try:
                            if os.name == "posix":
                                os.killpg(process.pid, signal.SIGTERM)
                            else:
                                process.terminate()
                        except ProcessLookupError:
                            pass
                        process.wait()
                    with jobs_lock:
                        job_processes[job_id].pop(index, None)
                finish_task(index, "failed", "失败", f"{task['name']} 转换失败：{exc}")

        if not tasks:
            return job_id
        for index, task in enumerate(tasks):
            task_executor.submit(run_task, index, task)
        return job_id

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, value, status=200):
            payload = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            request = urlparse(self.path)
            if request.path in ("/", "/trim-review"):
                page = TRIM_DIR / "trim_review.html" if request.path == "/trim-review" else Path(__file__).with_name("convert_batch.html")
                payload = page.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif request.path == "/api/catalog":
                self.send_json({"defaults": trim_defaults, "files": []})
            elif request.path in ("/api/samples", "/api/analysis", "/api/frame", "/api/frames", "/api/prefix-stats"):
                query = {k: v[-1] for k, v in parse_qs(request.query).items()}
                try:
                    if request.path in ("/api/samples", "/api/prefix-stats"):
                        folder = directory(query["source"]) / "hdf5"
                        files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in (".h5", ".hdf5")]
                        if request.path == "/api/prefix-stats":
                            send_prefix_statistics(self, files, review_params(query), self.send_json)
                        else:
                            samples = prefix_statistics(files, review_params(query))["samples"]
                            self.send_json({"files": [sample["path"] for sample in samples]})
                        return
                    path = Path(query["episode"])
                    if path.suffix.lower() not in (".hdf5", ".h5") or path.parent.name != "hdf5" or not path.is_file():
                        raise ValueError("请选择任务目录下的 HDF5 样本")
                    if request.path == "/api/analysis":
                        self.send_json(analyze_episode(path, review_params(query)))
                    elif request.path == "/api/frames":
                        send_camera_frames(self, path, query["camera"], int(query["focus"]))
                    else:
                        photo = camera_frame(path, query["camera"], int(query["frame"]), path.stat().st_mtime_ns)
                        self.send_response(200)
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Content-Length", str(len(photo)))
                        self.end_headers()
                        self.wfile.write(photo)
                except (BrokenPipeError, ConnectionResetError):
                    return
                except (KeyError, ValueError, OSError, TypeError, IndexError) as exc:
                    self.send_json({"error": str(exc)}, 400)
            elif request.path == "/api/filter-preview":
                try:
                    query = parse_qs(request.query)
                    source = directory(query.get("source", [""])[0])
                    self.send_json(filter_preview(source))
                except (ValueError, OSError, TypeError, KeyError) as exc:
                    self.send_json({"error": str(exc)}, 400)
            elif request.path == "/api/browse":
                try:
                    path = directory(parse_qs(request.query).get("path", [""])[0])
                    query = parse_qs(request.query)
                    output_value = query.get("output", [""])[0].strip()
                    output = Path(output_value).expanduser().resolve() if output_value else None
                    entries = list_dirs(path)
                    if output:
                        for item in entries:
                            if item["has_hdf5"]:
                                item.update(output_status(output, item["name"], Path(item["path"])))
                    self.send_json({"path": str(path), "entries": entries})
                except (ValueError, OSError) as exc:
                    self.send_json({"error": str(exc)}, 400)
            elif request.path == "/api/status":
                query = parse_qs(request.query)
                output_value = query.get("output", [""])[0].strip()
                dataset_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", query.get("name", [""])[0]).strip("_.-")
                if not output_value or not dataset_name:
                    self.send_json({"error": "输出目录或数据集名称无效"}, 400)
                else:
                    output = Path(output_value).expanduser().resolve()
                    source_value = query.get("source", [""])[0].strip()
                    source = directory(source_value) if source_value else None
                    self.send_json(output_status(output, dataset_name, source))
            elif request.path == "/api/job":
                job_id = parse_qs(request.query).get("id", [""])[0]
                with jobs_lock:
                    job = jobs.get(job_id)
                    snapshot = json.loads(json.dumps(job)) if job else None
                self.send_json(snapshot or {"error": "任务不存在"}, 200 if snapshot else 404)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path == "/api/stop":
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size < 4096:
                        raise ValueError("请求内容无效")
                    request = json.loads(self.rfile.read(size))
                    self.send_json(stop_job(str(request.get("job_id", ""))))
                except (ValueError, TypeError, json.JSONDecodeError) as exc:
                    self.send_json({"error": str(exc)}, 400)
                return
            if self.path != "/api/convert":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size < 256 * 1024:
                    raise ValueError("请求内容无效")
                job_id = start_job(json.loads(self.rfile.read(size)))
                self.send_json({"job_id": job_id})
            except (ValueError, TypeError, KeyError, OSError, json.JSONDecodeError) as exc:
                self.send_json({"error": str(exc)}, 400)

        def log_message(self, fmt, *values):
            return

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    host = "127.0.0.1" if args.host in ("", "0.0.0.0") else args.host
    url = f"http://{host}:{server.server_port}/"
    print(url, flush=True)
    if args.open_browser:
        threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
