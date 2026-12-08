#!/usr/bin/env python3
"""Serve a joint Step2 and Step4 segmentation review page."""

import argparse
from hashlib import sha256
import importlib.util
import json
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

step4_server = importlib.util.spec_from_file_location(
    "coffee_step4_server", Path(__file__).resolve().parents[1] / "coffee step4" / "serve_step4.py"
)
step4_server_module = importlib.util.module_from_spec(step4_server)
step4_server.loader.exec_module(step4_server_module)
prepare_browser_video = step4_server_module.prepare_browser_video


def dataset_root(path):
    if (path / "meta" / "info.json").is_file():
        return path
    nested = path / "lerobot_so3_data_30hz"
    return nested if (nested / "meta" / "info.json").is_file() else None


def find_datasets(root):
    if not root or not root.is_dir():
        return []
    candidates = [root] if dataset_root(root) else sorted(root.iterdir(), key=lambda item: item.name.lower())
    results = []
    for candidate in candidates:
        source = dataset_root(candidate) if candidate.is_dir() else None
        if not source:
            continue
        try:
            info = json.loads((source / "meta" / "info.json").read_text())
            results.append({"name": candidate.name, "path": str(candidate.resolve()),
                            "episodes": info.get("total_episodes", 0),
                            "frames": info.get("total_frames", 0)})
        except (OSError, json.JSONDecodeError):
            continue
    return results


def main():
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-root", type=Path, default=project_root / "data" / "lerobot_output")
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/coffee_step2_step4_review"))
    parser.add_argument("--port", type=int, default=18818)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    datasets_root_state = {"path": args.datasets_root.expanduser().resolve()}
    cache_dir = args.cache_dir.expanduser().resolve()
    video_cache_dir = cache_dir / "browser_video"
    detector_script = Path(__file__).with_name("segment_step2_step4.py")
    page_path = Path(__file__).with_name("step2_step4_review.html")
    active = {"source": None, "dataset": None, "records": [], "cache_key": None,
              "step4_lifts": 2, "steps": [1, 2, 3, 4]}
    active_lock = threading.RLock()
    load_lock = threading.Lock()
    job_lock = threading.Lock()
    load_job = {"status": "idle", "dataset": None, "error": None}
    export_job = {"status": "idle", "dataset": None, "path": None, "error": None}
    export_run_lock = threading.Lock()
    export_job_lock = threading.Lock()

    def state_dir():
        return cache_dir / active["cache_key"] / "review_state"

    def read_edits():
        path = state_dir() / "manual_boundaries.json"
        return json.loads(path.read_text()) if path.is_file() else {}

    def read_review_state(filename):
        path = state_dir() / filename
        return json.loads(path.read_text()) if path.is_file() else {}

    def write_review_state(filename, value):
        path = state_dir() / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
        temporary.replace(path)

    def run_export(selected, dataset_name, key, step4_lifts, steps,
                   merge_cup_and_handle, merge_shutdown_and_cup, extraction_duration):
        try:
            source = dataset_root(selected)
            if not source:
                raise ValueError("所选目录不是有效的 LeRobot 数据集")
            state = cache_dir / key / "review_state"
            state.mkdir(parents=True, exist_ok=True)
            detections = cache_dir / key / (
                f"combined_cuts_step1_state_v6_step2_grasp_v7_switch_lift_v6_timing_v2_steps_{'_'.join(map(str, steps))}"
                f"_step4_{step4_lifts}.json"
            )
            exporter = project_root / "export_lerobot_with_stages.py"
            output_parent = source.parent.parent
            output_name = f"{dataset_name}_stages_annotated"
            output = output_parent / output_name
            suffix = 2
            while output.exists():
                output = output_parent / f"{output_name}_{suffix:02d}"
                suffix += 1
            command = [
                sys.executable, str(exporter),
                "--source", str(source),
                "--detections", str(detections),
                "--state-dir", str(state),
                "--trash-file", str(state / "trash.json"),
                "--output", str(output),
                "--extraction-duration", str(extraction_duration),
            ]
            if merge_shutdown_and_cup:
                command.append("--merge-shutdown-and-cup")
            if not merge_cup_and_handle:
                command.append("--separate-cup-and-handle")
            result = subprocess.run(
                command,
                capture_output=True, text=True, timeout=7200,
            )
            if result.returncode:
                raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "LeRobot 导出失败")
            report = json.loads(result.stdout)
            with export_job_lock:
                export_job.update(status="completed", dataset=dataset_name,
                                  path=report.get("path"), report=report, error=None)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError,
                subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
            with export_job_lock:
                export_job.update(status="failed", dataset=dataset_name, error=str(exc))
        finally:
            export_run_lock.release()

    def run_load(selected, force, step4_lifts, steps):
        try:
            source = dataset_root(selected)
            if not source:
                raise ValueError("所选目录不是有效的 LeRobot 数据集")
            key = sha256(str(source.resolve()).encode()).hexdigest()[:20]
            report = cache_dir / key / f"combined_cuts_step1_state_v6_step2_grasp_v7_switch_lift_v6_timing_v2_steps_{'_'.join(map(str, steps))}_step4_{step4_lifts}.json"
            report.parent.mkdir(parents=True, exist_ok=True)
            if force or not report.is_file():
                temporary = report.with_suffix(".tmp.json")
                result = subprocess.run(
                    [sys.executable, str(detector_script), str(source), "--output", str(temporary),
                     "--step4-lifts", str(step4_lifts), "--steps", *map(str, steps)],
                    capture_output=True, text=True, timeout=7200,
                )
                if result.returncode:
                    raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "联合切分失败")
                temporary.replace(report)
            records = json.loads(report.read_text())
            info = json.loads((source / "meta" / "info.json").read_text())
            video_keys = [key_name for key_name, feature in info["features"].items()
                          if feature.get("dtype") == "video"]
            video_key = next((key_name for key_name in video_keys if "head" in key_name),
                             video_keys[0] if video_keys else None)
            if video_key:
                for record in records:
                    index = record["episode_index"]
                    video = source / info["video_path"].format(
                        episode_chunk=index // info["chunks_size"],
                        episode_index=index, video_key=video_key,
                    )
                    record["video_exists"] = video.is_file()
            with active_lock:
                active.update(source=source, dataset=selected.name, records=records, cache_key=key,
                              step4_lifts=step4_lifts, steps=list(steps))
            (cache_dir / key / "review_state").mkdir(parents=True, exist_ok=True)
            with job_lock:
                load_job.update(status="completed", dataset=selected.name, error=None)
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
            with job_lock:
                load_job.update(status="failed", dataset=selected.name, error=str(exc))
        finally:
            load_lock.release()

    def send(handler, value, status=200, content_type="application/json; charset=utf-8"):
        body = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False).encode()
        handler.send_response(status)
        handler.send_header("Content-Type", content_type)
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Cache-Control", "no-store")
        handler.end_headers()
        if handler.command != "HEAD":
            handler.wfile.write(body)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            request = urlparse(self.path)
            if request.path == "/":
                send(self, page_path.read_bytes(), content_type="text/html; charset=utf-8")
            elif request.path == "/api/datasets":
                root = datasets_root_state["path"]
                send(self, {"root": str(root), "datasets": find_datasets(root)})
            elif request.path == "/api/status":
                with job_lock:
                    send(self, dict(load_job))
            elif request.path == "/api/export-status":
                with export_job_lock:
                    send(self, dict(export_job))
            elif request.path == "/api/episodes":
                with active_lock:
                    edits = read_edits() if active["source"] else {}
                    reviews = read_review_state("reviews.json") if active["source"] else {}
                    trashed = read_review_state("trash.json") if active["source"] else {}
                    records = []
                    for row in active["records"]:
                        key = f"{active['dataset']}:{row['episode_index']}"
                        records.append({**row, "manual_boundaries": edits.get(key),
                                        "review_status": reviews.get(key, {}).get("status", "unreviewed"),
                                        "trashed": key in trashed})
                    send(self, {"dataset": active["dataset"], "episodes": records,
                                "steps": active["steps"]})
            elif request.path == "/api/signals":
                try:
                    episode_index = int(parse_qs(request.query).get("episode", ["-1"])[0])
                    with active_lock:
                        row = next((item for item in active["records"]
                                    if item["episode_index"] == episode_index), None)
                        if row is None:
                            raise IndexError
                        source = active["source"]
                    if source is None:
                        raise IndexError
                    info = json.loads((source / "meta" / "info.json").read_text())
                    import numpy as np
                    import pyarrow.parquet as pq
                    command_key = "cartesian_so3_dict.cartesian_pose_command"
                    state_key = "cartesian_so3_dict.cartesian_pose_state"
                    original_key = "cartesian_so3_dict.cartesian_pose_original_state"
                    episode = row["episode_index"]
                    relative = info["data_path"].format(
                        episode_chunk=episode // info["chunks_size"], episode_index=episode)
                    table = pq.read_table(source / relative, columns=[command_key, state_key, original_key])
                    commands = np.asarray(table[command_key].to_pylist(), dtype=float)
                    states = np.asarray(table[state_key].to_pylist(), dtype=float)
                    originals = np.asarray(table[original_key].to_pylist(), dtype=float)
                    command_names = info["features"][command_key]["names"]
                    state_names = info["features"][state_key]["names"]
                    original_names = info["features"][original_key]["names"]
                    right_gripper = commands[:, command_names.index("right_gripper_action_0")]
                    left_gripper = commands[:, command_names.index("left_gripper_action_0")]
                    original_gripper_name = next((name for name in ("right_gripper_state_0",
                                                                     "right_gripper_original_state_0")
                                                   if name in original_names), None)
                    left_z = commands[:, command_names.index("left_arm_action_2")]
                    right_position = states[:, [state_names.index(f"right_arm_state_{axis}")
                                                for axis in range(3)]]
                    left_position = commands[:, [command_names.index(f"left_arm_action_{axis}")
                                                 for axis in range(3)]]
                    left_state_position = states[:, [state_names.index(f"left_arm_state_{axis}")
                                                     for axis in range(3)]]
                    chassis_state = states[:, [state_names.index(f"chassis_state_{axis}")
                                               for axis in range(3)]]
                    left_gripper_state = states[:, state_names.index("left_gripper_state_0")]
                    finite = lambda values: np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0).tolist()
                    send(self, {"episode_index": episode, "frames": len(commands), "fps": info["fps"],
                                "right_gripper_command": finite(right_gripper),
                                "left_gripper_command": finite(left_gripper),
                                "right_arm_state_position": finite(right_position),
                                "left_arm_command_position": finite(left_position),
                                "right_gripper_state": finite(states[:, state_names.index("right_gripper_state_0")])
                                if "right_gripper_state_0" in state_names else None,
                                "left_gripper_state": finite(left_gripper_state),
                                "left_arm_command_z": finite(left_z),
                                "right_arm_command_z": finite(commands[:, command_names.index("right_arm_action_2")]),
                                "left_arm_state_position": finite(left_state_position),
                                "chassis_state": finite(chassis_state)})
                except (IndexError, OSError, KeyError, ValueError, TypeError):
                    send(self, {"error": "无法读取该 episode 的切分信号"}, 404)
            elif request.path == "/video":
                try:
                    episode_index = int(parse_qs(request.query).get("episode", ["-1"])[0])
                    with active_lock:
                        record = next((item for item in active["records"]
                                       if item["episode_index"] == episode_index), None)
                        if record is None:
                            raise IndexError
                        source = active["source"]
                    info = json.loads((source / "meta" / "info.json").read_text())
                    video_keys = [key_name for key_name, feature in info["features"].items()
                                  if feature.get("dtype") == "video"]
                    video_key = next((key_name for key_name in video_keys if "head" in key_name),
                                     video_keys[0] if video_keys else None)
                    if not video_key:
                        raise FileNotFoundError
                    episode = record["episode_index"]
                    video = source / info["video_path"].format(
                        episode_chunk=episode // info["chunks_size"],
                        episode_index=episode, video_key=video_key)
                    if not video.is_file():
                        raise FileNotFoundError
                    self.send_video(prepare_browser_video(video, video_cache_dir))
                except (IndexError, OSError, ValueError, TypeError, RuntimeError):
                    self.send_error(404)
            else:
                self.send_error(404)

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
            self.send_response(status)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with path.open("rb") as source:
                source.seek(start)
                remaining = end - start + 1
                while remaining:
                    block = source.read(min(1024 * 1024, remaining))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 8192:
                    raise ValueError("无效请求")
                data = json.loads(self.rfile.read(size))
                if self.path == "/api/root":
                    root = Path(data["path"]).expanduser().resolve()
                    if not root.is_dir():
                        raise ValueError(f"目录不存在：{root}")
                    datasets_root_state["path"] = root
                    send(self, {"root": str(root), "datasets": find_datasets(root)})
                    return
                if self.path == "/api/load":
                    selected = Path(data["dataset"]).expanduser().resolve()
                    selected.relative_to(datasets_root_state["path"])
                    if not dataset_root(selected):
                        raise ValueError("所选目录不是有效的 LeRobot 数据集")
                    step4_lifts = int(data.get("step4_lifts", 2))
                    if step4_lifts not in (1, 2):
                        raise ValueError("Step4 检测次数只能选择 1 或 2")
                    steps = sorted(set(int(step) for step in data.get("steps", [1, 2, 3, 4])))
                    if not steps or any(step not in (1, 2, 3, 4) for step in steps):
                        raise ValueError("至少选择一种有效切分方法（Step1 至 Step4）")
                    if not load_lock.acquire(blocking=False):
                        send(self, {"error": "已有数据集正在计算切点"}, 409)
                        return
                    with job_lock:
                        load_job.update(status="running", dataset=selected.name, error=None)
                    threading.Thread(target=run_load,
                                     args=(selected, bool(data.get("force")), step4_lifts, steps),
                                     daemon=True).start()
                    send(self, {"status": "running", "dataset": selected.name})
                    return
                if self.path in ("/api/review", "/api/trash"):
                    with active_lock:
                        batch = active["dataset"]
                        episode = data.get("episode_index")
                        row = next((item for item in active["records"]
                                    if item["episode_index"] == episode), None)
                        if row is None or type(episode) is not int or not batch:
                            raise ValueError("episode 无效")
                        key = f"{batch}:{episode}"
                        if self.path == "/api/review":
                            status = data.get("status")
                            if status not in ("approved", "relabel", "unreviewed"):
                                raise ValueError("无效的审核状态")
                            reviews = read_review_state("reviews.json")
                            if status == "unreviewed":
                                reviews.pop(key, None)
                            else:
                                reviews[key] = {"status": status, "dataset": batch,
                                                "episode_index": episode}
                            write_review_state("reviews.json", reviews)
                        else:
                            trashed = read_review_state("trash.json")
                            is_trashed = bool(data.get("trashed"))
                            if is_trashed:
                                trashed[key] = {"dataset": batch, "episode_index": episode}
                            else:
                                trashed.pop(key, None)
                            write_review_state("trash.json", trashed)
                    send(self, {"ok": True})
                    return
                if self.path == "/api/export":
                    with active_lock:
                        selected = active["source"]
                        dataset_name = active["dataset"]
                        cache_key = active["cache_key"]
                        lifts = active["step4_lifts"]
                        steps = active["steps"]
                    merge_cup_and_handle = data.get("merge_cup_and_handle", True)
                    merge_shutdown_and_cup = data.get("merge_shutdown_and_cup", False)
                    extraction_duration = int(data.get("extraction_duration", 30))
                    if type(merge_cup_and_handle) is not bool or type(merge_shutdown_and_cup) is not bool:
                        raise ValueError("合并阶段选项无效")
                    if extraction_duration not in (15, 30):
                        raise ValueError("萃取时长只能选择 15 秒或 30 秒")
                    if selected is None or not dataset_name:
                        raise ValueError("请先加载并切分一个数据集")
                    if not export_run_lock.acquire(blocking=False):
                        send(self, {"error": "已有 LeRobot 导出任务正在运行"}, 409)
                        return
                    with export_job_lock:
                        export_job.update(status="running", dataset=dataset_name, path=None,
                                          report=None, error=None)
                    threading.Thread(target=run_export,
                                     args=(selected, dataset_name, cache_key, lifts, steps,
                                           merge_cup_and_handle, merge_shutdown_and_cup, extraction_duration),
                                     daemon=True).start()
                    send(self, {"status": "running", "dataset": dataset_name})
                    return
                if self.path == "/api/boundaries":
                    with active_lock:
                        batch = active["dataset"]
                        episode = data["episode_index"]
                        row = next((item for item in active["records"]
                                    if item["episode_index"] == episode), None)
                        cuts = data["cuts"]
                        if not row or not isinstance(cuts, dict):
                            raise ValueError("episode 或切点无效")
                        cut_names = ("step1_retreat", "step2_open", "step2_regrasp",
                                     "step3_retract", "step3_middle", "step3_step4_boundary",
                                     "step4_lift_onset_2", "step4_lift_onset", "step3_switch_lift")
                        values = [cuts.get(name) for name in cut_names]
                        if any(value is not None and type(value) is not int for value in values):
                            raise ValueError("切点必须是整数帧号")
                        if any(value is not None and not 0 <= value < row["frames"] for value in values):
                            raise ValueError("切点须位于 episode 有效范围内")
                        if (values[1] is None) != (values[2] is None):
                            raise ValueError("Step2 的两个切点需要同时填写或同时留空")
                        if values[1] is not None and values[1] >= values[2]:
                            raise ValueError("Step2 两个切点须递增")
                        if values[6] is not None and values[7] is not None and values[6] >= values[7]:
                            raise ValueError("Step4 倒数第二次抬起须早于最后一次抬起")
                        cut_values = dict(zip(cut_names, values))
                        step3_start = cut_values["step3_retract"]
                        step3_middle = cut_values["step3_middle"]
                        step3_end = cut_values["step3_step4_boundary"]
                        if (step3_middle is not None and step3_start is not None
                                and step3_middle <= step3_start):
                            raise ValueError("Step3 中间切点须晚于 Step3 起点")
                        if (step3_middle is not None and step3_end is not None
                                and step3_middle >= step3_end):
                            raise ValueError("Step3 中间切点须早于 Step3 结束点")
                        lift = cut_values["step3_switch_lift"]
                        if lift is not None and ((step3_middle is not None and lift >= step3_middle)
                                                 or (step3_start is not None and lift <= step3_start)):
                            raise ValueError("右臂上抬监测点须位于 Step3 起点和中间切点之间")
                        path = state_dir() / "manual_boundaries.json"
                        edits = json.loads(path.read_text()) if path.is_file() else {}
                        key = f"{batch}:{episode}"
                        prior = edits.get(key, {})
                        if data.get("revision", 0) != prior.get("revision", 0):
                            send(self, {"error": "切点已被其他修改更新，请重新加载 episode"}, 409)
                            return
                        record = {"batch": batch, "episode_index": episode,
                                  "cuts": cut_values,
                                  "revision": prior.get("revision", 0) + 1}
                        edits[key] = record
                        path.parent.mkdir(parents=True, exist_ok=True)
                        temporary = path.with_suffix(".tmp")
                        temporary.write_text(json.dumps(edits, ensure_ascii=False, indent=2))
                        temporary.replace(path)
                    send(self, record)
                    return
                self.send_error(404)
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                send(self, {"error": str(exc)}, 400)

        def log_message(self, format, *args):
            print(f"{self.address_string()} - {format % args}")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"Step2 + Step3 + Step4 review page: {url}", flush=True)
    if not args.no_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
