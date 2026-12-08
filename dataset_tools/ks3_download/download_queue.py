"""Concurrent, CRC64-incremental KS3 downloads backed by download_hdf5.sh."""
from collections import deque
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ks3_progress import record_speed, with_speed

SCRIPT = Path(__file__).with_name("download_hdf5.sh").resolve()
PRIORITIES = {"high": 0, "normal": 1, "low": 2}
ROOT = "ks3://stardust/astribot-data-production/data_production/trans_hdf5/"


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False))
    tmp.replace(path)


def manifest(text, task):
    prefix = ROOT + task + "/hdf5/"
    result = []
    for row in text.splitlines():
        if prefix not in row:
            continue
        metadata, name = row.split(prefix, 1)
        fields = metadata.split()
        if len(fields) < 6 or "/" in name or not name.endswith((".h5", ".hdf5")):
            raise ValueError("无法识别 KS3 文件清单：" + row[-240:])
        etag = fields[-1].strip('"').lower() if len(fields) >= 7 else ""
        result.append((name, int(fields[4]), etag))
    if not result:
        raise ValueError("此任务的 hdf5/ 中没有 HDF5 文件")
    return result


class Hdf5Progress:
    """Count local files and committed multipart ranges for this manifest."""

    def __init__(self, destination, sizes, work):
        self.destination = destination
        self.sizes = sizes
        self.checkpoints = work / ".ks3util_checkpoint"
        self.partial = {}
        self.previous = {}
        self.transferred = 0
        self.samples = deque()

    def read(self):
        partial = {}
        for path in self.checkpoints.glob("*.cp"):
            try:
                data = json.loads(path.read_bytes())
                target = Path(data["FilePath"])
                if target.parent != self.destination or target.name not in self.sizes:
                    continue
                parts, finished = data["Parts"], data["PartStat"]
                partial[target.name] = sum(
                    part["End"] - part["Start"] + 1
                    for part, done in zip(parts, finished) if done
                )
            except (OSError, ValueError, KeyError, TypeError):
                # ks3util may be rewriting or removing this checkpoint.
                continue

        amounts = {}
        done = 0
        current = ""
        for name, size in self.sizes.items():
            if (self.destination / (name + ".temp")).is_file():
                count = min(size, partial.get(name, self.partial.get(name, 0)))
                partial[name] = count
                if count > self.previous.get(name, 0):
                    current = name
            else:
                try:
                    ready = (self.destination / name).stat().st_size == size
                except FileNotFoundError:
                    ready = False
                count = size if ready else 0
                done += int(ready)
            amounts[name] = count
            # Baseline files (including skipped files) do not generate traffic.
            self.transferred += max(0, count - self.previous.get(name, count))

        self.partial, self.previous = partial, amounts
        now = time.monotonic()
        self.samples.append((now, self.transferred))
        while len(self.samples) > 1 and self.samples[1][0] <= now - 8:
            self.samples.popleft()
        since, initial = self.samples[0]
        rate = (self.transferred - initial) / (now - since) / 1_000_000 if now - since >= 1 else None
        return dict(done=done, received=sum(amounts.values()), current=current, disk_mb_s=rate)


class DownloadQueue:
    def __init__(self, root, work):
        self.root, self.work = root, work
        self.file = work / "queue.json"
        saved = json.loads(self.file.read_text()) if self.file.exists() else {}
        self.jobs = saved.get("jobs", [])
        self.paused = saved.get("paused", False)
        for job in self.jobs:
            job.setdefault("priority", "normal")
            if job["state"] == "active":
                job.update(state="waiting", message="服务已重启，等待继续")
                self.paused = True
        self.cv = threading.Condition()
        self.proc = None
        self.closed = False
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def save(self):
        save_json(self.file, {"paused": self.paused, "jobs": self.jobs})

    def snapshot(self):
        with self.cv:
            order = {"active": 0, "waiting": 1}
            jobs = sorted(self.jobs, key=lambda job: (
                order.get(job["state"], 2), PRIORITIES[job["priority"]] if job["state"] == "waiting" else 0))
            return {"paused": self.paused, "jobs": [with_speed(j) for j in jobs], "output": str(self.root)}

    def enqueue(self, names, priority="normal"):
        if priority not in PRIORITIES:
            raise ValueError("无效的下载优先级")
        with self.cv:
            known = {job["name"]: job for job in self.jobs}
            added, duplicates = 0, []
            for name in names:
                prior = known.get(name)
                if prior and prior["state"] in ("active", "waiting"):
                    duplicates.append(name)
                    continue
                if prior:
                    self.jobs.remove(prior)
                job = dict(name=name, state="waiting", message="等待核对", total=0,
                           size=0, done=0, received=0, current="", priority=priority)
                self.jobs.append(job)
                known[name] = job
                added += 1
            self.save()
            self.cv.notify_all()
            return {"added": added, "duplicates": duplicates}

    def change_job(self, name, action, priority=None):
        with self.cv:
            job = next((j for j in self.jobs if j["name"] == name), None)
            if job is None:
                raise ValueError("任务已移除")
            status = job["state"]
            if action in ("stop", "remove"):
                if action == "stop" and status not in ("waiting", "active", "stopped"):
                    raise ValueError("只能停止等待中或正在下载的任务")
                if status == "active":
                    self.signal(signal.SIGKILL)
                if action == "remove":
                    self.jobs.remove(job)
                job.update(state="stopped", message="已停止")
            elif action == "retry":
                if status not in ("stopped", "failed", "done"):
                    raise ValueError("只有已结束的任务可以重新排队")
                # A cancelled worker may still reference the old job while its subprocess exits.
                self.jobs.remove(job)
                self.jobs.append({**job, "state": "waiting", "message": "等待下载", "current": ""})
            elif action == "priority":
                if priority not in PRIORITIES or status != "waiting":
                    raise ValueError("请为等待中的任务选择优先级")
                job["priority"] = priority
            else:
                raise ValueError("无效的队列操作")
            self.save()
            self.cv.notify_all()

    def signal(self, sig):
        if self.proc:
            try:
                os.killpg(self.proc.pid, sig)
            except ProcessLookupError:
                pass

    def pause(self, paused):
        with self.cv:
            self.paused = paused
            for job in self.jobs:
                job.pop("_speed_sample", None)
            self.signal(signal.SIGSTOP if paused else signal.SIGCONT)
            self.save()
            self.cv.notify_all()

    def close(self):
        with self.cv:
            self.closed = True
            if self.proc:
                self.signal(signal.SIGCONT)
                self.signal(signal.SIGKILL)
            self.cv.notify_all()
        self.thread.join()

    def wait_until_ready(self, job):
        self.cv.wait_for(lambda: self.closed or job["state"] != "active" or not self.paused)
        if self.closed or job["state"] != "active":
            raise InterruptedError()

    def command(self, job, args, on_line):
        with self.cv:
            self.wait_until_ready(job)
            proc = subprocess.Popen([SCRIPT, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, errors="replace", cwd=self.work, start_new_session=True,
                                    env={**os.environ, "KS3_PROGRESS_LINES": "1"})
            self.proc = proc
        last = ""
        try:
            for line in proc.stdout:
                if line.strip():
                    last = line.strip()
                    if args[0] != "list":
                        with self.cv:
                            record_speed(job, last)
                    on_line(last)
            if proc.wait():
                raise RuntimeError(last[-500:] or "KS3 下载失败")
        finally:
            with self.cv:
                if proc.poll() is None:
                    self.signal(signal.SIGKILL)
                job.pop("_speed_sample", None)
                self.proc = None
            proc.stdout.close()
            proc.wait()

    def run(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.closed or (not self.paused and any(
                    j["state"] == "waiting" for j in self.jobs)))
                if self.closed:
                    return
                job = min((j for j in self.jobs if j["state"] == "waiting"),
                          key=lambda j: PRIORITIES[j["priority"]])
                job.pop("_speed_sample", None)
                job.update(state="active", message="读取远端文件清单", current="",
                           total=0, size=0, received=0, done=0, disk_mb_s=None, progress_kind="listing")
                self.save()
            try:
                message = self.download(job)
                state = "done"
            except (OSError, ValueError, RuntimeError) as exc:
                state, message = "failed", str(exc)
            with self.cv:
                if job["state"] != "active":
                    continue
                if self.closed:
                    job.update(state="waiting", message="服务已停止，等待继续")
                    self.paused = True
                else:
                    job.update(state=state, message=message)
                self.save()

    def download(self, job):
        name = job["name"]
        listing = []
        self.command(job, ["list", name], listing.append)
        files = manifest("\n".join(listing), name)
        destination = self.root / name / "hdf5"
        destination.mkdir(parents=True, exist_ok=True)
        file_sizes = {filename: size for filename, size, _ in files}
        progress = Hdf5Progress(destination, file_sizes, self.work)
        skipped = set()
        initial = progress.read()
        with self.cv:
            self.wait_until_ready(job)
            job.update(total=len(files), size=sum(file_sizes.values()), **initial,
                       message="正在并发比对本地文件并下载差异文件", progress_kind="hdf5")

        def sync_progress(line):
            if any(word in line.lower() for word in ("skip", "unchanged", "跳过", "未变化", "相同")):
                match = re.search(r"([^/\s]+\.(?:hdf5|h5))\b", line)
                if match and match[1] in file_sizes:
                    skipped.add(match[1])

        stop_monitor = threading.Event()

        def monitor():
            while not stop_monitor.wait(1):
                stats = progress.read()
                with self.cv:
                    job.update(stats)

        monitor_thread = threading.Thread(target=monitor, daemon=True)
        monitor_thread.start()
        try:
            self.command(job, ["sync-hdf5", name, str(self.root)], sync_progress)
        finally:
            stop_monitor.set()
            monitor_thread.join()
        missing = [filename for filename, size, _ in files
                   if not (destination / filename).is_file()
                   or (destination / filename).stat().st_size != size]
        if missing:
            raise ValueError("下载后文件大小校验失败：" + ", ".join(missing[:5]))
        with self.cv:
            job["done"] = len(files)
            job["received"] = sum(file_sizes.values())
            job["current"] = ""
            job["message"] = "HDF5 文件已按 CRC64 并发比对"
        summary = f"HDF5 已按 CRC64 核对 {len(files)} 个文件"
        if skipped:
            summary += f"，跳过 {len(skipped)} 个"
        if any(line.startswith("配套 LeRobot 数据：无（") for line in listing):
            return summary + "，云端无配套 LeRobot 数据"
        with self.cv:
            self.wait_until_ready(job)
            job.update(current="lerobot_so3_data_30hz", message="下载配套数据集", disk_mb_s=None,
                       total=100, size=0, done=0, received=0, progress_kind="lerobot")

        def lerobot_progress(line):
            part = re.search(r"lerobot_so3_data_30hz/(data|meta)/", line)
            percent = re.search(r"(\d+(?:\.\d+)?)%", line)
            if not part and not percent:
                return
            with self.cv:
                if part:
                    job["current"] = part[1] + "/"
                    job["received"] = 0
                if percent:
                    job["received"] = min(100, float(percent[1]))

        self.command(job, ["dataset", name, str(self.root)], lerobot_progress)
        with self.cv:
            job.update(received=100, current="data/ + meta/")
        return summary + "，配套数据已核对"

