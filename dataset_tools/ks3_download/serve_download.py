"""KS3 原始 HDF5 搜索与下载网页。"""
import argparse
import difflib
import fcntl
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit
import webbrowser

from video_preview import VideoPreviews, send_video
from download_queue import DownloadQueue, ROOT, SCRIPT, save_json

HERE = Path(__file__).resolve().parent
ALIASES = {"咖啡": "coffee", "叠碗": "stack bowls", "叠衣": "fold clothes", "叠毛巾": "fold towel",
           "燕麦": "oatmeal", "笔帽": "pen cap", "三明治": "sandwich", "清洗": "clean", "抽屉": "drawer"}


def catalog_names(text):
    return sorted({line[len(ROOT):-1] for line in text.splitlines()
                   if line.startswith(ROOT) and line.endswith("/") and
                   "/" not in line[len(ROOT):-1] and line[len(ROOT):-1] not in ("", ".", "..")})


class Catalog:
    def __init__(self, work):
        self.work = work
        self.file = work / "catalog.json"
        self.names = json.loads(self.file.read_text()) if self.file.exists() else []
        self.lock = threading.Lock()
        self.loading = False
        self.error = ""
        self.lerobot_status = {}
        self.refresh()

    def refresh(self):
        with self.lock:
            if self.loading:
                return
            self.loading, self.error = True, ""
            self.lerobot_status.clear()
        threading.Thread(target=self.load, daemon=True).start()

    def load(self):
        try:
            proc = subprocess.run([SCRIPT, "list"], cwd=self.work, capture_output=True, text=True, timeout=300)
            if proc.returncode:
                raise ValueError((proc.stderr or proc.stdout)[-500:])
            names = catalog_names(proc.stdout)
            if not names:
                raise ValueError("没有读取到任务目录")
            save_json(self.file, names)
            self.names = names
        except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
            self.error = str(exc)
        finally:
            with self.lock:
                self.loading = False

    def check_lerobot(self, names):
        with self.lock:
            pending = [name for name in names if name not in self.lerobot_status]
        if pending:
            with ThreadPoolExecutor(max_workers=12) as pool:
                results = list(pool.map(self._check_lerobot, pending))
            with self.lock:
                self.lerobot_status.update(zip(pending, results))
        with self.lock:
            return {name: self.lerobot_status[name] for name in names}

    @staticmethod
    def _check_lerobot(name):
        try:
            proc = subprocess.run([SCRIPT, "status", name], capture_output=True, text=True,
                                  timeout=15, env={**os.environ, "KS3_QUICK_CHECK": "1"})
        except (OSError, subprocess.TimeoutExpired):
            return "unknown"
        if proc.returncode:
            return "unknown"
        return {"available": "available", "missing": "missing"}.get(proc.stdout.strip(), "unknown")


def agent_terms(query, work):
    prompt = ('把机器人操作描述转换成 1 到 6 个英文目录检索短语。每个短语应涵盖用户给出的任务、'
              '日期、步骤或机器人型号，提供常见的不同英文命名。只输出 JSON 字符串数组。任务描述：'
              + json.dumps(query, ensure_ascii=False))
    proc = subprocess.run(["claude", "--bare", "-p", "--tools", "", "--strict-mcp-config",
                           "--mcp-config", '{"mcpServers":{}}', "--no-session-persistence", "--output-format", "text"],
                          input=prompt, text=True, capture_output=True, cwd=work, timeout=30)
    if proc.returncode:
        raise ValueError("Agent 调用失败")
    match = re.search(r"\[[^\]]*\]", proc.stdout)
    terms = json.loads(match[0]) if match else None
    if not isinstance(terms, list) or not any(isinstance(s, str) and s.strip() for s in terms):
        raise ValueError("Agent 未返回检索词")
    return [s[:160] for s in terms if isinstance(s, str) and s.strip()][:6]


def search(names, query, use_agent, work):
    terms = [query.casefold()]
    translated = query
    for key, english in ALIASES.items():
        translated = translated.replace(key, " " + english + " ")
    translated = " ".join(re.findall(r"[a-z0-9]+", translated.casefold()))
    if translated:
        terms.append(translated)
    message = "按关键词匹配"
    if use_agent and query:
        try:
            terms.extend(agent_terms(query, work))
            message = "Agent 检索词已与 KS3 目录匹配"
        except (OSError, ValueError, subprocess.TimeoutExpired):
            message = "Agent 未响应或不可用，已使用本地关键词匹配"
    terms = list(dict.fromkeys(terms))
    rows = []
    for name in names:
        lower = name.casefold()
        words = re.findall(r"[a-z0-9]+", lower)
        best = 0
        for term in terms:
            term = term.casefold()
            if term and term in lower:
                best = max(best, 3)
                continue
            if not term.isascii():
                continue
            tokens = re.findall(r"[a-z0-9]+", term)
            if tokens and all(t in lower for t in tokens):
                best = max(best, 2)
            elif len(tokens) == 1 and len(tokens[0]) >= 4 and difflib.get_close_matches(tokens[0], words, n=1, cutoff=.82):
                best = max(best, 1)
        if best or not query:
            rows.append((best, name))
    rows.sort(reverse=True)
    return {"names": [name for _, name in rows], "message": message, "terms": terms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE.parents[1] / "data")
    parser.add_argument("--port", type=int, default=18836)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    root = args.output.expanduser().resolve()
    work = root / ".ks3-download"
    work.mkdir(parents=True, exist_ok=True)
    lock = (work / "service.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.exit(1, "此下载目录已有网页服务在运行。\n")

    class Handler(BaseHTTPRequestHandler):
        def reply(self, payload, status=200, kind="application/json"):
            if kind == "application/json":
                payload = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def serve_video(self, head=False):
            match = re.fullmatch(r"/video/([0-9a-f]{64}\.mp4)", self.path)
            if match:
                send_video(self, previews.cache / match[1], head)
                return True
            return False

        def do_HEAD(self):
            if not self.serve_video(head=True):
                self.send_error(404)

        def do_GET(self):
            if self.path == "/":
                self.reply((HERE / "download.html").read_bytes(), kind="text/html")
            elif self.serve_video():
                return
            elif self.path == "/api/state":
                self.reply({**queue.snapshot(), "count": len(catalog.names), "loading": catalog.loading,
                            "catalog_error": catalog.error})
            else:
                self.send_error(404)

        def do_POST(self):
            try:
                if self.headers.get("Origin") and urlsplit(self.headers["Origin"]).netloc != self.headers["Host"]:
                    raise ValueError("来源无效")
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size < 1024 * 1024 or self.headers.get_content_type() != "application/json":
                    raise ValueError("请求格式无效")
                data = json.loads(self.rfile.read(size))
                if self.path == "/api/refresh":
                    catalog.refresh()
                elif self.path == "/api/search":
                    query = str(data.get("query", "")).strip()
                    if len(query) > 500:
                        raise ValueError("请缩短检索条件")
                    self.reply(search(catalog.names, query, data.get("agent", True), work))
                    return
                elif self.path == "/api/lerobot-status":
                    names = data.get("names")
                    if (not isinstance(names, list) or len(names) > 100 or
                            not all(isinstance(name, str) and name in catalog.names for name in names)):
                        raise ValueError("候选任务列表无效")
                    self.reply({"statuses": catalog.check_lerobot(names)})
                    return
                elif self.path == "/api/videos":
                    name = data.get("name")
                    if name not in catalog.names and not any(j["name"] == name for j in queue.snapshot()["jobs"]):
                        raise ValueError("请从目录或下载队列选择任务")
                    clips = previews.list_episodes(name) if data.get("source") == "hdf5" else previews.list(name)
                    self.reply({"clips": clips})
                    return
                elif self.path == "/api/cameras":
                    self.reply({"cameras": previews.cameras(data.get("id"))})
                    return
                elif self.path == "/api/preview":
                    url = (previews.camera_video(data.get("id"), data["camera"]) if "camera" in data
                           else previews.prepare(data.get("id")))
                    self.reply({"url": url})
                    return
                elif self.path == "/api/enqueue":
                    names = data.get("names")
                    if not isinstance(names, list) or not names or not set(names).issubset(catalog.names):
                        raise ValueError("请选择目录中的有效任务")
                    self.reply(queue.enqueue(names, data.get("priority", "normal")))
                    return
                elif self.path in ("/api/stop", "/api/remove", "/api/retry", "/api/priority"):
                    queue.change_job(data.get("name"), self.path[5:], data.get("priority"))
                elif self.path in ("/api/pause", "/api/resume"):
                    queue.pause(self.path == "/api/pause")
                else:
                    self.send_error(404)
                    return
                self.reply({"ok": True})
            except (ValueError, OSError, TypeError, subprocess.TimeoutExpired) as exc:
                self.reply({"error": str(exc)}, 400)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        previews = VideoPreviews(work)
        catalog = Catalog(work)
        queue = DownloadQueue(root, work)
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if not args.no_browser:
            threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            queue.close()


if __name__ == "__main__":
    main()
