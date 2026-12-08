"""List KS3 preview clips and serve the selected MP4 with byte-range support."""
import hashlib
import os
from pathlib import Path
import re
import shutil
import sys
import subprocess
import tempfile
import threading

from download_queue import ROOT


class VideoPreviews:
    def __init__(self, work):
        self.work = work
        self.cache = work / "videos"
        self.cache.mkdir(exist_ok=True)
        self.clips = {}
        self.episodes = {}
        self.lock = threading.Lock()
        self.ks3 = [os.environ.get("KS3UTIL", "/home/astribot/ks3/ks3util"), "--config-file",
                    os.environ.get("KS3_CONFIG_FILE", str(Path.home() / ".ks3utilconfig"))]

    def run(self, *args):
        result = subprocess.run([*self.ks3, *args], cwd=self.work, capture_output=True,
                                text=True, timeout=180)
        if result.returncode:
            raise ValueError((result.stderr or result.stdout).strip()[-500:] or "KS3 视频读取失败")
        return result.stdout

    def list(self, task):
        prefix = ROOT + task + "/Videos/"
        clips = []
        for line in self.run("ls", prefix).splitlines():
            metadata, separator, name = line.partition(prefix)
            if not separator or not name.lower().endswith(".mp4"):
                continue
            fields = metadata.split()
            if len(fields) < 6 or not fields[4].isdigit():
                continue
            size = int(fields[4])
            if not size:
                continue
            uri = prefix + name
            key = hashlib.sha256((uri + "\n" + metadata).encode()).hexdigest()
            with self.lock:
                self.clips[key] = (uri, size)
            clips.append({"id": key, "name": name, "bytes": size})
        return sorted(clips, key=lambda clip: [int(v) if i % 2 else v.casefold()
                      for i, v in enumerate(re.split(r"(\d+)", clip["name"]))])

    def list_episodes(self, task):
        directory = self.work.parent / task / "hdf5"
        local = {p.name: p for p in directory.glob("*") if p.is_file() and p.suffix.lower() in (".h5", ".hdf5")}
        prefix = ROOT + task + "/hdf5/"
        entries = {}
        try:
            listing = self.run("ls", prefix)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            if not local:
                raise
            listing = ""
        for line in listing.splitlines():
            meta, sep, filename = line.partition(prefix)
            fields = meta.split()
            if sep and "/" not in filename and filename.lower().endswith((".h5", ".hdf5")) and len(fields) >= 6:
                entries[filename] = (int(fields[4]), fields[-1])
        clips = []
        for filename in entries.keys() | local.keys():
            path = local.get(filename)
            size, tag = entries.get(filename, (0, ""))
            if path and (not size or path.stat().st_size == size):
                stat = path.stat()
                size, tag = stat.st_size, str(stat.st_mtime_ns)
            else:
                path = None
            key = hashlib.sha256((prefix + filename + "\n" + tag).encode()).hexdigest()
            with self.lock:
                self.episodes[key] = (path, prefix + filename, size)
            clips.append({"id": key, "name": filename, "bytes": size, "local": path is not None})
        return sorted(clips, key=lambda c: (not c["local"], [int(v) if i % 2 else v.casefold()
                      for i, v in enumerate(re.split(r"(\d+)", c["name"]))]))

    def episode_file(self, key):
        source = self.episodes.get(key)
        if source is None:
            raise ValueError("请重新选择轨迹")
        path, uri, size = source
        if path and path.is_file():
            return path
        path = self.cache / (key + ".hdf5")
        if not path.exists() or path.stat().st_size != size:
            with tempfile.TemporaryDirectory(dir=self.cache) as tmp:
                staged = Path(tmp) / "episode.hdf5"
                self.run("cp", uri, str(staged))
                if not staged.exists() or staged.stat().st_size != size:
                    raise ValueError("HDF5 下载不完整，请重试")
                staged.replace(path)
        return path

    def cameras(self, key):
        import h5py
        with self.lock, h5py.File(self.episode_file(key), "r") as file:
            return sorted((k for k, group in file.get("images_dict", {}).items()
                           if isinstance(group, h5py.Group) and "rgb" in group),
                          key=lambda k: (k != "head", k))

    def camera_video(self, key, camera):
        import h5py
        import numpy as np
        if not isinstance(camera, str) or "/" in camera or not camera:
            raise ValueError("相机名称无效")
        video_key = hashlib.sha256((key + "/" + camera).encode()).hexdigest()
        movie = self.cache / (video_key + ".mp4")
        with self.lock:
            if key not in self.episodes:
                raise ValueError("请重新选择轨迹")
            if not movie.is_file():
                with h5py.File(self.episode_file(key), "r") as file, tempfile.TemporaryDirectory(dir=self.cache) as tmp:
                    group = file.get("images_dict/" + camera)
                    if group is None or "rgb" not in group:
                        raise ValueError("找不到相机视频")
                    rgb = group["rgb"]
                    # Embedded MP4, concatenated JPEG, or frame-major RGB arrays.
                    embedded = rgb.ndim == 1 and rgb[4:8].tobytes() == b"ftyp"
                    src = Path(tmp) / ("source.mp4" if embedded else "frames")
                    opts = []
                    if not embedded:
                        fps = float(rgb.attrs.get("fps", 30))
                        if not np.isfinite(fps) or fps <= 0:
                            raise ValueError("相机帧率无效")
                        opts = ["-r", str(fps)]
                        if rgb.ndim == 1 and "rgb_size" in group:
                            opts += ["-f", "mjpeg"]
                        elif rgb.ndim == 4 and rgb.shape[-1] == 3 and rgb.dtype == np.uint8:
                            opts += ["-f", "rawvideo", "-pixel_format", "rgb24",
                                     "-video_size", f"{rgb.shape[2]}x{rgb.shape[1]}"]
                        else:
                            raise ValueError("不支持的相机图像格式")
                    with src.open("wb") as out:
                        chunk = 4 * 1024 * 1024 if rgb.ndim == 1 else 1
                        for i in range(0, len(rgb), chunk):
                            out.write(rgb[i:i+chunk].tobytes())
                    # Preserve H.264 bitstreams and encode other formats for browser playback.
                    encoder = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast"]
                    if embedded:
                        codec = media_command("ffprobe", "-v", "error", "-select_streams", "v:0",
                                              "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(src))
                        if codec.strip() == "h264":
                            encoder = ["-c:v", "copy"]
                    output = Path(tmp) / "video.mp4"
                    media_command("ffmpeg", "-v", "error", "-nostdin", *opts, "-i", str(src),
                                  "-map", "0:v:0", *encoder, "-movflags", "+faststart", str(output))
                    output.replace(movie)
        return "/video/" + movie.name

    def prepare(self, key):
        with self.lock:
            clip = self.clips.get(key)
            if clip is None:
                raise ValueError("请重新打开任务的视频列表")
            uri, size = clip
            path = self.cache / (key + ".mp4")
            if not path.is_file() or path.stat().st_size != size:
                with tempfile.TemporaryDirectory(dir=self.cache) as tmp:
                    staged = Path(tmp) / "video.mp4"
                    self.run("cp", uri, str(staged))
                    if not staged.is_file() or staged.stat().st_size != size:
                        raise ValueError("预览视频下载不完整，请重试")
                    staged.replace(path)
            return "/video/" + path.name


def media_command(tool, *args):
    binary = Path(sys.executable).parent / tool
    program = str(binary) if binary.is_file() else shutil.which(tool)
    if not program:
        raise ValueError(f"预览需要 {tool}")
    result = subprocess.run([program, *args], capture_output=True, text=True, timeout=300)
    if result.returncode:
        raise ValueError(result.stderr[-400:] or "生成相机预览失败")
    return result.stdout


def send_video(handler, path, head=False):
    try:
        movie = path.open("rb")
    except FileNotFoundError:
        handler.send_error(404)
        return
    with movie:
        size = os.fstat(movie.fileno()).st_size
        start, end = 0, size - 1
        requested = handler.headers.get("Range")
        if requested:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
            if match and any(match.groups()):
                lo, hi = match.groups()
                if lo:
                    start = int(lo)
                    end = min(int(hi), end) if hi else end
                else:
                    start = max(0, size - int(hi))
            else:
                start = size
            if start > end:
                handler.send_response(416)
                handler.send_header("Content-Range", f"bytes */{size}")
                handler.send_header("Content-Length", "0")
                handler.end_headers()
                return
        handler.send_response(206 if requested else 200)
        handler.send_header("Content-Type", "video/mp4")
        handler.send_header("Accept-Ranges", "bytes")
        handler.send_header("Content-Length", str(end - start + 1))
        if requested:
            handler.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        handler.end_headers()
        if head:
            return
        movie.seek(start)
        remaining = end - start + 1
        try:
            while remaining:
                block = movie.read(min(remaining, 256 * 1024))
                if not block:
                    break
                handler.wfile.write(block)
                remaining -= len(block)
        except (BrokenPipeError, ConnectionResetError):
            pass
