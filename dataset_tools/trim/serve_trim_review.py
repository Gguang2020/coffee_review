"""在浏览器中调整 HDF5 静止检测阈值，预览截断帧。"""
import argparse
import base64
from errno import EADDRINUSE
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import random
from statistics import median
import threading
from time import monotonic
from urllib.parse import parse_qs, urlsplit
import webbrowser

import av
import h5py
from PIL import Image

from preview_static_prefix import read_frames
from trim_static_prefix import analyze, detector_options, is_mp4, jpeg_offsets, trim_bounds, validate_options


HERE = Path(__file__).resolve().parent


def episode_files(source):
    if source.is_file():
        files = [source]
    else:
        # Accept a task collection, an individual task, or its hdf5 directory.
        files = (p for pattern in ("*", "hdf5/*", "*/hdf5/*") for p in source.glob(pattern))
    paths = {p for p in files if p.suffix.lower() in (".h5", ".hdf5") and p.is_file()}
    return sorted(paths, key=lambda p: [int(s) if i % 2 else s for i, s in enumerate(re.split(r"(\d+)", str(p)))])


@lru_cache(maxsize=48)
def camera_frame(path, camera, index, modified):
    with h5py.File(path, "r") as file:
        count = len(file["time"])
        if not 0 <= index < count or camera not in file.get("images_dict", {}) or "/" in camera:
            raise ValueError("帧号或相机无效")
        image = read_frames(file[f"images_dict/{camera}/rgb"], {index}, count)[index]
    image.thumbnail((960, 540))
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=85)
    return buffer.getvalue()


def mp4_preview_frames(dataset, count, intervals):
    with av.open(io.BytesIO(dataset[:].tobytes())) as movie:
        stream = movie.streams.video[0]
        # Presentation order also covers B-frames and variable frame rates.
        pts = sorted(packet.pts for packet in movie.demux(stream) if packet.pts is not None)
        indexed = len(pts) == count and len(set(pts)) == count
        for lo, hi in intervals if indexed else [(0, count)]:
            if lo == hi:
                continue
            movie.seek(pts[lo] if indexed else (stream.start_time or 0), stream=stream)
            index = lo
            for frame in movie.decode(stream):
                if indexed and frame.pts is not None and frame.pts < pts[lo]:
                    continue
                if indexed and frame.pts != pts[index]:
                    raise ValueError("视频时间戳与帧索引不一致")
                rgb = frame.reformat(width=min(stream.width, 960),
                                     height=max(1, round(stream.height * min(1, 960 / stream.width))),
                                     format="rgb24")
                yield index, rgb.to_image()
                index += 1
                if index == hi:
                    break
            if index != hi:
                raise ValueError("视频长度与轨迹帧数不一致")


def send_camera_frames(handler, path, camera, focus):
    with h5py.File(path, "r") as file:
        count = len(file["time"])
        if not 0 <= focus < count or "/" in camera or camera not in file.get("images_dict", {}):
            raise ValueError("帧号或相机无效")
        dataset = file[f"images_dict/{camera}/rgb"]
        start = max(0, focus - 6)
        near_left = max(0, focus - 40)
        near_right = min(count, focus + 41)
        intervals = [(start, near_right), (near_left, start), (near_right, count), (0, near_left)]
        if is_mp4(dataset):
            images = mp4_preview_frames(dataset, count, intervals)
        else:
            order = (i for lo, hi in intervals for i in range(lo, hi))
            if dataset.ndim == 1:
                offsets = jpeg_offsets(dataset, count)
                images = ((i, Image.open(io.BytesIO(dataset[offsets[i]:offsets[i+1]].tobytes()))) for i in order)
            else:
                images = ((i, Image.fromarray(dataset[i])) for i in order)

        handler.send_response(200)
        handler.send_header("Content-Type", "application/x-ndjson")
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("X-Accel-Buffering", "no")
        handler.end_headers()

        def send(record):
            handler.wfile.write(json.dumps(record).encode() + b"\n")
            handler.wfile.flush()

        batch = []
        try:
            for index, image in images:
                with image:
                    image.thumbnail((960, 540))
                    buffer = io.BytesIO()
                    image.convert("RGB").save(buffer, "JPEG", quality=80)
                batch.append([index, base64.b64encode(buffer.getvalue()).decode("ascii")])
                if len(batch) == 12:
                    send(batch)
                    batch = []
            if batch:
                send(batch)
        except (BrokenPipeError, ConnectionResetError):
            return
        except (ValueError, KeyError, OSError, IndexError) as error:
            send({"error": str(error)})
        finally:
            images.close()


def trigger_details(scores, onset, sustain, measurements):
    if onset is None:
        return []
    details = []
    for row in range(2):
        hits = []
        for part, metric, changes, limits in measurements:
            value = float(changes[row, onset])
            threshold = float(limits[row])
            if value / threshold >= 1:
                hits.append({"part": part, "metric": ("translation", "rotation", "gripper")[metric],
                             "value": value, "threshold": threshold})
        hits.sort(key=lambda hit: hit["value"] / hit["threshold"], reverse=True)
        count = int((scores[row, onset:onset+sustain] >= 1).sum())
        details.append({"hits": hits, "active_frames": count})
    return details


def review_bounds(file, args, measurements=None):
    # Scores and cuts are in the selected inspection direction (head or tail first).
    tail_view = getattr(args, "side", "head") == "tail"
    scores, _, onset, near_cut = analyze(file, args, reverse=tail_view, measurements=measurements)
    far_cut = 0
    if getattr(args, "both_ends", False):
        far_cut = analyze(file, args, reverse=not tail_view)[3]
    start, stop = trim_bounds(scores.shape[1], near_cut, far_cut)
    return scores, onset, start, stop


def analyze_episode(path, params):
    with h5py.File(path, "r") as file:
        measurements = []
        scores, onset, cut, stop = review_bounds(file, argparse.Namespace(**params), measurements)
        cameras = [key for key, group in file.get("images_dict", {}).items()
                   if isinstance(group, h5py.Group) and "rgb" in group]
    return {"cut": cut, "stop": stop, "onset": onset, "scores": scores.tolist(), "cameras": cameras,
            "triggers": trigger_details(scores, onset, params["sustain"], measurements)}


def prefix_statistics(files, params, on_progress=None):
    args = argparse.Namespace(**params)
    validate_options(args)
    static_lengths, cuts, valid_paths = [], [], []
    no_motion = 0
    failures = 0
    def summarize(values):
        if not values:
            return None
        return {"min": min(values), "median": median(values), "max": max(values)}

    def snapshot():
        return {"episodes": len(static_lengths), "failed": failures, "no_motion": no_motion,
                "static": summarize(static_lengths), "cut": summarize(cuts)}

    last_update = monotonic()
    for processed, path in enumerate(files, 1):
        try:
            with h5py.File(path, "r") as file:
                scores, onset, cut, _ = review_bounds(file, args)
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            failures += 1
        else:
            if onset is None:
                no_motion += 1
            static_lengths.append(scores.shape[1] if onset is None else onset)
            cuts.append(cut)
            valid_paths.append(str(path))
        if on_progress and processed < len(files) and (processed == 1 or monotonic() - last_update >= 0.1):
            on_progress(snapshot())
            last_update = monotonic()
    result = snapshot()
    selected = {}
    for key, values in (("static", static_lengths), ("cut", cuts)):
        if not values:
            continue
        for bound in ("min", "max"):
            index = values.index(result[key][bound])
            selected.setdefault(index, []).append(f"{key}_{bound}")
    remaining = [i for i in range(len(valid_paths)) if i not in selected]
    for index in random.sample(remaining, min(len(remaining), 10 - len(selected))):
        selected[index] = []
    result["samples"] = [{"path": valid_paths[i], "static": static_lengths[i], "cut": cuts[i],
                          "roles": roles} for i, roles in selected.items()]
    return result


def send_prefix_statistics(handler, files, params, reply_json):
    if "text/event-stream" not in handler.headers.get("Accept", ""):
        reply_json(prefix_statistics(files, params))
        return
    validate_options(argparse.Namespace(**params))
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("X-Accel-Buffering", "no")
    handler.end_headers()

    def send(stats):
        payload = json.dumps({**stats, "total": len(files)})
        handler.wfile.write(f"data: {payload}\n\n".encode())
        handler.wfile.flush()

    send(prefix_statistics(files, params, on_progress=send))



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=HERE.parents[1] / "data",
                        help="HDF5 文件、hdf5 目录、任务目录或包含多个任务的目录")
    parser.add_argument("--port", type=int, help="默认 18818，已占用时自动选择空闲端口")
    parser.add_argument("--no-browser", action="store_true", help="只输出网址")
    args = parser.parse_args()
    source = args.source.expanduser().resolve()
    files = episode_files(source)
    if not files:
        parser.error(f"{source} 中没有 HDF5 文件")
    options = argparse.ArgumentParser(add_help=False)
    detector_options(options)
    defaults = vars(options.parse_args([]))
    catalog = [str(p.relative_to(source if source.is_dir() else source.parent)) for p in files]

    class Handler(BaseHTTPRequestHandler):
        def reply(self, content, kind, status=200):
            if kind == "application/json":
                content = json.dumps(content, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            try:
                self.route()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except (ValueError, KeyError, OSError, IndexError, OverflowError) as error:
                self.reply({"error": str(error)}, "application/json", 400)

        def route(self):
            request = urlsplit(self.path)
            if request.path == "/":
                self.reply((HERE / "trim_review.html").read_bytes(), "text/html; charset=utf-8")
                return
            if request.path == "/api/catalog":
                self.reply({"files": catalog, "defaults": defaults}, "application/json")
                return
            if request.path not in ("/api/analysis", "/api/frame", "/api/frames", "/api/prefix-stats"):
                self.send_error(404)
                return
            query = {k: v[-1] for k, v in parse_qs(request.query).items()}
            params = {k: type(v)(query.get(k, v)) for k, v in defaults.items()}
            if request.path == "/api/prefix-stats":
                send_prefix_statistics(self, files, params, lambda stats: self.reply(stats, "application/json"))
                return
            episode = int(query["episode"])
            if not 0 <= episode < len(files):
                raise ValueError("轨迹编号无效")
            path = files[episode]
            if request.path == "/api/frames":
                send_camera_frames(self, path, query["camera"], int(query["focus"]))
                return
            if request.path == "/api/frame":
                data = camera_frame(path, query["camera"], int(query["frame"]), path.stat().st_mtime_ns)
                self.reply(data, "image/jpeg")
                return
            self.reply(analyze_episode(path, params), "application/json")

    try:
        server = ThreadingHTTPServer(("127.0.0.1", 18818 if args.port is None else args.port), Handler)
    except OSError as error:
        if args.port is not None or error.errno != EADDRINUSE:
            raise
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"{url}  ·  {len(files)} 条轨迹  ·  Ctrl+C 停止", flush=True)
        if not args.no_browser:
            threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
