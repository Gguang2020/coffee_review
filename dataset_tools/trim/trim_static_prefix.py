"""检测静止帧并裁剪 HDF5 或已有 LeRobot 数据集。"""
import argparse
from fractions import Fraction
import io
import os
from pathlib import Path
import shutil
import tempfile

import av
import h5py
import numpy as np


def detector_options(parser):
    parser.add_argument("--translation-mm", type=float, default=10.0, help="平移阈值，默认 10 mm")
    parser.add_argument("--rotation-deg", type=float, default=2.0, help="旋转阈值，默认 2 度")
    parser.add_argument("--gripper-delta", type=float, default=2.0, help="夹爪阈值，使用原始读数单位")
    parser.add_argument("--step-translation-mm", type=float, default=3.0, help="相对 3 帧前的平移阈值，默认 3 mm")
    parser.add_argument("--step-rotation-deg", type=float, default=1.0, help="相对 3 帧前的旋转阈值，默认 1 度")
    parser.add_argument("--step-gripper-delta", type=float, default=0.5, help="相对 3 帧前的夹爪阈值，默认 0.5")
    parser.add_argument("--rule", choices=("both", "either"), default="either", help="默认任一项达标，可选两项同时达标")
    parser.add_argument("--sustain", type=int, default=3, help="确认运动所需连续帧数，默认 3")
    parser.add_argument("--keep-before", type=int, default=3, help="越过阈值前额外保留的帧数，默认 3")


def validate_options(args):
    thresholds = np.array([[args.translation_mm, args.rotation_deg, args.gripper_delta],
                           [args.step_translation_mm, args.step_rotation_deg, args.step_gripper_delta]])
    if args.rule not in ("both", "either"):
        raise ValueError("rule 必须为 both 或 either")
    if not np.all(np.isfinite(thresholds) & (thresholds > 0)) or args.sustain < 1 or args.keep_before < 0:
        raise ValueError("阈值和 sustain 必须为正，keep-before 必须非负")
    return thresholds


def analyze(file, args, *, measurements=None, reverse=False):
    thresholds = validate_options(args)
    count = len(file["time"])
    if count == 0:
        raise ValueError("episode 为空")
    reference = np.maximum(np.arange(count) - 3, 0)
    scores = np.zeros((2, count))
    channels = [dataset for name, dataset in file["poses_dict"].items()
                if name.startswith("astribot_") and not name.endswith("_timestamp")]
    if not channels:
        raise ValueError("缺少用于检测运动的实测位姿")
    for dataset in channels:
        if not dataset.shape or dataset.shape[0] != count:
            raise ValueError(f"{dataset.name} 与 time 长度不符")
        values = dataset[:].reshape(count, -1)
        if reverse:
            values = values[::-1]
        if not np.isfinite(values).all():
            raise ValueError(f"{dataset.name} 与 time 长度不符或含无效值")
        if "gripper" in dataset.name and values.shape[1] == 1:
            opening = values[:, 0]
            delta = np.stack((opening - opening[0], opening - opening[reference]))
            components = [(2, np.abs(delta))]
        elif values.shape[1] == 7:
            xyz = values[:, :3]
            position = np.stack((np.linalg.norm(xyz - xyz[0], axis=1),
                                 np.linalg.norm(xyz - xyz[reference], axis=1)))
            quat = values[:, 3:]
            norm = np.linalg.norm(quat, axis=1)
            if np.any(norm == 0):
                raise ValueError(f"{dataset.name} 中有无效四元数")
            quat = quat / norm[:, None]
            lagged_dot = np.sum(quat * quat[reference], axis=1)
            dots = np.stack((quat @ quat[0], lagged_dot))
            rotation = 2 * np.degrees(np.arccos(np.clip(np.abs(dots), 0, 1)))
            components = [(0, position * 1000), (1, rotation)]
        else:
            raise ValueError(f"不支持的位姿形状 {dataset.name} {values.shape}")
        for metric, changes in components:
            limits = thresholds[:, metric]
            ratios = changes / limits[:, None]
            np.maximum(scores, ratios, out=scores)
            if measurements is not None:
                measurements.append((dataset.name.rsplit("/", 1)[-1], metric, changes, limits))
    scores[:, 0] = 0
    combined = scores.min(axis=0) if args.rule == "both" else scores.max(axis=0)
    active = combined >= 1
    edges = np.flatnonzero(np.diff(active, prepend=False, append=False))
    starts = edges[::2][edges[1::2] - edges[::2] >= args.sustain]
    onset = int(starts[0]) if len(starts) else None
    cut = max(0, onset - args.keep_before) if onset is not None else 0
    return scores, combined, onset, cut


def detect(file, args):
    _, combined, onset, cut = analyze(file, args)
    return combined, onset, cut


def trim_bounds(count, head_cut, tail_cut):
    """Return the half-open source interval, preserving ambiguous overlapping detections."""
    if head_cut + tail_cut >= count:
        return 0, count
    return head_cut, count - tail_cut


def is_mp4(dataset):
    return dataset.ndim == 1 and dataset[4:8].tobytes() == b"ftyp"


def jpeg_offsets(dataset, count):
    sizes = np.asarray(dataset.parent["rgb_size"][:]).reshape(-1)
    if len(sizes) != count or np.any(~np.isfinite(sizes)) or np.any(sizes <= 0) or np.any(sizes != np.floor(sizes)):
        raise ValueError(f"{dataset.name} 的 JPEG 长度表无效")
    offsets = np.r_[0, np.cumsum(sizes.astype(np.int64))]
    if offsets[-1] != len(dataset):
        raise ValueError(f"{dataset.name} 的 JPEG 长度与图像数据不符")
    return offsets


def trim_mp4(dataset, cut, count, temp, *, keep=None, fps=None, crf=None, gop=None,
             encoder="libx264"):
    # MP4 samples are not independently decodable at arbitrary cut points.
    with av.open(io.BytesIO(dataset[:].tobytes())) as source, av.open(str(temp), "w") as output:
        stream = source.streams.video[0]
        rate = stream.average_rate if fps is None else fps
        target = output.add_stream(encoder, rate=rate)
        target.width, target.height = stream.width, stream.height
        target.pix_fmt = stream.codec_context.format.name
        quality = dataset.attrs.get("crf", 10) if crf is None else crf
        if encoder == "h264_nvenc":
            target.options = {
                "preset": "p4",
                "rc": "vbr",
                "cq": str(quality),
                "b": "0",
                "bf": "0",
            }
        else:
            target.options = {"crf": str(quality), "preset": "veryfast"}
        if gop is not None:
            target.options.update({"g": str(gop), "keyint_min": str(gop), "sc_threshold": "0"})
        decoded = 0
        encoded = 0
        for index, frame in enumerate(source.decode(stream)):
            decoded += 1
            if index >= cut and (keep is None or index in keep):
                frame.pts = encoded
                frame.time_base = Fraction(1, rate)
                encoded += 1
                for packet in target.encode(frame):
                    output.mux(packet)
        if decoded != count:
            raise ValueError(f"{dataset.name} 有 {decoded} 帧，time 有 {count} 帧")
        for packet in target.encode():
            output.mux(packet)


def write_trimmed(source, destination, cut, count, scratch):
    with h5py.File(source, "r") as original, h5py.File(destination, "w") as output:
        output.attrs.update(original.attrs)

        def copy_node(name, obj):
            if isinstance(obj, h5py.Group):
                output.create_group(name).attrs.update(obj.attrs)
                return
            if name.startswith("images_dict/") and name.endswith("/rgb") and obj.ndim == 1:
                if is_mp4(obj):
                    video = scratch / "camera.mp4"
                    trim_mp4(obj, cut, count, video)
                    data = np.memmap(video, mode="r", dtype=np.uint8)
                else:
                    data = obj[jpeg_offsets(obj, count)[cut]:]
            elif obj.shape and obj.shape[0] == count:
                data = obj[cut:]
            elif obj.shape and name.split("/")[0] in (
                "images_dict", "poses_dict", "joints_dict", "command_poses_dict", "endpoint_wrench_dict"
            ):
                raise ValueError(f"无法对齐 {name} {obj.shape}，预期 {count} 帧")
            else:
                original.copy(obj, output, name=name)
                return
            new = output.create_dataset(name, data=data, dtype=obj.dtype, compression=obj.compression,
                                        compression_opts=obj.compression_opts)
            new.attrs.update(obj.attrs)
            if "image_cnt" in new.attrs:
                new.attrs.modify("image_cnt", count - cut)

        original.visititems(copy_node)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="HDF5 目录、含 hdf5/ 的任务目录或 LeRobot 数据集目录")
    parser.add_argument("--output", type=Path, help="输出目录。HDF5 输出写入 hdf5/，LeRobot 输出为新数据集目录")
    parser.add_argument("--trim-static-prefix", action="store_true", help="裁去 LeRobot episode 的开头静止帧")
    parser.add_argument("--trim-static-suffix", action="store_true", help="裁去 LeRobot episode 的结尾静止帧")
    detector_options(parser)
    args = parser.parse_args()
    source = args.source.resolve()
    if (source / "meta" / "info.json").is_file():
        if not args.output:
            parser.error("裁剪 LeRobot 数据集时必须指定 --output")
        if not args.trim_static_prefix and not args.trim_static_suffix:
            parser.error("裁剪 LeRobot 数据集时，至少指定 --trim-static-prefix 或 --trim-static-suffix")
        from trim_lerobot_static import trim_dataset

        trim_dataset(source, args.output, args)
        return
    if args.trim_static_prefix or args.trim_static_suffix:
        parser.error("--trim-static-prefix/--trim-static-suffix 仅用于 LeRobot 输入")
    folder = source / "hdf5" if (source / "hdf5").is_dir() else source
    files = [source] if source.is_file() else sorted(
        p for p in folder.glob("*") if p.is_file() and p.suffix.lower() in (".h5", ".hdf5"))
    if not files:
        parser.error("找不到 HDF5 episode")
    for path in files:
        try:
            with h5py.File(path, "r") as file:
                scores, onset, cut = detect(file, args)
            print(f"{path.name}  首个保留帧={cut}  保留={len(scores)-cut}/{len(scores)}  "
                  f"运动越阈帧={onset if onset is not None else '未检测到'}", flush=True)
            if args.output:
                outdir = args.output / "hdf5"
                outdir.mkdir(parents=True, exist_ok=True)
                destination = outdir / path.name
                if destination.exists():
                    raise FileExistsError(f"目标已存在 {destination}")
                with tempfile.TemporaryDirectory(dir=outdir) as tmp:
                    staged = Path(tmp) / "episode.hdf5"
                    if cut:
                        write_trimmed(path, staged, cut, len(scores), Path(tmp))
                    else:
                        shutil.copyfile(path, staged)
                    os.link(staged, destination)
        except (KeyError, ValueError, OSError) as error:
            parser.exit(1, f"{path}: {error}\n")


if __name__ == "__main__":
    main()
