"""绘制 HDF5 原始帧号、截断位置和对应的相机画面。"""
import argparse
import io
from pathlib import Path

import av
import h5py
from PIL import Image

from trim_static_prefix import detect, detector_options, is_mp4, jpeg_offsets


def read_frames(dataset, indices, count):
    if is_mp4(dataset):
        frames = {}
        with av.open(io.BytesIO(dataset[:].tobytes())) as movie:
            for index, frame in enumerate(movie.decode(video=0)):
                if index in indices:
                    frames[index] = frame.to_image()
                if index == max(indices):
                    break
        if len(frames) != len(indices):
            raise ValueError("视频帧数不足，无法预览所选帧")
        return frames
    if dataset.ndim != 1:
        return {i: Image.fromarray(dataset[i]) for i in indices}
    offsets = jpeg_offsets(dataset, count)
    return {i: Image.open(io.BytesIO(dataset[offsets[i]:offsets[i+1]].tobytes())).convert("RGB")
            for i in indices}


def main():
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path, help="待检查的单个原始 HDF5 文件")
    parser.add_argument("--camera", default="head", help="images_dict 下的相机名，默认 head")
    parser.add_argument("--output", type=Path, help="保存为 PNG；省略时打开图形窗口")
    detector_options(parser)
    args = parser.parse_args()
    if args.output and (args.output.suffix.lower() != ".png" or args.output.resolve() == args.episode.resolve()):
        parser.error("--output 应为独立的 PNG 文件")
    with h5py.File(args.episode, "r") as file:
        scores, onset, cut = detect(file, args)
        dataset = file[f"images_dict/{args.camera}/rgb"]
        last = len(scores) - 1
        shots = []
        if cut:
            shots.append(("Last discarded", cut - 1))
        shots.append(("First kept", cut))
        if onset is not None and onset != cut:
            shots.append(("Motion confirmed from", onset))
        if last > shots[-1][1]:
            shots.append(("After cut", min(last, shots[-1][1] + 10)))
        frames = read_frames(dataset, {i for _, i in shots}, len(scores))

    fig = plt.figure(figsize=(12, 5.5), layout="constrained")
    grid = fig.add_gridspec(2, len(shots), height_ratios=[1.25, 1])
    ax = fig.add_subplot(grid[0, :])
    end = min(last, (onset or cut) + 40) if onset is not None else last
    ax.plot(range(end+1), scores[:end+1], color="#20577c", label="Motion / threshold")
    ax.axhline(1, ls=":", color="#606870", label="Motion threshold")
    if cut:
        ax.axvspan(-0.5, cut-0.5, color="#dddddd", alpha=0.75, label="Discarded frames")
    ax.axvline(cut, color="#008361", lw=2, label=f"First kept: {cut}")
    if onset is not None:
        ax.axvline(onset, ls="--", color="#ac5616", label=f"Motion onset: {onset}")
    ax.set(xlim=(-0.5, end+0.5), xlabel="Original frame (zero-based)", ylabel="Normalized displacement")
    status = f"Removed {cut} of {len(scores)} frames" if onset is not None else "No sustained motion; all frames kept"
    ax.set_title(f"{args.episode.name}\n{status}")
    ax.legend(loc="upper left", fontsize=8)
    for col, (label, index) in enumerate(shots):
        panel = fig.add_subplot(grid[1, col])
        panel.imshow(frames[index])
        panel.set_title(f"{label}  ·  #{index}", fontsize=10)
        panel.axis("off")
    if args.output:
        fig.savefig(args.output, dpi=140)
        print(args.output)
    else:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
