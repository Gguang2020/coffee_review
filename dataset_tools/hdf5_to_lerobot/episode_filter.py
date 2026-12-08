"""Select source HDF5 episodes represented in a LeRobot dataset."""
import json
from pathlib import Path
from typing import List, Optional

def select_hdf5_episodes(hdf5_dir: Path, dataset_path: Optional[Path]) -> List[Path]:
    files = sorted(p for p in hdf5_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in (".h5", ".hdf5"))
    if dataset_path is None:
        return files

    metadata_path = dataset_path / "meta" / "episodes.jsonl"
    if not metadata_path.is_file():
        raise ValueError(f"LeRobot 数据集缺少 meta/episodes.jsonl：{dataset_path}")

    indices = []
    with metadata_path.open(encoding="utf-8") as metadata_file:
        for line_number, line in enumerate(metadata_file, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                indices.append(int(record["episode_index"]))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"LeRobot episodes.jsonl 第 {line_number} 行缺少有效 episode_index") from error
            if indices[-1] < 0:
                raise ValueError(f"LeRobot episode_index 不能为负数：{indices[-1]}")

    if not indices:
        raise ValueError(f"LeRobot 数据集没有 episodes：{metadata_path}")
    if len(indices) != len(set(indices)):
        raise ValueError(f"LeRobot episodes.jsonl 中 episode_index 重复：{metadata_path}")
    invalid = [index for index in indices if index >= len(files)]
    if invalid:
        raise ValueError(
            f"LeRobot episode_index 超出 HDF5 文件范围：最大索引 {max(invalid)}，"
            f"当前仅有 {len(files)} 个 HDF5 文件"
        )
    return [files[index] for index in sorted(indices)]
