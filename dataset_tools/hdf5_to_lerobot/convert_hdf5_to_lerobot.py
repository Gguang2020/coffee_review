#!/usr/bin/env python3
"""HDF5 to LeRobot Dataset Converter.

This script converts HDF5 robot data to LeRobot dataset format with automatic
video format detection (MP4 bytes or JPEG sequence).

Pipeline:
1. Process JSON annotations and write prompts to HDF5
2. Convert HDF5 episodes to LeRobot dataset format
3. Handle videos based on detected format (copy MP4 / decode JPEG)
"""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
import fcntl
import json
import logging
import multiprocessing
import os
import shutil
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

import cv2
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.common.datasets.utils import TASKS_PATH, append_jsonlines
from tqdm import tqdm

from src.utils.geometry import xyz_quat_to_so3
from src.utils.logging import setup_logging


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "trim"))
from trim_static_prefix import analyze, detector_options, trim_bounds, trim_mp4, validate_options
from episode_filter import select_hdf5_episodes


NVENC_SESSION_LIMIT = 3


@contextmanager
def nvenc_session_slot():
    """Share encoder capacity across this user's conversion processes and workers."""
    directory = Path("/tmp") / f"lerobot-nvenc-{os.getuid()}"
    directory.mkdir(mode=0o700, exist_ok=True)
    while True:
        for slot in range(NVENC_SESSION_LIMIT):
            # Keep the file in place so all contenders lock the same inode.
            with (directory / str(slot)).open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield
                return
        time.sleep(0.2)


def episode_files(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in (".h5", ".hdf5"))


# ============================================================================
# Utility Functions
# ============================================================================


def extract_jpeg_frames(rgb_data: np.ndarray, rgb_size: np.ndarray) -> List[np.ndarray]:
    """Extract frames from JPEG sequence data.

    Args:
        rgb_data: 1D uint8 array containing concatenated JPEG bytes
        rgb_size: 1D array containing the byte size of each JPEG frame

    Returns:
        List of decoded frames (H, W, C) in BGR format
    """
    frame_list = []
    offset = 0
    rgb_size = rgb_size.astype(int)

    for i, size in enumerate(rgb_size):
        jpeg_bytes = rgb_data[offset:offset + size]
        frame = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
        if frame is not None:
            frame_list.append(frame)
        else:
            logging.warning(f"Failed to decode JPEG frame {i}")
            frame_list.append(np.zeros((720, 1280, 3), dtype=np.uint8))
        offset += size

    return frame_list


def get_jpeg_frame_resolution(rgb_data: np.ndarray, rgb_size: np.ndarray) -> Tuple[int, int]:
    """Get resolution (height, width) from the first JPEG frame."""
    first_frame_size = int(rgb_size[0])
    jpeg_bytes = rgb_data[:first_frame_size]
    frame = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Failed to decode first JPEG frame to get resolution")
    return frame.shape[0], frame.shape[1]


def get_episode_success_flag(episode_path: Path) -> int:
    """Get the episode success flag from HDF5 file attribute.

    Reads 'episode_success' from file attributes.
    Returns 1 if flag > 0, otherwise 0.
    Default to 1 (success) if attribute not found.
    """
    with h5py.File(episode_path, 'r') as f:
        if 'episode_success' in f.attrs:
            flag = f.attrs['episode_success']
            print(f"episode_success: {flag}")
            return 1 if int(flag) > 0 else 0
    return 1


def expand_labels_to_prompts(labels: List[Dict], length: int) -> List[str]:
    """Expand labels to a list of prompts for each frame.

    Args:
        labels: List of dicts with keys: frame(int), prompt(str), valid(bool)
        length: Total number of frames

    Returns:
        List of prompts, one per frame
    """
    prompts: List[str] = []
    last_frame = 0

    labels = sorted(labels, key=lambda x: int(x.get("frame", 0)))

    for label in labels:
        frame = max(0, min(int(label.get("frame", 0)), length))
        prompt = label.get("prompt", "None")
        valid = bool(label.get("valid", False))
        prompt = prompt if valid else "None"

        if frame > last_frame:
            prompts += [prompt] * (frame - last_frame)
            last_frame = frame

    if last_frame < length:
        prompts += ["None"] * (length - last_frame)

    if not prompts:
        prompts = ["None"] * length

    return prompts


def extract_first_value(data) -> str:
    """Extract first string value from nested list or return string directly."""
    while isinstance(data, list) and data:
        data = data[0]
    return data if isinstance(data, str) else ""


# ============================================================================
# Feature Definitions
# ============================================================================


class JointDim:
    CHASSIS = 3
    TORSO = 4
    LEFT_ARM = 7
    LEFT_GRIPPER = 1
    RIGHT_ARM = 7
    RIGHT_GRIPPER = 1
    HEAD = ["yaw", "pitch"]


class CartesianDim:
    TORSO = 9
    LEFT_ARM = 9
    LEFT_GRIPPER = 1
    RIGHT_ARM = 9
    RIGHT_GRIPPER = 1
    HEAD = ["yaw", "pitch"]
    CHASSIS = 3


ASTRIBOT_FEATURES = {
    "joints_dict.joints_position_state":
        [f"chassis_state_{i}" for i in range(JointDim.CHASSIS)]
        + [f"torso_state_{i}" for i in range(JointDim.TORSO)]
        + [f"left_arm_state_{i}" for i in range(JointDim.LEFT_ARM)]
        + [f"left_gripper_state_{i}" for i in range(JointDim.LEFT_GRIPPER)]
        + [f"right_arm_state_{i}" for i in range(JointDim.RIGHT_ARM)]
        + [f"right_gripper_state_{i}" for i in range(JointDim.RIGHT_GRIPPER)]
        + [f"head_state_{i}" for i in JointDim.HEAD],

    "cartesian_so3_dict.cartesian_pose_state":
        [f"torso_state_{i}" for i in range(CartesianDim.TORSO)]
        + [f"left_arm_state_{i}" for i in range(CartesianDim.LEFT_ARM)]
        + [f"left_gripper_state_{i}" for i in range(CartesianDim.LEFT_GRIPPER)]
        + [f"right_arm_state_{i}" for i in range(CartesianDim.RIGHT_ARM)]
        + [f"right_gripper_state_{i}" for i in range(CartesianDim.RIGHT_GRIPPER)]
        + [f"head_state_{i}" for i in CartesianDim.HEAD]
        + [f"chassis_state_{i}" for i in range(CartesianDim.CHASSIS)],

    "joints_dict.joints_position_command":
        [f"chassis_action_{i}" for i in range(JointDim.CHASSIS)]
        + [f"torso_action_{i}" for i in range(JointDim.TORSO)]
        + [f"left_arm_action_{i}" for i in range(JointDim.LEFT_ARM)]
        + [f"left_gripper_action_{i}" for i in range(JointDim.LEFT_GRIPPER)]
        + [f"right_arm_action_{i}" for i in range(JointDim.RIGHT_ARM)]
        + [f"right_gripper_action_{i}" for i in range(JointDim.RIGHT_GRIPPER)]
        + [f"head_action_{i}" for i in JointDim.HEAD],

    "cartesian_so3_dict.cartesian_pose_command":
        [f"torso_action_{i}" for i in range(CartesianDim.TORSO)]
        + [f"left_arm_action_{i}" for i in range(CartesianDim.LEFT_ARM)]
        + [f"left_gripper_action_{i}" for i in range(CartesianDim.LEFT_GRIPPER)]
        + [f"right_arm_action_{i}" for i in range(CartesianDim.RIGHT_ARM)]
        + [f"right_gripper_action_{i}" for i in range(CartesianDim.RIGHT_GRIPPER)]
        + [f"head_action_{i}" for i in CartesianDim.HEAD]
        + [f"chassis_action_{i}" for i in range(CartesianDim.CHASSIS)],
}

# Keep this outside ASTRIBOT_FEATURES so the converter does not attempt to
# read it as an HDF5 topic. It is always emitted from poses_dict/*.
ORIGINAL_CARTESIAN_STATE_KEY = "cartesian_so3_dict.cartesian_pose_original_state"


# ============================================================================
# Configuration
# ============================================================================


@dataclass
class ConverterConfig:
    raw_path: Path
    output_path: Path
    dataset_name: str
    fps: int = 30
    video_crf: int = 22
    video_gop: int = 2
    video_encoder: str = "h264_nvenc"
    video_workers: int = 0
    robot_type: str = "S1-stationary"
    nproc: int = 2
    nthreads: int = 2
    coarse_prompt: Optional[str] = None
    replace_state_with_action: bool = False
    save_original_state: bool = False
    trim_options: Optional[argparse.Namespace] = None
    filter_lerobot_path: Optional[Path] = None
    episode_workers: int = 2


ACTION_DICT = {
    "grab": "pick up the {}",
    "grasp": "pick up the {}",
    "open": "open the {}",
    "close": "close the {}",
    "fold": "fold the {}",
    "fold_down": "fold down the {}",
    "wipe_up": "wipe up the {}",
    "release": "release the {}",
    "put_down": "put down the {}",
    "place": "place the {}",
    "press": "press the {}",
    "press_and_hold": "press and hold the {}",
    "pour": "pour the {}",
    "exchange": "pass {} to the other hand",
    "fold_to_the_left": "fold {} to the left",
    "fold_to_the_right": "fold {} to the right",
    "back_home": "back to home",
}

OBJECT_DICT = {
    "the_fruits_on_the_plate": "the food on the plate",
}


# ============================================================================
# Prompt Processing
# ============================================================================


def preprocess_object(obj: str) -> str:
    """Preprocess object names."""
    return OBJECT_DICT.get(obj, obj.replace("_", " "))


def write_prompts_to_hdf5(
    hdf5_path: Path,
    fine_prompts: List[str],
    coarse_prompts: List[str],
    max_retries: int = 3
) -> bool:
    """Write prompts to HDF5 file."""
    if not hdf5_path.exists():
        logging.error(f"HDF5 file not found: {hdf5_path}")
        return False

    for attempt in range(max_retries):
        try:
            with h5py.File(hdf5_path, 'r+') as f:
                dt = h5py.string_dtype(encoding="utf-8")
                for key, data in [('fine_prompt', fine_prompts), ('coarse_prompt', coarse_prompts)]:
                    if key in f:
                        del f[key]
                    f.create_dataset(key, data=data, dtype=dt)
            return True
        except OSError as e:
            if 'unable to lock file' in str(e) and attempt < max_retries - 1:
                time.sleep(0.5)
                continue
            logging.error(f"Failed to write prompts: {e}")
            return False
    return False


def build_fine_prompt(attrs: Dict) -> str:
    """Build fine-grained prompt from annotation attributes."""
    arm = extract_first_value(attrs.get("Arm", ""))
    obj = extract_first_value(attrs.get("Object", ""))
    action = extract_first_value(attrs.get("Action", ""))

    if action in ACTION_DICT:
        template = ACTION_DICT[action]
        prompt = template.format(preprocess_object(obj)) if "{}" in template else template
    else:
        prompt = f"{action} {preprocess_object(obj)}" if obj else action

    if arm:
        prompt = f"the {arm.replace('_', ' ')} {prompt}"

    return prompt.replace("_", " ")


def apply_custom_prompt_to_files(hdf5_files: List[Path], prompt: str) -> int:
    """Apply custom prompt to all HDF5 files."""
    success_count = 0
    for hdf5_path in tqdm(hdf5_files, desc="Adding prompts"):
        with h5py.File(hdf5_path, 'r') as f:
            num_frames = f['joints_dict/joints_position_command'].shape[0]
        prompts = [prompt] * num_frames
        if write_prompts_to_hdf5(hdf5_path, prompts, prompts):
            success_count += 1
    return success_count


def process_all_prompts(
    hdf5_dir: Path,
    json_dir: Optional[Path] = None,
    custom_coarse_prompt: Optional[str] = None,
    fps: int = 30,
    hdf5_files: Optional[List[Path]] = None,
) -> int:
    """Process prompts for all HDF5 files."""
    hdf5_files = hdf5_files if hdf5_files is not None else episode_files(hdf5_dir)
    if not hdf5_files:
        return 0

    json_files = list(json_dir.rglob('*.json')) if json_dir and json_dir.exists() else []
    selected_paths = set(hdf5_files)

    if not json_files:
        if not custom_coarse_prompt:
            logging.error("No JSON and no custom_coarse_prompt")
            return 0
        logging.info(f"Using custom prompt: {custom_coarse_prompt}")
        return apply_custom_prompt_to_files(hdf5_files, custom_coarse_prompt)

    logging.info(f"Found {len(json_files)} JSON files")
    success_count = 0
    processed_hdf5_paths = set()

    for json_path in tqdm(json_files, desc="Processing JSON"):
        try:
            with open(json_path, 'r') as f:
                annotations = json.load(f)
        except Exception as e:
            logging.warning(f"Failed to load {json_path}: {e}")
            continue

        if not isinstance(annotations, list) or not annotations:
            continue

        for labels in annotations:
            video_name = labels.get("fileName", "")
            if not video_name:
                continue

            hdf5_name = video_name.replace(".mp4", ".hdf5").replace("label_video_", "")
            hdf5_path = hdf5_dir / hdf5_name
            if not hdf5_path.exists():
                hdf5_path = next((p for p in hdf5_files if p.stem == hdf5_path.stem), hdf5_path)
            if not hdf5_path.exists() or hdf5_path not in selected_paths:
                continue

            result = labels.get("result", {})
            if isinstance(result, str):
                try:
                    result = json.loads(result)
                except json.JSONDecodeError:
                    result = {}

            result_annotations = result.get("annotations", [])

            # Extract coarse prompt
            coarse_prompt = custom_coarse_prompt or "Complete the task"
            if not custom_coarse_prompt:
                for ann in result_annotations:
                    if ann.get("toolName") == "textTool":
                        value = ann.get("result", [{}])[0].get("value", {})
                        if "coarse_prompt" in value:
                            coarse_prompt = value["coarse_prompt"].replace("_", " ")
                            break

            # Extract fine prompts
            fine_list = []
            for ann in result_annotations:
                if ann.get("toolName") != "videoFrameTool":
                    continue

                for label in ann.get("result", []):
                    frame_idx = int(label.get("time", 0) * fps)
                    attrs = label.get("attributes", {})

                    if not attrs or attrs.get("Data_Validity", ["valid_data"])[0] == "invalid_data":
                        fine_list.append({"frame": frame_idx, "prompt": "None", "valid": False})
                        continue

                    try:
                        prompt = build_fine_prompt(attrs)
                        fine_list.append({"frame": frame_idx, "prompt": prompt, "valid": True})
                    except Exception:
                        fine_list.append({"frame": frame_idx, "prompt": "None", "valid": False})
                break

            if not fine_list:
                continue

            with h5py.File(hdf5_path, "r") as f:
                num_frames = f["joints_dict/joints_position_command"].shape[0]

            coarse_list = [
                {"frame": int(item["frame"]), "prompt": coarse_prompt if item.get("valid") else "None", "valid": item.get("valid", False)}
                for item in fine_list
            ]

            fine_full = expand_labels_to_prompts(fine_list, num_frames)
            coarse_full = expand_labels_to_prompts(coarse_list, num_frames)

            if write_prompts_to_hdf5(hdf5_path, fine_full, coarse_full):
                processed_hdf5_paths.add(hdf5_path)
                success_count += 1

    # Apply custom_coarse_prompt to files not covered by JSON annotations
    if custom_coarse_prompt:
        remaining_files = [f for f in hdf5_files if f not in processed_hdf5_paths]
        if remaining_files:
            logging.info(f"Applying custom prompt to {len(remaining_files)} files not covered by JSON")
            success_count += apply_custom_prompt_to_files(remaining_files, custom_coarse_prompt)

    return success_count


# ============================================================================
# Video Handler
# ============================================================================


class VideoHandler:
    """Video processor with automatic format detection."""

    KEEP_CAMERAS = {"head", "left", "right"}

    def __init__(self, logger: logging.Logger):
        self.logger = logger

    def get_video_topics(self, hdf5_path: Path) -> List[Dict]:
        """Scan HDF5 and return video topic info.

        Returns:
            List of dicts with keys: topic, format, height, width
        """
        video_topics = []

        with h5py.File(hdf5_path, "r") as f:
            topics = []
            f.visititems(lambda name, obj: topics.append(name) if isinstance(obj, h5py.Dataset) else None)

            for topic in topics:
                if not topic.endswith("/rgb"):
                    continue

                topic_parts = topic.split("/")
                if (
                    len(topic_parts) != 3
                    or topic_parts[0] != "images_dict"
                    or topic_parts[1] not in self.KEEP_CAMERAS
                ):
                    self.logger.info(f"Skipping camera outside head/left/right: {topic}")
                    continue

                rgb_size_key = topic.replace("/rgb", "/rgb_size")
                sample = f[topic]

                # Detect format and get resolution
                if "height" in sample.attrs and "width" in sample.attrs:
                    # MP4 format
                    height = int(sample.attrs["height"])
                    width = int(sample.attrs["width"])
                    video_topics.append({
                        "topic": topic,
                        "format": "mp4",
                        "height": height,
                        "width": width
                    })
                    self.logger.info(f"Detected MP4: {topic} ({width}x{height})")
                elif rgb_size_key in f:
                    # JPEG sequence format
                    try:
                        height, width = get_jpeg_frame_resolution(sample[:], f[rgb_size_key][:])
                        video_topics.append({
                            "topic": topic,
                            "format": "jpeg_sequence",
                            "height": height,
                            "width": width
                        })
                        self.logger.info(f"Detected JPEG sequence: {topic} ({width}x{height})")
                    except ValueError as e:
                        self.logger.warning(f"Failed to get resolution for {topic}: {e}")
                else:
                    self.logger.warning(f"Skipping {topic}: unknown format")

        return video_topics

    def copy_mp4_videos(
        self,
        episode_list: List[Path],
        video_topics: List[Dict],
        output_dir: Path,
        frame_selections=None,
        fps=None,
        video_crf=22,
        video_gop=2,
        video_encoder="h264_nvenc",
        video_workers=0,
    ) -> None:
        """Re-encode MP4 videos from HDF5 files into the output directory."""
        mp4_topics = [t for t in video_topics if t["format"] == "mp4"]
        if not mp4_topics:
            return

        info = json.loads((output_dir / "meta/info.json").read_text())

        jobs = []
        for episode_idx, episode_path in enumerate(episode_list):
            for topic_info in mp4_topics:
                feature_name = topic_info["topic"].replace("/", ".")
                output_path = output_dir / info["video_path"].format(
                    episode_chunk=episode_idx // info["chunks_size"],
                    video_key=feature_name,
                    episode_index=episode_idx,
                )
                output_path.parent.mkdir(parents=True, exist_ok=True)
                jobs.append((episode_idx, episode_path, topic_info, output_path))

        if not jobs:
            return

        if video_workers > 0:
            worker_count = min(video_workers, len(jobs))
        elif video_encoder == "h264_nvenc":
            cpu_budget = max(1, (os.cpu_count() or 1) // 4)
            worker_count = min(len(jobs), len(mp4_topics), cpu_budget)
        else:
            worker_count = 1

        if video_encoder == "h264_nvenc":
            worker_count = min(worker_count, NVENC_SESSION_LIMIT)
            self.logger.info("NVENC 编码并发上限为 %d 路，同一用户的转换进程共享，满额时自动等待",
                             NVENC_SESSION_LIMIT)

        self.logger.info(
            f"Re-encoding {len(jobs)} MP4 videos with {worker_count} worker(s) "
            f"(encoder={video_encoder}, quality={video_crf}, GOP={video_gop})"
        )

        def reencode_video(job):
            episode_idx, episode_path, topic_info, output_path = job
            try:
                slot = nvenc_session_slot() if video_encoder == "h264_nvenc" else nullcontext()
                with slot, h5py.File(episode_path, "r") as f:
                    topic = topic_info["topic"]
                    if topic not in f:
                        raise ValueError(f"缺少相机 {topic}")
                    count = len(f["time"])
                    if frame_selections is None:
                        trim_mp4(f[topic], 0, count, output_path, fps=fps,
                                 crf=video_crf, gop=video_gop, encoder=video_encoder)
                    else:
                        indices = frame_selections[episode_idx]
                        trim_mp4(f[topic], indices[0], count, output_path,
                                 keep=set(indices), fps=fps, crf=video_crf,
                                 gop=video_gop, encoder=video_encoder)
            except Exception as e:
                raise RuntimeError(
                    f"Failed to re-encode {topic_info['topic']} from {episode_path}: {e}"
                ) from e

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [executor.submit(reencode_video, job) for job in jobs]
            try:
                for future in tqdm(as_completed(futures), total=len(futures),
                                   desc="Re-encoding MP4 videos"):
                    future.result()
            except BaseException:
                for future in futures:
                    future.cancel()
                raise

    def decode_jpeg_frames(
        self,
        hdf5_file: h5py.File,
        topic: str
    ) -> List[np.ndarray]:
        """Decode JPEG sequence from HDF5 file."""
        rgb_size_key = topic.replace("/rgb", "/rgb_size")
        rgb_data = hdf5_file[topic][:]
        rgb_size = hdf5_file[rgb_size_key][:]
        return extract_jpeg_frames(rgb_data, rgb_size)


# ============================================================================
# Main Converter Class
# ============================================================================


class HDF5Converter:
    """HDF5 to LeRobot dataset converter."""

    def __init__(self, config: ConverterConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.video_handler = VideoHandler(self.logger)

    def run(self) -> None:
        """Run complete conversion pipeline."""
        self.logger.info("=" * 60)
        self.logger.info("HDF5 to LeRobot Converter")
        self.logger.info("=" * 60)
        self.logger.info(f"Raw Path: {self.config.raw_path}")
        self.logger.info(f"Output Path: {self.config.output_path}")
        self.logger.info(f"Dataset: {self.config.dataset_name}")
        if self.config.coarse_prompt:
            self.logger.info(f"Custom Coarse Prompt: {self.config.coarse_prompt}")
        self.logger.info("=" * 60)

        if not self.config.coarse_prompt:
            self.process_json_annotations()
        else:
            self.logger.info(f"Skipping JSON annotations (using coarse_prompt: {self.config.coarse_prompt})")
        if self.config.trim_options is None and self.config.episode_workers == 1:
            self.convert_to_lerobot()
        else:
            # Stage the dataset so failed detection or encoding leaves a prior export usable.
            destination = self.config.output_path / self.config.dataset_name / "lerobot_so3_data_30hz"
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
                staged = Path(folder) / destination.name
                self.convert_to_lerobot(staged)
                backup = Path(folder) / "previous"
                if destination.exists():
                    destination.rename(backup)
                try:
                    staged.rename(destination)
                except OSError:
                    if backup.exists():
                        backup.rename(destination)
                    raise

        self.logger.info("=" * 60)
        self.logger.info("Pipeline Completed Successfully!")
        self.logger.info("=" * 60)

    def process_json_annotations(self) -> None:
        """Step 1: Process JSON annotations."""
        self.logger.info(f"\n{'=' * 60}\nStep 1: Processing JSON Annotations\n{'=' * 60}")
        hdf5_dir = self.config.raw_path / 'hdf5'
        selected_files = select_hdf5_episodes(hdf5_dir, self.config.filter_lerobot_path)
        json_dir = self.config.raw_path / 'Labels' if (self.config.raw_path / 'Labels').exists() else None
        success_count = process_all_prompts(hdf5_dir, json_dir, self.config.coarse_prompt, self.config.fps,
                                            hdf5_files=selected_files)
        self.logger.info(f"Successfully processed {success_count} HDF5 files")

    def convert_to_lerobot(self, output_dir=None) -> None:
        """Step 2: Convert HDF5 to LeRobot format."""
        self.logger.info("=" * 60)
        self.logger.info("Step 2: Converting to LeRobot Format")
        self.logger.info("=" * 60)

        hdf5_dir = self.config.raw_path / 'hdf5'
        episode_list = select_hdf5_episodes(hdf5_dir, self.config.filter_lerobot_path)

        if not episode_list:
            raise ValueError("No HDF5 files found!")

        self.logger.info(f"Found {len(episode_list)} episodes")

        # Get video topics info
        video_topics = self.video_handler.get_video_topics(episode_list[0])
        has_jpeg = any(t["format"] == "jpeg_sequence" for t in video_topics)
        has_mp4 = any(t["format"] == "mp4" for t in video_topics)

        # Define features (exclude video features for MP4-only case)
        features = self._define_features(episode_list[0], video_topics, include_video=has_jpeg)

        # Create output directory
        if output_dir is None:
            output_dir = self.config.output_path / self.config.dataset_name / "lerobot_so3_data_30hz"
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)

        workers = min(self.config.episode_workers, len(episode_list))
        # Parallel episode writers use independent datasets in their own processes.
        dataset = LeRobotDataset.create(
            root=output_dir,
            repo_id=self.config.dataset_name,
            fps=self.config.fps,
            robot_type=self.config.robot_type,
            features=features,
            image_writer_threads=self.config.nthreads if workers == 1 else 0,
            image_writer_processes=self.config.nproc if workers == 1 else 0,
        )

        # Process episodes
        successful_episodes = []
        selections = [] if self.config.trim_options is not None else None
        self.logger.info("Episode 转换并发数：%d", workers)
        if workers == 1:
            results = (self._convert_episode(dataset, path, video_topics, has_jpeg) for path in episode_list)
        else:
            results = self._convert_episodes_parallel(dataset, episode_list, video_topics, features, workers)
        for idx, (success, retained) in enumerate(tqdm(results, total=len(episode_list), desc="Converting episodes")):
            self.logger.info(f"Processing {idx + 1}/{len(episode_list)}: {episode_list[idx].name}")
            if success:
                successful_episodes.append(episode_list[idx])
                if selections is not None:
                    selections.append(retained)

        self.logger.info(f"Successfully converted {len(successful_episodes)}/{len(episode_list)} episodes")

        if not successful_episodes:
            raise RuntimeError(
                "No episodes were converted. Check that the HDF5 files contain valid prompts, "
                "or provide --coarse-prompt when the dataset has no Labels directory."
            )

        # Consolidate dataset
        dataset.consolidate(run_compute_stats=False)

        # Copy MP4 videos if present
        if has_mp4:
            self.video_handler.copy_mp4_videos(successful_episodes, video_topics, output_dir,
                                               selections, self.config.fps, self.config.video_crf,
                                               self.config.video_gop, self.config.video_encoder,
                                               self.config.video_workers)
            self._update_info_json(output_dir, video_topics, len(successful_episodes))

        self.logger.info("Conversion completed!")

    def _convert_episode(self, dataset, episode_path, video_topics, has_jpeg):
        cut, stop = 0, None
        retained = [] if self.config.trim_options is not None else None
        if self.config.trim_options is not None:
            with h5py.File(episode_path, "r") as file:
                opts = self.config.trim_options
                count = len(file["time"])
                if count != len(file["joints_dict/joints_position_command"]):
                    raise ValueError(f"{episode_path}: time 与关节数据帧数不一致")
                head = analyze(file, opts)[3] if opts.trim_static_prefix else 0
                tail = analyze(file, opts, reverse=True)[3] if opts.trim_static_suffix else 0
                cut, stop = trim_bounds(count, head, tail)
            self.logger.info(f"{episode_path.name} · 保留原始帧 #{cut} 至 #{stop-1}，共 {stop-cut}/{count} 帧")
        success = self._process_episode(dataset, episode_path, video_topics, has_jpeg, cut, retained, stop)
        return success, retained

    def _convert_episodes_parallel(self, dataset, paths, topics, features, workers):
        # Each subprocess writes its own Parquet and camera files. Only the parent
        # assigns dataset-wide indices and publishes episodes in source order.
        with tempfile.TemporaryDirectory(dir=dataset.root) as folder, ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn"), initializer=setup_logging
        ) as pool:
            pending = deque()
            for idx in range(len(paths)):
                shard = Path(folder) / str(idx)
                future = pool.submit(convert_episode_shard, self.config, paths[idx], topics, features, shard)
                pending.append((shard, future))
                if len(pending) == workers:
                    yield self._collect_episode(dataset, *pending.popleft())
            for shard, future in pending:
                yield self._collect_episode(dataset, shard, future)

    def _collect_episode(self, dataset, shard, future):
        retained, episode, tasks = future.result()
        meta = dataset.meta
        # A shard uses local task IDs, assigned in first-seen order.
        task_ids = []
        for task in tasks:
            task_id = meta.get_task_index(task)
            if task_id not in meta.tasks:
                meta.tasks[task_id] = task
                meta.info["total_tasks"] += 1
                append_jsonlines({"task_index": task_id, "task": task}, dataset.root / TASKS_PATH)
            task_ids.append(task_id)
        if episode is not None:
            index = meta.total_episodes
            source = shard / meta.get_data_file_path(0)
            dest = dataset.root / meta.get_data_file_path(index)
            dest.parent.mkdir(parents=True, exist_ok=True)
            table = pq.read_table(source)
            table = replace_parquet_column(table, "index", np.arange(meta.total_frames, meta.total_frames + len(table)))
            table = replace_parquet_column(table, "episode_index", np.full(len(table), index))
            if task_ids != list(range(len(task_ids))):
                pairs = np.asarray(table["task_index"].to_pylist())
                table = replace_parquet_column(table, "task_index", np.asarray(task_ids)[pairs].tolist())
            pq.write_table(table, dest)
            for key in meta.video_keys:
                video_dest = dataset.root / meta.get_video_file_path(index, key)
                video_dest.parent.mkdir(parents=True, exist_ok=True)
                (shard / meta.get_video_file_path(0, key)).replace(video_dest)
            task = episode["tasks"][0]
            meta.save_episode(index, len(table), task, meta.get_task_index(task), episode["is_episode_success"])
            dataset.consolidated = False
        shutil.rmtree(shard)
        return episode is not None, retained

    def _define_features(
        self,
        hdf5_path: Path,
        video_topics: List[Dict],
        include_video: bool
    ) -> Dict:
        """Extract feature definitions from HDF5 file."""
        features = {}

        with h5py.File(hdf5_path, "r") as f:
            topics = []
            f.visititems(lambda name, obj: topics.append(name) if isinstance(obj, h5py.Dataset) else None)

            for topic in topics:
                topic_parts = topic.split("/")

                if "joints_dict" in topic_parts:
                    topic_key = topic.replace("/", ".")
                    if topic_key in ASTRIBOT_FEATURES:
                        features[topic_key] = {
                            "dtype": str(f[topic][0].dtype),
                            "shape": f[topic][0].shape,
                            "names": ASTRIBOT_FEATURES[topic_key],
                        }

                elif "poses_dict" in topic_parts:
                    features["cartesian_so3_dict.cartesian_pose_state"] = {
                        "dtype": str(f[topic][0].dtype),
                        "shape": (34,),
                        "names": ASTRIBOT_FEATURES["cartesian_so3_dict.cartesian_pose_state"],
                    }
                    if self.config.save_original_state:
                        features[ORIGINAL_CARTESIAN_STATE_KEY] = {
                            "dtype": str(f[topic][0].dtype),
                            "shape": (34,),
                            "names": ASTRIBOT_FEATURES["cartesian_so3_dict.cartesian_pose_state"],
                        }

                elif "command_poses_dict" in topic_parts:
                    features["cartesian_so3_dict.cartesian_pose_command"] = {
                        "dtype": str(f[topic][0].dtype),
                        "shape": (34,),
                        "names": ASTRIBOT_FEATURES["cartesian_so3_dict.cartesian_pose_command"],
                    }

                elif topic == "control_mode_labels":
                    features["is_human_intervention"] = {
                        "dtype": "int64",
                        "shape": (1,),
                        "names": ["is_human_intervention"],
                    }

        # Add video features for JPEG sequence format
        if include_video:
            for topic_info in video_topics:
                if topic_info["format"] == "jpeg_sequence":
                    feature_key = topic_info["topic"].replace("/", ".")
                    features[feature_key] = {
                        "dtype": "video",
                        "shape": (3, topic_info["height"], topic_info["width"]),
                        "names": ["channel", "height", "width"],
                    }

        return features

    def _process_episode(
        self,
        dataset: LeRobotDataset,
        episode_path: Path,
        video_topics: List[Dict],
        has_jpeg: bool,
        cut: int = 0,
        retained=None,
        stop: Optional[int] = None,
    ) -> bool:
        """Process a single episode."""
        try:
            is_episode_success = get_episode_success_flag(episode_path)

            coarse_task = "None"
            valid_frame_num = 0

            frames = self._extract_episode_frames(episode_path, video_topics, has_jpeg, cut, stop)
            for source_index, (frame, tasks, coarse_task_frame) in enumerate(frames, start=cut):
                if tasks[0] == 'None':
                    continue
                if retained is not None:
                    retained.append(source_index)
                coarse_task = coarse_task_frame
                valid_frame_num += 1
                dataset.add_frame_no_save(frame, tasks, coarse_task=coarse_task_frame)

            if valid_frame_num == 0:
                self.logger.warning(f"Episode {episode_path.name} has no valid frames")
                return False

            dataset.save_episode_no_save(task=coarse_task, encode_videos=True, is_episode_success=is_episode_success)
            return True

        except Exception as e:
            if retained is not None:
                raise
            self.logger.error(f"Failed to process {episode_path}: {e}")
            traceback.print_exc()
            dataset.episode_buffer = dataset.create_episode_buffer()
            return False

    def _extract_episode_frames(
        self,
        episode_path: Path,
        video_topics: List[Dict],
        has_jpeg: bool,
        cut: int = 0,
        stop: Optional[int] = None,
    ) -> Generator[Tuple[Dict, List[str], str], None, None]:
        """Extract frames from a single HDF5 episode."""
        with h5py.File(episode_path, "r") as file:
            num_frames = file["/joints_dict/joints_position_command"].shape[0]

            # Pre-load JPEG frames if needed
            jpeg_frames = {}
            if has_jpeg:
                for topic_info in video_topics:
                    if topic_info["format"] == "jpeg_sequence":
                        topic = topic_info["topic"]
                        jpeg_frames[topic] = self.video_handler.decode_jpeg_frames(file, topic)

            for frame_idx in range(cut, num_frames if stop is None else stop):
                frame = {}

                # Extract non-video features
                for feature_id in ASTRIBOT_FEATURES:
                    feature_name_hd5 = feature_id.replace(".", "/")

                    if feature_id == 'cartesian_so3_dict.cartesian_pose_command':
                        frame[feature_id] = torch.from_numpy(
                            self._extract_cartesian_pose(file, frame_idx, is_command=True)
                        )

                    elif feature_id == 'cartesian_so3_dict.cartesian_pose_state':
                        if self.config.replace_state_with_action and frame_idx > cut:
                            pose = self._extract_cartesian_pose(file, frame_idx - 1, is_command=True)
                        else:
                            pose = self._extract_cartesian_pose(file, frame_idx, is_command=False)
                        frame[feature_id] = torch.from_numpy(pose)

                    elif feature_name_hd5 in file:
                        frame[feature_id] = torch.from_numpy(file[feature_name_hd5][frame_idx])

                if self.config.save_original_state:
                    # Preserve the actual measured Cartesian pose alongside
                    # the legacy state field when explicitly requested.
                    frame[ORIGINAL_CARTESIAN_STATE_KEY] = torch.from_numpy(
                        self._extract_cartesian_pose(file, frame_idx, is_command=False)
                    )

                # Add human intervention flag
                if "control_mode_labels" in file:
                    frame["is_human_intervention"] = torch.tensor(
                        [file["control_mode_labels"][frame_idx]], dtype=torch.int64
                    )

                # Add JPEG frames
                for topic_info in video_topics:
                    if topic_info["format"] == "jpeg_sequence":
                        topic = topic_info["topic"]
                        feature_key = topic.replace("/", ".")
                        # Convert BGR to RGB
                        frame[feature_key] = jpeg_frames[topic][frame_idx][..., ::-1]

                # Read prompts
                if self.config.coarse_prompt:
                    tasks = [self.config.coarse_prompt]
                    coarse_task = self.config.coarse_prompt
                else:
                    tasks = [file['fine_prompt'][frame_idx].decode('utf-8')] if 'fine_prompt' in file else ['None']
                    coarse_task = file['coarse_prompt'][frame_idx].decode('utf-8') if 'coarse_prompt' in file else 'None'

                yield frame, tasks, coarse_task

    def _extract_cartesian_pose(self, file: h5py.File, frame_idx: int, is_command: bool) -> np.ndarray:
        """Extract cartesian pose from HDF5 file."""
        prefix = 'command_poses_dict' if is_command else 'poses_dict'
        joint_key = 'joints_position_command' if is_command else 'joints_position_state'

        torso = xyz_quat_to_so3(file[f'{prefix}/astribot_torso'][frame_idx])
        left_hand = xyz_quat_to_so3(file[f'{prefix}/astribot_arm_left'][frame_idx])
        left_g = file[f'{prefix}/astribot_gripper_left'][frame_idx]
        right_hand = xyz_quat_to_so3(file[f'{prefix}/astribot_arm_right'][frame_idx])
        right_g = file[f'{prefix}/astribot_gripper_right'][frame_idx]
        head = file[f'joints_dict/{joint_key}'][frame_idx][-2:]
        chassis = file[f'joints_dict/{joint_key}'][frame_idx][:3]

        return np.concatenate([torso, left_hand, left_g, right_hand, right_g, head, chassis])


    # def _extract_cartesian_pose(self, file: h5py.File, frame_idx: int, is_command: bool) -> np.ndarray:
    #     """Extract cartesian pose from HDF5 file using ROS2 format.

    #     Args:
    #         file: Open HDF5 file handle
    #         frame_idx: Frame index to extract
    #         is_command: True for command pose, False for state pose
    #     """
    #     prefix = 'command_poses_dict' if is_command else 'poses_dict'
    #     joint_key = 'joints_position_command' if is_command else 'joints_position_state'

    #     merge_pose = file[f'{prefix}/merge_pose'][frame_idx]
    #     joint_pose = file[f'joints_dict/{joint_key}'][frame_idx]

    #     torso = xyz_quat_to_so3(merge_pose[7:14])
    #     left_hand = xyz_quat_to_so3(merge_pose[14:21])
    #     left_g = np.atleast_1d(joint_pose[14])
    #     right_hand = xyz_quat_to_so3(merge_pose[21:28])
    #     right_g = np.atleast_1d(joint_pose[22])
    #     head = joint_pose[-2:]
    #     chassis = joint_pose[:3]

    #     return np.concatenate([torso, left_hand, left_g, right_hand, right_g, head, chassis])


    def _update_info_json(self, output_dir: Path, video_topics: List[Dict], num_episodes: int) -> None:
        """Update info.json with MP4 video features."""
        info_path = output_dir / "meta" / "info.json"

        with open(info_path, 'r') as f:
            info = json.load(f)

        # Add video features for MP4 format
        mp4_topics = [t for t in video_topics if t["format"] == "mp4"]

        for topic_info in mp4_topics:
            feature_name = topic_info["topic"].replace("/", ".")
            info["features"][feature_name] = {
                "dtype": "video",
                "shape": [3, topic_info["height"], topic_info["width"]],
                "names": ["channel", "height", "width"],
                "info": {
                    "video.fps": float(info["fps"]),
                    "video.height": topic_info["height"],
                    "video.width": topic_info["width"],
                    "video.channels": 3,
                    "video.codec": "h264",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "has_audio": False
                }
            }

        # Update total_videos count
        info["total_videos"] = num_episodes * len(video_topics)

        with open(info_path, 'w') as f:
            json.dump(info, f, indent=4)

        self.logger.info(f"Updated info.json with {len(mp4_topics)} video features")


def replace_parquet_column(table, name, values):
    field = table.schema.field(name)
    return table.set_column(table.schema.get_field_index(name), field, pa.array(values, type=field.type))


def convert_episode_shard(config, path, topics, features, shard):
    converter = HDF5Converter(config)
    # add_frame_no_save keeps JPEG frames in the local episode buffer.
    dataset = LeRobotDataset.create(root=shard, repo_id=config.dataset_name, fps=config.fps,
                                    robot_type=config.robot_type, features=features)
    has_jpeg = any(topic["format"] == "jpeg_sequence" for topic in topics)
    success, retained = converter._convert_episode(dataset, path, topics, has_jpeg)
    return retained, dataset.meta.episodes[0] if success else None, list(dataset.meta.tasks.values())


# ============================================================================
# CLI
# ============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HDF5 to LeRobot converter")

    data_dir = Path(__file__).resolve().parents[2] / "data"
    parser.add_argument("--raw-path", type=Path, dest="raw_path",
                        help="Raw data directory containing hdf5/ (default: project data/<dataset-name>)")
    parser.add_argument("--output-path", type=Path, default=data_dir / "lerobot_output", dest="output_path",
                        help="Output directory for LeRobot dataset (default: project data/lerobot_output)")
    parser.add_argument("--dataset-name", type=str, required=True, dest="dataset_name",
                        help="Name of the output dataset")
    parser.add_argument("--fps", type=int, default=30,
                        help="Frames per second (default: 30)")
    parser.add_argument("--video-crf", type=int, default=22,
                        help="Video quality value, 0-51; NVENC uses CQ and libx264 uses CRF (default: 22)")
    parser.add_argument("--video-gop", type=int, default=2,
                        help="Maximum distance between keyframes, in frames (default: 2)")
    parser.add_argument("--video-encoder", choices=("h264_nvenc", "libx264"), default="h264_nvenc",
                        help="Video encoder (default: h264_nvenc)")
    parser.add_argument("--video-workers", type=int, default=0,
                        help="Concurrent video encoders, 0 selects automatically (default: 0)")
    parser.add_argument("--robot-type", type=str, default="S1-stationary", dest="robot_type",
                        help="Robot type (default: S1-stationary)")
    parser.add_argument("--episode-workers", type=int, default=2, help="每个数据集并行转换的 episode 数（默认 2）")
    parser.add_argument("--nproc", type=int, default=2,
                        help="Number of image writer processes (default: 2)")
    parser.add_argument("--nthreads", type=int, default=2,
                        help="Number of image writer threads (default: 2)")
    # The current web server process may still append this legacy option until it restarts.
    parser.add_argument("--video-cq", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--coarse-prompt", type=str, default=None, dest="coarse_prompt",
                        help="Custom coarse prompt to override JSON extraction")
    parser.add_argument("--replace-state-with-action", action="store_true", default=False,
                        dest="replace_state_with_action",
                        help="Replace state with previous action (except frame 0)")
    parser.add_argument("--save-original-state", action="store_true", default=False,
                        dest="save_original_state",
                        help="Save raw 34D Cartesian state as cartesian_pose_original_state")
    parser.add_argument("--filter-lerobot-path", type=Path, default=None,
                        help="仅转换此 LeRobot 数据集 meta/episodes.jsonl 中存在的 episode_index")

    parser.add_argument("--trim-static-prefix", action="store_true", help="裁去每条 episode 的开头静止帧")
    parser.add_argument("--trim-static-suffix", action="store_true", help="从末帧向前检测并裁去结尾静止帧")
    detector_options(parser)
    args = parser.parse_args()
    if not 0 <= args.video_crf <= 51:
        parser.error("--video-crf must be between 0 and 51")
    if args.video_gop < 1:
        parser.error("--video-gop must be at least 1")
    if args.episode_workers < 1:
        parser.error("--episode-workers must be a positive integer")
    if args.video_workers < 0:
        parser.error("--video-workers must be 0 (automatic) or a positive integer")
    if args.trim_static_prefix or args.trim_static_suffix:
        try:
            validate_options(args)
        except ValueError as error:
            parser.error(str(error))
    if args.raw_path is None:
        args.raw_path = data_dir / args.dataset_name
    return args


def main() -> None:
    setup_logging(level="info")
    args = parse_args()

    config = ConverterConfig(
        raw_path=args.raw_path,
        output_path=args.output_path,
        dataset_name=args.dataset_name,
        fps=args.fps,
        video_crf=args.video_crf,
        video_gop=args.video_gop,
        video_encoder=args.video_encoder,
        video_workers=args.video_workers,
        robot_type=args.robot_type,
        episode_workers=args.episode_workers,
        nproc=args.nproc,
        nthreads=args.nthreads,
        coarse_prompt=args.coarse_prompt,
        replace_state_with_action=args.replace_state_with_action,
        save_original_state=args.save_original_state,
        trim_options=args if args.trim_static_prefix or args.trim_static_suffix else None,
        filter_lerobot_path=args.filter_lerobot_path.expanduser().resolve() if args.filter_lerobot_path else None,
    )

    converter = HDF5Converter(config)
    converter.run()


if __name__ == "__main__":
    main()
