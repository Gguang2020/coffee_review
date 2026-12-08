#!/usr/bin/env python3
"""Upload LeRobot dataset directories to a KS3 prefix."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys


DEFAULT_DATASET_ROOT = Path(
    "/home/astribot/work/dataset_tool/data_review/coffee_review/data/lerobot_output"
)
DEFAULT_DESTINATION_ROOT = "ks3://stardust/ks3-regular/gg/data/make_coffee"
DEFAULT_DATASETS = [
    "20261127_Cognition_demo_coffee_r1_complete_S1_43_2_add_cloud_stages_annotated",
    "20261127_Cognition_demo_coffee_r1_complete_S1_43_3_add_cloud_stages_annotated",
    "20261130_Cognition_demo_coffee_r1_complete_S1_43_1_add_cloud_stages_annotated",
    "20261130_Cognition_demo_coffee_r1_complete_S1_43_2_add_15_cloud_stages_annotated",
    "20261130_Cognition_demo_coffee_r1_complete_S1_43_2_add_cloud_stages_annotated",
    "20261130_Cognition_demo_coffee_r1_complete_S1_43_3_add_15_cloud_stages_annotated",
]


def local_files(source: Path) -> dict[str, int]:
    files = {}
    for directory, _, filenames in os.walk(source):
        for filename in filenames:
            path = Path(directory) / filename
            if path.is_file():
                files[path.relative_to(source).as_posix()] = path.stat().st_size
    return files


def verify_dataset(args: argparse.Namespace, source: Path, destination: str) -> bool:
    command = [
        str(args.ks3util),
        "--config-file",
        str(args.config_file),
        "ls",
        "--connect-timeout=10",
        "--retry-times=3",
        destination,
    ]
    result = subprocess.run(command, capture_output=True, text=True, errors="replace")
    if result.returncode:
        print(f"KS3 listing failed for {destination}: {result.stderr.strip()}", file=sys.stderr)
        return False

    remote_prefix = destination.rstrip("/") + "/"
    remote_files = {}
    for line in result.stdout.splitlines():
        if remote_prefix not in line:
            continue
        metadata, name = line.split(remote_prefix, 1)
        if not name or name.endswith("/"):
            continue
        fields = metadata.split()
        try:
            remote_files[name] = int(fields[-3])
        except (IndexError, ValueError):
            print(f"Could not parse KS3 object listing: {line}", file=sys.stderr)
            return False

    expected = local_files(source)
    missing_or_different = {
        name for name, size in expected.items() if remote_files.get(name) != size
    }
    if missing_or_different:
        print(
            f"Verification mismatch for {source.name}: "
            f"{len(missing_or_different)} missing/different",
            file=sys.stderr,
        )
        for name in sorted(missing_or_different)[:10]:
            print(f"  {name}", file=sys.stderr)
        return False

    print(f"[{source.name}] verified {len(expected)} files", flush=True)
    return True


def upload_dataset(args: argparse.Namespace, name: str) -> bool:
    source = args.dataset_root / name
    if not source.is_dir():
        print(f"Missing dataset directory: {source}", file=sys.stderr)
        return False

    destination = f"{args.destination_root.rstrip('/')}/{name}/"
    command = [
        str(args.ks3util),
        "--config-file",
        str(args.config_file),
        "cp",
        "-r",
        "-f",
        "-u",
        "--update-rule=5",
        "--enable-symlink-dir",
        "--connect-timeout=10",
        "--read-timeout=180",
        "--retry-times=5",
        f"--jobs={args.jobs}",
        "--pb-output-mode=newline",
        "--pb-output-interval=1",
        str(source) + "/",
        destination,
    ]

    for attempt in range(1, args.retries + 2):
        print(f"\n[{name}] upload attempt {attempt}/{args.retries + 1}", flush=True)
        failed_count = None
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            count = re.search(r"Failed count:\s*(\d+)", line)
            if count:
                failed_count = int(count[1])
        return_code = process.wait()
        uploaded = return_code == 0 and failed_count == 0
        if uploaded and verify_dataset(args, source, destination):
            print(f"[{name}] upload completed", flush=True)
            return True
        if attempt <= args.retries:
            print(f"[{name}] upload had failures; retrying with incremental update", flush=True)
        else:
            print(f"[{name}] upload failed after retries", file=sys.stderr, flush=True)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "datasets",
        nargs="*",
        help="Dataset directory names under --dataset-root. Defaults to the six coffee datasets.",
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--destination-root", default=DEFAULT_DESTINATION_ROOT)
    parser.add_argument("--ks3util", type=Path, default=Path("/home/astribot/ks3/ks3util"))
    parser.add_argument("--config-file", type=Path, default=Path.home() / ".ks3utilconfig")
    parser.add_argument("--retries", type=int, default=3, help="Retries after the first attempt")
    parser.add_argument(
        "--jobs",
        type=int,
        default=5,
        help="Number of concurrent files to upload",
    )
    args = parser.parse_args()

    if args.retries < 0:
        parser.error("--retries must be zero or greater")
    if not 1 <= args.jobs <= 10000:
        parser.error("--jobs must be between 1 and 10000")
    if not args.destination_root.startswith("ks3://"):
        parser.error("--destination-root must start with ks3://")
    if not args.ks3util.is_file():
        parser.error(f"ks3util executable not found: {args.ks3util}")
    if not args.config_file.is_file():
        parser.error(f"KS3 config file not found: {args.config_file}")

    datasets = args.datasets or DEFAULT_DATASETS
    failed = [name for name in datasets if not upload_dataset(args, name)]
    if failed:
        print("\nFailed datasets:", file=sys.stderr)
        for name in failed:
            print(f"  {name}", file=sys.stderr)
        return 1
    print(f"\nUploaded {len(datasets)} dataset(s) successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
