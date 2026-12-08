#!/usr/bin/env python3
"""Upload a LeRobot directory and materialize symlinked videos as KS3 objects."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import tempfile


DEFAULT_KS3_ROOT = 'ks3://stardust/ks3-regular/gg/data'


def destination_for(dataset: Path, root: str) -> str:
    if dataset.parent.name.startswith('coffee_step2_annotated_'):
        batch, export_name = dataset.parent.parent.name, dataset.parent.name
        return f'{root.rstrip("/")}/{batch}/{export_name}/{dataset.name}/'
    return f'{root.rstrip("/")}/{dataset.parent.name}/{dataset.name}/'


def run_copy(ks3util: Path, config: Path, source: Path, destination: str,
             jobs: int, parallel: int, on_line=None, on_process=None) -> None:
    command = [str(ks3util), '--config-file', str(config), '--pb-output-mode=newline',
               'cp', '-u', '-r', str(source) + '/', destination,
               '--parallel', str(parallel), '-j', str(jobs)]
    tail = deque(maxlen=4)
    last_error = ''
    with subprocess.Popen(command, text=True, errors='replace', stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT) as process:
        if on_process is not None:
            on_process(process)
        try:
            for raw in process.stdout:
                line = raw.strip()
                if not line:
                    continue
                tail.append(line)
                if '错误' in line or 'error' in line.lower():
                    last_error = line
                if on_line is None:
                    print(line, flush=True)
                else:
                    on_line(line)
            return_code = process.wait()
        finally:
            if on_process is not None:
                on_process(None)
        if return_code:
            raise RuntimeError(last_error or ' '.join(tail) or f'ks3util exited {return_code}')


def symlinked_videos(dataset: Path) -> list[Path]:
    videos = dataset / 'videos'
    if not videos.is_dir():
        return []
    links = [path for path in videos.rglob('*') if path.is_symlink()]
    for link in links:
        target = link.resolve(strict=True)
        if not target.is_file():
            raise ValueError(f'Video symlink does not point to a file: {link}')
    return links


def upload_symlinked_videos(links: list[Path], dataset: Path, destination: str,
                            staging_dir: Path, ks3util: Path, config: Path,
                            jobs: int, parallel: int, on_line=None, on_process=None) -> None:
    if not links:
        return
    with tempfile.TemporaryDirectory(prefix='.lerobot-ks3-upload-', dir=staging_dir) as temporary:
        staging_videos = Path(temporary) / 'videos'
        for link in links:
            staged_video = staging_videos / link.relative_to(dataset / 'videos')
            staged_video.parent.mkdir(parents=True, exist_ok=True)
            os.link(link.resolve(strict=True), staged_video)
        video_destination = destination.rstrip('/') + '/videos/'
        run_copy(ks3util, config, staging_videos, video_destination, jobs, parallel,
                 on_line, on_process)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True,
                        help='LeRobot directory containing meta/, data/ and optionally videos/')
    parser.add_argument('--destination', help='Full KS3 destination prefix for this LeRobot directory')
    parser.add_argument('--destination-root', default=DEFAULT_KS3_ROOT,
                        help=f'Default KS3 root when --destination is omitted ({DEFAULT_KS3_ROOT})')
    parser.add_argument('--ks3util', type=Path, default=Path('/home/astribot/ks3/ks3util'))
    parser.add_argument('--config-file', type=Path, default=Path.home() / '.ks3utilconfig')
    parser.add_argument('--staging-dir', type=Path,
                        help='Directory on the same filesystem as the symlinked video sources')
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--parallel', type=int, default=8)
    args = parser.parse_args()

    dataset = args.dataset.expanduser().resolve(strict=True)
    if not dataset.is_dir() or not (dataset / 'meta' / 'info.json').is_file():
        parser.error('--dataset must be a LeRobot directory containing meta/info.json')
    destination = args.destination or destination_for(dataset, args.destination_root)
    if not destination.startswith('ks3://'):
        parser.error('KS3 destination must start with ks3://')
    links = symlinked_videos(dataset)
    staging_dir = (args.staging_dir.expanduser().resolve() if args.staging_dir
                   else dataset.parent.resolve())
    staging_dir.mkdir(parents=True, exist_ok=True)

    run_copy(args.ks3util, args.config_file, dataset, destination, args.jobs, args.parallel)
    upload_symlinked_videos(links, dataset, destination, staging_dir,
                            args.ks3util, args.config_file, args.jobs, args.parallel)
    print(json.dumps({'dataset': str(dataset), 'destination': destination,
                      'symlinked_videos_uploaded': len(links)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
