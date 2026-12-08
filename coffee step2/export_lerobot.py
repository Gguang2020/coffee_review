"""Compatibility entry point for the step2 LeRobot exporter."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_lerobot_with_subtasks import (
    DEFAULT_SOURCE,
    STEP2_LABELS as LABELS,
    FIELDS,
    build,
    export_episode,
    lines,
    write_dataset_metadata,
    write_lines,
    write_subtask_episode,
    write_videos,
    main as export_main,
)


def main():
    export_main(['step2', *sys.argv[1:]])


if __name__ == '__main__':
    main()
