"""Compatibility entry point for the step4 LeRobot exporter."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_lerobot_with_subtasks import (
    STEP4_LABELS as LABELS,
    main as export_main,
)


def main():
    export_main(['step4', *sys.argv[1:]])


if __name__ == '__main__':
    main()
