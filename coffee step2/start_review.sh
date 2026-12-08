#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
PYTHON="${PYTHON:-/home/astribot/miniconda3/envs/robot_learning/bin/python}"

exec "$PYTHON" "$SCRIPT_DIR/serve.py" \
  --datasets-root "$PROJECT_ROOT/data/lerobot_output" \
  --port 18814 --title "coffee step2 · 数据集切分与复核" "$@"
