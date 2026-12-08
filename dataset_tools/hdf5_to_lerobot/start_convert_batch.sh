#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${ROBOT_LEARNING_PYTHON:-$HOME/miniconda3/envs/robot_learning/bin/python}"
if [[ ! -x "$python_bin" && -z "${ROBOT_LEARNING_PYTHON:-}" ]]; then
    python_bin=python3
fi
exec "$python_bin" "$script_dir/convert_batch.py" --python "$python_bin" --open-browser "$@"
