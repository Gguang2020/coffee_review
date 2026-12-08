#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${ROBOT_LEARNING_PYTHON:-$HOME/miniconda3/envs/robot_learning/bin/python}"
if [[ ! -x "$python_bin" && -z "${ROBOT_LEARNING_PYTHON:-}" ]]; then python_bin=python3; fi
download_port="${DOWNLOAD_PORT:-18837}"
exec "$python_bin" "$script_dir/serve_download.py" --port "$download_port" "$@"
