#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(dirname "$(readlink -f "$0")")
WORK_ROOT=$(realpath "$SCRIPT_DIR/../../..")
RGB_PYTHON="$WORK_ROOT/.venv/bin/python"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
"$RGB_PYTHON" "$SCRIPT_DIR/multi_desk.py"
"$RGB_PYTHON" -m unittest discover -s "$SCRIPT_DIR" -p 'test_*desk.py' -v \
    > "$WORK_ROOT/multi_desk/test_all.log" 2>&1
"$RGB_PYTHON" "$SCRIPT_DIR/present_multi_desk.py"
