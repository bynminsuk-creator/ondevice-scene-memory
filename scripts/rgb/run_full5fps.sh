#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(dirname "$(readlink -f "$0")")
WORK_ROOT=$(realpath "$SCRIPT_DIR/../../..")
RGB_PYTHON="$WORK_ROOT/.venv/bin/python"
DEPTH_PYTHON=${RGB_DEPTH_PYTHON:-/home/aaron/Desktop/Semantic-Mapping-Mesh/semantic/.venv/bin/python}
RENDER_PYTHON=${RGB_RENDER_PYTHON:-/home/aaron/Desktop/OpenLORIS-Office/.venv/bin/python}
OUT_DIR="$WORK_ROOT/rgb_adapter_full5fps"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
if [[ "${RGB_REUSE_FULL_POSES:-0}" != 1 ]]; then
    "$RGB_PYTHON" "$SCRIPT_DIR/extend_full_poses.py" > "$WORK_ROOT/pose_full5fps.log" 2>&1
fi
"$RGB_PYTHON" "$SCRIPT_DIR/prepare_pilot.py" --out "$OUT_DIR" --start 0 --end 81 \
    --model "$WORK_ROOT/pose_full5fps/registered_model" --images "$WORK_ROOT/pose_full5fps/images" \
    --timestamps "$WORK_ROOT/pose_full5fps/timestamps.csv"
"$RGB_PYTHON" "$SCRIPT_DIR/filter_full_inputs.py"
"$DEPTH_PYTHON" "$SCRIPT_DIR/predict_depth.py" --out "$OUT_DIR"
"$RGB_PYTHON" "$SCRIPT_DIR/export_stream.py" --out "$OUT_DIR" --reference "$WORK_ROOT/rgb_adapter_5fps"
"$RGB_PYTHON" "$SCRIPT_DIR/check_full_trajectory.py"
"$RGB_PYTHON" "$SCRIPT_DIR/temporal_depth.py" --out "$OUT_DIR"
"$RGB_PYTHON" "$SCRIPT_DIR/run_native_variant.py" --out "$OUT_DIR" --variant temporal
"$RGB_PYTHON" "$SCRIPT_DIR/run_native_variant.py" --out "$OUT_DIR" --variant temporal --depth-limit 6
EGL_PLATFORM=surfaceless "$RENDER_PYTHON" "$SCRIPT_DIR/compare_full_views.py"
