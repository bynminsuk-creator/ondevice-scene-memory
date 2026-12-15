#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(dirname "$(readlink -f "$0")")
WORK_ROOT=$(realpath "$SCRIPT_DIR/../../..")
RGB_PYTHON="$WORK_ROOT/.venv/bin/python"
DEPTH_PYTHON=${RGB_DEPTH_PYTHON:-/home/aaron/Desktop/Semantic-Mapping-Mesh/semantic/.venv/bin/python}
RENDER_PYTHON=${RGB_RENDER_PYTHON:-/home/aaron/Desktop/OpenLORIS-Office/.venv/bin/python}
OUT_DIR="$WORK_ROOT/rgb_adapter_5fps"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
"$RGB_PYTHON" "$SCRIPT_DIR/densify_poses.py" > "$WORK_ROOT/pose5fps.log" 2>&1
"$RGB_PYTHON" "$SCRIPT_DIR/prepare_pilot.py" --out "$OUT_DIR" \
    --model "$WORK_ROOT/pose5fps/registered_model" --images "$WORK_ROOT/pose5fps/images" \
    --timestamps "$WORK_ROOT/pose5fps/timestamps.csv"
"$DEPTH_PYTHON" "$SCRIPT_DIR/predict_depth.py" --out "$OUT_DIR"
"$RGB_PYTHON" "$SCRIPT_DIR/export_stream.py" --out "$OUT_DIR" --reference "$WORK_ROOT/rgb_adapter_2fps"
"$RGB_PYTHON" "$SCRIPT_DIR/temporal_depth.py" --out "$OUT_DIR"
"$RGB_PYTHON" "$SCRIPT_DIR/run_native_variant.py" --out "$OUT_DIR" --variant raw
"$RGB_PYTHON" "$SCRIPT_DIR/run_native_variant.py" --out "$OUT_DIR" --variant temporal
"$RGB_PYTHON" "$SCRIPT_DIR/evaluate_depth_consistency.py"
EGL_PLATFORM=surfaceless "$RENDER_PYTHON" "$SCRIPT_DIR/compare_native_views.py"
"$RGB_PYTHON" "$SCRIPT_DIR/write_5fps_report.py"
