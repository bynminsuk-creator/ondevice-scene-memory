#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(dirname "$(readlink -f "$0")")
WORK_ROOT=$(realpath "$SCRIPT_DIR/../../..")
RGB_PYTHON="$WORK_ROOT/.venv/bin/python"
DEPTH_PYTHON=${RGB_DEPTH_PYTHON:-/home/aaron/Desktop/Semantic-Mapping-Mesh/semantic/.venv/bin/python}
OUT_DIR="$WORK_ROOT/rgb_adapter_refined"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
"$RGB_PYTHON" "$SCRIPT_DIR/refine_global_geometry.py"
"$RGB_PYTHON" "$SCRIPT_DIR/prepare_pilot.py" --out "$OUT_DIR" --start 0 --end 81 \
    --model "$WORK_ROOT/pose_refined/registered_model" --images "$WORK_ROOT/pose_full5fps/images" \
    --timestamps "$WORK_ROOT/pose_full5fps/timestamps.csv"
"$RGB_PYTHON" "$SCRIPT_DIR/filter_full_inputs.py" --out "$OUT_DIR"
"$DEPTH_PYTHON" "$SCRIPT_DIR/predict_depth.py" --out "$OUT_DIR"
"$RGB_PYTHON" "$SCRIPT_DIR/export_stream.py" --out "$OUT_DIR" --reference "$WORK_ROOT/rgb_adapter_full5fps" --reuse-world-only
"$RGB_PYTHON" "$SCRIPT_DIR/sparse_guided_depth.py" --out "$OUT_DIR"
"$DEPTH_PYTHON" "$SCRIPT_DIR/multiview_depth.py" --out "$OUT_DIR"
"$RGB_PYTHON" "$SCRIPT_DIR/run_native_variant.py" --out "$OUT_DIR" --variant consistent
"$RGB_PYTHON" "$SCRIPT_DIR/run_native_variant.py" --out "$OUT_DIR" --variant supported
"$RGB_PYTHON" "$SCRIPT_DIR/tabletop_planes.py" --out "$OUT_DIR"
"$RGB_PYTHON" "$SCRIPT_DIR/run_native_variant.py" --out "$OUT_DIR" --variant planar
"$RGB_PYTHON" "$SCRIPT_DIR/clean_native_geometry.py"
"$RGB_PYTHON" "$SCRIPT_DIR/compare_refined_geometry.py"
