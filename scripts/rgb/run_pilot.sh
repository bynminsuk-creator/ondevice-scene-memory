#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(dirname "$(readlink -f "$0")")
WORK_ROOT=$(realpath "$SCRIPT_DIR/../../..")
REPO_ROOT=$(realpath "$SCRIPT_DIR/../..")
OUT_DIR=${1:-"$WORK_ROOT/rgb_adapter_2fps"}
RGB_PYTHON="$WORK_ROOT/.venv/bin/python"
DEPTH_PYTHON=${RGB_DEPTH_PYTHON:-/home/aaron/Desktop/Semantic-Mapping-Mesh/semantic/.venv/bin/python}
export ORT_DYLIB_PATH=${RGB_ONNX_RUNTIME:-"$WORK_ROOT/.venv/lib/python3.10/site-packages/onnxruntime/capi/libonnxruntime.so.1.23.2"}
export RAYON_NUM_THREADS=4
"$RGB_PYTHON" "$SCRIPT_DIR/prepare_pilot.py" --out "$OUT_DIR"
"$DEPTH_PYTHON" "$SCRIPT_DIR/predict_depth.py" --out "$OUT_DIR"
"$RGB_PYTHON" "$SCRIPT_DIR/export_stream.py" --out "$OUT_DIR"
cd "$REPO_ROOT"
target/dev-fast/ondevice --stream "$OUT_DIR/iphone_rgb.mmf" \
    --seg /home/aaron/ondevice-scene-memory/models/ObjectSAM-416_640.onnx \
    --embed "$WORK_ROOT/models/siglip2-base-patch32-256/vision_model.native.onnx" \
    --every 1 --no-drop --threads none --scene-step 2 --scene-vox 0.015 \
    --pts-obs 2 --max-depth 4 --pts-depth 4 --out "$OUT_DIR/memory" \
    > "$OUT_DIR/native.log" 2>&1
"$RGB_PYTHON" - "$OUT_DIR" <<'PY'
import json,shutil,sys
from pathlib import Path
p=Path(sys.argv[1])
inputs=json.loads((p/'inputs.json').read_text())
shutil.copyfile(p/'rgb'/inputs['frames'][-1]['name'],p/'memory/cam.jpg')
v=json.loads((p/'memory/view.json').read_text())
print('RGB bridge complete:',len(inputs['frames']),'frames;',v['scene_points']['submap']['n'],'surface points;',len(v['objects']),'published object candidates')
PY
