#!/usr/bin/env bash
set -euo pipefail
WORK_ROOT=$(cd -- "$(dirname -- "$0")/../../.." && pwd)
export CUDA_HOME="$WORK_ROOT/toolchains/cuda-12.1-build"
export PATH="$WORK_ROOT/.venv-mast3r/bin:$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.9
export MAX_JOBS=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
PROJECT_DIR="$WORK_ROOT/external/MASt3R-SLAM"
python -m pip install --no-deps --no-build-isolation -e "$PROJECT_DIR/thirdparty/mast3r"
python -m pip install --no-deps --no-build-isolation "$PROJECT_DIR/thirdparty/mast3r/asmk"
python -m pip install --no-deps --no-build-isolation "$PROJECT_DIR/thirdparty/mast3r/dust3r/croco/models/curope"
python -m pip install --no-deps --no-build-isolation -e "$PROJECT_DIR/thirdparty/in3d"
python -m pip install --no-deps --no-build-isolation -e "$PROJECT_DIR"
python -c 'import torch, lietorch, curope, mast3r_slam_backends; print("CUDA components ready", torch.cuda.get_device_name())'
