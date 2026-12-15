"""Estimate RGB depth with the official indoor metric DA-V2 Small checkpoint.

Run using the existing semantic/.venv Python with PyTorch CUDA 2.5.1.
Predictions are estimates, not measured depth or validated metric geometry.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=ROOT/'rgb_adapter_pilot')
args=parser.parse_args()
OUT=args.out.resolve()
sys.path.insert(0,str(ROOT/'external/depth-anything-v2/metric_depth'))
from depth_anything_v2.dpt import DepthAnythingV2

weights=ROOT/'models/depth_anything_v2_metric_hypersim_vits.pth'
torch.set_num_threads(4)
device='cuda' if torch.cuda.is_available() else 'cpu'
model=DepthAnythingV2(encoder='vits',features=64,out_channels=[48,96,192,384],max_depth=20)
model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
model.to(device).eval()
(OUT/'predicted_depth').mkdir(exist_ok=True)
manifest=json.loads((OUT/'inputs.json').read_text())
times=[]
with torch.inference_mode():
    for frame in manifest['frames']:
        bgr=cv2.imread(str(OUT/'rgb'/frame['name']))
        start=time.monotonic()
        depth=model.infer_image(bgr,518)
        if device=='cuda':torch.cuda.synchronize()
        times.append(time.monotonic()-start)
        if not np.isfinite(depth).all() or np.any(depth<=0):
            raise ValueError(f'Invalid predicted depth in {frame["name"]}')
        np.save(OUT/'predicted_depth'/f'{Path(frame["name"]).stem}.npy',depth.astype(np.float32))
        print(frame['name'],f'{times[-1]:.3f}s',np.percentile(depth,[1,50,99]).tolist(),flush=True)
metadata=dict(model='Depth Anything V2 Metric Hypersim Small',
    checkpoint_source='https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small',
    weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),device=device,
    frames=len(times),inference_seconds=sum(times),depth_kind='RGB prediction; no measured depth',
    metric_accuracy_validated=False)
(OUT/'depth_model.json').write_text(json.dumps(metadata,indent=2))
