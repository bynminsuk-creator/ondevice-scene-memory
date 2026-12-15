"""Matched-resolution single-image/video depth experiment; no sensor inputs.

Use the existing CUDA Python. Dependencies are isolated under external/.
Upstream weights and inference window selection are unchanged. SDPA implements
the same evaluation attention without materializing the full attention matrix.
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]


def image_attention(self, x):
    b, n, c = x.shape
    q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
    x = F.scaled_dot_product_attention(q, k, v, dropout_p=0., scale=self.scale)
    return self.proj_drop(self.proj(x.transpose(1, 2).reshape(b, n, c)))


def temporal_attention(self, query, key, value, attention_mask=None):
    if self.upcast_attention or self.upcast_softmax:
        raise ValueError('Pilot SDPA adapter expects default non-upcast attention')
    mask = None if attention_mask is None else attention_mask.unsqueeze(1)
    # CUDA flash-attention has a grid limit on this flattened batch axis.
    # Chunk independent sequences; no temporal context is removed.
    result = torch.cat([
        F.scaled_dot_product_attention(query[i:i+16384].unsqueeze(1), key[i:i+16384].unsqueeze(1),
            value[i:i+16384].unsqueeze(1), attn_mask=None if mask is None else mask[i:i+16384],
            dropout_p=0., scale=self.scale).squeeze(1)
        for i in range(0,len(query),16384)], dim=0)
    return self.reshape_batch_dim_to_heads(result)


def dense_context(frames, source):
    """Use original 30 fps RGB context, retaining exact RGB for mapped frames."""
    source_ids={r['name']:int(r['source_frame_index']) for r in csv.DictReader((ROOT/'frames.csv').open())}
    ids=[source_ids[f['name']] if f['name'].startswith('frame_') else int(Path(f['name']).stem.split('_f')[-1]) for f in frames]
    by_index=dict(zip(ids,frames))
    assert len(by_index)==len(frames), 'Duplicate source frame IDs'
    calibration=json.loads((ROOT/'pose_refined/result.json').read_text())['after']['camera_params']
    focal,cx,cy,radial=calibration;fx,fy,ox,oy=frames[0]['k']
    yy,xx=np.mgrid[:360,:640];x=(xx-ox)/fx;y=(yy-oy)/fy;factor=1+radial*(x*x+y*y)
    mapx=(focal*x*factor+cx).astype(np.float32);mapy=(focal*y*factor+cy).astype(np.float32)
    cap=cv2.VideoCapture(str(ROOT.parent/'영상/IMG_6077.mov'))
    cap.set(cv2.CAP_PROP_POS_FRAMES,min(ids))
    output=[]
    for index in range(min(ids),max(ids)+1):
        ok,bgr=cap.read()
        if not ok:raise EOFError(f'Original RGB context frame {index}')
        if index in by_index:
            bgr=cv2.imread(str(source/'rgb'/by_index[index]['name']))
        else:
            bgr=cv2.remap(bgr,mapx,mapy,cv2.INTER_LINEAR)
        output.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(output),np.array(ids)-min(ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', type=float, default=50.)
    parser.add_argument('--end', type=float, default=65.)
    parser.add_argument('--input-size', type=int, default=518)
    parser.add_argument('--dense-context', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4); cv2.setNumThreads(4)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this pilot')
    source = ROOT/'rgb_adapter_refined'
    out = ROOT/'video_depth_pilot'; out.mkdir(exist_ok=True)
    manifest = json.loads((source/'inputs.json').read_text())
    valid = {f['name'] for f in json.loads((source/'adapter_result.json').read_text())['frames_detail']}
    frames = [f for f in manifest['frames'] if args.start <= f['time'] <= args.end and f['name'] in valid]
    manifest['frames'] = frames
    (out/'inputs.json').write_text(json.dumps(manifest, indent=2))
    for name in ['rgb', 'samples', 'sample_ids', 'segmentation_cache']:
        dest = out/name
        if not dest.exists(): dest.symlink_to(source/name, target_is_directory=True)
    rgbs = np.stack([cv2.cvtColor(cv2.imread(str(source/'rgb'/f['name'])), cv2.COLOR_BGR2RGB) for f in frames])
    selected_indices=np.arange(len(frames))
    if args.dense_context: rgbs,selected_indices=dense_context(frames,source)
    video_repo = ROOT/'external/video-depth-anything'
    sys.path[:0] = [str(ROOT/'external/video-depth-deps'), str(video_repo)]
    from video_depth_anything.video_depth import VideoDepthAnything
    from video_depth_anything.dinov2_layers.attention import Attention
    from video_depth_anything.motion_module.attention import CrossAttention
    # Check the replacement against the upstream evaluation formula before use.
    generator = torch.Generator().manual_seed(7)
    q, k, v = [torch.randn((3, 11, 16), generator=generator) for _ in range(3)]
    expected = ((q @ k.transpose(-1, -2))*.25).softmax(-1) @ v
    actual = F.scaled_dot_product_attention(q, k, v, scale=.25)
    error = float((expected-actual).abs().max())
    attention = Attention(dim=32, num_heads=4).eval()
    x = torch.randn((2,11,32), generator=generator)
    error = max(error, float((attention(x)-image_attention(attention,x)).abs().max()))
    attention = CrossAttention(query_dim=32, heads=4, dim_head=8).eval()
    q,k,v = [torch.randn((8,11,8), generator=generator) for _ in range(3)]
    error = max(error, float((attention._attention(q,k,v)-temporal_attention(attention,q,k,v)).abs().max()))
    if error > 1e-5: raise RuntimeError(f'SDPA attention equivalence failed: {error}')
    Attention.forward = image_attention
    CrossAttention._attention = temporal_attention
    configs = dict(encoder='vits', features=64, out_channels=[48,96,192,384])
    weights = ROOT/'models/metric_video_depth_anything_vits.pth'
    dest = out/('video_dense_predictions' if args.dense_context else 'video_predictions'); dest.mkdir(exist_ok=True)
    model = VideoDepthAnything(**configs, metric=True)
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    model.cuda().eval(); torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    depths, _ = model.infer_video_depth(rgbs, target_fps=5, input_size=args.input_size, device='cuda', fp32=False)
    torch.cuda.synchronize(); video_seconds = time.monotonic()-start
    peak = torch.cuda.max_memory_allocated()
    for frame, depth in zip(frames, depths[selected_indices]):
        if not np.isfinite(depth).all() or not (depth > 0).all():
            raise RuntimeError(f'Invalid video prediction: {frame["name"]}')
        np.save(dest/f'{Path(frame["name"]).stem}.npy', depth.astype(np.float32))
    del model, depths; torch.cuda.empty_cache()
    # Identical RGB and network input size; the older baseline used 518.
    sys.path.insert(0, str(ROOT/'external/depth-anything-v2/metric_depth'))
    from depth_anything_v2.dpt import DepthAnythingV2
    single_weights = ROOT/'models/depth_anything_v2_metric_hypersim_vits.pth'
    model = DepthAnythingV2(**configs, max_depth=20)
    model.load_state_dict(torch.load(single_weights, map_location='cpu', weights_only=True), strict=True)
    model.cuda().eval(); start = time.monotonic()
    dest = out/'single_predictions'; dest.mkdir(exist_ok=True)
    with torch.inference_mode():
        for frame, rgb in zip(frames, rgbs[selected_indices]):
            depth = model.infer_image(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), args.input_size)
            if not np.isfinite(depth).all() or not (depth > 0).all(): raise RuntimeError('Invalid single depth')
            np.save(dest/f'{Path(frame["name"]).stem}.npy', depth.astype(np.float32))
    torch.cuda.synchronize()
    report = dict(frames=len(frames), start=frames[0]['time'], end=frames[-1]['time'],
        input_size=args.input_size, output_size=[640,360], context_frames=len(rgbs),
        dense_original_rgb_context=args.dense_context, device=torch.cuda.get_device_name(),
        video_seconds=video_seconds, single_seconds=time.monotonic()-start,
        video_peak_allocated_bytes=peak, sdpa_float32_max_error=error,
        upstream_commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=video_repo, text=True).strip(),
        video_checkpoint_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        single_checkpoint_sha256=hashlib.sha256(single_weights.read_bytes()).hexdigest(),
        video_model='Metric Video Depth Anything Small', single_model='DA-V2 Metric Hypersim Small',
        source='https://github.com/DepthAnything/Video-Depth-Anything',
        depth_sensor=False, imu=False, metric_accuracy_validated=False,
        sampling_note='Original ~30 fps RGB context; output only the same registered frames. Selected input RGB stays byte-identical.' if args.dense_context else 'Same registered frames, chronologically ordered; irregular existing ~5 fps timestamps. target_fps is output metadata in upstream inference.')
    (out/('prediction_dense_result.json' if args.dense_context else 'prediction_result.json')).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__': main()
