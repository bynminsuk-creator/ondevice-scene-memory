"""Exclude unsupported RGB registrations before any dense geometry is fused.

The raw registration result is kept for audit. No missing pose is interpolated.
Excluded prepared inputs are moved to a separate folder, not silently retained
in the stream. This also catches a low-error registration supported by only a
handful of repeated features, which can otherwise jump across the room.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=ROOT/'rgb_adapter_full5fps')
args=parser.parse_args()
OUT=args.out
manifest=json.loads((OUT/'inputs.json').read_text())
if manifest.get('quality_filter') and (OUT/'input_quality.json').exists():
    print((OUT/'input_quality.json').read_text())
    raise SystemExit(0)
registered=json.loads((ROOT/'pose_full5fps/pose_result.json').read_text())
details={f['name']:f for f in registered['frames']}
pilot={f['name'] for f in json.loads((ROOT/'rgb_adapter_5fps/inputs.json').read_text())['frames']}
frames=manifest['frames']
rejected=[]
accepted=[]
for i,f in enumerate(frames):
    reasons=[]
    d=details[f['name']]
    if d['matched_3d_points']<50:
        reasons.append('fewer than 50 surviving triangulated RGB feature observations')
    if f['sparse_samples']<50:
        reasons.append('fewer than 50 reliable RGB-depth scale constraints')
    if 0<i<len(frames)-1:
        prev=np.array(frames[i-1]['center_sfm']);current=np.array(f['center_sfm'])
        following=np.array(frames[i+1]['center_sfm'])
        if (frames[i+1]['time']-frames[i-1]['time']<.7
            and np.linalg.norm(current-prev)>1.5 and np.linalg.norm(current-following)>1.5
            and np.linalg.norm(following-prev)<.8):
            reasons.append('isolated position jump relative to both RGB neighbors')
    if reasons:
        if f['name'] in pilot:
            raise ValueError(f'Existing controlled pilot view failed quality checks: {f["name"]}')
        rejected.append(dict(name=f['name'],time=f['time'],reasons=reasons,
            matched_3d_points=d['matched_3d_points'],sparse_samples=f['sparse_samples']))
        for folder,filename in [('rgb',f['name']),('samples',Path(f['name']).stem+'.npy')]:
            dest=OUT/'rejected_inputs'/folder
            dest.mkdir(parents=True,exist_ok=True)
            shutil.move(str(OUT/folder/filename),dest/filename)
    else:
        accepted.append(f)
manifest['frames']=accepted
manifest['quality_filter']='filter_full_inputs.py; rejected views listed in input_quality.json'
(OUT/'inputs.json').write_text(json.dumps(manifest,indent=2))
report=dict(registered_frames=len(frames),accepted_frames=len(accepted),rejected=rejected,
    min_surviving_rgb_feature_observations=50,min_reliable_scale_constraints=50,
    pose_interpolation=False,isolated_jump_threshold_sfm_units=1.5,
    note='Quality rejection only, not ground-truth trajectory validation')
(OUT/'input_quality.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
