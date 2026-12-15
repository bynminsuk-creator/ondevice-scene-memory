"""Record full RGB trajectory continuity and plot the estimated top view."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'rgb_adapter_full5fps'
OUT.mkdir(exist_ok=True)
result=json.loads((ROOT/'pose_full5fps/pose_result.json').read_text())
adapter=json.loads((OUT/'adapter_result.json').read_text())
frames=adapter['frames_detail']
poses=np.array([f['camera_to_world'] for f in frames])
times=np.array([f['time'] for f in frames])
centers=poses[:,:,3]
dt=np.diff(times)
distance=np.linalg.norm(np.diff(centers,axis=0),axis=1)
speed=distance/dt
relative_rotation=poses[1:,:,:3].transpose(0,2,1)@poses[:-1,:,:3]
angle=np.degrees(np.arccos(np.clip((np.trace(relative_rotation,axis1=1,axis2=2)-1)/2,-1,1)))
steps=[dict(a=frames[i]['name'],b=frames[i+1]['name'],
    start=times[i],end=times[i+1],dt=dt[i],distance_estimated_units=distance[i],
    speed_estimated_units_per_second=speed[i],rotation_degrees=angle[i]) for i in range(len(dt))]
reference_names={f['name'] for f in json.loads((ROOT/'pose5fps/selected_frames.json').read_text())['frames']}
accepted_names={f['name'] for f in frames}
stats={}
for label,rows in [('all',result['frames']),('previous_20s',[f for f in result['frames'] if f['name'] in reference_names]),
    ('accepted_inputs',[f for f in result['frames'] if f['name'] in accepted_names]),
    ('new_0_20s',[f for f in result['frames'] if f['time']<20]),
    ('added_20_60s',[f for f in result['frames'] if 20<=f['time']<60])]:
    stats[label]=dict(frames=len(rows),median_frame_reprojection_error_px=float(np.median([
        f['median_reprojection_error_px'] for f in rows])) if rows else None,
        median_matched_points=float(np.median([f['matched_3d_points'] for f in rows])) if rows else None)
report=dict(registration=stats,maximum_gap_seconds=float(dt.max()),
    median_speed_estimated_units_per_second=float(np.median(speed)),
    p99_speed_estimated_units_per_second=float(np.percentile(speed,99)),
    largest_translation_steps=sorted(steps,key=lambda x:x['distance_estimated_units'],reverse=True)[:15],
    fastest_rotation_steps=sorted(steps,key=lambda x:x['rotation_degrees']/x['dt'],reverse=True)[:10],
    reference_center_delta_max=result['reference_center_delta_max'],
    reference_rotation_delta_max=result['reference_rotation_delta_max'],
    missing_views=result['missing'],
    note='Continuity and RGB reprojection diagnostics only; no ground-truth trajectory or measured scale')
(OUT/'trajectory_check.json').write_text(json.dumps(report,indent=2))
fig,axes=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
segments=np.stack([centers[:-1,:2],centers[1:,:2]],axis=1)
line=LineCollection(segments,cmap='viridis',linewidths=2);line.set_array(times[:-1])
axes[0].add_collection(line);axes[0].autoscale();axes[0].set_aspect('equal')
axes[0].set(xlabel='Estimated x units',ylabel='Estimated y units',title='RGB camera path (top view)')
fig.colorbar(line,ax=axes[0],label='Video time (s)')
axes[1].plot((times[1:]+times[:-1])/2,speed,linewidth=1)
axes[1].set(xlabel='Video time (s)',ylabel='Estimated units / s',title='Adjacent registered camera movement')
axes[1].grid(alpha=.2)
fig.savefig(OUT/'trajectory.png',dpi=160)
print(json.dumps({k:v for k,v in report.items() if k not in ('missing_views','fastest_rotation_steps','largest_translation_steps')},indent=2))
