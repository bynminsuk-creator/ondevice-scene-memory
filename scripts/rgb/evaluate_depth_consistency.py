"""Compare depth agreement along identical RGB feature tracks (not depth GT)."""
import json
from pathlib import Path

import numpy as np
import pycolmap as p

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'rgb_adapter_5fps'
model=p.Reconstruction(OUT/'undistorted/sparse')
frames=json.loads((OUT/'adapter_result.json').read_text())
poses={f['name']:f for f in frames['frames_detail']}
world_scale=frames['world_scale_from_sfm']
tracks={};relative={'raw':[],'temporal':[]}
for image in model.images.values():
    frame=poses[image.name]
    stem=Path(image.name).stem
    raw=np.load(OUT/'depth_aligned'/f'{stem}.npy')
    filtered=np.load(OUT/'depth_temporal'/f'{stem}.npy')
    tf=image.cam_from_world();camera=np.array(frame['camera_to_world'])
    fx,fy,cx,cy=frame['k']
    for obs in image.points2D:
        if not obs.has_point3D() or obs.point3D_id%11:continue
        point=model.points3D[obs.point3D_id]
        if point.track.length()<3 or point.error>2:continue
        u,v=map(int,np.rint(obs.xy))
        if not (0<=u<raw.shape[1] and 0<=v<raw.shape[0]):continue
        z=float((tf.rotation.matrix()@point.xyz+tf.translation)[2])*world_scale
        a,b=float(raw[v,u]),float(filtered[v,u])
        if not (.2<z<10 and .2<a<10 and .2<b<10):continue
        ray=np.array([(obs.xy[0]-cx)/fx,(obs.xy[1]-cy)/fy,1.])
        pa=camera[:,:3]@(ray*a)+camera[:,3]
        pb=camera[:,:3]@(ray*b)+camera[:,3]
        tracks.setdefault(int(obs.point3D_id),[]).append((pa,pb,z))
        relative['raw'].append(abs(a/z-1));relative['temporal'].append(abs(b/z-1))
scatter={'raw':[],'temporal':[]};normalized={'raw':[],'temporal':[]}
used=0
for observations in tracks.values():
    if len(observations)<3:continue
    used+=1
    scale=np.median([x[2] for x in observations])
    for i,key in enumerate(['raw','temporal']):
        points=np.array([o[i] for o in observations])
        center=np.median(points,axis=0)
        value=float(np.median(np.linalg.norm(points-center,axis=1)))
        scatter[key].append(value);normalized[key].append(value/scale)
report=dict(tracks_with_at_least_3_selected_views=used,
    compared_observations=len(relative['raw']),point_sampling='Deterministic point ID modulo 11; shared observations for both methods',
    interpretation='Agreement with estimated RGB SfM geometry and repeated RGB feature tracks; not independent surface or physical metric accuracy.',
    variants={})
for key in ['raw','temporal']:
    report['variants'][key]=dict(
        median_relative_depth_residual_to_sfm=float(np.median(relative[key])),
        p90_relative_depth_residual_to_sfm=float(np.percentile(relative[key],90)),
        median_track_3d_scatter_estimated_units=float(np.median(scatter[key])),
        p90_track_3d_scatter_estimated_units=float(np.percentile(scatter[key],90)),
        median_normalized_track_scatter=float(np.median(normalized[key])))
a=report['variants']['raw'];b=report['variants']['temporal']
report['relative_change_in_median_track_scatter']=b['median_track_3d_scatter_estimated_units']/a['median_track_3d_scatter_estimated_units']-1
(OUT/'depth_consistency_comparison.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
