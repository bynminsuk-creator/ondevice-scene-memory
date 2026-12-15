"""Adapt RGB-derived estimates to the final project's unmodified MMF1 reader.

Depth is predicted, not sensed. Scale is model-based and NOT independently
validated in meters. A single SfM component is used; components are never mixed.
"""
import argparse
import json
import struct
from pathlib import Path

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'rgb_adapter_pilot'
HEADER=struct.Struct('<4sIIIQd12d4dIIfI')
assert HEADER.size==176


def rotation_to_up(normal):
    a=np.asarray(normal,dtype=float);a/=np.linalg.norm(a)
    b=np.array([0.,0.,1.]);v=np.cross(a,b);c=float(a@b)
    if c<-0.999999:return np.diag([1.,-1.,-1.])
    skew=np.array([[0.,-v[2],v[1]],[v[2],0.,-v[0]],[-v[1],v[0],0.]])
    return np.eye(3)+skew+skew@skew/(1+c)


def estimate_floor(points,nominal_up):
    """Largest plane with a normal compatible with camera up; visual estimate."""
    rng=np.random.default_rng(0)
    if len(points)>6000:points=points[rng.choice(len(points),6000,replace=False)]
    best=None
    for _ in range(400):
        a,b,c=points[rng.choice(len(points),3,replace=False)]
        normal=np.cross(b-a,c-a);norm=np.linalg.norm(normal)
        if norm<1e-8:continue
        normal/=norm
        if normal@nominal_up<0:normal=-normal
        if normal@nominal_up<0.65:continue
        d=-float(normal@a)
        mask=np.abs(points@normal+d)<0.03
        count=int(mask.sum())
        if best is None or count>best[0]:best=(count,mask,normal,d)
    if best is None or best[0]<200:
        raise RuntimeError('No reliable visual floor estimate; refusing to label frame as level')
    inliers=points[best[1]];center=inliers.mean(axis=0)
    _,_,vt=np.linalg.svd(inliers-center,full_matrices=False)
    normal=vt[-1]
    if normal@nominal_up<0:normal=-normal
    d=-float(normal@center)
    return normal,d,dict(inlier_count=best[0],tested_points=len(points),
        inlier_fraction=best[0]/len(points),plane_residual_median_estimated_units=float(np.median(np.abs(inliers@normal+d))),
        source='Visual sparse RGB geometry; no IMU or measured gravity')


def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--reference',type=Path,help='Keep an existing run world scale, coordinate frame and shared-view corrections')
    parser.add_argument('--reuse-world-only',action='store_true',help='Reuse only reference world coordinates; refit all frame depth scales')
    args=parser.parse_args()
    OUT=args.out.resolve()
    manifest=json.loads((OUT/'inputs.json').read_text())
    records=[]
    for frame in manifest['frames']:
        stem=Path(frame['name']).stem
        predicted=np.load(OUT/'predicted_depth'/f'{stem}.npy')
        samples=np.load(OUT/'samples'/f'{stem}.npy')
        uv=np.rint(samples[:,:2]).astype(int)
        inside=(uv[:,0]>=0)&(uv[:,0]<frame['width'])&(uv[:,1]>=0)&(uv[:,1]<frame['height'])
        samples=samples[inside];uv=uv[inside]
        pd=predicted[uv[:,1],uv[:,0]]
        valid=np.isfinite(pd)&(pd>.2)&(pd<15)&(samples[:,2]>.1)
        samples=samples[valid];pd=pd[valid]
        # Separate fit and held-out sparse tracks. Neither is physical ground truth.
        held=((uv[valid,0]+3*uv[valid,1])%5)==0
        if (~held).sum()<30:raise RuntimeError(f'Insufficient scale constraints: {frame["name"]}')
        log_scale=np.log(pd/samples[:,2])
        records.append((frame,predicted,samples,pd,held,float(np.median(log_scale[~held]))))
    shared_corrections={}
    if args.reference:
        base=json.loads((args.reference/'adapter_result.json').read_text())
        base_inputs=json.loads((args.reference/'inputs.json').read_text())
        first=base_inputs['frames'][0]
        first_output=base['frames_detail'][0]
        world_scale=base['world_scale_from_sfm']
        matrix=np.array(first_output['camera_to_world'])
        leveling=matrix[:,:3]@np.array(first['camera_to_world_rotation']).T
        reference=np.zeros(3)
        shift=matrix[:,3]-leveling@(np.array(first['center_sfm'])*world_scale)
        floor_stats=dict(base['leveling'],reused_from=str(args.reference))
        if not args.reuse_world_only:
            shared_corrections={f['name']:f['correction'] for f in base['frames_detail']}
    else:
        world_scale=float(np.exp(np.median([r[5] for r in records])))
        floor_points=np.concatenate([r[2][:,3:6] for r in records])*world_scale
        nominal_up=np.mean([-np.array(r[0]['camera_to_world_rotation'])[:,1] for r in records],axis=0)
        nominal_up/=np.linalg.norm(nominal_up)
        normal,d,floor_stats=estimate_floor(floor_points,nominal_up)
        leveling=rotation_to_up(normal)
        reference=np.array(records[0][0]['center_sfm'])*world_scale
        shift=np.array([0.,0.,d+normal@reference])
    ledger=[]
    (OUT/'depth_estimated_mm').mkdir(exist_ok=True)
    (OUT/'depth_aligned').mkdir(exist_ok=True)
    with (OUT/'iphone_rgb.mmf').open('wb') as stream:
        for seq,(frame,predicted,samples,pd,held,log_scale) in enumerate(records):
            correction=float(np.exp(np.log(world_scale)-log_scale))
            correction=shared_corrections.get(frame['name'],correction)
            if not .5<=correction<=2:
                raise RuntimeError(f'Unstable depth scale ({correction}) in {frame["name"]}')
            corrected=predicted*correction
            np.save(OUT/'depth_aligned'/f'{Path(frame["name"]).stem}.npy',corrected.astype(np.float32))
            valid=np.isfinite(corrected)&(corrected>.2)&(corrected<10)
            depth=np.zeros(corrected.shape,dtype='<u2')
            depth[valid]=np.rint(corrected[valid]*1000).astype('<u2')
            rgb=cv2.cvtColor(cv2.imread(str(OUT/'rgb'/frame['name'])),cv2.COLOR_BGR2RGB)
            if rgb.shape[:2]!=depth.shape:raise ValueError('RGB/depth dimensions differ')
            r=leveling@np.array(frame['camera_to_world_rotation'])
            p=leveling@(np.array(frame['center_sfm'])*world_scale-reference)+shift
            pose=np.column_stack([r,p]).reshape(-1)
            # GRAVITY means z-up in this protocol; source also supports visual leveling.
            stream.write(HEADER.pack(b'MMF1',176,64,1,seq,frame['time'],*pose,*frame['k'],
                                     frame['width'],frame['height'],1000.,0))
            stream.write(np.ascontiguousarray(rgb).tobytes())
            stream.write(depth.tobytes())
            cv2.imwrite(str(OUT/'depth_estimated_mm'/f'{Path(frame["name"]).stem}.png'),depth)
            residual=np.abs(pd[held]*correction/(samples[held,2]*world_scale)-1)
            ledger.append(dict(name=frame['name'],time=frame['time'],correction=correction,
                scale_fit_samples=int((~held).sum()),held_out_samples=int(held.sum()),
                held_out_sparse_depth_median_relative_residual=float(np.median(residual)) if len(residual) else None,
                valid_depth_fraction=float(valid.mean()),camera_to_world=np.column_stack([r,p]).tolist(),
                k=frame['k']))
    report=dict(frames=len(ledger),protocol='MMF1 176-byte header + RGB u8 + predicted depth u16',
        source_commit=manifest['native_commit'],depth_sensor=False,imu=False,
        pose_source=manifest['source_component']+'; RGB-only estimated camera poses',
        depth_source='DA-V2 Metric Hypersim Small, RGB prediction',
        scale_source='Model-based global scale + per-frame sparse RGB alignment; not measured distances',
        world_scale_from_sfm=world_scale,metric_accuracy_validated=False,
        leveling=floor_stats,reference_run=str(args.reference) if args.reference else None,
        shared_view_depth_corrections_retained=len(shared_corrections),frames_detail=ledger)
    (OUT/'adapter_result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='frames_detail'},indent=2),flush=True)


if __name__=='__main__':main()
