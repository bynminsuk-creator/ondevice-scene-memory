"""Calibrate RGB depth against triangulated RGB landmarks, preserving edges.

Landmark IDs divisible by five are withheld across *all* views. Fit a robust
inverse-depth affine correction, then an RGB-guided local log-depth residual.
Unobserved pixels remain invalid. No plane or missing object is fabricated.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def affine_fit(predicted, target):
    x=np.column_stack((target/predicted,target))
    weights=np.ones(len(x));coef=np.array([1.,0.])
    scale=np.median(target)
    prior=np.diag([.15,.15*scale])
    for _ in range(8):
        design=np.concatenate((x*np.sqrt(weights[:,None]),prior))
        rhs=np.concatenate((np.sqrt(weights),prior@np.array([1.,0.])))
        coef=np.linalg.lstsq(design,rhs,rcond=None)[0]
        residual=x@coef-1
        weights=np.minimum(1.,.025/np.maximum(np.abs(residual),1e-8))
    return coef


def calibrate(depth, rgb, uv, target, train):
    h,w=depth.shape
    inside=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    uv,target,train=uv[inside],target[inside],train[inside]
    predicted=depth[uv[:,1],uv[:,0]]
    usable=(predicted>.3)&(predicted<8)&(target>.3)&(target<6)
    usable&=np.abs(np.log(np.maximum(target,1e-5)/np.maximum(predicted,1e-5)))<.35
    valid_fit=usable&train
    if valid_fit.sum()<40:
        return depth.copy(),dict(fit_samples=int(valid_fit.sum()),applied=False),usable,uv,target,train
    a,b=affine_fit(predicted[valid_fit],target[valid_fit])
    # Limit extrapolation beyond the depths supported by actual RGB landmarks.
    denominator=a+b*depth
    ratio=np.clip(1/np.maximum(denominator,.1),.8,1.25)
    corrected=depth*ratio
    residual=np.log(target[valid_fit]/np.maximum(corrected[uv[valid_fit,1],uv[valid_fit,0]],1e-5))
    inlier=np.abs(residual)<.18
    positions=uv[valid_fit][inlier]
    value=np.zeros((h,w),np.float32);weight=np.zeros((h,w),np.float32)
    np.add.at(value,(positions[:,1],positions[:,0]),np.clip(residual[inlier],-.12,.12))
    np.add.at(weight,(positions[:,1],positions[:,0]),1.)
    # Normalize colliding observations before smoothing, so a textured corner
    # does not arbitrarily outweigh a larger, sparsely textured region.
    value/=np.maximum(weight,1);weight=(weight>0).astype(np.float32)
    numerator=cv2.ximgproc.fastGlobalSmootherFilter(rgb,value,800.,8.)
    support=cv2.ximgproc.fastGlobalSmootherFilter(rgb,weight,800.,8.)
    field=numerator/(support+.002)
    field=np.clip(field,-.12,.12)
    corrected*=np.exp(field)
    corrected=np.where(np.isfinite(depth)&(depth>.2),corrected,0).astype(np.float32)
    stats=dict(applied=True,fit_samples=int(valid_fit.sum()),local_inliers=int(inlier.sum()),
        inverse_affine=[float(a),float(b)],local_supported_fraction=float((support>.003).mean()),
        median_absolute_change=float(np.median(np.abs(corrected-depth))))
    return corrected,stats,usable,uv,target,train


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();out=args.out
    adapter=json.loads((out/'adapter_result.json').read_text())
    dest=out/'depth_spatial';dest.mkdir(exist_ok=True)
    rows=[];before=[];after=[]
    cv2.setNumThreads(4)
    for f in adapter['frames_detail']:
        stem=Path(f['name']).stem
        depth=np.load(out/'depth_aligned'/f'{stem}.npy')
        samples=np.load(out/'samples'/f'{stem}.npy')
        ids=np.load(out/'sample_ids'/f'{stem}.npy')
        uv=np.rint(samples[:,:2]).astype(int);target=samples[:,2]*adapter['world_scale_from_sfm']
        rgb=cv2.imread(str(out/'rgb'/f['name']))
        corrected,stats,usable,uv,z,train=calibrate(depth,rgb,uv,target,ids%5!=0)
        held=usable&~train
        if held.any():
            old=np.abs(depth[uv[held,1],uv[held,0]]/z[held]-1)
            new=np.abs(corrected[uv[held,1],uv[held,0]]/z[held]-1)
            before.extend(old.tolist());after.extend(new.tolist())
            stats.update(held_out_samples=int(held.sum()),held_out_before_median=float(np.median(old)),
                         held_out_after_median=float(np.median(new)))
        np.save(dest/f'{stem}.npy',corrected)
        rows.append(dict(name=f['name'],time=f['time'],**stats))
        print(f['name'],stats,flush=True)
    report=dict(method='Robust inverse-depth affine fit + RGB-guided local log residual',
        held_out='Landmark ID modulo 5 equals 0, withheld in every image',
        held_out_observations=len(before),before_median_relative=float(np.median(before)),
        after_median_relative=float(np.median(after)),before_p90_relative=float(np.percentile(before,90)),
        after_p90_relative=float(np.percentile(after,90)),frames=rows,
        note='Calibration against estimated RGB geometry; not measured depth or independent metric accuracy')
    (out/'spatial_result.json').write_text(json.dumps(report,indent=2))
    print('COMPLETE',json.dumps({k:v for k,v in report.items() if k!='frames'}),flush=True)


if __name__=='__main__':main()
