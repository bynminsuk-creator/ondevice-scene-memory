"""Occlusion- and edge-aware depth consistency using registered RGB poses.

Only mutually consistent visible observations are combined. Invalid/unseen
pixels and strong depth/color boundaries are not filled across frames.
"""
import argparse
import json
import struct
from pathlib import Path

import cv2
import numpy as np

HEADER=struct.Struct('<4sIIIQd12d4dIIfI')


def protected_edges(depth,rgb):
    dx=np.zeros_like(depth);dy=np.zeros_like(depth)
    dx[:,1:]=np.abs(depth[:,1:]-depth[:,:-1])
    dy[1:]=np.abs(depth[1:]-depth[:-1])
    cx=np.zeros_like(depth);cy=np.zeros_like(depth)
    image=rgb.astype(np.float32)
    cx[:,1:]=np.max(np.abs(image[:,1:]-image[:,:-1]),axis=2)
    cy[1:]=np.max(np.abs(image[1:]-image[:-1]),axis=2)
    edge=(np.maximum(dx,dy)>np.maximum(.025*depth,.025))|(np.maximum(cx,cy)>40)
    return cv2.dilate(edge.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)


def warp_neighbor(target_depth,neighbor_depth,target_rgb,neighbor_rgb,target_k,neighbor_k,
                  target_c2w,neighbor_c2w):
    h,w=target_depth.shape
    yy,xx=np.mgrid[:h,:w].astype(np.float32)
    fx,fy,cx,cy=target_k
    ray=np.stack([(xx-cx)/fx,(yy-cy)/fy,np.ones_like(xx)],axis=-1)
    pi=ray*target_depth[...,None]
    ti=np.asarray(target_c2w,dtype=np.float32);tj=np.asarray(neighbor_c2w,dtype=np.float32)
    rotation=tj[:,:3].T@ti[:,:3]
    translation=tj[:,:3].T@(ti[:,3]-tj[:,3])
    pj=pi@rotation.T+translation
    fxj,fyj,cxj,cyj=neighbor_k
    zj=np.maximum(pj[:,:,2],1e-6)
    u=(fxj*pj[:,:,0]/zj+cxj).astype(np.float32)
    v=(fyj*pj[:,:,1]/zj+cyj).astype(np.float32)
    dn=cv2.remap(neighbor_depth,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    color=cv2.remap(neighbor_rgb.astype(np.float32),u,v,cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    edge=protected_edges(neighbor_depth,neighbor_rgb)
    edge_at=cv2.remap(edge.astype(np.uint8),u,v,cv2.INTER_NEAREST,
                     borderMode=cv2.BORDER_CONSTANT,borderValue=1).astype(bool)
    pobs=np.stack([(u-cxj)/fxj*dn,(v-cyj)/fyj*dn,dn],axis=-1)
    back=(pobs-translation)@rotation
    zb=np.maximum(back[:,:,2],1e-6)
    ru=fx*back[:,:,0]/zb+cx;rv=fy*back[:,:,1]/zb+cy
    reprojection=np.hypot(ru-xx,rv-yy)
    valid=(np.isfinite(target_depth)&(target_depth>.2)&(target_depth<10)
           &(u>=1)&(u<w-2)&(v>=1)&(v<h-2)&(pj[:,:,2]>.2)
           &np.isfinite(dn)&(dn>.2)&(dn<10)&(back[:,:,2]>.2)
           &(np.abs(dn-pj[:,:,2])<.10*zj)&(reprojection<2.0)
           &(np.mean(np.abs(color-target_rgb.astype(np.float32)),axis=2)<25)&~edge_at)
    return back[:,:,2].astype(np.float32),valid


def fuse_frame(index,depths,rgbs,frames,neighbors):
    target=depths[index]
    estimates=[target]
    support=np.zeros(target.shape,dtype=np.uint8)
    for j in neighbors:
        depth,valid=warp_neighbor(target,depths[j],rgbs[index],rgbs[j],
            frames[index]['k'],frames[j]['k'],frames[index]['camera_to_world'],frames[j]['camera_to_world'])
        estimates.append(np.where(valid,depth,np.nan))
        support+=valid
    protect=protected_edges(target,rgbs[index])
    use=(support>=2)&~protect&np.isfinite(target)&(target>.2)&(target<10)
    median=np.nanmedian(np.stack(estimates),axis=0)
    filtered=np.where(use,median,target).astype(np.float32)
    changed=use&(np.abs(filtered-target)>1e-4)
    return filtered,dict(neighbor_count=len(neighbors),two_neighbor_support_fraction=float(use.mean()),
        changed_fraction=float(changed.mean()),protected_edge_fraction=float(protect.mean()),
        median_absolute_change_estimated_units=float(np.median(np.abs(filtered[changed]-target[changed]))) if changed.any() else 0.)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();out=args.out.resolve()
    result=json.loads((out/'adapter_result.json').read_text())
    frames=result['frames_detail']
    depths=[np.load(out/'depth_aligned'/f'{Path(f["name"]).stem}.npy') for f in frames]
    rgbs=[cv2.imread(str(out/'rgb'/f['name'])) for f in frames]
    dest=out/'depth_temporal';dest.mkdir(exist_ok=True)
    pngs=out/'depth_temporal_mm';pngs.mkdir(exist_ok=True)
    summaries=[]
    cv2.setNumThreads(4)
    with (out/'iphone_rgb.mmf').open('rb') as original,(out/'iphone_rgb_temporal.mmf').open('wb') as stream:
        for i,frame in enumerate(frames):
            neighbors=[j for j in range(max(0,i-2),min(len(frames),i+3))
                       if j!=i and abs(frames[j]['time']-frame['time'])<.65]
            filtered,stats=fuse_frame(i,depths,rgbs,frames,neighbors)
            stem=Path(frame['name']).stem
            np.save(dest/f'{stem}.npy',filtered)
            valid=np.isfinite(filtered)&(filtered>.2)&(filtered<10)
            encoded=np.zeros(filtered.shape,dtype='<u2')
            encoded[valid]=np.rint(filtered[valid]*1000).astype('<u2')
            cv2.imwrite(str(pngs/f'{stem}.png'),encoded)
            header=original.read(176)
            values=HEADER.unpack(header)
            if values[0]!=b'MMF1' or values[4]!=i or abs(values[5]-frame['time'])>1e-6:
                raise ValueError('Source stream does not match frame manifest')
            w,h=values[-4:-2]
            rgb_bytes=original.read(w*h*3);old_depth=original.read(w*h*2)
            if len(rgb_bytes)!=w*h*3 or len(old_depth)!=w*h*2:raise EOFError('Truncated source stream')
            if encoded.shape!=(h,w):raise ValueError('Filtered depth dimension differs')
            stream.write(header);stream.write(rgb_bytes);stream.write(encoded.tobytes())
            summaries.append(dict(name=frame['name'],**stats))
            print(i,frame['name'],stats,flush=True)
        if original.read(1):raise ValueError('Unexpected trailing source frames')
    report=dict(method='Pose reprojection + RGB, depth, round-trip and boundary gates; robust median of agreeing neighboring views',
        target_and_neighbors='Target plus up to two earlier and two later registered frames within 0.65 s',
        minimum_agreeing_neighbors=2,round_trip_max_px=2.,relative_depth_gate=.10,
        color_mean_absolute_gate=25,invalid_pixels_filled=False,estimated_metric_scale=True,
        mean_changed_fraction=float(np.mean([s['changed_fraction'] for s in summaries])),frames=summaries,
        note='A consistency filter, not measured depth or independent accuracy validation')
    (out/'temporal_result.json').write_text(json.dumps(report,indent=2))
    print('COMPLETE',report['mean_changed_fraction'],flush=True)


if __name__=='__main__':main()
