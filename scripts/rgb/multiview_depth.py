"""GPU reprojection across distinct RGB viewpoints, including revisits.

Conservative output fuses agreeing observations and carves surfaces contradicted
by two other views. Supported output additionally requires two witnesses and
some camera translation. Neither output fills an unseen or invalid pixel.
"""
import argparse
import json
import struct
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HEADER=struct.Struct('<4sIIIQd12d4dIIfI')


def reproject(target, neighbors, target_rgb, neighbor_rgb, neighbor_edges,
              target_k, neighbor_k, target_pose, neighbor_pose):
    """Return source depth in target camera, agreeing masks and free-space votes."""
    device=target.device;h,w=target.shape
    yy,xx=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
    fx,fy,cx,cy=target_k
    ray=torch.stack(((xx-cx)/fx,(yy-cy)/fy,torch.ones_like(xx)),dim=-1)
    point=ray*target[...,None]
    rotation=neighbor_pose[:,:3,:3].transpose(1,2)@target_pose[:3,:3]
    translation=torch.einsum('bij,bj->bi',neighbor_pose[:,:3,:3].transpose(1,2),target_pose[:3,3]-neighbor_pose[:,:3,3])
    pj=torch.einsum('bij,hwj->bhwi',rotation,point)+translation[:,None,None,:]
    z=pj[...,2].clamp_min(1e-6)
    u=neighbor_k[:,0,None,None]*pj[...,0]/z+neighbor_k[:,2,None,None]
    v=neighbor_k[:,1,None,None]*pj[...,1]/z+neighbor_k[:,3,None,None]
    grid=torch.stack((2*u/(w-1)-1,2*v/(h-1)-1),dim=-1)
    dn=F.grid_sample(neighbors[:,None],grid,align_corners=True)[:,0]
    color=F.grid_sample(neighbor_rgb.float(),grid,align_corners=True)
    edges=F.grid_sample(neighbor_edges[:,None].float(),grid,mode='nearest',align_corners=True)[:,0]>.5
    pobs=torch.stack(((u-neighbor_k[:,2,None,None])/neighbor_k[:,0,None,None]*dn,
        (v-neighbor_k[:,3,None,None])/neighbor_k[:,1,None,None]*dn,dn),dim=-1)
    back=torch.einsum('bji,bhwj->bhwi',rotation,pobs-translation[:,None,None,:])
    bz=back[...,2].clamp_min(1e-6)
    ru=fx*back[...,0]/bz+cx;rv=fy*back[...,1]/bz+cy
    color_ok=(color-target_rgb.float()[None]).abs().mean(1)<25
    observed=(torch.isfinite(target)[None]&(target[None]>.2)&(target[None]<10)
        &(u>=1)&(u<w-2)&(v>=1)&(v<h-2)&(pj[...,2]>.2)
        &torch.isfinite(dn)&(dn>.2)&(dn<10)&~edges&color_ok)
    tolerance=.025+.02*z
    agree=observed&((dn-z).abs()<tolerance)&(torch.hypot(ru-xx,rv-yy)<1.5)&(back[...,2]>.2)
    # A nearer observed object occludes the candidate and is not a contradiction.
    free=observed&(dn>z+tolerance)
    return back[...,2],agree,free


def pick_neighbors(out,frames):
    """Use actual shared RGB tracks, with temporal and baseline diversity."""
    from scipy.sparse import csr_matrix
    ids=[np.unique(np.load(out/'sample_ids'/f'{Path(f["name"]).stem}.npy')) for f in frames]
    # Compact landmark columns rather than allocate using arbitrary COLMAP IDs.
    unique=np.unique(np.concatenate(ids))
    rows=np.concatenate([np.full(len(x),i,dtype=np.int32) for i,x in enumerate(ids)])
    cols=np.concatenate([np.searchsorted(unique,x) for x in ids])
    matrix=csr_matrix((np.ones(len(rows),dtype=np.float32),(rows,cols)),shape=(len(frames),len(unique)))
    common=(matrix@matrix.T).toarray()
    sizes=np.array([len(x) for x in ids])
    score=common/np.maximum(np.sqrt(sizes[:,None]*sizes[None,:]),1)
    centers=np.array([f['camera_to_world'] for f in frames])[:,:,3]
    times=np.array([f['time'] for f in frames])
    neighbors=[]
    for i in range(len(frames)):
        baseline=np.linalg.norm(centers-centers[i],axis=1)
        candidates=np.argsort(-score[i])
        chosen=[]
        # Preserve some nearby observations and deliberately include separated visits.
        for distant,limit in [(False,4),(True,4)]:
            selected=[]
            for j in candidates:
                dt=abs(times[j]-times[i])
                if i==j or common[i,j]<40 or baseline[j]<.035:continue
                if distant and (dt<4 or baseline[j]<.10):continue
                if not distant and not (.3<=dt<=3):continue
                if any(abs(times[j]-times[k])<.35 for k in selected):continue
                selected.append(int(j))
                if len(selected)>=limit:break
            chosen.extend(selected)
        neighbors.append(chosen)
    return neighbors


def boundary_mask(depth,rgb):
    from temporal_depth import protected_edges
    return protected_edges(depth,rgb)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();out=args.out
    adapter=json.loads((out/'adapter_result.json').read_text());frames=adapter['frames_detail']
    torch.set_num_threads(4);cv2.setNumThreads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    neighbors=pick_neighbors(out,frames)
    arrays=[np.load(out/'depth_spatial'/f'{Path(f["name"]).stem}.npy') for f in frames]
    rgbs=[cv2.imread(str(out/'rgb'/f['name'])) for f in frames]
    edges=[boundary_mask(d,c) for d,c in zip(arrays,rgbs)]
    depths=torch.as_tensor(np.stack(arrays),device=device)
    colors=torch.as_tensor(np.stack(rgbs).transpose(0,3,1,2).copy(),device=device)
    edge_t=torch.as_tensor(np.stack(edges),device=device)
    poses=torch.tensor([f['camera_to_world'] for f in frames],dtype=torch.float32,device=device)
    ks=torch.tensor([f['k'] for f in frames],dtype=torch.float32,device=device)
    for variant in ('consistent','supported'):
        (out/f'depth_{variant}').mkdir(exist_ok=True)
        (out/f'depth_{variant}_mm').mkdir(exist_ok=True)
    summaries=[]
    streams={v:(out/f'iphone_rgb_{v}.mmf').open('wb') for v in ('consistent','supported')}
    with torch.inference_mode(),(out/'iphone_rgb.mmf').open('rb') as original:
        for i,f in enumerate(frames):
            target=depths[i];indices=neighbors[i]
            if indices:
                estimate,agree,free=reproject(target,depths[indices],colors[i],colors[indices],edge_t[indices],
                    ks[i],ks[indices],poses[i],poses[indices])
                baseline=torch.linalg.norm(poses[indices,:,3]-poses[i,:,3],dim=1)
                strong=baseline>.10
                support=agree.sum(0);translated=(agree&strong[:,None,None]).sum(0)
                contradictions=(free&strong[:,None,None]).sum(0)
                stack=torch.cat((target[None],torch.where(agree,estimate,torch.nan)))
                median=torch.nanmedian(stack,dim=0).values
                fusion=(support>=2)&(translated>=1)&~edge_t[i]
                fused=torch.where(fusion,median,target)
                valid=torch.isfinite(target)&(target>.2)&(target<10)
                conservative=torch.where(valid&(contradictions<2),fused,0)
                supported=torch.where(valid&(contradictions<2)&(support>=2)&(translated>=1),fused,0)
                stats=dict(neighbors=len(indices),nonlocal_neighbors=sum(abs(frames[j]['time']-f['time'])>=4 for j in indices),
                    fused_fraction=float(fusion.float().mean()),carved_fraction=float((contradictions>=2).float().mean()),
                    supported_fraction=float((supported>.2).float().mean()))
            else:
                conservative=target;supported=torch.zeros_like(target)
                stats=dict(neighbors=0,nonlocal_neighbors=0,fused_fraction=0.,carved_fraction=0.,supported_fraction=0.)
            header=original.read(176);values=HEADER.unpack(header)
            if values[0]!=b'MMF1' or values[4]!=i or abs(values[5]-f['time'])>1e-6:
                raise ValueError('Input stream and calibrated frame list differ')
            w,h=values[-4:-2];rgb_bytes=original.read(w*h*3);old_depth=original.read(w*h*2)
            if len(old_depth)!=w*h*2 or len(rgb_bytes)!=w*h*3:raise EOFError('Incomplete input frame')
            stem=Path(f['name']).stem
            for variant,tensor in [('consistent',conservative),('supported',supported)]:
                array=tensor.cpu().numpy().astype(np.float32)
                encoded=np.rint(np.clip(array,0,10)*1000).astype('<u2')
                np.save(out/f'depth_{variant}'/f'{stem}.npy',array)
                cv2.imwrite(str(out/f'depth_{variant}_mm'/f'{stem}.png'),encoded)
                streams[variant].write(header);streams[variant].write(rgb_bytes);streams[variant].write(encoded.tobytes())
            summaries.append(dict(name=f['name'],time=f['time'],neighbor_names=[frames[j]['name'] for j in indices],**stats))
            print(i,f['name'],stats,flush=True)
        if original.read(1):raise ValueError('Unexpected trailing input frames')
    for stream in streams.values():stream.close()
    report=dict(device=str(device),frames=summaries,
        mean_fused_fraction=float(np.mean([x['fused_fraction'] for x in summaries])),
        mean_carved_fraction=float(np.mean([x['carved_fraction'] for x in summaries])),
        mean_supported_fraction=float(np.mean([x['supported_fraction'] for x in summaries])),
        method='Shared-track view selection, occlusion-aware RGB/depth reprojection, median and free-space contradiction rejection',
        observations='Up to 4 temporally separated neighbors + 4 nonlocal views at least 4 seconds apart',
        gate='0.025 + 0.02 * source depth; 1.5 px round trip; RGB mean error < 25',
        invalid_filled=False,sensor_depth=False,imu=False,metric_accuracy_validated=False)
    (out/'multiview_result.json').write_text(json.dumps(report,indent=2))
    print('COMPLETE',json.dumps({k:v for k,v in report.items() if k!='frames'}),flush=True)


if __name__=='__main__':main()
