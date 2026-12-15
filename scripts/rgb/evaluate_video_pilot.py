"""Calibrate and compare RGB-only depths with identical cameras and held-out IDs.

Sparse residuals are conditional on estimated SfM geometry, not ground truth.
One global scale is also tested because per-frame scaling can add flicker.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from export_stream import HEADER
from native_cloud import read_cloud_arrays, native_shift

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'video_depth_pilot'
VARIANTS = ['single', 'video', 'video_global']
if (OUT/'prediction_dense_result.json').exists(): VARIANTS.append('video_dense')


def summary(values):
    values = np.asarray(values)
    return dict(n=len(values), median=float(np.median(values)), p90=float(np.percentile(values,90))) if len(values) else dict(n=0)


def scale_samples(prediction, samples, ids, world_scale):
    uv = np.rint(samples[:,:2]).astype(int)
    inside = (uv[:,0]>=0)&(uv[:,0]<prediction.shape[1])&(uv[:,1]>=0)&(uv[:,1]<prediction.shape[0])
    uv, samples, ids = uv[inside], samples[inside], ids[inside]
    pred = prediction[uv[:,1],uv[:,0]]
    target = samples[:,2]*world_scale
    good = np.isfinite(pred)&(pred>.05)&(target>.1)
    uv,samples,ids,pred,target = [v[good] for v in [uv,samples,ids,pred,target]]
    train = ids%5 != 0
    if train.sum()<20: raise ValueError('Insufficient scale fit samples')
    log_scale = float(np.median(np.log(target[train]/pred[train])))
    return uv,samples,ids,pred,target,train,log_scale


def prepare():
    reference = json.loads((ROOT/'rgb_adapter_refined/adapter_result.json').read_text())
    manifest = json.loads((OUT/'inputs.json').read_text())
    by_name = {f['name']:f for f in reference['frames_detail']}
    frames = [by_name[f['name']] for f in manifest['frames']]
    pools = {}
    for model in ['single','video']+(['video_dense'] if 'video_dense' in VARIANTS else []):
        pools[model] = []
        for frame in frames:
            stem=Path(frame['name']).stem
            prediction=np.load(OUT/f'{model}_predictions/{stem}.npy')
            samples=np.load(OUT/f'samples/{stem}.npy')
            ids=np.load(OUT/f'sample_ids/{stem}.npy')
            pools[model].append(scale_samples(prediction,samples,ids,reference['world_scale_from_sfm']))
    report = dict(prediction=json.loads((OUT/'prediction_result.json').read_text()), variants={},
        validation='Held-out SfM landmark IDs (ID modulo 5 == 0), excluded from depth scale fitting across all frames. Camera estimates used all RGB tracks, so this is conditional consistency, not independent ground-truth accuracy.',
        scale_units='Inherited estimated SfM world scale; not measured meters',
        identical_camera_poses=True, synthetic_hole_filling=False)
    if 'video_dense' in VARIANTS:
        report['dense_prediction']=json.loads((OUT/'prediction_dense_result.json').read_text())
    # Also compute single_global as a numeric diagnostic, without another map.
    for variant in [*VARIANTS,'single_global']:
        model = 'video_dense' if variant=='video_dense' else variant.split('_')[0]
        global_log_scale = float(np.median([s[-1] for s in pools[model]]))
        global_fit = variant.endswith('_global')
        residuals=[]; points=defaultdict(list); details=[]
        folder = OUT/variant; folder.mkdir(exist_ok=True)
        for name in ['rgb','samples','sample_ids','segmentation_cache']:
            if not (folder/name).exists(): (folder/name).symlink_to(OUT/name, target_is_directory=True)
        (folder/'depth_aligned').mkdir(exist_ok=True)
        (folder/'depth_estimated_mm').mkdir(exist_ok=True)
        (folder/'inputs.json').write_text(json.dumps(manifest,indent=2))
        with (folder/'iphone_rgb.mmf').open('wb') as stream:
            for seq,(frame,sample) in enumerate(zip(frames,pools[model])):
                uv,samples,ids,pred,target,train,log_scale=sample
                correction=float(np.exp(global_log_scale if global_fit else log_scale))
                depth=np.load(OUT/f'{model}_predictions/{Path(frame["name"]).stem}.npy')*correction
                depth=depth.astype(np.float32)
                valid=np.isfinite(depth)&(depth>.2)&(depth<10)
                encoded=np.zeros(depth.shape,dtype='<u2');encoded[valid]=np.rint(depth[valid]*1000).astype('<u2')
                rgb=cv2.cvtColor(cv2.imread(str(OUT/'rgb'/frame['name'])),cv2.COLOR_BGR2RGB)
                pose=np.array(frame['camera_to_world'])
                stream.write(HEADER.pack(b'MMF1',176,64,1,seq,frame['time'],*pose.reshape(-1),*frame['k'],640,360,1000.,0))
                stream.write(rgb.tobytes());stream.write(encoded.tobytes())
                stem=Path(frame['name']).stem
                np.save(folder/f'depth_aligned/{stem}.npy',depth)
                cv2.imwrite(str(folder/f'depth_estimated_mm/{stem}.png'),encoded)
                held=~train
                residual=np.abs(pred[held]*correction/target[held]-1)
                residuals.extend(residual.tolist())
                fx,fy,cx,cy=frame['k']
                # Reconstruct held-out landmark observations, then compare how
                # tightly each repeatedly observed RGB track clusters in 3D.
                ray=np.column_stack(((samples[held,0]-cx)/fx,(samples[held,1]-cy)/fy,np.ones(held.sum())))
                xyz=(ray*(pred[held]*correction)[:,None])@pose[:,:3].T+pose[:,3]
                for pid,p in zip(ids[held],xyz): points[int(pid)].append((frame['time'],p))
                details.append(dict(frame,correction=correction,valid_depth_fraction=float(valid.mean()),
                                    held_out_sparse_depth=summary(residual)))
        scatter=[]; scatter_long=[]
        for observations in points.values():
            if len(observations)<3: continue
            xyz=np.array([p for _,p in observations]);dist=np.linalg.norm(xyz-np.median(xyz,axis=0),axis=1)
            scatter.append(float(np.median(dist)))
            if observations[-1][0]-observations[0][0]>=3: scatter_long.append(float(np.median(dist)))
        adapter=dict(reference,frames=len(frames),frames_detail=details,
                     depth_source=report['prediction'][f'{model.split("_")[0]}_model'],
                     scale_source='One shared robust scale for whole pilot' if global_fit else 'Robust per-frame sparse RGB scale alignment',
                     shared_view_depth_corrections_retained=0,reference_run=str(ROOT/'rgb_adapter_refined'))
        (folder/'adapter_result.json').write_text(json.dumps(adapter,indent=2))
        report['variants'][variant]=dict(held_out_sparse_relative_error=summary(residuals),
            held_out_track_scatter_estimated_units=summary(scatter),
            held_out_track_scatter_span_ge_3s=summary(scatter_long),
            scale_min=min(f['correction'] for f in details),scale_max=max(f['correction'] for f in details),
            mean_valid_depth_fraction=float(np.mean([f['valid_depth_fraction'] for f in details])),
            temporal_difference_not_measured_at_fixed_pixels=True)
    (OUT/'depth_comparison.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


def plane_width(points):
    if len(points)<100: return None
    rng=np.random.default_rng(13)
    sample=points[rng.choice(len(points),min(6000,len(points)),replace=False)]
    # Find dominant plane, then measure ALL selected points against it. No
    # inlier-only thickness score that would conceal duplicated layers.
    best=None
    for _ in range(150):
        a,b,c=sample[rng.choice(len(sample),3,replace=False)]
        n=np.cross(b-a,c-a);norm=np.linalg.norm(n)
        if norm<1e-8: continue
        n/=norm;d=np.abs((sample-a)@n);good=d<.03
        if best is None or good.sum()>best[0]: best=(good.sum(),good)
    selected=sample[best[1]];center=selected.mean(0)
    _,_,v=np.linalg.svd(selected-center,full_matrices=False);n=v[-1]
    residual=(points-center)@n
    return dict(central_90_width=float(np.percentile(residual,95)-np.percentile(residual,5)),
                plane_normal=n.tolist(),plane_center=center.tolist())


def maps():
    regions=[
        dict(name='wall_55s',frame='frame_0110.jpg',polygon=[[135,35],[555,35],[555,205],[135,205]],color='white'),
        dict(name='desk_50s',frame='full5_f001500.jpg',polygon=[[380,210],[610,210],[610,260],[380,260]],color='white'),
        dict(name='desk_65s',frame='frame_0129.jpg',polygon=[[310,210],[430,220],[418,270],[300,255]],color='white'),
        dict(name='board_80s',frame='frame_0160.jpg',polygon=[[245,30],[610,30],[610,185],[245,185]],color='green')]
    report=dict(regions=regions,variants={},
        interpretation='Identical manual source-image regions, colors and depth windows. All layers within a common 0.75-unit window of the baseline are included without z-buffering. Thickness is shape consistency, not metric accuracy. Support must be checked alongside thickness; missing surfaces are not improvements.')
    source=ROOT/'rgb_adapter_refined'
    for variant in VARIANTS:
        folder=OUT/variant
        adapter=json.loads((folder/'adapter_result.json').read_text())
        xyz,rgb=read_cloud_arrays(folder/'memory_raw');shift,pose_error=native_shift(folder/'memory_raw',adapter);xyz-=shift
        result=dict(points=len(xyz),native_camera_shift_residual=pose_error,regions=[])
        frames={f['name']:f for f in adapter['frames_detail']}
        for region in regions:
            frame=frames[region['frame']];pose=np.array(frame['camera_to_world']);camera=(xyz-pose[:,3])@pose[:,:3]
            z=camera[:,2];fx,fy,cx,cy=frame['k'];u=fx*camera[:,0]/np.maximum(z,1e-6)+cx;v=fy*camera[:,1]/np.maximum(z,1e-6)+cy
            mask=np.zeros((360,640),np.uint8);cv2.fillPoly(mask,[np.array(region['polygon'],np.int32)],1)
            inside=(z>.2)&(u>=0)&(u<639)&(v>=0)&(v<359);ix=np.flatnonzero(inside)
            uv=np.rint(np.column_stack((u[ix],v[ix]))).astype(int);color=rgb[ix].astype(float)
            white=(color.min(1)>170)&(np.ptp(color,axis=1)<50)
            green=(color[:,1]>color[:,0]*1.15)&(color[:,1]>color[:,2]*1.05)&(color[:,1]>35)
            select=(mask[uv[:,1],uv[:,0]]>0)&(green if region['color']=='green' else white)
            prior=np.load(OUT/f'single/depth_aligned/{Path(frame["name"]).stem}.npy')[uv[:,1],uv[:,0]]
            select &= np.abs(z[ix]-prior)<.75
            chosen=ix[select];occupied=np.unique((uv[select,1]//4)*160+uv[select,0]//4)
            yy,xx=np.where(mask>0);denom=len(np.unique((yy//4)*160+xx//4))
            row=dict(name=region['name'],points=len(chosen),image_cell_support=float(len(occupied)/denom),
                     plane=plane_width(xyz[chosen]))
            result['regions'].append(row)
            image=cv2.imread(str(source/'rgb'/frame['name']));cv2.polylines(image,[np.array(region['polygon'])],True,(0,255,255),2)
            cv2.imwrite(str(OUT/f'roi_{region["name"]}.jpg'),image)
        report['variants'][variant]=result
    (OUT/'map_comparison.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','maps'])
    args=parser.parse_args();prepare() if args.stage=='prepare' else maps()
