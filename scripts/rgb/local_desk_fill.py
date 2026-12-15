"""One observed desk patch, added without changing the selected baseline.

Uses existing RGB segmentation, RGB tracking and agreeing depth observations.
No rectangular 3D replacements, plane snapping or invented legs are used.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import time

import cv2
import lz4.block
import numpy as np
from scipy.spatial import cKDTree

from export_stream import HEADER
from native_cloud import read_cloud_arrays,native_shift
from temporal_depth import warp_neighbor

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'local_desk_fill';BASE=ROOT/'rgb_adapter_5fps'


def cached_masks(image):
    h,w=image.shape[:2];key=0xcbf29ce484222325
    for v in struct.pack('<IIf',w,h,.35)+cv2.cvtColor(image,cv2.COLOR_BGR2RGB).tobytes()[::5]:
        key=((key^v)*0x100000001b3)&0xffffffffffffffff
    path=ROOT/f'rgb_adapter_full5fps/segmentation_cache/{key:016x}.seg'
    data=lz4.block.decompress(path.read_bytes());count=struct.unpack_from('<I',data)[0];offset=4;masks=[]
    for index in range(count):
        cls,score,x1,y1,x2,y2=struct.unpack_from('<If4i',data,offset);offset+=24
        n=(x2-x1)*(y2-y1);part=np.frombuffer(data,dtype=np.uint8,count=n,offset=offset).reshape(y2-y1,x2-x1);offset+=n
        mask=np.zeros((h,w),np.uint8);mask[y1:y2,x1:x2]=part
        masks.append(dict(index=index,score=score,box=[x1,y1,x2,y2],mask=mask))
    return masks


def predict_mask(previous,current,mask):
    gray=lambda im:cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    features=cv2.goodFeaturesToTrack(gray(previous),maxCorners=300,qualityLevel=.005,minDistance=4,
                                   mask=cv2.erode(mask,np.ones((3,3),np.uint8))*255)
    if features is None:return None,0
    next,status,_=cv2.calcOpticalFlowPyrLK(gray(previous),gray(current),features,None,winSize=(31,31),maxLevel=4)
    back,back_status,_=cv2.calcOpticalFlowPyrLK(gray(current),gray(previous),next,None,winSize=(31,31),maxLevel=4)
    good=(status[:,0]>0)&(back_status[:,0]>0)&(np.linalg.norm(back[:,0]-features[:,0],axis=1)<1.)
    if good.sum()<8:return None,int(good.sum())
    matrix,inliers=cv2.estimateAffinePartial2D(features[good,0],next[good,0],method=cv2.RANSAC,ransacReprojThreshold=2.)
    if matrix is None or inliers.sum()<8:return None,0
    return cv2.warpAffine(mask,matrix,(mask.shape[1],mask.shape[0]),flags=cv2.INTER_NEAREST),int(inliers.sum())


def choose_mask(prediction,candidates):
    choices=[];expected=prediction>0
    for candidate in candidates:
        mask=candidate['mask']>0
        if not .4<mask.sum()/max(expected.sum(),1)<2.5:continue
        overlap=float((mask&expected).sum()/max((mask|expected).sum(),1))
        choices.append((overlap,candidate))
    choices.sort(key=lambda p:-p[0])
    if not choices or choices[0][0]<.3:return None,'insufficient_RGB_overlap'
    if len(choices)>1 and choices[0][0]-choices[1][0]<.08:return None,'ambiguous_RGB_instance'
    return choices[0],None


def prepare():
    cv2.setNumThreads(4)
    adapter=json.loads((OUT/'adapter_result.json').read_text());frames=adapter['frames_detail']
    images=[cv2.imread(str(OUT/'rgb'/f['name'])) for f in frames]
    candidates=[cached_masks(im) for im in images]
    seed=next(i for i,f in enumerate(frames) if f['name']=='frame_0059.jpg')
    # Visually reviewed source segmentation: the full near-left desk, not its chair.
    target=candidates[seed][14]
    selected={seed:dict(mask=target['mask'],detection=target['index'],iou=1.,tracked_features=None)};stops=[]
    for direction in (-1,1):
        previous=seed
        for i in range(seed+direction,-1 if direction<0 else len(frames),direction):
            prediction,features=predict_mask(images[previous],images[i],selected[previous]['mask'])
            if prediction is None:stops.append(dict(frame=frames[i]['name'],reason='insufficient_RGB_track'));break
            choice,reason=choose_mask(prediction,candidates[i])
            if choice is None:stops.append(dict(frame=frames[i]['name'],reason=reason));break
            overlap,candidate=choice;selected[i]=dict(mask=candidate['mask'],detection=candidate['index'],iou=overlap,tracked_features=features);previous=i
    indices=sorted(selected)
    if len(indices)<3:raise ValueError(f'Only {len(indices)} unambiguous desk views')
    depths=[np.load(OUT/f'depth_aligned/{Path(f["name"]).stem}.npy') for f in frames]
    masks=[selected[i]['mask'] if i in selected else np.zeros((360,640),np.uint8) for i in range(len(frames))]
    records=[];(OUT/'depth_temporal').mkdir(exist_ok=True);(OUT/'depth_temporal_mm').mkdir(exist_ok=True);(OUT/'masks').mkdir(exist_ok=True)
    source_stream=(OUT/'iphone_rgb.mmf').open('rb');encoded_frames={}
    for i,f in enumerate(frames):
        header=source_stream.read(176);rgb=source_stream.read(640*360*3);source_stream.read(640*360*2);encoded_frames[i]=(header,rgb)
    source_stream.close()
    with (OUT/'iphone_rgb_temporal.mmf').open('wb') as stream:
        for seq,i in enumerate(indices):
            frame=frames[i];target=depths[i];support=np.zeros(target.shape,np.uint8);values=[target]
            neighbors=[j for j in indices if j!=i and abs(frames[j]['time']-frame['time'])<1.6]
            for j in neighbors:
                source=np.where(masks[j]>0,depths[j],0).astype(np.float32)
                estimate,valid=warp_neighbor(target,source,images[i],images[j],frame['k'],frames[j]['k'],frame['camera_to_world'],frames[j]['camera_to_world'])
                valid&=np.abs(estimate-target)<(.025+.03*target)
                support+=valid;values.append(np.where(valid,estimate,np.nan))
            valid=(support>=2)&(cv2.erode(masks[i],np.ones((3,3),np.uint8))>0)&(target>.2)&(target<4.)
            depth=np.where(valid,np.nanmedian(np.stack(values),axis=0),0).astype(np.float32)
            stem=Path(frame['name']).stem;np.save(OUT/f'depth_temporal/{stem}.npy',depth)
            encoded=np.rint(depth*1000).astype('<u2');cv2.imwrite(str(OUT/f'depth_temporal_mm/{stem}.png'),encoded);cv2.imwrite(str(OUT/f'masks/{stem}.png'),masks[i]*255)
            header,rgb=encoded_frames[i];fields=list(HEADER.unpack(header));fields[4]=seq;stream.write(HEADER.pack(*fields));stream.write(rgb);stream.write(encoded.tobytes())
            overlay=images[i].copy();mask=masks[i]>0;overlay[mask]=np.rint(overlay[mask]*.6+np.array([0,255,255])*.4).astype(np.uint8)
            cv2.imwrite(str(OUT/f'masks/{stem}.jpg'),overlay)
            records.append(dict(name=frame['name'],time=frame['time'],detection=selected[i]['detection'],RGB_tracking_iou=selected[i]['iou'],
                RGB_tracked_features=selected[i]['tracked_features'],mask_pixels=int(mask.sum()),two_neighbor_supported_pixels=int(valid.sum()),
                neighbors=[frames[j]['name'] for j in neighbors]))
    # The mapper sees only accepted frames; all RGB and pose records stay anchored.
    original=dict(adapter);(OUT/'adapter_all_frames.json').write_text(json.dumps(original,indent=2))
    adapter['frames_detail']=[frames[i] for i in indices];adapter['frames']=len(indices)
    (OUT/'adapter_result.json').write_text(json.dumps(adapter,indent=2))
    inputs=json.loads((OUT/'inputs.json').read_text());by_name={f['name']:f for f in inputs['frames']};inputs['frames']=[by_name[frames[i]['name']] for i in indices]
    (OUT/'inputs_all_frames.json').write_text((OUT/'inputs.json').read_text());(OUT/'inputs.json').write_text(json.dumps(inputs,indent=2))
    cache=OUT/'segmentation_cache'
    if not cache.exists():cache.symlink_to(ROOT/'rgb_adapter_full5fps/segmentation_cache',target_is_directory=True)
    report=dict(seed='frame_0059.jpg',seed_detection=14,accepted_views=len(indices),frames=records,tracking_stops=stops,
        scope='One observed near-left desk only; foreground chair and other desks excluded by RGB segmentation.',
        no_hole_filling=True,no_primitive_replacement=True,minimum_other_views=2,metric_accuracy_validated=False)
    (OUT/'patch_selection.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)


def append_points(base_xyz,candidate,colors,min_separation=.06,voxel=.015):
    distance,_=cKDTree(base_xyz).query(candidate,workers=4)
    good=distance>min_separation;candidate,colors=candidate[good],colors[good]
    cells=np.floor(candidate/voxel).astype(np.int32);_,indices=np.unique(cells,axis=0,return_index=True)
    return candidate[indices],colors[indices],dict(candidate_points=len(distance),near_existing_points_skipped=int((~good).sum()),
        new_voxel_points=len(indices),minimum_baseline_separation=min_separation)


def merge():
    base=BASE/'memory_temporal';dest=OUT/'memory_patched'
    ba=json.loads((BASE/'adapter_result.json').read_text());pa=json.loads((OUT/'adapter_result.json').read_text())
    base_xyz,base_rgb=read_cloud_arrays(base)
    fused=np.load(OUT/'fused_patch.npz');new_xyz,new_rgb=fused['xyz'].copy(),fused['rgb']
    bs,_=native_shift(base,ba);new_xyz+=bs
    new_xyz,new_rgb,stats=append_points(base_xyz,new_xyz,new_rgb)
    if len(new_xyz)<100:raise ValueError('Too little additional supported geometry to publish a fill')
    shutil.copytree(base,dest,dirs_exist_ok=True)
    view=json.loads((base/'view.json').read_text());sub=view['scene_points']['submap'];old_rows=json.loads(json.dumps(sub['list']))
    index=max(row[0] for row in old_rows)+1
    if np.max(abs(new_xyz*1000))>32767:raise ValueError('Patch exceeds native coordinate range')
    points=np.rint(new_xyz*1000).astype('<i2');path=dest/sub['dir']/f'c{index}.bin'
    path.write_bytes(struct.pack('<I',len(points))+points.tobytes()+np.ascontiguousarray(new_rgb).tobytes())
    sub['list'].append([index,1,len(points),1,0,0,0,1,0,0,0,1,0,0,0]);sub['n']+=len(points);sub['chunks']=len(sub['list'])
    run=int(time.time()*1e6);sub['run']=run;view['scene_points']['run']=run
    (dest/'view.json').write_text(json.dumps(view,separators=(',',':')))
    for row in old_rows:
        name=Path(sub['dir'])/f'c{row[0]}.bin'
        if (base/name).read_bytes()!=(dest/name).read_bytes():raise ValueError('Existing baseline geometry was changed')
    for name in ['poses_map.txt','poses_est.txt']:
        assert (base/name).read_bytes()==(dest/name).read_bytes()
    np.savez_compressed(OUT/'added_points.npz',xyz=new_xyz-bs,rgb=new_rgb)
    report=dict(status='local_desk_patch_comparison',baseline_points=len(base_xyz),added_points=len(new_xyz),total_points=sub['n'],
        baseline_chunks_unchanged=True,baseline_camera_poses_unchanged=True,baseline_objects_unchanged=view['objects']==json.loads((base/'view.json').read_text())['objects'],
        baseline_not_reprocessed=True,geometry_only_addition=True,base_origin_shift=bs.tolist(),
        patch_fusion=json.loads((OUT/'patch_fusion.json').read_text()),
        selection=json.loads((OUT/'patch_selection.json').read_text()),**stats,
        original_default_viewer='http://127.0.0.1:8096',comparison_viewer='http://127.0.0.1:8113',metric_accuracy_validated=False)
    (OUT/'result.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='selection'},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','merge']);args=parser.parse_args()
    prepare() if args.stage=='prepare' else merge()
