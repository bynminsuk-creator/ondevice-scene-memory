"""Calibrate an observed desk patch to independent RGB corner tracks.

The existing 100-frame map and all camera poses remain fixed. Four RGB outer
edge intersections are triangulated freely, without a rectangular, horizontal
or common-height constraint. A single similarity moves the existing observed
point patch; no planar tabletop or legs are generated.
"""
import csv
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import pycolmap
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from single_desk import detect_quad,triangulate,project,polygon_mask

ROOT=Path(__file__).resolve().parents[3];BASE=ROOT/'rgb_adapter_5fps';SOURCE=ROOT/'local_desk_fill';OUT=ROOT/'local_desk_alignment'


def fit_similarity(source,observations,frames,K):
    pivot=source.mean(0)
    def transformed(parameters):
        return np.exp(parameters[6])*(source-pivot)@Rotation.from_rotvec(parameters[:3]).as_matrix().T+pivot+parameters[3:6]
    fitted=least_squares(lambda parameters:(project(transformed(parameters),frames,K)-observations).ravel(),
                         np.zeros(7),loss='huber',f_scale=2.,max_nfev=800)
    scale=float(np.exp(fitted.x[6]));rotation=Rotation.from_rotvec(fitted.x[:3]).as_matrix()
    translation=pivot+fitted.x[3:6]-scale*rotation@pivot
    return scale,rotation,translation


def edges(image,prediction):
    # Closing the white mask joins the two touching desks in this scene.
    # Keep the real seam; every candidate still has to fit visible RGB edges.
    white=((image.min(2)>185)&(np.ptp(image.astype(np.int16),axis=2)<45)).astype(np.uint8)
    contours,_=cv2.findContours(white,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    choices=[]
    for contour in contours:
        if cv2.contourArea(contour)<3000:continue
        found=detect_quad(image,prediction,[contour])
        if found is not None:choices.append(found)
    choices.sort(key=lambda item:-item[1]['tracking_iou'])
    if not choices:return None
    if len(choices)>1 and choices[0][1]['tracking_iou']-choices[1][1]['tracking_iou']<.08:return None
    return choices[0]


def measure(points,observations,frames,K,indices):
    prediction=project(points,[frames[i] for i in indices],K)
    errors=np.linalg.norm(prediction-np.array([observations[i]['corners'] for i in indices]),axis=2)
    return dict(median_px=float(np.median(errors)),p95_px=float(np.percentile(errors,95)),
                maximum_frame_median_px=float(np.max(np.median(errors,axis=1)))),prediction,errors


def predict_from_features(previous,current,quad):
    # Virtual intersections of rounded tabletop edges are poor optical-flow
    # features. Track actual RGB texture around the selected tabletop instead.
    mask=polygon_mask(quad,previous.shape)
    mask=cv2.dilate(mask,np.ones((25,25),np.uint8))
    points=cv2.goodFeaturesToTrack(previous,250,.01,6,mask=mask)
    if points is None or len(points)<12:return quad.copy(),0
    followed,status,_=cv2.calcOpticalFlowPyrLK(previous,current,points,None,winSize=(31,31),maxLevel=4)
    back,back_status,_=cv2.calcOpticalFlowPyrLK(current,previous,followed,None,winSize=(31,31),maxLevel=4)
    valid=(status[:,0]>0)&(back_status[:,0]>0)&(np.linalg.norm(back[:,0]-points[:,0],axis=1)<1.)
    if valid.sum()<12:return quad.copy(),0
    affine,inliers=cv2.estimateAffine2D(points[valid,0],followed[valid,0],method=cv2.RANSAC,ransacReprojThreshold=2.)
    count=0 if inliers is None else int(inliers.sum())
    if affine is None or count<12 or count/valid.sum()<.6:return quad.copy(),0
    return np.column_stack((quad,np.ones(4)))@affine.T,count


def main():
    OUT.mkdir(exist_ok=True);cv2.setNumThreads(4)
    model=pycolmap.Reconstruction(ROOT/'pose_full5fps/registered_model');f,cx,cy,radial=model.cameras[1].params
    K=np.array([[f,0,cx],[0,f,cy],[0,0,1.]])
    base_inputs=json.loads((BASE/'inputs.json').read_text())['frames'];base=json.loads((BASE/'adapter_result.json').read_text())
    original={f['name']:f for f in base['frames_detail']};first=base_inputs[0];tf=np.array(original[first['name']]['camera_to_world'])
    level=tf[:,:3]@np.array(first['camera_to_world_rotation']).T;scale=base['world_scale_from_sfm']
    shift=tf[:,3]-level@(np.array(first['center_sfm'])*scale)
    by_name={im.name:im for im in model.images.values() if im.has_pose}
    def pose(im):return np.column_stack((level@im.cam_from_world().rotation.matrix().T,level@(im.projection_center()*scale)+shift))
    anchor_error=max(np.max(abs(pose(by_name[name])-np.array(frame['camera_to_world']))) for name,frame in original.items())
    if anchor_error>1e-8:raise ValueError('Existing camera anchor changed')
    times={r['name']:float(r['timestamp_seconds']) for r in csv.DictReader((ROOT/'pose_full5fps/timestamps.csv').open())}
    frames=[dict(name=name,time=times[name],camera_to_world=pose(im).tolist(),image_path=str(ROOT/'pose_full5fps/images'/name))
            for name,im in by_name.items() if 26<=times[name]<=31.5]
    extras=OUT/'extra_poses.json'
    if extras.exists():
        for row in json.loads(extras.read_text())['frames']:
            tf=np.column_stack((level@np.array(row['rotation_camera_to_sfm']),level@(np.array(row['center_sfm'])*scale)+shift))
            frames.append(dict(name=row['name'],time=row['time'],camera_to_world=tf.tolist(),image_path=row['image_path']))
    frames.sort(key=lambda frame:frame['time']);names=[frame['name'] for frame in frames]
    images=[cv2.undistort(cv2.imread(frame['image_path']),K,np.array([radial,0,0,0,0]),None,K) for frame in frames]
    gray=[cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) for image in images]
    seed=names.index('frame_0059.jpg');search=np.array(json.loads((OUT/'seed_quad.json').read_text()))
    found=edges(images[seed],search)
    if found is None:raise ValueError('No unambiguous RGB seed edges')
    observations={seed:dict(corners=found[0],**found[1])};stops=[]
    for direction in (-1,1):
        previous=seed
        for i in range(seed+direction,-1 if direction<0 else len(frames),direction):
            predicted,tracked=predict_from_features(gray[previous],gray[i],observations[previous]['corners'])
            found=edges(images[i],predicted)
            if found is None or tracked<12:
                debug=images[i].copy();cv2.polylines(debug,[np.rint(predicted).astype(int)],True,(20,220,20),3)
                cv2.imwrite(str(OUT/f'stopped_{names[i]}'),cv2.resize(debug,(1280,720)))
                stops.append(dict(frame=names[i],tracked_features=tracked,contour_found=found is not None,reason='RGB edge detection or identity tracking failed'));break
            observations[i]=dict(corners=found[0],tracked_features=tracked,**found[1]);previous=i
    selected=sorted(observations)
    # Assign whole-frame holdouts before the 3D fit; seed is always a fit frame.
    held=[i for ordinal,i in enumerate(selected) if ordinal%3==1 and i!=seed]
    train=[i for i in selected if i not in held]
    partial=dict(tracked_views=len(selected),fit_views=len(train),held_out_views=len(held),tracking_stops=stops)
    if len(train)<8 or len(held)<4:
        (OUT/'alignment_result.json').write_text(json.dumps(dict(partial,status='insufficient_RGB_views',accepted=False),indent=2))
        raise ValueError(f'Need more independent RGB views: {partial}')
    corners=np.array([observations[i]['corners'] for i in train]);initial=triangulate(corners,[frames[i] for i in train],K)
    fit=least_squares(lambda x:(project(x.reshape(4,3),[frames[i] for i in train],K)-corners).ravel(),initial.ravel(),loss='huber',f_scale=2.,max_nfev=300)
    reference=fit.x.reshape(4,3)
    patch=np.load(SOURCE/'added_points.npz');points=patch['xyz'];colors=patch['rgb']
    white=(colors.min(1)>170)&(np.ptp(colors.astype(float),axis=1)<50);surface=points[white];center=np.median(surface,axis=0)
    _,_,vectors=np.linalg.svd(surface-center,full_matrices=False);normal=vectors[-1]
    seed_pose=np.array(frames[seed]['camera_to_world']);rays=np.column_stack(((observations[seed]['corners'][:,0]-cx)/f,(observations[seed]['corners'][:,1]-cy)/f,np.ones(4)))@seed_pose[:,:3].T
    distance=((center-seed_pose[:,3])@normal)/(rays@normal)
    source_corners=seed_pose[:,3]+rays*distance[:,None]
    # With small parallax, the unconstrained corners have highly unequal depth
    # uncertainty. Fitting their Euclidean positions can worsen RGB alignment.
    # Fit the patch's similarity directly in observed image space instead.
    factor,rotation,translation=fit_similarity(source_corners,corners,[frames[i] for i in train],K)
    corrected=points@(factor*rotation).T+translation;corrected_corners=source_corners@(factor*rotation).T+translation
    before,_,_=measure(source_corners,observations,frames,K,held)
    after,_,_=measure(corrected_corners,observations,frames,K,held)
    fit_error,_,_=measure(corrected_corners,observations,frames,K,train)
    free_error,_,_=measure(reference,observations,frames,K,held)
    centers=np.array([frames[i]['camera_to_world'] for i in selected])[:,:,3]
    rays_to_corner=reference[None]-centers[:,None];rays_to_corner/=np.linalg.norm(rays_to_corner,axis=2,keepdims=True)
    parallax=np.max(np.degrees(np.arccos(np.clip(np.einsum('ikc,jkc->ijk',rays_to_corner,rays_to_corner),-1,1))),axis=(0,1))
    positive=all(np.all(((reference-np.array(frames[i]['camera_to_world'])[:,3])@np.array(frames[i]['camera_to_world'])[:,:3])[:,2]>.01) for i in selected)
    movement=np.linalg.norm(corrected-points,axis=1)
    accepted=bool(.85<=factor<=1.15 and positive and parallax.min()>2 and after['median_px']<=4 and after['p95_px']<=10 and after['median_px']<before['median_px']*.65 and np.percentile(movement,95)<.35)
    _,_,v=np.linalg.svd(corrected[white]-np.median(corrected[white],axis=0),full_matrices=False);new_tilt=float(np.degrees(np.arccos(abs(v[-1,2]))))
    record=dict(**partial,status='passed_RGB_alignment' if accepted else 'failed_RGB_alignment',accepted=accepted,
        scale_factor=factor,rotation=rotation.tolist(),translation=translation.tolist(),baseline_camera_max_delta=float(anchor_error),
        source_anchor_corners=source_corners.tolist(),RGB_triangulated_corners=reference.tolist(),corrected_anchor_corners=corrected_corners.tolist(),
        train_reprojection=fit_error,held_out_before=before,held_out_after=after,free_triangulation_holdout=free_error,
        corner_parallax_degrees=parallax.tolist(),all_corners_positive=positive,
        movement_median=float(np.median(movement)),movement_p95=float(np.percentile(movement,95)),
        original_white_height=float(np.median(surface[:,2])),corrected_white_height=float(np.median(corrected[white,2])),
        corrected_white_tilt_degrees=new_tilt,point_count=len(points),same_points_and_colors=True,
        no_common_height_or_horizontal_prior=True,no_surface_generated=True,metric_accuracy_validated=False,
        transform_fit='Similarity fitted directly to training RGB reprojections; free triangulation is diagnostic only',
        acceptance=dict(min_fit_views=8,min_held_out_views=4,min_corner_parallax_degrees=2,max_median_px=4,max_p95_px=10,
                        scale_range=[.85,1.15],max_movement_p95=.35,required_median_error_ratio=.65),
        camera_k=K.tolist(),camera_poses=[frames[i] for i in selected],frames=[])
    (OUT/'overlays').mkdir(exist_ok=True)
    for i in selected:
        predicted=project(corrected_corners,[frames[i]],K)[0];old=project(source_corners,[frames[i]],K)[0];observed=observations[i]['corners']
        image=images[i].copy()
        for quad,color in [(old,(20,80,255)),(observed,(20,220,20)),(predicted,(255,40,220))]:cv2.polylines(image,[np.rint(quad).astype(int)],True,color,3)
        error=np.linalg.norm(predicted-observed,axis=1);cv2.putText(image,f'{frames[i]["time"]:.3f}s '+('HELD OUT' if i in held else 'FIT')+f' {np.median(error):.2f}px',(30,50),0,1.,(0,220,255),2)
        cv2.imwrite(str(OUT/'overlays'/names[i]),cv2.resize(image,(1280,720)))
        record['frames'].append(dict(name=names[i],time=frames[i]['time'],held_out=i in held,observed_corners=observed.tolist(),
            corrected_projected_corners=predicted.tolist(),errors_px=error.tolist()))
    (OUT/'alignment_result.json').write_text(json.dumps(record,indent=2))
    if accepted:np.savez_compressed(OUT/'corrected_points.npz',xyz=corrected,rgb=colors)
    elif (OUT/'corrected_points.npz').exists():(OUT/'corrected_points.npz').unlink()
    print(json.dumps({k:v for k,v in record.items() if k not in ['frames','camera_poses']},indent=2),flush=True)


if __name__=='__main__':main()
