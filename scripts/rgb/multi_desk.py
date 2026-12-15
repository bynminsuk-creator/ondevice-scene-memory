"""Individually validated RGB tabletop models in one shared scene.

Each object keeps its own dimensions, pose and held-out observations. Repeated
tracks are confirmed by shared image detections or cross-reprojection. Locally
valid but globally conflicting surfaces are quarantined, never stacked into
the scene. No depth maps or common tabletop height are used for shape fitting.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pycolmap

from single_desk import detect_quad,order_quad,predict_quad,fit_rectangle,project

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'multi_desk'
ACCEPT=dict(min_fit_frames=8,min_held_out_frames=4,min_baseline_estimated_units=.3,
    min_corner_parallax_degrees=2,max_held_out_median_px=4,max_held_out_p95_px=10,
    max_frame_median_px=10,max_surface_tilt_degrees=20,
    minimum_side_estimated_units=.18,maximum_side_estimated_units=1.5,
    minimum_center_height_estimated_units=.35,maximum_center_height_estimated_units=1.5)


def quad_iou(a,b):
    area_a=abs(cv2.contourArea(np.asarray(a,np.float32)))
    area_b=abs(cv2.contourArea(np.asarray(b,np.float32)))
    intersection,_=cv2.intersectConvexConvex(np.asarray(a,np.float32),np.asarray(b,np.float32))
    return float(intersection/max(area_a+area_b-intersection,1e-8))


def associate(prediction,candidates):
    choices=[]
    expected_area=abs(cv2.contourArea(prediction.astype(np.float32)))
    for index,candidate in enumerate(candidates):
        quad=np.array(candidate['corners'])
        area=abs(cv2.contourArea(quad.astype(np.float32)))
        if not .35<area/max(expected_area,1)<2.5:continue
        if np.linalg.norm(quad.mean(0)-prediction.mean(0))>.4*np.linalg.norm(np.ptp(prediction,axis=0)):continue
        overlap=quad_iou(quad,prediction)
        if overlap>=.30:choices.append((overlap,index,quad))
    choices.sort(key=lambda x:-x[0])
    if not choices:return None,'no_unambiguous_RGB_match'
    if len(choices)>1 and choices[0][0]-choices[1][0]<.10:
        return None,'ambiguous_adjacent_tabletops'
    overlap,index,quad=choices[0]
    return (index,order_quad(quad,prediction),overlap),None


def fit_track(observations,frames,k):
    selected=sorted(observations)
    held=[i for ordinal,i in enumerate(selected) if ordinal%3==1]
    train=[i for i in selected if i not in held]
    basic=dict(tracked_views=len(selected),fit_views=len(train),held_out_views=len(held))
    if len(train)<ACCEPT['min_fit_frames'] or len(held)<ACCEPT['min_held_out_frames']:
        return dict(**basic,accepted=False,reasons=['insufficient_continuous_views'])
    poses=np.array([frames[i]['camera_to_world'] for i in selected])
    centers=poses[:,:,3]
    baseline=float(np.linalg.norm(centers[:,None]-centers[None],axis=2).max())
    if baseline<ACCEPT['min_baseline_estimated_units']:
        return dict(**basic,accepted=False,reasons=['insufficient_camera_baseline'],estimated_camera_baseline=baseline)
    corners=np.array([observations[i]['corners'] for i in train])
    rectangle,free,parameters=fit_rectangle(corners,[frames[i] for i in train],k)
    area_normal=np.cross(rectangle[1]-rectangle[0],rectangle[3]-rectangle[0])
    if (not np.isfinite(rectangle).all() or not np.isfinite(area_normal).all()
        or np.linalg.norm(area_normal)<1e-10 or not np.isfinite(parameters).all()):
        return dict(**basic,accepted=False,reasons=['degenerate_or_nonfinite_geometry'])
    projected=project(rectangle,[frames[i] for i in selected],k)
    per_frame=[]
    for index,pixels in zip(selected,projected):
        observation=observations[index]
        error=np.linalg.norm(pixels-np.array(observation['corners']),axis=1)
        per_frame.append(dict(frame_index=index,name=frames[index]['name'],time=frames[index]['time'],
            detection_id=observation['detection_id'],held_out=index in held,
            observed_corners=np.array(observation['corners']).tolist(),projected_corners=pixels.tolist(),
            corner_errors_px=error.tolist()))
    held_error=np.concatenate([f['corner_errors_px'] for f in per_frame if f['held_out']])
    fit_error=np.concatenate([f['corner_errors_px'] for f in per_frame if not f['held_out']])
    rays=rectangle[None]-centers[:,None];rays/=np.linalg.norm(rays,axis=2,keepdims=True)
    parallax=np.max(np.degrees(np.arccos(np.clip(np.einsum('ikc,jkc->ijk',rays,rays),-1,1))),axis=(0,1))
    positive=all(np.all(((rectangle-tf[:,3])@tf[:,:3])[:,2]>.01) for tf in poses)
    normal=area_normal/np.linalg.norm(area_normal)
    tilt=float(np.degrees(np.arccos(np.clip(abs(normal[2]),0,1))))
    dimensions=np.exp(parameters[6:8]);center=rectangle.mean(0)
    values=dict(held_out_median_px=float(np.median(held_error)),held_out_p95_px=float(np.percentile(held_error,95)),
        fit_median_px=float(np.median(fit_error)),max_frame_median_px=float(max(np.median(f['corner_errors_px']) for f in per_frame)),
        estimated_camera_baseline=baseline,corner_max_parallax_degrees=parallax.tolist(),
        all_corners_in_front_of_cameras=bool(positive),surface_tilt_degrees=tilt,
        dimensions_estimated_units=dimensions.tolist(),center=center.tolist(),rectangle_vertices=rectangle.tolist(),
        camera_poses=[dict(name=frames[i]['name'],time=frames[i]['time'],camera_to_world=frames[i]['camera_to_world']) for i in selected],
        frames=per_frame)
    reasons=[]
    if baseline<ACCEPT['min_baseline_estimated_units']:reasons.append('insufficient_camera_baseline')
    if parallax.min()<ACCEPT['min_corner_parallax_degrees']:reasons.append('insufficient_corner_parallax')
    if not positive:reasons.append('point_behind_camera')
    if values['held_out_median_px']>ACCEPT['max_held_out_median_px']:reasons.append('held_out_median_error')
    if values['held_out_p95_px']>ACCEPT['max_held_out_p95_px']:reasons.append('held_out_tail_error')
    if values['max_frame_median_px']>ACCEPT['max_frame_median_px']:reasons.append('inconsistent_frame_or_identity')
    if tilt>ACCEPT['max_surface_tilt_degrees']:reasons.append('not_a_horizontal_tabletop_candidate')
    if dimensions.min()<ACCEPT['minimum_side_estimated_units'] or dimensions.max()>ACCEPT['maximum_side_estimated_units']:
        reasons.append('outside_tabletop_size_range')
    if not ACCEPT['minimum_center_height_estimated_units']<center[2]<ACCEPT['maximum_center_height_estimated_units']:
        reasons.append('outside_tabletop_height_range')
    return dict(**basic,**values,accepted=not reasons,reasons=reasons)


def footprint_iou(a,b):
    return quad_iou(np.array(a)[:,:2],np.array(b)[:,:2])


def cross_reprojection(a,b,k):
    """One global corner permutation, evaluated only on withheld RGB corners."""
    av=np.array(a['rectangle_vertices']);bv=np.array(b['rectangle_vertices'])
    variants=[np.roll(index,n) for index in (np.arange(4),np.arange(4)[::-1]) for n in range(4)]
    permutation=min(variants,key=lambda index:float(np.sum((av[index]-bv)**2)))
    target=[f for f in b['frames'] if f['held_out']]
    lookup={f['name']:f for f in b['camera_poses']}
    predicted=project(av[permutation],[lookup[f['name']] for f in target],k)
    observed=np.array([f['observed_corners'] for f in target])
    error=np.linalg.norm(predicted-observed,axis=2).ravel()
    return dict(median_px=float(np.median(error)),p95_px=float(np.percentile(error,95)),
        passed=bool(np.median(error)<=4 and np.percentile(error,95)<=10))


def identity_relation(existing,candidate,k):
    nodes_a={(f['frame_index'],f['detection_id']) for f in existing['frames']}
    nodes_b={(f['frame_index'],f['detection_id']) for f in candidate['frames']}
    shared=len(nodes_a&nodes_b)
    overlap=footprint_iou(existing['rectangle_vertices'],candidate['rectangle_vertices'])
    if shared<2 and overlap<.35:return 'distinct',dict(shared_RGB_detections=shared,footprint_iou=overlap)
    forward=cross_reprojection(existing,candidate,k);backward=cross_reprojection(candidate,existing,k)
    evidence=dict(shared_RGB_detections=shared,footprint_iou=overlap,
        existing_to_candidate=forward,candidate_to_existing=backward)
    if forward['passed'] and backward['passed']:return 'confirmed_repeat',evidence
    if shared>=2:return 'same_RGB_instance_inconsistent_3D',evidence
    return 'overlapping_geometry_unresolved',evidence


def scene_admission(models,trials):
    """A known RGB instance with contradictory extra views stays out of the scene.

    Keeping only its earlier successful interval would hide the failed extended
    check. Preserve both local results for review without publishing the surface.
    """
    conflicts={}
    for trial in trials:
        if trial.get('scene_status')=='same_RGB_instance_inconsistent_3D':
            conflicts.setdefault(trial['related_model'],[]).append(trial['trial_id'])
    published=[];withheld=[]
    for model in models:
        if model['id'] in conflicts:
            model['scene_status']='withheld_after_extra_view_conflict'
            model['conflicting_trials']=conflicts[model['id']]
            withheld.append(model)
        else:published.append(model)
    return published,withheld


def model_obj(model,offset=0):
    vertices=np.array(model['rectangle_vertices'])
    center=np.mean([np.array(f['camera_to_world'])[:,3] for f in model['camera_poses']],axis=0)
    normal=np.cross(vertices[1]-vertices[0],vertices[2]-vertices[0])
    order=[(1,3,2),(1,4,3)] if normal@(center-vertices.mean(0))<0 else [(1,2,3),(1,3,4)]
    text='o '+model['id']+'\n'+''.join('v '+' '.join(f'{x:.9f}' for x in point)+'\n' for point in vertices)
    return text+''.join('f '+' '.join(str(offset+x) for x in face)+'\n' for face in order)


def export_scene(models,withheld):
    (OUT/'models').mkdir(exist_ok=True);(OUT/'withheld').mkdir(exist_ok=True)
    mesh=[]
    for i,item in enumerate(models):
        mesh.append(model_obj(item,4*i))
        (OUT/'models'/f'{item["id"]}.obj').write_text(model_obj(item))
        (OUT/'models'/f'{item["id"]}.json').write_text(json.dumps(item,indent=2))
    for item in withheld:
        for suffix in ('.obj','.json'):
            previous=OUT/'models'/f'{item["id"]}{suffix}'
            if previous.exists():previous.rename(OUT/'withheld'/previous.name)
        (OUT/'withheld'/f'{item["id"]}.obj').write_text(model_obj(item))
        (OUT/'withheld'/f'{item["id"]}.json').write_text(json.dumps(item,indent=2))
    (OUT/'scene.obj').write_text(''.join(mesh))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed-times',type=float,nargs='+',default=[15,10,5,30,35,40,45,50,60,65,70,75,
        12,14,18,22,26,32,34,38,42,44,46,48,52,54,58,62,64,66,68,72,74,76,78])
    args=parser.parse_args();OUT.mkdir(exist_ok=True);(OUT/'models').mkdir(exist_ok=True)
    cv2.setNumThreads(4)
    model=pycolmap.Reconstruction(ROOT/'pose_refined/registered_model')
    f,cx,cy,radial=model.cameras[1].params
    k=np.array([[f,0,cx],[0,f,cy],[0,0,1.]])
    source=json.loads((ROOT/'rgb_adapter_refined/adapter_result.json').read_text())
    frames=[dict(name=f['name'],time=f['time'],camera_to_world=f['camera_to_world']) for f in source['frames_detail']]
    times=np.array([f['time'] for f in frames])

    @lru_cache(maxsize=64)
    def image(index):
        rgb=cv2.imread(str(ROOT/'pose_full5fps/images'/frames[index]['name']))
        if rgb is None:raise RuntimeError('Missing original RGB image')
        rgb=cv2.undistort(rgb,k,np.array([radial,0,0,0,0.]),None,k)
        return rgb,cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)

    detections={}
    # RGB detections are reusable only with the identical image calibration.
    if (OUT/'detections.json').exists() and (OUT/'result.json').exists():
        previous=json.loads((OUT/'result.json').read_text())
        if np.allclose(previous['camera_k'],k,atol=1e-10) and abs(previous['distortion_radial']-radial)<1e-12:
            detections={int(index):value for index,value in json.loads((OUT/'detections.json').read_text()).items()}
    def detect(index):
        if index in detections:return detections[index]
        rgb,_=image(index);h,w=rgb.shape[:2]
        mask=((rgb.min(2)>185)&(np.ptp(rgb.astype(np.int16),axis=2)<45)).astype(np.uint8)
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        candidates=[]
        for contour in contours:
            area=cv2.contourArea(contour)
            if area<3000:continue
            x,y,bw,bh=cv2.boundingRect(contour)
            if x<5 or y<5 or x+bw>w-5 or y+bh>h-5:continue
            hull=cv2.convexHull(contour);rough=None
            for epsilon in [.015,.02,.025,.03,.04]:
                approximation=cv2.approxPolyDP(hull,epsilon*cv2.arcLength(hull,True),True)
                if len(approximation)==4:rough=approximation[:,0].astype(float);break
            if rough is None:continue
            angles=np.arctan2(rough[:,1]-rough[:,1].mean(),rough[:,0]-rough[:,0].mean())
            rough=rough[np.argsort(angles)];rough=np.roll(rough,-int(np.argmin(rough.sum(1))),axis=0)
            detection=detect_quad(rgb,rough,contours=[contour])
            if detection is None:continue
            quad,quality=detection
            candidates.append(dict(corners=quad.tolist(),area=float(area),**quality))
        candidates.sort(key=lambda c:tuple(np.mean(c['corners'],axis=0)[::-1]))
        for i,candidate in enumerate(candidates):candidate['detection_id']=i
        detections[index]=candidates
        return candidates

    accepted=[];trials=[];t0=time.monotonic()
    for target in args.seed_times:
        seed=int(np.argmin(abs(times-target)))
        candidates=detect(seed)
        print('SEED',frames[seed]['name'],frames[seed]['time'],'RGB candidates',len(candidates),flush=True)
        # Seed choice uses only RGB area, before any fitting/validation error.
        for seed_candidate in sorted(candidates,key=lambda c:-c['area'])[:10]:
            observations={seed:dict(corners=np.array(seed_candidate['corners']),detection_id=seed_candidate['detection_id'])}
            stops=[]
            for direction in (-1,1):
                previous=seed
                for i in range(seed+direction,-1 if direction<0 else len(frames),direction):
                    if abs(times[i]-times[seed])>3.5:break
                    if abs(times[i]-times[previous])>.6:
                        stops.append(dict(time=times[i],reason='RGB_pose_gap'));break
                    prediction,tracked=predict_quad(image(previous)[1],image(i)[1],observations[previous]['corners'])
                    association,reason=associate(prediction,detect(i))
                    if association is None:
                        stops.append(dict(time=times[i],reason=reason));break
                    detection_id,quad,overlap=association
                    observations[i]=dict(corners=quad,detection_id=detection_id)
                    previous=i
            trial_id=f'trial_{len(trials)+1:03d}'
            try:fit=fit_track(observations,frames,k)
            except (ValueError,np.linalg.LinAlgError,FloatingPointError) as error:
                fit=dict(accepted=False,reasons=['geometry_solver_failed'],error=str(error),tracked_views=len(observations))
            fit.update(trial_id=trial_id,seed_frame=frames[seed]['name'],seed_time=times[seed],
                seed_detection_id=seed_candidate['detection_id'],tracking_stops=stops)
            if fit['accepted']:
                relation='distinct';evidence=None;existing_id=None
                for existing in accepted:
                    relation,evidence=identity_relation(existing,fit,k)
                    if relation!='distinct':existing_id=existing['id'];break
                if relation=='distinct':
                    fit['id']=f'desk_{len(accepted)+1:03d}';fit['scene_status']='published';accepted.append(fit)
                else:
                    fit['scene_status']=relation;fit['related_model']=existing_id;fit['identity_evidence']=evidence
            else:fit['scene_status']='rejected_validation'
            trials.append(fit)
            print(trial_id,fit['tracked_views'],fit['scene_status'],fit.get('held_out_median_px'),fit.get('held_out_p95_px'),fit['reasons'],flush=True)
    accepted,withheld=scene_admission(accepted,trials)
    if not accepted:raise RuntimeError('No independently validated tabletop; no scene is published')
    export_scene(accepted,withheld)
    report=dict(status='validated_partial_tabletop_scene',models=accepted,withheld_models=withheld,trials=trials,
        published_models=len(accepted),locally_passed_trials=sum(t['accepted'] for t in trials),
        locally_distinct_models=len(accepted)+len(withheld),withheld_existing_models=len(withheld),
        raw_trials=len(trials),rejected_trials=sum(not t['accepted'] for t in trials),
        repeated_confirmations=sum(t['scene_status']=='confirmed_repeat' for t in trials),
        quarantined_trials=sum(t['scene_status'] in ('same_RGB_instance_inconsistent_3D','overlapping_geometry_unresolved') for t in trials),
        acceptance=ACCEPT,camera_k=k.tolist(),distortion_radial=float(radial),
        seed_times=args.seed_times,elapsed_seconds=time.monotonic()-t0,
        shape_inputs='RGB edge envelopes + fixed RGB camera trajectory; no depth maps',
        depth_sensor=False,imu=False,common_height_prior=False,metric_scale_measured=False,
        scale_note='Shared inherited estimated coordinate gauge; lengths are not measured meters',
        limits=['White horizontal tabletop candidates only; no chair/leg/wall/hidden-face reconstruction',
            'Original rounded/concave shape is approximated by rectangles',
            'A passed local model is not a ground-truth global room measurement',
            'Ambiguous overlaps are withheld; missing desks are not fabricated'])
    (OUT/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    (OUT/'detections.json').write_text(json.dumps(detections))
    print('COMPLETE',json.dumps({k:v for k,v in report.items() if k not in ('models','withheld_models','trials','limits')}),flush=True)


if __name__=='__main__':main()
