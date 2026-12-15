"""Add ~5fps RGB views by matching them into the existing RGB-only SfM map.

Existing 2fps pilot frames are retained exactly. New poses are registered from
image features; no IMU, sensor depth, pose interpolation or ground truth is used.
"""
import csv
import json
import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np
import pycolmap as p

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'pose5fps'
OUT.mkdir(exist_ok=True)
IMAGES=OUT/'images';IMAGES.mkdir(exist_ok=True)
BASE=ROOT/'rgb_adapter_2fps'
reference=p.Reconstruction(ROOT/'sequential/sparse/1')
base_inputs=json.loads((BASE/'inputs.json').read_text())
base_frames=base_inputs['frames']
start=min(f['time'] for f in base_frames)
end=max(f['time'] for f in base_frames)
period=.2
rows=list(csv.DictReader((ROOT/'frames.csv').open()))
times={r['name']:float(r['timestamp_seconds']) for r in rows}
for row in rows:
    dest=IMAGES/row['name']
    if not dest.exists():dest.symlink_to(ROOT/'frames_2fps'/row['name'])
anchors={f['name'] for f in base_frames}
occupied={int(np.floor((f['time']-start)/period+1e-7)) for f in base_frames}
manifest_path=OUT/'selected_frames.json'
if not manifest_path.exists():
    cap=cv2.VideoCapture(str(ROOT.parent/'영상/IMG_6077.mov'))
    if not cap.isOpened():raise RuntimeError('Cannot open original iPhone video')
    best={};idx=0
    cv2.setNumThreads(4)
    while True:
        ok,frame=cap.read()
        if not ok:break
        stamp=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
        if stamp>end+1e-4:break
        if stamp>=start-1e-4 and idx%2==0:
            bucket=int(np.floor((stamp-start)/period+1e-7))
            if bucket>=0 and bucket not in occupied:
                gray=cv2.cvtColor(cv2.resize(frame,(960,540),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
                sharp=float(cv2.Laplacian(gray,cv2.CV_64F).var())
                if bucket not in best or sharp>best[bucket][0]:best[bucket]=(sharp,stamp,idx,frame.copy())
        idx+=1
    cap.release()
    selected=[dict(name=f['name'],timestamp_seconds=f['time'],kind='retained_2fps_anchor') for f in base_frames]
    for sharp,stamp,idx,frame in best.values():
        name=f'rgb5_f{idx:06d}.jpg'
        cv2.imwrite(str(IMAGES/name),frame,[cv2.IMWRITE_JPEG_QUALITY,95])
        selected.append(dict(name=name,timestamp_seconds=stamp,source_frame_index=idx,sharpness=sharp,kind='new_rgb_feature_registered'))
    selected.sort(key=lambda r:r['timestamp_seconds'])
    manifest_path.write_text(json.dumps(dict(start=start,end=end,target_fps=5,frames=selected),indent=2))
selection=json.loads(manifest_path.read_text())
selected=selection['frames']
new_names=[f['name'] for f in selected if f['name'] not in anchors]
all_times=dict(times)
all_times.update({f['name']:f['timestamp_seconds'] for f in selected})
with (OUT/'timestamps.csv').open('w',newline='') as f:
    writer=csv.writer(f);writer.writerow(['name','timestamp_seconds'])
    writer.writerows(sorted(all_times.items(),key=lambda r:r[1]))
print('SELECTED',len(selected),'frames;',len(new_names),'new; retained anchors',len(anchors),flush=True)
database=OUT/'database.db'
if not database.exists():
    with sqlite3.connect(ROOT/'sequential/database.db') as src,sqlite3.connect(database) as dst:src.backup(dst)
with p.Database.open(database) as db:
    for camera in reference.cameras.values():db.update_camera(camera)
t0=time.monotonic()
p.extract_features(database,IMAGES,image_names=new_names,camera_mode=p.CameraMode.SINGLE,
    reader_options=p.ImageReaderOptions(dict(existing_camera_id=1,camera_model='SIMPLE_RADIAL')),
    extraction_options=p.FeatureExtractionOptions(dict(num_threads=8,gpu_index='0',max_image_size=1920,
                                                      sift=dict(max_num_features=8192))),device=p.Device.cuda)
print('FEATURES_DONE',time.monotonic()-t0,flush=True)
ref_names={im.name for im in reference.images.values() if im.has_pose}
pool=ref_names|set(new_names)
pairs=set()
for a in new_names:
    for b in pool:
        if a!=b and abs(all_times[a]-all_times[b])<=1.1:pairs.add(tuple(sorted([a,b])))
pairs_path=OUT/'pairs.txt';pairs_path.write_text(''.join(f'{a} {b}\n' for a,b in sorted(pairs)))
p.match_image_pairs(database,matching_options=p.FeatureMatchingOptions(dict(
    num_threads=8,gpu_index='0',guided_matching=True,max_num_matches=16384)),
    pairing_options=p.ImportedPairingOptions(dict(match_list_path=pairs_path,block_size=40)),device=p.Device.cuda)
print('MATCHING_DONE',time.monotonic()-t0,flush=True)
output=OUT/'mapping';output.mkdir(exist_ok=True)
options=p.IncrementalPipelineOptions(dict(
    num_threads=8,random_seed=0,multiple_models=False,fix_existing_frames=True,
    image_names=sorted(pool),ba_refine_focal_length=False,ba_refine_principal_point=False,
    ba_refine_extra_params=False,ba_local_max_num_iterations=15,
    ba_global_frames_ratio=1.3,ba_global_max_num_iterations=30,
    ba_global_max_refinements=2,max_runtime_seconds=360,
    mapper=dict(fix_existing_frames=True,abs_pose_refine_focal_length=False,
                abs_pose_refine_extra_params=False)))
models=p.incremental_mapping(database,IMAGES,output,options=options,input_path=ROOT/'sequential/sparse/1')
if not models:raise RuntimeError('No reconstruction returned for new RGB poses')
model=max(models.values(),key=lambda m:m.num_reg_images())
by_name={im.name:im for im in model.images.values() if im.has_pose}
ref_by_name={im.name:im for im in reference.images.values() if im.has_pose}
shared=set(by_name)&set(ref_by_name)
before=max(float(np.linalg.norm(by_name[n].projection_center()-ref_by_name[n].projection_center())) for n in shared)
if before>1e-7:
    similarity=p.align_reconstructions_via_proj_centers(model,reference,.01)
    if similarity is None:raise RuntimeError('Cannot align output gauge to the fixed reference')
    model.transform(similarity)
by_name={im.name:im for im in model.images.values() if im.has_pose}
after=max(float(np.linalg.norm(by_name[n].projection_center()-ref_by_name[n].projection_center())) for n in shared)
rotation_delta=max(float(np.linalg.norm(by_name[n].cam_from_world().rotation.matrix()-ref_by_name[n].cam_from_world().rotation.matrix())) for n in shared)
if after>1e-4 or rotation_delta>1e-5:
    raise RuntimeError(f'Existing pose changed unexpectedly: {after}, {rotation_delta}')
missing=[f['name'] for f in selected if f['name'] not in by_name]
if anchors-set(by_name):raise RuntimeError('A baseline pilot anchor was lost')
dest=OUT/'registered_model';dest.mkdir(exist_ok=True);model.write(dest)
per_frame=[]
for row in selected:
    if row['name'] not in by_name:continue
    im=by_name[row['name']];cam=model.cameras[im.camera_id];tf=im.cam_from_world()
    errors=[]
    for obs in im.points2D:
        if not obs.has_point3D():continue
        xyz=tf.rotation.matrix()@model.points3D[obs.point3D_id].xyz+tf.translation
        if xyz[2]<=0:continue
        xy=xyz[:2]/xyz[2]
        f,cx,cy,k=cam.params
        projected=f*(1+k*float(xy@xy))*xy+np.array([cx,cy])
        errors.append(float(np.linalg.norm(projected-obs.xy)))
    per_frame.append(dict(name=row['name'],timestamp_seconds=row['timestamp_seconds'],
        matched_3d_points=len(errors),median_reprojection_error_px=float(np.median(errors)),
        p90_reprojection_error_px=float(np.percentile(errors,90))))
result=dict(requested_frames=len(selected),registered_selected=len(per_frame),
    new_frames=len(new_names),retained_2fps_anchors=len(anchors),missing=missing,
    pose_interpolation=False,sensor_depth=False,imu=False,
    reference_center_delta_max=after,reference_rotation_matrix_delta_max=rotation_delta,
    mapping_and_matching_seconds=time.monotonic()-t0,frames=per_frame,
    note='Image-derived poses in the original estimated SfM gauge; not ground truth')
(OUT/'pose_result.json').write_text(json.dumps(result,indent=2))
print('COMPLETE',json.dumps({k:v for k,v in result.items() if k!='frames'}),flush=True)
