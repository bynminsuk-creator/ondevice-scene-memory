"""Joint RGB-only bundle adjustment after full-video registration.

The registration stage froze previous camera poses to preserve the pilot.
This separate experiment releases them, filters poorly triangulated tracks,
and jointly refines one common camera model and all remaining RGB landmarks.
The old run is kept. The new model is aligned back to its gauge for comparison.
"""
import json
import time
from pathlib import Path

import numpy as np
import pycolmap as p

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'pose_refined'
OUT.mkdir(exist_ok=True)
reference=p.Reconstruction(ROOT/'pose_full5fps/registered_model')
model=p.Reconstruction(ROOT/'pose_full5fps/registered_model')
accepted={f['name'] for f in json.loads((ROOT/'rgb_adapter_full5fps/inputs.json').read_text())['frames']}
for fid in {im.frame_id for im in model.images.values() if im.name not in accepted}:
    model.deregister_frame(fid)
model.tear_down()
before=dict(images=model.num_reg_images(),points=model.num_points3D(),
    mean_reprojection_error=model.compute_mean_reprojection_error(),
    camera_params={str(k):c.params.tolist() for k,c in model.cameras.items()})
manager=p.ObservationManager(model)
count_before=model.num_points3D()
manager.filter_all_points3D(3.,1.5)
filtered_before=count_before-model.num_points3D()
options=p.BundleAdjustmentOptions(dict(refine_focal_length=True,refine_principal_point=False,
    refine_extra_params=True,min_track_length=4,print_summary=True,
    ceres=dict(loss_function_type=p.LossFunctionType.SOFT_L1,loss_function_scale=1.5,
        solver_options=dict(num_threads=8,max_num_iterations=40,max_solver_time_in_seconds=180,
            function_tolerance=1e-6,parameter_tolerance=1e-8,minimizer_progress_to_stdout=True))))
t0=time.monotonic()
p.bundle_adjustment(model,options)
count_after=model.num_points3D()
manager.filter_all_points3D(2.,1.5)
filtered_after=count_after-model.num_points3D()
similarity=p.align_reconstructions_via_proj_centers(model,reference,.5)
if similarity is None:
    raise RuntimeError('Cannot align refined camera gauge to the previous RGB estimate')
model.transform(similarity)
dest=OUT/'registered_model';dest.mkdir(exist_ok=True);model.write(dest)
old={im.name:im for im in reference.images.values() if im.has_pose}
changes=[]
for im in model.images.values():
    if not im.has_pose:continue
    previous=old[im.name]
    rotation=im.cam_from_world().rotation.matrix()@previous.cam_from_world().rotation.matrix().T
    angle=float(np.degrees(np.arccos(np.clip((np.trace(rotation)-1)/2,-1,1))))
    changes.append(dict(name=im.name,center_change_sfm=float(np.linalg.norm(im.projection_center()-previous.projection_center())),rotation_change_degrees=angle))
after=dict(images=model.num_reg_images(),points=model.num_points3D(),
    mean_reprojection_error=model.compute_mean_reprojection_error(),
    camera_params={str(k):c.params.tolist() for k,c in model.cameras.items()})
report=dict(before=before,after=after,points_removed_before=filtered_before,
    points_removed_after=filtered_after,seconds=time.monotonic()-t0,
    gauge_alignment_scale=float(similarity.scale),
    median_center_change_sfm=float(np.median([r['center_change_sfm'] for r in changes])),
    p90_center_change_sfm=float(np.percentile([r['center_change_sfm'] for r in changes],90)),
    camera_changes=changes,sensor_depth=False,imu=False,
    note='RGB reprojection optimization only, not ground-truth pose or metric validation')
(OUT/'result.json').write_text(json.dumps(report,indent=2,default=lambda v:v.tolist()))
print('COMPLETE',json.dumps({k:v for k,v in report.items() if k!='camera_changes'},default=lambda v:v.tolist()),flush=True)
