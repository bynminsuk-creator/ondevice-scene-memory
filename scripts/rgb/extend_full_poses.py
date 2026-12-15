"""Register full-video RGB views into the existing pilot's fixed SfM gauge.

Temporal matches bridge camera motion; original 2fps views also receive
cross-time matches to the reference. Unregistered views are reported, never
filled with interpolated poses or merged from an unrelated SfM component.
"""
import csv
import json
import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np
import pycolmap as p

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'pose_full5fps'
OUT.mkdir(exist_ok=True)
IMAGES = OUT / 'images'
IMAGES.mkdir(exist_ok=True)
REFERENCE = ROOT / 'pose5fps/registered_model'
reference = p.Reconstruction(REFERENCE)
ref_by_name = {im.name: im for im in reference.images.values() if im.has_pose}
rows = list(csv.DictReader((ROOT / 'frames.csv').open()))
times = {r['name']: float(r['timestamp_seconds']) for r in rows}
pilot = json.loads((ROOT / 'pose5fps/selected_frames.json').read_text())['frames']
retained = {r['name']: dict(name=r['name'], timestamp_seconds=float(r['timestamp_seconds']),
                           kind='retained_original_rgb') for r in rows}
retained.update({r['name']: r for r in pilot})
for name in retained:
    source = ROOT / ('frames_2fps' if name.startswith('frame_') else 'pose5fps/images') / name
    dest = IMAGES / name
    if not dest.exists():
        dest.symlink_to(source)
manifest_path = OUT / 'selected_frames.json'
if not manifest_path.exists():
    occupied = {int(np.floor(r['timestamp_seconds'] / .2 + 1e-7)) for r in retained.values()}
    cap = cv2.VideoCapture(str(ROOT.parent / '영상/IMG_6077.mov'))
    if not cap.isOpened():
        raise RuntimeError('Cannot open source iPhone RGB video')
    cv2.setNumThreads(4)
    best = {}
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        stamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        bucket = int(np.floor(stamp / .2 + 1e-7))
        if idx % 2 == 0 and bucket not in occupied:
            gray = cv2.cvtColor(cv2.resize(frame, (960, 540)), cv2.COLOR_BGR2GRAY)
            sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if bucket not in best or sharp > best[bucket][0]:
                best[bucket] = (sharp, stamp, idx, frame.copy())
        idx += 1
    cap.release()
    selected = list(retained.values())
    for sharp, stamp, idx, frame in best.values():
        name = f'full5_f{idx:06d}.jpg'
        cv2.imwrite(str(IMAGES / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        selected.append(dict(name=name, timestamp_seconds=stamp,
                             source_frame_index=idx, sharpness=sharp, kind='new_rgb_view'))
    selected.sort(key=lambda r: r['timestamp_seconds'])
    manifest_path.write_text(json.dumps(dict(target_fps=5, frames=selected), indent=2))
selected = json.loads(manifest_path.read_text())['frames']
times.update({r['name']: r['timestamp_seconds'] for r in selected})
with (OUT / 'timestamps.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['name', 'timestamp_seconds'])
    writer.writerows(sorted(times.items(), key=lambda r: r[1]))
print('SELECTED', len(selected), 'views; fixed reference views', len(ref_by_name), flush=True)
database = OUT / 'database.db'
if not database.exists():
    with sqlite3.connect(ROOT / 'pose5fps/database.db') as src, sqlite3.connect(database) as dst:
        src.backup(dst)
with p.Database.open(database) as db:
    for camera in reference.cameras.values():
        db.update_camera(camera)
unregistered = [r['name'] for r in selected if r['name'] not in ref_by_name]
t0 = time.monotonic()
p.extract_features(database, IMAGES, image_names=unregistered, camera_mode=p.CameraMode.SINGLE,
    reader_options=p.ImageReaderOptions(dict(existing_camera_id=1, camera_model='SIMPLE_RADIAL')),
    extraction_options=p.FeatureExtractionOptions(dict(num_threads=8, gpu_index='0',
        max_image_size=1920, sift=dict(max_num_features=8192))), device=p.Device.cuda)
print('FEATURES_DONE', time.monotonic() - t0, flush=True)
pairs = set()
names = [r['name'] for r in selected]
for a in unregistered:
    for b in names:
        if a != b and abs(times[a] - times[b]) <= 1.1:
            pairs.add(tuple(sorted((a, b))))
# Cross-time registration is based on actual RGB matches, not the timestamps.
original_reference = [n for n in ref_by_name if n.startswith('frame_')]
for a in unregistered:
    if a.startswith('frame_'):
        for b in original_reference:
            pairs.add(tuple(sorted((a, b))))
pair_path = OUT / 'pairs.txt'
pair_path.write_text(''.join(f'{a} {b}\n' for a, b in sorted(pairs)))
print('PAIRS', len(pairs), flush=True)
p.match_image_pairs(database,
    matching_options=p.FeatureMatchingOptions(dict(num_threads=8, gpu_index='0',
        guided_matching=True, max_num_matches=16384)),
    pairing_options=p.ImportedPairingOptions(dict(match_list_path=pair_path, block_size=40)),
    device=p.Device.cuda)
print('MATCHING_DONE', time.monotonic() - t0, flush=True)
mapping = OUT / 'mapping'
mapping.mkdir(exist_ok=True)
options = p.IncrementalPipelineOptions(dict(num_threads=8, random_seed=0, multiple_models=False,
    fix_existing_frames=True, image_names=names, ba_refine_focal_length=False,
    ba_refine_principal_point=False, ba_refine_extra_params=False,
    ba_local_max_num_iterations=15, ba_global_frames_ratio=1.3,
    ba_global_max_num_iterations=30, ba_global_max_refinements=2, max_runtime_seconds=600,
    mapper=dict(fix_existing_frames=True, abs_pose_refine_focal_length=False,
        abs_pose_refine_extra_params=False, abs_pose_max_error=6., abs_pose_min_num_inliers=50)))
models = p.incremental_mapping(database, IMAGES, mapping, options=options, input_path=REFERENCE)
if not models:
    raise RuntimeError('Full-video registration returned no model')
model = max(models.values(), key=lambda m: m.num_reg_images())
by_name = {im.name: im for im in model.images.values() if im.has_pose}
shared = set(by_name) & set(ref_by_name)
if len(shared) != len(ref_by_name):
    raise RuntimeError('Lost fixed reference images')
center_delta = max(float(np.linalg.norm(by_name[n].projection_center() -
    ref_by_name[n].projection_center())) for n in shared)
rotation_delta = max(float(np.linalg.norm(by_name[n].cam_from_world().rotation.matrix() -
    ref_by_name[n].cam_from_world().rotation.matrix())) for n in shared)
if center_delta > 1e-4 or rotation_delta > 1e-5:
    raise RuntimeError(f'Reference gauge moved: {center_delta}, {rotation_delta}')
dest = OUT / 'registered_model'
dest.mkdir(exist_ok=True)
model.write(dest)
frames = []
for row in selected:
    if row['name'] not in by_name:
        continue
    im = by_name[row['name']]
    cam = model.cameras[im.camera_id]
    tf = im.cam_from_world()
    errors = []
    for obs in im.points2D:
        if not obs.has_point3D():
            continue
        xyz = tf.rotation.matrix() @ model.points3D[obs.point3D_id].xyz + tf.translation
        if xyz[2] <= 0:
            continue
        xy = xyz[:2] / xyz[2]
        f, cx, cy, k = cam.params
        uv = f * (1 + k * float(xy @ xy)) * xy + np.array([cx, cy])
        errors.append(float(np.linalg.norm(uv - obs.xy)))
    frames.append(dict(name=row['name'], time=row['timestamp_seconds'],
        center_sfm=im.projection_center().tolist(), matched_3d_points=len(errors),
        median_reprojection_error_px=float(np.median(errors)),
        p90_reprojection_error_px=float(np.percentile(errors, 90))))
steps = []
for a, b in zip(frames, frames[1:]):
    dt = b['time'] - a['time']
    distance = float(np.linalg.norm(np.array(b['center_sfm']) - a['center_sfm']))
    steps.append(dict(a=a['name'], b=b['name'], dt=dt, distance_sfm=distance,
                      speed_sfm_per_second=distance / dt if dt else None))
result = dict(requested_frames=len(selected), registered_frames=len(frames),
    retained_reference_frames=len(shared), reference_center_delta_max=center_delta,
    reference_rotation_delta_max=rotation_delta,
    missing=[r for r in selected if r['name'] not in by_name], frames=frames,
    largest_trajectory_steps=sorted(steps, key=lambda s:s['distance_sfm'], reverse=True)[:15],
    elapsed_seconds=time.monotonic()-t0, sensor_depth=False, imu=False,
    pose_interpolation=False, note='One RGB-derived reference gauge; physical accuracy not validated')
(OUT / 'pose_result.json').write_text(json.dumps(result, indent=2))
print('COMPLETE', json.dumps({k:v for k,v in result.items() if k not in ('frames', 'missing')}), flush=True)
print('MISSING', len(result['missing']), flush=True)
