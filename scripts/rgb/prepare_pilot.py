"""Prepare calibrated RGB views and sparse SfM observations for the RGB bridge.

No sensor depth or IMU is read. The selected COLMAP component is an estimate.
Run with the iPhone-RGB-Reconstruction/.venv Python (pycolmap + OpenCV).
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap

ROOT=Path(__file__).resolve().parents[3]
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=ROOT/'rgb_adapter_pilot')
parser.add_argument('--start',type=float,default=60.)
parser.add_argument('--end',type=float,default=80.1)
parser.add_argument('--model',type=Path,default=ROOT/'sequential/sparse/1')
parser.add_argument('--images',type=Path,default=ROOT/'frames_2fps')
parser.add_argument('--timestamps',type=Path,default=ROOT/'frames.csv')
args=parser.parse_args()
OUT=args.out.resolve()
SOURCE=args.model.resolve()
(OUT/'rgb').mkdir(parents=True,exist_ok=True)
(OUT/'samples').mkdir(exist_ok=True)
(OUT/'sample_ids').mkdir(exist_ok=True)
times={r['name']:float(r['timestamp_seconds']) for r in csv.DictReader(args.timestamps.open())}
model=pycolmap.Reconstruction(SOURCE)
selected={im.name for im in model.images.values() if args.start<=times[im.name]<=args.end}
for fid in {im.frame_id for im in model.images.values() if im.name not in selected}:
    model.deregister_frame(fid)
model.tear_down()
subset=OUT/'sfm_subset';subset.mkdir(exist_ok=True);model.write(subset)
workspace=OUT/'undistorted'
pycolmap.undistort_images(workspace,subset,args.images,
    undistort_options=pycolmap.UndistortCameraOptions(dict(max_image_size=640)),num_threads=4)
model=pycolmap.Reconstruction(workspace/'sparse')
frames=[]
for image in sorted(model.images.values(),key=lambda x:times[x.name]):
    cam=model.cameras[image.camera_id]
    bgr=cv2.imread(str(workspace/'images'/image.name))
    if bgr is None:raise RuntimeError(f'Missing RGB: {image.name}')
    bgr=cv2.resize(bgr,(640,360),interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT/'rgb'/image.name),bgr,[cv2.IMWRITE_JPEG_QUALITY,96])
    if not frames:
        cv2.imwrite(str(OUT/'reference_first_rgb.png'),cv2.imread(str(OUT/'rgb'/image.name)))
    scale=np.array([640/cam.width,360/cam.height])
    k=cam.calibration_matrix().copy();k[0]*=scale[0];k[1]*=scale[1]
    transform=image.cam_from_world()
    samples=[];sample_ids=[]
    for obs in image.points2D:
        if not obs.has_point3D():continue
        point=model.points3D[obs.point3D_id]
        if point.track.length()<3 or point.error>2:continue
        z=float((transform.rotation.matrix()@point.xyz+transform.translation)[2])
        if z>0:
            samples.append([*list(obs.xy*scale),z,*list(point.xyz)])
            sample_ids.append(int(obs.point3D_id))
    samples=np.asarray(samples,dtype=np.float64).reshape(-1,6)
    np.save(OUT/'samples'/f'{Path(image.name).stem}.npy',samples)
    np.save(OUT/'sample_ids'/f'{Path(image.name).stem}.npy',np.asarray(sample_ids,dtype=np.int64))
    frames.append(dict(name=image.name,time=times[image.name],width=640,height=360,
        k=[float(k[0,0]),float(k[1,1]),float(k[0,2]),float(k[1,2])],
        camera_to_world_rotation=transform.rotation.matrix().T.tolist(),
        center_sfm=image.projection_center().tolist(),sparse_samples=len(samples)))
manifest=dict(frames=frames,source_video=str(ROOT.parent/'영상/IMG_6077.mov'),
    source_component=str(SOURCE),depth_sensor=False,imu=False,
    native_source='juyoung020/3d-object-memory-raspberry-pi',
    native_commit='8bc4011224868aed43e314a99fe083e69c08ecf2',
    pose='COLMAP estimate; arbitrary scale before model-based alignment',
    rgb='Undistorted pinhole RGB resized to 640x360; intrinsics resized identically')
(OUT/'inputs.json').write_text(json.dumps(manifest,indent=2))
print('PREPARED',len(frames),'RGB frames; sensor depth and IMU absent',flush=True)
