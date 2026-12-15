"""Prepare the exact baseline RGB frame selection for independent MASt3R SLAM."""
import argparse,hashlib,json,os
from pathlib import Path
import cv2
import numpy as np
import pycolmap

ROOT=Path(__file__).resolve().parents[3];BASE=ROOT/'rgb_adapter_5fps';OUT=ROOT/'mast3r_pilot'


def main(full=False):
    cv2.setNumThreads(4);images=OUT/'rgb';images.mkdir(parents=True,exist_ok=True)
    source=json.loads((BASE/'inputs.json').read_text());rows=[]
    if full:
        selected=json.loads((ROOT/'pose_full5fps/selected_frames.json').read_text())['frames']
        source['frames']=[dict(name=row['name'],time=row['timestamp_seconds']) for row in selected]
    reusable={}
    if full and (ROOT/'mast3r_pilot/source_manifest.json').exists():
        reusable={row['source_name']:ROOT/'mast3r_pilot/rgb'/row['name'] for row in json.loads((ROOT/'mast3r_pilot/source_manifest.json').read_text())['frames']}
    for index,frame in enumerate(source['frames']):
        path=ROOT/'pose_full5fps/images'/frame['name'];image=cv2.imread(str(path))
        if image is None:raise ValueError(f'Missing original RGB {path}')
        name=f'{index:04d}.png';target=images/name
        if not target.exists():
            if frame['name'] in reusable:os.link(reusable[frame['name']],target)
            else:cv2.imwrite(str(target),image,[cv2.IMWRITE_PNG_COMPRESSION,3])
        if not np.array_equal(cv2.imread(str(target)),image):raise ValueError('RGB pixels changed')
        rows.append(dict(index=index,name=name,source_name=frame['name'],time=frame['time'],source=str(path),
                         decoded_RGB_pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest()))
    np.savetxt(images/'timestamps.txt',[row['time'] for row in rows],fmt='%.9f')
    camera=pycolmap.Reconstruction(ROOT/'pose_full5fps/registered_model').cameras[1]
    f,cx,cy,k=camera.params
    (OUT/'intrinsics.yaml').write_text(f'width: 1920\nheight: 1080\ncalibration: [{f}, {f}, {cx}, {cy}, {k}, 0.0, 0.0, 0.0]\n')
    (OUT/'config.yaml').write_text('inherit: config/base.yaml\nsingle_thread: true\nuse_calib: true\ndataset:\n  subsample: 1\n  img_downsample: 1\n')
    baseline=json.loads((ROOT/'selected_baseline.json').read_text());checks={}
    for name,expected in baseline['artifact_sha256'].items():checks[name]=hashlib.sha256((BASE/name).read_bytes()).hexdigest()==expected
    if not all(checks.values()):raise ValueError('Selected baseline changed')
    record=dict(frames=rows,count=len(rows),interval_seconds=[rows[0]['time'],rows[-1]['time']],
        source_pixels_preserved=True,baseline_frame_selection_identical=not full,
        all_baseline_frames_included={frame['name'] for frame in json.loads((BASE/'inputs.json').read_text())['frames']}.issubset({row['source_name'] for row in rows}),
        camera_poses_provided_to_SLAM=False,
        sensor_depth=False,imu=False,calibration_source='Existing RGB SfM SIMPLE_RADIAL estimate; not sensor measurements',
        baseline_checks=checks)
    (OUT/'source_manifest.json').write_text(json.dumps(record,indent=2))
    print('Prepared',len(rows),'original RGB views',record['interval_seconds'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--full',action='store_true');parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args();OUT=args.output.resolve();main(args.full)
