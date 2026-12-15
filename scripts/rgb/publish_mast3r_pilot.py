"""Publish actual MASt3R geometry in the familiar native viewer, separately."""
import argparse,hashlib,json,struct,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from plyfile import PlyData
import torch
from native_cloud import read_cloud_arrays,native_shift

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'mast3r_pilot';BASE=ROOT/'rgb_adapter_5fps'


def align_camera_gauge(new_centers,new_rotations,reference_centers,reference_rotations):
    # Orientations disambiguate rotation around the nearly linear walking path.
    rotation=Rotation.from_matrix(reference_rotations@np.transpose(new_rotations,(0,2,1))).mean().as_matrix()
    centered=(new_centers-new_centers.mean(0))@rotation.T
    reference_centered=reference_centers-reference_centers.mean(0)
    denominator=np.sum(centered*centered)
    if denominator<1e-8:raise ValueError('No camera translation to register')
    scale=float(np.sum(centered*reference_centered)/denominator)
    if scale<=0:raise ValueError('Invalid registration scale')
    translation=reference_centers.mean(0)-scale*rotation@new_centers.mean(0)
    return scale,rotation,translation


def voxel_average(points,colors,voxel):
    _,inverse=np.unique(np.floor(points/voxel).astype(np.int32),axis=0,return_inverse=True)
    count=np.bincount(inverse)
    xyz=np.column_stack([np.bincount(inverse,weights=points[:,axis])/count for axis in range(3)])
    rgb=np.column_stack([np.bincount(inverse,weights=colors[:,axis])/count for axis in range(3)])
    return xyz,np.rint(rgb).astype(np.uint8)


def main(tsdf=False,viewer_port=None,report_port=8118):
    run=json.loads((OUT/'run_status.json').read_text())
    if run['status']!='completed':raise ValueError('The SLAM run did not complete')
    manifest=json.loads((OUT/'source_manifest.json').read_text());frames=manifest['frames']
    adapter=json.loads((BASE/'adapter_result.json').read_text());shift,_=native_shift(BASE/'memory_temporal',adapter)
    reference={frame['name']:frame for frame in adapter['frames_detail']}
    geometry=torch.load(OUT/'run/rgb_keyframes.pt',map_location='cpu',weights_only=False)
    if len(geometry)<3:raise ValueError('Too few reconstructed keyframes')
    pose=np.array([row['sim3'].reshape(-1) for row in geometry]);new_centers=pose[:,:3]
    new_rotations=Rotation.from_quat(pose[:,3:7]).as_matrix()
    shared=[i for i,row in enumerate(geometry) if frames[row['frame_id']]['source_name'] in reference]
    baseline_shared_count=len(shared);reference_is_native=False;reference_source='Selected baseline RGB camera poses'
    if len(shared)<3 and (OUT/'rgb_reference_poses.json').exists():
        reference=json.loads((OUT/'rgb_reference_poses.json').read_text())['poses'];reference_is_native=True
        reference_source='Existing globally connected RGB SfM poses; submap registration after tracking interruption'
        shared=[i for i,row in enumerate(geometry) if frames[row['frame_id']]['source_name'] in reference]
    if len(shared)<3:raise ValueError('Too few RGB camera correspondences for submap registration')
    old_poses=np.array([reference[frames[geometry[i]['frame_id']]['source_name']]['camera_to_world'] for i in shared])
    old_centers=old_poses[:,:,3]+(0 if reference_is_native else shift);old_rotations=old_poses[:,:,:3]
    scale,rotation,translation=align_camera_gauge(new_centers[shared],new_rotations[shared],old_centers,old_rotations)
    centers=scale*new_centers@rotation.T+translation;rotations=rotation@new_rotations
    errors=np.linalg.norm(centers[shared]-old_centers,axis=1)
    angles=np.degrees(Rotation.from_matrix(rotations[shared]@np.transpose(old_rotations,(0,2,1))).magnitude())
    data=PlyData.read(OUT/'run/rgb.ply')['vertex'].data
    raw=np.column_stack([data[key] for key in ['x','y','z']]).astype(float)
    colors=np.column_stack([data[key] for key in ['red','green','blue']])
    points=scale*raw@rotation.T+translation
    if tsdf:
        fused=np.load(OUT/'tsdf_cloud.npz');points=fused['xyz'];colors=fused['rgb']
    valid=np.isfinite(points).all(1)&(np.abs(points).max(1)<32.7)
    xyz,rgb=voxel_average(points[valid],colors[valid],.015)
    folder=OUT/('memory_tsdf' if tsdf else 'memory');chunkdir=folder/'chunks/mast3r';chunkdir.mkdir(parents=True,exist_ok=True)
    rows=[]
    for index,start in enumerate(range(0,len(xyz),80000)):
        p=np.rint(xyz[start:start+80000]*1000).astype('<i2');c=rgb[start:start+80000]
        (chunkdir/f'c{index}.bin').write_bytes(struct.pack('<I',len(p))+p.tobytes()+c.tobytes())
        rows.append([index,1,len(p),1,0,0,0,1,0,0,0,1,0,0,0])
    view=json.loads((BASE/'memory_temporal/view.json').read_text());stamp=geometry[-1]['timestamp'];run_id=int(time.time()*1e6)
    view.update(objects=[],rooms=[],doors=[],graph=dict(nodes=[],edges=[]),robot='MASt3R camera',stamp=stamp,
                grid=dict(width=1,height=1,origin=[0,0],resolution=.05),
                cam=dict(R=rotations[-1].tolist(),pos=centers[-1].tolist()),
                pose=[float(centers[-1,0]),float(centers[-1,1]),float(np.arctan2(rotations[-1,1,2],rotations[-1,0,2]))])
    view['scene_points']=dict(run=run_id,voxel=.015,submap=dict(chunks=len(rows),dir='chunks/mast3r',list=rows,n=len(xyz),run=run_id,voxel=.015))
    (folder/'view.json').write_text(json.dumps(view,separators=(',',':')))
    (folder/'map.pgm').write_bytes(b'P5\n1 1\n255\n\xff');(folder/'vocab.json').write_text('{}')
    trajectory=np.column_stack(([row['timestamp'] for row in geometry],centers,Rotation.from_matrix(rotations).as_quat()))
    np.savetxt(folder/'poses_map.txt',trajectory,fmt='%.9f');np.savetxt(folder/'poses_est.txt',trajectory,fmt='%.9f')
    recovered,recovered_rgb=read_cloud_arrays(folder)
    if len(recovered)!=len(xyz) or not np.array_equal(recovered_rgb,rgb) or np.max(abs(recovered-xyz))>.000501:raise ValueError('Native point export failed')
    selected=json.loads((ROOT/'selected_baseline.json').read_text());checks={}
    for name,expected in selected['artifact_sha256'].items():checks[name]=hashlib.sha256((BASE/name).read_bytes()).hexdigest()==expected
    if not all(checks.values()):raise ValueError('Baseline changed')
    tracking=json.loads((OUT/'run/tracking_summary.json').read_text())
    report=dict(status='experimental_comparison',method='MASt3R-SLAM, RGB-only, estimated camera intrinsics',
        input_frames=len(frames),keyframes=len(geometry),raw_confident_points=len(raw),native_voxel_points=len(xyz),
        invalid_or_native_range_points_skipped=int((~valid).sum()),voxel_estimated_units=.015,
        baseline_points=375910,default_baseline_retained=True,baseline_checks=checks,
        coordinate_alignment=dict(scale=scale,rotation=rotation.tolist(),translation=translation.tolist(),
            matched_reference_keyframes=len(shared),direct_selected_baseline_keyframes=baseline_shared_count,reference_source=reference_source,
            camera_position_difference_median=float(np.median(errors)),camera_position_difference_p95=float(np.percentile(errors,95)),
            camera_orientation_difference_median_degrees=float(np.median(angles)),camera_orientation_difference_p95_degrees=float(np.percentile(angles,95)),
            purpose='Single similarity changes only gauge for comparison; reference is not ground truth'),
        mapped_keyframe_time_range=[float(geometry[0]['timestamp']),float(geometry[-1]['timestamp'])],
        runtime=run,tracking=tracking,sensor_depth=False,imu=False,metric_scale_measured=False,
        segmentation_rerun=False,new_mesh_generated=False,adopted_as_default=False,
        native_memory=str(folder),fusion=json.loads((OUT/'tsdf_result.json').read_text()) if tsdf else None,
        comparison_viewer=f'http://127.0.0.1:{viewer_port or (8119 if tsdf else 8117)}',
        report_url=f'http://127.0.0.1:{report_port}/'+('report_tsdf.html' if tsdf else 'report.html'),
        baseline_viewer='http://127.0.0.1:8096',
        limits=['Confidence filtering differs from the old native fusion; larger point counts do not establish better geometry',
                'Unobserved surfaces are not recovered or filled','Alignment to the old camera path does not establish physical accuracy'])
    (OUT/('result_tsdf.json' if tsdf else 'result.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ['runtime','tracking','coordinate_alignment']},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--tsdf',action='store_true');parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--viewer-port',type=int);parser.add_argument('--report-port',type=int,default=8118)
    args=parser.parse_args();OUT=args.output.resolve();main(args.tsdf,args.viewer_port,args.report_port)
