"""Fuse only the masked desk in the fixed source camera gauge.

No native floor-origin updates are introduced by this small-object-only run.
Every published surface sample must agree with at least two masked RGB views.
"""
import json
from pathlib import Path
import numpy as np
import open3d as o3d
from PIL import Image

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'local_desk_fill'


def main():
    adapter=json.loads((OUT/'adapter_result.json').read_text());frames=adapter['frames_detail']
    volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=.015,sdf_trunc=.06,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    depths=[]
    for frame in frames:
        stem=Path(frame['name']).stem;depth=np.array(Image.open(OUT/f'depth_temporal_mm/{stem}.png')).astype(np.uint16);depths.append(depth/1000.)
        rgb=np.array(Image.open(OUT/'rgb'/frame['name']).convert('RGB'));pose=np.eye(4);pose[:3]=frame['camera_to_world'];fx,fy,cx,cy=frame['k']
        image=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(rgb),o3d.geometry.Image(depth),depth_scale=1000,depth_trunc=4.,convert_rgb_to_intensity=False)
        volume.integrate(image,o3d.camera.PinholeCameraIntrinsic(640,360,fx,fy,cx,cy),np.linalg.inv(pose))
    cloud=volume.extract_point_cloud();xyz=np.asarray(cloud.points);rgb=np.rint(np.asarray(cloud.colors)*255).astype(np.uint8)
    support=np.zeros(len(xyz),np.uint8)
    for frame,depth in zip(frames,depths):
        pose=np.array(frame['camera_to_world']);p=(xyz-pose[:,3])@pose[:,:3];z=p[:,2];fx,fy,cx,cy=frame['k']
        u=np.rint(fx*p[:,0]/np.maximum(z,1e-6)+cx).astype(int);v=np.rint(fy*p[:,1]/np.maximum(z,1e-6)+cy).astype(int)
        valid=(z>.2)&(u>=0)&(u<640)&(v>=0)&(v<360);indices=np.flatnonzero(valid);d=depth[v[indices],u[indices]]
        consistent=(d>.2)&(np.abs(z[indices]-d)<.025+.01*d);support[indices[consistent]]+=1
    keep=support>=2
    if keep.sum()<100:raise ValueError('No sufficiently supported local desk surface')
    np.savez_compressed(OUT/'fused_patch.npz',xyz=xyz[keep],rgb=rgb[keep],support=support[keep])
    report=dict(method='Local masked TSDF in fixed RGB camera gauge; no native floor realignment',voxel=.015,truncation=.06,
        frames=len(frames),input_surface_points=len(xyz),retained_points=int(keep.sum()),minimum_support_views=2,
        baseline_reprocessed=False,source_camera_poses_unchanged=True,metric_accuracy_validated=False)
    (OUT/'patch_fusion.json').write_text(json.dumps(report,indent=2));print(report)


if __name__=='__main__':main()
