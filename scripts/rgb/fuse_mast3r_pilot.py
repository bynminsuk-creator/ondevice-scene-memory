"""Fuse final MASt3R predictions and require two-view depth support."""
import argparse,json,time
from pathlib import Path
import numpy as np
import open3d as o3d

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'mast3r_pilot'


def main():
    started=time.monotonic();folder=OUT/'fusion_inputs';manifest=json.loads((folder/'manifest.json').read_text());K=np.array(manifest['K'])
    volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=.015,sdf_trunc=.06,color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    depths=[]
    for frame in manifest['frames']:
        pose=np.array(frame['camera_to_world']);extrinsic=np.eye(4);extrinsic[:3,:3]=pose[:,:3].T;extrinsic[:3,3]=-pose[:,:3].T@pose[:,3]
        depth=np.load(folder/f'{frame["stem"]}_depth.npy');depths.append(depth)
        color=o3d.io.read_image(str(folder/f'{frame["stem"]}_rgb.png'))
        rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(color,o3d.geometry.Image(depth),depth_scale=1.,depth_trunc=20.,convert_rgb_to_intensity=False)
        intrinsics=o3d.camera.PinholeCameraIntrinsic(frame['width'],frame['height'],K[0,0],K[1,1],K[0,2],K[1,2])
        volume.integrate(rgbd,intrinsics,extrinsic)
    cloud=volume.extract_point_cloud();points=np.asarray(cloud.points).copy();colors=np.rint(np.asarray(cloud.colors)*255).astype(np.uint8)
    support=np.zeros(len(points),np.int32)
    for frame,depth in zip(manifest['frames'],depths):
        pose=np.array(frame['camera_to_world']);camera=(points-pose[:,3])@pose[:,:3]
        projected=camera@K.T;uv=projected[:,:2]/np.maximum(projected[:,2,None],1e-8);pixels=np.rint(uv).astype(int)
        inside=(camera[:,2]>.05)&(pixels[:,0]>=0)&(pixels[:,0]<frame['width'])&(pixels[:,1]>=0)&(pixels[:,1]<frame['height'])
        ids=np.flatnonzero(inside);u,v=pixels[ids].T;observed=depth[v,u]
        match=(observed>0)&(abs(observed-camera[ids,2])<(.025+.015*camera[ids,2]))
        support[ids[match]]+=1
    accepted=support>=2;np.savez_compressed(OUT/'tsdf_cloud.npz',xyz=points[accepted],rgb=colors[accepted],support=support[accepted])
    report=dict(status='fused_candidate',source='Final MASt3R keyframe geometry; no independent depth model',keyframes=len(depths),
        voxel=.015,truncation=.06,confidence_threshold=1.5,minimum_depth_support_views=2,
        extracted_surface_points=len(points),supported_surface_points=int(accepted.sum()),elapsed_seconds=time.monotonic()-started,
        no_new_surfaces_invented=True,metric_accuracy_validated=False)
    (OUT/'tsdf_result.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=OUT);args=parser.parse_args();OUT=args.output.resolve();main()
