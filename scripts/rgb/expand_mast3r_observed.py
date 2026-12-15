"""Fill observed gaps with RGB-registered, multi-view-supported TSDF surfaces."""
import json,shutil,struct,time
from pathlib import Path
import numpy as np,open3d as o3d
from scipy.spatial import cKDTree
from native_cloud import read_cloud_arrays

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'mast3r_full';PREVIOUS=ROOT/'mast3r_pilot/memory'


def main():
    started=time.monotonic();folder=OUT/'registered_inputs';manifest=json.loads((folder/'manifest.json').read_text());K=np.array(manifest['K'])
    volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=.015,sdf_trunc=.06,color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    depths=[];images=[]
    for frame in manifest['frames']:
        depth=np.load(folder/f'{frame["stem"]}_depth.npy');image=o3d.io.read_image(str(folder/f'{frame["stem"]}_rgb.png'))
        depths.append(depth);images.append(np.asarray(image).copy());pose=np.array(frame['camera_to_world'])
        extrinsic=np.eye(4);extrinsic[:3,:3]=pose[:,:3].T;extrinsic[:3,3]=-pose[:,:3].T@pose[:,3]
        rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(image,o3d.geometry.Image(depth),depth_scale=1.,depth_trunc=20.,convert_rgb_to_intensity=False)
        intrinsics=o3d.camera.PinholeCameraIntrinsic(frame['width'],frame['height'],K[0,0],K[1,1],K[0,2],K[1,2])
        volume.integrate(rgbd,intrinsics,extrinsic)
    cloud=volume.extract_point_cloud();points=np.asarray(cloud.points).copy();colors=np.rint(np.asarray(cloud.colors)*255).astype(np.uint8)
    base,base_rgb=read_cloud_arrays(PREVIOUS);dist,_=cKDTree(base).query(points,workers=4)
    outside=(dist>.15)&(np.abs(points).max(1)<32.7);points=points[outside];colors=colors[outside]
    support=np.zeros(len(points),np.int32);first_ray=np.zeros_like(points);maximum_parallax=np.zeros(len(points))
    for frame,depth,image in zip(manifest['frames'],depths,images):
        pose=np.array(frame['camera_to_world']);camera=(points-pose[:,3])@pose[:,:3]
        uv=(camera@K.T);uv=uv[:,:2]/np.maximum(uv[:,2,None],1e-8);pixels=np.rint(uv).astype(int)
        visible=(camera[:,2]>.05)&(pixels[:,0]>=0)&(pixels[:,0]<frame['width'])&(pixels[:,1]>=0)&(pixels[:,1]<frame['height'])
        ids=np.flatnonzero(visible);u,v=pixels[ids].T;observed=depth[v,u]
        good=(observed>0)&(abs(observed-camera[ids,2])<(.025+.015*camera[ids,2]))
        good&=np.mean(abs(colors[ids].astype(float)-image[v,u].astype(float)),axis=1)<45
        ids=ids[good];direction=points[ids]-pose[:,3];direction/=np.maximum(np.linalg.norm(direction,axis=1)[:,None],1e-8)
        first=support[ids]==0;first_ray[ids[first]]=direction[first]
        angle=np.degrees(np.arccos(np.clip(np.sum(first_ray[ids]*direction,axis=1),-1,1)))
        maximum_parallax[ids]=np.maximum(maximum_parallax[ids],angle);support[ids]+=1
    keep=support>=2;points,colors,support,maximum_parallax=points[keep],colors[keep],support[keep],maximum_parallax[keep]
    _,indices=np.unique(np.floor(points/.015).astype(np.int32),axis=0,return_index=True)
    points,colors,support,maximum_parallax=points[indices],colors[indices],support[indices],maximum_parallax[indices]
    if len(points)<100:raise ValueError('No sufficient supported gap observations to publish')
    np.savez_compressed(OUT/'added_observed_points.npz',xyz=points,rgb=colors,support=support,maximum_parallax_degrees=maximum_parallax)
    dest=OUT/'memory_expanded';shutil.copytree(PREVIOUS,dest,dirs_exist_ok=True)
    view=json.loads((PREVIOUS/'view.json').read_text());sub=view['scene_points']['submap'];old_rows=json.loads(json.dumps(sub['list']));index=max(row[0] for row in old_rows)+1
    # Native viewer camera follow expects a 3x3 matrix. Normalize only this
    # comparison's serialization; the existing rotation values are identical.
    view['cam']['R']=np.array(view['cam']['R']).reshape(3,3).tolist()
    for start in range(0,len(points),80000):
        xyz=np.rint(points[start:start+80000]*1000).astype('<i2');rgb=colors[start:start+80000]
        (dest/sub['dir']/f'c{index}.bin').write_bytes(struct.pack('<I',len(xyz))+xyz.tobytes()+rgb.tobytes())
        sub['list'].append([index,1,len(xyz),1,0,0,0,1,0,0,0,1,0,0,0]);index+=1
    sub['n']+=len(points);sub['chunks']=len(sub['list']);sub['run']=int(time.time()*1e6);view['scene_points']['run']=sub['run']
    (dest/'view.json').write_text(json.dumps(view,separators=(',',':')))
    for row in old_rows:
        relative=Path(sub['dir'])/f'c{row[0]}.bin'
        if (dest/relative).read_bytes()!=(PREVIOUS/relative).read_bytes():raise ValueError('Existing point chunk changed')
    for filename in ['poses_map.txt','poses_est.txt']:
        if (dest/filename).read_bytes()!=(PREVIOUS/filename).read_bytes():raise ValueError('Existing camera path changed')
    recovered,recovered_rgb=read_cloud_arrays(dest)
    if not np.array_equal(recovered[:len(base)],base) or not np.array_equal(recovered_rgb[:len(base)],base_rgb):raise ValueError('Existing cloud changed')
    result=dict(status='observed_gap_expansion_comparison',baseline_points=len(base),added_points=len(points),total_points=len(recovered),
        accepted_new_depth_views=len(depths),source_frame_times=[frame['time'] for frame in manifest['frames']],
        previous_points_and_colors_unchanged=True,previous_native_chunks_unchanged=True,previous_camera_path_unchanged=True,
        minimum_existing_point_separation=.15,minimum_depth_and_RGB_support_views=2,voxel=.015,TSDF_truncation=.06,
        parallax_median_degrees=float(np.median(maximum_parallax)),added_points_parallax_above_2_degrees=int((maximum_parallax>=2).sum()),
        elapsed_seconds=time.monotonic()-started,depth_source='MASt3R observed RGB pointmaps, per-frame scale anchored to independent RGB SfM feature depths',
        pose_source='Existing RGB SfM camera poses; global SLAM drift is not used as a continuous trajectory',
        full_SLAM_tracking_interrupted=True,sensor_depth=False,imu=False,no_common_table_height_prior=True,
        mesh_generated=False,metric_accuracy_validated=False,adopted_as_default=False,native_memory=str(dest),
        comparison_viewer='http://127.0.0.1:8122',report_url='http://127.0.0.1:8121/report.html',
        limits=['Low parallax additions have greater depth uncertainty','Unseen surfaces and thin legs remain incomplete',
                'The chosen original 100-frame baseline remains unchanged at port 8096'])
    (OUT/'expansion_result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
