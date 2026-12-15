"""Reuse the previous TUM TSDF / Taubin workflow on RGB-predicted depths.

All observed scene geometry is fused directly. No fitted tabletop rectangles,
box replacements or fabricated legs are read. RGB depth is still an estimate.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import open3d as o3d
from PIL import Image
from scipy.ndimage import maximum_filter,minimum_filter,binary_dilation

from build_mesh_pilot import write_glb

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'dense_scene_mesh'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--depth',default='depth_consistent')
    parser.add_argument('--voxel',type=float,default=.015);args=parser.parse_args()
    OUT.mkdir(exist_ok=True);folder=OUT/'mesh';folder.mkdir(exist_ok=True)
    source=ROOT/'rgb_adapter_refined';adapter=json.loads((source/'adapter_result.json').read_text())
    volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=args.voxel,sdf_trunc=.06,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    started=time.monotonic();details=[];frames=adapter['frames_detail']
    for i,frame in enumerate(frames):
        stem=Path(frame['name']).stem;depth=np.load(source/args.depth/f'{stem}.npy').astype(np.float32)
        invalid=~np.isfinite(depth)|(depth<.2)|(depth>4.);depth[invalid]=0
        high=maximum_filter(depth,size=3);low=minimum_filter(np.where(depth>0,depth,100),size=3)
        edge=(high-low)>(.06+.02*depth);depth[binary_dilation(edge,iterations=1)]=0
        rgb=np.asarray(Image.open(source/'rgb'/frame['name']).convert('RGB')).copy()
        encoded=np.rint(depth*1000).astype(np.uint16)
        image=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(rgb),o3d.geometry.Image(encoded),
            depth_scale=1000,depth_trunc=4.,convert_rgb_to_intensity=False)
        pose=np.eye(4);pose[:3]=np.array(frame['camera_to_world']);fx,fy,cx,cy=frame['k']
        intr=o3d.camera.PinholeCameraIntrinsic(640,360,fx,fy,cx,cy)
        volume.integrate(image,intr,np.linalg.inv(pose))
        details.append(dict(name=frame['name'],time=frame['time'],valid_depth_fraction=float((depth>0).mean())))
        if (i+1)%40==0:print('Integrated',i+1,'/',len(frames),flush=True)
    mesh=volume.extract_triangle_mesh();del volume
    mesh.remove_degenerate_triangles();mesh.remove_duplicated_triangles();mesh.remove_duplicated_vertices();mesh.remove_unreferenced_vertices()
    before=len(mesh.triangles);labels,counts,_=mesh.cluster_connected_triangles()
    counts=np.asarray(counts);mesh.remove_triangles_by_mask(counts[np.asarray(labels)]<100);mesh.remove_unreferenced_vertices()
    points=np.asarray(mesh.vertices);low=points[(points[:,2]>-.12)&(points[:,2]<.15),2]
    if len(low)<1000:raise ValueError('No observed low floor band for a level simulation floor')
    hist,edges=np.histogram(low,np.arange(-.12,.151,.01));height=(edges[np.argmax(hist)]+edges[np.argmax(hist)+1])/2
    floor_z=float(np.median(low[abs(low-height)<.04]));A=np.eye(4);A[2,3]=-floor_z;mesh.transform(A);mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(folder/'tsdf_raw.ply'),mesh)
    smooth=mesh.filter_smooth_taubin(number_of_iterations=3,filter_scope=o3d.geometry.FilterScope.Vertex);smooth.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(folder/'tsdf_smooth.ply'),smooth)
    visual=smooth.simplify_quadric_decimation(250000);visual.remove_unreferenced_vertices();visual.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(folder/'visual.ply'),visual);write_glb(OUT/'scene.glb',visual)
    collision=o3d.geometry.TriangleMesh(smooth)
    collision.remove_vertices_by_mask(np.asarray(collision.vertices)[:,2]<.06)
    collision=collision.simplify_quadric_decimation(50000);collision.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(folder/'collision.stl'),collision)
    loaded=o3d.io.read_triangle_mesh(str(OUT/'scene.glb'))
    if len(loaded.triangles)!=len(visual.triangles):raise ValueError('GLB read-back failed')
    if not np.allclose(loaded.get_min_bound(),visual.get_min_bound(),atol=1e-5):raise ValueError('GLB changed coordinates')
    np.savetxt(folder/'map_alignment.txt',A)
    old=Path('/home/aaron/Desktop/Semantic-Mapping-Mesh')
    report=dict(status='dense_RGB_TSDF_mesh',input_frames=len(frames),input_depth=args.depth,input_rgb=str(source/'rgb'),
        estimated_depth=True,depth_sensor=False,imu=False,metric_scale_measured=False,
        previous_project=str(old),previous_tsdf_script_sha256=hashlib.sha256((old/'build_tsdf.py').read_bytes()).hexdigest(),
        method='One global Open3D TSDF, depth-edge suppression, <100-triangle fragment removal, Taubin 3 iterations, quadric decimation',
        primitives_replacing_furniture=False,rectangle_models_used=False,legs_fabricated=False,
        voxel_estimated_units=args.voxel,truncation_estimated_units=.06,max_depth_estimated_units=4.,
        floor_z_in_original_world=floor_z,world_transform=A.tolist(),
        pre_component_filter_triangles=before,raw_triangles=len(mesh.triangles),visual_triangles=len(visual.triangles),
        collision_triangles=len(collision.triangles),raw_vertices=len(mesh.vertices),
        bounds=[visual.get_min_bound().tolist(),visual.get_max_bound().tolist()],watertight=visual.is_watertight(),
        integration_seconds=time.monotonic()-started,
        limits=['RGB-predicted depth can retain overlaps and warped surfaces','Unobserved faces are not reconstructed',
                'Physical metric scale is unmeasured','Simulation support floor is a separate planar approximation'],frames=details)
    (OUT/'mesh_result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='frames'},indent=2),flush=True)


if __name__=='__main__':main()
