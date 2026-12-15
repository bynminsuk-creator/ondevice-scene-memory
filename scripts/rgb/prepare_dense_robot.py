"""Reuse the previous mobile robot and choose a supported clear mesh segment."""
import json
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'dense_scene_mesh'


def main():
    old=Path('/home/aaron/Desktop/Semantic-Mapping-Mesh/gazebo/models/mapping_robot')
    shutil.copytree(old,OUT/'gazebo/models/mapping_robot',dirs_exist_ok=True)
    collision=o3d.io.read_triangle_mesh(str(OUT/'gazebo/models/iphone_classroom/meshes/collision.stl'))
    mesh=o3d.io.read_triangle_mesh(str(OUT/'mesh/visual.ply'));points=np.asarray(mesh.vertices)
    floor=points[(points[:,2]>-.08)&(points[:,2]<.07),:2]
    if len(floor)<1000:raise ValueError('Observed floor support missing')
    lo=points[:,:2].min(0);hi=points[:,:2].max(0);resolution=.05
    xs=np.arange(lo[0],hi[0]+resolution,resolution);ys=np.arange(lo[1],hi[1]+resolution,resolution)
    xx,yy=np.meshgrid(xs,ys);xy=np.column_stack((xx.ravel(),yy.ravel()))
    distance_to_floor,_=cKDTree(floor).query(xy,workers=4)
    scene=o3d.t.geometry.RaycastingScene();scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(collision))
    clearance=np.full(len(xy),np.inf)
    for height in [.08,.17,.28,.38]:
        query=np.column_stack((xy,np.full(len(xy),height))).astype(np.float32)
        clearance=np.minimum(clearance,scene.compute_distance(o3d.core.Tensor(query)).numpy())
    free=((distance_to_floor<.12)&(clearance>.29)).reshape(xx.shape)
    # Find a straight observed corridor, then stay away from both endpoints.
    segments=[]
    for axis in (0,1):
        grid=free if axis==0 else free.T
        for fixed,row in enumerate(grid):
            edges=np.diff(np.r_[False,row,False].astype(int));starts=np.where(edges==1)[0];ends=np.where(edges==-1)[0]
            for start,end in zip(starts,ends):
                if (end-start)*resolution>=1.4:segments.append((end-start,axis,fixed,start,end))
    if not segments:raise ValueError('No 1.4-unit observed corridor with robot clearance')
    _,axis,fixed,start,end=max(segments)
    first=start+int(.35/resolution);last=min(end-int(.35/resolution)-1,first+int(1./resolution))
    a=np.array([xs[first],ys[fixed]]) if axis==0 else np.array([xs[fixed],ys[first]])
    b=np.array([xs[last],ys[fixed]]) if axis==0 else np.array([xs[fixed],ys[last]])
    yaw=float(np.arctan2(*(b-a)[::-1]));config=dict(start=[*a,.02,yaw],goal=b.tolist(),
        corridor_length=float(np.linalg.norm(b-a)),clearance_threshold=.29,observed_floor_max_gap=.12,
        robot_source=str(old),robot_model_unchanged=True,metric_scale_measured=False,
        scope='Finite speed-command demonstration in observed clear segment; Nav2 and physical scale are not validated')
    (OUT/'robot_config.json').write_text(json.dumps(config,indent=2))
    np.savez_compressed(OUT/'clearance_grid.npz',free=free,clearance=clearance.reshape(xx.shape),xs=xs,ys=ys)
    tree=ET.parse(OUT/'gazebo/office.world');world=tree.getroot().find('world');world.set('name','iphone_classroom_world')
    # Inline both model descriptions: asset URIs still resolve via model path.
    for include in world.findall('include'):world.remove(include)
    environment=ET.parse(OUT/'gazebo/models/iphone_classroom/model.sdf').getroot().find('model');world.append(environment)
    robot=ET.parse(OUT/'gazebo/models/mapping_robot/model.sdf').getroot().find('model')
    robot.find('pose').text=' '.join(str(v) for v in [*a,.02,0,0,yaw]);world.append(robot)
    plugin=ET.SubElement(world,'plugin',name='state',filename='libgazebo_ros_state.so');ET.SubElement(plugin,'update_rate').text='30'
    center=(mesh.get_min_bound()+mesh.get_max_bound())/2;span=max(mesh.get_max_bound()-mesh.get_min_bound())
    eye=center+np.array([.65,-.7,.65])*span;direction=center-eye
    camera=[*eye,0,float(np.arctan2(-direction[2],np.linalg.norm(direction[:2]))),float(np.arctan2(direction[1],direction[0]))]
    gui=ET.SubElement(world,'gui',fullscreen='0');cam=ET.SubElement(gui,'camera',name='user_camera');ET.SubElement(cam,'pose').text=' '.join(str(v) for v in camera);ET.SubElement(cam,'view_controller').text='orbit'
    ET.indent(tree);tree.write(OUT/'gazebo/robot.world',encoding='unicode',xml_declaration=True)
    print(json.dumps(config,indent=2),flush=True)


if __name__=='__main__':main()
