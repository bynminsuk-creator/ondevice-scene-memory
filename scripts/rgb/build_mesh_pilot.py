"""Build a partial Gazebo environment from observed planes and RGB rectangles.

This is explicitly a structural approximation, not a dense ground-truth scan.
Three accepted tabletops keep their full RGB-derived 3D orientation. Thickness,
four vertical legs and continuity of the floor are declared modeling priors.
"""
import argparse
import copy
import hashlib
import json
import shutil
import struct
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import open3d as o3d
from scipy.spatial import ConvexHull,cKDTree
from scipy.spatial.transform import Rotation

from native_cloud import read_cloud_arrays,native_shift

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'mesh_pilot'


def box_mesh(center,rotation,size):
    size=np.asarray(size,float);rotation=np.asarray(rotation,float);center=np.asarray(center,float)
    if not np.all(size>0):raise ValueError('Non-positive box dimensions')
    if not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-7) or np.linalg.det(rotation)<.999999:
        raise ValueError('Improper box rotation')
    mesh=o3d.geometry.TriangleMesh.create_box(*size)
    mesh.translate(-size/2);mesh.rotate(rotation,center=(0,0,0));mesh.translate(center)
    return mesh


def polygon_slab(polygon,top,thickness):
    polygon=np.asarray(polygon,float)
    area=.5*np.sum(polygon[:,0]*np.roll(polygon[:,1],-1)-polygon[:,1]*np.roll(polygon[:,0],-1))
    if area<=0 or thickness<=0:raise ValueError('Slab needs a CCW polygon and positive thickness')
    n=len(polygon);vertices=np.vstack((np.column_stack((polygon,np.full(n,top-thickness))),
                                    np.column_stack((polygon,np.full(n,top)))))
    faces=[]
    for i in range(1,n-1):faces.extend([[0,i+1,i],[n,n+i,n+i+1]])
    for i in range(n):
        j=(i+1)%n;faces.extend([[i,j,j+n],[i,j+n,i+n]])
    mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),o3d.utility.Vector3iVector(faces))
    return mesh


def upright_plane(xyz,threshold=.03):
    xy=np.asarray(xyz)[:,:2];rng=np.random.default_rng(5);best=None
    if len(xy)>12000:xy=xy[rng.choice(len(xy),12000,False)]
    for _ in range(500):
        a,b=xy[rng.choice(len(xy),2,False)];edge=b-a
        if np.linalg.norm(edge)<.15:continue
        normal=np.array([-edge[1],edge[0]])/np.linalg.norm(edge)
        mask=np.abs((xy-a)@normal)<threshold
        if best is None or mask.sum()>best[0]:best=(mask.sum(),mask)
    if best is None or best[0]<100:raise ValueError('No supported upright plane')
    points=xy[best[1]];center=points.mean(0);_,_,vectors=np.linalg.svd(points-center,full_matrices=False)
    normal=vectors[-1]
    if normal[0]<0:normal=-normal
    return normal,-float(normal@center),dict(fit_points=len(xy),inliers=int(best[0]),
        inlier_ratio=float(best[0]/len(xy)),absolute_residual_p90=float(np.percentile(np.abs(xy@normal-normal@center),90)))


def signed_volume(mesh):
    v=np.asarray(mesh.vertices);a,b,c=v[np.asarray(mesh.triangles)].transpose(1,0,2)
    return float(np.einsum('ij,ij->i',a,np.cross(b,c)).sum()/6)


def write_obj(path,mesh):
    color=np.asarray(mesh.vertex_colors).mean(0) if mesh.has_vertex_colors() else np.array([.75,.75,.75])
    path.with_suffix('.mtl').write_text('newmtl pilot_material\nKa 1 1 1\nKd '+' '.join(f'{v:.6f}' for v in color)+'\nKs 0 0 0\nd 1\nillum 2\n')
    lines=['# RGB-derived structural approximation; estimated scale',f'mtllib {path.stem}.mtl','usemtl pilot_material']
    lines.extend('v '+' '.join(f'{x:.9f}' for x in v) for v in np.asarray(mesh.vertices))
    lines.extend('f '+' '.join(str(int(i)+1) for i in f) for f in np.asarray(mesh.triangles))
    path.write_text('\n'.join(lines)+'\n')


def write_glb(path,mesh):
    """Standards-compliant GLB with an actual BIN chunk (Assimp round-trip)."""
    mesh.compute_vertex_normals()
    arrays=[np.asarray(mesh.vertices,dtype='<f4'),np.asarray(mesh.vertex_normals,dtype='<f4'),
            np.asarray(mesh.vertex_colors,dtype='<f4'),np.asarray(mesh.triangles,dtype='<u4').reshape(-1)]
    buffer=bytearray();views=[];accessors=[]
    for i,array in enumerate(arrays):
        offset=len(buffer);buffer.extend(array.tobytes())
        views.append(dict(buffer=0,byteOffset=offset,byteLength=array.nbytes,target=34963 if i==3 else 34962))
        accessors.append(dict(bufferView=i,componentType=5125 if i==3 else 5126,count=len(array),
            type='SCALAR' if i==3 else 'VEC3'))
        if i in (0,3):
            accessors[-1].update(min=[int(array.min())] if i==3 else array.min(0).tolist(),
                                  max=[int(array.max())] if i==3 else array.max(0).tolist())
    document=dict(asset=dict(version='2.0',generator='RGB structural mesh pilot'),scene=0,scenes=[dict(nodes=[0])],nodes=[dict(mesh=0)],
        buffers=[dict(byteLength=len(buffer))],bufferViews=views,accessors=accessors,
        materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[1,1,1,1],metallicFactor=0.,roughnessFactor=.85))],
        meshes=[dict(primitives=[dict(attributes=dict(POSITION=0,NORMAL=1,COLOR_0=2),indices=3,material=0,mode=4)])])
    encoded=json.dumps(document,separators=(',',':'),allow_nan=False).encode();encoded+=b' '*((-len(encoded))%4)
    buffer.extend(b'\0'*((-len(buffer))%4));length=12+8+len(encoded)+8+len(buffer)
    path.write_bytes(struct.pack('<III',0x46546c67,2,length)+struct.pack('<II',len(encoded),0x4e4f534a)+encoded+
                     struct.pack('<II',len(buffer),0x004e4942)+buffer)


def append(parent,tag,value=None,**attributes):
    node=ET.SubElement(parent,tag,attributes)
    if value is not None:node.text=str(value)
    return node


def write_sdf(folder,parts,world_camera):
    sdf=ET.Element('sdf',version='1.6');model=append(sdf,'model',name='rgb_mesh_pilot')
    append(model,'static','true');link=append(model,'link',name='environment')
    for part in parts:
        visual=append(link,'visual',name=part['name']+'_visual');geometry=append(visual,'geometry')
        mesh=append(geometry,'mesh');append(mesh,'uri',f'model://rgb_mesh_pilot/meshes/{part["name"]}.obj')
        material=append(visual,'material');color=' '.join(str(v) for v in part['color'])+' 1'
        append(material,'ambient',color);append(material,'diffuse',color)
        collision=append(link,'collision',name=part['name']+'_collision')
        geometry=append(collision,'geometry')
        if part['kind']=='box':
            rpy=Rotation.from_matrix(np.array(part['rotation'])).as_euler('xyz')
            append(collision,'pose',' '.join(f'{x:.10f}' for x in [*part['center'],*rpy]))
            box=append(geometry,'box');append(box,'size',' '.join(f'{x:.10f}' for x in part['size']))
        else:
            mesh=append(geometry,'mesh');append(mesh,'uri',f'model://rgb_mesh_pilot/meshes/{part["name"]}.stl')
        surface=append(collision,'surface');friction=append(surface,'friction');ode=append(friction,'ode')
        append(ode,'mu',.8);append(ode,'mu2',.8)
    ET.indent(sdf);ET.ElementTree(sdf).write(folder/'model.sdf',encoding='unicode',xml_declaration=True)
    config=ET.Element('model');append(config,'name','RGB mesh pilot');append(config,'version','1.0')
    append(config,'sdf','model.sdf',version='1.6');append(config,'description','Partial floor, observed wall patch and three RGB-derived tabletops; legs and thickness are approximations; scale is unmeasured.')
    ET.indent(config);ET.ElementTree(config).write(folder/'model.config',encoding='unicode',xml_declaration=True)
    world_sdf=ET.Element('sdf',version='1.6');world=append(world_sdf,'world',name='rgb_mesh_pilot_world')
    append(world,'gravity','0 0 -9.81');physics=append(world,'physics',name='ode',type='ode')
    append(physics,'max_step_size',.001);append(physics,'real_time_update_rate',1000)
    scene=append(world,'scene');append(scene,'ambient','.65 .65 .65 1');append(scene,'background','.18 .21 .26 1');append(scene,'shadows','true')
    light=append(world,'light',name='pilot_light',type='directional');append(light,'pose','0 0 5 0 0 0')
    append(light,'diffuse','.9 .9 .9 1');append(light,'specular','.1 .1 .1 1');append(light,'direction','-.4 -.3 -1');append(light,'cast_shadows','true')
    world.append(copy.deepcopy(model))
    gui=append(world,'gui',fullscreen='0');camera=append(gui,'camera',name='user_camera');append(camera,'pose',' '.join(f'{x:.6f}' for x in world_camera))
    append(camera,'view_controller','orbit');append(camera,'projection_type','perspective')
    ET.indent(world_sdf);ET.ElementTree(world_sdf).write(OUT/'pilot.world',encoding='unicode',xml_declaration=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--scale',type=float,default=1.)
    args=parser.parse_args()
    if not .1<args.scale<10:raise ValueError('Unreasonable global scale')
    OUT.mkdir(exist_ok=True);folder=OUT/'models/rgb_mesh_pilot';meshes=folder/'meshes';meshes.mkdir(parents=True,exist_ok=True)
    source=ROOT/'rgb_adapter_refined';adapter=json.loads((source/'adapter_result.json').read_text())
    xyz,rgb=read_cloud_arrays(source/'memory_clean');shift,pose_error=native_shift(source/'memory_clean',adapter);xyz-=shift
    # The same independently inspected wall ROI used by the depth comparison.
    frame=next(f for f in adapter['frames_detail'] if f['name']=='frame_0110.jpg');pose=np.array(frame['camera_to_world'])
    camera=(xyz-pose[:,3])@pose[:,:3];z=camera[:,2];fx,fy,cx,cy=frame['k']
    u=fx*camera[:,0]/np.maximum(z,1e-6)+cx;v=fy*camera[:,1]/np.maximum(z,1e-6)+cy
    white=(rgb.min(1)>100)&(np.ptp(rgb.astype(float),axis=1)<50)
    mask=(z>.3)&(z<5)&(u>150)&(u<590)&(v>40)&(v<190)&white
    normal,d,wall_fit=upright_plane(xyz[mask])
    scene=json.loads((ROOT/'multi_desk/result.json').read_text())
    candidates=[m for m in scene['models'] if m['accepted'] and m['scene_status']=='published']
    selected=sorted(candidates,key=lambda m:abs(np.array(m['center'])[:2]@normal+d))[:3]
    if len(selected)!=3:raise ValueError('Expected three accepted tabletops')
    vertices=np.concatenate([m['rectangle_vertices'] for m in selected]);lo=vertices[:,:2].min(0)-.65;hi=vertices[:,:2].max(0)+.65
    lo[0]=min(lo[0],-d/normal[0]-.22)
    # A leveled floor is an explicit structural prior, fitted to its dominant
    # observed low-height band. The convex footprint includes assumed floor
    # continuity under furniture, but no room boundary or door is invented.
    region=np.all((xyz[:,:2]>=lo)&(xyz[:,:2]<=hi),axis=1)
    floor_candidates=xyz[region&(xyz[:,2]>-.12)&(xyz[:,2]<.15)]
    hist,edges=np.histogram(floor_candidates[:,2],np.arange(-.12,.151,.01));initial=(edges[np.argmax(hist)]+edges[np.argmax(hist)+1])/2
    floor_support=floor_candidates[abs(floor_candidates[:,2]-initial)<.045]
    if len(floor_support)<1000:raise ValueError('Insufficient observed floor support')
    floor_z=float(np.median(floor_support[:,2]));polygon=floor_support[ConvexHull(floor_support[:,:2]).vertices,:2]
    # All imported table corners must be over the supported floor footprint.
    hull=ConvexHull(polygon)
    if np.max(vertices[:,:2]@hull.equations[:,:2].T+hull.equations[:,2])>.02:
        raise ValueError('A tabletop extends beyond the supported floor footprint')
    transform=lambda p:(np.asarray(p)-[0,0,floor_z])*args.scale
    parts=[];combined=o3d.geometry.TriangleMesh()
    def add_part(name,mesh,color,kind='box',**parameters):
        nonlocal combined
        volume=signed_volume(mesh)
        if not mesh.is_watertight() or not mesh.is_edge_manifold() or volume<=1e-9:
            raise ValueError(f'Invalid solid {name}: volume={volume}')
        mesh.paint_uniform_color(color);mesh.compute_vertex_normals();combined+=mesh
        write_obj(meshes/f'{name}.obj',mesh)
        if kind!='box':
            mesh.compute_triangle_normals();o3d.io.write_triangle_mesh(str(meshes/f'{name}.stl'),mesh)
        parts.append(dict(name=name,color=color,kind=kind,volume=volume,vertices=len(mesh.vertices),triangles=len(mesh.triangles),
                          bounds=[mesh.get_min_bound().tolist(),mesh.get_max_bound().tolist()],**parameters))
    floor=polygon_slab(polygon*args.scale,0.,.08*args.scale)
    add_part('observed_floor',floor,[.60,.60,.56],kind='polygon_slab',polygon=(polygon*args.scale).tolist(),top=0.,thickness=.08*args.scale)
    tangent=np.array([-normal[1],normal[0]]);wall_distance=np.abs(xyz[:,:2]@normal+d)
    wall_mask=region&white&(wall_distance<.09)&(xyz[:,2]>floor_z+.10)&(xyz[:,2]<2.4)
    wall_points=xyz[wall_mask];t=wall_points[:,:2]@tangent
    tlo,thi=np.percentile(t,[5,95]);ztop=float(np.percentile(wall_points[:,2],95))
    center_xy=-d*normal+(tlo+thi)/2*tangent
    rotation=np.column_stack(([*tangent,0],[*-normal,0],[0,0,1]))
    center=transform([*center_xy,(floor_z+ztop)/2]);size=np.array([thi-tlo,.08,ztop-floor_z])*args.scale
    add_part('observed_wall_patch',box_mesh(center,rotation,size),[.82,.84,.81],center=center.tolist(),rotation=rotation.tolist(),size=size.tolist(),observed_plane=True)
    table_records=[]
    for model in selected:
        quad=np.array(model['rectangle_vertices']);top=quad.mean(0);a=quad[1]-quad[0];b=quad[3]-quad[0]
        width=np.linalg.norm(a);depth=np.linalg.norm(b);a/=width;b/=depth;n=np.cross(a,b)
        if n[2]<0:b=-b;n=-n
        r=np.column_stack((a,b,n));thickness=.035
        center=transform(top-n*thickness/2);size=np.array([width,depth,thickness])*args.scale
        add_part(model['id']+'_top',box_mesh(center,r,size),[.93,.93,.91],center=center.tolist(),rotation=r.tolist(),size=size.tolist(),source_id=model['id'])
        for index,(x,y) in enumerate([(i*(width/2-.05),j*(depth/2-.05)) for i in [-1,1] for j in [-1,1]]):
            bottom=top+a*x+b*y-n*thickness
            height=bottom[2]-floor_z
            leg_center=transform([bottom[0],bottom[1],floor_z+height/2]);leg_size=np.array([.035,.035,height])*args.scale
            leg_rotation=Rotation.from_euler('z',np.arctan2(a[1],a[0])).as_matrix()
            add_part(f'{model["id"]}_leg_{index}',box_mesh(leg_center,leg_rotation,leg_size),[.29,.31,.32],
                     center=leg_center.tolist(),rotation=leg_rotation.tolist(),size=leg_size.tolist(),inferred_geometry=True)
        table_records.append(dict(id=model['id'],source_rectangle=quad.tolist(),exported_top_vertices=transform(quad).tolist(),
            held_out_median_px=model['held_out_median_px'],held_out_p95_px=model['held_out_p95_px'],
            dimensions_estimated_units=[width,depth],thickness_prior=thickness,inferred_leg_count=4))
    write_glb(OUT/'pilot.glb',combined)
    roundtrip=o3d.io.read_triangle_mesh(str(OUT/'pilot.glb'))
    if len(roundtrip.vertices)!=len(combined.vertices) or len(roundtrip.triangles)!=len(combined.triangles):
        raise ValueError('GLB round-trip failed')
    distance,mapping=cKDTree(np.asarray(combined.vertices)).query(roundtrip.vertices)
    if distance.max()>1e-6:raise ValueError('GLB coordinates changed')
    expected={tuple(sorted(f)) for f in np.asarray(combined.triangles)}
    actual={tuple(sorted(f)) for f in mapping[np.asarray(roundtrip.triangles)]}
    if actual!=expected or abs(signed_volume(roundtrip)-signed_volume(combined))>1e-5:
        raise ValueError('GLB surface topology changed')
    write_obj(OUT/'pilot.obj',combined)
    center=(combined.get_min_bound()+combined.get_max_bound())/2
    eye=center+np.array([4.,-5.,4.])*args.scale;direction=center-eye
    yaw=np.arctan2(direction[1],direction[0]);pitch=np.arctan2(-direction[2],np.linalg.norm(direction[:2]))
    write_sdf(folder,parts,[*eye,0,pitch,yaw])
    np.savez_compressed(OUT/'source_crop.npz',xyz=transform(xyz[region]),rgb=rgb[region])
    (OUT/'geometry.json').write_text(json.dumps(dict(parts=parts,floor_polygon=(polygon*args.scale).tolist(),
        floor_height_in_source=floor_z,global_scale=args.scale,wall_fit=wall_fit,tables=table_records,
        camera_eye=eye.tolist(),camera_target=center.tolist(),source_bounds=[lo.tolist(),hi.tolist()]),indent=2))
    result=dict(status='partial_structural_mesh_pilot',table_ids=[m['id'] for m in selected],mesh_solids=len(parts),
        mesh_vertices=len(combined.vertices),mesh_triangles=len(combined.triangles),source_crop_points=int(region.sum()),
        floor_fit_points=len(floor_support),wall_fit=wall_fit,wall_patch_height=float(ztop-floor_z),
        wall_patch_full_room_height=False,floor_height_in_source=floor_z,global_scale=args.scale,metric_scale_measured=False,
        source=str(source/'memory_clean'),source_view_sha256=hashlib.sha256((source/'memory_clean/view.json').read_bytes()).hexdigest(),
        source_table_scene_sha256=hashlib.sha256((ROOT/'multi_desk/result.json').read_bytes()).hexdigest(),
        source_camera_shift=shift.tolist(),source_pose_residual=pose_error,
        modeling_priors=['level continuous floor within observed convex footprint','upright wall and extension of observed lower patch to floor',
                         'tabletop thickness .035 estimated units','four vertical square legs per desk, width .035, corner inset .05'],
        limits=['partial area only; chairs and other desks omitted','wall patch is not a room enclosure','legs and thickness are approximations',
                'unmeasured world scale; Gazebo treats exported coordinates as meters until scale calibration',
                'camera poses and tabletop reprojection are estimates, not physical ground truth'])
    (OUT/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
