"""Render native TSDF point maps from identical source camera viewpoints.

Coverage measures rendered support, not ground-truth surface completeness.
"""
import json
import struct
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'rgb_adapter_5fps/comparison';OUT.mkdir(exist_ok=True)
VARIANTS={
    '2fps':ROOT/'rgb_adapter_2fps/memory',
    '5fps_raw':ROOT/'rgb_adapter_5fps/memory_raw',
    '5fps_temporal':ROOT/'rgb_adapter_5fps/memory_temporal',
}
inputs=json.loads((ROOT/'rgb_adapter_2fps/inputs.json').read_text())['frames']


def read_cloud(folder):
    view=json.loads((folder/'view.json').read_text());sub=view['scene_points']['submap']
    points=[];colors=[]
    for row in sub['list']:
        blob=(folder/sub['dir']/f'c{row[0]}.bin').read_bytes()
        n=struct.unpack_from('<I',blob)[0]
        if len(blob)!=4+9*n:raise ValueError('Native chunk size does not match its point count')
        if not n:continue
        xyz=np.frombuffer(blob,dtype='<i2',count=n*3,offset=4).reshape(n,3).astype(np.float64)/1000
        rgb=np.frombuffer(blob,dtype=np.uint8,count=n*3,offset=4+n*6).reshape(n,3)
        rotation=np.array(row[3:12]).reshape(3,3);translation=np.array(row[12:15])
        points.append(xyz@rotation.T+translation);colors.append(rgb)
    points=np.concatenate(points);colors=np.concatenate(colors)
    if len(points)!=sub['n']:raise ValueError('Native view point count mismatch')
    cloud=o3d.geometry.PointCloud();cloud.points=o3d.utility.Vector3dVector(points)
    cloud.colors=o3d.utility.Vector3dVector(colors.astype(float)/255)
    return cloud


poses={k:np.loadtxt(v/'poses_map.txt') for k,v in VARIANTS.items()}
available=[f for f in inputs if all(np.min(np.abs(p[:,0]-f['time']))<1e-4 for p in poses.values())]
selected=[]
for target in [64,66,68,70,72,74]:
    f=min(available,key=lambda f:abs(f['time']-target))
    if f['name'] not in {r['name'] for r in selected}:selected.append(f)
renderer=o3d.visualization.rendering.OffscreenRenderer(1280,720)
renderer.scene.set_background([.08,.09,.11,1.])
material=o3d.visualization.rendering.MaterialRecord();material.shader='defaultUnlit';material.point_size=2.
metrics=[]
for variant,folder in VARIANTS.items():
    cloud=read_cloud(folder)
    o3d.io.write_point_cloud(str(OUT/f'{variant}.ply'),cloud)
    renderer.scene.clear_geometry();renderer.scene.add_geometry('native_tsdf',cloud,material)
    for f in selected:
        p=poses[variant][np.argmin(abs(poses[variant][:,0]-f['time']))]
        rot=Rotation.from_quat(p[4:8]).as_matrix();center=p[1:4]
        extrinsic=np.eye(4);extrinsic[:3,:3]=rot.T;extrinsic[:3,3]=-rot.T@center
        fx,fy,cx,cy=f['k'];k=np.array([[2*fx,0,2*cx],[0,2*fy,2*cy],[0,0,1.]])
        renderer.setup_camera(k,extrinsic,1280,720)
        image=np.asarray(renderer.render_to_image())[:,:,:3].copy()
        z=np.asarray(renderer.render_to_depth_image(z_in_view_space=True))
        valid=np.isfinite(z)&(z>0)
        source=np.asarray(Image.open(ROOT/'rgb_adapter_2fps/rgb'/f['name']).resize((1280,720)))
        white=(source.min(axis=2)>190)&((source.max(axis=2).astype(int)-source.min(axis=2))<30)
        red=(source[:,:,0]>70)&(source[:,:,0]>1.4*source[:,:,1])&(source[:,:,0]>1.3*source[:,:,2])
        color_ok=np.mean(abs(image.astype(float)-source.astype(float)),axis=2)<40
        metrics.append(dict(variant=variant,name=f['name'],time=f['time'],
            rendered_support_fraction=float(valid.mean()),
            white_rgb_region_support=float((valid&white).sum()/max(1,white.sum())),
            red_rgb_region_support=float((valid&red).sum()/max(1,red.sum())),
            color_consistent_support=float((valid&color_ok).mean())))
        Image.fromarray(image).save(OUT/f'{variant}_{Path(f["name"]).stem}.png')
        print(variant,f['name'],metrics[-1],flush=True)
for f in selected:
    sheet=Image.new('RGB',(2560,1530),'#171b22');draw=ImageDraw.Draw(sheet)
    source=Image.open(ROOT/'rgb_adapter_2fps/rgb'/f['name']).resize((1280,720))
    sheet.paste(source,(0,45));draw.text((16,15),f'Source RGB: {f["time"]:.2f}s',fill='white')
    for variant,xy,title in [
        ('2fps',(1280,45),'2 fps baseline: native point map'),
        ('5fps_raw',(0,810),'5 fps: same native mapping settings'),
        ('5fps_temporal',(1280,810),'5 fps + pose-aware temporal depth consistency')]:
        sheet.paste(Image.open(OUT/f'{variant}_{Path(f["name"]).stem}.png'),xy)
        draw.text((xy[0]+16,xy[1]-30),title+'; dark = missing surface',fill='white')
    sheet.save(OUT/f'compare_{Path(f["name"]).stem}.jpg',quality=94)
summary={}
for variant in VARIANTS:
    rows=[r for r in metrics if r['variant']==variant]
    summary[variant]={key:float(np.mean([r[key] for r in rows])) for key in
        ['rendered_support_fraction','white_rgb_region_support','red_rgb_region_support','color_consistent_support']}
report=dict(point_size_pixels=2,resolution=[1280,720],fixed_source_views=len(selected),
    frames=[dict(name=f['name'],time=f['time']) for f in selected],summary=summary,per_view=metrics,
    interpretation='Rendered support and color agreement only. RGB color regions are not ground-truth object masks; point visibility is not validated surface accuracy.')
(OUT/'coverage_comparison.json').write_text(json.dumps(report,indent=2))
print('COMPLETE',json.dumps(summary),flush=True)
