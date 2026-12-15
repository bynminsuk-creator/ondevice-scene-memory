"""Compare pilot and full-video native maps from identical original RGB cameras.

All maps are put in the adapter's common gauge after checking the native
application's floor-origin translation. Support is a display diagnostic, not
ground-truth completeness or measured metric accuracy.
"""
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw

from native_cloud import read_cloud_arrays, native_shift

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'rgb_adapter_full5fps'
DEST = OUT / 'comparison'
DEST.mkdir(exist_ok=True)
VARIANTS = {
    'pilot_20s_depth4': ROOT / 'rgb_adapter_5fps/memory_temporal',
    'full_depth4': OUT / 'memory_temporal',
    'full_depth6': OUT / 'memory_temporal_depth6',
}
adapter = json.loads((OUT / 'adapter_result.json').read_text())
frames = adapter['frames_detail']
originals = [f for f in frames if f['name'].startswith('frame_')]
selected = []
for time in [5, 15, 30, 35, 40, 45, 50, 65, 75]:
    f = min(originals, key=lambda f:abs(f['time']-time))
    if f['name'] not in {r['name'] for r in selected}:
        selected.append(f)
renderer = o3d.visualization.rendering.OffscreenRenderer(1280, 720)
renderer.scene.set_background([.08,.09,.11,1.])
material = o3d.visualization.rendering.MaterialRecord()
material.shader = 'defaultUnlit'
material.point_size = 2.
metrics, clouds = [], {}
for variant, folder in VARIANTS.items():
    result_dir = folder.parent
    run_adapter = json.loads((result_dir / 'adapter_result.json').read_text())
    xyz, rgb = read_cloud_arrays(folder)
    shift, residual = native_shift(folder, run_adapter)
    xyz -= shift
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(xyz)
    cloud.colors = o3d.utility.Vector3dVector(rgb.astype(float)/255)
    o3d.io.write_point_cloud(str(DEST / f'{variant}.ply'), cloud)
    clouds[variant] = dict(points=len(xyz), native_origin_shift=shift.tolist(),
        native_origin_shift_residual=residual, bounds_min=xyz.min(0).tolist(), bounds_max=xyz.max(0).tolist())
    renderer.scene.clear_geometry()
    renderer.scene.add_geometry('native_map', cloud, material)
    for f in selected:
        tf = np.array(f['camera_to_world'])
        extrinsic = np.eye(4)
        extrinsic[:3,:3] = tf[:,:3].T
        extrinsic[:3,3] = -tf[:,:3].T @ tf[:,3]
        fx,fy,cx,cy = f['k']
        k = np.array([[2*fx,0,2*cx],[0,2*fy,2*cy],[0,0,1.]])
        renderer.setup_camera(k, extrinsic, 1280, 720)
        image = np.asarray(renderer.render_to_image())[:,:,:3].copy()
        depth = np.asarray(renderer.render_to_depth_image(z_in_view_space=True))
        valid = np.isfinite(depth) & (depth > 0)
        source = np.asarray(Image.open(OUT/'rgb'/f['name']).resize((1280,720)))
        white = (source.min(2)>190) & ((source.max(2).astype(int)-source.min(2))<30)
        red = (source[:,:,0]>70) & (source[:,:,0]>1.4*source[:,:,1]) & (source[:,:,0]>1.3*source[:,:,2])
        samples = np.load(OUT/'samples'/f'{Path(f["name"]).stem}.npy')
        uv = np.rint(samples[:,:2]*2).astype(int)
        inside = (uv[:,0]>=0)&(uv[:,0]<1280)&(uv[:,1]>=0)&(uv[:,1]<720)
        uv, samples = uv[inside], samples[inside]
        observed_z = depth[uv[:,1],uv[:,0]]
        expected_z = samples[:,2]*adapter['world_scale_from_sfm']
        supported = np.isfinite(observed_z)&(observed_z>0)&(expected_z>.2)
        relative_error = np.abs(observed_z[supported]/expected_z[supported]-1)
        metrics.append(dict(variant=variant, name=f['name'], time=f['time'],
            rendered_support=float(valid.mean()),
            white_region_support=float((valid & white).sum()/max(1,white.sum())),
            red_region_support=float((valid & red).sum()/max(1,red.sum())),
            rendered_rgb_track_samples=int(supported.sum()),
            median_relative_residual_to_rgb_geometry=float(np.median(relative_error)) if len(relative_error) else None,
            p90_relative_residual_to_rgb_geometry=float(np.percentile(relative_error,90)) if len(relative_error) else None))
        Image.fromarray(image).save(DEST/f'{variant}_{Path(f["name"]).stem}.png')
        print(variant, f['name'], metrics[-1], flush=True)
for f in selected:
    sheet = Image.new('RGB', (2560,1530), '#171b22')
    draw = ImageDraw.Draw(sheet)
    sheet.paste(Image.open(OUT/'rgb'/f['name']).resize((1280,720)), (0,45))
    draw.text((16,15), f'Source RGB {f["time"]:.2f}s', fill='white')
    for variant,xy,title in [
        ('pilot_20s_depth4',(1280,45),'Previous: last 20 s, depth limit 4'),
        ('full_depth4',(0,810),'Full registered video, depth limit 4'),
        ('full_depth6',(1280,810),'Same full registered video, depth limit 6')]:
        sheet.paste(Image.open(DEST/f'{variant}_{Path(f["name"]).stem}.png'),xy)
        draw.text((xy[0]+16,xy[1]-30),title+'; dark = missing surface',fill='white')
    sheet.save(DEST/f'compare_{Path(f["name"]).stem}.jpg',quality=94)
summary={}
for variant in VARIANTS:
    rows=[r for r in metrics if r['variant']==variant]
    summary[variant]={key:float(np.mean([r[key] for r in rows])) for key in
        ('rendered_support','white_region_support','red_region_support')}
report=dict(clouds=clouds, summary=summary, per_view=metrics,
    source_views=[dict(name=f['name'],time=f['time']) for f in selected],
    display_resolution=[1280,720], point_size_pixels=2,
    note='Same source cameras and common RGB-estimated gauge. Colored regions are not semantic ground truth. Display support is not physical surface accuracy.')
(DEST/'coverage_comparison.json').write_text(json.dumps(report,indent=2))
print('COMPLETE', json.dumps(summary), flush=True)
