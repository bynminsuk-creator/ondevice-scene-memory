"""Static, identical-camera native-map comparisons; original viewer stays in use."""
import json
from pathlib import Path
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw
from native_cloud import read_cloud_arrays, native_shift

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'video_depth_pilot'


def main():
    variants=['single','video']+(['video_dense'] if (OUT/'video_dense/memory_raw/view.json').exists() else [])
    renderer=o3d.visualization.rendering.OffscreenRenderer(640,360)
    renderer.scene.set_background([.08,.09,.11,1.])
    material=o3d.visualization.rendering.MaterialRecord();material.shader='defaultUnlit';material.point_size=1.5
    adapter=json.loads((OUT/'single/adapter_result.json').read_text())
    all_frames=adapter['frames_detail']
    frames=[min(all_frames,key=lambda f:abs(f['time']-t)) for t in [50,55,65,80]]
    dest=OUT/'comparison';dest.mkdir(exist_ok=True)
    support=[]
    for variant in variants:
        folder=OUT/variant
        a=json.loads((folder/'adapter_result.json').read_text())
        xyz,rgb=read_cloud_arrays(folder/'memory_raw');shift,_=native_shift(folder/'memory_raw',a);xyz-=shift
        cloud=o3d.geometry.PointCloud();cloud.points=o3d.utility.Vector3dVector(xyz);cloud.colors=o3d.utility.Vector3dVector(rgb/255.)
        renderer.scene.clear_geometry();renderer.scene.add_geometry(variant,cloud,material)
        for frame in frames:
            pose=np.array(frame['camera_to_world']);extrinsic=np.eye(4);extrinsic[:3,:3]=pose[:,:3].T;extrinsic[:3,3]=-pose[:,:3].T@pose[:,3]
            fx,fy,cx,cy=frame['k'];k=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
            renderer.setup_camera(k,extrinsic,640,360)
            rgb=np.asarray(renderer.render_to_image())[:,:,:3].copy()
            depth=np.asarray(renderer.render_to_depth_image(z_in_view_space=True))
            valid=np.isfinite(depth)&(depth>.1)
            Image.fromarray(rgb).save(dest/f'{variant}_{Path(frame["name"]).stem}.png')
            support.append(dict(variant=variant,frame=frame['name'],rendered_pixel_support=float(valid.mean())))
    sheet=Image.new('RGB',(640*(len(variants)+1),400*len(frames)),'#171b22');draw=ImageDraw.Draw(sheet)
    titles=dict(single='Single-image depth',video='Video depth (~5fps context)',video_dense='Video depth (original 30fps context)')
    for row,frame in enumerate(frames):
        image=Image.open(OUT/'rgb'/frame['name']);sheet.paste(image,(0,row*400+32))
        draw.text((8,row*400+9),f'Source RGB {frame["time"]:.2f}s',fill='white')
        for col,variant in enumerate(variants,1):
            sheet.paste(Image.open(dest/f'{variant}_{Path(frame["name"]).stem}.png'),(640*col,row*400+32))
            draw.text((640*col+8,row*400+9),titles[variant],fill='white')
    sheet.save(OUT/'before_after.jpg',quality=94)
    (OUT/'render_comparison.json').write_text(json.dumps(dict(support=support,point_size_px=1.5,
        interpretation='Same source cameras and renderer settings; pixel support is visibility, not true completeness.'),indent=2))
    print('Saved',OUT/'before_after.jpg',flush=True)


if __name__=='__main__':main()
