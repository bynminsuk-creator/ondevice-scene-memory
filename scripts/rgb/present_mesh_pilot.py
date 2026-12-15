"""Render mesh / source comparison and export a preview for the original UI."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'mesh_pilot'


def main():
    geometry=json.loads((OUT/'geometry.json').read_text());result=json.loads((OUT/'result.json').read_text())
    mesh=o3d.io.read_triangle_mesh(str(OUT/'pilot.glb'));mesh.compute_vertex_normals()
    source=np.load(OUT/'source_crop.npz');points=o3d.geometry.PointCloud()
    points.points=o3d.utility.Vector3dVector(source['xyz']);points.colors=o3d.utility.Vector3dVector(source['rgb']/255.)
    renderer=o3d.visualization.rendering.OffscreenRenderer(1280,800);renderer.scene.set_background([.075,.09,.115,1.])
    renderer.scene.scene.set_sun_light([-.3,-.5,-1.],[1,1,1],60000);renderer.scene.scene.enable_sun_light(True)
    render_stats={}
    for variant,item in [('source',points),('mesh',mesh)]:
        renderer.scene.clear_geometry();material=o3d.visualization.rendering.MaterialRecord()
        material.shader='defaultUnlit' if variant=='source' else 'defaultLit';material.point_size=2.;material.base_roughness=.9
        renderer.scene.add_geometry(variant,item,material)
        renderer.setup_camera(50,geometry['camera_target'],geometry['camera_eye'],[0,0,1])
        image=np.asarray(renderer.render_to_image())[:,:,:3].copy();depth=np.asarray(renderer.render_to_depth_image(z_in_view_space=True))
        Image.fromarray(image).save(OUT/f'{variant}.png');render_stats[variant]=dict(visible_pixels=int(np.isfinite(depth).sum()))
    sheet=Image.new('RGB',(2560,850),'#141c26');draw=ImageDraw.Draw(sheet)
    sheet.paste(Image.open(OUT/'source.png'),(0,40));sheet.paste(Image.open(OUT/'mesh.png'),(1280,40))
    draw.text((20,13),'Source points: same cropped area',fill='white')
    draw.text((1300,13),'Structural mesh: floor + partial wall + 3 desks (chairs omitted)',fill='white')
    sheet.save(OUT/'before_after.jpg',quality=95)
    preview=OUT/'viewer';(preview/'meshes').mkdir(parents=True,exist_ok=True)
    shutil.copyfile(OUT/'pilot.glb',preview/'meshes/pilot.glb')
    objects=[]
    for table in geometry['tables']:
        parts=[p for p in geometry['parts'] if p['name'].startswith(table['id'])]
        lo=np.min([p['bounds'][0] for p in parts],axis=0);hi=np.max([p['bounds'][1] for p in parts],axis=0)
        objects.append(dict(id=9000+int(table['id'].split('_')[-1]),name='desk',name_p=0.,state='seen',structural=False,
            pos=((lo+hi)/2).tolist(),extent=(hi-lo).tolist(),last_seen=0.,n_obs=1,
            shape_source='RGB validated tabletop; thickness and legs are modeling priors'))
    view=dict(stamp=0.,pose=None,cam=None,robot='mesh preview',grid=None,objects=objects,rooms=[],doors=[],
              graph=dict(nodes=[],edges=[]),scene_mesh=dict(path='meshes/pilot.glb',
                stamp=hashlib.sha256((OUT/'pilot.glb').read_bytes()).hexdigest(),
                bounds=[mesh.get_min_bound().tolist(),mesh.get_max_bound().tolist()]))
    (preview/'view.json').write_text(json.dumps(view,indent=2))
    camera=','.join(f'{v:.4f}' for v in geometry['camera_eye']+geometry['camera_target'])
    result['viewer_url']='http://127.0.0.1:8109/?mesh=1&cam='+camera
    result['report_url']='http://127.0.0.1:8110/report.html'
    result['render_validation']=render_stats
    (OUT/'result.json').write_text(json.dumps(result,indent=2))
    launch='''#!/usr/bin/env bash
set -euo pipefail
PILOT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
export GAZEBO_MODEL_PATH="$PILOT_DIR/models${GAZEBO_MODEL_PATH:+:$GAZEBO_MODEL_PATH}"
export GAZEBO_MODEL_DATABASE_URI=""
export GAZEBO_MASTER_URI="http://127.0.0.1:11366"
export GAZEBO_IP="127.0.0.1"
exec gazebo --verbose "$PILOT_DIR/pilot.world"
'''
    (OUT/'launch_gazebo.sh').write_text(launch);(OUT/'launch_gazebo.sh').chmod(0o755)
    readme='''# RGB mesh pilot

Run `bash launch_gazebo.sh` with Gazebo Classic 11. The model directory is
`models/rgb_mesh_pilot/`; `pilot.world` embeds it with separate visual meshes
and collision shapes. No online model download is needed.

Scope: one observed floor footprint, one lower wall patch, three accepted RGB
tabletop instances (desk_008, desk_003, desk_009). Chairs and the rest of the
room are omitted. Missing parts are not recovered by mesh smoothing.

Coordinates preserve the existing SfM scale, with the fitted floor at z=0.
Gazebo interprets these numbers as meters; physical scale is NOT measured.
Calibrate one real length before relying on navigation clearances.

Modeling assumptions: level continuous floor, vertical wall, wall patch
continued down to floor, .035-unit tabletop thickness, four vertical .035-unit
square legs at .05-unit inset. These are explicitly inferred shapes, not
observed detailed desk reconstructions. The wall patch is only about .87
estimated units high: it is not a full wall or room enclosure.

The original Scene Memory viewer at port 8102 and source files are preserved.
Port 8109 uses the same UI and displays actual triangle meshes, rather than
sampled point clouds. `before_after.jpg` uses identical rendering cameras.

Geometry and source hashes: result.json / geometry.json.
Gazebo import, ODE rays and dynamic contacts: gazebo_collision_validation.json.
'''
    (OUT/'README.md').write_text(readme)
    physics=json.loads((OUT/'gazebo_collision_validation.json').read_text()) if (OUT/'gazebo_collision_validation.json').exists() else None
    status='통과' if physics and physics.get('passed') else '검사 중'
    document=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><link rel="icon" href="data:,"><title>Gazebo 메시 시험</title>
<style>body{{max-width:1300px;margin:35px auto;padding:0 20px;background:#141b25;color:#e6edf7;font:17px/1.7 system-ui}}a{{color:#8ac9ff}}img{{width:100%;height:auto}}code{{overflow-wrap:anywhere}}li{{margin-bottom:8px}}</style>
<h1>바닥·벽 일부·책상 3개를 메시로 정리</h1><p>같은 영역의 점 167,028개를 284개 삼각형으로 단순화했다. 책상 위치와 상판은 앞서 RGB 재투영 검증을 통과한 3개를 사용했다.</p>
<p><a href="{result['viewer_url']}">기존 Scene Memory UI에서 메시 보기</a> · <a href="http://127.0.0.1:8102">기존 전체 점군 보기</a></p>
<a href="before_after.jpg"><img src="before_after.jpg" alt="같은 카메라 위치에서 원래 점군과 단순화한 메시 비교"></a>
<ul><li>실제 메시를 만들었고, 외형과 충돌 형상을 따로 내보냈다.</li><li>바닥과 벽은 평면으로 정리했다. 벽은 관측된 낮은 부분만 포함하며 방 전체를 둘러싸지 않는다.</li><li>책상 두께와 다리 4개는 단순화한 가정이다. 의자와 나머지 교실은 이번 범위에서 제외했다.</li><li>실제 크기는 미보정 상태다. Gazebo가 좌표를 미터로 해석하므로 실제 길이 하나를 알아야 크기를 맞출 수 있다.</li></ul>
<p>Gazebo 실제 충돌 검사: <strong>{status}</strong>. <a href="gazebo_collision_validation.json">검사 결과</a></p>
<p>실행 파일: <code>{OUT/'launch_gazebo.sh'}</code><br>월드: <code>{OUT/'pilot.world'}</code></p>
<p><a href="geometry.json">형상·가정</a> · <a href="result.json">결과 요약</a> · <a href="README.md">실행 안내</a> · <a href="pilot.glb">GLB 메시</a> · <a href="pilot.obj">OBJ 메시</a></p></html>'''
    (OUT/'report.html').write_text(document)
    print(result['viewer_url'],flush=True)


if __name__=='__main__':main()
