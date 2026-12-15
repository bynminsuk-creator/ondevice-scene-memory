"""Show the full observed classroom surface using the existing viewer UI."""
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import open3d as o3d
from PIL import Image,ImageDraw
from native_cloud import read_cloud_arrays,native_shift

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'dense_scene_mesh'


def main():
    result=json.loads((OUT/'mesh_result.json').read_text());mesh=o3d.io.read_triangle_mesh(str(OUT/'mesh/visual.ply'))
    source=ROOT/'rgb_adapter_refined';adapter=json.loads((source/'adapter_result.json').read_text())
    xyz,rgb=read_cloud_arrays(source/'memory_consistent');shift,_=native_shift(source/'memory_consistent',adapter)
    xyz-=shift;xyz[:,2]-=result['floor_z_in_original_world']
    points=o3d.geometry.PointCloud();points.points=o3d.utility.Vector3dVector(xyz);points.colors=o3d.utility.Vector3dVector(rgb/255.)
    bounds=mesh.get_axis_aligned_bounding_box();center=bounds.get_center();span=max(bounds.get_extent())
    eye=center+np.array([.6,-.8,.8])*span
    renderer=o3d.visualization.rendering.OffscreenRenderer(1280,720);renderer.scene.set_background([.07,.09,.12,1.])
    renderer.scene.scene.set_sun_light([-.4,-.5,-1.],[1,1,1],45000);renderer.scene.scene.enable_sun_light(True)
    for name,geometry in [('points',points),('mesh',mesh)]:
        renderer.scene.clear_geometry();material=o3d.visualization.rendering.MaterialRecord()
        material.shader='defaultUnlit' if name=='points' else 'defaultLit';material.point_size=2.;material.base_roughness=1.
        renderer.scene.add_geometry(name,geometry,material);renderer.setup_camera(50,center,eye,[0,0,1])
        image=np.asarray(renderer.render_to_image())[:,:,:3].copy();Image.fromarray(image).save(OUT/f'{name}_overview.png')
    sheet=Image.new('RGB',(2560,760),'#151c26');draw=ImageDraw.Draw(sheet)
    for i,(name,label) in enumerate([('points','Current RGB point map'),('mesh','Full scene TSDF mesh + Taubin smoothing (no box replacements)')]):
        sheet.paste(Image.open(OUT/f'{name}_overview.png'),(1280*i,35));draw.text((1280*i+18,10),label,fill='white')
    sheet.save(OUT/'before_after.jpg',quality=94)
    # Compare the surface with a real source frame as well as the oblique view.
    frame=min(adapter['frames_detail'],key=lambda f:abs(f['time']-65))
    pose=np.array(frame['camera_to_world']);pose[:,3]-=[0,0,result['floor_z_in_original_world']]
    extr=np.eye(4);extr[:3,:3]=pose[:,:3].T;extr[:3,3]=-pose[:,:3].T@pose[:,3]
    fx,fy,cx,cy=frame['k'];K=np.array([[fx*2,0,cx*2],[0,fy*2,cy*2],[0,0,1.]])
    renderer.setup_camera(K,extr,1280,720)
    image=np.asarray(renderer.render_to_image())[:,:,:3].copy();Image.fromarray(image).save(OUT/'source_view_mesh.png')
    Image.open(source/'rgb'/frame['name']).save(OUT/'source_rgb.jpg')
    preview=OUT/'viewer';(preview/'meshes').mkdir(parents=True,exist_ok=True)
    shutil.copyfile(OUT/'scene.glb',preview/'meshes/scene.glb')
    view=dict(stamp=0.,pose=None,cam=None,robot='mesh preview',grid=None,objects=[],rooms=[],doors=[],graph=dict(nodes=[],edges=[]),
        scene_mesh=dict(path='meshes/scene.glb',stamp=hashlib.sha256((OUT/'scene.glb').read_bytes()).hexdigest(),
                        bounds=[bounds.min_bound.tolist(),bounds.max_bound.tolist()]))
    (preview/'view.json').write_text(json.dumps(view,indent=2))
    camera=','.join(f'{v:.4f}' for v in [*eye,*center]);result['viewer_url']='http://127.0.0.1:8111/?mesh=1&cam='+camera
    result['report_url']='http://127.0.0.1:8112/report.html';result['source_review_frame']=frame['name']
    (OUT/'mesh_result.json').write_text(json.dumps(result,indent=2))
    motion=''
    if (OUT/'robot_validation.json').exists():
        test=json.loads((OUT/'robot_validation.json').read_text())
        motion=f'<p>실제 Gazebo 주행: 직진 {test["forward"]["distance_estimated_units"]:.3f} 추정 단위, 회전 {test["rotation"]["angle_rad"]:.3f}rad. odom / scan 수신 확인. 시험 구간 메시 접촉 {test["mesh_contacts_during_clear_segment"]}회. Nav2 목표 주행은 이번에 시험하지 않았다.</p>'
    doc=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><link rel="icon" href="data:,"><title>교실 전체 TSDF 메시</title>
<style>body{{max-width:1450px;margin:32px auto;padding:0 20px;background:#151d28;color:#e6edf7;font:17px/1.7 system-ui}}a{{color:#8bcaff}}img{{width:100%;height:auto}}.pair{{display:flex;gap:12px}}.pair img{{width:49%}}</style>
<h1>촬영한 교실 형태를 유지한 TSDF 메시</h1><p>예전 TUM 사무실 프로젝트의 TSDF 융합 → Taubin 평활화 3회 → 색상 메시 / 충돌 메시 분리 방식을 재사용했다. 책상·의자를 상자나 새로 만든 다리로 교체하지 않았다.</p>
<p><a href="{result['viewer_url']}">기존 Scene Memory UI에서 전체 메시 보기</a> · <a href="http://127.0.0.1:8102">이전 점 지도</a></p>
<p>입력 418프레임 · 융합 표면 {result['raw_triangles']:,}개 삼각형 · 표시용 {result['visual_triangles']:,}개 · 충돌용 약 50,000개.</p>
<a href="before_after.jpg"><img src="before_after.jpg" alt="원래 점 지도와 교실 전체 표면 메시"></a>
<h2>원본 영상 시점 비교</h2><div class="pair"><img src="source_rgb.jpg" alt="원본 RGB"><img src="source_view_mesh.png" alt="같은 카메라 위치의 메시"></div>
<p>현재 RGB 예측 깊이의 겹침·휘어짐은 일부 남아 있다. 메시로 변환했다는 사실이 정확한 거리 복원을 보장하지 않는다. 의자의 가려진 뒷면 등 미관측 면은 만들지 않았다.</p>
<p>Gazebo에는 이전 방식처럼 별도의 평면 바닥과 관측된 장애물의 충돌 메시를 사용한다. 실제 크기는 미보정 상태이며 로봇 주행 시험은 이 추정 좌표계에서의 시뮬레이션이다.</p>
{motion}
<p><a href="mesh_result.json">메시 생성 결과</a> · <a href="robot_config.json">로봇 시험 구간</a> · <a href="robot_validation.json">실제 주행 결과</a> · <a href="scene.glb">전체 GLB</a></p></html>'''
    (OUT/'report.html').write_text(doc)
    print(result['viewer_url'],flush=True)


if __name__=='__main__':main()
