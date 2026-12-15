"""Compare added RGB-visible areas of the full video with the 20s map."""
import json
from pathlib import Path
import numpy as np
import open3d as o3d
from PIL import Image,ImageDraw
from native_cloud import read_cloud_arrays

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'mast3r_full';PREVIOUS=ROOT/'mast3r_pilot'


def main():
    mapping=json.loads((OUT/'result.json').read_text());result=json.loads((OUT/'expansion_result.json').read_text())
    manifest=json.loads((OUT/'registered_inputs/manifest.json').read_text())
    frames=[dict(**frame,source_rgb=str(OUT/f'registered_inputs/{frame["stem"]}_rgb.png')) for frame in manifest['frames']]
    late=json.loads((PREVIOUS/'fusion_inputs/manifest.json').read_text())
    if not np.allclose(late['K'],manifest['K']):raise ValueError('Source comparison intrinsics changed')
    frames += [{**frame,'stem':'late_'+frame['stem'],'source_rgb':str(PREVIOUS/f'fusion_inputs/{frame["stem"]}_rgb.png')} for frame in late['frames']]
    result.update(input_frames=mapping['input_frames'],keyframes=mapping['keyframes'],runtime=mapping['runtime'],
                  mapped_keyframe_time_range=mapping['mapped_keyframe_time_range'])
    K=np.array(manifest['K']);chosen=[]
    for target in [8,16,29.8,42,68,74]:
        frame=min(frames,key=lambda row:abs(row['time']-target))
        if frame['stem'] not in {row['stem'] for row in chosen}:chosen.append(frame)
    width,height=1024,576
    renderer=o3d.visualization.rendering.OffscreenRenderer(width,height);renderer.scene.set_background([.08,.09,.11,1.])
    material=o3d.visualization.rendering.MaterialRecord();material.shader='defaultUnlit';material.point_size=2.
    metrics=[]
    for variant,folder in [('previous_20s',PREVIOUS/'memory'),('full_80s',OUT/'memory_expanded')]:
        xyz,rgb=read_cloud_arrays(folder)
        cloud=o3d.geometry.PointCloud();cloud.points=o3d.utility.Vector3dVector(xyz);cloud.colors=o3d.utility.Vector3dVector(rgb/255.)
        renderer.scene.clear_geometry();renderer.scene.add_geometry(variant,cloud,material)
        for frame in chosen:
            pose=np.array(frame['camera_to_world']);extrinsic=np.eye(4);extrinsic[:3,:3]=pose[:,:3].T;extrinsic[:3,3]=-pose[:,:3].T@pose[:,3]
            scaled=K.copy();scaled[0,:]*=width/frame['width'];scaled[1,:]*=height/frame['height']
            renderer.setup_camera(scaled,extrinsic,width,height)
            image=np.asarray(renderer.render_to_image())[:,:,:3].copy();z=np.asarray(renderer.render_to_depth_image(z_in_view_space=True))
            source=np.array(Image.open(frame['source_rgb']).resize((width,height)))
            valid=np.isfinite(z)&(z>0);color=np.mean(abs(image.astype(float)-source.astype(float)),axis=2)<40
            Image.fromarray(image).save(OUT/f'{variant}_{frame["stem"]}.png')
            metrics.append(dict(variant=variant,time=frame['time'],frame_id=frame['frame_id'],
                                rendered_support=float(valid.mean()),color_consistent_support=float((valid&color).mean())))
    overview=Image.new('RGB',(1920,1230),'#17202b');draw=ImageDraw.Draw(overview)
    for index,frame in enumerate(chosen):
        sheet=Image.new('RGB',(1920,410),'#17202b');sd=ImageDraw.Draw(sheet)
        for column,(variant,label) in enumerate([('source','Observed RGB'),('previous_20s','Previous 60-80s map'),('full_80s','Original map + observed gap fill')]):
            path=frame['source_rgb'] if variant=='source' else OUT/f'{variant}_{frame["stem"]}.png'
            image=Image.open(path).resize((640,360));sheet.paste(image,(column*640,40));sd.text((column*640+12,12),f'{label} {frame["time"]:.2f}s',fill='white')
        sheet.save(OUT/f'compare_{frame["stem"]}.jpg',quality=94)
        if index<3:overview.paste(sheet,(0,index*410))
    overview.save(OUT/'missing_area_comparison.jpg',quality=94)
    result['expanded_view_comparison']=dict(camera_source='RGB-registered new source views and unchanged late-submap views; same camera for both maps',
        resolution=[width,height],point_size_pixels=2,per_view=metrics,
        limits='RGB point support and color agreement do not establish depth accuracy, true completeness, or table identity.')
    old_center=np.array([3.8,-.3,.5]);eye=np.array([18.,0.,16.])
    query=','.join(f'{value:.4f}' for value in [*eye,*old_center]);result['comparison_viewer']='http://127.0.0.1:8122/?cam='+query
    result['report_url']='http://127.0.0.1:8121/report.html'
    (OUT/'expansion_result.json').write_text(json.dumps(result,indent=2))
    raw_previous=json.loads((PREVIOUS/'result.json').read_text());cards=''.join(f'<p><a href="compare_{frame["stem"]}.jpg">원본 {frame["time"]:.2f}초에서 전후 비교</a></p>' for frame in chosen)
    (OUT/'report.html').write_text(f'''<!doctype html><html lang="ko"><meta charset="utf-8"><link rel="icon" href="data:,"><title>전체 영상 · 옆줄 관측 보충</title>
<style>body{{max-width:1500px;margin:30px auto;padding:0 20px;background:#151d27;color:#e6edf7;font:18px/1.7 system-ui}}a{{color:#8bcaff}}img{{width:100%}}.status{{padding:18px;background:#26394b}}</style>
<h1>옆줄 관측 보충 · 기존 지도는 그대로 유지</h1><p class="status">원래 선택한100장 지도와 앞선 MASt3R20초 비교본은 보존했다. 이번 비교본에서는 앞부분에서 검증한 표면만 추가 청크로 붙였다. 기존 {result['baseline_points']:,}점의 좌표·색·청크·카메라 경로는 그대로이다. 영상에 전혀 보이지 않은 면을 만들어 채우지 않았다.</p>
<p><a href="{result['comparison_viewer']}">전체 영상 3D 열기</a> · <a href="{raw_previous['comparison_viewer']}">이전20초 3D</a> · <a href="http://127.0.0.1:8096/">선택한 원래100장 지도</a></p>
<p>0~80.008302초 RGB {result['input_frames']}장을 검사했지만, 약56초의 흰 보드 구간에서 MASt3R 추적이 끊겼다. 연속 지도라고 간주하지 않았다. 앞쪽 깊이 관측은 기존 RGB SfM 경로와 특징점 깊이로 따로 정렬·배율 보정했고, 관측별 독립 특징점 검사에 {result['accepted_new_depth_views']}개 시점이 통과했다. 센서 깊이·IMU는 사용하지 않았다.</p>
<p>보충 표면은 .015 voxel/.06 truncation TSDF로 융합한 뒤, 서로 다른 두 시점의 깊이와 RGB 색이 맞는 점만 골랐다. 기존 점에서 .15 추정 단위 이내는 제외했다. 추가점 {result['added_points']:,}개, 총 {result['total_points']:,}점이다. 낮은 시차에서만 관측된 부분은 깊이 불확실성이 더 크며 실제 거리 정확도를 검증한 것은 아니다.</p>
<a href="missing_area_comparison.jpg"><img src="missing_area_comparison.jpg" alt="영상 앞부분에서 보이는 책상들의 원본 RGB, 이전20초 지도, 전체영상 지도 비교"></a>{cards}
<p>같은 카메라·같은 점 크기로 전후를 렌더링했다. RGB SfM 경로도 정답 위치는 아니다. 얇은 다리·가려진 면·반사 표면은 여전히 누락되거나 어긋날 수 있다. 의미 객체 검출과 메시·Gazebo 적용은 아직 하지 않았다.</p>
<p><a href="expansion_result.json">보충 결과</a> · <a href="registered_inputs/manifest.json">관측별 특징점 검증</a> · <a href="source_manifest.json">430개 원본 관측</a> · <a href="run.log">실행 로그</a></p></html>''')
    for row in metrics:print(json.dumps(row),flush=True)
    print(result['comparison_viewer'],flush=True)


if __name__=='__main__':main()
