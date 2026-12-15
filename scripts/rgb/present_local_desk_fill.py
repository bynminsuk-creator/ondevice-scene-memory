"""Compare a desk-sized additive patch with the unchanged user baseline."""
import json
from pathlib import Path
import numpy as np
import open3d as o3d
from PIL import Image,ImageDraw
from native_cloud import read_cloud_arrays,native_shift

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'local_desk_fill';BASE=ROOT/'rgb_adapter_5fps'


def main():
    result=json.loads((OUT/'result.json').read_text());adapter=json.loads((OUT/'adapter_result.json').read_text())
    base_adapter=json.loads((BASE/'adapter_result.json').read_text());shift,_=native_shift(BASE/'memory_temporal',base_adapter)
    frames=[f for f in adapter['frames_detail'] if f['name'] in ['frame_0058.jpg','frame_0059.jpg']]
    renderer=o3d.visualization.rendering.OffscreenRenderer(1280,720);renderer.scene.set_background([.08,.09,.11,1.])
    material=o3d.visualization.rendering.MaterialRecord();material.shader='defaultUnlit';material.point_size=2.
    measurements=[]
    for variant,folder in [('before',BASE/'memory_temporal'),('after',OUT/'memory_patched')]:
        xyz,rgb=read_cloud_arrays(folder);xyz-=shift
        cloud=o3d.geometry.PointCloud();cloud.points=o3d.utility.Vector3dVector(xyz);cloud.colors=o3d.utility.Vector3dVector(rgb/255.)
        renderer.scene.clear_geometry();renderer.scene.add_geometry(variant,cloud,material)
        for f in frames:
            pose=np.array(f['camera_to_world']);extr=np.eye(4);extr[:3,:3]=pose[:,:3].T;extr[:3,3]=-pose[:,:3].T@pose[:,3]
            fx,fy,cx,cy=f['k'];K=np.array([[fx*2,0,cx*2],[0,fy*2,cy*2],[0,0,1.]])
            renderer.setup_camera(K,extr,1280,720);rgb=np.asarray(renderer.render_to_image())[:,:,:3].copy();z=np.asarray(renderer.render_to_depth_image(z_in_view_space=True))
            stem=Path(f['name']).stem;Image.fromarray(rgb).save(OUT/f'{variant}_{stem}.png')
            mask=np.asarray(Image.open(OUT/f'masks/{stem}.png').resize((1280,720),Image.Resampling.NEAREST))>0
            support=float((np.isfinite(z)&mask).sum()/mask.sum())
            source=np.array(Image.open(OUT/'rgb'/f['name']).resize((1280,720)))
            color=np.mean(abs(rgb.astype(float)-source.astype(float)),axis=2)<40
            measurements.append(dict(variant=variant,frame=f['name'],desk_mask_pixel_support=support,
                color_consistent_desk_support=float((np.isfinite(z)&mask&color).sum()/mask.sum())))
    overview=Image.new('RGB',(1920,800),'#141c25');draw=ImageDraw.Draw(overview)
    crop=Image.new('RGB',(1920,580),'#141c25');cdraw=ImageDraw.Draw(crop)
    for row,f in enumerate(frames):
        stem=Path(f['name']).stem
        for col,(name,label) in enumerate([('source','Source RGB'),('before','Selected baseline (unchanged)'),('after','Only one desk patch added')]):
            image=Image.open(OUT/'rgb'/f['name']).resize((1280,720)) if name=='source' else Image.open(OUT/f'{name}_{stem}.png')
            overview.paste(image.resize((640,360)),(640*col,400*row+30));draw.text((640*col+8,400*row+8),f'{label} {f["time"]:.2f}s',fill='white')
            if f['name']=='frame_0059.jpg':
                image=image.crop((30,360,500,720)).resize((640,490));crop.paste(image,(640*col,45));cdraw.text((640*col+8,15),label,fill='white')
    overview.save(OUT/'before_after.jpg',quality=95);crop.save(OUT/'desk_closeup.jpg',quality=95)
    added=np.load(OUT/'added_points.npz');center=np.median(added['xyz'],axis=0)+shift;eye=center+np.array([1.8,-2.3,1.9])
    camera=','.join(f'{v:.4f}' for v in [*eye,*center]);result['comparison_viewer']='http://127.0.0.1:8113/?cam='+camera
    result['measurements']=measurements;result['report_url']='http://127.0.0.1:8114/report.html'
    result['interpretation']='Projected support in the same RGB segmentation; not independent completeness or metric accuracy.'
    (OUT/'result.json').write_text(json.dumps(result,indent=2))
    rows=''.join(f'<tr><td>{r["frame"]}</td><td>{r["variant"]}</td><td>{r["desk_mask_pixel_support"]:.1%}</td><td>{r["color_consistent_desk_support"]:.1%}</td></tr>' for r in measurements)
    html=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><link rel="icon" href="data:,"><title>책상 한 곳만 보충</title><style>body{{max-width:1450px;margin:32px auto;padding:0 20px;background:#151d27;color:#e6edf7;font:17px/1.7 system-ui}}a{{color:#8bcaff}}img{{width:100%;height:auto}}td,th{{padding:10px;border:1px solid #647084}}table{{border-collapse:collapse}}</style>
<h1>기존 100장 결과 유지 · 옆줄 책상 한 곳만 보충</h1><p>28.4~30.3초의 같은 책상을 추적한 RGB 5장만 사용했다. 다른 시점의 지지가 있는 관측을 작은 별도 지도로 융합하고, 기존 점에서 .06 추정 단위 이내의 점은 추가하지 않았다.</p>
<p><a href="http://127.0.0.1:8096">선택한 원본 기준 지도</a> · <a href="{result['comparison_viewer']}">보충 비교본 · 같은 기존 뷰어</a></p>
<p>기존 {result['baseline_points']:,}점은 그대로 유지하고 {result['added_points']:,}점을 추가했다. 기존 청크·카메라 위치·객체 기록이 바뀌지 않았음을 검사했다. 기본 뷰어는 원래 결과를 유지한다.</p>
<a href="desk_closeup.jpg"><img src="desk_closeup.jpg" alt="원본 영상, 보충 전, 보충 후 책상 확대"></a><a href="before_after.jpg"><img src="before_after.jpg" alt="같은 카메라의 전후 비교"></a>
<p>새 상판·다리 도형이나 인공적인 구멍 채움은 쓰지 않았다. 관측이 부족한 가는 지지대나 가려진 면은 여전히 빠질 수 있다. 다른 책상과 바닥 전체는 이번에 추가하지 않았다.</p>
<table><tr><th>원본 시점</th><th>지도</th><th>책상 마스크 화면 지지율</th><th>색상도 맞는 지지율</th></tr>{rows}</table><p>화면 지지율은 렌더링된 점이 해당 RGB 마스크를 차지하는 비율이다. 실제 치수 정확도나 책상 전체 완전도를 뜻하지 않는다.</p>
<p><a href="tracked_desk_review.jpg">5시점에서 추적한 대상 확인</a> · <a href="result.json">전체 결과와 설정</a></p></html>'''
    (OUT/'report.html').write_text(html);print(json.dumps(measurements,indent=2));print(result['comparison_viewer'])


if __name__=='__main__':main()
