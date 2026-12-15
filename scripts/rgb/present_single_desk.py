"""Build an isolated, reviewable one-tabletop viewer and RGB reprojection proof."""
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'single_desk'


def main():
    result=json.loads((OUT/'result.json').read_text())
    k=np.array(result['camera_k'])
    # The source distortion coefficient is recorded with the calibrated model.
    import pycolmap
    model=pycolmap.Reconstruction(ROOT/'pose_refined/registered_model')
    radial=float(model.cameras[1].params[3])
    for directory in ('rgb','focus','focus_rgb'):(OUT/directory).mkdir(exist_ok=True)
    cv2.setNumThreads(4)
    source_hashes={}
    for frame in result['frames']:
        source=ROOT/'pose_full5fps/images'/frame['name']
        source_hashes[frame['name']]=hashlib.sha256(source.read_bytes()).hexdigest()
        image=cv2.undistort(cv2.imread(str(source)),k,np.array([radial,0,0,0,0.]),None,k)
        cv2.imwrite(str(OUT/'rgb'/frame['name']),cv2.resize(image,(1280,720)))
        annotated=image.copy()
        observed=np.array(frame['observed_corners']);predicted=np.array(frame['projected_corners'])
        cv2.polylines(annotated,[np.rint(observed).astype(np.int32)],True,(40,220,40),3)
        cv2.polylines(annotated,[np.rint(predicted).astype(np.int32)],True,(255,60,220),3)
        for corner,(a,b) in enumerate(zip(observed,predicted)):
            cv2.line(annotated,tuple(np.rint(a).astype(int)),tuple(np.rint(b).astype(int)),(0,220,255),2)
            cv2.putText(annotated,str(corner),tuple(np.rint(a+[7,-10]).astype(int)),cv2.FONT_HERSHEY_SIMPLEX,1.,(40,220,40),2)
        points=np.concatenate((observed,predicted));lo=np.floor(points.min(0)-90).astype(int)
        hi=np.ceil(points.max(0)+90).astype(int)
        lo=np.maximum(lo,0);hi=np.minimum(hi,[1920,1080])
        for variant,im in [('focus',annotated),('focus_rgb',image)]:
            crop=im[lo[1]:hi[1],lo[0]:hi[0]]
            scale=min(1280/crop.shape[1],720/crop.shape[0])
            resized=cv2.resize(crop,None,fx=scale,fy=scale)
            canvas=np.full((720,1280,3),[25,22,18],np.uint8)
            y=(720-resized.shape[0])//2;x=(1280-resized.shape[1])//2
            canvas[y:y+resized.shape[0],x:x+resized.shape[1]]=resized
            cv2.imwrite(str(OUT/variant/frame['name']),canvas)
        frame['focus_crop_original_pixels']=[lo.tolist(),hi.tolist()]
    (OUT/'result.json').write_text(json.dumps(result,indent=2))
    tests=(OUT/'test.log').read_text()
    checks=dict(synthetic_geometry_and_identity_tests='Ran 4 tests' in tests and '\nOK\n' in tests,
        held_out_reprojection_passed=result['accepted'],no_predicted_depth_read=not result['depth_prediction_used'],
        common_height_not_used=not result['common_table_height_prior'])
    vertices=np.array(result['rectangle_vertices'])
    lengths=np.linalg.norm(np.roll(vertices,-1,axis=0)-vertices,axis=1)
    checks['rectangle_is_finite_and_planar']=bool(np.isfinite(vertices).all() and abs(np.dot(
        np.cross(vertices[1]-vertices[0],vertices[2]-vertices[0]),vertices[3]-vertices[0]))<1e-8)
    checks['opposite_edges_equal']=bool(abs(lengths[0]-lengths[2])<1e-8 and abs(lengths[1]-lengths[3])<1e-8)
    faces=[list(map(int,line.split()[1:])) for line in (OUT/'tabletop.obj').read_text().splitlines() if line.startswith('f ')]
    camera_center=np.mean([np.array(f['camera_to_world'])[:,3] for f in result['camera_poses']],axis=0)
    normals=[np.cross(vertices[b-1]-vertices[a-1],vertices[c-1]-vertices[a-1]) for a,b,c in faces]
    checks['mesh_front_faces_toward_observed_cameras']=len(faces)==2 and all(n@(camera_center-vertices.mean(0))>0 for n in normals)
    if not all(checks.values()):raise RuntimeError(checks)
    (OUT/'validation.json').write_text(json.dumps(checks,indent=2))
    (OUT/'provenance.json').write_text(json.dumps(dict(original_rgb_sha256=source_hashes,
        camera_model=str(ROOT/'pose_refined/registered_model'),
        camera_binary_sha256=hashlib.sha256((ROOT/'pose_refined/registered_model/cameras.bin').read_bytes()).hexdigest(),
        notes=['Corners describe a rectangular envelope of a rounded/concave tabletop',
            'Validation corners are not used for rectangle fitting; camera poses are estimated using RGB images',
            'The whole-room model is unchanged']),indent=2))
    times=[f['time'] for f in result['frames']]
    medians=[np.median(f['corner_errors_px']) for f in result['frames']]
    fig,ax=plt.subplots(figsize=(10,3.5),constrained_layout=True)
    ax.plot(times,medians,color='#627993',linewidth=1)
    for held,color,label in [(False,'#398bcb','Fit frames'),(True,'#e4962d','Held-out corners')]:
        mask=np.array([f['held_out']==held for f in result['frames']])
        ax.scatter(np.array(times)[mask],np.array(medians)[mask],c=color,label=label,zorder=3)
    ax.axhline(4,color='#b94d55',linestyle='--',label='Median acceptance limit')
    ax.set(xlabel='Original video time (s)',ylabel='Median corner error (1920px source)',title='One fixed tabletop, multiple views')
    ax.legend();ax.grid(alpha=.2);fig.savefig(OUT/'reprojection.png',dpi=160)
    data=json.dumps(result,ensure_ascii=False).replace('</','<\\/')
    template='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><link rel="icon" href="data:,"><title>책상 하나 · RGB 재투영 검증</title>
<style>*{box-sizing:border-box}body{margin:0;background:#10151c;color:#e9eff7;font:16px/1.6 system-ui,sans-serif}main{max-width:1500px;margin:auto;padding:26px}h1{font-size:27px;margin:0 0 8px}p{margin:6px 0 14px;color:#b2c1d2}.pill{display:inline-block;background:#164534;color:#a2f1c4;padding:4px 12px;border-radius:20px;font-size:14px;margin-left:12px}.stats{display:flex;flex-wrap:wrap;gap:12px;margin:20px 0}.stat{background:#1a2532;padding:12px 18px;border-radius:10px;min-width:180px}.stat strong{display:block;color:white;font-size:25px}.stat span{color:#a4b6ca;font-size:13px}.grid{display:grid;grid-template-columns:1.25fr 1fr;gap:18px}.panel{background:#18212d;border:1px solid #2c394b;border-radius:12px;overflow:hidden}.head{padding:12px 16px;display:flex;align-items:center;justify-content:space-between;gap:10px}.head h2{margin:0;font-size:17px}img#photo{width:100%;display:block;background:#121821;aspect-ratio:16/9;object-fit:contain}canvas{width:100%;height:100%;display:block;touch-action:none}.stage{height:395px;position:relative}.hint{position:absolute;left:16px;bottom:12px;color:#9aadc3;font-size:13px;pointer-events:none}.controls{padding:14px 16px}input[type=range]{width:100%;accent-color:#b1c8ee}button,select{color:#e5edf7;background:#26364b;border:1px solid #4d6078;border-radius:6px;padding:6px 10px;font:inherit;cursor:pointer}.legend{font-size:13px;color:#c5d1df}.green{color:#6aee87}.pink{color:#f68fe2}.tag{font-size:13px;background:#5e4320;border-radius:5px;padding:2px 8px}label{font-size:13px}footer{margin-top:22px;background:#18212d;padding:16px 20px;border-radius:10px}a{color:#99c4ff}details{margin-top:20px;background:#18212d;padding:16px;border-radius:10px}details img{max-width:100%}.tiny{font-size:13px;color:#9babc1}@media(max-width:950px){.grid{grid-template-columns:1fr}.stage{height:350px}main{padding:16px}}</style>
<main><h1>책상 하나 · RGB 재투영 검증 <span class="pill">이 책상 검증 통과</span></h1>
<p>영상 속 같은 상판을 하나의 고정된 3D 사각형으로 맞췄습니다. 프레임을 바꿔도 3D 모델은 그대로 유지됩니다.</p>
<div class="stats"><div class="stat"><strong id="views"></strong><span>연속 추적한 RGB 시점</span></div><div class="stat"><strong id="held"></strong><span>상판 피팅에서 제외한 검증 시점</span></div><div class="stat"><strong id="median"></strong><span>검증 모서리 오차 중앙값 · 원본 1920px</span></div><div class="stat"><strong>크기 미검증</strong><span>실측 미터 단위는 아직 없음</span></div></div>
<div class="grid"><section class="panel"><div class="head"><h2>원본 영상 위에 다시 투영</h2><span id="tag" class="tag"></span></div><img id="photo"><div class="controls"><div class="legend"><span class="green">초록: RGB에서 찾은 경계</span> · <span class="pink">분홍: 고정 3D 모델의 투영</span></div><input id="slider" type="range" min="0" step="1"><div class="head" style="padding:6px 0"><button id="prev">←</button><span id="frame"></span><button id="next">→</button></div><div style="display:flex;gap:12px"><label><input id="overlay" type="checkbox" checked> 경계 표시</label><label><input id="focus" type="checkbox" checked> 선택한 책상 확대</label></div></div></section>
<section class="panel"><div class="head"><h2>상판 표면 한 장</h2><button id="reset">시점 초기화</button></div><div class="stage"><canvas id="scene"></canvas><div class="hint">드래그: 회전 · 휠: 확대/축소</div></div><div class="controls"><label><input id="rays" type="checkbox"> 관측 카메라와 투영선 보기</label><p class="tiny">상판 기준 좌표로 표시합니다. 둥근 앞쪽 윤곽은 사각형으로 근사했으며, 다리·두께·가려진 면은 만들지 않았습니다.</p></div></section></div>
<footer><strong>이 결과의 범위</strong><p>이 책상 하나의 여러 시점 검증입니다. 방 전체, 다른 책상, Gazebo 충돌 모델은 아직 검증하지 않았습니다. 예측 깊이·Depth 센서·IMU·책상 공통 높이 가정을 사용하지 않았습니다.</p><a href="tabletop.obj" download>상판 OBJ 다운로드</a> · <a href="result.json">전체 수치</a> · <a href="validation.json">검사 기록</a></footer>
<details><summary>검증 방법과 남은 한계</summary><p>상판 바깥 윤곽에서 가상 모서리 네 개를 구했습니다. 시간 순서로 세 장마다 한 장의 모서리를 피팅에서 제외했습니다. 검증 시점의 카메라 위치는 별도의 RGB SfM 추정값이며 실제 정답 위치가 아닙니다. 둥근 실제 모양과 사각형의 차이, 현재 촬영 구간 밖의 일관성, 절대 크기는 남은 검증 대상입니다.</p><p id="numbers"></p><img src="reprojection.png"><p class="tiny">합성 잡음·다른 책상으로의 오인식·화면 밖 잘림·큰 비평면 왜곡에 대한 4개 검사도 통과했습니다. 새 방식은 전체 지도에 적용하지 않았습니다.</p><a href="provenance.json">원본·카메라 출처</a></details></main>
<script>const D=__DATA__;
const $=id=>document.getElementById(id),sub=(a,b)=>a.map((x,i)=>x-b[i]),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),norm=a=>{let n=Math.hypot(...a);return a.map(x=>x/n)},cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
$('views').textContent=D.tracked_views+'개';$('held').textContent=D.held_out_views+'개';$('median').textContent=D.held_out_median_px.toFixed(2)+' px';$('numbers').textContent=`피팅 ${D.fit_views}장, 검증 ${D.held_out_views}장. 검증 오차 중앙값 ${D.held_out_median_px.toFixed(2)}px, 95백분위 ${D.held_out_p95_px.toFixed(2)}px. 통과 기준: 중앙값 ≤4px, 95백분위 ≤10px (1920×1080 원본 기준).`;
let selected=D.frames.map((f,i)=>({f,i})).filter(x=>x.f.held_out).sort((a,b)=>Math.abs(a.f.time-15)-Math.abs(b.f.time-15))[0].i;
const slider=$('slider');slider.max=D.frames.length-1;slider.value=selected;
function update(){selected=+slider.value;const f=D.frames[selected],folder=$('focus').checked?($('overlay').checked?'focus':'focus_rgb'):($('overlay').checked?'overlays':'rgb');$('photo').src=folder+'/'+f.name;$('photo').alt=`${f.time.toFixed(3)}초의 같은 책상`;$('tag').textContent=f.held_out?'검증 전용':'피팅에 사용';$('tag').style.background=f.held_out?'#5e4320':'#234663';const e=[...f.corner_errors_px].sort((a,b)=>a-b);$('frame').textContent=f.time.toFixed(3)+'초 · 오차 '+((e[1]+e[2])/2).toFixed(2)+'px';draw();}
slider.oninput=update;$('overlay').onchange=update;$('focus').onchange=update;$('prev').onclick=()=>{slider.value=Math.max(0,selected-1);update()};$('next').onclick=()=>{slider.value=Math.min(D.frames.length-1,selected+1);update()};document.addEventListener('keydown',e=>{if(e.key==='ArrowLeft')$('prev').click();if(e.key==='ArrowRight')$('next').click()});
const V=D.rectangle_vertices,center=[0,1,2].map(i=>V.reduce((s,v)=>s+v[i],0)/4),axisX=norm(sub(V[1],V[0])),rawZ=cross(axisX,norm(sub(V[3],V[0]))),meanCamera=[0,1,2].map(i=>D.camera_poses.reduce((s,f)=>s+f.camera_to_world[i][3],0)/D.camera_poses.length),axisZ=dot(rawZ,sub(meanCamera,center))<0?rawZ.map(x=>-x):rawZ,axisY=cross(axisZ,axisX),size=Math.hypot(...sub(V[1],V[0]));
function local(p){const q=sub(p,center);return [dot(q,axisX)/size,dot(q,axisY)/size,dot(q,axisZ)/size]}
const verts=V.map(local),cameras=D.camera_poses.map(f=>local(f.camera_to_world.map(r=>r[3])));let yaw=-.4,pitch=.62,distance=2.05;const canvas=$('scene'),ctx=canvas.getContext('2d');
function draw(){if(!ctx)return;const rect=canvas.getBoundingClientRect(),ratio=window.devicePixelRatio||1;canvas.width=Math.round(rect.width*ratio);canvas.height=Math.round(rect.height*ratio);ctx.setTransform(ratio,0,0,ratio,0,0);const w=rect.width,h=rect.height;ctx.clearRect(0,0,w,h);const grad=ctx.createLinearGradient(0,0,0,h);grad.addColorStop(0,'#172536');grad.addColorStop(1,'#0c121a');ctx.fillStyle=grad;ctx.fillRect(0,0,w,h);const dist=$('rays').checked?Math.max(distance,5):distance,eye=[dist*Math.cos(pitch)*Math.sin(yaw),-dist*Math.cos(pitch)*Math.cos(yaw),dist*Math.sin(pitch)],forward=norm(eye.map(x=>-x)),right=norm(cross(forward,[0,0,1])),up=cross(right,forward);function project(p){const q=sub(p,eye),z=dot(q,forward),f=Math.min(w,h)*1.5;return [w/2+f*dot(q,right)/z,h/2-f*dot(q,up)/z,z]}
if($('rays').checked){cameras.forEach((c,i)=>{const p=project(c);if(p[2]<=.01)return;ctx.strokeStyle=i===selected?'#d4ad63':'#a2b7d020';ctx.lineWidth=1;verts.forEach(v=>{const q=project(v);ctx.beginPath();ctx.moveTo(p[0],p[1]);ctx.lineTo(q[0],q[1]);ctx.stroke()});ctx.fillStyle=i===selected?'#f9c77b':'#7194bd';ctx.beginPath();ctx.arc(p[0],p[1],i===selected?5:2.5,0,Math.PI*2);ctx.fill()})}
const points=verts.map(project);ctx.beginPath();points.forEach((p,i)=>i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]));ctx.closePath();ctx.fillStyle='#e2e8ee';ctx.fill();ctx.strokeStyle='#6ea6cc';ctx.lineWidth=2;ctx.stroke();ctx.font='15px system-ui';points.forEach((p,i)=>{ctx.fillStyle='#1c4a65';ctx.beginPath();ctx.arc(p[0],p[1],4,0,Math.PI*2);ctx.fill();ctx.fillStyle='#b8d6ec';ctx.fillText(String(i),p[0]+10,p[1]-10)});ctx.fillStyle='#9ab0c7';ctx.font='14px system-ui';ctx.fillText('같은 상판 모델 · 4개 꼭짓점 · 2개 삼각형',16,25);}
let drag=null;canvas.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId)});canvas.addEventListener('pointermove',e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*.008;pitch=Math.max(.08,Math.min(1.5,pitch+(e.clientY-drag[1])*.006));drag=[e.clientX,e.clientY];draw()});canvas.addEventListener('pointerup',()=>drag=null);canvas.addEventListener('wheel',e=>{e.preventDefault();distance=Math.max(1.15,Math.min(7,distance*Math.exp(e.deltaY*.001)));draw()},{passive:false});$('rays').onchange=draw;$('reset').onclick=()=>{yaw=-.4;pitch=.62;distance=2.05;draw()};new ResizeObserver(draw).observe(canvas);update();
</script></html>'''
    (OUT/'report.html').write_text(template.replace('__DATA__',data))
    print(json.dumps(dict(accepted=result['accepted'],views=result['tracked_views'],held_out=result['held_out_views'],median=result['held_out_median_px'],validation=checks),indent=2))


if __name__=='__main__':main()
