"""Review independently validated tabletop instances in one shared RGB gauge."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageDraw

from multi_desk import footprint_iou,project,ACCEPT

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'multi_desk'


def fit_image(image,width,height):
    scale=min(width/image.shape[1],height/image.shape[0])
    small=cv2.resize(image,None,fx=scale,fy=scale)
    result=np.full((height,width,3),[28,23,18],np.uint8)
    y=(height-small.shape[0])//2;x=(width-small.shape[1])//2
    result[y:y+small.shape[0],x:x+small.shape[1]]=small
    return result


def main():
    scene=json.loads((OUT/'result.json').read_text())
    models=scene['models'];k=np.array(scene['camera_k']);radial=scene['distortion_radial']
    cv2.setNumThreads(4)
    source_hashes={}

    @lru_cache(maxsize=20)
    def image(name):
        source=ROOT/'pose_full5fps/images'/name
        source_hashes[name]=hashlib.sha256(source.read_bytes()).hexdigest()
        return cv2.undistort(cv2.imread(str(source)),k,np.array([radial,0,0,0,0.]),None,k)

    held_errors=[];per_model=[]
    atlas=Image.new('RGB',(1200,215*((len(models)+3)//4)),'#111821');atlas_draw=ImageDraw.Draw(atlas)
    for ordinal,model in enumerate(models):
        folder=OUT/'models'/model['id']
        for kind in ('focus','focus_rgb','full','full_rgb'):(folder/kind).mkdir(parents=True,exist_ok=True)
        for frame in model['frames']:
            rgb=image(frame['name']);annotated=rgb.copy()
            observed=np.array(frame['observed_corners']);predicted=np.array(frame['projected_corners'])
            cv2.polylines(annotated,[np.rint(observed).astype(np.int32)],True,(40,220,40),3)
            cv2.polylines(annotated,[np.rint(predicted).astype(np.int32)],True,(255,60,220),3)
            for corner,(a,b) in enumerate(zip(observed,predicted)):
                cv2.line(annotated,tuple(np.rint(a).astype(int)),tuple(np.rint(b).astype(int)),(0,220,255),2)
                cv2.putText(annotated,str(corner),tuple(np.rint(a+[5,-8]).astype(int)),cv2.FONT_HERSHEY_SIMPLEX,.85,(40,220,40),2)
            points=np.concatenate((observed,predicted));lo=np.maximum(np.floor(points.min(0)-80).astype(int),0)
            hi=np.minimum(np.ceil(points.max(0)+80).astype(int),[1920,1080])
            for kind,img in [('focus',annotated),('focus_rgb',rgb)]:
                cv2.imwrite(str(folder/kind/frame['name']),fit_image(img[lo[1]:hi[1],lo[0]:hi[0]],1280,720))
            cv2.imwrite(str(folder/'full'/frame['name']),cv2.resize(annotated,(1280,720)))
            cv2.imwrite(str(folder/'full_rgb'/frame['name']),cv2.resize(rgb,(1280,720)))
            if frame['held_out']:held_errors.extend(frame['corner_errors_px'])
        seed=min(model['frames'],key=lambda f:abs(f['time']-model['seed_time']))
        thumbnail=Image.open(folder/'focus'/seed['name']).convert('RGB');thumbnail.thumbnail((300,175))
        x=ordinal%4*300;y=ordinal//4*215
        atlas.paste(thumbnail,(x,y+35));atlas_draw.text((x+7,y+8),
            f'{model["id"]} / {seed["time"]:.1f}s / {model["held_out_median_px"]:.2f}px',fill='white')
        vertices=np.array(model['rectangle_vertices'])
        edges=np.roll(vertices,-1,axis=0)-vertices
        mesh_lines=(OUT/'models'/f'{model["id"]}.obj').read_text().splitlines()
        faces=[list(map(int,line.split()[1:])) for line in mesh_lines if line.startswith('f ')]
        center=np.mean([np.array(f['camera_to_world'])[:,3] for f in model['camera_poses']],axis=0)
        forward=all(np.cross(vertices[b-1]-vertices[a-1],vertices[c-1]-vertices[a-1])@(center-vertices.mean(0))>0 for a,b,c in faces)
        assert model['accepted'] and model['held_out_median_px']<=4 and model['held_out_p95_px']<=10
        assert np.isfinite(vertices).all() and len(faces)==2 and forward
        assert abs(edges[0]@edges[1])<1e-7
        per_model.append(dict(id=model['id'],held_out_views=model['held_out_views'],
            held_out_median_px=model['held_out_median_px'],held_out_p95_px=model['held_out_p95_px'],
            mesh_finite=True,mesh_front_faces_valid=True,seed_RGB_preview_exported=True))
    atlas.save(OUT/'review_all.jpg',quality=94)
    pairs=[]
    for i,a in enumerate(models):
        for b in models[i+1:]:
            pairs.append(dict(a=a['id'],b=b['id'],xy_footprint_iou=footprint_iou(a['rectangle_vertices'],b['rectangle_vertices'])))
    maximum_overlap=max((p['xy_footprint_iou'] for p in pairs),default=0.)
    assert maximum_overlap<.35
    scene_lines=(OUT/'scene.obj').read_text().splitlines()
    scene_groups=[line.split()[1] for line in scene_lines if line.startswith('o ')]
    scene_vertices=[line for line in scene_lines if line.startswith('v ')]
    scene_faces=[list(map(int,line.split()[1:])) for line in scene_lines if line.startswith('f ')]
    assert set(scene_groups)=={m['id'] for m in models}
    assert not set(scene_groups)&{m['id'] for m in scene['withheld_models']}
    assert len(scene_vertices)==4*len(models) and len(scene_faces)==2*len(models)
    assert all(1<=index<=len(scene_vertices) for face in scene_faces for index in face)
    # The original single-desk result remains geometrically identical.
    old=json.loads((ROOT/'single_desk/result.json').read_text())
    original_preserved=bool(np.max(abs(np.array(models[0]['rectangle_vertices'])-old['rectangle_vertices']))<1e-7)
    tests=(OUT/'test_all.log').read_text()
    validation=dict(all_published_models_pass_RGB_reprojection=True,all_meshes_finite_and_front_facing=True,
        large_footprint_overlaps_absent=True,maximum_published_footprint_iou=maximum_overlap,
        original_single_desk_geometry_preserved=original_preserved,
        withheld_models_absent_from_scene=True,combined_OBJ_indices_valid=True,
        unit_tests_11_passed='Ran 11 tests' in tests and '\nOK\n' in tests,
        per_model=per_model,pairwise_overlap=pairs)
    assert original_preserved and validation['unit_tests_11_passed']
    (OUT/'validation.json').write_text(json.dumps(validation,indent=2))
    (OUT/'provenance.json').write_text(json.dumps(dict(original_rgb_sha256=source_hashes,
        camera_source=str(ROOT/'pose_refined/registered_model'),
        camera_binary_sha256=hashlib.sha256((ROOT/'pose_refined/registered_model/cameras.bin').read_bytes()).hexdigest(),
        RGB_seed_review_image='review_all.jpg',shape_inputs=scene['shape_inputs'],
        scope='Automatically tracked white tabletop candidates; seed RGB crops exported for visual review'),indent=2))
    median=float(np.median(held_errors));tail=float(np.percentile(held_errors,95))
    summary=dict(models=len(models),withheld_corner_observations=len(held_errors),
        pooled_held_out_median_px=median,pooled_held_out_p95_px=tail,
        locally_passed_trials=scene['locally_passed_trials'],raw_trials=scene['raw_trials'],
        repeated_confirmations=scene['repeated_confirmations'],quarantined_trials=scene['quarantined_trials'],
        locally_distinct_models=scene['locally_distinct_models'],withheld_existing_models=scene['withheld_existing_models'],
        withheld_model_ids=[m['id'] for m in scene['withheld_models']],
        maximum_footprint_iou=maximum_overlap,actual_room_table_count_unknown=True,
        metric_scale_measured=False,legs_walls_floor_and_collision_not_reconstructed=True)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    data=dict(models=models,summary=summary,acceptance=scene['acceptance'])
    template='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="data:,"><title>여러 책상 · RGB 기하 검증</title>
<style>*{box-sizing:border-box}body{margin:0;background:#10151c;color:#e9eff7;font:16px/1.6 system-ui,sans-serif}main{max-width:1580px;margin:auto;padding:24px}h1{font-size:27px;margin:0 0 7px}p{color:#b1c1d3;margin:6px 0 12px}.stats{display:flex;gap:12px;flex-wrap:wrap;margin:18px 0}.stat{background:#1a2532;padding:12px 18px;min-width:175px;border-radius:10px}.stat strong{font-size:25px;display:block}.stat span{color:#a8bad1;font-size:13px}.grid{display:grid;grid-template-columns:1.1fr 1fr;gap:18px}.panel{background:#18212d;border:1px solid #2d3b4e;border-radius:12px;overflow:hidden}.head{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:12px 16px}.head h2{font-size:17px;margin:0}button,select{font:inherit;border-radius:6px;padding:6px 10px;background:#26364b;color:#e5edf7;border:1px solid #526782;cursor:pointer}img#photo{width:100%;aspect-ratio:16/9;object-fit:contain;display:block;background:#10161d}.stage{height:470px;position:relative}canvas{display:block;width:100%;height:100%;touch-action:none}.hint{position:absolute;bottom:10px;left:16px;font-size:13px;color:#9db2ca;pointer-events:none}.controls{padding:12px 16px}.legend,label,.tiny{font-size:13px;color:#aabdd2}.green{color:#75eda7}.pink{color:#f398de}input[type=range]{width:100%;accent-color:#b2cdf3}.tag{background:#5e4320;padding:2px 8px;border-radius:5px;font-size:13px}.status{padding:10px 0;color:#d7e7f8}.scope,details{margin-top:20px;padding:16px 20px;background:#18212d;border-radius:10px}a{color:#9fc9ff}table{width:100%;border-collapse:collapse;font-size:14px}td,th{text-align:left;padding:8px;border-bottom:1px solid #344155}.scope strong{color:#d5e2f2}@media(max-width:980px){.grid{grid-template-columns:1fr}.stage{height:420px}main{padding:15px}}</style>
<main><h1>여러 책상 · 같은 공간에 배치한 RGB 모델</h1><p>검증을 통과한 상판만 한 장씩 표시합니다. 책상마다 위치·크기·방향을 따로 맞췄고, 같은 높이로 강제하지 않았습니다.</p>
<div class="stats"><div class="stat"><strong id="count"></strong><span>서로 다른 검증 상판 모델</span></div><div class="stat"><strong id="repeat"></strong><span>재검출을 같은 모델로 확인</span></div><div class="stat"><strong id="quarantine"></strong><span>3D 불일치로 추가 배치 보류</span></div><div class="stat"><strong id="pooled"></strong><span>선택된 모델 검증 모서리 중앙값 · 1920px</span></div></div>
<div class="grid"><section class="panel"><div class="head"><h2>선택한 책상의 원본 검증</h2><select id="model"></select></div><img id="photo"><div class="controls"><div class="head" style="padding:0 0 8px"><span id="tag" class="tag"></span><span id="metrics" class="tiny"></span></div><div class="legend"><span class="green">초록: RGB 경계</span> · <span class="pink">분홍: 고정 모델의 재투영</span></div><input id="slider" type="range" min="0" step="1"><div class="head" style="padding:4px 0"><button id="prev">←</button><span id="frame"></span><button id="next">→</button></div><label><input id="overlay" type="checkbox" checked> 경계 표시</label> <label><input id="focus" type="checkbox" checked> 선택한 상판 확대</label><div class="status" id="modelstats"></div></div></section>
<section class="panel"><div class="head"><h2>같은 좌표계의 상판 모델</h2><button id="reset">전체 보기</button></div><div class="stage"><canvas id="scene"></canvas><div class="hint">클릭: 책상 선택 · 드래그: 회전 · 휠: 확대/축소</div></div><div class="controls"><div class="legend"><span class="green">초록: 선택한 상판</span> · 흰색: 다른 검증 상판</div><label><input id="path" type="checkbox"> 선택한 책상의 관측 위치</label><p class="tiny">바닥의 선은 좌표 격자입니다. 실제 바닥·벽·의자·다리는 아직 포함하지 않았고, 실측 크기도 검증 전입니다.</p></div></section></div>
<div class="scope"><strong>빈 곳은 아직 모델이 없는 영역입니다.</strong><p>후보의 추적·시차·재투영 기준을 통과한 부분만 남겼습니다. 상판의 둥근 실제 윤곽은 사각형 근사입니다. 이 결과가 방 전체의 정답 지도나 Gazebo 주행 검증을 뜻하지는 않습니다.</p><a href="scene.obj" download>전체 상판 OBJ</a> · <a id="oneobj" download>선택한 상판 OBJ</a> · <a href="result.json">모든 후보와 검증 수치</a> · <a href="validation.json">검사 기록</a> · <a href="review_all.jpg">원본 상판 검토 이미지</a></div>
<details><summary>검증 기준과 남은 범위</summary><p id="trialstats"></p><p id="withheld"></p><p>각 후보에서 시간 순서의 세 장마다 한 장을 상판 피팅에서 제외했습니다. 검증 중앙값 ≤4px, 95백분위 ≤10px, 피팅 8장·검증 4장 이상, 시차 2도와 카메라 이동 기준을 요구했습니다. 비슷한 상판은 공통 RGB 검출과 양방향 재투영으로 확인했고, 3D가 맞지 않으면 새 표면으로 쌓지 않았습니다.</p><p>RGB 카메라 위치 역시 추정값이며 실측 정답이 아닙니다. 길이는 물리적 미터로 검증되지 않았습니다. 흰 수평 상판 후보에 제한된 방법이며 객체 분류·가려진 면·실제 크기·방 전체·충돌 모델은 추가 검증이 필요합니다.</p><table><thead><tr><th>모델</th><th>시점</th><th>검증</th><th>중앙값</th><th>95백분위</th></tr></thead><tbody id="rows"></tbody></table></details></main>
<script>const D=__DATA__,$=id=>document.getElementById(id),M=D.models,S=D.summary;
const sub=(a,b)=>a.map((x,i)=>x-b[i]),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],norm=a=>{const n=Math.hypot(...a);return a.map(x=>x/n)};
$('count').textContent=S.models+'개';$('repeat').textContent=S.repeated_confirmations+'건';$('quarantine').textContent=S.withheld_existing_models+'개';$('pooled').textContent=S.pooled_held_out_median_px.toFixed(2)+' px';$('trialstats').textContent=`중복을 포함한 시작 후보 ${S.raw_trials}건 중 ${S.locally_passed_trials}건이 지역 검증을 통과했습니다. 서로 다른 지역 모델 ${S.locally_distinct_models}개 중 추가 관측과 맞지 않는 ${S.withheld_existing_models}개를 보류해 최종 ${S.models}개만 배치했습니다. 반복 확인 ${S.repeated_confirmations}건입니다. 후보 수는 실제 책상 수가 아닙니다.`;
$('withheld').textContent='배치 보류: '+S.withheld_model_ids.join(', ')+' — 추가 RGB 시점과 일치하지 않아 초기 모델도 합본에서 제외했습니다. 세부 재투영 값과 보류 모델은 result.json / withheld 폴더에 남겼습니다.';
M.forEach((m,i)=>{const option=document.createElement('option');option.value=i;option.textContent='책상 '+m.id.slice(-3)+' · '+m.held_out_median_px.toFixed(2)+'px';$('model').append(option);const row=document.createElement('tr');row.innerHTML=`<td>${m.id}</td><td>${m.tracked_views}</td><td>${m.held_out_views}</td><td>${m.held_out_median_px.toFixed(2)}px</td><td>${m.held_out_p95_px.toFixed(2)}px</td>`;$('rows').append(row)});
let selected=0,index=0;const slider=$('slider');function selectModel(i){selected=i;$('model').value=i;const m=M[i];const held=m.frames.map((f,j)=>({f,j})).filter(x=>x.f.held_out).sort((a,b)=>Math.abs(a.f.time-m.seed_time)-Math.abs(b.f.time-m.seed_time));slider.max=m.frames.length-1;slider.value=held[0].j;$('modelstats').textContent=`${m.tracked_views}개 시점 · 피팅 ${m.fit_views}장 · 검증 ${m.held_out_views}장`;$('metrics').textContent='검증 중앙값 '+m.held_out_median_px.toFixed(2)+'px';$('oneobj').href='models/'+m.id+'.obj';update()}
function update(){index=+slider.value;const m=M[selected],f=m.frames[index],kind=$('focus').checked?($('overlay').checked?'focus':'focus_rgb'):($('overlay').checked?'full':'full_rgb');$('photo').src='models/'+m.id+'/'+kind+'/'+f.name;$('photo').alt=m.id+' '+f.time.toFixed(3)+'초';$('tag').textContent=f.held_out?'검증 전용':'피팅에 사용';$('tag').style.background=f.held_out?'#5e4320':'#234663';const err=[...f.corner_errors_px].sort((a,b)=>a-b);$('frame').textContent=f.time.toFixed(3)+'초 · '+((err[1]+err[2])/2).toFixed(2)+'px';draw()}
$('model').onchange=()=>selectModel(+$('model').value);slider.oninput=update;$('focus').onchange=update;$('overlay').onchange=update;$('prev').onclick=()=>{slider.value=Math.max(0,index-1);update()};$('next').onclick=()=>{slider.value=Math.min(M[selected].frames.length-1,index+1);update()};document.addEventListener('keydown',e=>{if(e.key==='ArrowLeft')$('prev').click();if(e.key==='ArrowRight')$('next').click()});
const all=M.flatMap(m=>m.rectangle_vertices),lo=[0,1,2].map(j=>Math.min(...all.map(v=>v[j]))),hi=[0,1,2].map(j=>Math.max(...all.map(v=>v[j]))),center=lo.map((v,j)=>(v+hi[j])/2),size=Math.max(hi[0]-lo[0],hi[1]-lo[1]);const local=p=>sub(p,center).map(v=>v/size),verts=M.map(m=>m.rectangle_vertices.map(local));
let yaw=-.25,pitch=.85,distance=1.35,hit=[];const canvas=$('scene'),ctx=canvas.getContext('2d');
function draw(){const rect=canvas.getBoundingClientRect(),ratio=window.devicePixelRatio||1;canvas.width=Math.round(rect.width*ratio);canvas.height=Math.round(rect.height*ratio);ctx.setTransform(ratio,0,0,ratio,0,0);const w=rect.width,h=rect.height;ctx.clearRect(0,0,w,h);const grad=ctx.createLinearGradient(0,0,0,h);grad.addColorStop(0,'#172536');grad.addColorStop(1,'#0b121a');ctx.fillStyle=grad;ctx.fillRect(0,0,w,h);const eye=[distance*Math.cos(pitch)*Math.sin(yaw),-distance*Math.cos(pitch)*Math.cos(yaw),distance*Math.sin(pitch)],forward=norm(eye.map(x=>-x)),right=norm(cross(forward,[0,0,1])),up=cross(right,forward);function project(p){const q=sub(p,eye),z=dot(q,forward),f=Math.min(w,h)*1.55;return [w/2+f*dot(q,right)/z,h/2-f*dot(q,up)/z,z]}
ctx.strokeStyle='#536b8528';ctx.lineWidth=1;const ground=(0-center[2])/size;for(let a=-.7;a<=.701;a+=.1){for(const ends of [[[-.7,a,ground],[.7,a,ground]],[[a,-.7,ground],[a,.7,ground]]]){const p=project(ends[0]),q=project(ends[1]);if(p[2]>.01&&q[2]>.01){ctx.beginPath();ctx.moveTo(p[0],p[1]);ctx.lineTo(q[0],q[1]);ctx.stroke()}}}
if($('path').checked){const cameras=M[selected].camera_poses.map(f=>local(f.camera_to_world.map(r=>r[3])));ctx.strokeStyle='#d2ab67';ctx.lineWidth=1.5;let prior=null;cameras.forEach((c,j)=>{const p=project(c);if(p[2]<=.01)return;if(prior){ctx.beginPath();ctx.moveTo(prior[0],prior[1]);ctx.lineTo(p[0],p[1]);ctx.stroke()}prior=p;ctx.fillStyle=j===index?'#ffd995':'#859ab3';ctx.beginPath();ctx.arc(p[0],p[1],j===index?4:2,0,Math.PI*2);ctx.fill()});const c=project(cameras[index]);if(c[2]>.01){ctx.strokeStyle='#b89b6255';verts[selected].map(project).forEach(p=>{ctx.beginPath();ctx.moveTo(c[0],c[1]);ctx.lineTo(p[0],p[1]);ctx.stroke()})}}
const shapes=verts.map((v,i)=>({i,p:v.map(project)})).filter(s=>s.p.every(p=>p[2]>.01));shapes.sort((a,b)=>b.p.reduce((s,p)=>s+p[2],0)-a.p.reduce((s,p)=>s+p[2],0));hit=[];shapes.forEach(s=>{ctx.beginPath();s.p.forEach((p,j)=>j?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]));ctx.closePath();ctx.fillStyle=s.i===selected?'#a5e4bf':'#dce4ec';ctx.fill();ctx.strokeStyle=s.i===selected?'#4fe899':'#80a5c1';ctx.lineWidth=s.i===selected?2.5:1.2;ctx.stroke();const x=s.p.reduce((a,p)=>a+p[0],0)/4,y=s.p.reduce((a,p)=>a+p[1],0)/4;ctx.fillStyle='#20384b';ctx.font=(s.i===selected?'bold ':'')+'12px system-ui';ctx.fillText(M[s.i].id.slice(-3),x-10,y+4);hit.push(s)});ctx.fillStyle='#9db4cd';ctx.font='13px system-ui';ctx.fillText(S.models+'개 고정 상판 · 빈 곳은 미복원 영역',16,23)}
function inside(x,y,polygon){let yes=false;for(let i=0,j=polygon.length-1;i<polygon.length;j=i++){const a=polygon[i],b=polygon[j];if((a[1]>y)!==(b[1]>y)&&x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0])yes=!yes}return yes}
let drag=null,origin=null;canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY];origin=drag.slice();canvas.setPointerCapture(e.pointerId)};canvas.onpointermove=e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*.008;pitch=Math.max(.12,Math.min(1.5,pitch+(e.clientY-drag[1])*.006));drag=[e.clientX,e.clientY];draw()};canvas.onpointerup=e=>{if(origin&&Math.hypot(e.clientX-origin[0],e.clientY-origin[1])<4){const r=canvas.getBoundingClientRect();for(const s of [...hit].reverse()){if(inside(e.clientX-r.left,e.clientY-r.top,s.p)){selectModel(s.i);break}}}drag=null;origin=null};canvas.addEventListener('wheel',e=>{e.preventDefault();distance=Math.max(.6,Math.min(5,distance*Math.exp(e.deltaY*.001)));draw()},{passive:false});$('path').onchange=draw;$('reset').onclick=()=>{yaw=-.25;pitch=.85;distance=1.35;draw()};new ResizeObserver(draw).observe(canvas);selectModel(0);
</script></html>'''
    (OUT/'report.html').write_text(template.replace('__DATA__',json.dumps(data,ensure_ascii=False).replace('</','<\\/')))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
