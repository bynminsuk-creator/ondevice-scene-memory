"""Write the full-video experiment's measured results and local review page."""
import argparse
import html
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'rgb_adapter_full5fps'
parser = argparse.ArgumentParser()
parser.add_argument('--default-depth', choices=['4','6'], required=True)
args = parser.parse_args()
coverage = json.loads((OUT/'comparison/coverage_comparison.json').read_text())
poses = json.loads((ROOT/'pose_full5fps/pose_result.json').read_text())
adapter = json.loads((OUT/'adapter_result.json').read_text())
validation = json.loads((OUT/'validation.json').read_text())
quality = json.loads((OUT/'input_quality.json').read_text())
pilot = json.loads((ROOT/'rgb_adapter_5fps/adapter_result.json').read_text())
inputs = json.loads((OUT/'inputs.json').read_text())
old_frames = {f['name']:f for f in pilot['frames_detail']}
frames = {f['name']:f for f in adapter['frames_detail']}
shared = set(frames) & set(old_frames)
rgb_equal = all((OUT/'rgb'/n).read_bytes()==(ROOT/'rgb_adapter_5fps/rgb'/n).read_bytes() for n in shared)
pose_delta = max(float(np.max(np.abs(np.array(frames[n]['camera_to_world'])-
    old_frames[n]['camera_to_world']))) for n in shared)
correction_delta = max(abs(frames[n]['correction']-old_frames[n]['correction']) for n in shared)
if len(shared)!=len(old_frames) or not rgb_equal or pose_delta>1e-5 or correction_delta>1e-8:
    raise ValueError('Full and pilot inputs do not retain the controlled common views')
results={}
for variant, summary_file in [('pilot_20s_depth4', ROOT/'rgb_adapter_5fps/native_temporal_summary.json'),
    ('full_depth4',OUT/'native_temporal_summary.json'),
    ('full_depth6',OUT/'native_temporal_depth6_summary.json')]:
    stats=json.loads(summary_file.read_text())
    rows=[r for r in coverage['per_view'] if r['variant']==variant and 25<=r['time']<=55]
    results[variant]=dict(frames=stats['keyframes'],surface_points=stats['scene_points'],
        fixed_view_display_support=coverage['summary'][variant]['rendered_support'],
        additional_interval_display_support=float(np.mean([r['rendered_support'] for r in rows])),
        additional_interval_white_region_support=float(np.mean([r['white_region_support'] for r in rows])),
        additional_interval_rgb_track_median_relative_residual=float(np.median([
            r['median_relative_residual_to_rgb_geometry'] for r in rows
            if r['median_relative_residual_to_rgb_geometry'] is not None])))
registered_intervals=[]
for a,b in [(0,20),(20,40),(40,60),(60,81)]:
    requested=sum(a<=f['timestamp_seconds']<b for f in
        json.loads((ROOT/'pose_full5fps/selected_frames.json').read_text())['frames'])
    registered=sum(a<=f['time']<b for f in inputs['frames'])
    registered_intervals.append(dict(start=a,end=min(b,80.31),requested=requested,registered=registered))
report=dict(variants=results,requested_frames=poses['requested_frames'],
    registered_frames=poses['registered_frames'],processed_frames=len(adapter['frames_detail']),
    start=min(f['time'] for f in inputs['frames']),end=max(f['time'] for f in inputs['frames']),
    missing_rgb_views=poses['missing'],intervals=registered_intervals,
    rejected_registered_views=quality['rejected'],
    selected_variant=f'full_depth{args.default_depth}',
    viewer='http://127.0.0.1:'+('8097' if args.default_depth=='4' else '8098'),
    common_pilot_views=len(shared),common_rgb_identical=rgb_equal,
    common_pose_max_delta=pose_delta,common_depth_correction_max_delta=correction_delta,
    validation=validation,sensor_depth=False,imu=False,pose_interpolation=False,
    metric_accuracy_validated=False,
    limits=['RGB-derived camera poses and learned depth; no sensor depth or IMU',
        'Depth limits use model-estimated units, not independently measured meters',
        'Display support and sparse RGB agreement are not ground-truth completeness or physical accuracy',
        'Occluded surfaces, thin structures and overlapping/noisy predicted surfaces remain',
        'Gazebo mesh, collision geometry and navigation not yet validated'])
(OUT/'result.json').write_text(json.dumps(report,indent=2))
labels={'pilot_20s_depth4':'이전 60~80초 / 제한 4',
        'full_depth4':'전체 등록 구간 / 제한 4','full_depth6':'전체 등록 구간 / 제한 6'}
table=''.join(f'<tr><td>{labels[k]}</td><td>{r["frames"]}</td><td>{r["surface_points"]:,}</td>'
    f'<td>{100*r["additional_interval_display_support"]:.1f}%</td></tr>' for k,r in results.items())
panels=''.join(f'<h3>{r["time"]:.2f}초</h3><img loading="lazy" src="comparison/compare_{Path(r["name"]).stem}.jpg">'
    for r in coverage['source_views'])
missing=', '.join(f'{r["timestamp_seconds"]:.2f}초' for r in poses['missing']) or '없음'
body=f'''<!doctype html><meta charset="utf-8"><title>아이폰 RGB 전체 구간 재구성</title>
<style>body{{font:17px/1.7 sans-serif;max-width:1450px;margin:32px auto;padding:0 24px;color:#20252b}}img{{width:100%}}table{{width:100%;border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:10px}}.note{{background:#eef3f8;padding:16px}}</style>
<h1>아이폰 RGB: 누락 구간 추가와 거리 제한 비교</h1>
<p>영상 전체에서 고른 {poses['requested_frames']}장 중 {poses['registered_frames']}장의 카메라 위치를 기존 지도의 좌표계에 RGB 특징점으로 등록했습니다.
실제 지도 입력은 {len(adapter['frames_detail'])}장, {report['start']:.2f}~{report['end']:.2f}초입니다.
등록 결과 중 지지 특징점 부족·위치 점프로 {len(quality['rejected'])}장을 추가 제외했습니다. 위치를 등록하지 못한 시점: {html.escape(missing)}.</p>
<p>이전 100장의 RGB·카메라 위치·깊이 보정은 유지했습니다. 다른 SfM 컴포넌트를 임의로 붙이거나 위치를 보간하지 않았습니다. 센서 Depth와 IMU를 사용하지 않았습니다.</p>
<table><tr><th>지도</th><th>입력 장수</th><th>표면 점</th><th>추가 구간 30~50초의 고정 시점 표시 비율</th></tr>{table}</table>
<p class="note">표시 비율은 동일한 원본 카메라·해상도·점 크기로 실제 지도 점을 렌더링한 화면의 비율입니다. 실제 책상 표면의 정답 완전도나 거리 정확도가 아닙니다. 거리 제한 4·6도 모델 예측에 맞춘 단위이며 실측 미터가 아닙니다.</p>
<p><a href="{report['viewer']}">선택한 3D 뷰어</a> · <a href="http://127.0.0.1:8097">전체 / 제한 4</a> · <a href="http://127.0.0.1:8098">전체 / 제한 6</a> · <a href="http://127.0.0.1:8096">이전 20초</a></p>
<h2>실제 뷰어 화면</h2><img src="viewer_full.png">
<h2>원본과 같은 시점에서 비교</h2><p>왼쪽 위: 원본. 오른쪽 위: 이전 20초 지도. 왼쪽 아래: 전체 등록 구간 / 제한 4. 오른쪽 아래: 같은 입력 / 제한 6. 검은 부분은 표시되는 표면이 없는 곳입니다.</p>{panels}
<h2>검증과 남은 범위</h2><p>검증 기록: {html.escape(json.dumps(validation,ensure_ascii=False))}</p>
<p>가려진 면, 얇은 의자 다리, 예측 표면의 두께·겹침은 남아 있습니다. 실제 치수, Gazebo용 메시·충돌 모델과 주행은 아직 검증하지 않았습니다.</p>
<p><a href="result.json">결과 수치</a> · <a href="comparison/coverage_comparison.json">고정 시점 비교</a> · <a href="trajectory_check.json">카메라 궤적 검사</a></p>'''
(OUT/'report.html').write_text(body)
print(json.dumps({k:v for k,v in report.items() if k not in ('missing_rgb_views','limits')},indent=2))
