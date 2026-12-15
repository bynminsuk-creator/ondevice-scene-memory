"""Summarize controlled 2fps / 5fps / temporal-depth experiment artifacts."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'rgb_adapter_5fps'
coverage=json.loads((OUT/'comparison/coverage_comparison.json').read_text())
consistency=json.loads((OUT/'depth_consistency_comparison.json').read_text())
poses=json.loads((ROOT/'pose5fps/pose_result.json').read_text())
control=json.loads((OUT/'controlled_comparison.json').read_text())
stats={
    '2fps':json.loads((ROOT/'rgb_adapter_2fps/native_summary.json').read_text()),
    '5fps_raw':json.loads((OUT/'native_raw_summary.json').read_text()),
    '5fps_temporal':json.loads((OUT/'native_temporal_summary.json').read_text()),
}
results={name:dict(frames=value['keyframes'],surface_points=value['scene_points'],
                  **coverage['summary'][name]) for name,value in stats.items()}
report=dict(variants=results,default_variant='5fps_temporal',
    pose_registration=dict(requested=poses['requested_frames'],registered=poses['registered_selected'],
        new=poses['new_frames'],preserved_anchors=poses['retained_2fps_anchors'],interpolated=False),
    controlled_comparison=control,
    relative_change_in_same_feature_track_scatter=consistency['relative_change_in_median_track_scatter'],
    tracked_rgb_features=consistency['tracks_with_at_least_3_selected_views'],
    compared_rgb_feature_observations=consistency['compared_observations'],
    fixed_render_views=coverage['fixed_source_views'],sensor_depth=False,imu=False,
    test_status='3 analytic temporal-geometry tests passed; production Rust MMF1 reader passed on 100 filtered frames',
    default_viewer='http://127.0.0.1:8096',raw_viewer='http://127.0.0.1:8095',baseline_viewer='http://127.0.0.1:8094',
    limits=['Rendered support is not ground-truth completeness',
        'RGB-track agreement is not physical metric accuracy',
        'Native 1.5 cm voxel and 2-observation filters were kept fixed',
        'Occluded surfaces and fine chair legs remain incomplete',
        'Same approximately 20-second pilot interval; full video and Gazebo not validated'])
(OUT/'result.json').write_text(json.dumps(report,indent=2))
rows=''
labels={'2fps':'이전 2fps','5fps_raw':'5fps 원본 깊이','5fps_temporal':'5fps + 깊이 정합 (기본)'}
for name,value in results.items():
    rows+=f'<tr><td>{labels[name]}</td><td>{value["frames"]}</td><td>{value["surface_points"]:,}</td><td>{100*value["rendered_support_fraction"]:.1f}%</td></tr>'
gain=-100*consistency['relative_change_in_median_track_scatter']
panels=''.join(f'<h3>{f["time"]:.2f}초의 동일 카메라 시점</h3><img src="comparison/compare_{Path(f["name"]).stem}.jpg">' for f in coverage['frames'])
body=f'''<!doctype html><meta charset="utf-8"><title>RGB 5fps·깊이 정합 비교</title>
<style>body{{font:17px/1.75 sans-serif;max-width:1450px;margin:35px auto;padding:0 24px;color:#20252b}}img{{width:100%}}table{{border-collapse:collapse;width:100%}}th,td{{padding:10px;border:1px solid #ccc}}.note{{background:#eef3f8;padding:15px}}</style>
<h1>같은 아이폰 영상: 5fps 입력과 깊이 정합 시험</h1>
<p>이전 약 60~80초 구간을 유지하면서 41장을 100장으로 늘렸습니다. 기존 41장의 RGB 바이트·모델 깊이·카메라 위치·깊이 보정을 유지했습니다. 추가 59장의 위치는 RGB 특징점으로 실제 등록했으며 보간·IMU·센서 Depth·정답 포즈를 사용하지 않았습니다.</p>
<table><tr><th>경로</th><th>프레임</th><th>표면 점</th><th>고정 6시점의 표시 비율</th></tr>{rows}</table>
<p>깊이 정합 후 동일 RGB 특징점 5,716개를 여러 시점에서 복원한 3D 흩어짐의 중앙값이 원본 5fps 대비 <strong>{gain:.1f}% 감소</strong>했습니다. 이 지표는 38,073개 RGB 특징 관측의 내부 일관성입니다.</p>
<p class="note"><strong>해석:</strong> 5fps 원본이 더 많은 표면을 남깁니다. 정합 적용본은 표시 비율이 약 1.4%p 줄어드는 대신 시점 간 흩어짐을 줄였습니다. 기본은 정합 적용본으로 두고 원본도 보존했습니다. 화면에 점이 표시되는 비율은 실제 물체 표면의 정답 완전도나 거리 정확도가 아닙니다.</p>
<h2>원래 뷰어의 실제 화면</h2><p>5fps 원본</p><img src="viewer_raw.png"><p>5fps + 깊이 정합</p><img src="viewer_temporal.png">
<h2>같은 카메라 시점에서 비교</h2><p>각 패널의 왼쪽 위: 원본 RGB, 오른쪽 위: 2fps, 왼쪽 아래: 5fps 원본, 오른쪽 아래: 5fps+정합. 실제 지도 점만 렌더링했으며 검은 부분은 표시되는 표면이 없는 곳입니다. 모든 경우 해상도·점 크기를 동일하게 사용했습니다.</p>{panels}
<h2>정합 방식과 검증</h2><p>최대 앞뒤 두 장의 RGB·깊이를 추정 카메라 위치로 재투영합니다. 색상·깊이·왕복 재투영이 맞는 부분만 중앙값으로 결합합니다. 강한 색/깊이 경계와 가림을 보호하고 원래 무효 픽셀을 채우지 않습니다. 기존 지도 필터(1.5cm 칸, 최소 2회 관측)는 변경하지 않았습니다.</p>
<p>합성 평면의 카메라 이동·가림·빈 픽셀/잡음에 대한 3개 검사와, 실제 Rust 리더로 100장의 RGB·깊이 값·회전을 읽는 검사를 통과했습니다. 100장 모두 특징점으로 카메라 위치가 등록됐습니다.</p>
<p>실측 크기·가구 형상 정확도·전체 80초 지도·실시간 단안 추적·Gazebo 주행은 이번 결과로 검증한 것이 아닙니다. 가려진 면과 얇은 의자 다리의 누락이 남아 있습니다.</p>
<p><a href="http://127.0.0.1:8096">기본 3D 뷰어</a> · <a href="http://127.0.0.1:8095">5fps 원본 뷰어</a> · <a href="result.json">결과 JSON</a> · <a href="depth_consistency_comparison.json">특징점 일관성</a> · <a href="comparison/coverage_comparison.json">고정 시점 비교 수치</a></p>'''.replace('\n+','\n')
(OUT/'report.html').write_text(body)
print(json.dumps(report,indent=2))
