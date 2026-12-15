"""Report both the improvements and the remaining desk-region regression."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'rgb_adapter_refined'
geometry=json.loads((OUT/'comparison/surface_comparison.json').read_text())
spatial=json.loads((OUT/'spatial_result.json').read_text())
multiview=json.loads((OUT/'multiview_result.json').read_text())
cleanup=json.loads((OUT/'cleanup_result.json').read_text())
plane=json.loads((OUT/'tabletop_result.json').read_text())
check=json.loads((OUT/'validation.json').read_text())
measure={(r['variant'],r['region']):r for r in geometry['measurements']}
comparisons={}
for region in ('wall','desk_left','desk_right'):
    a,b=measure[('before',region)],measure[('clean',region)]
    comparisons[region]=dict(before_width=a['central_90_width'],after_width=b['central_90_width'],
        relative_width_change=b['central_90_width']/a['central_90_width']-1,
        before_image_cell_support=a['image_cell_support'],after_image_cell_support=b['image_cell_support'])
report=dict(status='partial_improvement; wall improved, desk regions mixed',
    candidate_viewer='http://127.0.0.1:8102',previous_viewer='http://127.0.0.1:8097',
    input_frames=418,output_points=cleanup['output_points'],
    excluded_additional_frame='frame_0114.jpg (57.405 s): only 28 reliable scale constraints after RGB track filtering',
    fixed_source_surface_comparison=comparisons,
    held_out_landmark_observations=spatial['held_out_observations'],
    held_out_median_relative_depth_before=spatial['before_median_relative'],
    held_out_median_relative_depth_after=spatial['after_median_relative'],
    structural_prior=plane['assumption'],
    rgb_corner_triangulations=plane['triangulated_corner_observations'],
    common_height_inliers=plane['height_inliers'],independent_corner_source_frames=plane['independent_source_frames'],
    strict_variant_kept_fraction=multiview['mean_supported_fraction'],
    strict_variant_selected=False,original_preserved=True,validation=check,
    sensor_depth=False,imu=False,metric_accuracy_validated=False,
    geometry_only_cleanup=True,cleanup_keeps_planar_run_object_and_occupancy_records=True,
    limitations=['Wall result is one manually selected source-image region, not all walls',
        'One desk region became thicker; overlap is not solved everywhere',
        'Thin desk prior is imposed structure, not independent shape accuracy validation',
        'White horizontal patches can include objects other than matching desks',
        'Missing faces, chair/front-panel fragments and spatially varying RGB pose/depth error remain',
        'Gazebo mesh, collisions, true dimensions and navigation are not validated'])
(OUT/'result.json').write_text(json.dumps(report,indent=2))
labels={'wall':'벽 영역','desk_left':'책상 영역 A','desk_right':'책상 영역 B'}
rows=''
for name,r in comparisons.items():
    change=100*r['relative_width_change']
    rows+=f'<tr><td>{labels[name]}</td><td>{r["before_width"]:.4f}</td><td>{r["after_width"]:.4f}</td><td>{change:+.1f}%</td><td>{100*r["before_image_cell_support"]:.1f}% → {100*r["after_image_cell_support"]:.1f}%</td></tr>'
rois=''.join(f'<h3>{labels[r["name"]]} / {r["frame"]}</h3><img src="comparison/roi_before_{r["name"]}.jpg">' for r in geometry['regions'])
body=f'''<!doctype html><meta charset="utf-8"><title>RGB 지도 형상 정리 — 1차 결과</title>
<style>body{{font:17px/1.75 sans-serif;max-width:1450px;margin:32px auto;padding:0 24px;color:#20252b}}img{{width:100%}}table{{width:100%;border-collapse:collapse}}td,th{{padding:10px;border:1px solid #ccc}}.note{{padding:16px;background:#eef3f8}}.limit{{padding:16px;background:#fff0df}}</style>
<h1>벽 잡음·책상 겹침: 1차 형상 정리</h1>
<p class="note">선택한 벽 영역의 두께가 약 {-100*comparisons['wall']['relative_width_change']:.0f}% 줄었습니다. 책상 일부는 수평면으로 정돈했지만 다른 책상 영역에는 겹침이 남아 있습니다. 전체 형상 정리가 끝났다는 결과는 아닙니다. 이전 지도는 보존했습니다.</p>
<p><a href="http://127.0.0.1:8102">정리한 실험 지도</a> · <a href="http://127.0.0.1:8097">이전 전체 지도</a> · <a href="http://127.0.0.1:8099">공간별 깊이·재관측 보정</a> · <a href="http://127.0.0.1:8100">엄격한 관측 필터 — 누락이 커서 미채택</a></p>
<h2>실제 뷰어 화면</h2><img src="before_after.jpg">
<h2>같은 원본 영역의 형상 비교</h2><table><tr><th>영역</th><th>이전 두께</th><th>정리 후 두께</th><th>변화</th><th>영상 칸 표시 범위</th></tr>{rows}</table>
<p>두께는 해당 영역의 점들을 강건하게 맞춘 평면 법선 방향의 중앙 90% 폭입니다. 길이는 모델에 맞춘 추정 단위이며 실측 미터가 아닙니다. 칸 표시 범위는 원본 영역을 4픽셀 칸으로 나누어 실제 지도 점이 있는 칸을 셉니다. 앞판·옆면과의 구분, 보이지 않는 면까지의 정확도를 뜻하지 않습니다.</p>
<p class="limit">책상 영역 A는 이 지표가 오히려 나빠졌습니다. 상판·앞판의 분리와 구간별 중복을 더 확인해야 합니다. 영역 B의 얇아짐은 수평 상판 가정의 효과이며 독립적인 실제 형상 정확도 검증이 아닙니다.</p>
<h2>적용한 보정</h2><p>약하게 삼각측량된 RGB 특징점을 걸러 전체 카메라 위치·렌즈값을 함께 보정했습니다. 이후 RGB 특징점 깊이로 역깊이 보정과 색 경계를 지키는 지역 보정을 적용했습니다. 최대 가까운 4시점과 4초 이상 떨어진 4시점을 비교해 가림을 구분하고, 다른 두 시점에서 빈 공간으로 확인되는 점을 제외했습니다.</p>
<p>보정에 쓰지 않은 특징점 관측 {spatial['held_out_observations']:,}건에서 추정 RGB 형상 대비 상대 깊이 차이 중앙값은 {100*spatial['before_median_relative']:.2f}% → {100*spatial['after_median_relative']:.2f}%였습니다. RGB로 만든 추정 형상 내부 비교이며 실제 거리 정확도는 아닙니다.</p>
<p>특징점이 적은 흰 상판은 모서리의 RGB 광학 흐름을 추적해 삼각측량했습니다. 총 {plane['triangulated_corner_observations']}개 관측 중 {plane['height_inliers']}개가 공통 높이를 지지했고 독립 원본 프레임은 {plane['independent_source_frames']}장입니다. 같은 종류 책상이 수평의 공통 높이를 가진다는 구조 가정을 적용했습니다. 관측된 흰 상판만 조정하고 빈 부분을 채우지 않았습니다. 마지막으로 세계 칸의 중복 점을 합치고 고립된 {cleanup['isolated_points_removed']:,}개 점을 제외했습니다.</p>
<p>엄격한 필터는 픽셀의 약 {100*multiview['mean_supported_fraction']:.0f}%만 남겨 책상·벽 누락이 커져 미채택했습니다. 최종 후보는 {cleanup['output_points']:,}개 점입니다. 점 수 감소 자체는 정확도 개선이 아닙니다.</p>
<h2>측정한 원본 영역</h2>{rois}<h2>검사와 범위</h2><p>이동 평면, 가림, 잘못된 앞쪽 표면, 희소 깊이 보정, 빈 픽셀, 바닥·수직벽·색 있는 의자 보존에 관한 6개 검사를 통과했습니다. 실제 Rust 리더로 418장 입력도 검사했습니다.</p>
<p class="limit">마지막 점 정리 후에는 객체 기록과 2D 점유 지도를 다시 계산하지 않았습니다. 실제 치수·Gazebo 메시·충돌·주행 검증은 남아 있습니다. RGB 센서 영상만 사용했으며 Depth 센서와 IMU는 사용하지 않았습니다.</p>
<p><a href="result.json">결과 JSON</a> · <a href="comparison/surface_comparison.json">모든 실험의 측정값</a> · <a href="spatial_result.json">깊이 보정 검증</a> · <a href="cleanup_result.json">정리 내역</a></p>'''
(OUT/'report.html').write_text(body)
print(json.dumps({k:v for k,v in report.items() if k!='limitations'},indent=2))
