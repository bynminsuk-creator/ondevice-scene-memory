"""Publish the failed alignment experiment honestly, preserving the baseline."""
import hashlib,json
from pathlib import Path
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'local_desk_alignment';BASE=ROOT/'rgb_adapter_5fps'


def main():
    record=json.loads((OUT/'alignment_result.json').read_text())
    if record['accepted']:raise ValueError('This rejection report is not an adoption path')
    baseline=json.loads((ROOT/'selected_baseline.json').read_text());checks={}
    for name,expected in baseline['artifact_sha256'].items():
        checks[name]=hashlib.sha256((BASE/name).read_bytes()).hexdigest()==expected
    frozen=Path(baseline['checkpoint'])/'memory_temporal';live=BASE/'memory_temporal'
    frozen_files=[p for p in frozen.rglob('*') if p.is_file()]
    checks['all_native_files_equal_checkpoint']=all((live/p.relative_to(frozen)).read_bytes()==p.read_bytes() for p in frozen_files)
    if not all(checks.values()):raise ValueError(f'Baseline modified: {checks}')
    extras=json.loads((OUT/'extra_poses.json').read_text());revisits=json.loads((OUT/'revisits.json').read_text())
    held=[f for f in record['frames'] if f['held_out']]
    picks=[held[0],held[len(held)//2],held[-1]]
    sheet=Image.new('RGB',(1500,420),'#17202b');draw=ImageDraw.Draw(sheet)
    import numpy as np
    for i,row in enumerate(picks):
        image=Image.open(OUT/'overlays'/row['name']);quad=np.array(row['observed_corners'])*2/3
        lo=np.floor(quad.min(0)-[35,50]).astype(int);hi=np.ceil(quad.max(0)+[35,40]).astype(int)
        image=image.crop((max(0,lo[0]),max(0,lo[1]),min(1280,hi[0]),min(720,hi[1])))
        image.thumbnail((480,350));sheet.paste(image,(i*500+(500-image.width)//2,55))
        draw.text((i*500+16,15),f'HELD OUT RGB  {row["time"]:.3f}s',fill='white')
    sheet.save(OUT/'heldout_review.jpg',quality=95)
    reasons=[]
    if min(record['corner_parallax_degrees'])<=2:reasons.append('insufficient_parallax')
    if record['held_out_after']['median_px']>=record['held_out_before']['median_px']*.65:reasons.append('insufficient_independent_improvement')
    outcome=dict(status='rejected_no_map_change',applied=False,rejection_reasons=reasons,baseline_checks=checks,
        baseline_url='http://127.0.0.1:8096',report_url='http://127.0.0.1:8116/report.html',
        original_patch_approved=False,remaining_desks_fixed=False,corrected_map_created=False,
        tracked_RGB_views=record['tracked_views'],training_views=record['fit_views'],heldout_views=record['held_out_views'],
        independently_localized_extra_RGB_views=len(extras['frames']),revisit_candidates=len(revisits['projected_candidates']),
        verified_full_contour_revisits=len(revisits['detected_revisits']),
        limits='Virtual tabletop edge intersections only, not true measured corners. Low reprojection error in nearly rotational views does not validate surface height, room alignment, or metric scale.')
    (OUT/'outcome.json').write_text(json.dumps(outcome,indent=2))
    before=record['held_out_before'];after=record['held_out_after'];parallax=record['corner_parallax_degrees']
    (OUT/'report.html').write_text(f'''<!doctype html><html lang="ko"><meta charset="utf-8"><link rel="icon" href="data:,"><title>책상 정렬 검증 · 보정 미적용</title>
<style>body{{max-width:1400px;margin:30px auto;padding:0 24px;background:#151d27;color:#e6edf7;font:18px/1.7 system-ui}}a{{color:#8bcaff}}img{{width:100%}}td,th{{padding:12px;border:1px solid #66788a}}table{{border-collapse:collapse}}.result{{padding:20px;background:#493724;border:1px solid #ce984e}}</style>
<h1>책상 한 곳 정렬 검증 — 보정 미적용</h1><p class="result">이 시도는 검증을 통과하지 못했다. 선택한 기존 100장 지도와 기본 3D 뷰어를 유지했다. 이전 보충본도 정렬 미검증 상태이며, 나머지 책상들의 어긋남은 아직 해결하지 못했다.</p>
<p><a href="http://127.0.0.1:8096">기존 Scene Memory 3D 뷰어 열기</a> · <a href="outcome.json">보존 검사 및 판정</a> · <a href="alignment_result.json">전체 관측과 수치</a></p>
<p>기존 점과 카메라를 고정한 채, 원본 RGB 중간 프레임의 카메라 24개를 주변 특징점으로 추가 추정했다. 대상 책상 영역은 이 위치 추정에서 제외했다. 같은 책상을 추적한 {record['tracked_views']}개 시점 중 {record['fit_views']}개로 보정하고, 나머지 {record['held_out_views']}개 시점으로 검사했다. 깊이 센서·IMU·새 가구 도형은 사용하지 않았다.</p>
<table><tr><th>보정에 사용하지 않은 RGB 프레임</th><th>보정 전</th><th>후보 보정 후 · 미적용</th></tr>
<tr><td>모서리 재투영 오차 중앙값 · 원본 1920×1080</td><td>{before['median_px']:.2f}px</td><td>{after['median_px']:.2f}px</td></tr><tr><td>오차 95백분위</td><td>{before['p95_px']:.2f}px</td><td>{after['p95_px']:.2f}px</td></tr></table>
<p>책상 모서리별 최대 시차는 {min(parallax):.2f}~{max(parallax):.2f}도였다. 사전에 둔 최소 2도 조건과 오차 35% 이상 감소 조건을 충족하지 못했다. 원래 표면도 이 좁은 시점 범위의 RGB에는 잘 맞아서, 영상 오차가 조금 줄었다고 공간상의 높이·깊이가 맞아졌다고 판단할 수 없다.</p>
<img src="heldout_review.jpg" alt="독립 RGB 검증 시점 세 곳의 실제 책상 경계와 재투영"><p>초록: 영상에서 검출한 경계 · 빨강: 원래 보충 표면의 기준 모서리 · 자홍: 미적용 보정 후보. 둥근 상판 외곽의 직선 교차점을 사용한 조건부 검증이다. 이 윤곽을 새 상판으로 만들지 않았다.</p>
<p>나머지 영상에서도 투영상 후보 27개를 확인했지만, 같은 책상의 온전한 윤곽과 식별 근거를 함께 확보한 추가 시점은 찾지 못했다. 이는 영상에 추가 정보가 전혀 없다는 증명은 아니다. 현재 자동 검증으로 안전하게 채택할 근거가 부족하다는 뜻이다.</p>
<p>다음 입력에서는 같은 책상을 화면 안에 유지하며 옆으로 이동해 찍는 RGB 구간이 필요하다. 책상 상판·앞판·주변 바닥이 함께 보이고 기존 지도 구간과 겹치도록 촬영하면 깊이와 위치를 구분할 관측을 늘릴 수 있다. 실제 거리 단위 정확도는 아직 검증하지 않았다.</p>
<p>선택한 기준 지도: {baseline['surface_points']:,}점 · 원본 파일 해시와 모든 native 지도 파일이 저장된 체크포인트와 일치함.</p></html>''')
    print(json.dumps(outcome,indent=2))


if __name__=='__main__':main()
