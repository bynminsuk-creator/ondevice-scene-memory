"""Write an auditable experiment report; no new 3D viewer UI."""
import html
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'video_depth_pilot'


def main():
    depth=json.loads((OUT/'depth_comparison.json').read_text())
    maps=json.loads((OUT/'map_comparison.json').read_text())
    names=dict(single='기존 단일 이미지 모델',video='영상 모델 · 약 5fps 입력',video_dense='영상 모델 · 원본 30fps 입력',video_global='영상 모델 · 공통 스케일')
    region_names=dict(wall_55s='벽 · 55초',desk_50s='책상 A · 50초',desk_65s='책상 B · 65초',board_80s='칠판 · 80초')
    result=dict(status='partial_improvement_not_adopted',default_replacement_recommended=False,
        compared_frames=depth['prediction']['frames'],source_range_seconds=[depth['prediction']['start'],depth['prediction']['end']],
        dense_rgb_context_frames=depth['dense_prediction']['context_frames'],same_camera_poses=True,
        same_rgb=True,same_mapping_settings=True,measured_depth=False,imu=False,metric_accuracy_validated=False,
        sparse_geometry=depth['variants'],surface_geometry=maps['variants'],
        conclusion='Video depth alone did not consistently improve this reconstruction. Some planar regions become thinner, while others worsen; dense original RGB context also fails to reduce held-out 3D-track scatter. Keep the existing main map and original viewer.',
        validation=json.loads((OUT/'stream_validation.json').read_text()),
        viewer_urls=dict(single='http://127.0.0.1:8105',video='http://127.0.0.1:8106',video_dense='http://127.0.0.1:8107'),
        unchanged_main_viewer='http://127.0.0.1:8102')
    (OUT/'result.json').write_text(json.dumps(result,indent=2))
    columns=['single','video','video_dense']
    rows=[]
    for region in maps['regions']:
        values=[]
        for variant in columns:
            row=next(r for r in maps['variants'][variant]['regions'] if r['name']==region['name'])
            width=row['plane']['central_90_width'] if row['plane'] else None
            values.append(f'<td>{width:.4f}<br><small>화면 지지율 {row["image_cell_support"]:.1%}</small></td>' if width is not None else '<td>측정 불충분</td>')
        rows.append(f'<tr><th>{region_names[region["name"]]}</th>{"".join(values)}</tr>')
    track_rows=[]
    for variant in columns:
        row=depth['variants'][variant]
        track_rows.append(f'<tr><th>{names[variant]}</th><td>{row["held_out_track_scatter_estimated_units"]["median"]:.4f}</td><td>{row["held_out_sparse_relative_error"]["median"]:.2%}</td></tr>')
    source=json.dumps(result,indent=2,ensure_ascii=False)
    document=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><link rel="icon" href="data:,"><title>영상 깊이 모델 비교</title>
<style>body{{font:16px/1.65 system-ui,sans-serif;background:#161b22;color:#e5e7eb;max-width:1300px;margin:35px auto;padding:0 20px}}a{{color:#80c6ff}}table{{border-collapse:collapse;width:100%;margin:22px 0}}td,th{{border:1px solid #46505e;padding:12px;text-align:left}}small{{color:#b8c1cb}}img{{width:100%;height:auto}}code,pre{{white-space:pre-wrap;overflow-wrap:anywhere}}.links a{{margin-right:22px}}</style>
<h1>영상 깊이 모델만 바꾸면 겹침이 줄어드는가?</h1>
<p><strong>일부 표면은 개선됐지만 전체 교체는 권하지 않음.</strong> 50~80초의 동일한 167장과 카메라 위치, 입력 해상도 518, 누적 설정을 비교했다. 원본 901장의 RGB 문맥을 이용하는 추가 시험도 진행했다.</p>
<p class="links"><a href="http://127.0.0.1:8102">기존 기본 지도</a>{''.join(f'<a href="{result["viewer_urls"][v]}">{names[v]} · 기존 3D 뷰어</a>' for v in columns)}</p>
<h2>표면 두께와 누락</h2><p>표면 점의 중앙 90% 두께. 단위는 기존 SfM 좌표계의 추정 단위이며 실측 미터가 아니다. 작은 값이 얇은 표면을 뜻하지만 지지율이 낮아지면 누락의 영향도 고려해야 한다.</p>
<table><tr><th>관측 영역</th>{''.join(f'<th>{names[v]}</th>' for v in columns)}</tr>{''.join(rows)}</table>
<p>동일한 수동 RGB 영역과 색상 조건, 기존 깊이 기준 ±0.75 범위를 사용했다. 앞면만 선택하는 z-buffer를 쓰지 않아 이 범위의 중복 층도 두께에 포함된다. 이 결과는 정확한 위치·실제 치수의 검증이 아니다.</p>
<h2>여러 시점의 RGB 특징점 일관성</h2><table><tr><th>모델</th><th>3D 흩어짐 중앙값 · 작을수록 좋음</th><th>SfM 깊이와 상대 차이 중앙값</th></tr>{''.join(track_rows)}</table>
<p>깊이 스케일 보정에 사용하지 않은 동일한 특징점 ID로 평가했다. 카메라 위치 추정에는 이 특징점들이 사용됐으므로 독립된 정답 평가가 아니다. 관측이 3개 이상인 특징점 16,395개를 대상으로 했다.</p>
<h2>동일한 카메라에서 렌더링한 지도</h2><p>왼쪽부터 원본 RGB, 기존 단일 이미지 모델, 약 5fps 영상 입력, 원본 30fps 영상 입력. 같은 점 크기와 렌더링 설정을 사용했다.</p><a href="before_after.jpg"><img src="before_after.jpg" alt="동일 시점의 원본과 3가지 깊이 모델 지도 비교"></a>
<p>깊이 센서와 IMU를 사용하지 않았다. 원본 30fps 비교에서는 지도에 넣는 RGB 167장은 그대로 두고, 사이의 원본 프레임만 깊이 모델의 문맥으로 추가했다. 대응점이 적은 흰 상판과 칠판의 실제 정확도는 별도로 검증해야 한다.</p>
<details><summary>재현 정보와 전체 결과</summary><pre>{html.escape(source)}</pre></details>
<p><a href="depth_comparison.json">깊이 평가 JSON</a> · <a href="map_comparison.json">지도 평가 JSON</a> · <a href="stream_validation.json">스트림 검증</a> · <a href="prediction_dense_result.json">모델·가중치·실행 정보</a></p></html>'''
    (OUT/'report.html').write_text(document)
    print(OUT/'report.html')


if __name__=='__main__':main()
