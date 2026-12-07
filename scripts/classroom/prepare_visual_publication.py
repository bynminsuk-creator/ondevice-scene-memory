"""Prepare user-requested result photographs and current progress for GitHub.

Only allowlisted result panels/cutouts are copied. Does not upload, change
predictions, copy original frame directories, or include unrelated changes.
"""
import argparse
import datetime
import hashlib
import html
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[2]
REV = ROOT / 'data/classroom-cropformer-siglip2/label-revision-20261207-v1'
REPORT = Path('docs/experiments/classroom-siglip2-v2-20261207')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scrub(value):
    if isinstance(value, dict): return {k: scrub(v) for k, v in value.items()}
    if isinstance(value, list): return [scrub(v) for v in value]
    if isinstance(value, str): return value.replace(str(ROOT), '${PROJECT_ROOT}').replace('/home/aaron/ObjectSAM', '${OBJECTSAM_ROOT}')
    return value


def write_json(path, value):
    path.write_text(json.dumps(scrub(value), indent=2, ensure_ascii=False) + '\n')


def gallery(title, description, rows):
    cards = []
    for row in rows:
        cards.append('<section><h2>' + html.escape(row['title']) + '</h2><a href="' + row['image'] + '"><img loading="lazy" src="' + row['image'] + '"></a>' +
            ('<p><a href="' + row['cutout'] + '">예측 영역만 남긴 투명 PNG</a></p>' if 'cutout' in row else '') + '</section>')
    return '<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>' + title + '</title><style>body{max-width:1850px;margin:24px auto;padding:16px;font:17px/1.6 system-ui;background:#f3f5f8;color:#182435}img{width:100%;height:auto}section{background:white;padding:16px;margin:24px 0}h2{font-size:21px}</style><h1>' + title + '</h1><p>' + description + '</p>' + ''.join(cards) + '</html>'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkout', type=Path, required=True)
    ap.add_argument('--artifacts', type=Path, required=True)
    args = ap.parse_args(); checkout = args.checkout.resolve(); report = checkout / REPORT
    visuals = report / 'visuals'; visuals.mkdir(exist_ok=False)
    background = visuals / 'background'; objects = visuals / 'objects'
    background.mkdir(); objects.mkdir()
    bg_source = REV / 'background-evidence-20261208-v2'
    obj_source = REV / 'object-predictions-20261208-v2'
    bg = json.loads((bg_source / '사진검증결과.json').read_text())
    obj = json.loads((obj_source / '실행근거.json').read_text())
    assert bg['every_saved_roi_pixel_count_matches'] and len(bg['rows']) == 11 and len(obj['frames']) == 6
    assert obj['rgba_alpha_equals_predicted_union'] and not obj['background_reference_used_to_remove_predictions']
    sources = []
    def copy(source, destination):
        shutil.copy2(source, destination)
        assert sha(source) == sha(destination)
        sources.append(dict(published=destination.relative_to(checkout).as_posix(), source=source.relative_to(ROOT).as_posix(), sha256=sha(destination), bytes=destination.stat().st_size))
    copy(bg_source / '벽오검출_실제사진_대표3장.jpg', background / 'background-summary.jpg')
    copy(obj_source / '원본_RGB_물체인식_실제예측.jpg', objects / 'objects-summary.jpg')
    bg_rows = []; lines = ['# 배경 오검출 전후 — 전체 11영역', '',
        '6프레임의 사전 고정 배경 11영역을 모두 표시했다. 같은 녹화의 AI 검수이며 전체 영상 오류율이나 사람 정답 mAP가 아니다.',
        '11영역 단순 평균은 수정 전 **27.56%** → 수정 후 **1.78%**. 소폭 증가한 3영역도 포함한다.',
        '원본/가중치/참조 해시 확인 후 실제 앱 해독으로 재추론했고 저장된 모든 오검출 픽셀 수와 정확히 일치했다.', '',
        '왼쪽 원본 / 가운데 v1 / 오른쪽 v2. 노란 경계는 검수 배경, 빨강은 경계 안 물체 예측, 청록은 경계 밖 물체 예측이다.',
        '같은 점수 기준 0.35를 사용했다.', '', '| 영역 | 프레임 | 배경 | v1 | v2 |', '|---|---:|---|---:|---:|']
    for row in bg['rows']:
        name = f"case-{row['number']:02d}-frame-{row['frame']:05d}.jpg"
        copy(bg_source / row['image'], background / name)
        title = f"영역 {row['number']} · 프레임 {row['frame']} · {row['kind']} · {100*row['before']:.2f}% → {100*row['after']:.2f}%"
        bg_rows.append(dict(title=title, image=name))
        lines.append(f"| [{row['number']}]({name}) | {row['frame']} | {row['kind']} | {100*row['before']:.2f}% | {100*row['after']:.2f}% |")
    for row in bg_rows: lines += ['', '## ' + row['title'], '', '![' + row['title'] + '](' + row['image'] + ')']
    (background / 'README.md').write_text('\n'.join(lines) + '\n')
    (background / 'index.html').write_text(gallery('배경 오검출 전체 11영역', '11영역 단순 평균 27.56% → 1.78%. 노랑: 검수 배경 경계, 빨강: 그 안의 오검출, 청록: 경계 밖 예측. 같은 영상의 AI 검수이며 전체 오류율/mAP가 아닙니다.', bg_rows))
    published_bg = dict(bg); published_bg.update(original_images_uploaded=True, publication_scope='user-authorized composite result panels, not standalone original frame folders', source_figure_bytes_unchanged=True)
    write_json(background / 'evidence.json', published_bg)
    obj_rows = []; lines = ['# 원본 RGB 위의 실제 물체 인식 — 6프레임', '',
        '왼쪽 원본 RGB / 가운데 마스크별 색·번호 / 오른쪽 예측 영역의 원본 RGB만 남긴 결과.',
        'ObjectSAM v2의 실제 점수 0.35 이상 예측이다. 검수 배경 마스크로 예측을 지우지 않았다.',
        'object 한 클래스이며 의자·모니터 같은 이름을 출력하지 않는다. 번호 뒤 숫자는 모델 점수다.',
        '예측 마스크 수는 정답 물체 수가 아니다. 책상이 조각나거나 모니터들이 합쳐지는 오류가 남아 있다.',
        '투명 PNG는 alpha가 예측 마스크 합집합이고 전경 RGB 픽셀은 원본 그대로다.', '']
    for row in obj['frames']:
        name = f"frame-{row['frame']:05d}.jpg"; cutout = f"cutout-{row['frame']:05d}.png"
        copy(obj_source / row['image'], objects / name); copy(obj_source / row['cutout'], objects / cutout)
        title = f"프레임 {row['frame']} · 예측 마스크 {row['prediction_masks']}개"
        obj_rows.append(dict(title=title, image=name, cutout=cutout))
        lines += ['## ' + title, '', '![' + title + '](' + name + ')', '', '[예측 영역만 남긴 투명 PNG](' + cutout + ')', '']
    (objects / 'README.md').write_text('\n'.join(lines))
    (objects / 'index.html').write_text(gallery('원본 RGB 위의 실제 물체 인식', '왼쪽 원본 / 가운데 개별 마스크 / 오른쪽 예측 영역 RGB. object 한 클래스이며 이름 분류가 아닙니다. 모든 예측을 그대로 표시했습니다.', obj_rows))
    write_json(objects / 'evidence.json', obj)
    (visuals / 'README.md').write_text('''# 실제 사진 결과 — 2026-12-08

사용자 요청으로 RGB가 포함된 비교 결과 사진을 공개했다. 원본 프레임 폴더 전체와 영상은 포함하지 않는다.

## 배경 오검출 감소

![배경 오검출 전후 대표 3사례](background/background-summary.jpg)

대표 사진은 감소가 큰 벽 사례 3개를 골랐다. **1.78%는 배경 11영역 전체의 단순 평균**이다.
[전체 11영역과 수치](background/README.md)에는 소폭 악화한 3영역도 포함한다.

## 물체가 어떻게 잡히는지

![원본 RGB의 실제 물체 인식](objects/objects-summary.jpg)

[전체 6프레임과 투명 PNG](objects/README.md). 원본 / 개별 마스크 / 예측 영역 RGB 순서다.
실제 v2 예측을 그대로 보여주며 검수 배경 경계로 예측을 추가 제거하지 않았다.

같은 녹화의 작은 AI 검수 표본이다. 사람 정답·새 촬영·보드 검증은 남았다.
모델은 object 한 종류를 분할하며 화면의 예측 마스크 수가 실제 정답 물체 수는 아니다.
''')
    manifest = dict(created_at=datetime.datetime.now().astimezone().isoformat(),
        user_instruction='현재까지 진행상황 깃허브에 올렸지? 이런 사진결과들도 올려야한다',
        authorized_RGB_composite_result_publication=True, original_video_or_frame_directories_included=False,
        model_predictions_or_reported_metrics_modified=False, composite_JPEG_count=19, predicted_cutout_PNG_count=6,
        background_regions=11, object_visualization_frames=6, files=sources)
    write_json(visuals / 'publication-manifest.json', manifest)
    # Show the pictures directly in the existing experiment report.
    report_readme = report / 'README.md'; text = report_readme.read_text()
    text = text.replace('원본 교실 사진/영상과 공식 대용량 선생 가중치는 재배포하지 않는다.',
                        '원본 영상·개별 RGB 프레임 폴더 전체와 공식 대용량 선생 가중치는 재배포하지 않는다. 사용자 요청으로 RGB가 포함된 결과 사진은 아래에 공개했다.')
    text += '''
## 실제 사진 결과 (2026-12-08 추가)

![배경 오검출 전후](visuals/background/background-summary.jpg)

![원본 RGB 위의 물체 인식](visuals/objects/objects-summary.jpg)

[전체 사진 보기](visuals/README.md) · [배경 11영역 전부](visuals/background/README.md) · [물체 인식 6장](visuals/objects/README.md).
사용자 요청으로 RGB가 포함된 결과 패널과 물체 예측 PNG를 추가 공개했다. 원본 영상/프레임 폴더 전체는 포함하지 않는다.
사진 원본 바이트와 모델 예측은 바꾸지 않았다. 모델 결과의 분리/병합 오류도 그대로 보인다.
'''
    report_readme.write_text(text)
    root_readme = checkout / 'README.md'; text = root_readme.read_text(); first, rest = text.split('\n', 1)
    root_readme.write_text(first + '\n\n## 교실 재학습 최신 결과 · 2026-12-08\n\n' +
        '[코드·수치·실제 사진 보고서](docs/experiments/classroom-siglip2-v2-20261207/README.md) · '+
        '[전체 사진 결과](docs/experiments/classroom-siglip2-v2-20261207/visuals/README.md)\n\n' +
        '3,807장 라벨 수정·10 epoch 학습·동일 기준 평가와 후보 가중치 게시 완료. 기존 배포 모델은 보존했다.\n' +
        'AI 검수 배경 11영역 평균 피복 27.56%→1.78%. 새 촬영 평가와 보드 검증은 남았다.\n\n' +
        '![배경 오검출 실제 비교](docs/experiments/classroom-siglip2-v2-20261207/visuals/background/background-summary.jpg)\n\n' + rest)
    progress = checkout / 'docs/five_tasks_status.md'; text = progress.read_text(); first, rest = text.split('\n', 1)
    section = '''
## 최신 상태 · 2026-12-08

1. 기존·새 모델 동일 사진 비교: v1/v2 고정 40장·3개 공통 점수 기준의 비교 사진 120장 생성 완료.
2. 라벨 검수·개선: 3,807장 무결성 통과, 36,802마스크 보정, 111,462개 유지, ObjectSAM 10 epoch 학습 완료.
3. 별도 새 촬영 영상 평가: 대기. 이미 검토한 walk1은 새 독립 최종 시험으로 부르지 않는다.
4. ONNX/앱 출력 대응·보드 속도·벽의 3D 물체 등록 검증: 대기. 기존 배포 모델은 보존한다.

v2 자동 참조 기준 mask mAP50 v1 58.58%→v2 59.44%, mAP50-95 36.09%→37.16%.
v1 자동 참조에서는 mAP50 57.98%→57.80%, mAP50-95 35.78%→36.18%다. 참조를 섞어 증감으로 해석하지 않는다.
AI 검수 11배경 영역 평균 피복 27.56%→1.78%, 물체 22마스크 IoU≥0.5 대응 19→21.
모두 같은 녹화의 자동/AI 참조이며 사람 정답·전체 오류율·새 촬영 검증이 아니다.

[실제 사진·수치 보고서](experiments/classroom-siglip2-v2-20261207/README.md),
[배경 11영역 전체](experiments/classroom-siglip2-v2-20261207/visuals/background/README.md),
[물체 인식 6프레임](experiments/classroom-siglip2-v2-20261207/visuals/objects/README.md).
수치·코드·가중치에 이어 사용자 요청으로 실제 사진 결과도 공개했다.
아래는 2026-12-01의 이전 연구 기록이다.

'''
    progress.write_text(first + '\n' + section + rest)
    agents = checkout / 'AGENTS.md'; text = agents.read_text(); first, rest = text.split('\n', 1)
    agents.write_text(first + '\n\n최신 진행 상태/사진은 `docs/five_tasks_status.md` 상단과\n' +
        '`docs/experiments/classroom-siglip2-v2-20261207/visuals/README.md`를 확인한다.\n' +
        'v2 학습·동일 참조 평가·후보 게시 완료. 사용자 요청으로 2026-12-08 결과 사진 공개를 추가 승인했다.\n' +
        'RGB가 포함된 결과 패널과 예측 PNG만 추가하며 원본 영상·프레임 폴더 전체/인증정보는 게시하지 않는다.\n' +
        '별도 새 촬영 평가와 ONNX/보드/3D 검증은 남았다. 아래 5가지 연구 목록과 학습 후 검증 4단계를 구분한다.\n\n' + rest)
    for name in ['show_background_evidence.py', 'show_object_predictions.py', 'prepare_visual_publication.py']:
        shutil.copy2(ROOT / 'scripts/classroom' / name, checkout / 'scripts/classroom' / name)
    args.artifacts.mkdir(parents=True, exist_ok=True)
    archive = args.artifacts / 'classroom-visual-results-20261208.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for path in sorted(visuals.rglob('*')):
            if path.is_file(): bundle.write(path, 'classroom-visual-results/' + path.relative_to(visuals).as_posix())
    (args.artifacts / 'VISUAL_SHA256SUMS').write_text(sha(archive) + '  ' + archive.name + '\n')
    print(json.dumps({'composite_JPEG_count': 19, 'predicted_PNG_count': 6, 'archive': str(archive), 'bytes': archive.stat().st_size, 'sha256': sha(archive)}))


if __name__ == '__main__': main()
