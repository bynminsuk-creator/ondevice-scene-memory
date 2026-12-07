"""Frozen 40-frame paired inference with the actual Rust app mask decoder.

Produces local review images and a gallery; no automatic claim of human accuracy.
This script never trains a model or alters source images or deployment weights.
"""
import argparse
import colorsys
import datetime
import gc
import hashlib
import html
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment
import torch

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/classroom-cropformer-siglip2'
sys.path.insert(0, str(ROOT / 'scripts/segmentation'))
from app_detector import AppDetector

FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
THRESHOLDS = [.10, .35, .50]
MODEL_LABELS = ['기존 모델', '새 모델']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def subset(pred, threshold):
    keep = pred['score'] >= threshold
    return {k: v[keep] for k, v in pred.items()}


def stats(pred):
    masks = pred['masks']
    pixels = masks.any(0) if len(masks) else np.zeros((480, 640), bool)
    return {'count': len(masks), 'union_pixels': int(pixels.sum()),
            'coverage_fraction': float(pixels.mean()),
            'largest_mask_pixels': max((int(m.sum()) for m in masks), default=0)}


def colors_for_pair(a, b):
    # Approximate IoU on a 4x smaller grid only aligns display colors.
    # These are prediction-to-prediction matches, never ground-truth matches.
    na, nb = len(a['masks']), len(b['masks'])
    ids_a = list(range(na)); ids_b = list(range(na, na + nb))
    if na and nb:
        x = a['masks'][:, ::4, ::4].reshape(na, -1).astype(np.float32)
        y = b['masks'][:, ::4, ::4].reshape(nb, -1).astype(np.float32)
        inter = x @ y.T
        iou = inter / np.maximum(x.sum(1)[:, None] + y.sum(1)[None, :] - inter, 1)
        rows, cols = linear_sum_assignment(-iou)
        for i, j in zip(rows, cols):
            if iou[i, j] >= .3:
                ids_b[j] = ids_a[i]
    def color(i):
        return tuple(round(v * 255) for v in colorsys.hsv_to_rgb((i * .61803398875) % 1, .72, .98))
    return [color(i) for i in ids_a], [color(i) for i in ids_b]


def overlay(rgb, pred, colors, prefix, tags=True):
    canvas = rgb.copy()
    areas = np.array([m.sum() for m in pred['masks']])
    for k in np.argsort(-areas):
        mask = pred['masks'][k]
        c = np.array(colors[k])
        canvas[mask] = (canvas[mask] * .62 + c * .38).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, colors[k], 1)
    result = Image.fromarray(canvas)
    if tags:
        draw = ImageDraw.Draw(result); font = ImageFont.truetype(FONT, 11)
        for k, mask in enumerate(pred['masks']):
            yy, xx = np.nonzero(mask)
            if not len(xx):
                continue
            at = np.argmin((xx - xx.mean()) ** 2 + (yy - yy.mean()) ** 2)
            x, y = int(xx[at]), int(yy[at])
            draw.text((min(x, 575), max(y - 5, 0)), f'{prefix}{k+1} {pred["score"][k]:.2f}',
                      font=font, fill='white', stroke_width=1, stroke_fill='black')
    return result


def panel(rgb, a, b, threshold, item):
    a, b = subset(a, threshold), subset(b, threshold)
    colors_a, colors_b = colors_for_pair(a, b)
    panels = [Image.fromarray(rgb), overlay(rgb, a, colors_a, 'B'), overlay(rgb, b, colors_b, 'N')]
    canvas = Image.new('RGB', (1920, 558), '#f5f6fa')
    draw = ImageDraw.Draw(canvas); font = ImageFont.truetype(FONT, 19); small = ImageFont.truetype(FONT, 14)
    titles = [f'원본 · 프레임 {item["id"]} · {item["split"]}',
              f'{MODEL_LABELS[0]} · 마스크 {len(a["score"])}개', f'{MODEL_LABELS[1]} · 마스크 {len(b["score"])}개']
    for j, (im, title) in enumerate(zip(panels, titles)):
        canvas.paste(im, (j * 640, 38)); draw.text((j * 640 + 10, 6), title, font=font, fill='#17233d')
    draw.text((10, 525), f'두 모델 동일 기준: 점수 ≥ {threshold:.2f} · 640 입력 · 실제 앱 Rust 마스크 해독 · 학습 가중치의 GPU 추론',font=small, fill='#17233d')
    draw.text((1050, 525), '색은 비교 편의를 위한 연결이며 정답 판정이 아닙니다.',font=small, fill='#6d3242')
    return canvas


def gallery(output, rows, plan):
    cards = []
    for row in rows:
        i = row['id']; number = row['number']
        cards.append(f'''<article id="frame-{i}" data-frame="{i}"><h2>{number:02d}. 프레임 {i} <small>{html.escape(row['split'])} · {row['timestamp']}</small></h2>
<a class="full" href="비교그림/{number:02d}_{i:05d}_035.jpg" target="_blank"><img loading="lazy" src="비교그림/{number:02d}_{i:05d}_035.jpg" width="1920" height="558" alt="원본, 기존 모델, 새 모델 비교"></a>
<p class="counts"></p><details><summary>검토 메모 남기기</summary>
<label>벽·바닥·천장 오검출 <select class="wall"><option value="">미검토</option><option>새 모델 개선</option><option>비슷함</option><option>새 모델 악화</option><option>판단 어려움</option></select></label>
<label>실제 물체 누락 <select class="objects"><option value="">미검토</option><option>새 모델 개선</option><option>비슷함</option><option>새 모델 악화</option><option>판단 어려움</option></select></label>
<textarea placeholder="예: 오른쪽 벽이 남음 / 왼쪽 의자 등받이가 빠짐"></textarea></details></article>''')
    payload = json.dumps(rows, ensure_ascii=False).replace('</', '<\\/')
    document = '''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>기존·새 ObjectSAM 비교 40장</title>
<style>body{margin:0;background:#edf0f5;color:#17233d;font:16px/1.6 system-ui,sans-serif}header,main{max-width:1500px;margin:auto;padding:22px}header{background:white}h1{margin:0}p{margin:8px 0}nav{position:sticky;top:0;background:#17233df5;color:white;padding:12px;z-index:2}nav>div{max-width:1500px;margin:auto}article{background:white;margin:24px 0;padding:16px;border-radius:10px}h2{margin:0 0 10px;font-size:19px}small{font-size:14px;font-weight:normal;color:#526079}img{width:100%;height:auto}label{display:inline-block;margin:8px 14px 8px 0}select,button{font:inherit;padding:5px}textarea{width:95%;min-height:65px;font:inherit;padding:8px}details{border-top:1px solid #ddd;padding-top:8px}.note{color:#783344}.counts{font-size:14px}a{color:#225fc7}.toc a{display:inline-block;padding:4px 9px}</style>
<header><h1>기존·새 ObjectSAM 비교 · 40장</h1><p>왼쪽 원본 / 가운데 기존 모델 / 오른쪽 새 모델. 입력과 점수 기준은 두 모델에 동일하게 적용했습니다.</p>
<p>학습에 사용하지 않은 간격 구간 16장과 검증 구간 24장을 추론 전에 일정 간격으로 선정했습니다. 검증 구간은 최적 가중치 선택에 사용됐으며, 두 구간 모두 같은 녹화에 속합니다.</p>
<p class="note">색 마스크와 예측 개수는 정답이 아닙니다. 의자·모니터 누락, 벽·바닥·천장의 불필요한 마스크를 원본과 함께 확인하세요. 3D 등록과 보드 성능은 포함하지 않습니다.</p>
<p><a href="비교_수치.json">예측 통계</a> · <a href="실행조건.json">고정 사진 목록과 실행 조건</a> · <a href="읽어주세요.txt">설명</a></p><div class="toc">''' + ''.join(f'<a href="#frame-{r["id"]}">{r["number"]:02d}</a>' for r in rows) + '''</div></header>
<nav><div>공통 점수 기준 <select id="threshold"><option value="035">0.35 · 앱 기본값</option><option value="010">0.10 · 낮은 점수 포함</option><option value="050">0.50 · 높은 점수만</option></select> <button id="save">검토 메모 JSON 저장</button> <span id="status"></span></div></nav><main>''' + ''.join(cards) + '''</main><script>
const rows=PAYLOAD; const key='classroom-review-'+PLANHASH;
let notes={};try{notes=JSON.parse(localStorage.getItem(key)||'{}')}catch(e){}
function change(){let t=document.querySelector('#threshold').value;for(const r of rows){let a=document.querySelector('#frame-'+r.id);let src='비교그림/'+String(r.number).padStart(2,'0')+'_'+String(r.id).padStart(5,'0')+'_'+t+'.jpg';a.querySelector('img').src=src;a.querySelector('.full').href=src;let s=r.thresholds[t];a.querySelector('.counts').textContent='기존 '+s.baseline.count+'개 / 새 모델 '+s.candidate.count+'개 · 마스크 합집합 면적 '+(100*s.baseline.coverage_fraction).toFixed(1)+'% → '+(100*s.candidate.coverage_fraction).toFixed(1)+'% · 면적과 개수만으로 성능을 판단하지 마세요.'}}
for(const r of rows){let a=document.querySelector('#frame-'+r.id),n=notes[r.id]||{};for(const k of ['wall','objects'])a.querySelector('.'+k).value=n[k]||'';a.querySelector('textarea').value=n.note||'';a.addEventListener('input',()=>{notes[r.id]={id:r.id,wall:a.querySelector('.wall').value,objects:a.querySelector('.objects').value,note:a.querySelector('textarea').value};try{localStorage.setItem(key,JSON.stringify(notes));document.querySelector('#status').textContent='메모 저장됨'}catch(e){document.querySelector('#status').textContent='JSON 저장 버튼으로 메모를 보관하세요'}})}
document.querySelector('#threshold').addEventListener('change',change);document.querySelector('#save').onclick=()=>{let b=new Blob([JSON.stringify({plan_sha256:PLANHASH,notes:Object.values(notes)},null,2)],{type:'application/json'});let a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='기존모델_새모델_검토메모.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};change();</script></html>'''
    document = document.replace('PAYLOAD', payload).replace('PLANHASH', json.dumps(plan['plan_sha256']))
    if MODEL_LABELS != ['기존 모델', '새 모델']:
        document = document.replace('기존 모델', html.escape(MODEL_LABELS[0])).replace('새 모델', html.escape(MODEL_LABELS[1]))
        document = document.replace('기존·새 ObjectSAM', '수정 전·후 ObjectSAM').replace('기존·새 모델', '수정 전·후 모델')
    (output / '비교보기.html').write_text(document)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--comparison', type=Path, default=DATA / 'training/comparison.json')
    ap.add_argument('--baseline-label', default='기존 모델')
    ap.add_argument('--candidate-label', default='새 모델')
    args = ap.parse_args(); output = args.output.resolve()
    MODEL_LABELS[:] = [args.baseline_label, args.candidate_label]
    output.mkdir(parents=True, exist_ok=False)
    for name in ['원본사진', '비교그림', '요약그림', '예측마스크']:
        (output / name).mkdir()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(20261207)
    manifest = json.loads((DATA / 'manifest.json').read_text())
    samples = json.loads((DATA / 'labeled-b32-gray/samples.json').read_text())['images']
    split_by_id = {x['id']: x['split'] for x in samples}
    picked = []
    for split, count in [('temporal_gap', 16), ('val', 24)]:
        pool = sorted(x['id'] for x in samples if x['split'] == split)
        picked.extend(pool[i] for i in np.linspace(0, len(pool) - 1, count, dtype=int))
    images = [{**x, 'split': split_by_id[x['id']]} for x in manifest['images'] if x['id'] in picked]
    assert len(images) == len({x['id'] for x in images}) == 40
    assert all(x['split'] != 'train' for x in images)
    comparison = json.loads(args.comparison.read_text())
    plan = {'created_at': datetime.datetime.now().astimezone().isoformat(), 'frozen_before_inference': True,
            'selection': '16 temporal-gap + 24 validation frames, evenly spaced within each split',
            'same_recording_as_training': True, 'validation_used_for_checkpoint_selection': True,
            'new_independent_capture': False, 'thresholds': THRESHOLDS, 'primary_threshold': .35,
            'imgsz': 640, 'backend': 'Torch FP32 CUDA + actual Rust app preprocessing and mask decoder',
            'extra_nms': False, 'area_filter': False, 'three_dimensional_registration_evaluated': False,
            'models': {k: {'path': comparison[k], 'sha256': sha(comparison[k])} for k in ['baseline', 'candidate']},
            'code_sha256': sha(__file__), 'images': images, 'model_display_labels': MODEL_LABELS}
    for k in ['baseline', 'candidate']:
        assert plan['models'][k]['sha256'] == comparison[k + '_sha256']
    for item in images:
        assert sha(ROOT / item['source_path']) == item['sha256']
    plan['plan_sha256'] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    write_json(output / '실행조건.json', plan)
    write_json(output / '진행상황.json', {'phase': 'inference', 'frames_total': 40})
    started = time.perf_counter()
    predictions = {}
    for kind in ['baseline', 'candidate']:
        detector = AppDetector(plan['models'][kind]['path'], conf_th=.1, backend='torch')
        plan.setdefault('detector_metadata', {})[kind] = detector.metadata
        for index, item in enumerate(images):
            rgb = np.asarray(Image.open(ROOT / item['source_path']).convert('RGB'))
            pred = detector.detect(rgb)
            assert pred['masks'].shape[1:] == rgb.shape[:2]
            assert np.isfinite(pred['score']).all()
            np.savez_compressed(output / '예측마스크' / f'{kind}-{item["id"]:05d}.npz', **pred)
            predictions[kind, item['id']] = pred
            if kind == 'baseline':
                Image.fromarray(rgb).save(output / '원본사진' / f'{item["id"]:05d}.png')
            write_json(output / '진행상황.json', {'phase': 'inference', 'model': kind, 'frames_done': index + 1, 'frames_total': 40})
            print(json.dumps({'model': kind, 'frame': item['id'], 'done': index + 1, 'masks_at_010': len(pred['score'])}), flush=True)
        del detector; gc.collect(); torch.cuda.empty_cache()
    write_json(output / '앱해독정보.json', plan['detector_metadata'])
    rows = []
    for number, item in enumerate(images, 1):
        rgb = np.asarray(Image.open(ROOT / item['source_path']).convert('RGB'))
        a, b = predictions['baseline', item['id']], predictions['candidate', item['id']]
        row = {'number': number, 'id': item['id'], 'split': item['split'], 'timestamp': item['timestamp'], 'thresholds': {}}
        for threshold in THRESHOLDS:
            code = f'{round(threshold * 100):03d}'
            image = panel(rgb, a, b, threshold, item)
            image.save(output / '비교그림' / f'{number:02d}_{item["id"]:05d}_{code}.jpg', quality=94)
            row['thresholds'][code] = {k: stats(subset(v, threshold)) for k, v in [('baseline', a), ('candidate', b)]}
        rows.append(row)
    for start in range(0, len(rows), 4):
        sheet = Image.new('RGB', (960, 279 * 4), 'white')
        for j, row in enumerate(rows[start:start + 4]):
            path = output / '비교그림' / f'{row["number"]:02d}_{row["id"]:05d}_035.jpg'
            sheet.paste(Image.open(path).resize((960, 279), Image.Resampling.LANCZOS), (0, j * 279))
        sheet.save(output / '요약그림' / f'{start // 4 + 1:02d}.jpg', quality=94)
    summary = {'frames': rows, 'inference_seconds': time.perf_counter() - started,
               'human_accuracy_measured': False, 'wall_false_positive_rate_measured': False,
               'color_matches_are_ground_truth': False, 'quality_review_status': 'pending visual review',
               'aggregate': {t: {k: {'mean_masks': float(np.mean([x['thresholds'][t][k]['count'] for x in rows])),
                                    'mean_coverage_fraction': float(np.mean([x['thresholds'][t][k]['coverage_fraction'] for x in rows]))}
                                for k in ['baseline', 'candidate']} for t in ['010', '035', '050']}}
    write_json(output / '비교_수치.json', summary)
    gallery(output, rows, plan)
    (output / '읽어주세요.txt').write_text('''기존 모델 / CropFormer·SigLIP2로 재학습한 새 모델 비교 40장

비교보기.html을 브라우저로 열면 원본 / 기존 / 새 모델 순서로 볼 수 있습니다.
기본 점수 기준은 앱 main.rs의 기본값 0.35입니다. 0.10/0.50도 두 모델에 동일하게 적용합니다.
색은 예측끼리의 겹침으로 연결한 표시이며 물체 정답 판정이 아닙니다.
B는 기존 모델, N은 새 모델의 예측 번호이고 뒤 숫자는 신뢰도입니다.
검토 메모를 기록하고 JSON으로 저장할 수 있습니다. 사진/메모 외부 전송은 없습니다.

사진은 모델 추론 전에 고정: 학습 제외 간격 구간 16장 + 검증 구간 24장.
검증 구간은 최적 모델 선택에 사용됐고 모두 같은 교실 녹화입니다. 독립 새 촬영 평가는 아닙니다.
두 모델 모두 Torch FP32 CUDA 추론 + 실제 Rust 앱의 전처리/마스크 해독을 사용합니다.
3D 조각 제거/물체 병합, ONNX 대응, INT8/보드 평가는 이번 결과에 포함하지 않습니다.
예측 수나 칠해진 면적의 증가/감소를 정확도 향상으로 해석하지 마세요.
원본 사진과 기존 배포 모델은 수정하지 않았습니다.
''')
    if MODEL_LABELS != ['기존 모델', '새 모델']:
        p = output / '읽어주세요.txt'
        p.write_text('비교 모델: ' + ' / '.join(MODEL_LABELS) + '\n\n' + p.read_text().replace('기존 모델', MODEL_LABELS[0]).replace('새 모델', MODEL_LABELS[1]))
    for kind in ['baseline', 'candidate']:
        assert sha(plan['models'][kind]['path']) == plan['models'][kind]['sha256']
    assert len(list((output / '비교그림').glob('*.jpg'))) == 120
    assert len(list((output / '예측마스크').glob('*.npz'))) == 80
    write_json(output / '진행상황.json', {'phase': 'completed', 'paired_frames': 40, 'comparison_images': 120,
                                         'raw_predictions': 80, 'models_preserved': True})
    print(json.dumps({'output': str(output), 'aggregate': summary['aggregate']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
