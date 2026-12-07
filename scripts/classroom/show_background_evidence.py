"""Visual evidence for the exact 11 ROIs behind 27.56% -> 1.78%.

Recomputes real v1/v2 app predictions and requires exact agreement with saved
pixel counts. RGB illustrations stay local; only reference background pixels
contribute to the reported metric. This is a scientific diagnostic figure.
"""
import gc
import hashlib
import html
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/classroom-cropformer-siglip2'
REV = DATA / 'label-revision-20261207-v1'
OUT = REV / 'background-evidence-20261208-v2'
DESKTOP = Path('/home/aaron/Desktop/ondevice-scene-memory-reference')
sys.path.insert(0, str(ROOT / 'scripts/segmentation'))
sys.path.insert(0, '/home/aaron/ObjectSAM/pytools')
from app_detector import AppDetector
import ftl

FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def marked(rgb, region, union=None):
    canvas = rgb.copy()
    if union is None:
        canvas[region] = (canvas[region] * .91 + np.array([255, 212, 48]) * .09).astype(np.uint8)
    else:
        outside = union & ~region
        inside = union & region
        canvas[outside] = (canvas[outside] * .72 + np.array([25, 205, 205]) * .28).astype(np.uint8)
        canvas[inside] = (canvas[inside] * .35 + np.array([255, 38, 48]) * .65).astype(np.uint8)
    contour, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, contour, -1, (255, 215, 40), 2)
    return Image.fromarray(canvas)


def panel(case, rgb, region, predictions, metrics):
    result = Image.new('RGB', (1920, 600), '#f3f5f8')
    draw = ImageDraw.Draw(result)
    normal = ImageFont.truetype(FONT, 20)
    small = ImageFont.truetype(FONT, 17)
    number = case['number']; before = metrics['v1'][number]; after = metrics['v2'][number]
    draw.text((12, 8), f"검수 영역 {number:02d} · 프레임 {case['frame']} · {case['reference_note']} · {int(region.sum()):,}픽셀", font=normal, fill='#182435')
    titles = ['원본 · 노란 경계 안이 비교한 배경',
              f"수정 전(v1) · 배경 오검출 {100 * before['background_covered_fraction']:.2f}%",
              f"수정 후(v2) · 배경 오검출 {100 * after['background_covered_fraction']:.2f}%"]
    for i, image in enumerate([marked(rgb, region), marked(rgb, region, predictions['v1']), marked(rgb, region, predictions['v2'])]):
        draw.text((i * 640 + 10, 43), titles[i], font=normal, fill='#182435')
        result.paste(image, (i * 640, 79))
    draw.text((12, 567), '빨강: 배경 안을 물체로 예측한 픽셀   |   청록: 경계 밖 물체 예측   |   두 모델 공통 점수 ≥0.35', font=small, fill='#182435')
    draw.text((1370, 567), f"빨강 {before['covered_pixels']:,} → {after['covered_pixels']:,}픽셀", font=small, fill='#9b2530')
    return result


def main():
    OUT.mkdir(exist_ok=False)
    (OUT / '비교사진').mkdir()
    (OUT / '원본사진').mkdir()
    (OUT / '예측마스크').mkdir()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(20261207)
    diagnostic = REV / 'evaluation/reviewed-roi-diagnostics.json'
    report = json.loads(diagnostic.read_text())
    reference_path = REV / 'fresh-diagnostic-v4/고정참조판정.json'
    assert sha(reference_path) == report['reference_sha256']
    cases = [c for c in json.loads(reference_path.read_text())['cases'] if c['proposed_action'] == 'exclude']
    assert len(cases) == 11
    metrics = {kind: {r['number']: r for r in report['models'][kind]['cases'] if r['action'] == 'exclude'} for kind in ['v1', 'v2']}
    ids = sorted({c['frame'] for c in cases})
    manifest = {r['id']: r for r in json.loads((DATA / 'manifest.json').read_text())['images']}
    models = {'v1': DATA / 'training/student/weights/best.pt', 'v2': REV / 'training/student/weights/best.pt'}
    hashes = {k: sha(p) for k, p in models.items()}
    evaluated = json.loads((REV / 'evaluation/same-reference-metrics.json').read_text())
    assert all(hashes[k] == evaluated['models'][k]['sha256'] for k in models)
    maps = {r['id']: ftl.idmap(r) for r in ftl.read(str(DATA / 'classroom.ftl')) if r['id'] in ids}
    images = {}
    for iid in ids:
        path = ROOT / manifest[iid]['source_path']
        assert sha(path) == manifest[iid]['sha256']
        images[iid] = np.asarray(Image.open(path).convert('RGB'))
        Image.fromarray(images[iid]).save(OUT / '원본사진' / f'{iid:05d}.png')
    unions = {}; metadata = {}
    for kind, model in models.items():
        detector = AppDetector(model, conf_th=.35, backend='torch')
        metadata[kind] = detector.metadata
        for iid in ids:
            pred = detector.detect(images[iid])
            np.savez_compressed(OUT / '예측마스크' / f'{kind}-{iid:05d}.npz', **pred)
            union = pred['masks'].any(0) if len(pred['masks']) else np.zeros(maps[iid].shape, bool)
            unions[kind, iid] = union
            for case in [c for c in cases if c['frame'] == iid]:
                region = maps[iid] == case['mask_index']
                old = metrics[kind][case['number']]
                assert int(region.sum()) == old['background_pixels']
                assert int((union & region).sum()) == old['covered_pixels'], (kind, iid, case['number'])
            print(json.dumps({'model': kind, 'frame': iid, 'saved_metric_pixels_match': True}), flush=True)
        del detector; gc.collect(); torch.cuda.empty_cache()
    means = {k: float(np.mean([r['background_covered_fraction'] for r in values.values()])) for k, values in metrics.items()}
    assert all(abs(means[k] - report['models'][k]['mean_background_coverage']) < 1e-12 for k in means)
    rows = []
    for case in cases:
        iid = case['frame']; number = case['number']
        name = f'{number:02d}_{iid:05d}_배경오검출_전후.jpg'
        result = panel(case, images[iid], maps[iid] == case['mask_index'], {k: unions[k, iid] for k in models}, metrics)
        result.save(OUT / '비교사진' / name, quality=95)
        rows.append(dict(number=number, frame=iid, kind=case['reference_note'], image='비교사진/' + name,
                         before=metrics['v1'][number]['background_covered_fraction'], after=metrics['v2'][number]['background_covered_fraction']))
    # Explicit illustrative selection; the gallery below includes ALL 11 cases,
    # including the three with small increases, avoiding a best-only summary.
    selected = [9, 13, 27]
    overview = Image.new('RGB', (1920, 2020), '#f3f5f8')
    draw = ImageDraw.Draw(overview)
    draw.text((18, 10), '실제 배경 오검출 비교 · 11개 검수 영역 평균 27.56% → 1.78%',
              font=ImageFont.truetype(FONT, 32), fill='#182435')
    draw.text((18, 59), '아래 3장은 감소가 큰 벽 사례를 선택한 예시입니다. 전체 11개 영역은 별도 비교보기에 포함했습니다.',
              font=ImageFont.truetype(FONT, 23), fill='#445066')
    for index, number in enumerate(selected):
        row = next(r for r in rows if r['number'] == number)
        overview.paste(Image.open(OUT / row['image']), (0, 112 + index * 600))
    draw.text((18, 1925), '노랑: 검수한 배경 경계   |   빨강: 경계 안의 오검출   |   청록: 경계 밖 물체 예측',
              font=ImageFont.truetype(FONT, 24), fill='#182435')
    draw.text((18, 1965), '같은 녹화의 AI 검수 영역입니다. 1.78%는 전체 영상 오검출률이나 mAP가 아닙니다.',
              font=ImageFont.truetype(FONT, 23), fill='#87402d')
    overview.save(OUT / '벽오검출_실제사진_대표3장.jpg', quality=95)
    body = []
    for row in rows:
        body.append(f'<section><h2>영역 {row["number"]} · 프레임 {row["frame"]} · {html.escape(row["kind"])} · {100*row["before"]:.2f}% → {100*row["after"]:.2f}%</h2><a href="{row["image"]}"><img loading="lazy" src="{row["image"]}"></a></section>')
    page = '<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>배경 오검출 실제 사진 11영역</title><style>body{max-width:1800px;margin:24px auto;padding:16px;font:17px/1.6 system-ui;background:#f3f5f8;color:#182435}img{width:100%;height:auto}section{background:white;margin:24px 0;padding:15px}h2{font-size:20px}</style><h1>배경 오검출 27.56% → 1.78%의 실제 사진</h1><p>같은 녹화 6프레임에서 사전 고정한 배경 11영역의 단순 평균입니다. 노랑은 배경 경계, 빨강은 그 안을 물체로 예측한 픽셀, 청록은 경계 밖 물체 예측입니다. 두 모델의 점수 기준은 0.35입니다.</p><p>11영역 모두를 순서대로 표시했습니다. 작은 증가 사례도 포함합니다. 이 값은 사람 정답에 대한 전체 영상의 오검출률이나 mAP가 아닙니다.</p><p>원본 사진·FTL·가중치 해시를 확인하고 재추론한 모든 배경 오검출 픽셀 수가 저장된 평가 결과와 정확히 일치했습니다. 사진은 로컬 보관하며 업로드하지 않았습니다.</p>' + ''.join(body) + '</html>'
    (OUT / '배경오검출_전체11영역_비교보기.html').write_text(page)
    write_json(OUT / '사진검증결과.json', dict(complete=True, background_regions=11, source_frames=len(ids),
        score_threshold=.35, source_evaluation_sha256=sha(diagnostic), reference_sha256=sha(reference_path),
        model_sha256=hashes, detector=metadata, every_saved_roi_pixel_count_matches=True,
        mean_background_coverage=means, illustrative_examples=selected, all_regions_in_gallery=True,
        not_independent_human_ground_truth=True, original_images_uploaded=False, rows=rows))
    link = DESKTOP / '온디바이스_배경오검출_27.56에서_1.78_실제비교'
    if not link.exists(): link.symlink_to(OUT, target_is_directory=True)
    shutil.copy2(OUT / '벽오검출_실제사진_대표3장.jpg', DESKTOP / '온디바이스_벽오검출_감소_실제사진.jpg')
    for kind, path in models.items(): assert sha(path) == hashes[kind]
    print(json.dumps({'output': str(OUT), 'verified': True, 'means': means}, ensure_ascii=False), flush=True)


if __name__ == '__main__': main()
