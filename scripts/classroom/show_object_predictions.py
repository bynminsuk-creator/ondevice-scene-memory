"""Show actual v2 instance predictions on RGB, including predicted RGB cutouts.

This is a diagnostic visualization of cached model masks, not retouched output:
no reviewed background/reference mask is used to remove predictions.
"""
import colorsys
import hashlib
import html
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from compare_visual import overlay

ROOT = Path(__file__).resolve().parents[2]
REV = ROOT / 'data/classroom-cropformer-siglip2/label-revision-20261207-v1'
SOURCE = REV / 'background-evidence-20261208-v2'
OUT = REV / 'object-predictions-20261208-v2'
DESKTOP = Path('/home/aaron/Desktop/ondevice-scene-memory-reference')
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=False)
    for name in ['비교사진', '물체만_투명PNG', '원본사진']:
        (OUT / name).mkdir()
    verification = json.loads((SOURCE / '사진검증결과.json').read_text())
    assert verification['every_saved_roi_pixel_count_matches'] and verification['score_threshold'] == .35
    rows = []
    panels = {}
    for source in sorted((SOURCE / '예측마스크').glob('v2-*.npz')):
        iid = int(source.stem.split('-')[1])
        rgb_path = SOURCE / '원본사진' / f'{iid:05d}.png'
        rgb = np.asarray(Image.open(rgb_path).convert('RGB'))
        with np.load(source) as archive:
            pred = {k: archive[k] for k in archive.files}
        assert pred['masks'].dtype == bool and (pred['score'] >= .35).all()
        union = pred['masks'].any(0) if len(pred['masks']) else np.zeros(rgb.shape[:2], bool)
        colors = [tuple(round(x * 255) for x in colorsys.hsv_to_rgb((index * .61803398875) % 1, .72, .98)) for index in range(len(pred['score']))]
        annotated = overlay(rgb, pred, colors, '#')
        rgba = np.dstack([rgb, union.astype(np.uint8) * 255])
        Image.fromarray(rgba).save(OUT / '물체만_투명PNG' / f'물체만_{iid:05d}.png')
        assert np.array_equal(rgba[:, :, 3] > 0, union)
        assert np.array_equal(rgba[:, :, :3][union], rgb[union])
        # Neutral gray is display-only outside the unchanged predicted union.
        extracted = np.full_like(rgb, 232)
        extracted[union] = rgb[union]
        panel = Image.new('RGB', (1920, 574), '#f3f5f8')
        draw = ImageDraw.Draw(panel); normal = ImageFont.truetype(FONT, 21)
        titles = [f'원본 RGB · 프레임 {iid}', '물체별 예측 · 색/번호로 마스크 구분', '예측한 영역의 원본 RGB만 표시']
        for index, image in enumerate([Image.fromarray(rgb), annotated, Image.fromarray(extracted)]):
            draw.text((index * 640 + 10, 8), titles[index], font=normal, fill='#182435')
            panel.paste(image, (index * 640, 46))
        draw.text((12, 535), f"ObjectSAM v2 · 점수 ≥0.35 · 예측 마스크 {len(pred['score'])}개 · 번호 뒤 숫자는 모델 점수",
                  font=ImageFont.truetype(FONT, 18), fill='#182435')
        draw.text((1110, 535), '모델은 object 1종을 검출하며 이름을 분류하지 않습니다.',
                  font=ImageFont.truetype(FONT, 18), fill='#445066')
        name = f'{iid:05d}_원본_RGB_물체인식.jpg'
        panel.save(OUT / '비교사진' / name, quality=95)
        panels[iid] = panel
        shutil.copy2(rgb_path, OUT / '원본사진' / rgb_path.name)
        rows.append(dict(frame=iid, prediction_masks=len(pred['score']), image='비교사진/' + name,
                         cutout=f'물체만_투명PNG/물체만_{iid:05d}.png',
                         cached_predictions_sha256=sha(source), original_image_sha256=sha(rgb_path)))
    selected = [2740, 3090]
    overview = Image.new('RGB', (1920, 1325), '#f3f5f8')
    draw = ImageDraw.Draw(overview)
    draw.text((18, 12), '원본 RGB에서 새 모델이 물체를 어떻게 잡는지', font=ImageFont.truetype(FONT, 32), fill='#182435')
    draw.text((18, 60), '왼쪽 원본  /  가운데 물체별 예측 마스크  /  오른쪽 예측 영역의 원본 색상',
              font=ImageFont.truetype(FONT, 23), fill='#445066')
    for index, iid in enumerate(selected): overview.paste(panels[iid], (0, 110 + index * 574))
    draw.text((18, 1270), '실제 v2 예측 마스크 그대로입니다. 예측 개수는 정답 물체 수가 아니며 오검출·누락이 남을 수 있습니다.',
              font=ImageFont.truetype(FONT, 22), fill='#87402d')
    overview.save(OUT / '원본_RGB_물체인식_실제예측.jpg', quality=95)
    cards = []
    for row in rows:
        cards.append(f'<section><h2>프레임 {row["frame"]} · 예측 마스크 {row["prediction_masks"]}개</h2><a href="{row["image"]}"><img src="{row["image"]}" loading="lazy"></a><p><a href="{row["cutout"]}">예측 영역만 남긴 투명 PNG</a></p></section>')
    page = '<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>새 모델의 실제 물체 인식</title><style>body{max-width:1850px;margin:24px auto;padding:16px;font:17px/1.6 system-ui;background:#f3f5f8;color:#182435}section{background:white;margin:24px 0;padding:15px}img{width:100%;height:auto}h2{font-size:22px}</style><h1>원본 RGB 위의 실제 물체 인식</h1><p>ObjectSAM v2가 점수 0.35 이상으로 예측한 물체 마스크를 그대로 표시했습니다. 왼쪽 원본 / 가운데 마스크별 색과 번호 / 오른쪽 예측 영역만 남긴 원본 RGB입니다.</p><p>번호 뒤 숫자는 모델의 점수입니다. object 한 클래스의 분할 모델이며 의자·모니터 등의 이름을 출력하지 않습니다. 예측 마스크 수는 실제 정답 물체 수가 아닙니다.</p><p>알고 있는 배경 경계로 예측을 지우지 않았습니다. 따라서 오검출·누락·분리 오류가 남아 있을 수 있습니다. 원본 사진은 로컬 보관합니다.</p>' + ''.join(cards) + '</html>'
    (OUT / '원본_RGB_물체인식_전체보기.html').write_text(page)
    (OUT / '실행근거.json').write_text(json.dumps(dict(model='ObjectSAM classroom v2', model_sha256=verification['model_sha256']['v2'],
        threshold=.35, actual_app_decoder=True, existing_background_evidence_pixels_verified=True,
        background_reference_used_to_remove_predictions=False, rgba_alpha_equals_predicted_union=True,
        foreground_RGB_pixels_unchanged=True, model_classes=['object'], representative_frames=selected, frames=rows), indent=2, ensure_ascii=False) + '\n')
    link = DESKTOP / '온디바이스_원본RGB_물체인식_실제예측'
    if not link.exists(): link.symlink_to(OUT, target_is_directory=True)
    shutil.copy2(OUT / '원본_RGB_물체인식_실제예측.jpg', DESKTOP / '온디바이스_원본RGB_물체인식_실제예측.jpg')
    print(json.dumps({'output': str(OUT), 'frames': len(rows), 'predictions_displayed_without_reference_filtering': True}, ensure_ascii=False))


if __name__ == '__main__': main()
