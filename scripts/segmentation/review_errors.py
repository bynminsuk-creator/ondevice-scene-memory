"""Make a review queue from real dev-image failures, without training on them."""
from collections import Counter
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from evaluate import DATA, decode_gt


def main():
    report_path = DATA / 'results/app640_gpu/report_dev.json'
    report = json.loads(report_path.read_text())
    manifest = json.loads((DATA / 'manifest.json').read_text())
    images = {i['id']: i for i in manifest['images']}
    output = DATA / 'review'
    output.mkdir(exist_ok=True)
    records = []
    for frame in report['frames']:
        assert frame['split'] == 'dev'
        image = images[frame['id']]
        annotations = {a['id']: a for a in image['annotations']}
        for obj in frame['objects']:
            current, low = obj['best_iou_at_035'], obj['best_iou_at_min_conf']
            if current >= .75:
                continue
            if current >= .5:
                reason = 'mask_extent_or_boundary_review'
            elif low >= .5:
                reason = 'mask_found_at_lower_score'
            elif low >= .1:
                reason = 'candidate_mask_mismatch'
            else:
                reason = 'no_matching_mask_above_min_conf'
            records.append({
                'image_id': frame['id'], 'annotation_id': obj['annotation_id'],
                'category': obj['category'], 'small': obj['area'] < 32**2,
                'area': obj['area'], 'best_iou_at_035': current,
                'best_iou_at_010': low, 'reason': reason,
                'review_status': 'needs_human_review',
                'image': str(DATA / 'images' / image['file_name']),
                'overlay': str(DATA / 'results/app640_gpu' / f"{frame['id']:012d}.jpg"),
            })
    records.sort(key=lambda r: (not r['small'], r['best_iou_at_035'], r['image_id']))
    if records:
        with (output / 'errors.csv').open('w') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    counts = Counter(r['reason'] for r in records)
    summary = {'images': len(report['frames']), 'review_objects': len(records), 'reasons': dict(counts),
               'confidence': .35, 'minimum_examined_confidence': .1,
               'review_definition': 'Per-GT best mask; not one-to-one aggregate recall.',
               'human_review_completed': False,
               'limitations': 'No-candidate means none above score 0.1; not proof no raw network candidate exists.'}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    sheet = Image.new('RGB', (4 * 320, 4 * 280), 'white')
    for index, record in enumerate(records[:16]):
        item = images[record['image_id']]
        annotation = next(a for a in item['annotations'] if a['id'] == record['annotation_id'])
        rgb = np.asarray(Image.open(record['image']).convert('RGB')).copy()
        mask = decode_gt(annotation, item['height'], item['width'])
        y, x = np.nonzero(mask)
        if not len(x):
            continue
        pad = max(24, int(max(x.max()-x.min(), y.max()-y.min())*.4))
        x0, x1 = max(0, x.min()-pad), min(item['width'], x.max()+pad+1)
        y0, y1 = max(0, y.min()-pad), min(item['height'], y.max()+pad+1)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, contours, -1, (255, 30, 30), 1)
        crop = Image.fromarray(rgb[y0:y1, x0:x1])
        factor = min(310 / crop.width, 210 / crop.height)
        crop = crop.resize((max(1, round(crop.width*factor)), max(1, round(crop.height*factor))))
        left, top = (index % 4)*320, (index // 4)*280
        sheet.paste(crop, (left, top+60))
        draw = ImageDraw.Draw(sheet)
        draw.text((left+4, top+4), f"{record['image_id']} | {record['category']}", fill='black')
        draw.text((left+4, top+20), f"IoU@.35={record['best_iou_at_035']:.2f} / @.1={record['best_iou_at_010']:.2f}", fill='black')
        draw.text((left+4, top+36), record['reason'][:39], fill='black')
    sheet.save(output / 'small_objects.jpg')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
