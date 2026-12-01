"""Prepare a visually selected real-scene annotation review packet; no training.

Unlabelled pixels remain unknown, never implicit background. Automatic proposals
are stored separately and must not be read as ground truth by a stock trainer.
"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as mu

from app_detector import AppDetector
from evaluate import DATA, decode_gt, mask_ious, overlay

OUT = DATA / 'annotation-review'
SELECTION = {
    82122: 'Kitchen/dining: chair legs, table and appliances with visible room context.',
    169262: 'Dining close scene: vase and chair against a real indoor background.',
    190914: 'Living room: furniture, TV, people and small tabletop objects.',
    371654: 'Kitchen: crowded shelf and countertop objects.',
    113097: 'Living room: dense ornaments and many wall frames outside COCO categories.',
    111289: 'Living room: person overlaps furniture and electronic equipment.',
    178785: 'Bathroom: sink, mirror and towels; reflective surfaces.',
    493843: 'Indoor hallway: cabinet, clock and cleaning/ironing objects.',
    211586: 'Bedroom: suitcase/bag and soft objects on a bed.',
    113058: 'Living room: furniture edges, frames and a small distant TV.',
    146963: 'Living room: person, laptop, sofa and cloth boundaries.',
    99522: 'Living room: crowded furniture and partially occluded objects.',
    297181: 'Living room: TV, bookshelves, floor light and sofa.',
    492627: 'Kitchen/dining: shelves, chairs and varied room depth.',
    387685: 'Office waiting area: nearby chairs and a storage chest.',
    383787: 'Living room: separated sofas, table and bright windows.',
    309003: 'Office: laptop, desk objects, person and shelves.',
    251315: 'Bedroom: bed, wardrobes, foreground objects and a window.',
    270956: 'Kitchen: blender and kettle under warm task lighting.',
    461110: 'Bedroom: person, bed, pillow and blanket boundaries.',
}


def main():
    source = json.loads((OUT / 'source64.json').read_text())
    info = {i['id']: i for i in source['images']}
    names = {c['id']: c['name'] for c in source['categories']}
    evaluation = json.loads((DATA / 'manifest.json').read_text())
    assert len(SELECTION) == 20
    assert set(SELECTION).isdisjoint({i['id'] for i in evaluation['images']})
    detector = AppDetector('models/release-v1/ObjectSAM-416.pt', conf_th=.1, backend='torch')
    (OUT / 'panels').mkdir(exist_ok=True)
    (OUT / 'masks').mkdir(exist_ok=True)
    records = []
    for number, (iid, rationale) in enumerate(SELECTION.items()):
        item = info[iid]
        path = DATA / 'pilot/source_images' / item['file_name']
        rgb = np.asarray(Image.open(path).convert('RGB'))
        anns = [a for a in item['annotations'] if not a['iscrowd']]
        gt = [decode_gt(a, item['height'], item['width']) for a in anns]
        if not gt:
            raise ValueError(f'No GT for {iid}')
        union = np.logical_or.reduce(gt)
        crowd = np.zeros(union.shape, bool)
        for a in item['annotations']:
            if a['iscrowd']:
                crowd |= decode_gt(a, item['height'], item['width'])
        result = detector.detect(rgb)
        ious = mask_ious(result['masks'], gt)
        gt_records = []
        for k, a in enumerate(anns):
            mask = gt[k]
            contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            components = int((hierarchy[0, :, 3] == -1).sum()) if hierarchy is not None else 0
            maximum = float(ious[:, k].max()) if len(ious) else 0.
            gt_records.append({**a, 'category_name': names[a['category_id']],
                               'components': components, 'mask_pixels': int(mask.sum()),
                               'best_prediction_iou_above_01': maximum,
                               'decision': 'retain_coco_source_pending_visual_review'})
        proposals = []
        for k, mask in enumerate(result['masks']):
            area = int(mask.sum())
            if area < 64:
                continue
            fraction_on_gt = float((mask & union).sum() / area)
            if fraction_on_gt >= .5:
                continue
            rle = mu.encode(np.asfortranarray(mask.astype(np.uint8)))
            rle['counts'] = rle['counts'].decode('ascii')
            proposals.append({'candidate_id': f'{iid}-pred-{k}', 'score': float(result['score'][k]),
                              'mask_pixels': area, 'fraction_on_coco_gt': fraction_on_gt,
                              'bbox_xyxy': result['box'][k].tolist(), 'segmentation': rle,
                              'decision': 'unverified_model_proposal_not_gt'})
        proposals.sort(key=lambda x: -x['score'])
        Image.fromarray(union.astype(np.uint8)*255).save(OUT / 'masks' / f'{iid:012d}_known_positive.png')
        # Everything not supplied as a positive is UNKNOWN; crowd is also ignored.
        Image.fromarray((~union | crowd).astype(np.uint8)*255).save(OUT / 'masks' / f'{iid:012d}_unknown.png')
        left = Image.fromarray(rgb)
        middle = overlay(rgb, gt)
        middle_draw = ImageDraw.Draw(middle)
        for k, a in enumerate(anns):
            x, y, w, h = a['bbox']
            middle_draw.text((x+2, y+2), f"{k}:{names[a['category_id']]}", fill='white', stroke_fill='black', stroke_width=1)
        right = Image.fromarray(rgb)
        drawing = ImageDraw.Draw(right)
        for k, p in enumerate(proposals[:12]):
            drawing.rectangle(p['bbox_xyxy'], outline='orange', width=2)
            drawing.text(p['bbox_xyxy'][:2], f"P{k} {p['score']:.2f}", fill='orange', stroke_fill='black', stroke_width=1)
        w, h = item['width'], item['height']
        panel = Image.new('RGB', (w*3, h+30), 'white')
        for column, (image, caption) in enumerate(zip([left,middle,right], ['Original', 'COCO masks: retain/review', 'Model candidates: NOT ground truth'])):
            panel.paste(image, (column*w,30))
            ImageDraw.Draw(panel).text((column*w+5,8),caption,fill='black')
        panel.thumbnail((1800,1000))
        panel.save(OUT / 'panels' / f'{iid:012d}.jpg')
        records.append({**item, 'selection_reason': rationale, 'role': 'real_scene_annotation_candidate',
                        'image_path': str(path), 'source_annotations': gt_records,
                        'automatic_proposals': proposals,
                        'training_ready': False, 'unknown_policy': 'Ignore pixels without accepted supervision; never background.',
                        'source_image_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        print(f'{number+1}/20 {iid}: GT={len(gt)} proposals={len(proposals)}',flush=True)
    packet = {'source': 'COCO train2017, visual scene selection by assistant', 'images': records,
              'categories': source['categories'], 'evaluation_overlap': 0,
              'model_checkpoint_sha256': hashlib.sha256(Path('models/release-v1/ObjectSAM-416.pt').read_bytes()).hexdigest(),
              'training_ready': False, 'policy': 'Original image context retained; proposals are separate, not automatic GT.'}
    (OUT / 'selected20.json').write_text(json.dumps(packet,indent=2))
    for page in range(5):
        sheet=Image.new('RGB',(1800,4*430),'white')
        for row,record in enumerate(records[page*4:(page+1)*4]):
            im=Image.open(OUT/'panels'/f"{record['id']:012d}.jpg")
            im.thumbnail((1800,400))
            sheet.paste(im,(0,row*430+24))
            ImageDraw.Draw(sheet).text((8,row*430+4),str(record['id']),fill='black')
        sheet.save(OUT/f'labels_{page}.jpg')


if __name__ == '__main__':
    main()
