"""Audit existing reviewed partial labels without changing annotation decisions."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate import DATA, decode_gt, mask_ious


def main():
    source = DATA / 'annotation-review/reviewed/partial_labels.json'
    packet = json.loads(source.read_text())
    eval_ids = {i['id'] for i in json.loads((DATA / 'manifest.json').read_text())['images']}
    ids, ann_ids, rows = set(), set(), []
    for item in packet['images']:
        assert item['id'] not in ids and item['id'] not in eval_ids
        ids.add(item['id'])
        path = Path(item['image_path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['source_image_sha256']
        with Image.open(path) as im:
            assert im.size == (item['width'], item['height'])
        masks = []
        for ann in item['annotations']:
            assert ann['id'] not in ann_ids
            ann_ids.add(ann['id'])
            mask = decode_gt(ann, item['height'], item['width'])
            assert mask.shape == (item['height'], item['width']) and mask.any()
            assert int(mask.sum()) == ann['area']
            assert ann['image_id'] == item['id'] and ann['category_id'] == 1
            yy, xx = np.where(mask)
            expected = [int(xx.min()), int(yy.min()), int(xx.max()-xx.min()+1), int(yy.max()-yy.min()+1)]
            assert np.allclose(ann['bbox'], expected)
            masks.append(mask)
        ignore = np.asarray(Image.open(item['ignore_mask'])) > 0
        known_path = Path(item['ignore_mask'].replace('_ignore.png', '_known_positive.png'))
        known = np.asarray(Image.open(known_path)) > 0
        union = np.logical_or.reduce(masks)
        assert not (ignore & known).any() and (ignore | known).all()
        assert not (known & ~union).any()
        assert int(known.sum()) == item['known_positive_pixels']
        assert int(ignore.sum()) == item['unknown_pixels']
        assert item['background_supervised_pixels'] == 0
        assert not item['training_ready_for_stock_yolo'] and not item['exhaustive_object_annotation']
        matrix = mask_ious(masks, masks)
        near_duplicates = np.argwhere(np.triu(matrix >= .95, k=1)).tolist()
        overlap_pixels = int((np.stack(masks).sum(0) > 1).sum())
        rows.append(dict(id=item['id'], instances=len(masks), known_pixels=int(known.sum()),
            unknown_pixels=int(ignore.sum()), overlap_pixels=overlap_pixels,
            near_duplicate_annotation_pairs=[[item['annotations'][a]['id'], item['annotations'][b]['id']]
                                             for a, b in near_duplicates]))
    out = DATA / 'round2/label_audit.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    report = dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        images=len(rows), instances=len(ann_ids), evaluation_id_overlap=0,
        known_pixels=sum(r['known_pixels'] for r in rows), unknown_pixels=sum(r['unknown_pixels'] for r in rows),
        overlapping_instance_pixels=sum(r['overlap_pixels'] for r in rows),
        near_duplicate_pairs=sum(len(r['near_duplicate_annotation_pairs']) for r in rows),
        structural_checks_passed=True, exhaustive_annotation=False, expert_review=False,
        annotation_decisions_changed=False, rows=rows)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='rows'}, indent=2))


if __name__ == '__main__':
    main()
