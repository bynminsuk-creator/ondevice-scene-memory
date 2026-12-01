"""Create a small, fully labelled synthetic auxiliary dataset from COCO train2017.

COCO's incomplete open-world labels must not turn unknown real objects into
background. Therefore only annotated object cutouts are pasted onto generated
plain backgrounds. This is an exploratory augmentation pilot, not deployment
domain data or a substitute for a human audit.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import urllib.request
import zipfile

import cv2
import numpy as np
from PIL import Image

from evaluate import ANCHORS, DATA, decode_gt

OUT = DATA / 'pilot'


def paste_objects(pool, output, rng, count):
    images = output / 'images'
    labels = output / 'labels'
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        shade = rng.integers(50, 220, 3)
        image = np.broadcast_to(shade, (640, 640, 3)).astype(np.uint8).copy()
        masks = []
        for number in range(int(rng.integers(3, 7))):
            crop, mask, aid = pool[int(rng.integers(len(pool)))]
            # Small / medium / larger objects in each scene, without distorting aspect ratio.
            span = int(rng.integers(20, 49) if number % 2 == 0 else rng.integers(64, 193))
            scale = span / max(crop.shape[:2])
            width = max(4, round(crop.shape[1] * scale))
            height = max(4, round(crop.shape[0] * scale))
            patch = cv2.resize(crop, (width, height), interpolation=cv2.INTER_LINEAR)
            region = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
            if region.sum() < 32:
                continue
            # Reject overlaps here: every pasted object has a complete, unambiguous target.
            for attempt in range(30):
                left, top = int(rng.integers(640-width)), int(rng.integers(640-height))
                full = np.zeros((640, 640), bool)
                full[top:top+height, left:left+width] = region
                if not any((full & old).any() for old in masks):
                    break
            else:
                continue
            image[top:top+height, left:left+width][region] = patch[region]
            masks.append(full)
        lines = []
        for mask in masks:
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if len(contours) != 1:
                # Tiny resize artifacts: erase unlabeled object pixels rather than label them background.
                image[mask] = shade
                continue
            contour = cv2.approxPolyDP(contours[0], .25, True).reshape(-1, 2)
            if len(contour) < 3:
                image[mask] = shade
                continue
            lines.append('0 ' + ' '.join(f'{v:.7f}' for v in (contour / 640).ravel()))
        Image.fromarray(image).save(images / f'{index:04d}.png')
        (labels / f'{index:04d}.txt').write_text('\n'.join(lines) + '\n')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(DATA / 'raw/annotations_trainval2017.zip') as z:
        source = json.loads(z.read('annotations/instances_train2017.json'))
    names = {c['id']: c['name'] for c in source['categories']}
    annotations = defaultdict(list)
    for a in source['annotations']:
        if not a['iscrowd']:
            annotations[a['image_id']].append(a)
    image_info = {i['id']: i for i in source['images']}
    eligible = sorted(iid for iid, anns in annotations.items()
                      if 3 <= len(anns) <= 30 and any(names[a['category_id']] in ANCHORS for a in anns))
    rng = np.random.default_rng(20261117)
    ids = rng.choice(eligible, 64, replace=False).tolist()
    eval_manifest = json.loads((DATA / 'manifest.json').read_text())
    assert set(ids).isdisjoint({i['id'] for i in eval_manifest['images']})
    original = OUT / 'source_images'
    original.mkdir(exist_ok=True)

    def download(iid):
        filename = image_info[iid]['file_name']
        path = original / filename
        if not path.exists():
            temp = path.with_suffix('.download')
            urllib.request.urlretrieve('https://s3.amazonaws.com/images.cocodataset.org/train2017/' + filename, temp)
            temp.replace(path)
        return iid

    with ThreadPoolExecutor(max_workers=6) as executor:
        list(executor.map(download, ids))
    pools = {'train': [], 'val': []}
    selected = []
    for number, iid in enumerate(ids):
        item = image_info[iid]
        split = 'train' if number < 48 else 'val'
        rgb = np.asarray(Image.open(original / item['file_name']).convert('RGB'))
        used = []
        for ann in annotations[iid]:
            mask = decode_gt(ann, item['height'], item['width'])
            # Avoid ambiguous multipart/holed cutouts for this first synthetic pilot.
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if len(contours) != 1 or mask.sum() < 256:
                continue
            y, x = np.nonzero(mask)
            box = (slice(y.min(), y.max()+1), slice(x.min(), x.max()+1))
            crop, cut = rgb[box].copy(), mask[box].copy()
            if min(crop.shape[:2]) < 12:
                continue
            pools[split].append((crop, cut, ann['id']))
            used.append(ann)
        selected.append({**item, 'split': split, 'cutout_annotations': used})
    if not all(pools.values()):
        raise ValueError('No usable object cutouts')
    for split, count in [('train', 192), ('val', 32)]:
        paste_objects(pools[split], OUT / split, rng, count)
    config = f'path: {OUT.resolve()}\ntrain: train/images\nval: val/images\nnames:\n  0: object\n'
    (OUT / 'data.yaml').write_text(config)
    manifest = {
        'source': 'COCO train2017 only', 'seed': 20261117,
        'train_source_images': ids[:48], 'val_source_images': ids[48:],
        'images': selected, 'generated_train': 192, 'generated_val': 32,
        'cutouts': {k: len(v) for k, v in pools.items()},
        'evaluation_image_overlap': 0,
        'purpose': 'Exploratory small-object segmentation auxiliary training; plain backgrounds, no real-scene claim.',
        'limitations': ['No touching/overlapping-object training in this first pilot.',
                        'Synthetic backgrounds do not represent real rooms or prove structure suppression.',
                        'Original pretraining may have used these COCO train images; not a new generalization benchmark.']}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in ['cutouts', 'generated_train', 'generated_val', 'evaluation_image_overlap']}, indent=2))


if __name__ == '__main__':
    main()
