"""Small, reproducible COCO-val diagnostic for class-agnostic ObjectSAM masks.

This measures recall on annotated COCO objects, NOT open-world precision/mAP.
Furniture-containing photos are a proxy sample, not a verified indoor dataset.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as mask_utils
from scipy.optimize import linear_sum_assignment

from ref_detect import OrtDetector

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/segmentation'
ANCHORS = {'chair', 'couch', 'bed', 'dining table', 'toilet', 'tv', 'refrigerator', 'oven', 'sink'}


def prepare(count=40, seed=2026):
    if count < 2:
        raise ValueError('Need at least two images for dev/test separation')
    archive = DATA / 'raw/annotations_trainval2017.zip'
    with zipfile.ZipFile(archive) as z:
        annotations = json.loads(z.read('annotations/instances_val2017.json'))
    names = {c['id']: c['name'] for c in annotations['categories']}
    grouped = {}
    for a in annotations['annotations']:
        grouped.setdefault(a['image_id'], []).append(a)
    eligible = sorted(i['id'] for i in annotations['images']
                      if any(not a['iscrowd'] and names[a['category_id']] in ANCHORS
                             for a in grouped.get(i['id'], [])))
    rng = np.random.default_rng(seed)
    ids = rng.choice(eligible, size=count, replace=False).tolist()
    images = {i['id']: i for i in annotations['images']}
    selected = []
    for index, iid in enumerate(ids):
        selected.append({**images[iid], 'split': 'dev' if index < count // 2 else 'test',
                         'annotations': grouped[iid]})
    dest = DATA / 'images'
    dest.mkdir(parents=True, exist_ok=True)

    def download(item):
        path = dest / item['file_name']
        if not path.exists():
            # Official COCO image bucket, accessed through S3's valid TLS hostname.
            url = 'https://s3.amazonaws.com/images.cocodataset.org/val2017/' + item['file_name']
            temporary = path.with_suffix('.download')
            urllib.request.urlretrieve(url, temporary)
            temporary.replace(path)
        with Image.open(path) as im:
            assert im.size == (item['width'], item['height'])

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(download, selected))
    manifest = {'source': 'COCO val2017 instances', 'seed': seed,
                'selection': 'Random furniture/appliance-containing images; not verified indoor scenes.',
                'anchor_categories': sorted(ANCHORS), 'categories': names, 'images': selected}
    (DATA / 'manifest.json').write_text(json.dumps(manifest))
    print(f'Prepared {len(selected)} images, dev/test = {count // 2}/{count - count // 2}', flush=True)


def decode_gt(annotation, h, w):
    seg = annotation['segmentation']
    if isinstance(seg, list):
        seg = mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
    elif isinstance(seg['counts'], list):
        seg = mask_utils.frPyObjects(seg, h, w)
    return mask_utils.decode(seg).astype(bool)


def matched_count(iou, threshold):
    if not iou.size:
        return 0
    # Maximize the number of valid one-to-one matches first; IoU only breaks ties.
    weight = (iou >= threshold) * (min(iou.shape) + 1) + iou
    rows, cols = linear_sum_assignment(-weight)
    return int((iou[rows, cols] >= threshold).sum())


def mask_ious(pred, gt):
    # Encode full-resolution masks to RLE to avoid a large pixel-matrix product.
    if not len(pred) or not len(gt):
        return np.zeros((len(pred), len(gt)), dtype=np.float64)
    p = [mask_utils.encode(np.asfortranarray(m.astype(np.uint8))) for m in pred]
    g = [mask_utils.encode(np.asfortranarray(m.astype(np.uint8))) for m in gt]
    return np.asarray(mask_utils.iou(p, g, [0] * len(g)))


def overlay(rgb, masks):
    out = rgb.astype(np.float32).copy()
    colors = np.random.default_rng(7).integers(50, 255, (len(masks), 3))
    for m, color in zip(masks, colors):
        out[m] = out[m] * .55 + color * .45
    return Image.fromarray(out.astype(np.uint8))


def run(model, thresholds, split, tag=None, area_min=24, decoder='upstream', backend='onnx'):
    manifest_bytes = (DATA / 'manifest.json').read_bytes()
    manifest = json.loads(manifest_bytes)
    items = [i for i in manifest['images'] if split == 'all' or i['split'] == split]
    if not items:
        raise ValueError('No selected images')
    if decoder == 'app':
        from app_detector import AppDetector
        detector = AppDetector(model, min(thresholds), backend)
    else:
        if backend != 'onnx':
            raise ValueError('The upstream detector only supports ONNX')
        detector = OrtDetector(str(model), conf_th=min(thresholds), area_min=area_min, threads=4)
    choose = lambda scores, threshold: scores >= threshold if decoder == 'app' else scores > threshold
    report_dir = DATA / 'results'
    if tag:
        if Path(tag).name != tag or tag in {'.', '..'}:
            raise ValueError('tag must be a single directory name')
        report_dir = report_dir / tag
    report_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in items:
        rgb = np.asarray(Image.open(DATA / 'images' / item['file_name']).convert('RGB'))
        anns = [a for a in item['annotations'] if not a['iscrowd']]
        gt = [decode_gt(a, item['height'], item['width']) for a in anns]
        result = detector.detect(rgb)
        ious = mask_ious(result['masks'], gt)
        per_threshold = {}
        for threshold in thresholds:
            chosen = choose(result['score'], threshold)
            matrix = ious[chosen]
            per_threshold[str(threshold)] = {
                'gt': len(gt), 'predictions': int(chosen.sum()),
                'matched50': matched_count(matrix, .5), 'matched75': matched_count(matrix, .75),
                'small_gt': sum(a['area'] < 32**2 for a in anns),
                'small_found50': 0,
            }
            # A separate size-specific diagnostic: best available mask per small GT.
            small = np.array([a['area'] < 32**2 for a in anns])
            best = matrix.max(axis=0) if len(matrix) else np.zeros(len(gt))
            per_threshold[str(threshold)]['small_found50'] = int(((best >= .5) & small).sum())
        baseline = choose(result['score'], .25)
        combined = Image.new('RGB', (rgb.shape[1] * 2, rgb.shape[0] + 28), 'white')
        combined.paste(overlay(rgb, gt), (0, 28))
        visual_conf = .35 if decoder == 'app' else .25
        combined.paste(overlay(rgb, result['masks'][choose(result['score'], visual_conf)]), (rgb.shape[1], 28))
        ImageDraw.Draw(combined).text((8, 7), 'COCO annotated objects (incomplete open-world GT)', fill='black')
        ImageDraw.Draw(combined).text((rgb.shape[1] + 8, 7), f'ObjectSAM-{detector.S}, conf={visual_conf}', fill='black')
        combined.thumbnail((1280, 900))
        combined.save(report_dir / f"{item['id']:012d}.jpg")
        best = ious[baseline].max(axis=0) if baseline.any() else np.zeros(len(gt))
        app_conf = choose(result['score'], .35)
        best_app = ious[app_conf].max(axis=0) if app_conf.any() else np.zeros(len(gt))
        best_low = ious.max(axis=0) if len(ious) else np.zeros(len(gt))
        rows.append({'id': item['id'], 'split': item['split'], 'thresholds': per_threshold,
                     'objects': [{'annotation_id': a['id'],
                                  'category': manifest['categories'][str(a['category_id'])],
                                  'area': a['area'], 'best_iou_at_025': float(v),
                                  'best_iou_at_035': float(app_v),
                                  'best_iou_at_min_conf': float(low_v),
                                  'min_conf': min(thresholds)}
                                 for a, v, app_v, low_v in zip(anns, best, best_app, best_low)]})
        print(f"{len(rows)}/{len(items)} image={item['id']} GT={len(gt)}", flush=True)
    summary = {}
    for group in ['dev', 'test']:
        group_rows = [r for r in rows if r['split'] == group]
        if not group_rows:
            continue
        summary[group] = {}
        for t in thresholds:
            totals = {k: sum(r['thresholds'][str(t)][k] for r in group_rows)
                      for k in ['gt', 'predictions', 'matched50', 'matched75', 'small_gt', 'small_found50']}
            summary[group][str(t)] = {**totals, 'images': len(group_rows),
                'recall50': totals['matched50'] / max(totals['gt'], 1),
                'recall75': totals['matched75'] / max(totals['gt'], 1),
                'small_best_recall50': totals['small_found50'] / totals['small_gt'] if totals['small_gt'] else None,
                'predictions_per_image': totals['predictions'] / len(group_rows)}
    report = {'model': str(model), 'model_sha256': hashlib.sha256(model.read_bytes()).hexdigest(),
              'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
              'input_size': detector.S, 'area_min_grid_cells': area_min if decoder == 'upstream' else None,
              'decoder': decoder, 'runtime_metadata': getattr(detector, 'metadata', {}),
              'visualization_confidence': .35 if decoder == 'app' else .25,
              'summary': summary, 'frames': rows,
              'limitations': ['COCO 80-category GT is incomplete for class-agnostic objects; no open-world precision or mAP.',
                  'No wall/floor/ceiling labels: structure false positives are NOT measured.',
                  'Sample selected by furniture categories; not confirmed indoor-only or deployment-camera data.',
                  'Not a held-out new benchmark: original training used COCO validation for calibration/evaluation.',
                  ('Upstream raw-output/NMS decoder; not the deployed end-to-end pipeline.' if decoder == 'upstream'
                   else 'Actual app frame decoder; excludes later 3D fragment filtering and object memory.'),
                  'Threshold sweep changes mask selection, not trained weights; recall alone cannot select a best threshold.']}
    (report_dir / f'report_{split}.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('--count', type=int, default=40)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--model', type=Path, default=ROOT / 'models/original-v1/ObjectSAM-416.onnx')
    parser.add_argument('--split', choices=['dev', 'test', 'all'], default='dev')
    parser.add_argument('--tag', help='Separate result subdirectory, preserving previous runs')
    parser.add_argument('--area-min', type=int, default=24, help='Minimum mask area in prototype-grid cells')
    parser.add_argument('--decoder', choices=['upstream', 'app'], default='upstream')
    parser.add_argument('--backend', choices=['onnx', 'torch'], default='onnx')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.count, args.seed)
    else:
        if args.area_min < 0:
            parser.error('--area-min must be nonnegative')
        run(args.model, [.1, .25, .35, .5], args.split, args.tag, args.area_min, args.decoder, args.backend)
