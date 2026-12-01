"""CPU comparison on the frozen development split; test is never opened.

COCO weights and ObjectSAM have different training targets. Their known-object
recalls are a diagnostic, not an architecture-controlled open-world benchmark.
"""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

from evaluate import DATA, ROOT, decode_gt, mask_ious, matched_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DATA / 'round2/model_comparison.json')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(4)
    manifest_bytes = (DATA / 'manifest.json').read_bytes()
    manifest = json.loads(manifest_bytes)
    images = [i for i in manifest['images'] if i['split'] == 'dev']
    variants = [
        ('yolov8s_coco_nms', 'yolov8s-seg.pt', False, 'COCO 80 classes'),
        ('yolo26s_coco_nms', 'yolo26s-seg.pt', False, 'COCO 80 classes'),
        ('yolo26s_coco_e2e', 'yolo26s-seg.pt', True, 'COCO 80 classes'),
        ('objectsam26n_e2e', 'ObjectSAM-416.pt', True, 'ObjectSAM class-agnostic distillation'),
    ]
    report = {
        'torch': torch.__version__, 'ultralytics': ultralytics.__version__,
        'platform': platform.platform(), 'processor': platform.processor(),
        'device': 'cpu', 'threads': 4, 'imgsz': 640, 'rect': False,
        'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
        'split': 'dev', 'test_used': False, 'models': {},
        'limitations': [
            'Known-object class-agnostic recall only; no open-world precision/mAP.',
            'COCO and ObjectSAM training data/targets differ; not a controlled n-vs-s ablation.',
            'CPU timing is not board/NPU timing. Warmup excluded; 20 different images.',
            'Ultralytics native full-resolution masks; separate from actual Rust app decoder.',
            'No pretrained COCO YOLO26n checkpoint locally; ObjectSAM is not that checkpoint.',
        ],
    }
    for tag, filename, end2end, training in variants:
        path = ROOT / 'models/release-v1' / filename
        yolo = YOLO(str(path))
        total_params = sum(p.numel() for p in yolo.model.parameters())
        kwargs = dict(imgsz=640, rect=False, conf=.1, iou=.7, max_det=300,
                      retina_masks=True, device='cpu', verbose=False, save=False,
                      nms=not end2end)
        source = str(DATA / 'images' / images[0]['file_name'])
        for _ in range(3):
            yolo.predict(source, **kwargs)
        torch.set_num_threads(4)
        frames = []
        for item in images:
            started = time.perf_counter()
            result = yolo.predict(str(DATA / 'images' / item['file_name']), **kwargs)[0]
            elapsed = (time.perf_counter() - started) * 1000
            masks = (result.masks.data.cpu().numpy().astype(bool) if result.masks is not None
                     else np.zeros((0, item['height'], item['width']), dtype=bool))
            if masks.shape[1:] != (item['height'], item['width']):
                raise ValueError('Expected full-resolution masks')
            scores = result.boxes.conf.cpu().numpy()
            anns = [a for a in item['annotations'] if not a['iscrowd']]
            gt = [decode_gt(a, item['height'], item['width']) for a in anns]
            matrix = mask_ious(masks, gt)
            thresholds = {}
            for threshold in [.1, .25, .35, .5]:
                chosen = scores >= threshold
                iou = matrix[chosen]
                best = iou.max(0) if len(iou) else np.zeros(len(gt))
                small = np.array([a['area'] < 32**2 for a in anns])
                thresholds[str(threshold)] = dict(
                    gt=len(gt), predictions=int(chosen.sum()),
                    matched50=matched_count(iou, .5), matched75=matched_count(iou, .75),
                    small_gt=int(small.sum()), small_best_found50=int(((best >= .5) & small).sum()))
            frames.append(dict(id=item['id'], milliseconds={**result.speed, 'call': elapsed},
                               thresholds=thresholds))
        summary = {}
        for t in [.1, .25, .35, .5]:
            keys = frames[0]['thresholds'][str(t)].keys()
            totals = {k: sum(f['thresholds'][str(t)][k] for f in frames) for k in keys}
            summary[str(t)] = {**totals, 'recall50': totals['matched50']/totals['gt'],
                               'recall75': totals['matched75']/totals['gt']}
        timing = {k: {f'p{p}': float(np.percentile([f['milliseconds'][k] for f in frames], p))
                      for p in [50, 95]} for k in ['preprocess', 'inference', 'postprocess', 'call']}
        report['models'][tag] = dict(path=str(path.relative_to(ROOT)), training=training,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(), parameters_before_fusion=total_params,
            parameters_after_fusion=sum(p.numel() for p in yolo.predictor.model.model.parameters()),
            actual_end2end=bool(yolo.predictor.model.end2end), summary=summary,
            timing_ms=timing, frames=frames)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        print(tag, json.dumps(summary['0.35']), json.dumps(timing['inference']), flush=True)


if __name__ == '__main__':
    main()
