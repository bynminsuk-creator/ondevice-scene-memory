"""Same-reference model metrics and fixed reviewed-mask diagnostics for v2.

Automatic reference agreement is not human accuracy. ROI background coverage
is not an exhaustive false-positive rate. All references are the same recording.
"""
import argparse
import gc
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
import torch
from ultralytics import YOLO

from train_student import ROOT, BASELINE, ClassroomValidator, data_config, sha
sys.path.insert(0, str(ROOT / 'scripts/segmentation'))
from app_detector import AppDetector
sys.path.insert(0, '/home/aaron/ObjectSAM/pytools')
import ftl

DATA = ROOT / 'data/classroom-cropformer-siglip2'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--revision-dir', type=Path, required=True)
    args = ap.parse_args(); rev = args.revision_dir.resolve()
    out = rev / 'evaluation'; out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    models = {'original': BASELINE, 'v1': DATA / 'training/student/weights/best.pt',
              'v2': rev / 'training/student/weights/best.pt'}
    report = {'models': {k: {'path': str(p), 'sha256': sha(p)} for k, p in models.items()},
              'not_human_ground_truth': True, 'same_recording_as_training': True,
              'references': {}, 'metrics': {}}
    # Both original and revised references are evaluated for EVERY model.
    for name, samples in [('v1_auto', DATA / 'labeled-b32-gray/samples.json'),
                          ('v2_auto', rev / 'labeled-v2-fusion-supported/samples.json')]:
        folder = out / name; folder.mkdir(exist_ok=True)
        cfg = data_config(samples, folder)
        report['references'][name] = {'samples': str(samples), 'sha256': sha(samples), 'validation_frames': 686}
        report['metrics'][name] = {}
        for kind, path in models.items():
            metric_path = folder / f'{kind}-metrics.json'
            model = YOLO(str(path))
            metrics = model.val(validator=ClassroomValidator, data=str(cfg), imgsz=640, batch=8,
                device=0, workers=2, overlap_mask=False, mask_ratio=4, plots=False,
                project=str(folder), name=kind, exist_ok=True)
            values = {k: float(v) for k, v in metrics.results_dict.items()}
            metric_path.write_text(json.dumps(values, indent=2) + '\n')
            report['metrics'][name][kind] = values
            del model, metrics; gc.collect(); torch.cuda.empty_cache()
        (out / 'same-reference-metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    refpath = rev / 'fresh-diagnostic-v4/고정참조판정.json'
    cases = [c for c in json.loads(refpath.read_text())['cases'] if c['proposed_action'] != 'needs_review']
    ids = sorted({c['frame'] for c in cases})
    maps = {r['id']: ftl.idmap(r) for r in ftl.read(str(DATA / 'classroom.ftl')) if r['id'] in ids}
    src = {r['id']: r for r in json.loads((DATA / 'manifest.json').read_text())['images']}
    roi = {'reference_sha256': sha(refpath), 'threshold': .35,
           'not_exhaustive_object_annotations': True, 'not_dataset_mAP': True,
           'same_recording_ai_reviewed_rois': True, 'models': {}}
    for kind, path in models.items():
        detector = AppDetector(path, conf_th=.35, backend='torch')
        details = []
        for iid in ids:
            rgb = np.asarray(Image.open(ROOT / src[iid]['source_path']).convert('RGB'))
            pred = detector.detect(rgb)['masks']
            union = pred.any(0) if len(pred) else np.zeros(maps[iid].shape, bool)
            group = [c for c in cases if c['frame'] == iid]
            objects = [c for c in group if c['proposed_action'] == 'keep']
            targets = [maps[iid] == c['mask_index'] for c in objects]
            ious = np.zeros((len(targets), len(pred)))
            for i, target in enumerate(targets):
                inter = (pred & target).sum((1, 2))
                ious[i] = inter / np.maximum((pred | target).sum((1, 2)), 1)
            assignment = {}
            if ious.size:
                rows, cols = linear_sum_assignment(-ious)
                assignment = {int(i): float(ious[i, j]) for i, j in zip(rows, cols)}
            for c in group:
                target = maps[iid] == c['mask_index']
                detail = dict(number=c['number'], frame=iid, mask_index=c['mask_index'], action=c['proposed_action'])
                if c['proposed_action'] == 'exclude':
                    detail['background_covered_fraction'] = float((union & target).sum() / target.sum())
                    detail['background_pixels'] = int(target.sum())
                    detail['covered_pixels'] = int((union & target).sum())
                else:
                    index = objects.index(c)
                    detail['one_to_one_iou'] = assignment.get(index, 0.)
                    detail['matched_iou_50'] = assignment.get(index, 0.) >= .5
                details.append(detail)
        backgrounds = [r for r in details if r['action'] == 'exclude']
        objects = [r for r in details if r['action'] == 'keep']
        roi['models'][kind] = dict(cases=details, background_regions=len(backgrounds), object_regions=len(objects),
            mean_background_coverage=float(np.mean([r['background_covered_fraction'] for r in backgrounds])),
            area_weighted_background_coverage=sum(r['covered_pixels'] for r in backgrounds) / sum(r['background_pixels'] for r in backgrounds),
            objects_matched_iou_50=sum(r['matched_iou_50'] for r in objects))
        del detector; gc.collect(); torch.cuda.empty_cache()
    (out / 'reviewed-roi-diagnostics.json').write_text(json.dumps(roi, indent=2) + '\n')
    for kind, path in models.items():
        assert sha(path) == report['models'][kind]['sha256']
    visual = dict(baseline=str(models['v1']), candidate=str(models['v2']),
                  baseline_sha256=sha(models['v1']), candidate_sha256=sha(models['v2']))
    (out / 'visual-model-pair.json').write_text(json.dumps(visual, indent=2) + '\n')
    print(json.dumps({'completed': True, 'output': str(out)}), flush=True)


if __name__ == '__main__':
    main()
