"""Versioned, resumable SigLIP2 region/interior relabeling of original CF masks.

Only masks inside the frozen calibration area/confidence support are revised.
Smaller masks preserve v1 decisions. No original labels or images are overwritten.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

from siglip_fusion_gate import SiglipFusionGate
from train_student import ROOT, sha

sys.path.insert(0, '/home/aaron/ObjectSAM/pytools')
import ftl

DATA = ROOT / 'data/classroom-cropformer-siglip2'


def save_json(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def verify(output, expected=3807):
    manifest = {x['id']: x for x in json.loads((DATA / 'manifest.json').read_text())['images']}
    rows = {r['id']: r for r in map(json.loads, (output / 'labels.jsonl').read_text().splitlines())}
    samples = {r['id']: r for r in json.loads((output / 'samples.json').read_text())['images']}
    assert len(rows) == len(samples) == expected
    checked = 0
    for record in ftl.read(str(DATA / 'classroom.ftl')):
        iid = record['id']
        if iid not in samples:
            continue
        sample, row, src = samples[iid], rows[iid], manifest[iid]
        assert sha(ROOT / src['source_path']) == sample['source_sha256'] == row['source_sha256'] == src['sha256']
        idmap = ftl.idmap(record)
        image = np.asarray(Image.open(sample['mask_path']))
        expected_image = np.zeros(idmap.shape, np.uint16)
        annotations = []
        for label in row['labels']:
            k = label['mask_index']
            assert label['area'] == int((idmap == k).sum())
            assert abs(label['teacher_score'] - float(record['scores'][k])) < 1e-6
            assert label['excluded_background'] == (label['name'] in {'wall', 'ceiling', 'floor'})
            assert label['keep_for_training'] == (not label['excluded_background'] and label['teacher_score'] >= .5)
            if label['keep_for_training']:
                value = len(annotations) + 1
                expected_image[idmap == k] = value
                annotations.append(dict(mask_value=value, bbox=label['bbox'], area=label['area'], source_name=label['name']))
        assert annotations == sample['annotations']
        np.testing.assert_array_equal(image, expected_image)
        assert sample['split'] == ('train' if iid < 2664 else 'val' if iid >= 3121 else 'temporal_gap')
        checked += 1
    assert checked == expected
    save_json(output / 'integrity.json', dict(frames=checked, original_source_hashes=True,
              all_mask_pixels_match_original_cropformer=True, annotations_match=True, passed=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--policy-dir', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=0, help='Explicit integration test only')
    parser.add_argument('--batch', type=int, default=16)
    args = parser.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    for folder in ['frames', 'object_masks']:
        (out / folder).mkdir(exist_ok=True)
    policy = json.loads((args.policy_dir / 'final_candidate_policy.json').read_text())
    diagnostic = json.loads((args.policy_dir / 'fresh-diagnostic-v4/candidate_evaluation.json').read_text())
    policy_sha = sha(args.policy_dir / 'final_candidate_policy.json')
    assert diagnostic['gate_passed'] and policy_sha == diagnostic['frozen_policy_sha256']
    provenance = dict(policy_sha256=policy_sha, policy_dir=str(args.policy_dir.resolve()),
                      source_labels_sha256=sha(DATA / 'labeled-b32-gray/labels.jsonl'),
                      input_ftl_sha256=sha(DATA / 'classroom.ftl'), limit=args.limit,
                      minimum_relabel_area=policy['minimum_relabel_area'], batch=args.batch,
                      calibration_reference='47 AI-reviewed masks from training frames only',
                      not_unchanged_zero_shot_siglip=True, model='frozen SigLIP2 giant + calibrated region/interior heads')
    if (out / 'provenance.json').exists():
        assert json.loads((out / 'provenance.json').read_text()) == provenance, 'Resume configuration changed'
    else:
        save_json(out / 'provenance.json', provenance)
    originals = {r['id']: r for r in map(json.loads, (DATA / 'labeled-b32-gray/labels.jsonl').read_text().splitlines())}
    manifest = {x['id']: x for x in json.loads((DATA / 'manifest.json').read_text())['images']}
    records = list(ftl.read(str(DATA / 'classroom.ftl')))
    if args.limit:
        records = records[:args.limit]
    gate = SiglipFusionGate(args.policy_dir, batch=args.batch)
    began = time.perf_counter()
    stats = Counter()
    for record in records:
        iid = record['id']; cached = out / 'frames' / f'{iid:08d}.json'
        if cached.exists():
            saved = json.loads(cached.read_text())
            assert saved['policy_sha256'] == policy_sha
            assert (out / 'object_masks' / f'{iid:08d}.png').exists()
        else:
            src = manifest[iid]; original = originals[iid]
            assert sha(ROOT / src['source_path']) == src['sha256'] == original['source_sha256']
            rgb = np.asarray(Image.open(ROOT / src['source_path']).convert('RGB'))
            idmap = ftl.idmap(record)
            labels = [dict(label) for label in original['labels']]
            eligible = [i for i, lab in enumerate(labels) if lab['teacher_score'] >= .5 and lab['area'] >= policy['minimum_relabel_area']]
            pred = gate.infer([rgb] * len(eligible), [idmap == labels[i]['mask_index'] for i in eligible])
            for index, result in zip(eligible, pred):
                label = labels[index]
                label['original_v1'] = {key: label[key] for key in ['name', 'excluded_background', 'keep_for_training']}
                label.update(result, relabel_method='SigLIP2 giant calibrated region/interior fusion')
                label['keep_for_training'] = not label['excluded_background'] and label['teacher_score'] >= .5
            filtered = np.zeros(idmap.shape, np.uint16); annotations = []
            for label in labels:
                if label['keep_for_training']:
                    value = len(annotations) + 1
                    filtered[idmap == label['mask_index']] = value
                    annotations.append(dict(mask_value=value, bbox=label['bbox'], area=label['area'], source_name=label['name']))
            mask_path = out / 'object_masks' / f'{iid:08d}.png'
            temporary = mask_path.with_suffix('.tmp.png')
            Image.fromarray(filtered).save(temporary); temporary.replace(mask_path)
            sample = dict(id=iid, image_path=str(ROOT / src['source_path']), source_sha256=src['sha256'],
                          mask_path=str(mask_path), width=src['width'], height=src['height'],
                          split='train' if iid < 2664 else 'val' if iid >= 3121 else 'temporal_gap', annotations=annotations)
            row = dict(id=iid, source_path=src['source_path'], source_sha256=src['sha256'], labels=labels)
            saved = dict(policy_sha256=policy_sha, row=row, sample=sample)
            save_json(cached, saved)
        row = saved['row']; stats['frames'] += 1
        for label in row['labels']:
            stats['masks_named'] += 1
            stats['kept'] += int(label['keep_for_training'])
            stats['confident_background'] += int(label['excluded_background'] and label['teacher_score'] >= .5)
            stats['revised_by_fusion'] += int('original_v1' in label)
            if 'original_v1' in label:
                old = label['original_v1']
                stats['keep_to_exclude'] += int(old['keep_for_training'] and not label['keep_for_training'])
                stats['exclude_to_keep'] += int(not old['keep_for_training'] and label['keep_for_training'])
        summary = dict(counts=dict(stats), elapsed_seconds=time.perf_counter() - began,
                       phase='labeling', completed=False, integration_test_only=bool(args.limit), **provenance)
        save_json(out / 'summary.json', summary)
        print(json.dumps(dict(frame=iid, **dict(stats))), flush=True)
    all_rows = [json.loads((out / 'frames' / f"{r['id']:08d}.json").read_text()) for r in records]
    all_rows.sort(key=lambda x: x['sample']['id'])
    (out / 'labels.jsonl').write_text(''.join(json.dumps(x['row']) + '\n' for x in all_rows))
    save_json(out / 'samples.json', dict(images=[x['sample'] for x in all_rows],
        supervision='Original CropFormer masks; selective SigLIP2 giant calibrated correction; unsupported small masks retain v1 names',
        background_names=['wall', 'floor', 'ceiling'], temporal_split=[.7, .82], exhaustive_human_ground_truth=False,
        policy_sha256=policy_sha, calibration_on_training_only=True))
    verify(out, expected=len(records))
    summary.update(phase='completed', completed=True, integrity_passed=True, samples_sha256=sha(out / 'samples.json'))
    save_json(out / 'summary.json', summary)


if __name__ == '__main__':
    main()
