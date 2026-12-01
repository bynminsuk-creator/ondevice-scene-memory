"""Bounded GPU fine-tuning pilot on synthetic cutouts; never replace the baseline."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='small-cutouts-v1')
    parser.add_argument('--warmup-bias-lr', type=float)
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in {'.', '..'}:
        parser.error('--name must be a single directory name')
    if args.warmup_bias_lr is not None and args.warmup_bias_lr < 0:
        parser.error('--warmup-bias-lr must be nonnegative')
    source = ROOT / 'models/release-v1/ObjectSAM-416.pt'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != '2917144d060151f6ac0a7b7dcfeb55e4ee98148c51befb09bb8438ba028a5dd4':
        raise ValueError('Unexpected baseline checkpoint')
    if not torch.cuda.is_available():
        raise RuntimeError('Run with .venv-gpu on a working CUDA device')
    data = ROOT / 'data/segmentation/pilot'
    manifest = json.loads((data / 'manifest.json').read_text())
    assert manifest['evaluation_image_overlap'] == 0
    assert set(manifest['train_source_images']).isdisjoint(manifest['val_source_images'])
    output = ROOT / 'runs/segmentation-pilot' / args.name
    if output.exists():
        raise FileExistsError('Preserve previous experiment; choose a new explicit experiment name')
    arguments = dict(data=str(data / 'data.yaml'), imgsz=640, epochs=5, batch=4, nbs=4,
                     device=0, workers=2, amp=False, optimizer='SGD', lr0=.0003,
                     lrf=.5, momentum=.937, weight_decay=.0005, warmup_epochs=.5,
                     freeze=11, mosaic=0., close_mosaic=0, mixup=0., copy_paste=0.,
                     degrees=0., translate=0., scale=0., fliplr=.5, hsv_h=.01,
                     hsv_s=.2, hsv_v=.2, overlap_mask=False,
                     seed=20261117, deterministic=True, plots=False, save_period=1,
                     project=str(output.parent), name=output.name, exist_ok=False,
                     patience=5, val=True)
    if args.warmup_bias_lr is not None:
        arguments['warmup_bias_lr'] = args.warmup_bias_lr
    model = YOLO(str(source))
    # The checkpoint's YAML builds both training heads. Verify rather than silently changing the network.
    if not model.model.yaml.get('end2end'):
        raise ValueError('Expected YOLO26 dual-head training YAML')
    model.train(**arguments)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    report = {'purpose': 'Exploratory small-object auxiliary training on synthetic cutouts.',
              'baseline_checkpoint_sha256': digest, 'baseline_preserved': True,
              'dataset_manifest_sha256': hashlib.sha256((data / 'manifest.json').read_bytes()).hexdigest(),
              'arguments': arguments, 'adopted_as_default': False,
              'candidate': str((output / 'weights/last.pt').relative_to(ROOT)),
              'limitations': ['Plain backgrounds do not represent real rooms.',
                              'No touching-object or structure-suppression claim.',
                              'Compare on real dev images before considering this candidate.']}
    (output / 'experiment.json').write_text(json.dumps(report, indent=2))
    if args.name == 'small-cutouts-v1':
        (ROOT / 'data/segmentation/pilot_training.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
