"""Train the existing one-class ObjectSAM from CropFormer/SigLIP2 instance maps.

Use native instance pixels rather than polygon contours so holes are preserved.
Validation measures agreement with automatic teacher labels, not human accuracy.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data import build_dataloader
from ultralytics.models.yolo.segment import SegmentationTrainer, SegmentationValidator
import yaml

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / 'models/release-v1/ObjectSAM-416.pt'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class ExactMaskDataset(Dataset):
    def __init__(self, samples, split, imgsz=640, augment=False):
        self.items = [x for x in json.loads(Path(samples).read_text())['images'] if x['split'] == split]
        if not self.items:
            raise ValueError(f'No {split} samples in {samples}')
        self.imgsz = imgsz
        self.augment = augment
        self.rect = False
        self.mosaic = False
        self.im_files = [s['image_path'] for s in self.items]
        self.labels = [{'cls': np.zeros((len(s['annotations']), 1), np.float32),
                        'bboxes': np.array([a['bbox'] for a in s['annotations']], np.float32).reshape(-1, 4)}
                       for s in self.items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        s = self.items[index]
        rgb = cv2.imread(s['image_path'])
        instances = cv2.imread(s['mask_path'], cv2.IMREAD_UNCHANGED)
        if rgb is None or instances is None:
            raise FileNotFoundError(s['image_path'], s['mask_path'])
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        assert instances.shape == (h, w) == (s['height'], s['width'])
        r = self.imgsz / max(h, w)
        nh, nw = round(h * r), round(w * r)
        top, left = (self.imgsz - nh) // 2, (self.imgsz - nw) // 2
        image = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        image[top:top + nh, left:left + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        resized = cv2.resize(instances, (nw, nh), interpolation=cv2.INTER_NEAREST)
        canvas = np.zeros((self.imgsz, self.imgsz), np.uint16)
        canvas[top:top + nh, left:left + nw] = resized
        grid = cv2.resize(canvas, (self.imgsz // 4, self.imgsz // 4), interpolation=cv2.INTER_NEAREST)
        masks, boxes = [], []
        for a in s['annotations']:
            mask = (grid == a['mask_value']).astype(np.uint8)
            if not mask.any():
                continue  # no positive pixel at the network's 1/4 mask resolution
            x0, y0, x1, y1 = a['bbox']
            boxes.append([((x0 + x1) / 2 * r + left) / self.imgsz,
                          ((y0 + y1) / 2 * r + top) / self.imgsz,
                          (x1 - x0) * r / self.imgsz, (y1 - y0) * r / self.imgsz])
            masks.append(mask)
        boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        masks = np.stack(masks) if masks else np.zeros((0, self.imgsz // 4, self.imgsz // 4), np.uint8)
        if self.augment and np.random.random() < .5:
            image = image[:, ::-1]
            masks = masks[:, :, ::-1]
            boxes[:, 0] = 1 - boxes[:, 0]
        n = len(boxes)
        return {'img': torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))),
                'cls': torch.zeros((n, 1)), 'bboxes': torch.from_numpy(boxes),
                'masks': torch.from_numpy(np.ascontiguousarray(masks)), 'batch_idx': torch.zeros(n),
                'sem_masks': torch.zeros((self.imgsz // 4, self.imgsz // 4)),
                'im_file': s['image_path'], 'ori_shape': (h, w), 'resized_shape': (self.imgsz, self.imgsz),
                'ratio_pad': ((r, r), (left, top))}

    @staticmethod
    def collate_fn(items):
        out = {'img': torch.stack([x['img'] for x in items])}
        out['sem_masks'] = torch.stack([x['sem_masks'] for x in items])
        for k in ('cls', 'bboxes', 'masks'):
            out[k] = torch.cat([x[k] for x in items])
        out['batch_idx'] = torch.cat([torch.full_like(x['batch_idx'], j) for j, x in enumerate(items)])
        for k in ('im_file', 'ori_shape', 'resized_shape', 'ratio_pad'):
            out[k] = tuple(x[k] for x in items)
        return out


class ClassroomValidator(SegmentationValidator):
    def get_dataloader(self, dataset_path, batch_size):
        dataset = ExactMaskDataset(self.data['teacher_samples'], 'val', self.args.imgsz)
        return build_dataloader(dataset, batch_size, self.args.workers, shuffle=False, rank=-1)


class ClassroomTrainer(SegmentationTrainer):
    def build_dataset(self, img_path, mode='train', batch=None):
        return ExactMaskDataset(self.data['teacher_samples'], mode, self.args.imgsz, augment=mode == 'train')

    def get_validator(self):
        return ClassroomValidator(self.test_loader, save_dir=self.save_dir,
                                  args=copy.copy(self.args), _callbacks=self.callbacks)


def data_config(samples, output):
    path = output / 'dataset'
    for split in ('train', 'val'):
        (path / split).mkdir(parents=True, exist_ok=True)
    config = {'path': str(path), 'train': 'train', 'val': 'val', 'names': {0: 'object'},
              'teacher_samples': str(samples.resolve())}
    target = output / 'data.yaml'
    target.write_text(yaml.safe_dump(config, sort_keys=False))
    return target


def smoke(samples, output):
    torch.set_num_threads(4)
    torch.manual_seed(20261207)
    dataset = ExactMaskDataset(samples, 'train')
    batch = dataset.collate_fn([dataset[0], dataset[min(1, len(dataset)-1)]])
    assert batch['img'].dtype == torch.uint8
    assert len(batch['cls']) == len(batch['masks']) == len(batch['batch_idx'])
    assert batch['masks'].shape[1:] == (160, 160)
    assert batch['bboxes'].min() >= 0 and batch['bboxes'].max() <= 1
    before = sha(BASELINE)
    model = YOLO(str(BASELINE)).model.float().cuda().train()
    model.args = get_cfg(overrides={'overlap_mask': False, 'mask_ratio': 4})
    model.criterion = None
    for p in model.parameters():
        p.requires_grad_(True)
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.cuda()
    batch['img'] = batch['img'].float() / 255
    losses, metrics = model.loss(batch)
    total = losses.sum()
    assert torch.isfinite(total)
    total.backward()
    proto_grad = sum(float(p.grad.abs().sum()) for name, p in model.named_parameters()
                     if 'proto' in name and p.grad is not None)
    assert proto_grad > 0 and np.isfinite(proto_grad), proto_grad
    assert sha(BASELINE) == before
    report = {'finite_loss': float(total.detach()), 'loss_components': {k: float(v) for k, v in metrics.items()},
              'mask_prototype_gradient_l1': proto_grad, 'images': len(batch['img']), 'instances': len(batch['cls']),
              'baseline_sha256': before, 'baseline_preserved': True, 'optimizer_step_performed': False}
    (output / 'backward-smoke.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--samples', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--integration-smoke', action='store_true', help='Test training and validation on a subset; not the full experiment')
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch', type=int, default=8)
    args = ap.parse_args()
    args.samples = args.samples.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    config = data_config(args.samples, args.output)
    if args.smoke:
        smoke(args.samples, args.output)
        return
    samples = json.loads(args.samples.read_text())['images']
    ids = [s['id'] for s in samples]
    if not args.integration_smoke:
        assert len(ids) == len(set(ids)) == 3807 and set(ids) == set(range(3807)), 'Full original manifest required'
    elif args.epochs != 1:
        raise ValueError('Integration smoke must use --epochs 1')
    hashes = {split: {s['source_sha256'] for s in samples if s['split'] == split} for split in ('train', 'val')}
    assert not (hashes['train'] & hashes['val']), 'Exact image duplicates cross the temporal split'
    base_sha = sha(BASELINE)
    common = dict(data=str(config), imgsz=640, batch=args.batch, device=0, workers=2,
                  overlap_mask=False, mask_ratio=4, plots=False, project=str(args.output), exist_ok=True)
    baseline = YOLO(str(BASELINE))
    baseline_metrics = baseline.val(validator=ClassroomValidator, name='baseline-validation', **common)
    before = {k: float(v) for k, v in baseline_metrics.results_dict.items()}
    del baseline
    torch.cuda.empty_cache()
    model = YOLO(str(BASELINE))
    model.train(trainer=ClassroomTrainer, name='student', **common, epochs=args.epochs,
                optimizer='AdamW', lr0=.0001, lrf=.1, weight_decay=.0005, warmup_epochs=1., warmup_bias_lr=.0001,
                amp=False, seed=20261207, deterministic=True, patience=args.epochs,
                mosaic=0., mixup=0., copy_paste=0., close_mosaic=0, multi_scale=0., save=True, save_period=1)
    candidate = args.output / 'student/weights/best.pt'
    after_model = YOLO(str(candidate))
    candidate_metrics = after_model.val(validator=ClassroomValidator, name='candidate-validation', **common)
    assert sha(BASELINE) == base_sha
    report = {'supervision': 'CropFormer masks + SigLIP2 names; wall/floor/ceiling excluded',
              'integration_smoke_only': args.integration_smoke,
              'evaluation': 'Agreement with automatically generated teacher labels on a temporal holdout; not human-ground-truth accuracy',
              'baseline': str(BASELINE), 'baseline_sha256': base_sha, 'candidate': str(candidate),
              'candidate_sha256': sha(candidate), 'baseline_metrics': before,
              'candidate_metrics': {k: float(v) for k, v in candidate_metrics.results_dict.items()},
              'split_counts': {s: sum(x['split'] == s for x in samples) for s in ('train', 'temporal_gap', 'val')},
              'production_model_replaced': False}
    (args.output / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
