"""CPU mask-head pilot with partial labels and frozen-teacher retention.

Only confirmed instance pixels are supervised: target-positive pixels and pixels
belonging exclusively to a different confirmed instance. Unknown/crowd/padding
pixels never become background GT. Frozen detection boxes/scores mean this pilot
cannot recover objects missing from the baseline's candidates.
"""
import argparse
import copy
import hashlib
import json
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

from app_detector import AppDetector
from evaluate import DATA, ROOT, decode_gt, mask_ious


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grid_mask(mask, geometry):
    # Rust letterbox uses nearest-pixel sampling at (destination+.5)/r.
    h,w = mask.shape
    r,px,py = geometry
    nw,nh = int(np.floor(np.float32(w)*r+.5)),int(np.floor(np.float32(h)*r+.5))
    xx = np.minimum(((np.arange(nw,dtype=np.float32)+.5)/r).astype(int),w-1)
    yy = np.minimum(((np.arange(nh,dtype=np.float32)+.5)/r).astype(int),h-1)
    padded = np.zeros((640,640),np.uint8)
    px,py = int(px),int(py)
    padded[py:py+nh,px:px+nw] = mask[yy[:,None],xx[None,:]]
    return cv2.resize(padded,(160,160),interpolation=cv2.INTER_NEAREST).astype(bool)


def partial_instance_loss(logits, target, valid):
    """Unknown pixels cannot affect the hard-label loss or its gradients."""
    pixel_loss=F.binary_cross_entropy_with_logits(logits,target,reduction='none')
    pos=valid & (target>0)
    neg=valid & (target==0)
    if not pos.any():
        raise ValueError('Need a confirmed positive region')
    terms=[pixel_loss[pos].mean()]
    if neg.any():
        terms.append(pixel_loss[neg].mean())
    return torch.stack(terms).mean()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='partial-mask-retention-v1')
    parser.add_argument('--epochs', type=int, default=3)
    args=parser.parse_args()
    if not args.name or '/' in args.name or args.name in {'.','..'} or args.epochs<1:
        parser.error('Invalid name or epochs')
    out=ROOT/'runs/segmentation-round2'/args.name
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    torch.set_num_threads(4)
    torch.manual_seed(20261201)
    rng=np.random.default_rng(20261201)
    source=ROOT/'models/release-v1/ObjectSAM-416.pt'
    source_hash=digest(source)
    label_path=DATA/'annotation-review/reviewed/partial_labels.json'
    packet=json.loads(label_path.read_text())
    evaluation=json.loads((DATA/'manifest.json').read_text())
    assert not ({i['id'] for i in packet['images']} & {i['id'] for i in evaluation['images']})
    ordered=sorted(packet['images'],key=lambda i:i['id'])
    permutation=rng.permutation(len(ordered))
    holdout=[ordered[j] for j in permutation[:4]]
    train=[ordered[j] for j in permutation[4:]]
    # The bridge supplies only input preprocessing; inference below uses Torch CPU.
    preprocessor=AppDetector(ROOT/'models/ObjectSAM-416_640.onnx',.1,'onnx')
    teacher=YOLO(str(source)).model.float().eval()
    head=teacher.model[-1]
    head.end2end=True
    head.export=True
    head.format='onnx'
    student=copy.deepcopy(teacher)
    selected={'model.23.proto.cv3.conv.weight','model.23.proto.cv3.bn.weight','model.23.proto.cv3.bn.bias'}
    for j in range(3):
        selected |= {f'model.23.one2one_cv4.{j}.2.weight',f'model.23.one2one_cv4.{j}.2.bias'}
    actual=set()
    for n,p in student.named_parameters():
        p.requires_grad_(n in selected)
        if p.requires_grad:
            actual.add(n)
    assert actual==selected
    for p in teacher.parameters():
        p.requires_grad_(False)
    # Eval mode is deliberate: preserve every BN running statistic during adaptation.
    cached=[]
    for item in train:
        rgb=np.asarray(Image.open(item['image_path']).convert('RGB'))
        tensor,geometry=preprocessor.preprocess(rgb)
        x=torch.from_numpy(tensor)
        ignore=np.asarray(Image.open(item['ignore_mask']))>0
        known=grid_mask(~ignore,geometry)
        masks=np.stack([grid_mask(decode_gt(a,item['height'],item['width']),geometry) & known
                        for a in item['annotations']])
        with torch.no_grad():
            det,proto=teacher(x)
            logits=det[0,:,6:] @ proto[0].flatten(1)
            logits=logits.reshape(-1,160,160)
            boxes=det[0,:,:4].numpy()/4
            yy,xx=np.mgrid[:160,:160]
            regions=(xx[None]>=boxes[:,0,None,None]) & (xx[None]<boxes[:,2,None,None]) & \
                    (yy[None]>=boxes[:,1,None,None]) & (yy[None]<boxes[:,3,None,None])
            candidates=(logits.numpy()>0) & regions
        iou=mask_ious(candidates,masks)
        eligible=(det[0,:,4].numpy()>=.1)[:,None] & (iou>=.25)
        rows,cols=linear_sum_assignment(-(eligible*(min(iou.shape)+1)+iou))
        pairs=[(int(a),int(b)) for a,b in zip(rows,cols) if eligible[a,b]]
        if not pairs:
            continue
        union=masks.any(0)
        targets=[]
        for a,b in pairs:
            valid=known & union & regions[a]
            # Overlapping official instances are ambiguous for mutual-exclusion negatives.
            # Target overlap stays positive; other confirmed visible instances are negative.
            if (valid & masks[b]).sum()<4:
                continue
            targets.append((a,torch.from_numpy(masks[b].astype(np.float32)),torch.from_numpy(valid)))
        if targets:
            cached.append(dict(id=item['id'],x=x,teacher_det=det.detach(),teacher_proto=proto.detach(),
                               targets=targets))
    if not cached:
        raise ValueError('No eligible mask supervision')
    optimizer=torch.optim.Adam([p for p in student.parameters() if p.requires_grad],lr=1e-4)
    before={n:t.detach().clone() for n,t in student.state_dict().items()}
    history=[]
    started=time.perf_counter()
    for epoch in range(args.epochs):
        losses=[]
        for j in rng.permutation(len(cached)):
            sample=cached[j]
            optimizer.zero_grad(set_to_none=True)
            det,proto=student(sample['x'])
            # Detection scores and boxes must stay identical: only mask parameters train.
            torch.testing.assert_close(det[...,:6],sample['teacher_det'][...,:6],rtol=0,atol=0)
            logits=(det[0,:,6:] @ proto[0].flatten(1)).reshape(-1,160,160)
            supervised=[]
            for a,target,valid in sample['targets']:
                supervised.append(partial_instance_loss(logits[a],target,valid))
            supervised=torch.stack(supervised).mean()
            # Unknown regions carry teacher-consistency only, never hard background labels.
            retention=F.mse_loss(proto,sample['teacher_proto'])+F.mse_loss(det[...,6:],sample['teacher_det'][...,6:])
            loss=supervised+10*retention
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad],1.)
            optimizer.step()
            losses.append([float(loss.detach()),float(supervised.detach()),float(retention.detach())])
        history.append(dict(epoch=epoch+1,losses_mean=np.mean(losses,axis=0).tolist()))
        print(json.dumps(history[-1]),flush=True)
    changed=[n for n,t in student.state_dict().items() if not torch.equal(t,before[n])]
    assert set(changed)<=selected and changed
    assert digest(source)==source_hash
    checkpoint=torch.load(source,map_location='cpu',weights_only=False)
    # Keep FP32 for the CPU/ONNX comparison; avoid half-rounding the untouched weights.
    checkpoint.update(model=copy.deepcopy(student).float(),ema=None,optimizer=None,epoch=args.epochs-1)
    torch.save(checkpoint,out/'last.pt')
    torch.onnx.export(student,(cached[0]['x'],),str(out/'last.onnx'),dynamo=False,opset_version=18,
                      input_names=['images'],output_names=['output0','output1'])
    candidate=AppDetector(out/'last.onnx',.1,'onnx')
    with torch.no_grad():
        expected=student(cached[0]['x'])
    actual=candidate.infer(cached[0]['x'].numpy())
    for a,b in zip(expected,actual):
        np.testing.assert_allclose(a.numpy(),b,rtol=2e-3,atol=2e-3)
    from evaluate import matched_count
    holdout_result={}
    for tag,detector in [('baseline',preprocessor),('candidate',candidate)]:
        gt_count=matched50=matched75=0
        for item in holdout:
            rgb=np.asarray(Image.open(item['image_path']).convert('RGB'))
            result=detector.detect(rgb)
            preds=result['masks'][result['score']>=.35]
            masks=[decode_gt(a,item['height'],item['width']) for a in item['annotations']]
            iou=mask_ious(preds,masks)
            gt_count+=len(masks)
            matched50+=matched_count(iou,.5)
            matched75+=matched_count(iou,.75)
        holdout_result[tag]=dict(gt=gt_count,matched50=matched50,matched75=matched75)
    report=dict(baseline_sha256=source_hash,labels_sha256=digest(label_path),seed=20261201,
        device='cpu',threads=4,epochs=args.epochs,lr=1e-4,retention_weight=10,
        train_ids=[i['id'] for i in train],holdout_ids=[i['id'] for i in holdout],
        images_with_eligible_matches=len(cached),matched_supervised_instances=sum(len(s['targets']) for s in cached),
        trained_parameters=sorted(selected),trained_parameter_count=sum(p.numel() for p in student.parameters() if p.requires_grad),
        changed_tensors=changed,all_other_tensors_and_bn_unchanged=True,source_unchanged=True,
        hard_background_from_unknown=False,onnx_torch_parity_passed=True,history=history,
        elapsed_seconds=time.perf_counter()-started,holdout_known_object_recall_counts=holdout_result,
        checkpoint=str((out/'last.pt').relative_to(ROOT)),onnx=str((out/'last.onnx').relative_to(ROOT)),
        deployed=False,test_used=False,
        limitations=['Mask-only pilot: frozen boxes/scores cannot recover missing detections.',
                     'Only teacher candidates with mask IoU>=0.25 and score>=0.1 are supervised.',
                     'Partial known-object evaluation cannot measure open-world precision or structure leakage.',
                     'Teacher retention may preserve baseline errors; 16 scenes and 3 epochs do not establish convergence.'])
    (out/'experiment.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ['history','trained_parameters','changed_tensors']},indent=2))


if __name__=='__main__':
    main()
