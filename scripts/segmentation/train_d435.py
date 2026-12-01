"""GPU D435 pilot: partial-label detection/masks, teacher retention and replay.

Assigned confirmed/pseudo-positive anchors get object supervision. Optional
assignment negatives are confined to known instance pixels, never unknown
regions. Frozen-baseline soft targets preserve unknown objects. Masks use known
pixels. Scores on teacher-assisted evaluation labels measure agreement, not mAP.
"""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.utils.tal import make_anchors,dist2bbox,TaskAlignedAssigner
from ultralytics.utils.metrics import bbox_iou

from app_detector import AppDetector
from evaluate import ROOT,DATA as OLD_DATA,decode_gt,mask_ious,matched_count
from train_partial import grid_mask,partial_instance_loss

DATA=ROOT/'data/d435-training'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def image_path(item):
    path=Path(item['image_path'])
    return path if path.is_absolute() else ROOT/path


def prepare_sample(item,preprocessor):
    rgb=np.asarray(Image.open(image_path(item)).convert('RGB'))
    tensor,geometry=preprocessor.preprocess(rgb)
    masks=np.stack([grid_mask(decode_gt(a,item['height'],item['width']),geometry)
                    for a in item['annotations']]) if item['annotations'] else np.zeros((0,160,160),bool)
    if item.get('ignore_mask'):
        known=grid_mask(np.asarray(Image.open(item['ignore_mask']))==0,geometry)
        masks &= known
    masks=masks.astype(np.float32)
    boxes=[]
    for ann in item['annotations']:
        x,y,w,h=ann['bbox']
        r,px,py=geometry
        boxes.append([x*r+px,y*r+py,(x+w)*r+px,(y+h)*r+py])
    return dict(id=item['id'],image=torch.from_numpy(tensor[0]),
                masks=torch.from_numpy(masks),boxes=torch.tensor(boxes,dtype=torch.float32).reshape(-1,4))


def remove_near_duplicates(items):
    """Prune only training frames; keep frozen validation/test membership intact."""
    kept=[];features=[];removed=[]
    for item in items:
        with Image.open(image_path(item)) as image:
            small=np.asarray(image.convert('L').resize((32,24)),dtype=np.float32)
            dh=np.asarray(image.convert('L').resize((9,8)))
            dh=dh[:,1:]>dh[:,:-1]
        duplicate=None
        for prior,(pgray,phash) in zip(kept,features):
            if np.count_nonzero(dh!=phash)<=2 and np.abs(small-pgray).mean()<4.:
                duplicate=prior['id'];break
        if duplicate is None:
            kept.append(item);features.append((small,dh))
        else:
            removed.append(dict(id=item['id'],near_duplicate_of=duplicate))
    return kept,removed


class PartialCriterion:
    def __init__(self,device,known_region_negatives=False,retention_weight=2.):
        self.device=device
        self.known_region_negatives=known_region_negatives
        self.retention_weight=retention_weight
        self.assigners={k:TaskAlignedAssigner(topk=k,num_classes=1,alpha=.5,beta=6.) for k in [10,1]}
        yy,xx=torch.meshgrid(torch.arange(160,device=device),torch.arange(160,device=device),indexing='ij')
        self.xx,self.yy=xx,yy

    def branch(self,pred,teacher,batch,topk):
        scores=pred['scores'].permute(0,2,1)
        raw_boxes=pred['boxes'].permute(0,2,1)
        anchors,strides=make_anchors(pred['feats'],[8,16,32],.5)
        boxes=dist2bbox(raw_boxes,anchors,xywh=False)*strides
        bs=len(batch)
        n=max(len(s['boxes']) for s in batch)
        gt=torch.zeros(bs,n,4,device=self.device)
        present=torch.zeros(bs,n,1,device=self.device,dtype=torch.bool)
        for j,sample in enumerate(batch):
            count=len(sample['boxes'])
            gt[j,:count]=sample['boxes'].to(self.device)
            present[j,:count]=True
        labels=torch.zeros(bs,n,1,device=self.device)
        _,target_boxes,target_scores,fg,gt_idx=self.assigners[topk](
            scores.detach().sigmoid(),boxes.detach(),anchors*strides,labels,gt,present)
        weights=target_scores.sum(-1)[fg]
        if fg.any():
            denom=weights.sum().clamp_min(1.)
            supervised_anchors=fg.clone()
            if self.known_region_negatives:
                xy=((anchors*strides)/4).long().clamp(0,159)
                for j,sample in enumerate(batch):
                    known=sample['masks'].to(self.device).any(0)
                    supervised_anchors[j] |= known[xy[:,1],xy[:,0]]
            cls=F.binary_cross_entropy_with_logits(scores[supervised_anchors],target_scores[supervised_anchors],reduction='sum')/denom
            iou=bbox_iou(boxes[fg],target_boxes[fg],xywh=False,CIoU=True).squeeze(-1)
            box=((1-iou)*weights).sum()/denom
        else:
            cls=scores.sum()*0
            box=boxes.sum()*0
        proto=pred['proto']
        if isinstance(proto,tuple):
            proto=proto[0]
        coef=pred['mask_coefficient'].permute(0,2,1)
        mask_losses=[]
        for j,sample in enumerate(batch):
            masks=sample['masks'].to(self.device)
            known=masks.any(0)
            # At most two anchors per object avoid over-weighting large objects.
            for gi in range(len(masks)):
                choices=torch.where(fg[j] & (gt_idx[j]==gi))[0]
                if not len(choices):
                    continue
                ranked=target_scores[j,choices,0].argsort(descending=True)
                choices=choices[ranked[:2]]
                b=gt[j,gi]/4
                region=(self.xx>=b[0]) & (self.xx<b[2]) & (self.yy>=b[1]) & (self.yy<b[3])
                valid=known & region
                if (valid & (masks[gi]>0)).sum()<4:
                    continue
                logits=(coef[j,choices] @ proto[j].flatten(1)).reshape(-1,160,160)
                mask_losses += [partial_instance_loss(logit,masks[gi],valid) for logit in logits]
        mask=torch.stack(mask_losses).mean() if mask_losses else proto.sum()*0
        # Soft consistency on unassigned anchors; no hard-background target is invented.
        baseline_scores=teacher['scores'].permute(0,2,1).detach()
        p=baseline_scores.sigmoid()
        kl=(F.binary_cross_entropy_with_logits(scores,p,reduction='none')-
            F.binary_cross_entropy_with_logits(baseline_scores,p,reduction='none')).squeeze(-1)
        unknown=~fg
        retention_weights=(.02+(p.squeeze(-1)>=.1).float())*unknown
        score_retention=(kl*retention_weights).sum()/retention_weights.sum().clamp_min(1.)
        keep=(p.squeeze(-1)>=.1) & unknown
        baseline_boxes=dist2bbox(teacher['boxes'].permute(0,2,1),anchors,xywh=False)*strides
        box_retention=(F.smooth_l1_loss(boxes[keep]/640,baseline_boxes[keep].detach()/640)
                       if keep.any() else boxes.sum()*0)
        baseline_proto=teacher['proto']
        if isinstance(baseline_proto,tuple):
            baseline_proto=baseline_proto[0]
        proto_retention=F.mse_loss(proto,baseline_proto.detach())/baseline_proto.detach().square().mean().clamp_min(.1)
        teacher_coef=teacher['mask_coefficient'].permute(0,2,1).detach()
        coef_retention=(F.mse_loss(coef[keep],teacher_coef[keep])/teacher_coef[keep].square().mean().clamp_min(.1)
                        if keep.any() else coef.sum()*0)
        retention=score_retention+box_retention+proto_retention+coef_retention
        loss=7.5*box+.5*cls+mask+self.retention_weight*retention
        metrics=torch.stack([box,cls,mask,retention]).detach()
        return loss,metrics,int(fg.sum().detach())

    def __call__(self,pred,teacher,batch):
        a,ma,na=self.branch(pred['one2many'],teacher['one2many'],batch,10)
        b,mb,nb=self.branch(pred['one2one'],teacher['one2one'],batch,1)
        return .5*a+.5*b,(ma+mb)*.5,na+nb


class EvaluationDetector(AppDetector):
    def __init__(self,model,preprocessor):
        self.__dict__.update(preprocessor.__dict__)
        self.backend='torch'
        self.model=copy.deepcopy(model).float().eval()
        self.model.model[-1].end2end=True
        self.model.fuse(verbose=False)
        self.model.model[-1].export=True
        self.model.model[-1].format='onnx'


def evaluate(model,items,preprocessor,old=False):
    detector=EvaluationDetector(model,preprocessor)
    rows=[]
    for item in items:
        path=(OLD_DATA/'images'/item['file_name']) if old else image_path(item)
        rgb=np.asarray(Image.open(path).convert('RGB'))
        result=detector.detect(rgb)
        anns=[a for a in item['annotations'] if not a.get('iscrowd',False)]
        gt=[decode_gt(a,item['height'],item['width']) for a in anns]
        ious=mask_ious(result['masks'],gt)
        thresholds={}
        for t in [.1,.25,.35,.5]:
            chosen=result['score']>=t
            iou=ious[chosen]
            best=iou.max(0) if len(iou) else np.zeros(len(gt))
            small=np.array([a['area']<32**2 for a in anns],dtype=bool)
            thresholds[str(t)]=dict(gt=len(gt),predictions=int(chosen.sum()),matched50=matched_count(iou,.5),
                matched75=matched_count(iou,.75),small_gt=int(small.sum()),small_best_found50=int(((best>=.5)&small).sum()))
        rows.append(dict(id=item['id'],thresholds=thresholds))
    summary={str(t):{k:sum(r['thresholds'][str(t)][k] for r in rows)
                   for k in rows[0]['thresholds'][str(t)]} for t in [.1,.25,.35,.5]}
    del detector
    gc.collect()
    return dict(summary=summary,frames=rows)


def save_checkpoint(model,source,path,epoch):
    ckpt=torch.load(source,map_location='cpu',weights_only=False)
    saved=copy.deepcopy(model).cpu().float().eval()
    saved.model[-1].end2end=True
    ckpt.update(model=saved,ema=None,optimizer=None,epoch=epoch)
    torch.save(ckpt,path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',default='d435-partial-heads-v1')
    parser.add_argument('--epochs',type=int,default=8)
    parser.add_argument('--batch',type=int,default=4)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--known-region-negatives',action='store_true')
    parser.add_argument('--retention-weight',type=float,default=2.)
    parser.add_argument('--prediction-guard',type=float,default=0.,help='0 disables; otherwise max mask-count ratio to baseline on val and generic dev')
    parser.add_argument('--skip-test',action='store_true')
    args=parser.parse_args()
    if Path(args.name).name!=args.name or args.name in {'.','..'}:
        parser.error('name must be a single directory name')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for this D435 pilot')
    torch.set_num_threads(4)
    torch.manual_seed(20261201)
    np.random.seed(20261201)
    rng=np.random.default_rng(20261201)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    out=ROOT/'runs/d435'/args.name
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    shutil_source=out/'training_source.py'
    shutil_source.write_bytes(Path(__file__).read_bytes())
    source=ROOT/'models/release-v1/ObjectSAM-416.pt'
    source_hash=sha(source)
    packet_path=DATA/'annotations/partial_labels.json'
    packet=json.loads(packet_path.read_text())
    d435_train=[i for i in packet['images'] if i['split']=='train' and i['annotations']]
    d435_train,near_duplicates=remove_near_duplicates(d435_train)
    val=[i for i in packet['images'] if i['split']=='val']
    test=[i for i in packet['images'] if i['split']=='test']
    if not d435_train or not val or not test:
        raise ValueError('Need nonempty recording splits')
    previous=json.loads((ROOT/'runs/segmentation-round2/partial-mask-retention-v1/experiment.json').read_text())
    old_labels=json.loads((OLD_DATA/'annotation-review/reviewed/partial_labels.json').read_text())
    replay=[i for i in old_labels['images'] if i['id'] in previous['train_ids']]
    old_eval=json.loads((OLD_DATA/'manifest.json').read_text())
    old_dev=[i for i in old_eval['images'] if i['split']=='dev']
    preprocessor=AppDetector(ROOT/'models/ObjectSAM-416_640.onnx',.1,'onnx')
    samples=[prepare_sample(i,preprocessor) for i in d435_train]
    replay_samples=[prepare_sample(i,preprocessor) for i in replay]
    model=YOLO(str(source)).model.float().cuda().eval()
    model.model[-1].training=True
    teacher=copy.deepcopy(model)
    for p in teacher.parameters():
        p.requires_grad_(False)
    train_names=[]
    neck=[];head=[]
    for name,p in model.named_parameters():
        index=int(name.split('.')[1])
        active=index>=11 and '.semseg.' not in name
        p.requires_grad_(active)
        if active:
            train_names.append(name)
            (head if index==23 else neck).append(p)
    optimizer=torch.optim.AdamW([dict(params=neck,lr=1e-5),dict(params=head,lr=3e-5)],weight_decay=1e-4)
    criterion=PartialCriterion('cuda',args.known_region_negatives,args.retention_weight)
    before={n:t.detach().cpu().clone() for n,t in model.state_dict().items()}
    parameters=dict(seed=20261201,epochs=args.epochs,batch=args.batch,device=torch.cuda.get_device_name(0),
        input_size=640,precision='FP32',neck_lr=1e-5,head_lr=3e-5,frozen_backbone=True,
        batchnorm_running_statistics_frozen=True,negative_hard_label_on_unknown=False,
        known_instance_assignment_negatives=args.known_region_negatives,retention_weight=args.retention_weight,
        max_prediction_count_ratio=args.prediction_guard,
        train_ids=[i['id'] for i in d435_train],val_ids=[i['id'] for i in val],test_ids=[i['id'] for i in test],
        excluded_near_duplicate_train_frames=near_duplicates,
        excluded_train_frames_without_positive_labels=[i['id'] for i in packet['images'] if i['split']=='train' and not i['annotations']],
        replay_source_ids=[i['id'] for i in replay],replay_fraction=.25,
        labels_sha256=sha(packet_path),source_sha256=source_hash,
        training_source_sha256=sha(shutil_source),test_used_for_selection=False,
        selection='Max val matched50+matched75 at conf .35, with COCO dev matched50>=49 and matched75>=36.',
        evaluation_label_type='partial model-assisted labels; teacher agreement, not independent mAP',
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    (out/'parameters.json').write_text(json.dumps(parameters,indent=2))
    if args.smoke:
        batch=samples[:args.batch]
        images=torch.stack([s['image'] for s in batch]).cuda()
        with torch.no_grad():
            reference=teacher(images)
        pred=model(images)
        loss,parts,assigned=criterion(pred,reference,batch)
        loss.backward()
        assert torch.isfinite(loss) and assigned>0
        for fragment in ['one2one_cv2','one2one_cv3','one2one_cv4','proto.cv3','model.16']:
            grads=[p.grad for n,p in model.named_parameters() if fragment in n and p.requires_grad]
            assert any(g is not None and torch.isfinite(g).all() and g.abs().sum()>0 for g in grads),fragment
        for n,p in model.named_parameters():
            if int(n.split('.')[1])<11:
                assert p.grad is None
        model.zero_grad(set_to_none=True)
        blank=[dict(s,boxes=torch.zeros(0,4),masks=torch.zeros(0,160,160)) for s in batch]
        unlabelled_pred=model(images)
        for branch in unlabelled_pred.values():
            branch['scores'].retain_grad()
        no_label_loss,_,no_label_assigned=criterion(unlabelled_pred,reference,blank)
        no_label_loss.backward()
        assert abs(float(no_label_loss.detach()))<1e-6 and no_label_assigned==0
        for branch in unlabelled_pred.values():
            assert branch['scores'].grad.abs().max()<1e-6
        report=dict(loss=float(loss.detach()),parts=parts.cpu().tolist(),assigned=assigned,
                    gradients_checked=True,unlabelled_image_not_hard_background=True,
                    unlabelled_loss_at_teacher=float(no_label_loss.detach()),
                    peak_vram_bytes=torch.cuda.max_memory_allocated(),weights_updated=False)
        (out/'smoke.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
        return
    baseline_val=evaluate(teacher,val,preprocessor)
    baseline_generic=evaluate(teacher,old_dev,preprocessor,old=True)
    (out/'baseline_val.json').write_text(json.dumps(baseline_val,indent=2))
    (out/'baseline_generic_dev.json').write_text(json.dumps(baseline_generic,indent=2))
    base=baseline_val['summary']['0.35']
    base_generic=baseline_generic['summary']['0.35']
    best_score=base['matched50']+base['matched75']
    best_epoch=None
    history=[]
    started=time.perf_counter()
    for epoch in range(args.epochs):
        epoch_samples=samples+[replay_samples[j] for j in rng.integers(0,len(replay_samples),len(samples)//3)]
        order=rng.permutation(len(epoch_samples))
        losses=[];counts=0
        for offset in range(0,len(order),args.batch):
            batch=[epoch_samples[j] for j in order[offset:offset+args.batch]]
            images=torch.stack([s['image'] for s in batch]).cuda()
            with torch.no_grad():
                reference=teacher(images)
            optimizer.zero_grad(set_to_none=True)
            pred=model(images)
            loss,parts,assigned=criterion(pred,reference,batch)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite D435 loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(neck+head,1.)
            optimizer.step()
            losses.append([float(loss.detach())]+parts.cpu().tolist())
            counts+=assigned
        current_val=evaluate(model,val,preprocessor)
        generic=evaluate(model,old_dev,preprocessor,old=True)
        v=current_val['summary']['0.35'];g=generic['summary']['0.35']
        score=v['matched50']+v['matched75']
        eligible=g['matched50']>=49 and g['matched75']>=36
        if args.prediction_guard:
            eligible &= (v['predictions']<=base['predictions']*args.prediction_guard and
                         g['predictions']<=base_generic['predictions']*args.prediction_guard)
        checkpoint=out/f'epoch-{epoch+1:02d}.pt'
        save_checkpoint(model,source,checkpoint,epoch)
        (out/f'val-{epoch+1:02d}.json').write_text(json.dumps(current_val,indent=2))
        (out/f'generic-{epoch+1:02d}.json').write_text(json.dumps(generic,indent=2))
        if eligible and score>best_score:
            best_score=score;best_epoch=epoch+1
        row=dict(epoch=epoch+1,mean_losses=np.mean(losses,axis=0).tolist(),assigned_anchors=counts,
                 val=v,generic_dev=g,eligible=eligible,best_epoch=best_epoch,
                 elapsed_seconds=time.perf_counter()-started,peak_vram_bytes=torch.cuda.max_memory_allocated())
        history.append(row)
        (out/'history.json').write_text(json.dumps(history,indent=2))
        print(json.dumps(row),flush=True)
    changed=[n for n,t in model.state_dict().items() if not torch.equal(t.detach().cpu(),before[n])]
    assert changed and all(n in train_names for n in changed)
    assert sha(source)==source_hash
    # Freeze final candidate before running the recording test split once.
    candidate_epoch=best_epoch if best_epoch is not None else len(history)
    selected=out/f'epoch-{candidate_epoch:02d}.pt'
    selection=dict(candidate=str(selected.relative_to(ROOT)),candidate_sha256=sha(selected),
        selected_epoch=candidate_epoch,qualified_on_val=best_epoch is not None,
        selected_before_test=True,test_used_for_selection=False,deployed=False)
    (out/'selection.json').write_text(json.dumps(selection,indent=2))
    if args.skip_test:
        (out/'training_complete.json').write_text(json.dumps(dict(parameters=parameters,selection=selection,
            changed_tensors=changed,frozen_backbone_and_bn_preserved=True,baseline_weights_preserved=True,
            elapsed_seconds=time.perf_counter()-started,peak_vram_bytes=torch.cuda.max_memory_allocated(),
            test_evaluated=False),indent=2))
        print('TRAINING COMPLETED; TEST RESERVED',str(out),flush=True)
        return
    baseline_test=evaluate(teacher,test,preprocessor)
    candidate=YOLO(str(selected)).model.float().cuda().eval()
    candidate_test=evaluate(candidate,test,preprocessor)
    (out/'baseline_test.json').write_text(json.dumps(baseline_test,indent=2))
    (out/'candidate_test.json').write_text(json.dumps(candidate_test,indent=2))
    report=dict(parameters=parameters,selection=selection,history=history,changed_tensors=changed,
        frozen_backbone_and_bn_preserved=True,baseline_weights_preserved=True,
        baseline_test=baseline_test['summary'],candidate_test=candidate_test['summary'],
        elapsed_seconds=time.perf_counter()-started,peak_vram_bytes=torch.cuda.max_memory_allocated(),
        adopted=False,reason='Pilot candidate; partial pseudo-label metrics do not establish open-world accuracy.',
        limitations=['Only two sessions, possibly the same room.',
                     'COCO teacher labels bias the evaluation toward COCO categories.',
                     'No exhaustive object/background GT; no precision/F1/mAP claim.',
                     'Board INT8 accuracy, latency and power not evaluated.'])
    (out/'experiment.json').write_text(json.dumps(report,indent=2))
    print('COMPLETED',str(out),flush=True)


if __name__=='__main__':
    main()
