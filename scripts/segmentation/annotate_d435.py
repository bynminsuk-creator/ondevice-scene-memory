"""Generate conservative COCO-teacher/SAM pseudo-labels on frozen D435 splits.

These are model-assisted, incomplete object labels, not expert GT. Unknown
pixels are explicit. Confidence/shape gates do not certify annotation accuracy.
"""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as mu
import torch
from ultralytics import YOLO,SAM

from evaluate import decode_gt, overlay, mask_ious

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data/d435-training'


def main():
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    manifest_bytes=(DATA/'manifest.json').read_bytes()
    manifest=json.loads(manifest_bytes)
    out=DATA/'annotations'
    out.mkdir(exist_ok=True)
    per_image=out/'per_image'
    per_image.mkdir(exist_ok=True)
    yolo_path=ROOT/'models/release-v1/yolo26s-seg.pt'
    sam_path=ROOT/'models/annotation-tools/sam2.1_t.pt'
    detector=YOLO(str(yolo_path))
    sam=SAM(str(sam_path))
    records=[]
    started=time.perf_counter()
    for item in manifest['images']:
        dest=per_image/f"{item['id']}.json"
        if dest.exists():
            records.append(json.loads(dest.read_text()))
            continue
        path=ROOT/item['image_path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
        pred=detector.predict(str(path),imgsz=640,rect=False,conf=.55,iou=.7,max_det=40,
                              device=0,retina_masks=True,verbose=False,nms=True)[0]
        anns=[]
        rejected=[]
        if pred.masks is not None:
            boxes=pred.boxes.xyxy.cpu().numpy()
            yolo_masks=pred.masks.data.cpu().numpy().astype(bool)
            result=sam.predict(str(path),bboxes=boxes.tolist(),device=0,verbose=False)[0]
            if result.masks is None or len(result.masks)!=len(boxes):
                raise ValueError('SAM prompt count mismatch')
            masks=result.masks.data.cpu().numpy().astype(bool)
            sam_scores=result.boxes.conf.cpu().numpy()
            for k,(ym,sm) in enumerate(zip(yolo_masks,masks)):
                iou=float(np.logical_and(ym,sm).sum()/max(np.logical_or(ym,sm).sum(),1))
                ratio=float(sm.sum()/max(ym.sum(),1))
                score=float(pred.boxes.conf[k])
                class_id=int(pred.boxes.cls[k])
                reason=[]
                if iou<.60:
                    reason.append('teacher_sam_disagreement')
                if sam_scores[k]<.88:
                    reason.append('low_sam_quality')
                if not .5<=ratio<=2.:
                    reason.append('area_disagreement')
                if sm.sum()<64:
                    reason.append('too_few_pixels')
                if reason:
                    rejected.append(dict(detector_index=k,category=pred.names[class_id],reasons=reason))
                    continue
                rle=mu.encode(np.asfortranarray(sm.astype(np.uint8)))
                rle['counts']=rle['counts'].decode('ascii')
                anns.append(dict(id=f"{item['id']}_{k:02d}",category_id=1,category_name='object',
                    source_category=pred.names[class_id],bbox=mu.toBbox({**rle,'counts':rle['counts'].encode()}).tolist(),
                    segmentation=rle,area=int(sm.sum()),detector_confidence=score,
                    sam_quality=float(sam_scores[k]),teacher_sam_iou=iou,
                    provenance='COCO YOLO26s box + SAM 2.1 tiny mask; gated pseudo-label',
                    review_status='pending_overview_review'))
        record={**item,'annotations':anns,'rejected_candidates':rejected,
            'exhaustive_object_annotation':False,'training_ready_for_stock_yolo':False,
            'unknown_policy':'Every pixel outside accepted object masks is unknown, not hard background.',
            'background_supervised_pixels':0}
        dest.write_text(json.dumps(record))
        records.append(record)
        print(len(records),item['id'],item['split'],'pseudo_instances',len(anns),'rejected',len(rejected),flush=True)
    report=dict(manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        teacher_models={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [yolo_path,sam_path]},
        gates=dict(detector_confidence=.55,sam_quality=.88,teacher_sam_iou=.60,min_pixels=64),
        summary={s:dict(images=sum(i['split']==s for i in records),
                          instances=sum(len(i['annotations']) for i in records if i['split']==s))
                 for s in ['train','val','test']},
        elapsed_seconds=time.perf_counter()-started,images=records,
        limitations=['Pseudo-label agreement is not independent ground-truth accuracy.',
                     'COCO teacher omits out-of-vocabulary objects; these remain unknown.',
                     'Automated gates do not establish complete or expert-reviewed annotations.'])
    (out/'partial_labels.json').write_text(json.dumps(report,indent=2))
    # Review training and validation overlays. Test overlays stay separate for final annotation/evaluation.
    for split in ['train','val','test']:
        items=[i for i in records if i['split']==split]
        for page in range((len(items)+7)//8):
            sheet=Image.new('RGB',(1280,4*260),'white')
            for row,item in enumerate(items[page*8:(page+1)*8]):
                rgb=np.asarray(Image.open(ROOT/item['image_path']).convert('RGB'))
                masks=[decode_gt(a,item['height'],item['width']) for a in item['annotations']]
                shown=overlay(rgb,masks)
                original=Image.fromarray(rgb)
                original.thumbnail((320,240));shown.thumbnail((320,240))
                x=(row%2)*640;y=(row//2)*260
                sheet.paste(original,(x,y+20));sheet.paste(shown,(x+320,y+20))
                ImageDraw.Draw(sheet).text((x+3,y+3),item['id']+f" masks={len(masks)}",fill='black')
            sheet.save(out/f'{split}_{page:02d}.jpg')
    print(json.dumps(report['summary']),flush=True)


if __name__=='__main__':
    main()
