"""Freeze the selected D435 candidate, then evaluate and render before/after.

Recording test metrics are never used to choose weights. Pseudo-label agreement
is reported as known-object matching counts, never open-world precision or mAP.
"""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
import torch
from ultralytics import YOLO

from app_detector import AppDetector
from evaluate import decode_gt,overlay
from train_d435 import DATA,ROOT,EvaluationDetector,evaluate,image_path


def main():
    run=ROOT/'runs/d435/d435-partial-heads-calibrated-v2'
    assert (run/'training_complete.json').exists(),'Wait for all epochs and selection to finish'
    out=run/'final'
    if out.exists():
        raise FileExistsError(out)
    out.mkdir()
    selection=json.loads((run/'selection.json').read_text())
    candidate_path=ROOT/selection['candidate']
    assert hashlib.sha256(candidate_path.read_bytes()).hexdigest()==selection['candidate_sha256']
    (out/'frozen_selection.json').write_text(json.dumps(selection,indent=2))
    labels=json.loads((DATA/'annotations/partial_labels.json').read_text())
    test=[i for i in labels['images'] if i['split']=='test']
    val=[i for i in labels['images'] if i['split']=='val']
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    preprocessor=AppDetector(ROOT/'models/ObjectSAM-416_640.onnx',.1,'onnx')
    baseline=YOLO(str(ROOT/'models/release-v1/ObjectSAM-416.pt')).model.float().cuda().eval()
    candidate=YOLO(str(candidate_path)).model.float().cuda().eval()
    a=evaluate(baseline,test,preprocessor)
    b=evaluate(candidate,test,preprocessor)
    (out/'baseline_test.json').write_text(json.dumps(a,indent=2))
    (out/'candidate_test.json').write_text(json.dumps(b,indent=2))
    print('RECORDING TEST',json.dumps(dict(baseline=a['summary']['0.35'],candidate=b['summary']['0.35'])),flush=True)
    detectors=[EvaluationDetector(baseline,preprocessor),EvaluationDetector(candidate,preprocessor)]
    visual_rows=[]
    for split,items in [('val',val),('test',test)]:
        indices=np.linspace(0,len(items)-1,8).astype(int)
        for index in indices:
            item=items[index]
            rgb=np.asarray(Image.open(image_path(item)).convert('RGB'))
            gt=[decode_gt(a,item['height'],item['width']) for a in item['annotations']]
            results=[d.detect(rgb) for d in detectors]
            masks=[r['masks'][r['score']>=.35] for r in results]
            panels=[Image.fromarray(rgb),overlay(rgb,gt)]+[overlay(rgb,m) for m in masks]
            titles=['D435 RGB',f'Partial pseudo-labels: {len(gt)}',
                    f'Baseline conf .35: {len(masks[0])}',f'Candidate conf .35: {len(masks[1])}']
            canvas=Image.new('RGB',(item['width']*2,(item['height']+32)*2),'white')
            for j,(panel,title) in enumerate(zip(panels,titles)):
                x=(j%2)*item['width'];y=(j//2)*(item['height']+32)
                canvas.paste(panel,(x,y+32));ImageDraw.Draw(canvas).text((x+5,y+8),title,fill='black')
            canvas.save(out/f"{split}-{item['id']}.jpg")
            visual_rows.append(dict(split=split,id=item['id'],baseline_masks=len(masks[0]),candidate_masks=len(masks[1])))
    val_base=json.loads((run/'baseline_val.json').read_text())
    val_candidate=json.loads((run/f"val-{selection['selected_epoch']:02d}.json").read_text())
    generic_base=json.loads((run/'baseline_generic_dev.json').read_text())
    generic_candidate=json.loads((run/f"generic-{selection['selected_epoch']:02d}.json").read_text())
    report=dict(selection=selection,
        val=dict(baseline=val_base['summary'],candidate=val_candidate['summary']),
        test=dict(baseline=a['summary'],candidate=b['summary']),
        generic_dev=dict(baseline=generic_base['summary'],candidate=generic_candidate['summary']),
        visual_samples=visual_rows,adopted=False,baseline_preserved=True,
        label_type='Partial YOLO26s/SAM pseudo-labels; model-assisted agreement, not expert ground truth.',
        limitations=['40 recording test images but only 36 confident COCO-category pseudo-masks.',
                     'Unlabelled objects/structures cannot establish precision, F1 or mAP.',
                     'Class/scene bias and same-room overlap remain possible.'])
    (out/'comparison.json').write_text(json.dumps(report,indent=2))
    print('FINAL COMPARISON SAVED',str(out),flush=True)


if __name__=='__main__':
    main()
