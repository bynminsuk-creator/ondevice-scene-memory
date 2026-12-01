"""Apply recorded physical-object annotation decisions and score frozen weights.

Post-hoc partial-label diagnostic. Never retrains or selects model weights.
"""
import hashlib
import json

import cv2
import numpy as np
from PIL import Image,ImageDraw
from pycocotools import mask as mu
import torch
from ultralytics import YOLO

from app_detector import AppDetector
from evaluate import ROOT,decode_gt,overlay
from train_d435 import evaluate

DATA=ROOT/'data/d435-training'
ACCEPT={
    'walk1_00479-computer_case','walk1_00479-partial_chair',
    'walk1_00902-physical_keyboard','walk1_01338-left_physical_monitor','walk1_01338-desktop_speaker',
}
REJECT_REASONS={
    'walk1_00479-wire_spool':'Mask includes the supporting red box; mixed physical objects.',
    'walk1_00902-computer_case':'Mask extends into floor/background and surrounding clutter.',
    'walk1_01338-right_physical_monitor':'Holes follow displayed actors/text and boundary leaks near speaker/arm.',
    'walk1_00077-physical_monitor':'SAM excludes displayed terminal pixels; the complete physical boundary remains unverified.',
    'walk1_00139-physical_monitor':'SAM follows screen contents rather than the physical panel; do not invent a complete boundary.',
    'walk1_01568-physical_monitor':'SAM mixes display content and the neighboring screen strip; manual full-instance boundary remains uncertain.',
}


def main():
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    folder=DATA/'physical-test-audit'
    source=folder/'candidates.json'
    audit=json.loads(source.read_text())
    decisions=[]
    images={i['id']:i for i in audit['images']}
    for candidate in audit['candidates']:
        rid=candidate['id'];item=images[candidate['image_id']]
        if rid in ACCEPT:
            label=dict(candidate,status='accepted_after_assistant_visual_review',
                       reviewer='assistant, not expert-human ground truth')
            item['annotations'].append(label)
            decisions.append(dict(id=rid,decision='accept_SAM_candidate'))
        else:
            assert rid in REJECT_REASONS
            decisions.append(dict(id=rid,decision='reject',reason=REJECT_REASONS[rid]))
    labels=list(images.values())
    report=dict(images=labels,decisions=decisions,removed=audit['excluded'],
        instances=sum(len(i['annotations']) for i in labels),image_count=len(labels),
        fully_annotated=False,expert_ground_truth=False,post_hoc_annotation_audit=True,
        annotation_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        no_retraining_or_weight_selection_after_audit=True)
    (folder/'reviewed_labels.json').write_text(json.dumps(report,indent=2))
    for item in labels:
        if not item['annotations']:
            continue
        rgb=np.asarray(Image.open(ROOT/item['image_path']).convert('RGB'))
        masks=[decode_gt(a,item['height'],item['width']) for a in item['annotations']]
        panel=Image.new('RGB',(1280,510),'white')
        panel.paste(Image.fromarray(rgb),(0,30));panel.paste(overlay(rgb,masks),(640,30))
        ImageDraw.Draw(panel).text((5,8),item['id']+' physical partial labels (post-hoc audit)',fill='black')
        panel.save(folder/(item['id']+'-reviewed.jpg'))
    run=ROOT/'runs/d435/d435-partial-heads-calibrated-v2'
    selection=json.loads((run/'selection.json').read_text())
    candidate_path=ROOT/selection['candidate']
    assert hashlib.sha256(candidate_path.read_bytes()).hexdigest()==selection['candidate_sha256']
    preprocessor=AppDetector(ROOT/'models/ObjectSAM-416_640.onnx',.1,'onnx')
    base=YOLO(str(ROOT/'models/release-v1/ObjectSAM-416.pt')).model.float().cuda().eval()
    candidate=YOLO(str(candidate_path)).model.float().cuda().eval()
    a=evaluate(base,labels,preprocessor);b=evaluate(candidate,labels,preprocessor)
    (folder/'baseline.json').write_text(json.dumps(a,indent=2))
    (folder/'candidate.json').write_text(json.dumps(b,indent=2))
    result=dict(instances=report['instances'],images=len(labels),baseline=a['summary'],candidate=b['summary'],
        selected_checkpoint_sha256=selection['candidate_sha256'],post_hoc_diagnostic=True,
        independent_benchmark=False,precision_mAP_not_measured=True,adopted=False,
        note='Physical-object policy repaired after detecting screen-content errors. Frozen candidate was not retrained/reselected.')
    (folder/'comparison.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
