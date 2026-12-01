"""Post-selection audit of physical-object test labels, with fixed SAM prompts.

Screen actors and a mixed desk-clutter mask are not physical instances. New
prompts describe visible physical objects in original RGB. This is a post-hoc
annotation audit of frozen weights, not a new independent test or expert GT.
"""
import hashlib
import json

import numpy as np
from PIL import Image,ImageDraw
from pycocotools import mask as mu
from ultralytics import SAM

from evaluate import ROOT,decode_gt,overlay

DATA=ROOT/'data/d435-training'
PROMPTS={
    'walk1_00077':[('physical_monitor',[145,0,640,285])],
    'walk1_00139':[('physical_monitor',[140,0,640,285])],
    'walk1_00479':[('computer_case',[309,0,617,451]),('wire_spool',[174,140,321,279]),('partial_chair',[0,90,161,401])],
    'walk1_00902':[('physical_keyboard',[35,205,259,480]),('computer_case',[210,0,640,480])],
    'walk1_01338':[('left_physical_monitor',[0,0,246,295]),('right_physical_monitor',[231,0,640,334]),
                   ('desktop_speaker',[148,285,398,480])],
    'walk1_01568':[('physical_monitor',[140,0,640,280])],
}


def main():
    source=DATA/'annotations/partial_labels.json'
    packet=json.loads(source.read_text())
    selection=ROOT/'runs/d435/d435-partial-heads-calibrated-v2/selection.json'
    assert selection.exists()
    out=DATA/'physical-test-audit'
    out.mkdir(exist_ok=True)
    sam=SAM(str(ROOT/'models/annotation-tools/sam2.1_t.pt'))
    images=[];removed=[];candidates=[]
    for item in packet['images']:
        if item['split']!='test':
            continue
        kept=[]
        for a in item['annotations']:
            reason=None
            if a['source_category']=='person':
                reason='Person is displayed inside a physical monitor, not a person present in the room.'
            elif a['id'] in ['walk1_01338_05','walk1_01359_05']:
                reason='Mixed desk clutter/wrapping/speaker region, not one complete physical keyboard.'
            if reason:
                removed.append(dict(id=a['id'],image_id=item['id'],reason=reason))
            else:
                kept.append(a)
        if item['id'] in PROMPTS:
            rgb=np.asarray(Image.open(ROOT/item['image_path']).convert('RGB'))
            prompts=PROMPTS[item['id']]
            result=sam.predict(str(ROOT/item['image_path']),bboxes=[p[1] for p in prompts],device=0,verbose=False)[0]
            masks=result.masks.data.cpu().numpy().astype(bool)
            assert len(masks)==len(prompts)
            for (name,box),mask in zip(prompts,masks):
                rid=item['id']+'-'+name
                rle=mu.encode(np.asfortranarray(mask.astype(np.uint8)));rle['counts']=rle['counts'].decode()
                candidate=dict(id=rid,image_id=item['id'],category_id=1,source_category=name,
                    bbox=mu.toBbox({**rle,'counts':rle['counts'].encode()}).tolist(),segmentation=rle,
                    area=int(mask.sum()),prompt_box_xyxy=box,source='Assistant original-RGB box + SAM 2.1 tiny',
                    status='pending_visual_mask_review')
                candidates.append(candidate)
                canvas=Image.new('RGB',(1280,510),'white')
                canvas.paste(Image.fromarray(rgb),(0,30));canvas.paste(overlay(rgb,[mask]),(640,30))
                ImageDraw.Draw(canvas).text((5,8),rid+' (candidate, not expert GT)',fill='black')
                canvas.save(out/(rid+'.jpg'))
        images.append(dict(item,annotations=kept))
    report=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        frozen_selection_sha256=hashlib.sha256(selection.read_bytes()).hexdigest(),
        post_selection_annotation_audit=True,weights_retrained_after_audit=False,
        original_test_pseudo_instances=36,excluded=removed,retained_instances=sum(len(i['annotations']) for i in images),
        images=images,candidates=candidates,expert_ground_truth=False)
    (out/'candidates.json').write_text(json.dumps(report,indent=2))
    print('Removed',len(removed),'retained',report['retained_instances'],'new candidates',len(candidates),flush=True)


if __name__=='__main__':
    main()
