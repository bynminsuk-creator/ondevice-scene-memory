"""Generate annotation candidates for visually identified missing objects.

Box prompts were selected by the assistant from original images, not inferred as
GT from detector scores. SAM output remains a candidate until separately reviewed.
"""
import hashlib
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as mu
from ultralytics import SAM

from evaluate import DATA, decode_gt, overlay

OUT = DATA / 'annotation-review'
PROMPTS = {
    113058: [('left_picture_frame', [18, 177, 102, 244]), ('right_picture_frame', [167, 173, 240, 238])],
    113097: [('large_picture_frame', [414, 70, 540, 253])],
    178785: [('left_actual_towel', [22, 158, 122, 355]), ('right_actual_towel', [102, 160, 186, 323])],
    270956: [('blender', [398, 204, 485, 377]), ('rear_white_kettle', [483, 240, 546, 360]),
             ('front_white_kettle', [518, 261, 600, 390])],
    211586: [('wooden_hanger', [287, 84, 389, 186])],
    297181: [('floor_lamp', [396, 149, 445, 313])],
    251315: [('right_bedside_lamp', [419, 167, 455, 229])],
}


def main():
    packet = json.loads((OUT / 'selected20.json').read_text())
    images = {i['id']: i for i in packet['images']}
    model_path = 'models/annotation-tools/sam2.1_t.pt'
    model = SAM(model_path)
    dest = OUT / 'sam_candidates'
    dest.mkdir(exist_ok=True)
    records = []
    for iid, prompts in PROMPTS.items():
        item = images[iid]
        rgb = np.asarray(Image.open(item['image_path']).convert('RGB'))
        result = model.predict(item['image_path'], bboxes=[b for _, b in prompts], device=0, verbose=False)[0]
        masks = result.masks.data.cpu().numpy().astype(bool)
        if masks.shape != (len(prompts), item['height'], item['width']):
            raise ValueError(f'Unexpected SAM mask dimensions: {masks.shape}')
        known = np.logical_or.reduce([decode_gt(a, item['height'], item['width']) for a in item['source_annotations']])
        for (label, box), mask in zip(prompts, masks):
            rid = f'{iid}-{label}'
            rle = mu.encode(np.asfortranarray(mask.astype(np.uint8)))
            rle['counts'] = rle['counts'].decode('ascii')
            Image.fromarray(mask.astype(np.uint8)*255).save(dest / f'{rid}.png')
            record = {'candidate_id': rid, 'image_id': iid, 'label_for_review': label,
                      'prompt_box_xyxy': box, 'segmentation': rle,
                      'mask_pixels': int(mask.sum()),
                      'overlap_with_existing_positive_fraction': float((known & mask).sum()/max(mask.sum(),1)),
                      'decision': 'pending_visual_review', 'source': 'assistant box prompt + SAM 2.1 tiny',
                      'training_ready': False}
            records.append(record)
            # Enlarge object context consistently; the box is a prompt, never a replacement mask.
            x1,y1,x2,y2=box
            pad=max(16,round(max(x2-x1,y2-y1)*.3))
            crop=(max(0,x1-pad),max(0,y1-pad),min(item['width'],x2+pad),min(item['height'],y2+pad))
            before=overlay(rgb,[known])
            after=overlay(rgb,[mask])
            outline=rgb.copy()
            contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(outline,contours,-1,(20,255,20),1)
            panels=[before.crop(crop),after.crop(crop),Image.fromarray(outline).crop(crop)]
            card=Image.new('RGB',(1050,390),'white')
            for column,(panel,title) in enumerate(zip(panels,['Existing COCO coverage','SAM candidate (not GT yet)','Candidate contour'])):
                scale=min(340/panel.width,340/panel.height)
                panel=panel.resize((max(1,round(panel.width*scale)),max(1,round(panel.height*scale))))
                card.paste(panel,(column*350,45))
                ImageDraw.Draw(card).text((column*350+5,25),title,fill='black')
            ImageDraw.Draw(card).text((5,5),rid,fill='black')
            card.save(dest/f'{rid}.jpg')
            print(rid,record['mask_pixels'],round(record['overlap_with_existing_positive_fraction'],3),flush=True)
    out={'annotation_model':model_path,'model_sha256':hashlib.sha256(open(model_path,'rb').read()).hexdigest(),
         'model_url':'https://github.com/ultralytics/assets/releases/download/v8.4.0/sam2.1_t.pt',
         'candidates':records,'automatically_accepted':0,'deployment_model_changed':False}
    (OUT/'sam_candidates.json').write_text(json.dumps(out,indent=2))
    for page in range(3):
        sheet=Image.new('RGB',(1050,4*390),'white')
        for row,r in enumerate(records[page*4:(page+1)*4]):
            sheet.paste(Image.open(dest/f"{r['candidate_id']}.jpg"),(0,row*390))
        sheet.save(OUT/f'sam_review_{page}.jpg')


if __name__ == '__main__':
    main()
