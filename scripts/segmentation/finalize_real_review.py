"""Apply recorded assistant visual-review decisions to a partial-label packet.

This is not a claim of complete or expert-human ground truth. Unknown pixels are
explicit, source annotations are preserved, and stock YOLO training is blocked.
"""
from collections import Counter
import hashlib
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as mu

from evaluate import DATA, decode_gt, overlay

OUT = DATA / 'annotation-review'
NOTES = {
    82122: 'Retain visible chairs/table/appliances. Cabinet doors, room door and hanging towel remain unlabelled/unknown; do not treat them as background.',
    169262: 'Source table polygon visibly extends above the tabletop into wall/flowers. Conservatively trim that spill; retain chair and vase. Placemat/flower instance policy still requires review.',
    190914: 'Retain people, furniture, TV and small source objects. Wall art, coffee table, TV stand and fireplace boundaries need separate review; unknown is not background.',
    371654: 'Dense kitchen annotations are incomplete for pans, shelves and cabinetry. Do not accept model wall/floor fragments or split every disconnected visible piece into a new object.',
    113097: 'Retain source objects. Add one independently prompted large frame; many smaller frames and ornaments remain unknown.',
    111289: 'Retain person/furniture/electronics and visible book instances. Fan, frames and curtains remain unknown. Do not split a person into clothing masks.',
    178785: 'Retain sink and cups. Add two directly visible towels. Reflected objects in the mirror must not be counted as additional physical instances.',
    493843: 'Retain clock/cups/bottle source labels. Cabinet doors, iron and ironing-board boundaries remain review targets, not background.',
    211586: 'Compact furnished seating interior; exact location is uncertain, not asserted to be a bedroom. Retain source seat/bag labels. Reject hanger proposal because it includes the dark backing panel.',
    113058: 'Retain couch/person/laptop/book/TV source masks. Add two distinct whole picture frames, not their printed contents. Curtains and coffee-table/ottoman boundaries remain unknown.',
    146963: 'Retain person, laptop, couch and small source objects. Coat rack/curtains are unlabelled. Do not label laptop hands or clothing as separate copies.',
    99522: 'Dense indoor furniture with occlusion. Retain source masks. Chandelier, lamps and mirrors require additional review; do not accept every light-coloured model fragment.',
    297181: 'Retain couch/TV/chairs/books. Defer floor-lamp candidate because luminous boundary and overlap with source masks need closer review.',
    492627: 'Retain source chairs, bottles and plant. Cabinets, hanging pans, wall maps and light fixtures remain unknown.',
    387685: 'Retain chairs/table/umbrella/case labels. Tiered wooden furniture could be a platform/steps; do not assert a storage-chest label. Sign frames are unlabelled.',
    383787: 'Retain sofas, vase/bottle and source book. Windows, wall art and central ottoman/table require instance-policy review.',
    309003: 'Retain person, laptop, source books and small desk objects. Table, shelving and headphones remain unknown; headset/person overlap is not automatically resolved.',
    251315: 'Retain bed and source books. Reject small bedside-lamp candidate because it combines the shade with a decorative figurine and omits the stand. Wardrobes and nightstand remain unknown.',
    270956: 'Retain person/fridge/bottle source masks. Add blender and two separate white kettles. Remove candidate pixels overlapping the known person; do not label cabinets as objects automatically.',
    461110: 'Retain child, cat and bed. Bedding/pillow is not split into new instances without a consistent object policy; floor, wall and clipped fragments stay unknown.',
}
ACCEPT = {
    '113058-left_picture_frame', '113058-right_picture_frame', '113097-large_picture_frame',
    '178785-left_actual_towel', '178785-right_actual_towel',
    '270956-blender', '270956-rear_white_kettle', '270956-front_white_kettle',
}
DEFER = {'297181-floor_lamp'}


def encode(mask):
    rle = mu.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle['counts'] = rle['counts'].decode('ascii')
    return rle


def main():
    source = json.loads((OUT / 'selected20.json').read_text())
    proposals = json.loads((OUT / 'sam_candidates.json').read_text())
    output = OUT / 'reviewed'
    output.mkdir(exist_ok=True)
    (output / 'masks').mkdir(exist_ok=True)
    (output / 'panels').mkdir(exist_ok=True)
    reviewed = []
    decisions = []
    annotation_count = corrected_count = added_count = 0
    new_id = 1000000000
    for item in source['images']:
        iid = item['id']
        rgb = np.asarray(Image.open(item['image_path']).convert('RGB'))
        old_masks = [decode_gt(a, item['height'], item['width']) for a in item['source_annotations']]
        originals = dict(zip([a['id'] for a in item['source_annotations']], old_masks))
        original_union = np.logical_or.reduce(old_masks)
        new_masks, labels = [], []
        removed = np.zeros(original_union.shape, bool)
        for ann, mask in zip(item['source_annotations'], old_masks):
            label = {**ann, 'reviewer': 'assistant_visual_review',
                     'decision': 'retain_official_source_after_scene_review'}
            if iid == 169262 and ann['id'] == 118080:
                # Conservative visible-table ROI, recorded in original pixel coordinates.
                roi_polygon = [[0,345],[110,327],[250,337],[400,357],[497,370],[497,639],[0,639]]
                roi = np.zeros(mask.shape, np.uint8)
                cv2.fillPoly(roi, [np.array(roi_polygon, np.int32)], 1)
                mask = mask & roi.astype(bool) & ~originals[1153556] & ~originals[103826]
                removed = originals[118080] & ~mask
                label.update(decision='conservative_spill_trim_after_assistant_visual_review',
                             original_segmentation=ann['segmentation'],
                             correction_roi_polygon=roi_polygon,
                             rationale='Remove obvious above-table wall/flower spill and known vase/chair overlap. Removed pixels are unknown, never new background GT.',
                             removed_pixels=int(removed.sum()))
                corrected_count += 1
            rle = encode(mask)
            label.update(segmentation=rle, category_id=1, category_name='object',
                         source_category_name=ann['category_name'],
                         area=int(mask.sum()), bbox=mu.toBbox({**rle,'counts':rle['counts'].encode()}).tolist())
            new_masks.append(mask)
            labels.append(label)
        accepted_union = np.logical_or.reduce(new_masks)
        for candidate in [a for a in proposals['candidates'] if a['image_id'] == iid]:
            rid = candidate['candidate_id']
            if rid in ACCEPT:
                mask = decode_gt(candidate, item['height'], item['width'])
                # Preserve established visible source instances at their shared boundary.
                overlap = mask & accepted_union
                mask = mask & ~accepted_union
                if not mask.any():
                    raise ValueError(f'Candidate fully overlaps existing labels: {rid}')
                rle = encode(mask)
                labels.append({'id':new_id,'image_id':iid,'category_id':1,'category_name':'object',
                               'source_category_name':candidate['label_for_review'],
                               'segmentation':rle,'area':int(mask.sum()),
                               'bbox':mu.toBbox({**rle,'counts':rle['counts'].encode()}).tolist(),
                               'iscrowd':0,'decision':'accepted_after_assistant_visual_review',
                               'reviewer':'assistant_visual_review_not_expert_human',
                               'candidate_id':rid,'source':'SAM candidate with visually selected box',
                               'clipped_overlap_with_existing_labels_pixels':int(overlap.sum())})
                new_id += 1
                new_masks.append(mask)
                accepted_union |= mask
                added_count += 1
                decision='accept_after_assistant_visual_review'
                reason='Visible whole object, distinct from existing COCO instances; proposed contour checked against original crop.'
            elif rid in DEFER:
                decision='defer'
                reason='Illuminated boundary and overlap with existing source labels need further review.'
            else:
                decision='reject'
                reason=('Includes dark backing panel/background around hanger.' if 'hanger' in rid
                        else 'Includes decorative figurine and shade but omits lamp stand: mixed/incomplete object.')
            decisions.append({'candidate_id':rid,'decision':decision,'rationale':reason})
        # Crowd/void and every unannotated pixel are ignored. No background labels are invented.
        crowd=np.zeros(accepted_union.shape,bool)
        for a in item['annotations']:
            if a['iscrowd']:
                crowd |= decode_gt(a,item['height'],item['width'])
        unknown = ~accepted_union | crowd
        known = accepted_union & ~crowd
        Image.fromarray(unknown.astype(np.uint8)*255).save(output/'masks'/f'{iid:012d}_ignore.png')
        Image.fromarray(known.astype(np.uint8)*255).save(output/'masks'/f'{iid:012d}_known_positive.png')
        if (known & unknown).any() or not (known | unknown).all():
            raise AssertionError('Invalid supervision partition')
        annotation_count += len(labels)
        reviewed.append({'id':iid,'file_name':item['file_name'],'image_path':item['image_path'],
                         'width':item['width'],'height':item['height'],
                         'scene_review_note':NOTES[iid],
                         'source_image_sha256':item['source_image_sha256'],
                         'annotations':labels,'ignore_mask':str(output/'masks'/f'{iid:012d}_ignore.png'),
                         'known_positive_pixels':int(known.sum()),'unknown_pixels':int(unknown.sum()),
                         'background_supervised_pixels':0,'exhaustive_object_annotation':False,
                         'training_ready_for_stock_yolo':False})
        before=overlay(rgb,old_masks)
        after=overlay(rgb,new_masks)
        supervision=rgb.astype(np.float32)*.3
        supervision[known]=rgb[known]*.5+np.array([0,127,0])
        supervision=np.clip(supervision,0,255).astype(np.uint8)
        if removed.any():
            # Orange: removed source pixels that are NOT supervised by a different accepted instance.
            supervision[removed & unknown]=[255,140,0]
        w,h=item['width'],item['height']
        panel=Image.new('RGB',(w*3,h+32),'white')
        for col,(image,title) in enumerate(zip([before,after,Image.fromarray(supervision)],
                        ['Before: source COCO masks','After: retained/corrected/added masks','Green=known object; dark=UNKNOWN; orange=trimmed'])):
            panel.paste(image,(col*w,32));ImageDraw.Draw(panel).text((col*w+4,8),title,fill='black')
        panel.thumbnail((1800,1000))
        panel.save(output/'panels'/f'{iid:012d}.jpg')
    counts=Counter(d['decision']for d in decisions)
    summary={'images':len(reviewed),'source_masks':sum(len(i['source_annotations'])for i in source['images']),
             'retained_unchanged':sum(len(i['source_annotations'])for i in source['images'])-corrected_count,
             'corrected_source_masks':corrected_count,'added_masks_after_assistant_review':added_count,
             'final_positive_masks':annotation_count,'proposal_decisions':dict(counts),
             'evaluation_image_overlap':source['evaluation_overlap'],
             'reviewer':'assistant; no expert-human review claimed',
             'stock_yolo_training_ready':False,
             'reason_not_ready':'Partial labels: unknown pixels require an ignore-aware loss or exhaustive annotation. Do not feed these images to standard full-image YOLO training.',
             'expert_human_review_completed':False,'background_pixels_supervised':0,
             'original_sources_modified':False,'deployment_model_modified':False}
    packet={'summary':summary,'images':reviewed,'candidate_decisions':decisions,
            'source_packet_sha256':hashlib.sha256((OUT/'selected20.json').read_bytes()).hexdigest(),
            'sam_candidates_sha256':hashlib.sha256((OUT/'sam_candidates.json').read_bytes()).hexdigest()}
    (output/'partial_labels.json').write_text(json.dumps(packet,indent=2))
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    for page in range(5):
        sheet=Image.new('RGB',(1800,4*430),'white')
        for row,item in enumerate(reviewed[page*4:(page+1)*4]):
            image=Image.open(output/'panels'/f"{item['id']:012d}.jpg");image.thumbnail((1800,400))
            sheet.paste(image,(0,row*430+24));ImageDraw.Draw(sheet).text((8,row*430+4),str(item['id']),fill='black')
        sheet.save(output/f'comparison_{page}.jpg')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
