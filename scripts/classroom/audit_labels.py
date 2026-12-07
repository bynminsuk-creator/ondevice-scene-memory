"""Audit full label integrity and prepare a targeted visual-review sample.

Review artifacts never modify training labels, model weights, or source images.
The sample deliberately includes known failures; it cannot estimate prevalence.
"""
import collections
import datetime
import hashlib
import html
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/classroom-cropformer-siglip2'
sys.path.insert(0, '/home/aaron/ObjectSAM/pytools')
import ftl
from label_siglip2 import crop_of

FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
FRAMES = [100,400,800,1200,1600,2000,2400,2600,2846,2876,2968,3028,3089,3269,3418,3508]
SECOND_BACKGROUND = {800,1200,2876,3028,3418}
EXTRA = {800:5,1600:4,2000:3,2600:4,2846:14,2968:11,3089:1,3418:9}
BG = {'wall', 'floor', 'ceiling'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def card(rgb, mask, lab, item, number):
    canvas = Image.new('RGB', (1600, 570), '#f5f6fa')
    draw = ImageDraw.Draw(canvas);font=ImageFont.truetype(FONT,19);small=ImageFont.truetype(FONT,15)
    shade = (rgb * .40).astype(np.uint8)
    color = (255,80,80) if lab['excluded_background'] else (25,225,235)
    shade[mask] = (rgb[mask]*.65 + np.array(color)*.35).astype(np.uint8)
    contours,_ = cv2.findContours(mask.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(shade,contours,-1,color,2)
    canvas.paste(Image.fromarray(rgb),(0,42));canvas.paste(Image.fromarray(shade),(640,42))
    crop=crop_of(rgb,mask);crop.thumbnail((300,420),Image.Resampling.BICUBIC)
    canvas.paste(crop,(1280+(320-crop.width)//2,42+(480-crop.height)//2))
    action='배경 제외' if lab['excluded_background'] else '물체로 유지'
    draw.text((8,7),f"{number:02d}. 원본 {item['id']} / {item['split']}",font=font,fill='#17233d')
    draw.text((648,7),f"CropFormer mask {lab['mask_index']} · {lab['name']} · {action}",font=font,fill='#17233d')
    draw.text((1290,7),'SigLIP2 입력 조각',font=font,fill='#17233d')
    draw.text((10,528),f"선생 점수 {lab['teacher_score']:.3f} / 면적 {lab['area']:,}px / 이름 유사도 {lab['cosine_similarity']:.4f} / 2위 {lab['runner_up']} / 마진 {lab['margin']:.4f}",font=small,fill='#17233d')
    draw.text((10,548),'청록=학습용 유지, 빨강=배경 제외. 색은 원래 처리 결과이며 오류 판정이 아닙니다.',font=small,fill='#713c45')
    return canvas


def main():
    output=DATA/'label-audit-20261207-v1';output.mkdir(exist_ok=False)
    for d in ['검수그림','요약그림','원본마스크']:(output/d).mkdir()
    source=DATA/'labeled-b32-gray';manifest=json.loads((DATA/'manifest.json').read_text())
    images={x['id']:x for x in manifest['images']}
    samples=json.loads((source/'samples.json').read_text())['images'];sample_map={x['id']:x for x in samples}
    rows={};counters=collections.Counter();class_actions=collections.Counter();extra_review=[]
    for line in (source/'labels.jsonl').open():
        row=json.loads(line);iid=row['id'];assert iid not in rows;rows[iid]=row
        assert row['source_sha256']==images[iid]['sha256']
        seen=set()
        for lab in row['labels']:
            k=lab['mask_index'];assert k not in seen;seen.add(k)
            assert lab['excluded_background']==(lab['name'] in BG)
            assert lab['keep_for_training']==(lab['name'] not in BG and lab['teacher_score']>=.5)
            assert np.isfinite([lab['teacher_score'],lab['cosine_similarity'],lab['margin']]).all()
            assert lab['area']>0 and 0<=lab['bbox'][0]<lab['bbox'][2]<=640 and 0<=lab['bbox'][1]<lab['bbox'][3]<=480
            counters['named_masks']+=1
            if lab['teacher_score']>=.5:
                counters['confident_masks']+=1
                counters['removed_background']+=int(lab['excluded_background'])
                counters['kept_masks']+=int(lab['keep_for_training'])
                class_actions[(lab['name'],'exclude' if lab['excluded_background'] else 'keep')]+=1
                reasons=[]
                if lab['keep_for_training'] and lab['area']>=.15*640*480:reasons.append('large retained >=15% image; review only')
                if lab['keep_for_training'] and lab['runner_up'] in BG and lab['margin']<.01:reasons.append('background runner-up with margin <.01; review only')
                if reasons:extra_review.append({'frame':iid,'mask_index':k,'name':lab['name'],'area':lab['area'],'reasons':reasons})
    assert set(rows)==set(images)==set(sample_map)==set(range(3807))
    labels_hash=sha(source/'labels.jsonl');weights=json.loads((DATA/'training/comparison.json').read_text())
    before={k:sha(weights[k]) for k in ['baseline','candidate']}
    save(output/'검사조건.json',{'started_at':datetime.datetime.now().astimezone().isoformat(),'original_labels_sha256':labels_hash,'weights_sha256':before,'visual_frames':FRAMES,'sample_policy':'largest retained and largest excluded per frame, second background in five frames, eight targeted extra masks','case_selection_uses_known_failures':True,'review_is_not_prevalence_estimate':True,'code_sha256':sha(__file__)})
    reviewed_records={};ftl_ids=set()
    for rec in ftl.read(str(DATA/'classroom.ftl')):
        iid=rec['id'];assert iid not in ftl_ids;ftl_ids.add(iid)
        row=rows[iid];idmap=ftl.idmap(rec)
        counts=np.bincount(idmap.ravel()+1,minlength=len(rec['scores'])+1)[1:]
        assert np.array_equal(counts,rec['areas']),('teacher areas',iid)
        labs={x['mask_index']:x for x in row['labels']}
        assert set(labs)==set(np.flatnonzero(counts)),('missing labels',iid)
        kept=[];lut=np.zeros(len(rec['scores'])+1,np.uint16)
        for k,lab in labs.items():
            assert lab['area']==int(counts[k]) and abs(lab['teacher_score']-float(rec['scores'][k]))<1e-7
            if lab['keep_for_training']:
                kept.append(lab);lut[k+1]=len(kept)
        sample=sample_map[iid];annotations=sample['annotations'];assert len(kept)==len(annotations)
        for value,(lab,ann) in enumerate(zip(kept,annotations),1):
            assert ann['mask_value']==value and ann['source_name']==lab['name'] and ann['bbox']==lab['bbox'] and ann['area']==lab['area']
        stored=np.asarray(Image.open(sample['mask_path']))
        assert stored.shape==(480,640) and np.array_equal(stored,lut[idmap+1]),('filtered pixels',iid)
        assert sha(ROOT/images[iid]['source_path'])==images[iid]['sha256'],('source image',iid)
        if iid in FRAMES:reviewed_records[iid]=(rec,idmap.copy())
        counters['frames_fully_checked']+=1
        if len(ftl_ids)%500==0:print(json.dumps(dict(counters)),flush=True)
    assert ftl_ids==set(range(3807))
    assert counters['named_masks']==275488 and counters['kept_masks']==112593 and counters['removed_background']==4789
    cases=[]
    for iid in FRAMES:
        row=rows[iid];labs=row['labels']
        kept=sorted([x for x in labs if x['keep_for_training']],key=lambda x:-x['area'])
        removed=sorted([x for x in labs if x['excluded_background'] and x['teacher_score']>=.5],key=lambda x:-x['area'])
        chosen=[kept[0]]+removed[:1]
        if iid in SECOND_BACKGROUND:chosen+=removed[1:2]
        if iid in EXTRA:chosen += [next(x for x in labs if x['mask_index']==EXTRA[iid])]
        assert len({x['mask_index'] for x in chosen})==len(chosen)
        rgb=np.asarray(Image.open(ROOT/images[iid]['source_path']).convert('RGB'))
        item={**images[iid],'split':sample_map[iid]['split']}
        for lab in chosen:
            mask=reviewed_records[iid][1]==lab['mask_index'];number=len(cases)+1
            image=card(rgb,mask,lab,item,number)
            name=f'{number:02d}_{iid:05d}_m{lab["mask_index"]:03d}.jpg';image.save(output/'검수그림'/name,quality=94)
            Image.fromarray(mask.astype(np.uint8)*255).save(output/'원본마스크'/name.replace('.jpg','.png'))
            cases.append({'number':number,'frame':iid,'split':item['split'],'mask_index':lab['mask_index'],'label':lab,'image':'검수그림/'+name,'review_status':'pending visual inspection'})
    assert len(cases)==40,len(cases)
    for start in range(0,len(cases),4):
        sheet=Image.new('RGB',(1200,428*4),'white')
        for j,case in enumerate(cases[start:start+4]):
            im=Image.open(output/case['image']);im=im.resize((1200,428),Image.Resampling.LANCZOS);sheet.paste(im,(0,j*428))
        sheet.save(output/'요약그림'/f'{start//4+1:02d}.jpg',quality=95)
    for k in ['baseline','candidate']:assert sha(weights[k])==before[k]
    assert sha(source/'labels.jsonl')==labels_hash
    summary={'integrity_checks_passed':True,'counts':dict(counters),'visual_cases':40,'visual_frames':16,'case_review_status':'pending visual inspection','independent_human_ground_truth':False,'training_labels_modified':False,'models_modified':False,'extra_review_candidates':len(extra_review),'class_actions':[{'name':name,'action':action,'count':count} for (name,action),count in class_actions.most_common()]}
    save(output/'무결성검사.json',summary);save(output/'검수대상.json',cases);save(output/'추가검토후보.json',extra_review)
    cards=''.join(f'<article id="case-{x["number"]}"><h2>{x["number"]:02d} · frame {x["frame"]} / mask {x["mask_index"]}</h2><a href="{html.escape(x["image"])}" target="_blank"><img loading="lazy" src="{html.escape(x["image"])}" alt="원본, 마스크 강조, SigLIP2 입력"></a><p class="review" id="review-{x["number"]}">시각 검토 대기</p></article>' for x in cases)
    (output/'라벨검수보기.html').write_text('''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SigLIP2 라벨 검수 40개</title><style>body{max-width:1600px;margin:auto;padding:20px;background:#edf0f6;color:#17233d;font:16px/1.6 system-ui}article,header{padding:18px;background:white;margin-bottom:20px;border-radius:10px}img{width:100%;height:auto}h2{font-size:18px}.review{padding:10px;background:#fff3e6}a{color:#215abb}</style><header><h1>SigLIP2 라벨 검수 · 16장 / 40개 마스크</h1><p>원본 / 선택 CropFormer 마스크 / SigLIP2 입력 조각. 청록은 원래 유지, 빨강은 원래 배경 제외이며 오류 판정이 아닙니다.</p><p>전체 3,807장 파일 무결성을 검사했습니다. 시각 검토 표본은 알려진 실패 사례와 대조군을 의도적으로 포함하므로 전체 오류율을 추정할 수 없습니다.</p><p>이 결과는 검수 기록이며 학습 라벨과 가중치를 수정하지 않습니다. 다른 배경 이름끼리 바뀌어도 제외 처리가 맞을 수 있고, 물체끼리 이름이 달라도 1클래스 학습의 유지/제외 처리는 같을 수 있습니다.</p><p><a href="무결성검사.json">전체 파일 검사</a> · <a href="검수대상.json">마스크별 원래 라벨</a></p></header>'''+cards+'</html>')
    print(json.dumps({'output':str(output),'counts':dict(counters),'visual_cases':len(cases)},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
