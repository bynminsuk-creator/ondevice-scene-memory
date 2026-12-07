"""CropFormer FTL masks -> SigLIP2 names -> exclude wall/floor/ceiling.

No substitute detector or manually drawn background is used. Every positive-area
teacher mask receives a name. The original teacher confidence gate is recorded
separately from the three-name background filter.
"""
import argparse
import collections
import hashlib
import gc
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
from transformers import AutoModel, AutoProcessor

ROOT=Path('/home/aaron/ondevice-scene-memory')
TEACHER=Path('/home/aaron/ObjectSAM')
sys.path.insert(0,str(TEACHER/'pytools'))
import ftl


def crop_of(rgb,mask):
    # Same square, gray-outside-mask crop as ObjectSAM pytools/structure_review.py.
    yy,xx=np.nonzero(mask);size=int(max(yy.max()+1-yy.min(),xx.max()+1-xx.min()))
    cy,cx=(int(yy.min()+yy.max()+1)//2,int(xx.min()+xx.max()+1)//2)
    ya,xa=cy-size//2,cx-size//2;h,w=mask.shape
    sy,sx=slice(max(ya,0),min(ya+size,h)),slice(max(xa,0),min(xa+size,w))
    result=np.full((size,size,3),128,np.uint8);part=rgb[sy,sx].copy();part[~mask[sy,sx]]=128
    result[sy.start-ya:sy.stop-ya,sx.start-xa:sx.stop-xa]=part
    return Image.fromarray(result)


def context_crop(rgb,mask):
    # ObjectSAM siglip_b32_judge.py: keep 10% context and pool by patch coverage.
    yy,xx=np.nonzero(mask);size=int(max(yy.max()+1-yy.min(),xx.max()+1-xx.min())*1.1)+2
    cy,cx=int(yy.min()+yy.max()+1)//2,int(xx.min()+xx.max()+1)//2
    ya,xa=cy-size//2,cx-size//2;h,w=mask.shape
    sy,sx=slice(max(ya,0),min(ya+size,h)),slice(max(xa,0),min(xa+size,w))
    dy,dx=slice(sy.start-ya,sy.stop-ya),slice(sx.start-xa,sx.stop-xa)
    image=np.zeros((size,size,3),np.uint8);weights=np.zeros((size,size),np.float32)
    image[dy,dx]=rgb[sy,sx];weights[dy,dx]=mask[sy,sx]
    interpolation=cv2.INTER_AREA if size>256 else cv2.INTER_LINEAR
    image=cv2.resize(image,(256,256),interpolation=interpolation)
    weights=cv2.resize(weights,(256,256),interpolation=interpolation)
    weights=weights.reshape(8,32,8,32).mean((1,3)).reshape(64)
    return Image.fromarray(image),weights


def mask_pool(head,hidden,coverage):
    probe=head.probe.repeat(hidden.shape[0],1,1)
    bias=coverage.clamp_min(1e-6).log().to(hidden.dtype)
    bias=bias[:,None,:].repeat_interleave(head.attention.num_heads,dim=0)
    pooled=head.attention(probe,hidden,hidden,attn_mask=bias)[0]
    return (pooled+head.mlp(head.layernorm(pooled)))[:,0]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ftl',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--batch',type=int,default=16)
    ap.add_argument('--preview',type=int,default=12)
    ap.add_argument('--model',type=Path,default=TEACHER/'weights/siglip2-base-patch32-256')
    ap.add_argument('--vocabulary',type=Path,default=ROOT/'vocab/indoor.txt')
    ap.add_argument('--articles',action='store_true')
    ap.add_argument('--crop-mode',choices=['gray','context-maskpool'],default='context-maskpool')
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    output=args.output/'labels.jsonl'
    if output.exists():raise FileExistsError(output)
    torch.set_num_threads(4)
    source=ROOT/'data/classroom-cropformer-siglip2/manifest.json'
    manifest=json.loads(source.read_text());images={i['id']:i for i in manifest['images']}
    vocabulary=[]
    for line in args.vocabulary.read_text().splitlines():
        line=line.strip()
        if not line or line.startswith('#'):continue
        name,sep,aliases=line.partition(':')
        descriptions=[s.strip() for s in aliases.split(';')] if sep else [name]
        if args.articles:
            descriptions=[s if s.startswith(('a ','an ','the ')) else ('an ' if s[0].lower() in 'aeiou' else 'a ')+s for s in descriptions]
        vocabulary.append(dict(name=name.strip(),prompts=[f'This is a photo of {s}.' for s in descriptions]))
    names=[v['name'] for v in vocabulary];assert {'wall','floor','ceiling'}<=set(names)
    model_path=args.model
    model_metadata=json.loads((model_path/'download_verified.json').read_text())
    processor=AutoProcessor.from_pretrained(model_path,local_files_only=True,use_fast=False)
    model=AutoModel.from_pretrained(model_path,dtype=torch.float16,local_files_only=True).eval().cuda()
    if args.crop_mode=='context-maskpool':
        assert model.config.vision_config.image_size==256 and model.config.vision_config.patch_size==32,'Mask pooling currently implements B/32 256 only; use gray mode for other models.'
    prompts=[p for v in vocabulary for p in v['prompts']]
    text=processor(text=prompts,padding='max_length',max_length=64,return_tensors='pt').to('cuda')
    with torch.inference_mode():
        raw=torch.nn.functional.normalize(model.get_text_features(**text).float(),dim=-1)
        start=0;features=[]
        for v in vocabulary:
            features.append(torch.nn.functional.normalize(raw[start:start+len(v['prompts'])].mean(0),dim=0));start+=len(v['prompts'])
        text_features=torch.stack(features)
    # Only the vision tower is needed after embedding the fixed vocabulary.
    # Release the large text tower before image inference on an 8 GiB GPU.
    del model.text_model
    del raw,text
    gc.collect();torch.cuda.empty_cache()
    (args.output/'vocabulary.json').write_text(json.dumps(vocabulary,indent=2)+'\n')
    stats=collections.Counter();class_counts=collections.Counter();started=time.perf_counter()
    ftl_sha=hashlib.sha256(args.ftl.read_bytes()).hexdigest()
    available_ids=sorted(r['id'] for r in ftl.read(str(args.ftl)))
    preview_ids={available_ids[i] for i in np.linspace(0,len(available_ids)-1,min(args.preview,len(available_ids)),dtype=int)}
    equivalence_error=None
    mask_folder=args.output/'object_masks';mask_folder.mkdir(exist_ok=True)
    samples=[]
    with output.open('w') as writer, (args.output/'review-queue.jsonl').open('w') as review_writer:
        for index,rec in enumerate(ftl.read(str(args.ftl))):
            item=images[rec['id']];rgb=np.asarray(Image.open(ROOT/item['source_path']).convert('RGB'))
            idmap=ftl.idmap(rec);assert idmap.shape==(item['height'],item['width'])
            mask_indices=[k for k in range(len(rec['scores'])) if rec['areas'][k]>0]
            masks=[idmap==k for k in mask_indices]
            if args.crop_mode=='context-maskpool' and masks:
                pairs=[context_crop(rgb,m) for m in masks];crops=[p[0] for p in pairs];coverage=np.stack([p[1] for p in pairs])
            else:crops=[crop_of(rgb,m) for m in masks]
            pred=[]
            for offset in range(0,len(crops),args.batch):
                data=processor(images=crops[offset:offset+args.batch],return_tensors='pt',input_data_format='channels_last').to('cuda')
                with torch.inference_mode():
                    if args.crop_mode=='context-maskpool':
                        vision=model.vision_model(pixel_values=data['pixel_values'].half())
                        weights=torch.from_numpy(coverage[offset:offset+args.batch]).to('cuda')
                        feat=mask_pool(model.vision_model.head,vision.last_hidden_state,weights)
                        if index==0 and offset==0:
                            unmasked=mask_pool(model.vision_model.head,vision.last_hidden_state,torch.ones_like(weights))
                            equivalence_error=float((unmasked-vision.pooler_output).abs().max())
                            torch.testing.assert_close(unmasked,vision.pooler_output,rtol=1e-2,atol=1e-2)
                    else:feat=model.get_image_features(pixel_values=data['pixel_values'].half())
                    feat=torch.nn.functional.normalize(feat.float(),dim=-1)
                    scores=(feat@text_features.T).cpu().numpy()
                pred.extend(scores)
            labels=[]
            for k,mask,similarities in zip(mask_indices,masks,pred):
                order=np.argsort(similarities)[::-1];name=names[int(order[0])]
                background=name in {'wall','floor','ceiling'};score=float(rec['scores'][k]);keep=(not background and score>=.5)
                yy,xx=np.nonzero(mask)
                labels.append(dict(mask_index=k,name=name,cosine_similarity=float(similarities[order[0]]),
                    runner_up=names[int(order[1])],margin=float(similarities[order[0]]-similarities[order[1]]),
                    teacher_score=score,area=int(mask.sum()),bbox=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)],
                    excluded_background=background,keep_for_training=keep))
                stats['masks_named']+=1;stats['background_named']+=int(background);stats['kept']+=int(keep)
                stats['teacher_confident']+=int(score>=.5);stats['confident_background']+=int(background and score>=.5)
                class_counts[name]+=1
            row=dict(id=rec['id'],source_path=item['source_path'],source_sha256=item['sha256'],labels=labels)
            review=[]
            for lab in labels:
                if lab['teacher_score']<.5:continue
                reasons=[]
                if lab['excluded_background'] and lab['margin']<.01:
                    reasons.append('low-margin background name: verify that an object is not removed')
                if lab['keep_for_training'] and lab['area']>item['height']*item['width']*.3:
                    reasons.append('large retained mask: verify that a wall/floor/ceiling is not retained')
                if reasons:review.append(dict(mask_index=lab['mask_index'],name=lab['name'],reasons=reasons))
            if review:
                review_writer.write(json.dumps(dict(id=rec['id'],review=review))+'\n');review_writer.flush()
                stats['frames_flagged_for_review']+=1;stats['masks_flagged_for_review']+=len(review)
            writer.write(json.dumps(row)+'\n');writer.flush();stats['frames']+=1
            filtered=np.zeros(idmap.shape,np.uint16);annotations=[]
            for lab in labels:
                if not lab['keep_for_training']:continue
                value=len(annotations)+1;filtered[idmap==lab['mask_index']]=value
                annotations.append(dict(mask_value=value,bbox=lab['bbox'],area=lab['area'],source_name=lab['name']))
            mask_path=mask_folder/f"{rec['id']:08d}.png";Image.fromarray(filtered).save(mask_path)
            split='train' if rec['id']<int(.7*3807) else ('val' if rec['id']>=int(.82*3807) else 'temporal_gap')
            samples.append(dict(id=rec['id'],image_path=str(ROOT/item['source_path']),source_sha256=item['sha256'],
                                mask_path=str(mask_path),width=item['width'],height=item['height'],split=split,annotations=annotations))
            if item['id'] in preview_ids:
                views=[rgb.copy(),rgb.copy()];rng=np.random.default_rng(9)
                for mask,lab in zip(masks,labels):
                    if lab['teacher_score']<.5:continue
                    color=rng.integers(50,240,3)
                    views[0][mask]=(views[0][mask]*.5+color*.5).astype(np.uint8)
                    if lab['keep_for_training']:views[1][mask]=(views[1][mask]*.5+color*.5).astype(np.uint8)
                canvas=Image.new('RGB',(1920,512),'white')
                panels=[rgb,*views];titles=[f"RGB {item['id']}",f"CropFormer masks >= .5: {sum(l['teacher_score']>=.5 for l in labels)}",f"After SigLIP2 wall/floor/ceiling removal: {sum(l['keep_for_training'] for l in labels)}"]
                for j,(panel,title) in enumerate(zip(panels,titles)):
                    canvas.paste(Image.fromarray(panel),(640*j,32));ImageDraw.Draw(canvas).text((640*j+5,8),title,fill='black')
                draw=ImageDraw.Draw(canvas)
                for lab in labels:
                    if not lab['excluded_background'] or lab['teacher_score']<.5:continue
                    x0,y0,x1,y1=lab['bbox'];draw.text((640+(x0+x1)//2,32+(y0+y1)//2),lab['name'],fill='red',stroke_width=1,stroke_fill='white')
                canvas.save(args.output/f"preview-{item['id']:05d}.jpg")
            report=dict(counts=dict(stats),class_counts=dict(class_counts),elapsed_seconds=time.perf_counter()-started,
                teacher='CropFormer HorNet-L, original C++ FP16 lowmem inference',siglip=model_metadata['repo'],
                siglip_revision=model_metadata['revision'],
                background_names=['wall','floor','ceiling'],teacher_confidence_threshold=.5,
                crop_mode=args.crop_mode,unmasked_pool_equivalence_max_abs_error=equivalence_error if args.crop_mode=='context-maskpool' else None,
                input_ftl=str(args.ftl),input_ftl_sha256=ftl_sha,
                manual_background_annotations_used=False,substitute_detector_used=False,
                review_flags_change_labels=False,
                student_training_started=False)
            (args.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
            print(json.dumps(dict(frame=rec['id'],named=len(labels),kept=sum(l['keep_for_training'] for l in labels),total_frames=stats['frames'])),flush=True)
    print(json.dumps(report),flush=True)
    (args.output/'samples.json').write_text(json.dumps(dict(images=samples,supervision='CropFormer masks filtered by SigLIP2 names',background_names=['wall','floor','ceiling'],temporal_split=[.7,.82],exhaustive_human_ground_truth=False),indent=2)+'\n')


if __name__=='__main__':main()
