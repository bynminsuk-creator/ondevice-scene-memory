"""Freeze a reviewed keep/exclude diagnostic and compare SigLIP2 label policies.

Only audited training-frame masks calibrate policy selection. Gap/val masks are
scored after selection. These are AI-reviewed teacher masks, not human mAP GT.
"""
import collections
import gc
import hashlib
import json
from pathlib import Path
import sys
import datetime

import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoModel, AutoProcessor

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data/classroom-cropformer-siglip2'
WEIGHTS=Path('/home/aaron/ObjectSAM/weights')
sys.path.insert(0,'/home/aaron/ObjectSAM/pytools')
import ftl
from label_siglip2 import crop_of,mask_pool

STRUCT={
 'wall':['a wall','a painted wall','a brick wall','a tiled wall','a wooden wall'],
 'ceiling':['a ceiling','a ceiling with lights'],
 'floor':['a floor','a wooden floor','a tiled floor','a carpeted floor','the ground','a road','grass','sand','snow','a sidewalk']}
OBJECT=['an object','a picture frame','a painting','a poster','a light switch','a power outlet','a window','a door',
 'a bag','a rug','a mirror','a shelf','a sign','a clock','a lamp','a piece of furniture','a person',
 'a plant','a box','a towel','a curtain','a cabinet','a building','a tree','a car','a table',
 'a computer monitor','a computer keyboard','an office chair','a desk']
THRESHOLDS=[.2,.5,.8]


def save(p,value):p.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def context_crop(rgb,mask,size,patch):
 yy,xx=np.nonzero(mask);s=int(max(yy.max()+1-yy.min(),xx.max()+1-xx.min())*1.1)+2
 cy,cx=int(yy.min()+yy.max()+1)//2,int(xx.min()+xx.max()+1)//2
 ya,xa=cy-s//2,cx-s//2;h,w=mask.shape
 sy,sx=slice(max(ya,0),min(ya+s,h)),slice(max(xa,0),min(xa+s,w))
 dy,dx=slice(sy.start-ya,sy.stop-ya),slice(sx.start-xa,sx.stop-xa)
 image=np.zeros((s,s,3),np.uint8);weights=np.zeros((s,s),np.float32)
 image[dy,dx]=rgb[sy,sx];weights[dy,dx]=mask[sy,sx]
 mode=cv2.INTER_AREA if s>size else cv2.INTER_LINEAR
 image=cv2.resize(image,(size,size),interpolation=mode);weights=cv2.resize(weights,(size,size),interpolation=mode)
 g=size//patch;weights=weights.reshape(g,patch,g,patch).mean((1,3)).reshape(-1)
 return Image.fromarray(image),weights


def decision_metrics(cases,pred):
 y=np.array([c['proposed_action']=='exclude' for c in cases]);pred=np.asarray(pred,bool)
 bg_correct=int((pred & y).sum());obj_correct=int((~pred & ~y).sum())
 return {'n':len(cases),'correct':int((pred==y).sum()),'background_total':int(y.sum()),'background_excluded':bg_correct,
         'objects_total':int((~y).sum()),'objects_kept':obj_correct,
         'balanced_accuracy':float((bg_correct/max(int(y.sum()),1)+obj_correct/max(int((~y).sum()),1))/2)}


def probabilities(model_path,images,masks,texts,modes=('gray','context-maskpool')):
 processor=AutoProcessor.from_pretrained(model_path,local_files_only=True,use_fast=False)
 model=AutoModel.from_pretrained(model_path,dtype=torch.float16,local_files_only=True).eval().cuda()
 tf=[]
 with torch.inference_mode():
  for offset in range(0,len(texts),16):
   t=processor(text=texts[offset:offset+16],padding='max_length',max_length=64,return_tensors='pt').to('cuda')
   tf.append(torch.nn.functional.normalize(model.get_text_features(**t).float(),dim=-1))
 text_features=torch.cat(tf);scale=float(model.logit_scale.exp());del model.text_model;del t
 gc.collect();torch.cuda.empty_cache()
 out={};size=model.config.vision_config.image_size;patch=model.config.vision_config.patch_size
 for mode in modes:
  if mode=='gray':crops=[crop_of(im,m) for im,m in zip(images,masks)]
  else:
   pairs=[context_crop(im,m,size,patch) for im,m in zip(images,masks)];crops=[p[0] for p in pairs]
   coverage=np.stack([p[1] for p in pairs])
  features=[]
  with torch.inference_mode():
   for offset in range(0,len(crops),4):
    data=processor(images=crops[offset:offset+4],return_tensors='pt',input_data_format='channels_last').to('cuda')
    if mode=='gray':f=model.get_image_features(pixel_values=data['pixel_values'].half())
    else:
     v=model.vision_model(pixel_values=data['pixel_values'].half());weights=torch.from_numpy(coverage[offset:offset+4]).cuda()
     f=mask_pool(model.vision_model.head,v.last_hidden_state,weights)
     if offset==0:
      u=mask_pool(model.vision_model.head,v.last_hidden_state,torch.ones_like(weights))
      torch.testing.assert_close(u,v.pooler_output,rtol=.01,atol=.01)
    features.append(torch.nn.functional.normalize(f.float(),dim=-1))
   im_features=torch.cat(features);similarities=(im_features@text_features.T).cpu().numpy()
  logits=similarities*scale;logits-=logits.max(1,keepdims=True);probs=np.exp(logits);probs/=probs.sum(1,keepdims=True)
  out[mode]={'similarities':similarities,'probabilities':probs,'image_features':im_features.cpu().numpy()}
 del model;gc.collect();torch.cuda.empty_cache()
 return out,text_features.cpu().numpy(),scale


def main():
 output=DATA/'label-revision-20261207-v1';output.mkdir(exist_ok=False)
 review=json.loads((DATA/'label-audit-20261207-v1/시각검수결과.json').read_text())
 cases=[c for c in review['cases'] if c['proposed_action']!='needs_review']
 for c in cases:c['evaluation_split']='calibration' if c['split']=='train' else 'heldout_diagnostic'
 manifest=json.loads((DATA/'manifest.json').read_text());sources={x['id']:x for x in manifest['images']}
 plan={'created_at':datetime.datetime.now().astimezone().isoformat(),'reference_type':'AI-reviewed keep/exclude decisions on original teacher mask pixels; not human ground truth',
       'training_uses_reviewed_manual_masks':False,'threshold_candidates':THRESHOLDS,'structure_prompts':STRUCT,'object_prompts':OBJECT,
       'candidate_models':['siglip2-base-patch32-256','siglip2-giant-opt-patch16-384'],'crop_modes':['gray','context-maskpool'],
       'selection_rule':'maximize calibration balanced accuracy, then correct count, then prefer smaller model and gray crop; heldout not used',
       'promotion_gate':'fix calibration cases 3/10/18; retain all heldout objects; exclude >=11 of 13 heldout backgrounds',
       'cases':cases,'source_review_sha256':sha(DATA/'label-audit-20261207-v1/시각검수결과.json')}
 save(output/'고정평가기준.json',plan)
 ids={c['frame'] for c in cases};maps={r['id']:ftl.idmap(r) for r in ftl.read(str(DATA/'classroom.ftl')) if r['id'] in ids}
 images=[np.asarray(Image.open(ROOT/sources[c['frame']]['source_path']).convert('RGB')) for c in cases]
 masks=[maps[c['frame']]==c['mask_index'] for c in cases]
 texts=[f'This is a photo of {t}.' for g in STRUCT.values() for t in g]+[f'This is a photo of {t}.' for t in OBJECT]
 nstruct=sum(map(len,STRUCT.values()));candidates=[];cal_idx=[i for i,c in enumerate(cases) if c['evaluation_split']=='calibration'];test_idx=[i for i,c in enumerate(cases) if c['evaluation_split']!='calibration']
 for model_index,model_name in enumerate(plan['candidate_models']):
  raw,tf,scale=probabilities(WEIGHTS/model_name,images,masks,texts)
  for mode_index,(mode,values) in enumerate(raw.items()):
   pbg=values['probabilities'][:,:nstruct].sum(1)
   np.savez_compressed(output/f'{model_name}-{mode}.npz',**values,text_features=tf,pbg=pbg)
   for threshold in THRESHOLDS:
    pred=pbg>=threshold;m=decision_metrics([cases[i] for i in cal_idx],pred[cal_idx])
    candidates.append({'model':model_name,'model_index':model_index,'crop':mode,'mode_index':mode_index,'threshold':threshold,'calibration':m,'pbg':pbg.tolist()})
  print('features completed',model_name,flush=True)
 candidates.sort(key=lambda x:(-x['calibration']['balanced_accuracy'],-x['calibration']['correct'],x['model_index'],x['mode_index'],abs(x['threshold']-.5)))
 selected=candidates[0];save(output/'선택정책_검증전고정.json',{k:v for k,v in selected.items() if k!='pbg'})
 pred=np.array(selected['pbg'])>=selected['threshold']
 calibration_key_ok=all(pred[i]==(c['proposed_action']=='exclude') for i,c in enumerate(cases) if c['number'] in [3,10,18])
 heldout=decision_metrics([cases[i] for i in test_idx],pred[test_idx])
 old=np.array([c['label']['excluded_background'] for c in cases])
 accepted=calibration_key_ok and heldout['objects_kept']==heldout['objects_total'] and heldout['background_excluded']>=11
 results={'selected':{k:v for k,v in selected.items() if k!='pbg'},'heldout_diagnostic':heldout,
          'baseline_calibration':decision_metrics([cases[i] for i in cal_idx],old[cal_idx]),'baseline_heldout':decision_metrics([cases[i] for i in test_idx],old[test_idx]),
          'calibration_critical_cases_correct':calibration_key_ok,'promotion_gate_passed':bool(accepted),'dataset_mAP_measured':False,
          'case_results':[{'number':c['number'],'frame':c['frame'],'mask_index':c['mask_index'],'split':c['evaluation_split'],'expected_exclude':c['proposed_action']=='exclude','original_exclude':c['label']['excluded_background'],'new_exclude':bool(pred[i]),'pbg':selected['pbg'][i]} for i,c in enumerate(cases)]}
 save(output/'수정안_비교결과.json',results);save(output/'학습구간_후보비교.json',[{k:v for k,v in c.items() if k!='pbg'} for c in candidates])
 print(json.dumps(results,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
