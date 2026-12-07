"""Compare an interior texture view with full region views using train-only CV."""
import datetime,gc,json,sys,time
from pathlib import Path
import cv2,numpy as np
from PIL import Image
import torch
from transformers import AutoModel,AutoProcessor
from probe_label_revision import DATA,ROOT,WEIGHTS,decision_metrics
from fit_expanded_revision import fit_head
sys.path.insert(0,'/home/aaron/ObjectSAM/pytools');import ftl


def interior_crop(rgb,mask):
 # The inscribed square stays inside the original CropFormer mask, avoiding
 # artificial gray holes and unrelated neighboring objects.
 padded=np.pad(mask.astype(np.uint8),1,constant_values=0)
 distance=cv2.distanceTransform(padded,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1]
 y,x=np.unravel_index(distance.argmax(),distance.shape);r=float(distance[y,x]);size=max(1,min(int(r*1.35),*mask.shape))
 ya=max(0,min(int(y)-size//2,rgb.shape[0]-size));xa=max(0,min(int(x)-size//2,rgb.shape[1]-size))
 coverage=float(mask[ya:ya+size,xa:xa+size].mean())
 assert coverage==1.,(r,size,coverage)
 return Image.fromarray(rgb[ya:ya+size,xa:xa+size]),{'x':xa,'y':ya,'size':size,'mask_coverage':coverage}


def main():
 p=DATA/'label-revision-20261207-v1';out=p/'interior-views-v2';out.mkdir(exist_ok=False)
 pol=json.loads((p/'확장보정_정책고정.json').read_text());cal=pol['cases'];rows=[{'set':'calibration',**c} for c in cal]
 sets={}
 for name in ['fresh-diagnostic','fresh-diagnostic-v2','fresh-diagnostic-v3']:
  cc=[c for c in json.loads((p/name/'고정참조판정.json').read_text())['cases'] if c['proposed_action']!='needs_review'];sets[name]=cc;rows += [{'set':name,**c} for c in cc]
 ids={c['frame'] for c in rows};maps={r['id']:ftl.idmap(r) for r in ftl.read(str(DATA/'classroom.ftl')) if r['id'] in ids};src={x['id']:x for x in json.loads((DATA/'manifest.json').read_text())['images']}
 crops=[];locations=[]
 for c in rows:
  rgb=np.asarray(Image.open(ROOT/src[c['frame']]['source_path']).convert('RGB'));im,loc=interior_crop(rgb,maps[c['frame']]==c['mask_index']);crops.append(im);locations.append(loc)
 model=AutoModel.from_pretrained(WEIGHTS/'siglip2-giant-opt-patch16-384',dtype=torch.float16,local_files_only=True).eval().cuda();proc=AutoProcessor.from_pretrained(WEIGHTS/'siglip2-giant-opt-patch16-384',local_files_only=True,use_fast=False);del model.text_model;gc.collect();torch.cuda.empty_cache();vec=[]
 with torch.inference_mode():
  for offset in range(0,len(crops),16):
   data=proc(images=crops[offset:offset+16],input_data_format='channels_last',return_tensors='pt').to('cuda');f=model.get_image_features(pixel_values=data['pixel_values'].half());vec.append(torch.nn.functional.normalize(f.float(),dim=-1).cpu().numpy())
 interior=np.concatenate(vec);del model;gc.collect();torch.cuda.empty_cache();np.savez_compressed(out/'features.npz',interior=interior);(out/'cases.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False)+'\n');(out/'crop_locations.json').write_text(json.dumps(locations,indent=2)+'\n')
 # Reconstruct cached original views for the same calibration samples.
 base=json.loads((p/'고정평가기준.json').read_text())['cases'];oldg=np.load(p/'siglip2-giant-opt-patch16-384-gray.npz')['image_features'];gm={(c['frame'],c['mask_index']):oldg[i] for i,c in enumerate(base)}
 extra=[c for c in json.loads((p/'calibration-extra/참조판정.json').read_text())['cases'] if c['proposed_action']!='needs_review'];eg=np.load(p/'calibration-extra/features.npz')['gray']
 for i,c in enumerate(extra):gm[c['frame'],c['mask_index']]=eg[i]
 context=np.load(p/'expanded_head.npz')['features'];gray=np.stack([gm[c['frame'],c['mask_index']] for c in cal]);n=len(cal);targets=np.array([1. if c['proposed_action']=='exclude' else -1. for c in cal]);groups=np.array([c['frame'] for c in cal]);tf=np.load(p/'full_vocabulary_text.npz')['features']
 options={'context_interior':{'context':.5,'interior':.5},'gray_interior':{'gray':.5,'interior':.5},'all_three':{'gray':1/3,'context':1/3,'interior':1/3},'interior_only':{'interior':1.}}
 features={'gray':gray,'context':context,'interior':interior[:n]};trials=[]
 for name,weights in options.items():
  f=np.concatenate([features[k]*np.sqrt(v) for k,v in weights.items()],axis=1);text=np.concatenate([tf*np.sqrt(v) for v in weights.values()],axis=1)
  for lam in [.01,.1,1.]:
   for alpha in [0.,.1,1.]:
    pred=np.zeros(n)
    for g in set(groups):
     tr=groups!=g;te=~tr;pred[te]=f[te]@fit_head(f[tr],targets[tr],text,17,lam,alpha)
    trials.append({'views':name,'weights':weights,'lambda':lam,'language_weight':alpha,'lofo':decision_metrics(cal,pred>0)})
 trials.sort(key=lambda c:(-c['lofo']['balanced_accuracy'],-c['lofo']['correct'],len(c['weights']),-c['language_weight'],-c['lambda']))
 selected=trials[0];weights=selected['weights'];f=np.concatenate([features[k]*np.sqrt(v) for k,v in weights.items()],axis=1);text=np.concatenate([tf*np.sqrt(v) for v in weights.values()],axis=1);w=fit_head(f,targets,text,17,selected['lambda'],selected['language_weight']);np.savez_compressed(out/'head.npz',weight=w)
 policy={'frozen_at':datetime.datetime.now().astimezone().isoformat(),'model':'siglip2-giant-opt-patch16-384','head':'linear ridge on frozen SigLIP2 region/texture views',**selected,'threshold':0.,'training_masks':n,'prospective_gate':{'background_recall_min':.9,'object_retention_min':.95},'development':{}}
 (out/'policy_before_development.json').write_text(json.dumps(policy,indent=2)+'\n');(out/'calibration_trials.json').write_text(json.dumps(trials,indent=2)+'\n')
 offset=n
 for name,cc in sets.items():
  values={'interior':interior[offset:offset+len(cc)]}
  if 'context' in weights or 'gray' in weights:
   a=np.load(p/name/'evaluated_features.npz')
   if 'context' in weights:values['context']=a['features'] if name=='fresh-diagnostic' else a['context']
  if 'gray' in weights:
   if name=='fresh-diagnostic':values['gray']=np.load(p/name/'veto_features.npz')['gray_features']
   elif name=='fresh-diagnostic-v2':values['gray']=a['gray']
   else:
    policy['development'][name]={'status':'gray features need extraction'};offset+=len(cc);continue
  ff=np.concatenate([values[k]*np.sqrt(v) for k,v in weights.items()],axis=1);score=ff@w;pred=score>0
  policy['development'][name]={'metrics':decision_metrics(cc,pred),'errors':[{'number':c['number'],'frame':c['frame'],'expected':c['proposed_action'],'score':float(score[i])} for i,c in enumerate(cc) if pred[i]!=(c['proposed_action']=='exclude')]};offset+=len(cc)
 (out/'results.json').write_text(json.dumps(policy,indent=2,ensure_ascii=False)+'\n');print(json.dumps(policy,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
