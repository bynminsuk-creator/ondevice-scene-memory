"""Fit the revised SigLIP2 gate using additional training-frame reviews only."""
import json,datetime,hashlib,sys
from pathlib import Path
import numpy as np
from PIL import Image
from probe_label_revision import DATA,ROOT,WEIGHTS,probabilities,decision_metrics
sys.path.insert(0,'/home/aaron/ObjectSAM/pytools');import ftl

def fit_head(features,targets,text_features,nstruct,lam,alpha):
 if alpha:
  tx=text_features;ty=np.full(len(tx),-1.);ty[:nstruct]=1
  X=np.concatenate([features,tx]);y=np.concatenate([targets,ty]);w=np.ones(len(X))
  for value in [-1,1]:w[len(features):][ty==value]=alpha*len(features)/2/(ty==value).sum()
 else:X,y,w=features,targets,np.ones(len(features))
 z=np.sqrt(w);return X.T@(z*np.linalg.solve((X@X.T)*z[:,None]*z[None,:]+lam*np.eye(len(X)),y*z))


def main():
 p=DATA/'label-revision-20261207-v1';ex=p/'calibration-extra';s=json.loads((ex/'selection.json').read_text())['cases']+json.loads((ex/'extra_door_candidates.json').read_text())+json.loads((ex/'extra_window_candidates.json').read_text())
 exclude={1,8,11,12,16,19,23,25,28,31};uncertain={3,5,30,36}
 for c in s:
  c['proposed_action']='needs_review' if c['number'] in uncertain else ('exclude' if c['number'] in exclude else 'keep')
 reference={'frozen_at':datetime.datetime.now().astimezone().isoformat(),'all_training_frames':True,'reviewer':'assistant visual inspection','not_human_ground_truth':True,'cases':s}
 (ex/'참조판정.json').write_text(json.dumps(reference,indent=2,ensure_ascii=False)+'\n')
 cases=[c for c in s if c['proposed_action']!='needs_review'];ids={c['frame'] for c in cases}
 maps={r['id']:ftl.idmap(r) for r in ftl.read(str(DATA/'classroom.ftl')) if r['id'] in ids};sources={x['id']:x for x in json.loads((DATA/'manifest.json').read_text())['images']}
 images=[np.asarray(Image.open(ROOT/sources[c['frame']]['source_path']).convert('RGB')) for c in cases];masks=[maps[c['frame']]==c['mask_index'] for c in cases]
 raw,_,_=probabilities(WEIGHTS/'siglip2-giant-opt-patch16-384',images,masks,['This is a photo of a wall.'])
 np.savez_compressed(ex/'features.npz',context=raw['context-maskpool']['image_features'],gray=raw['gray']['image_features'])
 original=json.loads((p/'고정평가기준.json').read_text())['cases'];idx=[i for i,c in enumerate(original) if c['evaluation_split']=='calibration']
 combined=[original[i] for i in idx];f=list(np.load(p/'siglip2-giant-opt-patch16-384-context-maskpool.npz')['image_features'][idx]);gf=list(np.load(p/'siglip2-giant-opt-patch16-384-gray.npz')['image_features'][idx]);keys={(c['frame'],c['mask_index']) for c in combined}
 for i,c in enumerate(cases):
  if (c['frame'],c['mask_index']) in keys:continue
  combined.append(c);f.append(raw['context-maskpool']['image_features'][i]);gf.append(raw['gray']['image_features'][i]);keys.add((c['frame'],c['mask_index']))
 f=np.stack(f);gf=np.stack(gf);y=np.array([1. if c['proposed_action']=='exclude' else -1. for c in combined]);g=np.array([c['frame'] for c in combined])
 tf=np.load(p/'full_vocabulary_text.npz')['features'];ns=json.loads((p/'full_vocabulary_text.json').read_text())['nstruct'];sim=gf@tf.T;margin=sim[:,ns:].max(1)-sim[:,:ns].max(1)
 candidates=[]
 for lam in [.01,.1,1.]:
  for alpha in [0.,.1]:
   scores=np.zeros(len(f))
   for group in sorted(set(g)):
    tr=g!=group;te=~tr;scores[te]=f[te]@fit_head(f[tr],y[tr],tf,ns,lam,alpha)
   for veto in [False,True]:
    pred=(scores>0)&((margin<=.02) if veto else True);m=decision_metrics(combined,pred)
    candidates.append({'lambda':lam,'language_weight':alpha,'gray_semantic_veto':veto,'veto_margin':.02,'lofo':m})
 candidates.sort(key=lambda c:(-c['lofo']['balanced_accuracy'],-c['lofo']['correct'],c['gray_semantic_veto'],-c['language_weight'],-c['lambda']))
 selected=candidates[0];w=fit_head(f,y,tf,ns,selected['lambda'],selected['language_weight'])
 np.savez_compressed(p/'expanded_head.npz',weight=w,features=f,targets=y)
 policy={'frozen_at':datetime.datetime.now().astimezone().isoformat(),'model':'siglip2-giant-opt-patch16-384','crop':'context-maskpool','training_masks':len(combined),'training_frame_groups':len(set(g)),**selected,
         'head':'linear ridge on frozen SigLIP2 vision vectors; AI-reviewed mask semantics from train frames only','head_sha256':hashlib.sha256((p/'expanded_head.npz').read_bytes()).hexdigest(),
         'prospective_gate':{'background_recall_min':.9,'object_retention_min':.95},'cases':combined}
 (p/'확장보정_정책고정.json').write_text(json.dumps(policy,indent=2,ensure_ascii=False)+'\n');(p/'확장보정_학습구간비교.json').write_text(json.dumps(candidates,indent=2)+'\n')
 print('SELECTED',json.dumps({k:v for k,v in policy.items() if k!='cases'},ensure_ascii=False),flush=True)
 for name in ['fresh-diagnostic','fresh-diagnostic-v2']:
  d=p/name;r=json.loads((d/'고정참조판정.json').read_text());cc=[c for c in r['cases'] if c['proposed_action']!='needs_review'];a=np.load(d/'evaluated_features.npz');ff=a['features'] if name=='fresh-diagnostic' else a['context'];gg=np.load(d/'veto_features.npz')['gray_features'] if name=='fresh-diagnostic' else a['gray'];ss=ff@w
  mm=gg@tf.T;mar=mm[:,ns:].max(1)-mm[:,:ns].max(1);pred=(ss>0)&((mar<=.02) if selected['gray_semantic_veto'] else True)
  result={'kind':'reused development diagnostic','metrics':decision_metrics(cc,pred),'errors':[{'number':c['number'],'frame':c['frame'],'expected':c['proposed_action'],'predicted_background':bool(pred[i]),'score':float(ss[i])} for i,c in enumerate(cc) if pred[i]!=(c['proposed_action']=='exclude')]}
  (d/'확장보정_개발진단.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n');print(name,json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
