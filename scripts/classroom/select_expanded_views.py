"""Select the SigLIP2 image-view mixture by training-frame cross-validation only."""
import json,datetime,hashlib
from pathlib import Path
import numpy as np
from fit_expanded_revision import fit_head
from probe_label_revision import DATA,decision_metrics

def main():
 p=DATA/'label-revision-20261207-v1';policy=json.loads((p/'확장보정_정책고정.json').read_text());cases=policy['cases'];targets=np.load(p/'expanded_head.npz')['targets'];context=np.load(p/'expanded_head.npz')['features'];groups=np.array([c['frame'] for c in cases]);base=json.loads((p/'고정평가기준.json').read_text())['cases'];graymap={(c['frame'],c['mask_index']):np.load(p/'siglip2-giant-opt-patch16-384-gray.npz')['image_features'][i] for i,c in enumerate(base)}
 extra=json.loads((p/'calibration-extra/참조판정.json').read_text())['cases'];extra=[c for c in extra if c['proposed_action']!='needs_review'];ef=np.load(p/'calibration-extra/features.npz')['gray']
 for i,c in enumerate(extra):graymap[(c['frame'],c['mask_index'])]=ef[i]
 gray=np.stack([graymap[c['frame'],c['mask_index']] for c in cases]);tf=np.load(p/'full_vocabulary_text.npz')['features'];candidates=[]
 for context_weight in [0.,.5,1.]:
  f=np.concatenate([gray*np.sqrt(1-context_weight),context*np.sqrt(context_weight)],axis=1);text=np.concatenate([tf*np.sqrt(1-context_weight),tf*np.sqrt(context_weight)],axis=1)
  for lam in [.01,.1,1.]:
   for alpha in [0.,.1]:
    pred=np.zeros(len(f))
    for group in set(groups):
     tr=groups!=group;te=~tr;pred[te]=f[te]@fit_head(f[tr],targets[tr],text,17,lam,alpha)
    m=decision_metrics(cases,pred>0);candidates.append({'context_weight':context_weight,'lambda':lam,'language_weight':alpha,'lofo':m})
 candidates.sort(key=lambda x:(-x['lofo']['balanced_accuracy'],-x['lofo']['correct'],x['context_weight'] not in [0.,1.],-x['language_weight'],-x['lambda']))
 chosen=candidates[0];cw=chosen['context_weight'];f=np.concatenate([gray*np.sqrt(1-cw),context*np.sqrt(cw)],axis=1);text=np.concatenate([tf*np.sqrt(1-cw),tf*np.sqrt(cw)],axis=1);w=fit_head(f,targets,text,17,chosen['lambda'],chosen['language_weight'])
 np.savez_compressed(p/'selected_view_head.npz',weight=w,features=f,targets=targets)
 final={'frozen_at':datetime.datetime.now().astimezone().isoformat(),'model':'siglip2-giant-opt-patch16-384','head':'ridge over normalized frozen SigLIP2 views','reference_type':'47 AI-reviewed masks, 13 training-frame groups only',**chosen,'threshold':0.,'head_sha256':hashlib.sha256((p/'selected_view_head.npz').read_bytes()).hexdigest(),'prospective_gate':{'background_recall_min':.9,'object_retention_min':.95},'zero_shot':False,'cases':cases}
 (p/'선택입력_정책고정.json').write_text(json.dumps(final,indent=2,ensure_ascii=False)+'\n');(p/'입력조합_학습구간비교.json').write_text(json.dumps(candidates,indent=2)+'\n');print({k:v for k,v in final.items() if k!='cases'},flush=True)

if __name__=='__main__':main()
