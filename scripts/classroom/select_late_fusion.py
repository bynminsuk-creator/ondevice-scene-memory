"""Select a region/texture score ensemble using calibration frame folds only."""
import datetime,json
from pathlib import Path
import numpy as np
from probe_label_revision import DATA,decision_metrics
from fit_expanded_revision import fit_head

def main():
 p=DATA/'label-revision-20261207-v1';ip=p/'interior-views-v2';pol=json.loads((p/'확장보정_정책고정.json').read_text());cases=pol['cases'];a=np.load(p/'expanded_head.npz');ctx=a['features'];y=a['targets'];n=len(y);iv=np.load(ip/'features.npz')['interior'][:n];tf=np.load(p/'full_vocabulary_text.npz')['features'];groups=np.array([c['frame'] for c in cases]);pc=np.zeros(n);pi=np.zeros(n)
 for g in set(groups):
  tr=groups!=g;te=~tr;pc[te]=ctx[te]@fit_head(ctx[tr],y[tr],tf,17,1.,.1);pi[te]=iv[te]@fit_head(iv[tr],y[tr],tf,17,.01,1.)
 trials=[]
 for cw in [.25,.5,.75]:trials.append({'context_weight':cw,'lofo':decision_metrics(cases,(cw*pc+(1-cw)*pi)>0)})
 trials.sort(key=lambda c:(-c['lofo']['balanced_accuracy'],-c['lofo']['correct'],abs(c['context_weight']-.5)))
 chosen=trials[0];out={'frozen_at':datetime.datetime.now().astimezone().isoformat(),'model':'siglip2-giant-opt-patch16-384','kind':'weighted scores of independently regularized region and interior heads','calibration_masks':47,**chosen,'threshold':0.,'prospective_gate':{'background_recall_min':.9,'object_retention_min':.95},'development':{}}
 (p/'late_fusion_policy_before_development.json').write_text(json.dumps(out,indent=2)+'\n');(p/'late_fusion_calibration.json').write_text(json.dumps(trials,indent=2)+'\n')
 rows=json.loads((ip/'cases.json').read_text());f=np.load(ip/'features.npz')['interior'];wi=np.load(ip/'head.npz')['weight'];wc=np.load(p/'expanded_head.npz')['weight'];cw=chosen['context_weight'];offset=n
 for name in ['fresh-diagnostic','fresh-diagnostic-v2','fresh-diagnostic-v3']:
  cc=[c for c in rows if c['set']==name];iv=f[offset:offset+len(cc)];offset+=len(cc)
  if name=='fresh-diagnostic-v3':
   # Context scores already measured by the frozen selected-view gate.
   original=json.loads((p/name/'선택정책_평가결과.json').read_text())['cases'];cs=np.array([r['head_score'] for r in original])
  else:
   a=np.load(p/name/'evaluated_features.npz');ff=a['features'] if name=='fresh-diagnostic' else a['context'];cs=ff@wc
  score=cw*cs+(1-cw)*(iv@wi);pred=score>0
  out['development'][name]={'metrics':decision_metrics(cc,pred),'errors':[{'number':c['number'],'frame':c['frame'],'expected':c['proposed_action'],'score':float(score[i]),'context':float(cs[i]),'interior':float(iv[i]@wi)} for i,c in enumerate(cc) if pred[i]!=(c['proposed_action']=='exclude')]}
 (p/'late_fusion_results.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n');print(json.dumps(out,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
