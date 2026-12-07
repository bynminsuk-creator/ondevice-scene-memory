"""Use the project vocabulary for the semantic veto, calibrated on train frames."""
import datetime,gc,json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel,AutoProcessor
from probe_label_revision import DATA,ROOT,WEIGHTS,decision_metrics

def main():
 p=DATA/'label-revision-20261207-v1';base=json.loads((p/'고정평가기준.json').read_text());ns=sum(len(g) for g in base['structure_prompts'].values())
 descriptions=[s for g in base['structure_prompts'].values() for s in g]+base['object_prompts']
 groups=[]
 for line in (ROOT/'vocab/indoor.txt').read_text().splitlines():
  line=line.strip()
  if not line or line.startswith('#'):continue
  name,sep,aliases=line.partition(':')
  if name in {'wall','floor','ceiling'}:continue
  variants=[s.strip() for s in aliases.split(';')] if sep else [name]
  variants=[s if s.startswith(('a ','an ','the ')) else ('an ' if s[0].lower() in 'aeiou' else 'a ')+s for s in variants]
  groups.append({'name':name,'indices':list(range(len(descriptions),len(descriptions)+len(variants)))})
  descriptions+=variants
 model=AutoModel.from_pretrained(WEIGHTS/'siglip2-giant-opt-patch16-384',dtype=torch.float16,local_files_only=True).cuda().eval();proc=AutoProcessor.from_pretrained(WEIGHTS/'siglip2-giant-opt-patch16-384',local_files_only=True,use_fast=False)
 features=[]
 with torch.inference_mode():
  for offset in range(0,len(descriptions),16):
   ti=proc(text=[f'This is a photo of {s}.' for s in descriptions[offset:offset+16]],padding='max_length',max_length=64,return_tensors='pt').to('cuda')
   features.append(torch.nn.functional.normalize(model.get_text_features(**ti).float(),dim=-1).cpu().numpy())
 tf=np.concatenate(features);del model;gc.collect();torch.cuda.empty_cache()
 np.savez_compressed(p/'full_vocabulary_text.npz',features=tf)
 (p/'full_vocabulary_text.json').write_text(json.dumps({'descriptions':descriptions,'nstruct':ns,'foreground_groups':groups},indent=2)+'\n')
 cases=base['cases'];idx=[i for i,c in enumerate(cases) if c['evaluation_split']=='calibration'];y=np.array([cases[i]['proposed_action']=='exclude' for i in idx])
 gf=np.load(p/'siglip2-giant-opt-patch16-384-gray.npz')['image_features'][idx];scores=gf@tf.T;margin=scores[:,ns:].max(1)-scores[:,:ns].max(1)
 threshold=next(t for t in [.005,.01,.02,.04,.08] if not np.any(y & (margin>t)))
 policy={**json.loads((p/'다중입력정책_고정.json').read_text()),'version':3,'veto_margin':threshold,'veto_margin_candidates':[.005,.01,.02,.04,.08],
         'semantic_veto_vocabulary':'all project foreground names with articles and aliases + upstream object prompts', 'frozen_at':datetime.datetime.now().astimezone().isoformat()}
 (p/'보정정책_v3_고정.json').write_text(json.dumps(policy,indent=2,ensure_ascii=False)+'\n')
 out=p/'fresh-diagnostic';ref=json.loads((out/'고정참조판정.json').read_text());cases=[c for c in ref['cases'] if c['proposed_action']!='needs_review']
 gf=np.load(out/'veto_features.npz')['gray_features'];scores=gf@tf.T;margin=scores[:,ns:].max(1)-scores[:,:ns].max(1)
 head=np.load(out/'evaluated_features.npz')['scores'];pred=(head>0)&(margin<=threshold)
 result={'kind':'development sample reused after failures; not independent test','veto_margin':threshold,'metrics':decision_metrics(cases,pred),
         'cases':[{'number':c['number'],'frame':c['frame'],'mask_index':c['mask_index'],'expected_exclude':c['proposed_action']=='exclude','new_exclude':bool(pred[i]),'fg_minus_bg_gray':float(margin[i]),'top_text':descriptions[int(scores[i].argmax())]} for i,c in enumerate(cases)]}
 (out/'v3_개발진단.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n');print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
