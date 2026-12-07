"""Add a second-view SigLIP2 semantic check to protect clear object evidence."""
import json,datetime
from pathlib import Path
import numpy as np
from PIL import Image
from probe_label_revision import DATA,ROOT,WEIGHTS,probabilities,decision_metrics
import sys
sys.path.insert(0,'/home/aaron/ObjectSAM/pytools');import ftl

def main():
 p=DATA/'label-revision-20261207-v1';base=json.loads((p/'고정평가기준.json').read_text());ns=sum(len(g) for g in base['structure_prompts'].values())
 ref=base['cases'];idx=[i for i,c in enumerate(ref) if c['evaluation_split']=='calibration'];y=np.array([ref[i]['proposed_action']=='exclude' for i in idx])
 gray=np.load(p/'siglip2-giant-opt-patch16-384-gray.npz')['similarities'][idx];margin=gray[:,ns:].max(1)-gray[:,:ns].max(1)
 candidates=[.005,.01,.02,.04]
 threshold=next(t for t in candidates if not np.any(y & (margin>t)))
 policy={**json.loads((p/'보정분류기_검증전고정.json').read_text()),'version':2,'semantic_veto':'keep if gray crop max-object cosine exceeds max-structure cosine by veto_margin; otherwise use calibrated context head',
         'veto_margin':threshold,'veto_margin_candidates':candidates,'veto_selection':'smallest candidate that preserves every calibration background','frozen_at':datetime.datetime.now().astimezone().isoformat()}
 (p/'다중입력정책_고정.json').write_text(json.dumps(policy,indent=2,ensure_ascii=False)+'\n')
 out=p/'fresh-diagnostic';reference=json.loads((out/'고정참조판정.json').read_text());cases=[c for c in reference['cases'] if c['proposed_action']!='needs_review']
 ids={c['frame'] for c in cases};maps={r['id']:ftl.idmap(r) for r in ftl.read(str(DATA/'classroom.ftl')) if r['id'] in ids};sources={x['id']:x for x in json.loads((DATA/'manifest.json').read_text())['images']}
 images=[np.asarray(Image.open(ROOT/sources[c['frame']]['source_path']).convert('RGB')) for c in cases];masks=[maps[c['frame']]==c['mask_index'] for c in cases]
 texts=[f'This is a photo of {t}.' for g in base['structure_prompts'].values() for t in g]+[f'This is a photo of {t}.' for t in base['object_prompts']]
 raw,_,_=probabilities(WEIGHTS/policy['model'],images,masks,texts,modes=['gray']);sim=raw['gray']['similarities'];m=sim[:,ns:].max(1)-sim[:,:ns].max(1)
 head=np.load(out/'evaluated_features.npz')['scores'];pred=(head>0)&(m<=threshold)
 result={'kind':'reused development diagnostic, not independent test','threshold':threshold,'metrics':decision_metrics(cases,pred),'cases':[{'number':c['number'],'frame':c['frame'],'mask_index':c['mask_index'],'expected_exclude':c['proposed_action']=='exclude','new_exclude':bool(pred[i]),'fg_minus_bg_gray':float(m[i]),'head_score':float(head[i])} for i,c in enumerate(cases)]}
 np.savez_compressed(out/'veto_features.npz',gray_features=raw['gray']['image_features'],similarities=sim,margin=m)
 (out/'다중입력_개발진단.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n');print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
