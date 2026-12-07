"""Prospective fixed diagnostic of the full selective label-revision policy."""
import datetime,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
from probe_label_revision import DATA,ROOT,decision_metrics
from siglip_fusion_gate import SiglipFusionGate
sys.path.insert(0,'/home/aaron/ObjectSAM/pytools');import ftl

def main():
 p=DATA/'label-revision-20261207-v1';out=p/'fresh-diagnostic-v4';selection=json.loads((out/'selection.json').read_text())
 bg={2,5,6,9,12,13,15,18,21,27,28};unclear={10,20,33};labels={1:'책상',2:'벽',3:'모니터',4:'의자',5:'벽',6:'바닥',7:'이동식 보드/장비',8:'책상',9:'벽',10:'게시물/벽 혼합',11:'이동식 보드/장비',12:'바닥',13:'벽',14:'유리 보드',15:'바닥',16:'모니터',17:'의자',18:'바닥',19:'모니터',20:'벽과 보드 혼합 경계',21:'천장',22:'의자',23:'롤 블라인드',24:'책상',25:'모니터',26:'의자',27:'벽',28:'바닥',29:'유리 보드',30:'의자',31:'모니터',32:'책상',33:'블라인드와 창 주변 벽 혼합',34:'모니터',35:'롤 블라인드',36:'의자'}
 for c in selection['cases']:c['proposed_action']='needs_review' if c['number'] in unclear else ('exclude' if c['number'] in bg else 'keep');c['reference_note']=labels[c['number']]
 reference={'frozen_at':datetime.datetime.now().astimezone().isoformat(),'reviewer':'assistant visual inspection before candidate predictions','not_human_ground_truth':True,'cases':selection['cases']}
 (out/'고정참조판정.json').write_text(json.dumps(reference,indent=2,ensure_ascii=False)+'\n')
 ppolicy=p/'final_candidate_policy.json';policy=json.loads(ppolicy.read_text());cal=json.loads((p/'확장보정_정책고정.json').read_text())['cases'];minimum=min(c.get('original_label',c.get('label'))['area'] for c in cal)
 policy.update(minimum_relabel_area=minimum,small_masks='preserve original SigLIP2 v1 labels outside calibration area support',updated_before_test_at=datetime.datetime.now().astimezone().isoformat());ppolicy.write_text(json.dumps(policy,indent=2,ensure_ascii=False)+'\n')
 cases=[c for c in reference['cases'] if c['proposed_action']!='needs_review'];ids={c['frame'] for c in cases};maps={r['id']:ftl.idmap(r) for r in ftl.read(str(DATA/'classroom.ftl')) if r['id'] in ids};src={x['id']:x for x in json.loads((DATA/'manifest.json').read_text())['images']};eligible=[i for i,c in enumerate(cases) if c['original_label']['area']>=minimum]
 gate=SiglipFusionGate(p);images=[np.asarray(Image.open(ROOT/src[cases[i]['frame']]['source_path']).convert('RGB')) for i in eligible];masks=[maps[cases[i]['frame']]==cases[i]['mask_index'] for i in eligible];start=time.perf_counter();pred=gate.infer(images,masks);seconds=time.perf_counter()-start
 by_index={i:r for i,r in zip(eligible,pred)};actions=[by_index[i]['excluded_background'] if i in by_index else c['original_label']['excluded_background'] for i,c in enumerate(cases)];metrics=decision_metrics(cases,actions);old=decision_metrics(cases,[c['original_label']['excluded_background'] for c in cases]);passed=metrics['background_excluded']/metrics['background_total']>=.9 and metrics['objects_kept']/metrics['objects_total']>=.95
 result={'frozen_policy_sha256':hashlib.sha256(ppolicy.read_bytes()).hexdigest(),'reference_sha256':hashlib.sha256((out/'고정참조판정.json').read_bytes()).hexdigest(),'gate_passed':passed,'metrics':metrics,'baseline':old,'dataset_mAP_measured':False,'same_recording_as_training':True,'not_independent_human_ground_truth':True,'seconds':seconds,'eligible_masks':len(eligible),'cases':[{'number':c['number'],'frame':c['frame'],'mask_index':c['mask_index'],'reference':c['reference_note'],'expected_exclude':c['proposed_action']=='exclude','original_exclude':c['original_label']['excluded_background'],'new_exclude':bool(actions[i]),'relabel_applied':i in by_index,**({k:v for k,v in by_index[i].items() if k!='excluded_background'} if i in by_index else {})} for i,c in enumerate(cases)]}
 np.savez_compressed(out/'evaluated_features.npz',context=gate.last_features['context'],interior=gate.last_features['interior'])
 (out/'candidate_evaluation.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n');print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
