"""Evaluate the frozen SigLIP2 ridge head on freshly reviewed diagnostic masks."""
import datetime,hashlib,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
from probe_label_revision import DATA,ROOT,WEIGHTS,probabilities,decision_metrics
sys.path.insert(0,'/home/aaron/ObjectSAM/pytools');import ftl

def main():
 p=DATA/'label-revision-20261207-v1';out=p/'fresh-diagnostic';selection=json.loads((out/'selection.json').read_text())
 decisions={1:('exclude','벽'),2:('keep','모니터'),3:('keep','책상'),4:('keep','모니터 조각'),5:('exclude','베이지 벽'),6:('keep','책상'),7:('needs_review','벽 마감/독립 게시판 정책 모호'),8:('keep','이동식 보드/장비 외장'),9:('exclude','바닥'),10:('exclude','도장 벽'),11:('needs_review','고정 설비 외장/벽 경계 모호'),12:('keep','문'),13:('keep','롤 블라인드: wall/floor/ceiling 제외 규칙 밖'),14:('keep','책상'),15:('keep','모니터'),16:('exclude','천장'),17:('keep','의자'),18:('exclude','바닥'),19:('needs_review','하나의 마스크에 벽과 유리 보드가 섞여 있음'),20:('keep','의자'),21:('keep','책상'),22:('keep','유리 보드'),23:('keep','롤 블라인드'),24:('keep','책상'),25:('keep','모니터'),26:('keep','의자')}
 for c in selection['cases']:c['proposed_action'],c['reference_note']=decisions[c['number']]
 reference={'frozen_at':datetime.datetime.now().astimezone().isoformat(),'reviewer':'assistant visual review before candidate predictions','not_human_ground_truth':True,'cases':selection['cases']}
 (out/'고정참조판정.json').write_text(json.dumps(reference,indent=2,ensure_ascii=False)+'\n')
 policy=json.loads((p/'보정분류기_검증전고정.json').read_text());cases=[c for c in reference['cases'] if c['proposed_action']!='needs_review']
 ids={c['frame'] for c in cases};maps={r['id']:ftl.idmap(r) for r in ftl.read(str(DATA/'classroom.ftl')) if r['id'] in ids}
 sources={x['id']:x for x in json.loads((DATA/'manifest.json').read_text())['images']}
 images=[np.asarray(Image.open(ROOT/sources[c['frame']]['source_path']).convert('RGB')) for c in cases]
 masks=[maps[c['frame']]==c['mask_index'] for c in cases]
 raw,tf,scale=probabilities(WEIGHTS/policy['model'],images,masks,['This is a photo of a wall.'])
 features=raw['context-maskpool']['image_features'];weight=np.load(p/'giant_maskpool_calibrated_head.npz')['weight'];scores=features@weight;pred=scores>0
 metrics=decision_metrics(cases,pred);baseline=decision_metrics(cases,[c['original_label']['excluded_background'] for c in cases])
 passed=metrics['background_excluded']/metrics['background_total']>=.9 and metrics['objects_kept']/metrics['objects_total']>=.95
 results={'policy_sha256':hashlib.sha256((p/'보정분류기_검증전고정.json').read_bytes()).hexdigest(),'reference_sha256':hashlib.sha256((out/'고정참조판정.json').read_bytes()).hexdigest(),'metrics':metrics,'baseline':baseline,'gate_passed':passed,'dataset_mAP_measured':False,'cases':[{'number':c['number'],'frame':c['frame'],'mask_index':c['mask_index'],'reference':c['reference_note'],'expected_exclude':c['proposed_action']=='exclude','original_exclude':c['original_label']['excluded_background'],'new_exclude':bool(pred[i]),'head_score':float(scores[i])} for i,c in enumerate(cases)]}
 np.savez_compressed(out/'evaluated_features.npz',features=features,scores=scores)
 (out/'보정분류기_평가결과.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')
 print(json.dumps(results,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
