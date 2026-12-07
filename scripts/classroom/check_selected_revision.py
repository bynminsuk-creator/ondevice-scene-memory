"""Prospective decision check before revised label generation and training."""
import datetime,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
from probe_label_revision import ROOT,DATA,decision_metrics
from siglip_revision_gate import SiglipRevisionGate
sys.path.insert(0,'/home/aaron/ObjectSAM/pytools');import ftl

def main():
 p=DATA/'label-revision-20261207-v1';out=p/'fresh-diagnostic-v3';selection=json.loads((out/'selection.json').read_text())
 bg={4,6,9,11,18,20,21};unclear={5,12}
 notes={1:'책상',2:'의자',3:'모니터',4:'벽',5:'게시물/패널/벽 혼합',6:'벽',7:'책상',8:'상자',9:'벽',10:'유리 보드',11:'바닥',12:'문틀/보드틀 경계 정책 모호',13:'모니터',14:'의자',15:'롤 블라인드',16:'책상',17:'모니터',18:'천장',19:'의자',20:'바닥',21:'벽',22:'의자',23:'유리 보드',24:'모니터',25:'롤 블라인드',26:'책상',27:'모니터',28:'의자'}
 for c in selection['cases']:
  c['proposed_action']='needs_review' if c['number'] in unclear else ('exclude' if c['number'] in bg else 'keep');c['reference_note']=notes[c['number']]
 ref={'frozen_at':datetime.datetime.now().astimezone().isoformat(),'reviewer':'assistant visual inspection before candidate predictions','not_human_ground_truth':True,'cases':selection['cases']}
 (out/'고정참조판정.json').write_text(json.dumps(ref,indent=2,ensure_ascii=False)+'\n');cases=[c for c in ref['cases'] if c['proposed_action']!='needs_review']
 ids={c['frame'] for c in cases};maps={r['id']:ftl.idmap(r) for r in ftl.read(str(DATA/'classroom.ftl')) if r['id'] in ids};sources={x['id']:x for x in json.loads((DATA/'manifest.json').read_text())['images']};images=[np.asarray(Image.open(ROOT/sources[c['frame']]['source_path']).convert('RGB')) for c in cases];masks=[maps[c['frame']]==c['mask_index'] for c in cases]
 gate=SiglipRevisionGate(p,batch=16);started=time.perf_counter();pred=gate.infer(images,masks);seconds=time.perf_counter()-started
 m=decision_metrics(cases,[r['excluded_background'] for r in pred]);old=decision_metrics(cases,[c['original_label']['excluded_background'] for c in cases]);passed=m['background_excluded']/m['background_total']>=.9 and m['objects_kept']/m['objects_total']>=.95
 result={'policy_sha256':hashlib.sha256((p/'선택입력_정책고정.json').read_bytes()).hexdigest(),'reference_sha256':hashlib.sha256((out/'고정참조판정.json').read_bytes()).hexdigest(),'gate_passed':passed,'metrics':m,'baseline':old,'seconds':seconds,'crops_per_second':len(cases)/seconds,'GPU_batch':16,'dataset_mAP_measured':False,'cases':[{'number':c['number'],'frame':c['frame'],'mask_index':c['mask_index'],'reference':c['reference_note'],'expected_exclude':c['proposed_action']=='exclude',**pred[i]} for i,c in enumerate(cases)]}
 (out/'선택정책_평가결과.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n');print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
