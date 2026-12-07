"""One prospective check of the frozen multi-view SigLIP2 revision policy."""
import datetime,hashlib,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
from probe_label_revision import DATA,ROOT,WEIGHTS,probabilities,decision_metrics
sys.path.insert(0,'/home/aaron/ObjectSAM/pytools');import ftl

def classify(context_features,gray_features,weight,text,meta,policy):
 head=context_features@weight;sim=gray_features@text.T;ns=meta['nstruct'];object_max=sim[:,ns:].max(1);structure_max=sim[:,:ns].max(1)
 margin=object_max-structure_max;protected=sim[:,policy['protected_text_indices']].max(1)
 protected_veto=(protected>=object_max-1e-6)&(protected-structure_max>policy['protected_margin'])
 generic_veto=margin>policy['veto_margin'];pred=(head>0)&~generic_veto&~protected_veto
 return pred,head,margin,protected_veto


def main():
 p=DATA/'label-revision-20261207-v1';out=p/'fresh-diagnostic-v2';selection=json.loads((out/'selection.json').read_text())
 decisions={1:('exclude','벽'),2:('keep','의자'),3:('keep','책상'),4:('keep','모니터'),5:('exclude','벽'),6:('needs_review','게시물/패널/벽이 한 마스크에 섞여 있음'),7:('exclude','바닥'),8:('keep','이동식 보드/장비'),9:('keep','문'),10:('exclude','창 주변 벽/창턱 배경'),11:('keep','롤 블라인드'),12:('keep','책상'),13:('keep','모니터'),14:('keep','의자'),15:('keep','책상'),16:('needs_review','보드와 인접 벽이 한 마스크에 섞인 것으로 보임'),17:('keep','모니터'),18:('keep','의자')}
 for c in selection['cases']:c['proposed_action'],c['reference_note']=decisions[c['number']]
 reference={'frozen_at':datetime.datetime.now().astimezone().isoformat(),'reviewer':'assistant visual inspection before candidate inference','not_human_ground_truth':True,'cases':selection['cases']}
 (out/'고정참조판정.json').write_text(json.dumps(reference,indent=2,ensure_ascii=False)+'\n')
 cases=[c for c in reference['cases'] if c['proposed_action']!='needs_review'];policy=json.loads((p/'보정정책_v4_검증전고정.json').read_text());ids={c['frame'] for c in cases}
 maps={r['id']:ftl.idmap(r) for r in ftl.read(str(DATA/'classroom.ftl')) if r['id'] in ids};sources={x['id']:x for x in json.loads((DATA/'manifest.json').read_text())['images']}
 images=[np.asarray(Image.open(ROOT/sources[c['frame']]['source_path']).convert('RGB')) for c in cases];masks=[maps[c['frame']]==c['mask_index'] for c in cases]
 raw,_,_=probabilities(WEIGHTS/policy['model'],images,masks,['This is a photo of a wall.'])
 context=raw['context-maskpool']['image_features'];gray=raw['gray']['image_features'];weight=np.load(p/'giant_maskpool_calibrated_head.npz')['weight'];text=np.load(p/'full_vocabulary_text.npz')['features'];meta=json.loads((p/'full_vocabulary_text.json').read_text())
 pred,head,margin,veto=classify(context,gray,weight,text,meta,policy)
 metrics=decision_metrics(cases,pred);baseline=decision_metrics(cases,[c['original_label']['excluded_background'] for c in cases]);passed=metrics['background_excluded']/metrics['background_total']>=.9 and metrics['objects_kept']/metrics['objects_total']>=.95
 result={'policy_sha256':hashlib.sha256((p/'보정정책_v4_검증전고정.json').read_bytes()).hexdigest(),'reference_sha256':hashlib.sha256((out/'고정참조판정.json').read_bytes()).hexdigest(),'metrics':metrics,'baseline':baseline,'gate_passed':passed,'dataset_mAP_measured':False,'not_independent_human_ground_truth':True,
 'cases':[{'number':c['number'],'frame':c['frame'],'mask_index':c['mask_index'],'reference':c['reference_note'],'expected_exclude':c['proposed_action']=='exclude','original_exclude':c['original_label']['excluded_background'],'new_exclude':bool(pred[i]),'head_score':float(head[i]),'gray_fg_margin':float(margin[i]),'plane_object_veto':bool(veto[i])} for i,c in enumerate(cases)]}
 np.savez_compressed(out/'evaluated_features.npz',context=context,gray=gray,head=head,margin=margin)
 (out/'최종정책_평가결과.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n');print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
