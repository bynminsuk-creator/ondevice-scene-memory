"""Test mask conditioning inside SigLIP2 self-attention, not only final pooling."""
import gc,json,time,datetime
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from transformers import AutoModel,AutoProcessor
from probe_label_revision import ROOT,DATA,WEIGHTS,context_crop,decision_metrics
from fit_expanded_revision import fit_head
import sys
sys.path.insert(0,'/home/aaron/ObjectSAM/pytools');import ftl


def strict_pool(head,hidden,coverage):
 bias=torch.where(coverage>0,coverage.log(),-torch.inf).to(hidden.dtype)
 probe=head.probe.repeat(len(hidden),1,1)
 pooled=head.attention(probe,hidden,hidden,attn_mask=bias[:,None,:].repeat_interleave(head.attention.num_heads,dim=0))[0]
 return (pooled+head.mlp(head.layernorm(pooled)))[:,0]


def masked_forward(vision,pixels,coverage):
 hidden=vision.embeddings(pixels)
 bias=torch.where(coverage>0,coverage.log(),-torch.inf).to(hidden.dtype)[:,None,None,:]
 encoded=vision.encoder(inputs_embeds=hidden,attention_mask=bias).last_hidden_state
 hidden=vision.post_layernorm(encoded)
 return strict_pool(vision.head,hidden,coverage)


def main():
 p=DATA/'label-revision-20261207-v1';out=p/'encoder-mask-v2';out.mkdir(exist_ok=False)
 policy=json.loads((p/'확장보정_정책고정.json').read_text());rows=[{'set':'calibration',**c} for c in policy['cases']]
 for name in ['fresh-diagnostic','fresh-diagnostic-v2','fresh-diagnostic-v3']:
  f=p/name/'고정참조판정.json'
  if f.exists():rows += [{'set':name,**c} for c in json.loads(f.read_text())['cases'] if c['proposed_action']!='needs_review']
 sources={x['id']:x for x in json.loads((DATA/'manifest.json').read_text())['images']};ids={c['frame'] for c in rows};maps={r['id']:ftl.idmap(r) for r in ftl.read(str(DATA/'classroom.ftl')) if r['id'] in ids}
 inputs=[];covers=[]
 for c in rows:
  rgb=np.asarray(Image.open(ROOT/sources[c['frame']]['source_path']).convert('RGB'));im,cov=context_crop(rgb,maps[c['frame']]==c['mask_index'],384,16);inputs.append(im);covers.append(cov)
 model=AutoModel.from_pretrained(WEIGHTS/'siglip2-giant-opt-patch16-384',dtype=torch.float16,local_files_only=True).eval().cuda();proc=AutoProcessor.from_pretrained(WEIGHTS/'siglip2-giant-opt-patch16-384',local_files_only=True,use_fast=False);del model.text_model;gc.collect();torch.cuda.empty_cache();vision=model.vision_model
 features=[];start=time.perf_counter()
 with torch.inference_mode():
  for offset in range(0,len(inputs),8):
   pix=proc(images=inputs[offset:offset+8],input_data_format='channels_last',return_tensors='pt')['pixel_values'].cuda().half();cov=torch.from_numpy(np.stack(covers[offset:offset+8])).cuda()
   f=masked_forward(vision,pix,cov);features.append(torch.nn.functional.normalize(f.float(),dim=-1).cpu().numpy())
   if offset==0:
    ones=torch.ones_like(cov);native=vision(pixel_values=pix).pooler_output;unmasked=masked_forward(vision,pix,ones)
    parity_half=float((unmasked-native).abs().max())
    # A float mask changes SDPA/MHA kernels. Check semantic parity using
    # float32 math attention rather than requiring FP16 kernel bit parity.
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    fastpath=torch.backends.mha.get_fastpath_enabled();torch.backends.mha.set_fastpath_enabled(False)
    vision.float()
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
     native32=vision(pixel_values=pix[:1].float()).pooler_output
     unmasked32=masked_forward(vision,pix[:1].float(),ones[:1])
    torch.testing.assert_close(unmasked32,native32,rtol=1e-4,atol=1e-4)
    parity=float((unmasked32-native32).abs().max())
    vision.half();torch.backends.mha.set_fastpath_enabled(fastpath);torch.cuda.empty_cache()
    # Alter only fully outside-mask tokens, holding foreground tokens unchanged.
    h=vision.embeddings(pix[:1]);c=cov[:1];changed=h.clone();changed[c==0]=0
    def run(h,masked):
     bias=torch.where(c>0,c.log(),-torch.inf).to(h.dtype)[:,None,None,:] if masked else None
     hh=vision.post_layernorm(vision.encoder(inputs_embeds=h,attention_mask=bias).last_hidden_state)
     return torch.nn.functional.normalize(strict_pool(vision.head,hh,c).float(),dim=-1)
    causal={}
    for masked in [False,True]:
     a=run(h,masked);b=run(changed,masked);causal[str(masked)]=float((a-b).norm())
   print('features',min(offset+8,len(inputs)),'/',len(inputs),flush=True)
 features=np.concatenate(features);np.savez_compressed(out/'features.npz',features=features)
 (out/'cases.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False)+'\n')
 n=len(policy['cases']);f=features[:n];y=np.array([1. if c['proposed_action']=='exclude' else -1. for c in rows[:n]]);groups=np.array([c['frame'] for c in rows[:n]]);tf=np.load(p/'full_vocabulary_text.npz')['features'];candidates=[]
 for lam in [.01,.1,1.]:
  for alpha in [0.,.1,1.]:
   pred=np.zeros(n)
   for g in set(groups):
    tr=groups!=g;te=~tr;pred[te]=f[te]@fit_head(f[tr],y[tr],tf,17,lam,alpha)
   m=decision_metrics(rows[:n],pred>0);candidates.append({'lambda':lam,'language_weight':alpha,'lofo':m})
 candidates.sort(key=lambda c:(-c['lofo']['balanced_accuracy'],-c['lofo']['correct'],-c['language_weight'],-c['lambda']))
 selected=candidates[0];w=fit_head(f,y,tf,17,selected['lambda'],selected['language_weight']);np.savez_compressed(out/'head.npz',weight=w)
 results={'selected':selected,'encoder_mask':'log coverage bias in every transformer self-attention and exact final MAP mask','unmasked_float32_math_parity_max_abs':parity,'unmasked_fp16_kernel_max_abs':parity_half,'outside_token_intervention_feature_L2':causal,'seconds':time.perf_counter()-start,'prospective_gate':{'background_recall_min':.9,'object_retention_min':.95},'frozen_at':datetime.datetime.now().astimezone().isoformat(),'development':{}}
 scores=features@w
 for name in ['calibration','fresh-diagnostic','fresh-diagnostic-v2','fresh-diagnostic-v3']:
  ix=[i for i,c in enumerate(rows) if c['set']==name]
  if not ix:continue
  cc=[rows[i] for i in ix];pred=scores[ix]>0
  results['development'][name]={'metrics':decision_metrics(cc,pred),'errors':[{'number':c['number'],'frame':c['frame'],'expected':c['proposed_action'],'score':float(scores[ix[j]])} for j,c in enumerate(cc) if pred[j]!=(c['proposed_action']=='exclude')]}
 (out/'results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n');print(json.dumps(results,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
