"""Frozen SigLIP2 vision features with a calibrated keep/exclude head.

A small head is fitted on AI-reviewed *training-frame* mask semantics. This is
not unchanged zero-shot SigLIP2 and is not independent human ground truth.
"""
import gc,json,time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel,AutoProcessor
from label_siglip2 import crop_of,mask_pool
from probe_label_revision import context_crop

class SiglipRevisionGate:
 def __init__(self,policy_dir,batch=16):
  self.root=Path(policy_dir);self.policy=json.loads((self.root/'선택입력_정책고정.json').read_text());self.cw=self.policy['context_weight'];self.batch=batch
  torch.set_num_threads(4)
  model_dir=Path('/home/aaron/ObjectSAM/weights')/self.policy['model']
  self.processor=AutoProcessor.from_pretrained(model_dir,local_files_only=True,use_fast=False)
  self.model=AutoModel.from_pretrained(model_dir,dtype=torch.float16,local_files_only=True).eval().cuda()
  del self.model.text_model;gc.collect();torch.cuda.empty_cache()
  self.weight=np.load(self.root/'selected_view_head.npz')['weight'];self.text=np.load(self.root/'full_vocabulary_text.npz')['features'];self.meta=json.loads((self.root/'full_vocabulary_text.json').read_text())
  self.size=self.model.config.vision_config.image_size;self.patch=self.model.config.vision_config.patch_size

 def infer(self,images,masks):
  if not masks:return []
  began=time.perf_counter();features={}
  for mode,enabled in [('gray',self.cw<1.),('context',self.cw>0.)]:
   if not enabled:continue
   if mode=='gray':crops=[crop_of(im,m) for im,m in zip(images,masks)]
   else:
    pairs=[context_crop(im,m,self.size,self.patch) for im,m in zip(images,masks)];crops=[p[0] for p in pairs];coverage=np.stack([p[1] for p in pairs])
   values=[]
   with torch.inference_mode():
    for offset in range(0,len(crops),self.batch):
     data=self.processor(images=crops[offset:offset+self.batch],input_data_format='channels_last',return_tensors='pt').to('cuda')
     if mode=='gray':f=self.model.get_image_features(pixel_values=data['pixel_values'].half())
     else:
      v=self.model.vision_model(pixel_values=data['pixel_values'].half());weights=torch.from_numpy(coverage[offset:offset+self.batch]).cuda()
      f=mask_pool(self.model.vision_model.head,v.last_hidden_state,weights)
     values.append(torch.nn.functional.normalize(f.float(),dim=-1).cpu().numpy())
   features[mode]=np.concatenate(values)
  base=features['context'] if self.cw>0 else features['gray'];zero=np.zeros_like(base)
  combined=np.concatenate([features.get('gray',zero)*np.sqrt(1-self.cw),features.get('context',zero)*np.sqrt(self.cw)],axis=1)
  score=combined@self.weight;sim=base@self.text.T
  group_scores=np.stack([sim[:,g['indices']].max(1) for g in self.meta['foreground_groups']],axis=1)
  bg_scores=np.stack([sim[:,:5].max(1),sim[:,5:7].max(1),sim[:,7:17].max(1)],axis=1)
  names_fg=[g['name'] for g in self.meta['foreground_groups']];names_bg=['wall','ceiling','floor'];result=[]
  for i,s in enumerate(score):
   bg=bool(s>self.policy['threshold']);values=bg_scores[i] if bg else group_scores[i];names=names_bg if bg else names_fg;order=np.argsort(values)[::-1]
   result.append({'name':names[int(order[0])],'excluded_background':bg,'head_score':float(s),'cosine_similarity':float(values[order[0]]),'runner_up':names[int(order[1])],'margin':float(values[order[0]]-values[order[1]])})
  self.last_seconds=time.perf_counter()-began
  return result
