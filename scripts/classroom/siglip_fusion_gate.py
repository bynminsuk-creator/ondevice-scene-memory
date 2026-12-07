"""Frozen region/texture SigLIP2 ensemble for revised classroom mask labels."""
import gc,json,time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel,AutoProcessor
from label_siglip2 import mask_pool
from probe_label_revision import context_crop
from probe_interior_views import interior_crop

class SiglipFusionGate:
 def __init__(self,policy_dir,batch=16):
  self.root=Path(policy_dir);self.policy=json.loads((self.root/'final_candidate_policy.json').read_text());self.batch=batch
  torch.set_num_threads(4)
  path=Path('/home/aaron/ObjectSAM/weights')/self.policy['model']
  self.processor=AutoProcessor.from_pretrained(path,local_files_only=True,use_fast=False)
  self.model=AutoModel.from_pretrained(path,dtype=torch.float16,local_files_only=True).eval().cuda()
  del self.model.text_model;gc.collect();torch.cuda.empty_cache()
  self.context_weight=np.load(self.root/'expanded_head.npz')['weight'];self.interior_weight=np.load(self.root/'interior-views-v2/head.npz')['weight']
  self.text=np.load(self.root/'full_vocabulary_text.npz')['features'];self.meta=json.loads((self.root/'full_vocabulary_text.json').read_text())

 def infer(self,images,masks):
  if not masks:return []
  began=time.perf_counter();features={};locations=[]
  for view in ['context','interior']:
   if view=='context':
    pairs=[context_crop(im,m,384,16) for im,m in zip(images,masks)];crops=[p[0] for p in pairs];coverage=np.stack([p[1] for p in pairs])
   else:
    pairs=[interior_crop(im,m) for im,m in zip(images,masks)];crops=[p[0] for p in pairs];locations=[p[1] for p in pairs]
   values=[]
   with torch.inference_mode():
    for offset in range(0,len(crops),self.batch):
     pixels=self.processor(images=crops[offset:offset+self.batch],input_data_format='channels_last',return_tensors='pt')['pixel_values'].cuda().half()
     if view=='context':
      v=self.model.vision_model(pixel_values=pixels);f=mask_pool(self.model.vision_model.head,v.last_hidden_state,torch.from_numpy(coverage[offset:offset+self.batch]).cuda())
     else:f=self.model.get_image_features(pixel_values=pixels)
     values.append(torch.nn.functional.normalize(f.float(),dim=-1).cpu().numpy())
   features[view]=np.concatenate(values)
  region=features['context']@self.context_weight;texture=features['interior']@self.interior_weight;cw=self.policy['context_weight'];score=cw*region+(1-cw)*texture
  sim=features['context']@self.text.T;fg=np.stack([sim[:,g['indices']].max(1) for g in self.meta['foreground_groups']],axis=1)
  bg=np.stack([sim[:,:5].max(1),sim[:,5:7].max(1),sim[:,7:17].max(1)],axis=1);names_fg=[g['name'] for g in self.meta['foreground_groups']];names_bg=['wall','ceiling','floor'];results=[]
  for i,s in enumerate(score):
   excluded=bool(s>self.policy['threshold']);values=bg[i] if excluded else fg[i];names=names_bg if excluded else names_fg;order=np.argsort(values)[::-1]
   results.append({'name':names[int(order[0])],'excluded_background':excluded,'head_score':float(s),'context_score':float(region[i]),'interior_score':float(texture[i]),'interior_crop':locations[i],
    'cosine_similarity':float(values[order[0]]),'runner_up':names[int(order[1])],'margin':float(values[order[0]]-values[order[1]])})
  self.last_features=features;self.last_seconds=time.perf_counter()-began
  return results
