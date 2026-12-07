"""Prepare a previously unused diagnostic sample before testing a revised policy."""
from pathlib import Path
import json,sys,hashlib,datetime
import argparse
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2];DATA=ROOT/'data/classroom-cropformer-siglip2'
sys.path.insert(0,'/home/aaron/ObjectSAM/pytools');import ftl
from audit_labels import card,FONT

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--name',default='fresh-diagnostic');ap.add_argument('--frames',type=int,nargs='+',default=[2705,2891,3010,3235,3465,3650]);args=ap.parse_args()
 out=DATA/'label-revision-20261207-v1'/args.name;out.mkdir(exist_ok=False)
 (out/'cases').mkdir();(out/'overview').mkdir()
 frames=args.frames
 manifest={x['id']:x for x in json.loads((DATA/'manifest.json').read_text())['images']}
 samples={x['id']:x for x in json.loads((DATA/'labeled-b32-gray/samples.json').read_text())['images']}
 rows={}
 for line in (DATA/'labeled-b32-gray/labels.jsonl').open():
  r=json.loads(line)
  if r['id'] in frames:rows[r['id']]=r
 selected=[]
 for frame in frames:
  labs=[x for x in rows[frame]['labels'] if x['teacher_score']>=.5]
  chosen=sorted(labs,key=lambda x:-x['area'])[:4]
  for name in ['monitor','chair']:
   candidates=sorted([x for x in labs if x['name']==name],key=lambda x:-x['area'])
   if candidates and candidates[0]['mask_index'] not in {x['mask_index'] for x in chosen}:chosen.append(candidates[0])
  for lab in chosen:selected.append({'number':len(selected)+1,'frame':frame,'mask_index':lab['mask_index'],'original_label':lab,'split':samples[frame]['split'],'reference_action':'pending'})
 plan={'frozen_at':datetime.datetime.now().astimezone().isoformat(),'source_frames':frames,'selection':'top four area teacher-confident masks, plus largest previously named monitor/chair if absent','known_before_candidate_inference':True,'independent_human_ground_truth':False,'new_capture':False,'cases':selected}
 (out/'selection.json').write_text(json.dumps(plan,indent=2)+'\n')
 maps={r['id']:ftl.idmap(r) for r in ftl.read(str(DATA/'classroom.ftl')) if r['id'] in frames}
 for frame in frames:
  rgb=np.asarray(Image.open(ROOT/manifest[frame]['source_path']).convert('RGB'));items=[x for x in selected if x['frame']==frame]
  sheet=Image.new('RGB',(1200,428*len(items)),'white')
  for i,item in enumerate(items):
   lab={**item['original_label'],'name':'[판정 전]','excluded_background':False}
   im=card(rgb,maps[frame]==item['mask_index'],lab,{**manifest[frame],'split':item['split']},item['number'])
   draw=ImageDraw.Draw(im);draw.rectangle((640,0,1280,40),fill='#f5f6fa');draw.text((648,7),f"선택 마스크 {item['mask_index']} · 원래 이름/제외 판정 숨김",font=ImageFont.truetype(FONT,18),fill='#17233d')
   draw.rectangle((0,523,1600,570),fill='#f5f6fa');draw.text((10,532),'선택 영역이 물체인지 벽·바닥·천장인지 원본으로 판정합니다. 청록색은 판정 결과가 아닙니다.',font=ImageFont.truetype(FONT,17),fill='#17233d')
   im.save(out/'cases'/f"{item['number']:02d}_{frame}_m{item['mask_index']}.jpg",quality=94)
   sheet.paste(im.resize((1200,428),Image.Resampling.LANCZOS),(0,i*428))
  sheet.save(out/'overview'/f'{frame}.jpg',quality=95)
 print([(x['number'],x['frame'],x['mask_index']) for x in selected],flush=True)

if __name__=='__main__':main()
