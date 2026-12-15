"""Run identical final-project mapping settings for raw/temporal RGB depths."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[3]
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,required=True)
parser.add_argument('--variant',choices=['raw','temporal','consistent','supported','planar'],required=True)
parser.add_argument('--depth-limit',type=float,default=4.)
args=parser.parse_args();out=args.out.resolve()
if not .2 < args.depth_limit <= 10:
    parser.error('--depth-limit must be greater than 0.2 and at most 10 estimated units')
suffix='' if args.depth_limit==4 else f'_depth{args.depth_limit:g}'
stream=out/('iphone_rgb.mmf' if args.variant=='raw' else f'iphone_rgb_{args.variant}.mmf')
memory=out/f'memory_{args.variant}{suffix}'
log=out/f'native_{args.variant}{suffix}.log'
settings=dict(variant=args.variant,stream=str(stream),memory=str(memory),
    every=1,scene_step=2,scene_voxel=.015,minimum_observations=2,
    max_depth=args.depth_limit,points_depth=args.depth_limit,segmentation_cache_shared=True,
    segmentation_model='/home/aaron/ondevice-scene-memory/models/ObjectSAM-416_640.onnx',
    naming_model=str(ROOT/'models/siglip2-base-patch32-256/vision_model.native.onnx'))
cmd=[str(ROOT/'ondevice-rgb/target/dev-fast/ondevice'),'--stream',str(stream),
    '--seg',settings['segmentation_model'],'--embed',settings['naming_model'],
    '--every','1','--no-drop','--threads','none','--scene-step','2','--scene-vox','0.015',
    '--pts-obs','2','--max-depth',str(args.depth_limit),'--pts-depth',str(args.depth_limit),
    '--seg-cache',str(out/'segmentation_cache'),'--out',str(memory)]
env=os.environ.copy();env['RAYON_NUM_THREADS']='4'
env['ORT_DYLIB_PATH']=str(ROOT/'.venv/lib/python3.10/site-packages/onnxruntime/capi/libonnxruntime.so.1.23.2')
(out/f'native_{args.variant}{suffix}_settings.json').write_text(json.dumps(settings,indent=2))
with log.open('w') as f:subprocess.run(cmd,cwd=ROOT/'ondevice-rgb',env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
stats=json.loads(next(s for s in reversed(log.read_text().splitlines()) if s.startswith('{')))
(out/f'native_{args.variant}{suffix}_summary.json').write_text(json.dumps(stats,indent=2))
inputs=json.loads((out/'inputs.json').read_text())
shutil.copyfile(out/'rgb'/inputs['frames'][-1]['name'],memory/'cam.jpg')
view=json.loads((memory/'view.json').read_text())
print(args.variant,'frames',stats['keyframes'],'surface_points',view['scene_points']['submap']['n'],
      'published_object_candidates',len(view['objects']),flush=True)
