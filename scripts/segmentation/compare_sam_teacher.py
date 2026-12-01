"""Prompt-free SAM 2.1 tiny proposal pilot on four training-source holdout scenes.

No GT boxes/points are supplied. A fixed 16x16 grid controls CPU cost. This is
not an EntitySeg AP benchmark or a direct local CropFormer comparison.
"""
import hashlib
import json
import time

import numpy as np
import torch
from PIL import Image
from ultralytics.models.sam import SAM2Predictor

from app_detector import AppDetector
from evaluate import DATA, ROOT, decode_gt, mask_ious, matched_count, overlay


class GridSAM2(SAM2Predictor):
    def generate(self, im, *args, **kwargs):
        return super().generate(im, points_stride=16, points_batch_size=16,
                                crop_n_layers=0, conf_thres=.88, stability_score_thresh=.95)


def main():
    torch.set_num_threads(4)
    out=DATA/'round2/sam_teacher'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'report.json').exists():
        raise FileExistsError(out/'report.json')
    labels=json.loads((DATA/'annotation-review/reviewed/partial_labels.json').read_text())
    experiment=json.loads((ROOT/'runs/segmentation-round2/partial-mask-retention-v1/experiment.json').read_text())
    items=[i for i in labels['images'] if i['id'] in experiment['holdout_ids']]
    path=ROOT/'models/annotation-tools/sam2.1_t.pt'
    sam=GridSAM2(overrides=dict(model=str(path),device='cpu',imgsz=1024,conf=.25,
                              verbose=False,save=False,retina_masks=True))
    baseline=AppDetector(ROOT/'models/ObjectSAM-416_640.onnx',.35,'onnx')
    rows=[]
    for item in items:
        rgb=np.asarray(Image.open(item['image_path']).convert('RGB'))
        gt=[decode_gt(a,item['height'],item['width']) for a in item['annotations']]
        started=time.perf_counter()
        result=sam(source=item['image_path'])[0]
        sam_time=time.perf_counter()-started
        masks=(result.masks.data.numpy().astype(bool) if result.masks is not None else
               np.zeros((0,item['height'],item['width']),bool))
        assert masks.shape[1:]==(item['height'],item['width'])
        started=time.perf_counter()
        base_masks=baseline.detect(rgb)['masks']
        baseline_time=time.perf_counter()-started
        row=dict(id=item['id'],gt=len(gt),sam_seconds=sam_time,baseline_seconds=baseline_time)
        for tag,pred in [('sam',masks),('objectsam',base_masks)]:
            iou=mask_ious(pred,gt)
            row[tag]=dict(masks=len(pred),matched50=matched_count(iou,.5),matched75=matched_count(iou,.75))
        rows.append(row)
        panels=[Image.fromarray(rgb),overlay(rgb,gt),overlay(rgb,masks),overlay(rgb,base_masks)]
        canvas=Image.new('RGB',(rgb.shape[1]*2,rgb.shape[0]*2))
        for j,panel in enumerate(panels):
            canvas.paste(panel,((j%2)*rgb.shape[1],(j//2)*rgb.shape[0]))
        canvas.thumbnail((1280,1280))
        canvas.save(out/f"{item['id']:012d}.jpg")
        print(json.dumps(row),flush=True)
    report=dict(model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),model='SAM 2.1 tiny',
        mode='automatic 16x16 grid, no GT prompts, zero crop layers',input_size=1024,
        quality_threshold=.88,stability_threshold=.95,points_batch_size=16,device='cpu',threads=4,
        first_image_includes_setup=True,cropformer_locally_evaluated=False,
        test_used=False,images=len(rows),known_gt=sum(r['gt'] for r in rows),rows=rows,
        totals={tag:{k:sum(r[tag][k] for r in rows) for k in ['masks','matched50','matched75']}
                for tag in ['sam','objectsam']},
        limitations=['Four partially annotated scenes; precision and EntitySeg AP cannot be computed.',
                     'SAM proposals include structures, parts and overlapping masks; need an object/structure policy.',
                     'Different input sizes and full CPU pipelines; not NPU timing.',
                     'Sparse grid pilot does not measure default 32x32 AMG quality.'])
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report['totals']),flush=True)


if __name__=='__main__':
    main()
