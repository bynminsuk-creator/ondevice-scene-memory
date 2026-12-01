"""Export the selected D435 pilot to ONNX on CPU and verify actual-app parity."""
import argparse
import hashlib
import json

import numpy as np
import onnx
from PIL import Image
import torch
from ultralytics import YOLO
from scipy.optimize import linear_sum_assignment

from app_detector import AppDetector
from evaluate import ROOT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(4)
    run=ROOT/'runs/d435/d435-partial-heads-calibrated-v2'
    selection=json.loads((run/'selection.json').read_text())
    source=ROOT/selection['candidate']
    assert hashlib.sha256(source.read_bytes()).hexdigest()==selection['candidate_sha256']
    output=run/'candidate-640.onnx'
    if output.exists() and not args.verify_only:
        raise FileExistsError(output)
    model=YOLO(str(source)).model.float().eval()
    head=model.model[-1]
    head.end2end=True
    head.export=True
    head.format='onnx'
    input=torch.zeros(1,3,640,640)
    with torch.no_grad():
        model(input)
    if not args.verify_only:
        torch.onnx.export(model,(input,),str(output),dynamo=False,opset_version=18,
                          input_names=['images'],output_names=['output0','output1'])
    onnx.checker.check_model(onnx.load(output))
    app=AppDetector(output,.1,'onnx')
    manifest=json.loads((ROOT/'data/d435-training/manifest.json').read_text())
    examples=[i for i in manifest['images'] if i['split']=='val'][:5]
    errors=[]
    for item in examples:
        rgb=np.asarray(Image.open(ROOT/item['image_path']).convert('RGB'))
        x,_=app.preprocess(rgb)
        with torch.no_grad():
            expected=model(torch.from_numpy(x))
        actual=app.infer(x)
        # Tiny numerical differences can swap TopK rows with nearly tied scores.
        # Match the boxes used by the app (conf>=.1), instead of requiring row order.
        a=expected[0].numpy()[0];b=actual[0][0]
        a=a[a[:,4]>=.1];b=b[b[:,4]>=.1]
        assert len(a)==len(b)
        distances=np.max(np.abs(a[:,None,:4]-b[None,:,:4]),axis=2)
        ai,bi=linear_sum_assignment(distances)
        np.testing.assert_allclose(a[ai],b[bi],rtol=2e-3,atol=2e-3)
        np.testing.assert_allclose(expected[1].numpy(),actual[1],rtol=2e-3,atol=2e-3)
        errors.append([float(np.max(np.abs(a[ai]-b[bi]))) if len(a) else 0.,
                       float(np.max(np.abs(expected[1].numpy()-actual[1])))])
        app.detect(rgb)
    report=dict(checkpoint=str(source.relative_to(ROOT)),checkpoint_sha256=selection['candidate_sha256'],
        onnx=str(output.relative_to(ROOT)),onnx_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        output_shapes=[o.shape for o in app.session.get_outputs()],onnx_torch_max_abs_errors=errors,
        detection_comparison='conf>=0.1, Hungarian box matching tolerates TopK tie ordering',
        app_decoder_smoke_images=len(examples),board_compiled=False,adopted=False)
    (run/'export.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
