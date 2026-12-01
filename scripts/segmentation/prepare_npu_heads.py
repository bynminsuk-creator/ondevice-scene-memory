"""Prepare class-agnostic YOLO26 heads for the project's DX-COM 2.4.1 path.

Extract ONNX heads, compare production Rust head decoding against complete
ONNX, and write a train-only calibration configuration. Does not compile dxnn
or claim NPU accuracy/latency; sixteen images are a smoke calibration packet.
"""
import ctypes as ct
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
from scipy.optimize import linear_sum_assignment

from app_detector import AppDetector
from evaluate import DATA, ROOT


def main():
    out=DATA/'round2/npu'
    out.mkdir(parents=True,exist_ok=True)
    source=ROOT/'scripts/segmentation/npu_heads_bridge.rs'
    local=DATA/'rust-local/usr/bin/rustc'
    compiler=Path(shutil.which('rustc')) if shutil.which('rustc') else local
    env=os.environ.copy()
    if compiler==local:
        env['LD_LIBRARY_PATH']=str(DATA/'rust-local/usr/lib/x86_64-linux-gnu')+':'+env.get('LD_LIBRARY_PATH','')
    library=out/'libnpu_heads.so'
    subprocess.run([str(compiler),'--edition=2021','--crate-type','cdylib','-O',str(source),'-o',str(library)],check=True,env=env)
    bridge=ct.CDLL(str(library))
    f32p=ct.POINTER(ct.c_float)
    bridge.production_heads_to_det.argtypes=[f32p,ct.c_size_t,ct.POINTER(ct.c_size_t),ct.c_float,f32p]
    bridge.production_heads_to_det.restype=ct.c_size_t
    inputs=AppDetector(ROOT/'models/ObjectSAM-416_640.onnx',.1,'onnx')
    items=[i for i in json.loads((DATA/'manifest.json').read_text())['images'] if i['split']=='dev'][:5]
    report=dict(dxnn_compiled=False,board_measured=False,expected_dxcom='2.4.1 (project DXRT 3.4 path)',
        seg_source_sha256=hashlib.sha256((ROOT/'pipeline/src/seg.rs').read_bytes()).hexdigest(),
        bridge_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),models={})
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=4
    for tag,path in [('baseline',ROOT/'models/ObjectSAM-416_640.onnx'),
                     ('candidate',ROOT/'runs/segmentation-round2/partial-mask-retention-v1/last.onnx')]:
        model=onnx.load(path)
        outputs=[]
        for level in range(3):
            for component in [2,3,4]:
                suffix=f'/one2one_cv{component}.{level}.2/Conv'
                matches=[n for n in model.graph.node if n.op_type=='Conv' and n.name.endswith(suffix)]
                assert len(matches)==1,(suffix,len(matches))
                outputs.append(matches[0].output[0])
        outputs.append(model.graph.output[1].name)
        dest=out/f'{tag}-heads.onnx'
        onnx.utils.extract_model(str(path),str(dest),[model.graph.input[0].name],outputs)
        cut=onnx.load(dest)
        onnx.checker.check_model(cut)
        assert 'TopK' not in {n.op_type for n in cut.graph.node}
        session=ort.InferenceSession(str(dest),sess_options=opts,providers=['CPUExecutionProvider'])
        full=ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
        errors=[]
        for item in items:
            rgb=np.asarray(Image.open(DATA/'images'/item['file_name']).convert('RGB'))
            x,_=inputs.preprocess(rgb)
            heads=session.run(None,{'images':x})
            expected,proto=full.run(None,{'images':x})
            offsets=np.array([0]+list(np.cumsum([a.size for a in heads[:8]])),dtype=np.uintp)
            buf=np.ascontiguousarray(np.concatenate([a.flatten() for a in heads[:9]]),dtype=np.float32)
            decoded=np.empty((300,38),np.float32)
            count=bridge.production_heads_to_det(buf.ctypes.data_as(f32p),buf.size,
                offsets.ctypes.data_as(ct.POINTER(ct.c_size_t)),.1,decoded.ctypes.data_as(f32p))
            decoded=decoded[:count]
            expected=expected[0][expected[0,:,4]>=.1]
            assert len(decoded)==len(expected)
            # Match by box coordinates to tolerate top-k tie ordering.
            distances=np.max(np.abs(expected[:,None,:4]-decoded[None,:,:4]),axis=2)
            a,b=linear_sum_assignment(distances)
            np.testing.assert_allclose(expected[a],decoded[b],rtol=2e-4,atol=2e-3)
            np.testing.assert_allclose(proto,heads[9],rtol=2e-4,atol=2e-3)
            errors.append(float(np.max(np.abs(expected[a]-decoded[b]))) if len(a) else 0.)
        report['models'][tag]=dict(path=str(dest.relative_to(ROOT)),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),output_shapes=[o.shape for o in session.get_outputs()],
            topk_removed=True,production_rust_parity_images=len(items),max_abs_errors=errors)
    exp=json.loads((ROOT/'runs/segmentation-round2/partial-mask-retention-v1/experiment.json').read_text())
    labels=json.loads((DATA/'annotation-review/reviewed/partial_labels.json').read_text())
    calibration=out/'calibration-train16'
    calibration.mkdir(exist_ok=True)
    for item in labels['images']:
        if item['id'] in exp['train_ids']:
            shutil.copy2(item['image_path'],calibration/item['file_name'])
    assert len(list(calibration.glob('*.jpg')))==16
    config=dict(inputs={'images':[1,3,640,640]},calibration_num=16,calibration_method='ema',
        default_loader=dict(dataset_path=str(calibration),file_extensions=['jpg'],preprocessings=[
            {'resize':{'mode':'pad','size':640,'pad_location':'edge','pad_value':[114,114,114]}},
            {'div':{'x':255.}}, {'convertColor':{'form':'BGR2RGB'}},
            {'transpose':{'axis':[2,0,1]}},{'expandDim':{'axis':0}}]))
    (out/'calibration-smoke.json').write_text(json.dumps(config,indent=2))
    report.update(calibration_images=16,calibration_uses_dev_or_test=False,
        calibration_ready_for_production=False,reason='Expand to representative camera frames before production quantization.')
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
