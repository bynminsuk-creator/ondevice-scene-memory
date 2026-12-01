"""Export the same official v1.0 checkpoint at 416/640, without retraining.

Raw outputs, no end-to-end selection: both sizes use identical external NMS.
"""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'models/original-v1/ObjectSAM-416.pt'
EXPECTED_SHA256 = '2917144d060151f6ac0a7b7dcfeb55e4ee98148c51befb09bb8438ba028a5dd4'


def main():
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError('Checkpoint does not match the official v1.0 release digest')
    import onnxruntime as ort
    report = {'checkpoint_sha256': digest, 'retrained': False,
              'versions': {n: importlib.metadata.version(n) for n in ['torch', 'ultralytics', 'onnx', 'onnxslim']},
              'exports': []}
    for size in [416, 640]:
        dest = ROOT / f'models/original-v1/exported-{size}'
        dest.mkdir(parents=True, exist_ok=True)
        checkpoint = dest / 'ObjectSAM.pt'
        shutil.copyfile(SOURCE, checkpoint)
        model = YOLO(str(checkpoint))
        exported = Path(model.export(format='onnx', imgsz=size, opset=13, simplify=True,
                                     dynamic=False, end2end=False, device='cpu', batch=1))
        session = ort.InferenceSession(str(exported), providers=['CPUExecutionProvider'])
        shapes = [x.shape for x in session.get_outputs()]
        expected = [[1, 37, sum((size // s)**2 for s in [8, 16, 32])], [1, 32, size // 4, size // 4]]
        if shapes != expected:
            raise ValueError(f'Unexpected output layout {shapes}; expected raw outputs {expected}')
        report['exports'].append({'size': size, 'path': str(exported.relative_to(ROOT)),
                                  'sha256': hashlib.sha256(exported.read_bytes()).hexdigest(), 'outputs': shapes})
    output = ROOT / 'data/segmentation/export_sizes.json'
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
