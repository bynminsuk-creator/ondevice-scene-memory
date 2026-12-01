"""Check CUDA computation, gradients, torchvision NMS and ObjectSAM inference.

Does not update or save model weights. Run from the GPU virtual environment.
"""
import hashlib
import json
from pathlib import Path
import torch
import torchvision
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: check nvidia-smi and use .venv-gpu/bin/python')
    props = torch.cuda.get_device_properties(0)
    # Tiny numerical checks, no stress test or training-data use.
    layer = torch.nn.Conv2d(3, 8, 3, padding=1).cuda()
    x = torch.randn(1, 3, 64, 64, device='cuda', requires_grad=True)
    loss = layer(x).square().mean()
    loss.backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(layer.weight.grad).all()
    boxes = torch.tensor([[0., 0., 10., 10.], [0., 0., 10., 10.]], device='cuda')
    keep = torchvision.ops.nms(boxes, torch.tensor([.9, .8], device='cuda'), .7)
    assert keep.tolist() == [0]

    model_path = ROOT / 'models/original-v1/ObjectSAM-416.pt'
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if digest != '2917144d060151f6ac0a7b7dcfeb55e4ee98148c51befb09bb8438ba028a5dd4':
        raise ValueError('Checkpoint digest differs from the official v1.0 release')
    manifest = json.loads((ROOT / 'data/segmentation/manifest.json').read_text())
    dev_image = next(i for i in manifest['images'] if i['split'] == 'dev')
    image = ROOT / 'data/segmentation/images' / dev_image['file_name']
    model = YOLO(str(model_path))
    result = model.predict(str(image), imgsz=640, device=0, conf=.35,
                           retina_masks=True, verbose=False)[0]
    assert model.predictor.device.type == 'cuda'
    assert result.boxes.data.is_cuda and torch.isfinite(result.boxes.data).all()
    if result.masks is not None:
        assert result.masks.data.is_cuda
    torch.cuda.synchronize()
    report = {
        'gpu': props.name, 'vram_bytes': props.total_memory,
        'compute_capability': list(torch.cuda.get_device_capability(0)),
        'torch': torch.__version__, 'torchvision': torchvision.__version__,
        'cuda_runtime': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
        'cuda_available': True, 'conv_backward_passed': True, 'torchvision_cuda_nms_passed': True,
        'objectsam_cuda_inference_passed': True, 'model_sha256': digest,
        'image': str(image.relative_to(ROOT)), 'inference_size': 640,
        'detections': len(result.boxes),
        'max_cuda_allocated_bytes': torch.cuda.max_memory_allocated(0),
        'weights_updated': False,
        'limitation': 'GPU execution check, not accuracy evaluation, app parity or a sustained training test.',
    }
    output = ROOT / 'data/segmentation/gpu-check.json'
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
