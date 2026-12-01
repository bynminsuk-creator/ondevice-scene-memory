"""Inference with the actual app's Rust preprocessor and mask decoder.

The ONNX backend consumes the verified deployment release. The Torch backend
consumes its released training checkpoint and must be compared before use.
"""
import ctypes as ct
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


class AppDetector:
    def __init__(self, model_path, conf_th=.1, backend='onnx'):
        self.S = 640
        self.conf_th = conf_th
        self.backend = backend
        self.model_path = Path(model_path)
        build = json.loads((ROOT / 'data/segmentation/app_bridge_build.json').read_text())
        for key, filename in [('seg_source_sha256', 'pipeline/src/seg.rs'),
                              ('bridge_source_sha256', 'scripts/segmentation/app_bridge.rs'),
                              ('library_sha256', 'data/segmentation/libapp_seg.so')]:
            if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != build[key]:
                raise ValueError('Stale Rust bridge; rerun build_bridge.py')
        self.lib = ct.CDLL(str(ROOT / 'data/segmentation/libapp_seg.so'))
        u8p, f32p, i32p = ct.POINTER(ct.c_uint8), ct.POINTER(ct.c_float), ct.POINTER(ct.c_int32)
        self.lib.app_letterbox.argtypes = [u8p, ct.c_size_t, ct.c_size_t, u8p, f32p]
        self.lib.app_letterbox.restype = None
        self.lib.app_decode.argtypes = [f32p, ct.c_size_t, f32p] + [ct.c_size_t] * 5 + [f32p, ct.c_float, u8p, i32p, f32p]
        self.lib.app_decode.restype = ct.c_size_t
        self.metadata = {
            'decoder': 'actual pipeline/src/seg.rs via evaluation-only Rust C bridge',
            'seg_source_sha256': hashlib.sha256((ROOT / 'pipeline/src/seg.rs').read_bytes()).hexdigest(),
            'backend': backend, 'confidence_comparison': '>=', 'minimum_area_filter': False,
            'limitations': 'Frame segmentation only; excludes 3D fragment filtering and object merging.',
        }
        if backend == 'onnx':
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = 4
            self.session = ort.InferenceSession(str(model_path), sess_options=options, providers=['CPUExecutionProvider'])
            if self.session.get_inputs()[0].shape != [1, 3, 640, 640]:
                raise ValueError('App expects a static 640 RGB input')
            self.metadata['onnx_metadata'] = self.session.get_modelmeta().custom_metadata_map
        elif backend == 'torch':
            import torch
            from ultralytics import YOLO
            if not torch.cuda.is_available():
                raise RuntimeError('Torch app evaluation requires CUDA; use .venv-gpu')
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
            self.model = YOLO(str(model_path)).model.float().eval()
            self.model.model[-1].end2end = True
            self.model.fuse(verbose=False)
            self.model.cuda()
            head = self.model.model[-1]
            head.export, head.format = True, 'onnx'
        else:
            raise ValueError(backend)

    def preprocess(self, rgb):
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        h, w = rgb.shape[:2]
        padded = np.empty((640, 640, 3), dtype=np.uint8)
        geometry = np.empty(3, dtype=np.float32)
        self.lib.app_letterbox(rgb.ctypes.data_as(ct.POINTER(ct.c_uint8)), w, h,
                              padded.ctypes.data_as(ct.POINTER(ct.c_uint8)),
                              geometry.ctypes.data_as(ct.POINTER(ct.c_float)))
        # Same f32 pixel lookup/division as app's nchw_f32.
        tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255)
        return tensor, geometry

    def infer(self, tensor):
        if self.backend == 'onnx':
            return self.session.run(None, {self.session.get_inputs()[0].name: tensor})
        import torch
        with torch.inference_mode():
            output = self.model(torch.from_numpy(tensor).cuda())
            return [t.float().cpu().numpy() for t in output]

    def detect(self, rgb):
        h, w = rgb.shape[:2]
        tensor, geometry = self.preprocess(rgb)
        raw_det, raw_proto = self.infer(tensor)
        detections = np.ascontiguousarray(raw_det[0], dtype=np.float32)
        proto = np.ascontiguousarray(raw_proto[0], dtype=np.float32)
        if detections.ndim != 2 or detections.shape[1] != 38 or proto.shape != (32, 160, 160):
            raise ValueError(f'Wrong output layout: {detections.shape}, {proto.shape}')
        if not np.isfinite(detections).all() or not np.isfinite(proto).all():
            raise ValueError('Nonfinite model output')
        # Filter only by score; there is no NMS or area pruning in this app decoder.
        detections = np.ascontiguousarray(detections[detections[:, 4] >= self.conf_th])
        if len(detections) and (detections[:, 5] != 0).any():
            raise ValueError('Expected a single object class')
        masks = np.empty((len(detections), h, w), dtype=np.uint8)
        boxes = np.empty((len(detections), 4), dtype=np.int32)
        scores = np.empty(len(detections), dtype=np.float32)
        f32p, u8p, i32p = ct.POINTER(ct.c_float), ct.POINTER(ct.c_uint8), ct.POINTER(ct.c_int32)
        count = self.lib.app_decode(detections.ctypes.data_as(f32p), len(detections), proto.ctypes.data_as(f32p),
                    32, 160, 160, w, h, geometry.ctypes.data_as(f32p), self.conf_th,
                    masks.ctypes.data_as(u8p), boxes.ctypes.data_as(i32p), scores.ctypes.data_as(f32p))
        return {'masks': masks[:count].astype(bool), 'box': boxes[:count], 'score': scores[:count]}
