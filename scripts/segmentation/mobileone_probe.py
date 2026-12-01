"""MobileOne S0/S1 feature-backbone and YOLO26 neck compatibility probe.

Independent feature-only implementation of the published MobileOne topology:
https://github.com/apple-aiml-research/ml-mobileone . No pretrained MobileOne
weights are available here. Random-weight checks establish shapes, branch-fusion
parity and exportability, NEVER segmentation accuracy or DX-M1 performance.
"""
import copy
import json
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.nn.utils import fuse_conv_bn_eval
from ultralytics import YOLO

from evaluate import DATA, ROOT


class RepBlock(nn.Module):
    def __init__(self, cin, cout, kernel, stride=1, groups=1, branches=1):
        super().__init__()
        self.spec = (cin, cout, kernel, stride, groups)
        def branch(k):
            return nn.Sequential(nn.Conv2d(cin, cout, k, stride, k//2, groups=groups, bias=False),
                                 nn.BatchNorm2d(cout))
        self.branches = nn.ModuleList([branch(kernel) for _ in range(branches)])
        self.scale = branch(1) if kernel == 3 else None
        self.skip = nn.BatchNorm2d(cin) if cin == cout and stride == 1 else None
        self.relu = nn.ReLU()

    def forward(self, x):
        if hasattr(self, 'fused'):
            return self.relu(self.fused(x))
        y = sum(b(x) for b in self.branches)
        if self.scale is not None:
            y = y + self.scale(x)
        if self.skip is not None:
            y = y + self.skip(x)
        return self.relu(y)

    @torch.no_grad()
    def fuse(self):
        cin, cout, kernel, stride, groups = self.spec
        conv = nn.Conv2d(cin, cout, kernel, stride, kernel//2, groups=groups)
        conv.weight.zero_()
        conv.bias.zero_()
        for b in self.branches:
            fused = fuse_conv_bn_eval(b[0], b[1])
            conv.weight.add_(fused.weight)
            conv.bias.add_(fused.bias)
        if self.scale is not None:
            fused = fuse_conv_bn_eval(self.scale[0], self.scale[1])
            conv.weight.add_(torch.nn.functional.pad(fused.weight, [1, 1, 1, 1]))
            conv.bias.add_(fused.bias)
        if self.skip is not None:
            identity = nn.Conv2d(cin, cout, kernel, stride, kernel//2, groups=groups, bias=False)
            identity.weight.zero_()
            for c in range(cin):
                identity.weight[c, c % (cin//groups), kernel//2, kernel//2] = 1
            identity = fuse_conv_bn_eval(identity.eval(), self.skip)
            conv.weight.add_(identity.weight)
            conv.bias.add_(identity.bias)
        self.fused = conv
        del self.branches, self.scale, self.skip


class MobileOneFeatures(nn.Module):
    def __init__(self, variant):
        super().__init__()
        widths, branches = {'s0': ([48, 128, 256, 1024], 4),
                            's1': ([96, 192, 512, 1280], 1)}[variant]
        cin = min(64, widths[0])
        self.stem = RepBlock(3, cin, 3, stride=2)
        self.stages = nn.ModuleList()
        for cout, repeats in zip(widths, [2, 8, 10, 1]):
            layers = []
            for i in range(repeats):
                layers += [RepBlock(cin, cin, 3, 2 if i == 0 else 1, cin, branches),
                           RepBlock(cin, cout, 1, branches=branches)]
                cin = cout
            self.stages.append(nn.Sequential(*layers))
        self.channels = widths[1:]

    def forward(self, x):
        x = self.stem(x)
        outputs = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i > 0:
                outputs.append(x)
        return tuple(outputs)


class NeckProbe(nn.Module):
    def __init__(self, backbone, original):
        super().__init__()
        self.backbone = backbone
        self.adapters = nn.ModuleList([nn.Conv2d(a, b, 1) for a,b in zip(backbone.channels, [128,128,256])])
        self.neck = copy.deepcopy(original.model[11:])

    def forward(self, x):
        features = [a(v) for a,v in zip(self.adapters, self.backbone(x))]
        outputs = [None] * 11
        outputs[4], outputs[6], outputs[10] = features
        x = features[-1]
        for layer in self.neck:
            if layer.f != -1:
                x = (outputs[layer.f] if isinstance(layer.f, int) else
                     [x if j == -1 else outputs[j] for j in layer.f])
            x = layer(x)
            outputs.append(x)
        return x


class OriginalFeatures(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.layers = copy.deepcopy(original.model[:11])

    def forward(self, x):
        outputs = []
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i in [4,6,10]:
                outputs.append(x)
        return tuple(outputs)


def timing(model, x):
    with torch.inference_mode():
        for _ in range(3):
            model(x)
        values = []
        for _ in range(15):
            started = time.perf_counter()
            model(x)
            values.append((time.perf_counter()-started)*1000)
    return {f'p{p}': float(np.percentile(values,p)) for p in [50,95]}


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261201)
    out = DATA / 'round2/mobileone'
    out.mkdir(parents=True, exist_ok=True)
    x = torch.rand(1,3,640,640)
    report = dict(pretrained=False, implementation='Independent feature-only S0/S1 topology',
                  device='cpu', threads=4, accuracy_measured=False, npu_compiled=False, models={})
    original = YOLO(str(ROOT/'models/release-v1/ObjectSAM-416.pt')).model.float().eval()
    original.model[-1].end2end = True
    original.fuse(verbose=False)
    original.model[-1].export = True
    original.model[-1].format = 'onnx'
    for variant in ['s0','s1']:
        unfused = MobileOneFeatures(variant).eval()
        # Bounded branch amplitudes keep a random 40-block multi-branch graph well conditioned.
        for m in unfused.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(.25)
                m.bias.data.uniform_(-.01,.01)
                m.running_mean.uniform_(-.1,.1)
                m.running_var.uniform_(.5,1.5)
        fused = copy.deepcopy(unfused)
        for m in list(fused.modules()):
            if isinstance(m, RepBlock):
                m.fuse()
        with torch.inference_mode():
            a,b = unfused(x), fused(x)
        errors = [float((u-v).abs().max()) for u,v in zip(a,b)]
        for u,v in zip(a,b):
            torch.testing.assert_close(u,v,rtol=1e-4,atol=1e-5)
        onnx_path = out/f'mobileone-{variant}-features-untrained.onnx'
        torch.onnx.export(fused, (x,), str(onnx_path), opset_version=18, dynamo=False,
                          input_names=['images'], output_names=['p3','p4','p5'])
        graph = onnx.load(onnx_path)
        onnx.checker.check_model(graph)
        options = ort.SessionOptions()
        options.intra_op_num_threads=4
        session = ort.InferenceSession(str(onnx_path),sess_options=options,providers=['CPUExecutionProvider'])
        c = session.run(None, {'images':x.numpy()})
        ort_errors = [float(np.max(np.abs(u.numpy()-v))) for u,v in zip(b,c)]
        for u,v in zip(b,c):
            np.testing.assert_allclose(u.numpy(),v,rtol=1e-4,atol=1e-5)
        probe = NeckProbe(fused,original).eval()
        with torch.no_grad():
            det,proto = probe(x)
        assert list(det.shape)==[1,300,38] and list(proto.shape)==[1,32,160,160]
        # Prove backward can reach adapters/backbone through the existing segmentation neck.
        probe.zero_grad()
        d,p = probe(x)
        (d[...,6:].square().mean()+p.square().mean()).backward()
        gradients = [probe.adapters[0].weight.grad, probe.backbone.stem.fused.weight.grad]
        assert all(g is not None and torch.isfinite(g).all() and g.abs().sum()>0 for g in gradients)
        report['models'][variant] = dict(channels=fused.channels, shapes=[list(v.shape) for v in b],
            fused_feature_parameters=sum(p.numel() for p in fused.parameters()),
            branch_fusion_max_abs_errors=errors, onnx_max_abs_errors=ort_errors,
            onnx_ops=sorted({n.op_type for n in graph.graph.node}),
            onnx_path=str(onnx_path.relative_to(ROOT)), neck_output_shapes=[list(det.shape),list(proto.shape)],
            adapter_backbone_gradient_check=True, feature_cpu_ms=timing(fused,x),
            adapter_parameters=sum(p.numel() for p in probe.adapters.parameters()),
            integrated_full_network_cpu_ms=timing(probe,x))
        print(variant,json.dumps(report['models'][variant]),flush=True)
    report['baseline_full_network_cpu_ms'] = timing(original,x)
    baseline_features = OriginalFeatures(original).eval()
    report['baseline_backbone_cpu_ms'] = timing(baseline_features,x)
    report['baseline_backbone_parameters'] = sum(p.numel() for p in baseline_features.parameters())
    report['baseline_and_integrated_neck_fused'] = True
    (out/'report.json').write_text(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
