import argparse
import json
import os

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import TensorProto, helper, numpy_helper
from torch.utils.data import DataLoader

from common.data import load_data, set_seed
from export import onnx_accuracy
from common.models import accuracy, make_student

PRUNED_WIDTHS = (16, 16, 32, 32, 64, 64)

def fold_bn(conv, bn):   #combining conv and batch in a layer with weight decay 
    scale = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)   #batch normalization folding
    weight = conv.weight.detach() * scale.view(-1, 1, 1, 1)
    bias = bn.bias.detach() - bn.running_mean * scale
    return weight, bias

#applying the fold function to entire student model layer wise layer
def fold_student(net):   
    layers = list(net)
    folded = []
    i = 0
    while i < len(layers):
        layer = layers[i]
        if isinstance(layer, nn.Conv2d):
            w, b = fold_bn(layer, layers[i + 1])
            conv = nn.Conv2d(layer.in_channels, layer.out_channels, 3, padding=1, bias=True)
            conv.weight.data.copy_(w)
            conv.bias.data.copy_(b)
            folded.append(conv)
            i += 2
        else:
            folded.append(layer)
            i += 1
    return nn.Sequential(*folded)
def quantize_weights(weight):   #change the scaling of weights
    shape = (-1,) + (1,) * (weight.dim() - 1)
    flat = weight.reshape(weight.shape[0], -1)
    scale = (flat.abs().max(dim=1).values / 127).clamp(min=1e-12)
    q = torch.round(weight / scale.view(shape)).clamp(-127, 127)
    return q.to(torch.int8), scale    


def act_params(lo, hi):
    lo = min(lo, 0.0)
    hi = max(hi, 0.0)
    scale = max((hi - lo) / 255, 1e-12)
    zero_point = int(round(-lo / scale))
    zero_point = max(0, min(255, zero_point))
    return scale, zero_point    


def fake_quant(x, scale, zero_point):
    q = torch.clamp(torch.round(x / scale) + zero_point, 0, 255)
    return (q - zero_point) * scale
@torch.no_grad()
def calibrate(folded, calib_set, batch=128):
    ranges = {}
    hooks = []
    for idx, layer in enumerate(folded):
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            def look(module, inputs, idx=idx):
                x = inputs[0]
                lo, hi = ranges.get(idx, (float("inf"), float("-inf")))
                ranges[idx] = (min(lo, x.min().item()), max(hi, x.max().item()))
            hooks.append(layer.register_forward_pre_hook(look))

    folded.eval()
    for start in range(0, len(calib_set), batch):
        x = torch.stack([calib_set[i][0] for i in range(start, min(start + batch, len(calib_set)))])
        folded(x)
    for h in hooks:
        h.remove()
    return ranges


def make_qinfo(folded, ranges):
    qinfo = {}
    for idx, (lo, hi) in ranges.items():
        w_q, w_scale = quantize_weights(folded[idx].weight.detach())
        a_scale, a_zp = act_params(lo, hi)
        qinfo[idx] = {"w_q": w_q, "w_scale": w_scale, "a_scale": a_scale, "a_zp": a_zp}
    return qinfo

#to simluate quanitization in pytorch
class FakeQuantNet(nn.Module):
    def __init__(self, folded, qinfo):
        super().__init__()
        self.folded = folded
        self.qinfo = qinfo

    def forward(self, x):
        for idx, layer in enumerate(self.folded):
            if idx in self.qinfo:
                q = self.qinfo[idx]
                x = fake_quant(x, q["a_scale"], q["a_zp"])   #quantization and dequantization
                shape = (-1,) + (1,) * (q["w_q"].dim() - 1)  #quantized integer weights back into approximate fp weights
                w = q["w_q"].float() * q["w_scale"].view(shape)
                if isinstance(layer, nn.Conv2d):   #layer convolution or linear layer
                    x = F.conv2d(x, w, layer.bias, padding=1)
                else:
                    x = F.linear(x, w, layer.bias)
            else:
                x = layer(x)
        return x
def build_onnx(folded, qinfo, path):
    nodes, inits = [], []   #storage for onnx

    def add(name, arr):
        inits.append(numpy_helper.from_array(arr, name))

    for idx, layer in enumerate(folded):
        out = "logits" if idx == len(folded) - 1 else f"t{idx}"
        if idx in qinfo:
            q = qinfo[idx]     #define paramaters for quantization
            add(f"a_scale{idx}", np.array(q["a_scale"], dtype=np.float32))
            add(f"a_zp{idx}", np.array(q["a_zp"], dtype=np.uint8))
            add(f"w_q{idx}", q["w_q"].numpy())
            add(f"w_scale{idx}", q["w_scale"].numpy().astype(np.float32))
            add(f"w_zp{idx}", np.zeros(len(q["w_scale"]), dtype=np.int8))
            add(f"bias{idx}", layer.bias.detach().numpy().astype(np.float32))
            nodes.append(helper.make_node(
                "QuantizeLinear", [cur, f"a_scale{idx}", f"a_zp{idx}"], [f"xq{idx}"]))
            nodes.append(helper.make_node(
                "DequantizeLinear", [f"xq{idx}", f"a_scale{idx}", f"a_zp{idx}"], [f"xdq{idx}"]))
            nodes.append(helper.make_node(
                "DequantizeLinear", [f"w_q{idx}", f"w_scale{idx}", f"w_zp{idx}"],
                [f"wdq{idx}"], axis=0))
            if isinstance(layer, nn.Conv2d):
                nodes.append(helper.make_node(
                    "Conv", [f"xdq{idx}", f"wdq{idx}", f"bias{idx}"], [out],
                    kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
            else:
                nodes.append(helper.make_node(
                    "Gemm", [f"xdq{idx}", f"wdq{idx}", f"bias{idx}"], [out], transB=1))
        elif isinstance(layer, nn.ReLU):   #setting up the activation functions for layers for onnx
            nodes.append(helper.make_node("Relu", [cur], [out]))
        elif isinstance(layer, nn.MaxPool2d):
            nodes.append(helper.make_node(
                "MaxPool", [cur], [out], kernel_shape=[2, 2], strides=[2, 2]))
        elif isinstance(layer, nn.AdaptiveAvgPool2d):
            nodes.append(helper.make_node("GlobalAveragePool", [cur], [out]))
        elif isinstance(layer, nn.Flatten):
            nodes.append(helper.make_node("Flatten", [cur], [out], axis=1))
        cur = out

    graph = helper.make_graph(
        nodes, "student_int8",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 3, 32, 32])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 10])],
        initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="models/v4_pruned.pt")
    parser.add_argument("--out", default="models/v5_int8.onnx")
    args = parser.parse_args()

    set_seed()
    _, _, calib_set, test_set = load_data()
    test_loader = DataLoader(test_set, batch_size=500)

    net = make_student(PRUNED_WIDTHS)
    net.load_state_dict(torch.load(args.weights, map_location="cpu"))
    net.eval()
    folded = fold_student(net).eval()

    ranges = calibrate(folded, calib_set)
    qinfo = make_qinfo(folded, ranges)
    fq = FakeQuantNet(folded, qinfo).eval()

    acc_fp32 = accuracy(net, test_loader, "cpu")
    acc_fake = accuracy(fq, test_loader, "cpu")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    build_onnx(folded, qinfo, args.out)
    acc_onnx = onnx_accuracy(args.out, test_set)

    size_mb = os.path.getsize(args.out) / 1e6
    print(f"V4 FP32 acc:        {acc_fp32:.2f}")
    print(f"V5 fake-quant acc:  {acc_fake:.2f}")
    print(f"V5 ONNX acc:        {acc_onnx:.2f}")
    print(f"fake vs ONNX gap:   {abs(acc_fake - acc_onnx):.2f} points (limit 0.3)")
    print(f"V5 file size:       {size_mb:.3f} MB")

    with open(args.out.replace(".onnx", "_log.json"), "w") as f:
        json.dump({"acc_fp32_v4": acc_fp32, "acc_fakequant": acc_fake,
                   "acc_onnx": acc_onnx, "size_mb": size_mb}, f, indent=2)


if __name__ == "__main__":
    main()