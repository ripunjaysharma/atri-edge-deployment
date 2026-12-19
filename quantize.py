import torch
import torch.nn as nn


def fold_bn(conv, bn):
    scale = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
    weight = conv.weight.detach() * scale.view(-1, 1, 1, 1)
    bias = bn.bias.detach() - bn.running_mean * scale
    return weight, bias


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