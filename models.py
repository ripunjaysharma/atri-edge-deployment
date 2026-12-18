import torch
import torch.nn as nn
from torchvision.models import resnet18


def make_teacher():
    net = resnet18(weights=None, num_classes=10)
    net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    return net


@torch.no_grad()
def accuracy(net, loader, device):
    net.eval()
    right, seen = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        guess = net(x).argmax(dim=1)
        right += (guess == y).sum().item()
        seen += y.size(0)
    return 100.0 * right / seen
