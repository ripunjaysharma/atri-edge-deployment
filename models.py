import torch
import torch.nn as nn
from torchvision.models import resnet18

def make_teacher():
    net = resnet18(weights=None, num_classes=10) # training from scratch
    net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False) #bias=False because its resnet
    net.maxpool = nn.Identity() #identity to remove the maxpool layer
    return net

@torch.no_grad()   #not so save gradient, fasten computations
def accuracy(net, loader, device):
    net.eval() #checking through evlaution model for highest confidence
    right, seen = 0, 0
    for input, response in loader:
        input, response = input.to(device), response.to(device)
        guess = net(input).argmax(dim=1)
        right += (guess == response).sum().item()
        seen += response.size(0)
    return 100.0 * right / seen

STUDENT_WIDTHS = (32, 32, 64, 64, 128, 128)

def conv_bn_relu(c_in, c_out): #adding non linearity
    return [
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
    ]

def make_student(widths=STUDENT_WIDTHS):
    w = widths
    return nn.Sequential(
        *conv_bn_relu(3, w[0]), *conv_bn_relu(w[0], w[1]), nn.MaxPool2d(2),  #*star helps us distribute function in conv_bn_relu function
        *conv_bn_relu(w[1], w[2]), *conv_bn_relu(w[2], w[3]), nn.MaxPool2d(2),  #trying to implement feature selection line wise line
        *conv_bn_relu(w[3], w[4]), *conv_bn_relu(w[4], w[5]), nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),  #flatten into 128 dimesnsion
        nn.Linear(w[5], 10),  # converting into top confidence scores 
    )

def count_params(net):
    return sum(p.numel() for p in net.parameters())