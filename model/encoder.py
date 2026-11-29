"""
E_theta: the distorted-image feature encoder.
An image [N, 3, H, W] becomes [h0 | c0], with 2D channels at 1/8 resolution.
"""

import torch.nn as nn
import torch.nn.functional as F


class Res(nn.Module):
    def __init__(self, i, o, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(i, o, 3, stride, 1)
        self.conv2 = nn.Conv2d(o, o, 3, padding=1)
        self.norm1 = nn.InstanceNorm2d(o)
        self.norm2 = nn.InstanceNorm2d(o)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1:
            self.norm3 = nn.InstanceNorm2d(o)
            self.downsample = nn.Sequential(
                nn.Conv2d(i, o, 1, stride),
                self.norm3,
            )

    def forward(self, x):
        y = self.relu(self.norm1(self.conv1(x)))
        y = self.relu(self.norm2(self.conv2(y)))
        if self.downsample is not None:
            x = self.downsample(x)
        return self.relu(x + y)


class Enc(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        a, b, c = cfg["widths"]
        self.norm_fn = "instance"
        self.norm1 = nn.InstanceNorm2d(cfg["stem"])
        self.conv1 = nn.Conv2d(3, cfg["stem"], 7, 2, 3)
        self.relu1 = nn.ReLU(inplace=True)
        self.layer1 = nn.Sequential(Res(a, a), Res(a, a))
        self.layer2 = nn.Sequential(Res(a, b, 2), Res(b, b))
        self.layer3 = nn.Sequential(Res(b, c, 2), Res(c, c))
        # The paper specifies six residual blocks with stride every two blocks (and Table 1
        # gives the DocScanner-B widths). The block internals, instance norms, and Kaiming
        # initialization follow the released code's RAFT-style encoder. This 1x1 convolution
        # produces h0 and c0 together; the paper describes two parallel convolution layers.
        self.conv2 = nn.Conv2d(c, 2 * cfg["D"], 1)

        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.relu1(self.norm1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        return self.conv2(self.layer3(x))
