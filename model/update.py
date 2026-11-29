"""Pieces of the recurrent flow updater.

This file contains the rectified feature generator (Q_theta, V_theta, Z_theta),
the convolutional GRU, and learned x8 flow upsampling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RFG(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.convc1 = nn.Conv2d(2 * cfg["D"], cfg["q1"], 1)
        self.convc2 = nn.Conv2d(cfg["q1"], cfg["Dq"], 3, padding=1)
        self.convf1 = nn.Conv2d(2, cfg["v1"], 7, padding=3)
        self.convf2 = nn.Conv2d(cfg["v1"], cfg["Dv"], 3, padding=1)
        self.conv = nn.Conv2d(cfg["Dq"] + cfg["Dv"], cfg["D"] - 2, 3, padding=1)

    def forward(self, flow, features):
        # Paper: Q_theta takes warped c0 (D channels), and V_theta takes the absolute
        # downsampled flow. Released model: Q_theta takes the warped full encoder output
        # (2D channels), while V_theta takes displacement from identity in 1/8-pixel units.
        # Z_theta produces D-2 channels; appending the two flow channels makes D channels.
        # Hidden widths and ReLUs after these convolutions follow the released code.
        corr = F.relu(self.convc1(features))
        corr = F.relu(self.convc2(corr))
        flow_features = F.relu(self.convf1(flow))
        flow_features = F.relu(self.convf2(flow_features))
        update = F.relu(self.conv(torch.cat([corr, flow_features], 1)))
        return torch.cat([update, flow], 1)


class GRU(nn.Module):
    def __init__(self, hidden, inputs, kernels):
        super().__init__()
        self.n_layers = len(kernels)
        for i, kernel in enumerate(kernels, 1):
            padding = (kernel[0] // 2, kernel[1] // 2)
            for gate in ("z", "r", "q"):
                setattr(self, f"conv{gate}{i}", nn.Conv2d(hidden + inputs, hidden, kernel, padding=padding))

    def forward(self, h, x):
        # Eqs. (4)-(7) use one 3x3 convolution per gate. The released model instead
        # uses separable kernels, such as a (1, 5) pass followed by a (5, 1) pass,
        # with a separate set of gates in each pass.
        for i in range(1, self.n_layers + 1):
            hx = torch.cat([h, x], 1)
            z = torch.sigmoid(getattr(self, f"convz{i}")(hx))
            r = torch.sigmoid(getattr(self, f"convr{i}")(hx))
            q = torch.tanh(getattr(self, f"convq{i}")(torch.cat([r * h, x], 1)))
            h = (1 - z) * h + z * q
        return h


class FlowHead(nn.Module):
    def __init__(self, hidden, width):
        super().__init__()
        self.conv1 = nn.Conv2d(hidden, width, 3, padding=1)
        self.conv2 = nn.Conv2d(width, 2, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.conv2(self.relu(self.conv1(x)))


class UpdateBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["D"]
        self.encoder = RFG(cfg)
        self.gru = GRU(d, 2 * d, cfg["gru"])
        self.flow_head = FlowHead(d, cfg["hf"])
        self.mask = nn.Sequential(
            nn.Conv2d(d, cfg["hm"], 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(cfg["hm"], 8 * 8 * 9, 1),
        )


def up(displacement, mask):
    # displacement uses 1/8-resolution pixels; the result is in full-resolution pixels
    # (multiply by 8). mask has nine logits per output pixel, normalized over the 3x3
    # neighborhood of coarse flow values to give learned convex-upsample weights.
    n, _, h, w = displacement.shape
    mask = torch.softmax(mask.view(n, 1, 9, 8, 8, h, w), dim=2)
    neighbors = F.unfold(8 * displacement, 3, padding=1).view(n, 2, 9, 1, 1, h, w)
    flow = (mask * neighbors).sum(dim=2)
    return flow.permute(0, 1, 4, 2, 5, 3).reshape(n, 2, 8 * h, 8 * w)
