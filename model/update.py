import torch
import torch.nn as nn
import torch.nn.functional as F


class RFG(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.Q = nn.Sequential(
            nn.Conv2d(2 * cfg["D"], cfg["q1"], 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(cfg["q1"], cfg["Dq"], 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.V = nn.Sequential(
            nn.Conv2d(2, cfg["v1"], 7, padding=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(cfg["v1"], cfg["Dv"], 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.Z = nn.Sequential(
            nn.Conv2d(cfg["Dq"] + cfg["Dv"], cfg["D"] - 2, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, features, displacement):
        z = self.Z(torch.cat([self.Q(features), self.V(displacement)], 1))
        return torch.cat([z, displacement], 1)


class GRU(nn.Module):
    def __init__(self, hidden, inputs, kernels):
        super().__init__()
        def make_convs():
            return nn.ModuleList([
                nn.Conv2d(hidden + inputs, hidden, k, padding=(k[0] // 2, k[1] // 2))
                for k in kernels
            ])
        self.cz = make_convs()
        self.cr = make_convs()
        self.cq = make_convs()

    def forward(self, h, x):
        for update, reset, candidate in zip(self.cz, self.cr, self.cq):
            hx = torch.cat([h, x], 1)
            z = torch.sigmoid(update(hx))
            r = torch.sigmoid(reset(hx))
            q = torch.tanh(candidate(torch.cat([r * h, x], 1)))
            h = (1 - z) * h + z * q
        return h


def up(displacement, mask):
    n, _, h, w = displacement.shape
    mask = torch.softmax(mask.view(n, 1, 9, 8, 8, h, w), dim=2)
    # Each output pixel mixes the 3x3 neighborhood around its coarse flow value.
    neighbors = F.unfold(8 * displacement, 3, padding=1).view(n, 2, 9, 1, 1, h, w)
    flow = (mask * neighbors).sum(dim=2)
    return flow.permute(0, 1, 4, 2, 5, 3).reshape(n, 2, 8 * h, 8 * w)
