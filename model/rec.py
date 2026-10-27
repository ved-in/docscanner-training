import torch
import torch.nn as nn

from .encoder import Enc
from .geom import coords, warp
from .update import GRU, RFG, up


class Rec(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg["D"]
        self.enc = Enc(cfg)
        self.rfg = RFG(cfg)
        self.gru = GRU(d, 2 * d, cfg["gru"])
        self.fh = nn.Sequential(
            nn.Conv2d(d, cfg["hf"], 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(cfg["hf"], 2, 3, padding=1),
        )
        self.mh = nn.Sequential(
            nn.Conv2d(d, cfg["hm"], 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(cfg["hm"], 8 * 8 * 9, 1),
        )

    def forward(self, image, iters=None, detach=None):
        steps = self.cfg["iters"] if iters is None else iters
        detach_flow = self.cfg["detach"] if detach is None else detach
        n, _, h, w = image.shape
        features = self.enc(image)
        hidden, context = torch.split(features, self.cfg["D"], 1)
        hidden, context = torch.tanh(hidden), torch.relu(context)
        identity_small = coords(n, features.shape[2], features.shape[3], image.device)
        identity = coords(n, h, w, image.device)
        flow, warped_features = identity_small, features
        outputs = []

        for _ in range(steps):
            if detach_flow:
                flow = flow.detach()
            displacement = flow - identity_small
            # The released model warps the full encoder map and feeds displacement to its updater.
            update_input = self.rfg(warped_features, displacement)
            hidden = self.gru(hidden, torch.cat([context, update_input], 1))
            flow = flow + self.fh(hidden)
            # The official model upsamples the total displacement at each iteration.
            outputs.append(identity + up(flow - identity_small, 0.25 * self.mh(hidden)))
            warped_features = warp(features, flow)

        return outputs
