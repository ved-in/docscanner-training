import torch
import torch.nn as nn

from .encoder import Enc
from .geom import coords, warp
from .update import UpdateBlock, up


class Rec(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.fnet = Enc(cfg)
        self.update_block = UpdateBlock(cfg)

    def forward(self, image, iters=None, detach=None):
        steps = self.cfg["iters"] if iters is None else iters
        detach_flow = self.cfg["detach"] if detach is None else detach
        n, _, h, w = image.shape
        image = image.contiguous()
        features = self.fnet(image)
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
            motion = self.update_block.encoder(displacement, warped_features)
            hidden = self.update_block.gru(hidden, torch.cat([context, motion], 1))
            flow = flow + self.update_block.flow_head(hidden)
            # The official model upsamples the total displacement at each iteration.
            outputs.append(identity + up(flow - identity_small, 0.25 * self.update_block.mask(hidden)))
            warped_features = warp(features, flow)

        return outputs
