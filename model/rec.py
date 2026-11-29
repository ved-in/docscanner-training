"""Progressive rectification module (paper Fig. 1 right / Fig. 3).

One flow estimate is refined for K iterations by a weight-tied ConvGRU. forward
returns the full-resolution flow after every iteration, each an absolute backward
map in input-pixel units (identity plus displacement), as in the released model.
"""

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

        # Differences between the paper and the released implementation:
        #   * The paper keeps f at full resolution, adds an upsampled update, then
        #     downsamples it for the next iteration. Here the state is 1/8 resolution;
        #     each update is added there and the total displacement is convex-upsampled.
        #   * The paper warps c0. Here the full encoder output [h0 | c0] is warped
        #     before the hidden/context split.
        #   * The paper feeds the downsampled flow to V_theta. Here the updater gets
        #     displacement from identity (flow - identity_small); see update.py.
        #   * The paper describes gradients through the warp. The released model can
        #     detach the flow state at each iteration, controlled by cfg["detach"].
        # tanh on h0, ReLU on c0, the 0.25 mask-logit scale, and the flow/mask head
        # shapes also follow the released code rather than details specified by the paper.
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
