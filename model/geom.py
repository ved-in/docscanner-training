"""
Coordinate helpers shared by the model modules.

A flow is an absolute backward map [N, 2, H, W]: channel 0 is x, channel 1 is y,
and values use the pixel units of the image or feature map being sampled.
Integer coordinates refer to pixel centers with align_corners=True.
"""

import torch
import torch.nn.functional as F


def coords(n, h, w, device):
    # Make an absolute pixel-coordinate map, ordered (x, y), for initializing flow.
    y, x = torch.meshgrid(
        torch.arange(h, device=device),
        torch.arange(w, device=device),
        indexing="ij",
    )
    return torch.stack([x, y], 0).float()[None].repeat(n, 1, 1, 1)


def warp(x, flow):
    h, w = x.shape[-2:]
    # grid_sample expects normalized coordinates in its final (x, y) dimension.
    grid = torch.stack([
        2 * flow[:, 0] / (w - 1) - 1,
        2 * flow[:, 1] / (h - 1) - 1,
    ], -1)
    # With aligned corners, -1 and 1 map to the centers of the corner pixels.
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
