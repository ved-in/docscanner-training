import torch
import torch.nn.functional as F


def coords(n, h, w, device):
    y, x = torch.meshgrid(
        torch.arange(h, device=device),
        torch.arange(w, device=device),
        indexing="ij",
    )
    return torch.stack([x, y], 0).float()[None].repeat(n, 1, 1, 1)


def warp(x, flow):
    h, w = x.shape[-2:]
    grid = torch.stack([
        2 * flow[:, 0] / (w - 1) - 1,
        2 * flow[:, 1] / (h - 1) - 1,
    ], -1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
