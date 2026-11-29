"""
Losses for the two DocScanner modules.

Seg uses Eq. (1): BCE on the fused mask and six U2-Net side outputs.
Rec uses the weighted sum over its K predictions:
    sum_k lambda^(K-k) * (L1(f_gt, f_k) + alpha * L_line(f_k))

The line-consistency term needs the ground-truth forward map g (distorted to rectified).
Doc3D provides it in uv; it is not derived by inverting bm. The paper gives lambda=0.85
and alpha=0.5, but the released repository does not include a training loss implementation.
"""

import torch
import torch.nn.functional as F


def seg_loss(outputs, mask):
    # Eq. (1) writes a sum over pixels. Each BCE here is pixel-mean, then the
    # fused output and six side outputs are summed as in U2-Net.
    return sum(F.binary_cross_entropy(output, mask) for output in outputs)


def line_loss(flow, forward_map):
    h, w = flow.shape[-2:]
    grid = torch.stack([
        2 * flow[:, 0] / (w - 1) - 1,
        2 * flow[:, 1] / (h - 1) - 1,
    ], dim=-1)
    mapped = F.grid_sample(
        forward_map, grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    # Eq. (13)-(14): a rectified row mapped through f and then g should form a straight
    # row in the rectified frame; columns should do the same. Their coordinate variances
    # are therefore zero for a perfect map.
    #
    # mapped[:, 1] is the row coordinate: take its variance along each row.
    # mapped[:, 0] is the column coordinate: take its variance along each column.
    # unbiased=False uses the population variance (denominator W/H); border padding and
    # the final mean over rows and columns are local choices. The result is in pixels squared.
    row_error = mapped[:, 1].var(dim=2, unbiased=False).mean()
    col_error = mapped[:, 0].var(dim=1, unbiased=False).mean()
    return row_error + col_error


def rec_loss(flows, target, forward_map, lam=0.85, alpha=0.5):
    # Eq. (9)-(11), with flows ordered [f1, ..., fK]. Each L1 is a mean over both
    # coordinate channels and all pixels; this reduction is a local choice and keeps
    # alpha's scale comparable to the line term. Later iterations receive more weight.
    total = target.new_zeros(())
    for k, flow in enumerate(flows, 1):
        l1 = (flow - target).abs().mean()
        line = line_loss(flow, forward_map) if alpha > 0 else target.new_zeros(())
        total = total + lam ** (len(flows) - k) * (l1 + alpha * line)
    return total, {"l1": l1.item(), "line": line.item()}
