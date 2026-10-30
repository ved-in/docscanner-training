import torch
import torch.nn.functional as F


def seg_loss(outputs, mask):
    # Supervise the fused mask and the six side outputs.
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
    # After f then g, each rectified row and column should stay straight.
    row_error = mapped[:, 1].var(dim=2, unbiased=False).mean()
    col_error = mapped[:, 0].var(dim=1, unbiased=False).mean()
    return row_error + col_error


def rec_loss(flows, target, forward_map, lam=0.85, alpha=0.5):
    total = target.new_zeros(())
    for k, flow in enumerate(flows, 1):
        l1 = (flow - target).abs().mean()
        line = line_loss(flow, forward_map) if alpha > 0 else target.new_zeros(())
        total = total + lam ** (len(flows) - k) * (l1 + alpha * line)
    return total, {"l1": l1.item(), "line": line.item()}
