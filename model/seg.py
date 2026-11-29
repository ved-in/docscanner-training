"""Document-localization module: U2-Net-P (Qin et al., 2020).

forward returns [fused, side1, ..., side6], each a sigmoid probability map
with shape [N, 1, H, W]. The paper names the architecture; this model follows
the released implementation's stage layout and checkpoint-compatible layers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def up_like(x, target):
    return F.interpolate(x, size=target.shape[2:], mode="bilinear", align_corners=False)


def pool(x):
    return F.max_pool2d(x, 2, 2, ceil_mode=True)


class CBR(nn.Module):
    def __init__(self, i, o, dilation=1):
        super().__init__()
        self.conv_s1 = nn.Conv2d(i, o, 3, padding=dilation, dilation=dilation)
        self.bn_s1 = nn.BatchNorm2d(o)
        self.relu_s1 = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu_s1(self.bn_s1(self.conv_s1(x)))


# RSU-L, L=4..7: L encoder convolutions (the last is dilated), L-2 pooling
# steps, and L-1 decoder convolutions.
class RSU(nn.Module):
    def __init__(self, depth, i, mid, out):
        super().__init__()
        self.depth = depth
        self.rebnconvin = CBR(i, out)
        for j in range(1, depth + 1):
            in_ch = out if j == 1 else mid
            dilation = 2 if j == depth else 1
            setattr(self, f"rebnconv{j}", CBR(in_ch, mid, dilation))
        for j in range(depth - 1, 0, -1):
            out_ch = out if j == 1 else mid
            setattr(self, f"rebnconv{j}d", CBR(2 * mid, out_ch))

    def forward(self, x):
        x0 = self.rebnconvin(x)
        h, skips = x0, []
        for j in range(1, self.depth + 1):
            if 1 < j < self.depth:
                h = pool(h)
            h = getattr(self, f"rebnconv{j}")(h)
            skips.append(h)

        h = getattr(self, f"rebnconv{self.depth - 1}d")(
            torch.cat([skips[-1], skips[-2]], 1)
        )
        for j in range(self.depth - 2, 0, -1):
            skip = skips[j - 1]
            h = getattr(self, f"rebnconv{j}d")(
                torch.cat([up_like(h, skip), skip], 1)
            )
        return h + x0


# RSU-4F: dilations 1, 2, 4, and 8 replace the pooling and resizing steps.
class RSUF(nn.Module):
    def __init__(self, i, mid, out):
        super().__init__()
        self.rebnconvin = CBR(i, out)
        self.rebnconv1 = CBR(out, mid)
        self.rebnconv2 = CBR(mid, mid, 2)
        self.rebnconv3 = CBR(mid, mid, 4)
        self.rebnconv4 = CBR(mid, mid, 8)
        self.rebnconv3d = CBR(2 * mid, mid, 4)
        self.rebnconv2d = CBR(2 * mid, mid, 2)
        self.rebnconv1d = CBR(2 * mid, out)

    def forward(self, x):
        x0 = self.rebnconvin(x)
        e1 = self.rebnconv1(x0)
        e2 = self.rebnconv2(e1)
        e3 = self.rebnconv3(e2)
        e4 = self.rebnconv4(e3)
        d3 = self.rebnconv3d(torch.cat([e4, e3], 1))
        d2 = self.rebnconv2d(torch.cat([d3, e2], 1))
        d1 = self.rebnconv1d(torch.cat([d2, e1], 1))
        return d1 + x0


class U2NetP(nn.Module):
    """U2-Net-P with one fused mask and six side-output masks."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        i, o, m, c = cfg["in_ch"], cfg["out_ch"], cfg["mid"], cfg["ch"]
        self.stage1 = RSU(7, i, m, c)
        self.pool12 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.stage2 = RSU(6, c, m, c)
        self.pool23 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.stage3 = RSU(5, c, m, c)
        self.pool34 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.stage4 = RSU(4, c, m, c)
        self.pool45 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.stage5 = RSUF(c, m, c)
        self.pool56 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.stage6 = RSUF(c, m, c)
        self.stage5d = RSUF(2 * c, m, c)
        self.stage4d = RSU(4, 2 * c, m, c)
        self.stage3d = RSU(5, 2 * c, m, c)
        self.stage2d = RSU(6, 2 * c, m, c)
        self.stage1d = RSU(7, 2 * c, m, c)
        self.side1 = nn.Conv2d(c, o, 3, padding=1)
        self.side2 = nn.Conv2d(c, o, 3, padding=1)
        self.side3 = nn.Conv2d(c, o, 3, padding=1)
        self.side4 = nn.Conv2d(c, o, 3, padding=1)
        self.side5 = nn.Conv2d(c, o, 3, padding=1)
        self.side6 = nn.Conv2d(c, o, 3, padding=1)
        self.outconv = nn.Conv2d(6 * o, o, 1)

    def forward(self, x):
        h1 = self.stage1(x)
        h2 = self.stage2(self.pool12(h1))
        h3 = self.stage3(self.pool23(h2))
        h4 = self.stage4(self.pool34(h3))
        h5 = self.stage5(self.pool45(h4))
        h6 = self.stage6(self.pool56(h5))
        d5 = self.stage5d(torch.cat([up_like(h6, h5), h5], 1))
        d4 = self.stage4d(torch.cat([up_like(d5, h4), h4], 1))
        d3 = self.stage3d(torch.cat([up_like(d4, h3), h3], 1))
        d2 = self.stage2d(torch.cat([up_like(d3, h2), h2], 1))
        d1 = self.stage1d(torch.cat([up_like(d2, h1), h1], 1))
        sides = [
            self.side1(d1),
            up_like(self.side2(d2), d1),
            up_like(self.side3(d3), d1),
            up_like(self.side4(d4), d1),
            up_like(self.side5(d5), d1),
            up_like(self.side6(h6), d1),
        ]
        # The six side masks are resized to the finest decoder scale, fused, and
        # returned alongside that fused output so the loss can supervise all seven.
        fused = self.outconv(torch.cat(sides, 1))
        return [torch.sigmoid(fused)] + [torch.sigmoid(s) for s in sides]
