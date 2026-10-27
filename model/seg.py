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
        self.c = nn.Conv2d(i, o, 3, padding=dilation, dilation=dilation)
        self.b = nn.BatchNorm2d(o)

    def forward(self, x):
        return F.relu(self.b(self.c(x)))


class RSU(nn.Module):
    def __init__(self, depth, i, mid, out):
        super().__init__()
        self.L = depth
        self.cin = CBR(i, out)
        self.e = nn.ModuleList(
            [CBR(out, mid)] + [CBR(mid, mid) for _ in range(depth - 2)] + [CBR(mid, mid, 2)]
        )
        self.d = nn.ModuleList([CBR(2 * mid, mid) for _ in range(depth - 2)] + [CBR(2 * mid, out)])

    def forward(self, x):
        x0 = self.cin(x)
        h, skips = x0, []
        for j, layer in enumerate(self.e):
            if 0 < j < self.L - 1:
                h = pool(h)
            h = layer(h)
            skips.append(h)
        h = self.d[0](torch.cat([skips[-1], skips[-2]], 1))
        for k in range(1, self.L - 1):
            skip = skips[self.L - 2 - k]
            h = self.d[k](torch.cat([up_like(h, skip), skip], 1))
        return h + x0


class RSUF(nn.Module):
    def __init__(self, i, mid, out):
        super().__init__()
        self.cin = CBR(i, out)
        self.e = nn.ModuleList([CBR(out, mid), CBR(mid, mid, 2), CBR(mid, mid, 4), CBR(mid, mid, 8)])
        self.d = nn.ModuleList([CBR(2 * mid, mid, 4), CBR(2 * mid, mid, 2), CBR(2 * mid, out)])

    def forward(self, x):
        x0 = self.cin(x)
        e1 = self.e[0](x0)
        e2 = self.e[1](e1)
        e3 = self.e[2](e2)
        e4 = self.e[3](e3)
        d3 = self.d[0](torch.cat([e4, e3], 1))
        d2 = self.d[1](torch.cat([d3, e2], 1))
        d1 = self.d[2](torch.cat([d2, e1], 1))
        return d1 + x0


class U2NetP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        c, m = cfg["ch"], cfg["mid"]
        i, o = cfg["in_ch"], cfg["out_ch"]
        self.s1, self.s2 = RSU(7, i, m, c), RSU(6, c, m, c)
        self.s3, self.s4 = RSU(5, c, m, c), RSU(4, c, m, c)
        self.s5, self.s6 = RSUF(c, m, c), RSUF(c, m, c)
        self.t5 = RSUF(2 * c, m, c)
        self.t4, self.t3 = RSU(4, 2 * c, m, c), RSU(5, 2 * c, m, c)
        self.t2, self.t1 = RSU(6, 2 * c, m, c), RSU(7, 2 * c, m, c)
        self.side = nn.ModuleList([nn.Conv2d(c, o, 3, padding=1) for _ in range(6)])
        self.out = nn.Conv2d(6 * o, o, 1)

    def forward(self, x):
        h1 = self.s1(x)
        h2 = self.s2(pool(h1))
        h3 = self.s3(pool(h2))
        h4 = self.s4(pool(h3))
        h5 = self.s5(pool(h4))
        h6 = self.s6(pool(h5))
        d5 = self.t5(torch.cat([up_like(h6, h5), h5], 1))
        d4 = self.t4(torch.cat([up_like(d5, h4), h4], 1))
        d3 = self.t3(torch.cat([up_like(d4, h3), h3], 1))
        d2 = self.t2(torch.cat([up_like(d3, h2), h2], 1))
        d1 = self.t1(torch.cat([up_like(d2, h1), h1], 1))
        sides = [layer(x) for layer, x in zip(self.side, [d1, d2, d3, d4, d5, h6])]
        sides = [sides[0]] + [up_like(s, sides[0]) for s in sides[1:]]
        fused = self.out(torch.cat(sides, 1))
        return [torch.sigmoid(fused)] + [torch.sigmoid(s) for s in sides]
