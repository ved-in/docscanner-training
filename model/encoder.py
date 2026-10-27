import torch.nn as nn
import torch.nn.functional as F


class Res(nn.Module):
    def __init__(self, i, o, stride=1):
        super().__init__()
        self.c1 = nn.Conv2d(i, o, 3, stride, 1)
        self.c2 = nn.Conv2d(o, o, 3, 1, 1)
        self.n1 = nn.InstanceNorm2d(o)
        self.n2 = nn.InstanceNorm2d(o)
        self.ds = None
        if stride != 1:
            self.ds = nn.Sequential(
                nn.Conv2d(i, o, 1, stride),
                nn.InstanceNorm2d(o),
            )

    def forward(self, x):
        y = F.relu(self.n1(self.c1(x)))
        y = F.relu(self.n2(self.c2(y)))
        if self.ds is not None:
            x = self.ds(x)
        return F.relu(x + y)


class Enc(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        a, b, c = cfg["widths"]
        self.stem = nn.Sequential(
            nn.Conv2d(3, cfg["stem"], 7, 2, 3),
            nn.InstanceNorm2d(cfg["stem"]),
            nn.ReLU(inplace=True),
        )
        self.l1 = nn.Sequential(Res(a, a), Res(a, a))
        self.l2 = nn.Sequential(Res(a, b, 2), Res(b, b))
        self.l3 = nn.Sequential(Res(b, c, 2), Res(c, c))
        self.out = nn.Conv2d(c, 2 * cfg["D"], 1)

        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.stem(x)
        x = self.l1(x)
        x = self.l2(x)
        return self.out(self.l3(x))
