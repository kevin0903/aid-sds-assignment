"""Models.

* OfficialNet    - the CNN from the official PyTorch MNIST example (pytorch/examples/mnist), used as a reference.
* MiniInception  - a small network that keeps the core ideas of Inception-v3 (Szegedy et al., CVPR 2016)
                   and drops what only makes sense for 299x299 ImageNet images.

Why Inception-v3 as the starting point: in my AOI defect-classification work at AUO, Inception-v3 gave the
best results among the models we compared, so I re-used its design ideas here and scaled them to 28x28.

Kept from Inception-v3                         Dropped (and why)
------------------------------------------     ---------------------------------------------------------
multi-branch modules (1x1 / 3x3 / 3x3-3x3 /     the 299x299 stem (MNIST is 28x28, one channel)
  pooling branch)                               auxiliary classifier (only helps very deep nets)
1x1 bottlenecks before expensive convs          dozens of repeated modules (task is far simpler)
factorised convs: 5x5 -> two 3x3,               3-channel input
  3x3 -> 1x3 + 3x1 (asymmetric)
efficient grid-size reduction (conv s2 || pool)
BatchNorm, global average pooling, label smoothing (training)

Every option below can be switched off, which is how the ablation study is run.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class OfficialNet(nn.Module):
    """pytorch/examples/mnist/main.py (2 conv + 2 FC, ~1.2M parameters)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def features(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = torch.flatten(self.dropout1(x), 1)
        return F.relu(self.fc1(x))

    def forward(self, x):
        return self.fc2(self.dropout2(self.features(x)))


class ConvBN(nn.Sequential):
    def __init__(self, cin, cout, k, s=1, p=None, bn=True):
        if isinstance(k, int):
            k = (k, k)
        if p is None:
            p = (k[0] // 2, k[1] // 2)
        layers = [nn.Conv2d(cin, cout, k, s, p, bias=not bn)]
        if bn:
            layers.append(nn.BatchNorm2d(cout))
        layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)


def c(w, n):  # width multiplier helper
    return max(4, int(round(n * w)))


class InceptionA(nn.Module):
    """14x14 module: 1x1 | 1x1->3x3 | 1x1->3x3->3x3 (factorised 5x5) | avgpool->1x1."""

    def __init__(self, cin, w, reduce=True, asym=True, bn=True):
        super().__init__()
        r = (lambda n: c(w, n)) if reduce else (lambda n: cin)
        self.b1 = ConvBN(cin, c(w, 16), 1, bn=bn)
        self.b3 = nn.Sequential(*( [ConvBN(cin, r(16), 1, bn=bn)] if reduce else [] ),
                                *self._k3(r(16), c(w, 24), asym, bn))
        self.b5 = nn.Sequential(*( [ConvBN(cin, r(12), 1, bn=bn)] if reduce else [] ),
                                *self._k3(r(12), c(w, 16), asym, bn), *self._k3(c(w, 16), c(w, 16), asym, bn))
        self.bp = nn.Sequential(nn.AvgPool2d(3, 1, 1), ConvBN(cin, c(w, 8), 1, bn=bn))
        self.out_ch = c(w, 16) + c(w, 24) + c(w, 16) + c(w, 8)

    @staticmethod
    def _k3(cin, cout, asym, bn):
        if asym:  # 3x3 -> 1x3 + 3x1 (asymmetric factorisation, Inception-v3 Sec. 3.2)
            return [ConvBN(cin, cout, (1, 3), bn=bn), ConvBN(cout, cout, (3, 1), bn=bn)]
        return [ConvBN(cin, cout, 3, bn=bn)]

    def forward(self, x):
        return torch.cat([self.b1(x), self.b3(x), self.b5(x), self.bp(x)], 1)


class ReductionA(nn.Module):
    """Grid reduction 14->7 without a representational bottleneck: stride-2 conv || maxpool (Inception-v3 Sec. 5)."""

    def __init__(self, cin, w, bn=True):
        super().__init__()
        self.bc = ConvBN(cin, c(w, 48), 3, s=2, p=1, bn=bn)
        self.bp = nn.MaxPool2d(3, 2, 1)
        self.out_ch = c(w, 48) + cin

    def forward(self, x):
        return torch.cat([self.bc(x), self.bp(x)], 1)


class InceptionB(nn.Module):
    """7x7 module: 1x1 | 1x1->1x3->3x1 | 1x1->(1x3->3x1)x2 | avgpool->1x1."""

    def __init__(self, cin, w, reduce=True, asym=True, bn=True):
        super().__init__()
        r = (lambda n: c(w, n)) if reduce else (lambda n: cin)
        k3 = InceptionA._k3
        self.b1 = ConvBN(cin, c(w, 32), 1, bn=bn)
        self.b7 = nn.Sequential(*( [ConvBN(cin, r(24), 1, bn=bn)] if reduce else [] ), *k3(r(24), c(w, 32), asym, bn))
        self.bd = nn.Sequential(*( [ConvBN(cin, r(24), 1, bn=bn)] if reduce else [] ),
                                *k3(r(24), c(w, 32), asym, bn), *k3(c(w, 32), c(w, 32), asym, bn))
        self.bp = nn.Sequential(nn.AvgPool2d(3, 1, 1), ConvBN(cin, c(w, 32), 1, bn=bn))
        self.out_ch = 4 * c(w, 32)

    def forward(self, x):
        return torch.cat([self.b1(x), self.b7(x), self.bd(x), self.bp(x)], 1)


class SingleBranch(nn.Module):
    """Ablation: replace a multi-branch module by one 3x3 conv with the same output width."""

    def __init__(self, cin, cout, bn=True):
        super().__init__()
        self.f = ConvBN(cin, cout, 3, bn=bn)
        self.out_ch = cout

    def forward(self, x):
        return self.f(x)


class MiniInception(nn.Module):
    def __init__(self, width: float = 1.0, branches: str = "multi", reduce: bool = True, asym: bool = True,
                 bn: bool = True, gap: bool = True, dropout: float = 0.2):
        super().__init__()
        w = width
        self.stem = nn.Sequential(ConvBN(1, c(w, 32), 3, bn=bn), ConvBN(c(w, 32), c(w, 32), 3, bn=bn),
                                  nn.MaxPool2d(2))  # 28 -> 14
        ch = c(w, 32)
        if branches == "multi":
            a1 = InceptionA(ch, w, reduce, asym, bn); ch = a1.out_ch
            a2 = InceptionA(ch, w, reduce, asym, bn); ch = a2.out_ch
            red = ReductionA(ch, w, bn); ch = red.out_ch
            b1 = InceptionB(ch, w, reduce, asym, bn); ch = b1.out_ch
            b2 = InceptionB(ch, w, reduce, asym, bn); ch = b2.out_ch
        elif branches == "single":
            ref = MiniInception(width, "multi", reduce, asym, bn, gap)  # match each stage's width
            a1 = SingleBranch(ch, ref.blocks[0].out_ch, bn); ch = a1.out_ch
            a2 = SingleBranch(ch, ref.blocks[1].out_ch, bn); ch = a2.out_ch
            red = nn.Sequential(nn.MaxPool2d(2), SingleBranch(ch, ref.blocks[2].out_ch, bn)); red.out_ch = ref.blocks[2].out_ch; ch = red.out_ch
            b1 = SingleBranch(ch, ref.blocks[3].out_ch, bn); ch = b1.out_ch
            b2 = SingleBranch(ch, ref.blocks[4].out_ch, bn); ch = b2.out_ch
        else:
            raise ValueError(branches)
        self.blocks = nn.Sequential(a1, a2, red, b1, b2)
        self.feat_ch = ch
        self.gap = gap
        if gap:
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(ch, 10))
        else:  # ablation: flatten 7x7 maps + hidden FC layer, as in classic CNNs
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(ch * 49, 128), nn.ReLU(inplace=True),
                                      nn.Dropout(dropout), nn.Linear(128, 10))

    def feature_maps(self, x):
        return self.blocks(self.stem(x))

    def features(self, x):
        f = self.feature_maps(x)
        return f.mean((2, 3)) if self.gap else torch.flatten(f, 1)

    def forward(self, x):
        f = self.feature_maps(x)
        if self.gap:
            f = f.mean((2, 3))
        return self.head(f)


def build_model(name: str, **kw) -> nn.Module:
    if name == "official":
        return OfficialNet()
    if name == "mini_inception":
        return MiniInception(**kw)
    raise ValueError(name)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
