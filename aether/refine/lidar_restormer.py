"""Range-view restoration network for rendered LiDAR sweeps (AETHER LiDAR v2).

Input: the sweep rendered by ``LidarV2Head`` on the sensor's beam grid
(log range, mean-vs-plane range gap, intensity, ray-drop probability,
opacity, incidence cosine, sensor-frame normal, beam elevation).
Output: residual log-range, intensity and a ray-drop logit correction.

Architecture: a 4-level U-Net of NAFNet blocks (gated, LayerNorm, simplified
channel attention) with circular padding in azimuth (a sweep has no left/
right border) and Restormer-style transposed (channel) self-attention at
the two coarsest levels for long-range context along the whole ring.  The
first two down-samplings halve only the azimuth: a 32-beam image cannot lose
vertical resolution early.  Everything is resolution-agnostic (any beam count
and azimuth width that divide by the strides), so one network serves every
sensor; it is trained across scenes and datasets for generalisation.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

IN_CHANNELS = 11
OUT_CHANNELS = 3


class CircularConv(nn.Conv2d):
    """Conv with circular padding along width (azimuth), replicate along height."""

    def __init__(self, cin, cout, k=3, stride=1, groups=1, bias=True):
        super().__init__(cin, cout, k, stride=stride, padding=0, groups=groups, bias=bias)
        self.p = k // 2

    def forward(self, x):
        if self.p:
            x = F.pad(x, (self.p, self.p, 0, 0), mode="circular")
            x = F.pad(x, (0, 0, self.p, self.p), mode="replicate")
        return super().forward(x)


class LayerNorm2d(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class SimpleGate(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return a * b


class NAFBlock(nn.Module):
    def __init__(self, c, expand=2):
        super().__init__()
        dw = c * expand
        self.n1 = LayerNorm2d(c)
        self.c1 = nn.Conv2d(c, dw, 1)
        self.c2 = CircularConv(dw, dw, 3, groups=dw)
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dw // 2, dw // 2, 1))
        self.c3 = nn.Conv2d(dw // 2, c, 1)
        self.n2 = LayerNorm2d(c)
        self.f1 = nn.Conv2d(c, 2 * c * expand, 1)
        self.f2 = nn.Conv2d(c * expand, c, 1)
        self.gate = SimpleGate()
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        y = self.gate(self.c2(self.c1(self.n1(x))))
        y = self.c3(y * self.sca(y))
        x = x + self.beta * y
        y = self.f2(self.gate(self.f1(self.n2(x))))
        return x + self.gamma * y


class TransposedAttention(nn.Module):
    """Restormer MDTA: attention across channels, linear in pixels."""

    def __init__(self, c, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = LayerNorm2d(c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.dw = CircularConv(3 * c, 3 * c, 3, groups=3 * c)
        self.temp = nn.Parameter(torch.ones(heads, 1, 1))
        self.proj = nn.Conv2d(c, c, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.dw(self.qkv(self.norm(x))).chunk(3, dim=1)
        q, k, v = (t.reshape(B, self.heads, C // self.heads, H * W) for t in (q, k, v))
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1) * self.temp).softmax(-1)
        return x + self.proj((attn @ v).reshape(B, C, H, W))


class Stage(nn.Module):
    def __init__(self, c, n, attention=False):
        super().__init__()
        layers = []
        for _ in range(n):
            if attention:
                layers.append(TransposedAttention(c))
            layers.append(NAFBlock(c))
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return self.body(x)


class LidarRestormer(nn.Module):
    STRIDES = [(1, 2), (1, 2), (2, 2), (2, 2)]

    def __init__(self, width: int = 24, blocks=(1, 2, 2, 4), middle: int = 2,
                 in_ch: int = IN_CHANNELS, out_ch: int = OUT_CHANNELS):
        super().__init__()
        self.intro = CircularConv(in_ch, width, 3)
        self.enc, self.down, self.up, self.dec = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c = width
        for i, (n, s) in enumerate(zip(blocks, self.STRIDES)):
            self.enc.append(Stage(c, n, attention=i >= 2))
            self.down.append(nn.Conv2d(c, 2 * c, kernel_size=s, stride=s))
            c *= 2
        self.middle = Stage(c, middle, attention=True)
        for n, s in zip(reversed(blocks), reversed(self.STRIDES)):
            self.up.append(nn.Sequential(nn.Conv2d(c, c * s[0] * s[1] // 2, 1),
                                         _Unshuffle(s)))
            c //= 2
            self.dec.append(Stage(c, n, attention=c >= width * 4))
        self.outro = CircularConv(width, out_ch, 3)
        nn.init.zeros_(self.outro.weight)
        nn.init.zeros_(self.outro.bias)

    @property
    def multiple(self) -> tuple[int, int]:
        h = w = 1
        for s in self.STRIDES:
            h *= s[0]
            w *= s[1]
        return h, w

    def forward(self, x):
        H, W = x.shape[-2:]
        mh, mw = self.multiple
        ph, pw = (-H) % mh, (-W) % mw
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        y = self.intro(x)
        skips = []
        for enc, down in zip(self.enc, self.down):
            y = enc(y)
            skips.append(y)
            y = down(y)
        y = self.middle(y)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            y = dec(up(y) + skip)
        return self.outro(y)[..., :H, :W]


class _Unshuffle(nn.Module):
    """Anisotropic pixel shuffle (inverse of a (sh, sw) strided conv)."""

    def __init__(self, s):
        super().__init__()
        self.sh, self.sw = s

    def forward(self, x):
        B, C, H, W = x.shape
        c = C // (self.sh * self.sw)
        x = x.reshape(B, c, self.sh, self.sw, H, W).permute(0, 1, 4, 2, 5, 3)
        return x.reshape(B, c, H * self.sh, W * self.sw)


# ----------------------------------------------------------- I/O helpers
def sweep_to_input(out: dict, elevations: torch.Tensor) -> torch.Tensor:
    """[1, IN_CHANNELS, H, W] network input from a ``LidarV2Head`` sweep."""
    r = out["range"].clamp(0.5, 120.0)
    H, W = r.shape
    el = elevations.to(r)[:, None].expand(H, W)
    x = torch.stack([
        torch.log(r) / 5.0,
        ((out["mean_range"] - out["range"]) / r).clamp(-1, 1),
        out["intensity"],
        torch.sigmoid(out["raydrop_logit"]),
        out["alpha"],
        out["cos_incidence"],
        out["normal"][..., 0], out["normal"][..., 1], out["normal"][..., 2],
        torch.sin(torch.deg2rad(el)) * 4.0,
        torch.zeros_like(r),           # reserved: rolling-shutter / time channel
    ], 0)
    return x[None]


def apply_output(out: dict, y: torch.Tensor) -> dict:
    """Refined sweep dict (same keys) from the network residuals."""
    r = out["range"].clamp(0.5, 120.0)
    refined = dict(out)
    refined["range"] = r * torch.exp(y[0, 0].clamp(-1, 1))
    refined["intensity"] = (out["intensity"] + y[0, 1]).clamp(0, 1)
    refined["raydrop_logit"] = out["raydrop_logit"] + y[0, 2]
    return refined


def restoration_loss(out: dict, y: torch.Tensor, gt_range, gt_intensity, hit,
                     w_range=1.0, w_int=0.5, w_drop=0.2) -> dict:
    ref = apply_output(out, y)
    h = hit > 0.5
    loss = {}
    if h.any():
        loss["range"] = w_range * F.smooth_l1_loss(torch.log(ref["range"][h]), torch.log(gt_range[h].clamp(0.5)), beta=0.02)
        loss["intensity"] = w_int * F.l1_loss(ref["intensity"][h], gt_intensity[h])
    loss["drop"] = w_drop * F.binary_cross_entropy_with_logits(ref["raydrop_logit"], (~h).float())
    return loss
