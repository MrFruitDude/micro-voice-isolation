"""Network, features, rendering and loss, for any device. Self-contained: torch and numpy only.

The features are those of ../net.py, computed on the device.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

BINS = 128
WIDTHS = np.repeat([2, 4, 8], [16, 8, 8])
START = np.r_[np.cumsum(WIDTHS) - WIDTHS, BINS]
GATE = dict(y0=0.8, y1=0.2, lo=0.12, hi=0.56, rel=0.76)


class SmallNet(nn.Module):
    def __init__(self, hidden=64, inputs=80):
        super().__init__()
        self.embed = nn.Linear(inputs, hidden)
        self.a = nn.GRU(hidden, hidden, batch_first=True)
        self.b = nn.GRU(hidden, hidden, batch_first=True)
        self.out = nn.Linear(3 * hidden, 16)

    def forward(self, x):
        h = self.embed(x).tanh()
        a = self.a(h)[0]
        b = self.b(a)[0]
        return self.out(torch.cat([h[:, :-1], a[:, 1:], b[:, 1:]], -1)).sigmoid()


def log_energy(x):
    """log2 with a straight line inside each octave, as in the filter."""
    return (x.float().contiguous().view(torch.int32) - 1065353216).float() * 2.0**-26


def fade(x, decay):
    """A peak that falls by `decay` a frame."""
    t = torch.arange(x.shape[1], device=x.device, dtype=x.dtype)[None, :, None] * decay
    return torch.cummax(x + t, 1)[0] - t


def smooth(x, keep=0.91):
    """Running average from zero, as a convolution."""
    n = 160
    k = (1 - keep) * keep ** torch.arange(n - 1, -1, -1, device=x.device, dtype=x.dtype)
    b, t, c = x.shape
    y = F.conv1d(F.pad(x.transpose(1, 2).reshape(b * c, 1, t), (n - 1, 0)), k[None, None])
    return y.view(b, c, t).transpose(1, 2)


def features(power, fine=False):
    """80 inputs from the energy in 128 bins, and with `fine` 128 more: each bin against its band."""
    bands = torch.stack([power[..., a:b].mean(-1) for a, b in zip(START[:-1], START[1:])], -1)
    local = log_energy(bands + 1e-9) + 1
    coarse = log_energy(bands.unflatten(-1, (8, 4)).mean(-1) + 1e-9) + 1
    x = [local, local - smooth(local), coarse - fade(coarse, 0.006), coarse - fade(coarse.amax(-1, keepdim=True), 0.003)]
    if fine:
        x.append(log_energy(power + 1e-9) + 1 - local.repeat_interleave(torch.from_numpy(WIDTHS).to(local.device), -1))
    return torch.cat(x, -1)


def render(store, batch, chunk=1 << 18, fine=False):
    """Features and log energies of a batch of recipes. store is [frames, 256] of half floats on the device."""
    src, dst, gain, h, g2, e = (torch.from_numpy(v).to(store.device, non_blocking=True) for v in batch)
    b, n = g2.shape
    z = torch.zeros(b * n, 256, device=store.device)
    for s, d, g in zip(src.split(chunk), dst.split(chunk), gain.split(chunk)):
        z.index_add_(0, d, store[s.long()].float() * g[:, None])
    power = z.view(b * n, BINS, 2).square().sum(-1).view(b, n, BINS) * h[:, None].square() * g2[..., None] + 2e-8
    return features(power, fine), e


def bands(like):
    w = torch.tensor([1, 1, 1, 1, 0.7, 0.5, 0.4, 0.3], device=like.device)
    return w / w.sum()


def targets(e):
    """Energies, the caller's usual level per band, and when the caller is speaking."""
    c, v, n = (10 ** e.float()).split(8, -1)
    total = c.sum(-1)
    loud = total > total.amax(1, keepdim=True) * 1e-3
    q = torch.where(loud, total, torch.nan).nanquantile(0.8, 1)
    here = q > 1e-7
    frame = (total > 0.6 * q[:, None]).float() * here[:, None]
    ref = (c * frame[..., None]).sum(1) / frame.sum(1).clamp_min(1)[:, None]
    ref = torch.where(here[:, None], ref, v.mean(1) * 6).clamp_min(1e-7)
    ref = torch.maximum(ref, ref.amax(1, keepdim=True) * 1e-3)[:, None]
    share = 10 * torch.log10(total / q.clamp_min(1e-7)[:, None] + 1e-9)
    return c, v, n, ref, share, here


def gate(y, mask=0.95):
    raw = GATE["y0"] * y[..., 0] + GATE["y1"] * y[..., 1]
    ramp = torch.arange(raw.shape[1], device=y.device) * -np.log(GATE["rel"]).astype("float32")
    hold = (torch.cummax(raw.clamp_min(1e-6).log() + ramp, 1)[0] - ramp).exp()
    t = ((hold - GATE["lo"]) / (GATE["hi"] - GATE["lo"])).clamp(0, 1)
    g = t * t * (3 - 2 * t)
    return raw, hold, g, g[..., None] * (1 - mask + mask * y[..., 8:] ** 2)


def compressed(x, ref):
    return (x / ref + 1e-3) ** 0.3 - 1e-3**0.3


def audible(v, n, ref, down=1e-4, cover=0.3):
    """0 to 1 per band: could a recognizer make out these other voices if they were let through?"""
    return v / (v + cover * n + down * ref)


def turns(share, here, near, pause, reach=16):
    """How far under the caller a voice stays readable (as a share of energy), per frame.

    Within half a second of the caller's speech the recognizer hears both in one turn, and faint words drown beside the
    caller's. Further away the faint voice is a turn of its own and its level hardly matters.
    """
    talk = ((share > -25) & here[:, None]).float()[:, None]
    beside = F.max_pool1d(talk, 2 * reach + 1, 1, reach)[:, 0]
    return (beside * near + (1 - beside) * pause)[..., None]


def objective(net, x, e, a, t=None):
    """a: keep, hiss, label, far, near_down, pause_down, near_cover, pause_cover. t: targets(e[:, 1:]) when already known."""
    y = net(x)
    c, v, n, ref, share, here = t or targets(e[:, 1:])
    w = bands(y)
    raw, hold, g, gains = gate(y)
    p = gains * gains
    lost = (compressed(c, ref) * 0.01 / (p + 0.01) * w).sum(-1)
    price, there = compressed(v, ref), 0
    if a["far"]:
        heard = audible(v, n, ref, turns(share, here, a["near_down"], a["pause_down"]), turns(share, here, a["near_cover"], a["pause_cover"]))
        price, there = torch.maximum(price, a["far"] * 0.3 * heard), (heard * w).sum(-1)
    leak = (price * p / (p + 0.01) * v / (v + c + 1e-9) * w).sum(-1)
    if a["over"] != 1:
        leak = leak * (1 - (1 - a["over"]) * ((share > -15) & here[:, None]).float())
    hiss = (compressed(p * n, ref) * n / (n + c + 1e-9) * w).sum(-1)
    voice = v.sum(-1) / ref.sum(-1)
    on = ((share + 27) / 9).clamp(0, 1) * here[:, None]
    off = (1 - on) * (0.15 + torch.maximum((voice / 0.03).clamp(0, 1), torch.as_tensor(there, device=y.device)))
    raw = raw.clamp(1e-4, 1 - 1e-4)
    bce = -(a["keep"] * on * raw.log() + off * (1 - raw).log()).mean()
    return a["keep"] * lost.mean() + leak.mean() + a["hiss"] * hiss.mean() + a["label"] * bce


@torch.no_grad()
def judge(net, x, e, t):
    """Mean lost, leak and heard per call: the numbers of judge.py."""
    c, v, n, ref, share, here = t
    y = net(x)
    w = bands(y)
    p = gate(y)[3] ** 2
    open_ = p / (p + 0.01) * v / (v + c + 1e-9) * w
    lost = (compressed(c, ref) * 0.01 / (p + 0.01) * w).sum(-1).mean(1)
    price = compressed(v, ref)
    return torch.stack([lost, (price * open_).sum(-1).mean(1), (torch.maximum(price, 0.3 * audible(v, n, ref)) * open_).sum(-1).mean(1)])
