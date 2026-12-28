"""The network, its input features and its packed file format. The filter in src/ computes the same features."""

import hashlib

import numpy as np
import torch
from scipy import fft, signal
from torch import nn

# One decision per 32 ms, from a 256-point transform of 8 kHz audio (pairs of 16 kHz samples averaged).
HOP = 512
WIDTHS = np.repeat([2, 4, 8], [16, 8, 8])
START = np.cumsum(WIDTHS) - WIDTHS
WINDOW = (0.25 + 0.75 * np.sin((np.arange(256) + 0.5) * np.pi / 256)).astype("float32")


def log_energy(x):
    # Linear interpolation of log2 between successive powers of two.
    return (x.astype("float32").view("int32") - 1065353216).astype("float32") * (2.0**-26)


def envelope(x, decay):
    t = np.arange(x.shape[1], dtype="float32")[None, :, None] * decay
    return np.maximum.accumulate(x + t, axis=1) - t


def from_power(energy):
    """80 features per frame from the 128 bins' energy: calls x frames x 128."""
    bands = np.add.reduceat(energy, START, axis=-1) / WIDTHS.astype("float32")
    local = log_energy(bands + np.float32(1e-9)) + 1.0
    avg = signal.lfilter([np.float32(0.09)], np.array([1.0, -0.91], np.float32), local, axis=1)
    # Loudness relative to recent peaks separates quiet rooms from quiet voices.
    coarse = log_energy(bands.reshape(*local.shape[:2], 8, 4).mean(-1) + np.float32(1e-9)) + 1.0
    return np.concatenate(
        [local, local - avg, coarse - envelope(coarse, 0.006), coarse - envelope(coarse.max(-1, keepdims=True), 0.003)], -1
    )


def features(mono):
    return from_power(np.abs(fft.rfft(mono * WINDOW, axis=-1)[..., :128]) ** 2)


class SmallNet(nn.Module):
    """Outputs 0 and 1 say whether the caller is speaking, 8 to 15 are gains for 1 kHz bands.

    Outputs 2 to 7 were extra targets for the first network and are unused since.
    """

    def __init__(self, hidden=32):
        super().__init__()
        self.embed = nn.Linear(80, hidden)
        self.a = nn.GRU(hidden, hidden, batch_first=True)
        self.b = nn.GRU(hidden, hidden, batch_first=True)
        self.out = nn.Linear(3 * hidden, 16)

    def forward(self, x):
        h = self.embed(x).tanh()
        a = self.a(h)[0]
        b = self.b(a)[0]
        return self.out(torch.cat([h[:, :-1], a[:, 1:], b[:, 1:]], -1)).sigmoid()


def quantize(matrix, input_scale):
    # Every output has its own scale. The row sum bound keeps even a prefix of
    # a dot product inside i32 for every possible vector of signed 16-bit inputs.
    x = np.asarray(matrix, dtype=np.float64)
    if not np.isfinite(x).all() or x.shape[0] % 16 or x.shape[1] % 2:
        raise ValueError("Invalid layer")
    limit = (2**31 - 1) // 32768
    scale = np.minimum(
        32767 / np.abs(x).max(1).clip(min=1e-8),
        (limit - 0.5 * x.shape[1]) / np.abs(x).sum(1).clip(min=1e-8),
    )
    q = np.rint(x * scale[:, None]).astype("int64")
    if np.abs(q).max() > 32767 or np.abs(q).sum(1).max() > limit:
        raise ValueError("Unsafe fixed-point range")
    # Each dot instruction consumes two inputs for eight adjacent outputs.
    pairs = q.reshape(-1, 16, x.shape[1] // 2, 2).transpose(0, 2, 1, 3)
    return pairs.astype("<i2"), (1 / (input_scale * scale)).astype("<f4")


def pack(model, path):
    def gru(x):
        r, z, n = torch.chunk(x, 3)
        return torch.cat([z, r, n])

    def layer(weights, bias, scale=32767):
        packed, unscale = quantize(weights.detach().numpy(), scale)
        return packed, unscale, bias.detach().numpy().astype("<f4")

    parts = list(layer(model.embed.weight, model.embed.bias, 4096))
    for block in (model.a, model.b):
        for side in ("ih", "hh"):
            parts.extend(layer(gru(getattr(block, f"weight_{side}_l0")), gru(getattr(block, f"bias_{side}_l0"))))
    parts.extend(layer(model.out.weight, model.out.bias))
    data = b"".join(part.tobytes() for part in parts)
    path.write_bytes(data)
    print(path.name, len(data), hashlib.sha256(data).hexdigest())


def restore(path, hidden=32):
    """A network from its packed file. Weights come back rounded to 16 bits."""
    net = SmallNet(hidden)
    with open(path, "rb") as f:

        def layer(p, b, scale, gru=False):
            n, m = p.shape
            w = np.fromfile(f, "<i2", m * n).reshape(n // 16, m // 2, 16, 2).transpose(0, 2, 1, 3).reshape(n, m)
            w = w * (np.fromfile(f, "<f4", n) * scale)[:, None]
            bias = np.fromfile(f, "<f4", n)
            if gru:
                h = n // 3
                order = np.r_[h : 2 * h, :h, 2 * h : n]
                w, bias = w[order], bias[order]
            p.data.copy_(torch.from_numpy(w))
            b.data.copy_(torch.from_numpy(bias))

        layer(net.embed.weight, net.embed.bias, 4096)
        for r in (net.a, net.b):
            for s in ("ih", "hh"):
                layer(getattr(r, f"weight_{s}_l0"), getattr(r, f"bias_{s}_l0"), 32767, True)
        layer(net.out.weight, net.out.bias, 32767)
        assert not f.read(1)
    return net


def widen(small, hidden):
    """The same function in a larger network: new units start unheard by the old ones."""
    net, h = SmallNet(hidden), small.embed.out_features
    with torch.no_grad():
        net.embed.weight[:h], net.embed.bias[:h] = small.embed.weight, small.embed.bias
        for a, b in ((net.a, small.a), (net.b, small.b)):
            for g in range(3):
                new, old = slice(g * hidden, g * hidden + h), slice(g * h, g * h + h)
                for s in ("ih", "hh"):
                    w = getattr(a, f"weight_{s}_l0")
                    w[new] = 0
                    w[new, :h] = getattr(b, f"weight_{s}_l0")[old]
                    getattr(a, f"bias_{s}_l0")[new] = getattr(b, f"bias_{s}_l0")[old]
        net.out.weight[:] = 0
        for i in range(3):
            net.out.weight[:, i * hidden : i * hidden + h] = small.out.weight[:, i * h : i * h + h]
        net.out.bias[:] = small.out.bias
    return net


def load(path):
    """A packed .nfw file of any width, or a .pt checkpoint."""
    path = str(path)
    if path.endswith(".nfw"):
        size = {36224: 32, 121472: 64, 439424: 128}[len(open(path, "rb").read())]
        return restore(path, size)
    state = torch.load(path, weights_only=True, map_location="cpu")
    net = SmallNet(len(state["embed.bias"]))
    net.load_state_dict(state)
    return net
