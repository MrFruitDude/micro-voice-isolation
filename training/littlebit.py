"""LittleBit-2 experiment on Micro's four GRU matrices. See benchmark/LITTLEBIT.md.

The compact file is for storage. Decode to ordinary .nfw before using the native filter.
The source weights and calibration audio are not needed to decode.
"""

import argparse
import io
import math
import struct
from pathlib import Path

import numpy as np
import torch
from net import SmallNet, features, load, pack
from torch import nn
from torch.func import functional_call

HEADER = struct.Struct("<4sHH")
MATRICES = [f"{layer}.weight_{side}_l0" for layer in "ab" for side in ("ih", "hh")]


def signs(x):
    return torch.where(x >= 0, 1.0, -1.0)


def scales(x):
    # Best rank-one fit to the magnitudes, with the mean row scale set to one.
    u, s, vt = torch.linalg.svd(x.abs(), full_matrices=False)
    row = u[:, 0].abs()
    return row / row.mean(), vt[0].abs() * (s[0] * row.mean())


def product(z, scale, rows):
    left, right = z.split([rows, len(z) - rows])
    h, g, latent = scale.split([rows, len(right), z.shape[1]])
    return ((left * latent) @ right.T) * h[:, None] * g


class PathWeights(nn.Module):
    """Joint-ITQ initialization, LittleBit-2 algorithm 1, arXiv:2603.00042."""

    def __init__(self, weight, rank):
        super().__init__()
        self.rows = len(weight)
        u, s, vt = torch.linalg.svd(weight, full_matrices=False)
        z = torch.cat((u[:, :rank], vt[:rank].T)) * s[:rank].sqrt()
        rotation = torch.linalg.qr(torch.randn(rank, rank)).Q
        for _ in range(50):
            a, _, bt = torch.linalg.svd(signs(z @ rotation).T @ z)
            rotation = bt.T @ a.T
        z = z @ rotation
        h, l1 = scales(z[: self.rows])
        g, l2 = scales(z[self.rows :])
        self.z = nn.Parameter(z)
        self.scale = nn.Parameter(torch.cat((h, g, l1 * l2)))

    def forward(self):
        # SmoothSign from LittleBit, section 4.1. Only the backward pass uses tanh.
        smooth = (100 * self.z).tanh()
        binary = signs(self.z) + (smooth - smooth.detach())
        return product(binary, self.scale.half().float(), self.rows)


def factorize(model, rank):
    paths = nn.ModuleList()
    for name in MATRICES:
        w = model.get_parameter(name).detach()
        first = PathWeights(w, rank)
        paths.append(nn.ModuleList([first, PathWeights(w - first().detach(), rank)]))
    return paths


def fp16(x):
    return x.detach().numpy().astype("<f2").tobytes()


def encode(model, paths):
    """An empty path list selects the row-wise four-bit control (rank zero)."""
    width = model.embed.out_features
    rank = paths[0][0].z.shape[1] if paths else 0
    buf = bytearray(HEADER.pack(b"MLB1", width, rank))
    for name, param in model.named_parameters():
        if name not in MATRICES:
            buf.extend(fp16(param))
        elif rank:
            for path in paths[MATRICES.index(name)]:
                buf.extend(np.packbits(path.z.detach().numpy() >= 0).tobytes())
                buf.extend(fp16(path.scale))
        else:
            w = param.detach()
            unit = (w.abs().amax(1, keepdim=True) / 7).clamp_min(1e-7).half().float()
            q = (w / unit).round().clamp(-7, 7).to(torch.int8).flatten().numpy()
            buf.extend(((q[::2] & 15) | (q[1::2] << 4)).tobytes())
            buf.extend(fp16(unit))
    return bytes(buf)


@torch.no_grad()
def decode(data):
    if len(data) < HEADER.size:
        raise ValueError("Truncated Micro experiment file")
    stream = io.BytesIO(data)
    magic, width, rank = HEADER.unpack(stream.read(HEADER.size))
    if magic != b"MLB1" or width not in (32, 64, 128) or rank > width:
        raise ValueError("Invalid Micro experiment file")

    def read(count, dtype):
        return np.frombuffer(stream.read(count * np.dtype(dtype).itemsize), dtype=dtype, count=count)

    def half(count):
        return torch.from_numpy(read(count, "<f2").astype("float32"))

    model = SmallNet(width)
    for name, param in model.named_parameters():
        if name not in MATRICES:
            param.copy_(half(param.numel()).view_as(param))
        elif rank:
            n, m = param.shape
            param.zero_()
            for _ in range(2):
                bits = np.unpackbits(read((n + m) * rank // 8, "u1")).reshape(n + m, rank)
                z = torch.from_numpy(bits).float() * 2 - 1
                param.add_(product(z, half(n + m + rank), n))
        else:
            q = read(param.numel() // 2, "u1")
            pairs = np.stack([q & 15, q >> 4], axis=1).astype("int8")
            pairs[pairs >= 8] -= 16
            param.copy_(torch.from_numpy(pairs).view_as(param) * half(len(param))[:, None])
        if not torch.isfinite(param).all():
            raise ValueError("Non-finite weights")
    if stream.read(1):
        raise ValueError("Trailing data")
    return model


def calibration(seed):
    """Simulate short training calls. The scoring set uses separate readers, noise and rooms."""
    from calls import Calls, Corpus

    sim = Calls(Corpus("train", "train"))
    rng = np.random.default_rng(seed)
    batches = []
    for _ in range(11):
        calls = [sum(sim.call(rng, 128 * 512)) for _ in range(32)]
        x = np.stack(calls).reshape(32, 128, 256, 2).mean(-1)
        batches.append(torch.from_numpy(features(x)))
    return torch.cat(batches)


def distill(model, paths, x, steps, seed):
    """Match the original gate and band gains. Keep a separate calibration validation batch."""
    with torch.no_grad():
        target = torch.cat([model(batch) for batch in x.split(32)])
    # Update the two paths plus the small, uncompressed layers and biases.
    other = [v for k, v in model.named_parameters() if k not in MATRICES]
    opt = torch.optim.Adam(
        [
            {"params": [p.z for pair in paths for p in pair], "lr": 0.001},
            {"params": [p.scale for pair in paths for p in pair], "lr": 0.003},
            {"params": other, "lr": 0.0008},
        ]
    )
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    rng = torch.Generator().manual_seed(seed)

    def loss(idx):
        weights = {name: pair[0]() + pair[1]() for name, pair in zip(MATRICES, paths, strict=True)}
        y = functional_call(model, weights, x[idx])
        d = (y - target[idx]).square()
        return d[..., :2].mean() + 0.25 * d[..., 8:].mean()

    best = None
    for step in range(steps + 1):
        if step % 50 == 0 or step == steps:
            with torch.no_grad():
                value = loss(slice(-32, None)).item()
            if not math.isfinite(value):
                raise ValueError("Non-finite validation loss")
            if best is None or value < best[0]:
                best = value, step, encode(model, paths)
            if step == 0:
                initial = value
        if step == steps:
            break
        opt.zero_grad(set_to_none=True)
        loss(torch.randint(len(x) - 32, (12,), generator=rng)).backward()
        torch.nn.utils.clip_grad_norm_([*paths.parameters(), *other], 1.0)
        opt.step()
        decay.step()
    print(f"validation loss {initial:.5f} -> {best[0]:.5f} at step {best[1]}", flush=True)
    return best[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    q = sub.add_parser("fit", help="write compact models and decoded copies")
    q.add_argument("out", type=Path)
    q.add_argument("--widths", nargs="+", type=int, choices=[32, 64, 128], default=[32, 64, 128])
    q.add_argument("--steps", type=int, default=500)
    q.add_argument("--seed", type=int, default=13771)
    q.add_argument("--int4-only", action="store_true", help="write just the 4-bit control, without training")
    q = sub.add_parser("decode", help="expand an experiment file to a new native .nfw file")
    q.add_argument("source", type=Path)
    q.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.action == "decode":
        if args.output.exists():
            p.error("output already exists")
        pack(decode(args.source.read_bytes()), args.output)
        return
    if args.steps < 0:
        p.error("steps must be nonnegative")
    args.out.mkdir(exist_ok=True, parents=True)
    x = calibration(args.seed) if args.steps and not args.int4_only else None
    for width in args.widths:
        source = Path(__file__).resolve().parents[1] / "weights" / f"micro-{width}.nfw"
        # Budget only the sign bits. Even rank one exceeds 0.1 BPW with the FP16 scales.
        for variant, rank in [("tiny", round(0.1 * 3 * width / 8)), ("wide", 3 * width // 8), ("int4", 0)]:
            if args.int4_only and rank:
                continue
            name = f"{variant}-{width}"
            model = load(source)
            torch.manual_seed(args.seed)
            paths = factorize(model, rank) if rank else []
            print(name, "rank", rank, flush=True)
            if paths and args.steps:
                data = distill(model, paths, x, args.steps, args.seed)
            else:
                data = encode(model, paths)
            compact = args.out / f"{name}.mlb"
            compact.write_bytes(data)
            restored = decode(compact.read_bytes())
            pack(restored, args.out / f"{name}.nfw")
            print(name, len(data), "bytes", flush=True)


if __name__ == "__main__":
    main()
