"""Train a low-compute, streaming foreground and band gain estimator on CPU."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from mixtures import Calls
from scipy import fft
from sources import save_best

sys.path.append(str(Path(__file__).resolve().parents[1]))
from net import HOP, WINDOW, SmallNet, features  # noqa: E402

def labels(x, y):
    def energies(z):
        # Each estimate applies between adjacent input block centers.
        src = z[:, 256:-256].reshape(len(x), -1, 512)
        p = np.abs(fft.rfft(src * np.tile(WINDOW, 2), axis=-1)[..., :256]) ** 2
        return p.reshape(*p.shape[:2], 8, 32).mean(axis=-1)

    a, b = energies(x), energies(y)
    s = a.mean(-1, keepdims=True)
    n = b.mean(-1, keepdims=True)
    ref = np.maximum(s.max(1, keepdims=True), 0.00005)
    p = s / (s + n + ref * 1e-5)
    ratio = a / (a + b + 1e-7)
    aux = (s / ref + 1e-6) ** 0.33
    # The first head estimates audibility over a range of speech levels.
    speech = (s / (s + n * 0.11 + ref * 0.0003)).clip(0.0, 1.0)
    return np.concatenate(
        [
            speech,
            p,
            aux,
            s / (s + n * 0.02 + ref * 0.00005),
            s / (s + n + ref * 0.002),
            s / (s + n * 2 + ref * 0.002),
            s / (s + ref * 0.001),
            s / (s + ref * 0.01),
            ratio**0.35,
        ],
        -1,
    )


def prepare(source, rng, size):
    x, y = [np.stack(t) for t in zip(*(source.mixture(rng) for _ in range(size)))]
    pair = (x + y).reshape(len(x), -1, 256, 2)
    mono = pair.mean(-1)
    # Some clients are already band-limited, others have residual aliasing.
    if rng.random() < 0.25:
        mono = pair[..., 0]
    data = np.concatenate(
        [features(mono), np.pad(labels(x, y), ((0, 0), (1, 0), (0, 0)))], -1
    )
    return torch.from_numpy(data.astype("float32"))


def loss(net, row):
    target = row[:, 1:, 80:]
    pred = net(row[:, :, :80])
    err = (target - pred).square()
    penalty = err + 1.8 * err.square()
    return (
        penalty[:, :, 0].mean()
        + 0.55 * penalty[:, :, 1:8].mean()
        + penalty[:, :, 8:].mean()
    )


def fit(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    net = SmallNet()
    print("parameters", sum(p.numel() for p in net.parameters()), flush=True)
    folder = args.out
    folder.mkdir(exist_ok=False, parents=True)
    n = args.frames * HOP
    dev = Calls(args.data, False, n)
    valid = [prepare(dev, rng, 32) for _ in range(6)]
    del dev
    train = Calls(args.data, True, n)
    # Reuse some mixtures to keep long, realistic histories affordable on CPU.
    cache = torch.empty((args.cache, args.frames, 96))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.0003)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.003, total_steps=args.steps, pct_start=0.08
    )
    start = time.monotonic()
    best = float("inf")
    count = 0
    for step in range(1, args.steps + 1):
        fresh = 12 if count < 512 else args.fresh
        data = prepare(train, rng, fresh)
        idx = (torch.arange(fresh) + count) % args.cache
        cache[idx] = data
        count += fresh
        batch = cache[torch.randint(0, min(args.cache, count), (args.batch,))]
        opt.zero_grad(set_to_none=True)
        error = loss(net, batch)
        error.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (1, 25, args.steps) or step % 250 == 0:
            with torch.no_grad():
                score = float(np.mean([loss(net, row).item() for row in valid]))
            if score < best:
                save_best(folder / "best.pt", net, step, score)
                best = score
            print(
                step,
                "dev",
                round(score, 6),
                "best",
                round(best, 6),
                "mixtures",
                count,
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=9481)
    p.add_argument("--frames", type=int, default=256)
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--cache", type=int, default=6144)
    p.add_argument("--fresh", type=int, default=4)
    fit(p.parse_args())
