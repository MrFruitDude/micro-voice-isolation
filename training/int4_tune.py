"""Recover Micro accuracy with 4-bit GRU weights. Only simulated training calls enter this script."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from calls import Calls, Corpus
from littlebit import MATRICES, decode, encode
from net import features, load, pack
from paths import WEIGHTS
from torch.func import functional_call


def mixtures(count, frames, seed):
    """Balance general calls with meetings where quieter speech fills the caller's pauses."""
    sim = Calls(Corpus("train", "train"))
    rng = np.random.default_rng(seed)
    x = []
    for i in range(count):
        n = frames * 512
        if i % 2:
            # Two separate voices with independent pauses, room coloration and mic gain.
            a, b = rng.choice(len(sim.c.readers), 2, replace=False)
            near = sim.turns(rng, a, n, rng.uniform(0.8, 3.5))
            far = sim.turns(rng, b, n, rng.uniform(0.15, 1.3))
            near = sim.room(near, rng, rng.uniform(-32, -8))
            far = sim.room(far, rng, rng.uniform(-4, 14))
            far *= np.float32(10 ** (-rng.uniform(10, 42) / 20))
            floor = rng.standard_normal(n, dtype="float32") * np.float32(10 ** (-rng.uniform(55, 92) / 20))
            caller, other = sim.device(rng, near, far + floor)
        else:
            caller, other = sim.call(rng, n)
        x.append((caller + other).reshape(frames, 256, 2).mean(-1))
        if len(x) == 16:
            yield torch.from_numpy(features(np.stack(x)))
            x.clear()
    if x:
        yield torch.from_numpy(features(np.stack(x)))


def rounded(x, levels):
    unit = (x.detach().abs().amax(1, keepdim=True) / levels).clamp_min(1e-7)
    if levels == 7:
        unit = unit.half().float()
    return (x / unit).round().clamp(-levels, levels) * unit


def student(model, batch):
    # Use the exact storage precision on the forward pass and a straight-through gradient.
    params = {}
    for name, p in model.named_parameters():
        q = rounded(p, 7) if name in MATRICES else p.half().float()
        params[name] = p + (q - p).detach()
    return functional_call(model, params, batch)


def error(y, target):
    gate = F.binary_cross_entropy(y[..., :2].clamp(1e-6, 1 - 1e-6), target[..., :2], reduction="none")
    return (0.8 * gate[..., 0] + 0.2 * gate[..., 1]).mean() + (y[..., 8:] - target[..., 8:]).square().mean()


def tune(width, batches, target, steps, seed):
    model = load(WEIGHTS / f"micro-{width}.nfw")
    opt = torch.optim.Adam(model.parameters(), lr=0.00035 if width == 128 else 0.0008)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-5)
    rng = torch.Generator().manual_seed(seed)
    valid = slice(-48, None)
    best = math.inf
    for step in range(steps + 1):
        if step % 50 == 0 or step == steps:
            with torch.no_grad():
                loss = error(student(model, batches[valid]), target[valid]).item()
            if not math.isfinite(loss):
                raise ValueError("Non-finite validation loss")
            if step == 0:
                initial = loss
            if loss < best:
                best, best_step, packed = loss, step, encode(model, [])
        if step == steps:
            break
        idx = torch.randint(len(batches) - 48, (12,), generator=rng)
        opt.zero_grad(set_to_none=True)
        error(student(model, batches[idx]), target[idx]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
        schedule.step()
    print(f"Micro-{width}: validation {initial:.6f} -> {best:.6f} at step {best_step}", flush=True)
    return packed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--widths", nargs="+", type=int, choices=(32, 64, 128), default=[32, 64, 128])
    p.add_argument("--steps", type=int, default=700)
    p.add_argument("--seed", type=int, default=2307)
    args = p.parse_args()
    if args.steps < 1:
        p.error("expected positive training steps")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    batches = torch.cat(list(mixtures(560, 256, args.seed)))
    print("Generated", len(batches), "training-bank calls", flush=True)
    teacher = load(WEIGHTS / "micro-128.nfw")
    with torch.no_grad():
        for w in teacher.parameters():
            if w.ndim == 2:
                w.copy_(rounded(w, 127))
        target = torch.cat([teacher(batch) for batch in batches.split(16)])
    for width in args.widths:
        data = tune(width, batches, target, args.steps, args.seed)
        for label in ("qat", "strict"):
            if label == "strict":
                # A second choice for calibration: reduce both speech logits by one.
                candidate = decode(data)
                with torch.no_grad():
                    candidate.out.bias[:2].sub_(1)
                data = encode(candidate, [])
            compact = args.out / f"{label}-{width}.mlb"
            compact.write_bytes(data)
            restored = decode(compact.read_bytes())
            if encode(restored, []) != data:
                raise ValueError("Unstable 4-bit round trip")
            pack(restored, compact.with_suffix(".nfw"))


if __name__ == "__main__":
    main()
