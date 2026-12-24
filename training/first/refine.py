"""Extend a Micro checkpoint on longer calls with different talkers, gaps and processing."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from long_calls import LongCalls
from sources import save_best
from train import HOP, Calls, SmallNet, loss, prepare


def fit(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    net = SmallNet()
    init = torch.load(args.start, weights_only=True, map_location="cpu")
    net.load_state_dict(init["weights"])
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    start = time.monotonic()
    # Include original and extended conditions. Hold all development mixtures
    # fixed before creating any training data.
    dev = Calls(args.data, False, 256 * HOP)
    short = [prepare(dev, rng, 24) for _ in range(6)]
    del dev
    dev = LongCalls(args.data, False, args.frames * HOP)
    long = [prepare(dev, rng, 16) for _ in range(8)]
    dev.length = 1920 * HOP
    long.extend(prepare(dev, rng, 4) for _ in range(4))
    del dev

    @torch.no_grad()
    def measure():
        a, b = [
            float(np.mean([loss(net, row).item() for row in group]))
            for group in (short, long)
        ]
        return a, b, 0.33 * a + 0.67 * b

    a, b, best = measure()
    print("initial", init["step"], "short", a, "long", b, "combined", best, flush=True)
    save_best(out / "best.pt", net, 0, best)
    train = LongCalls(args.data, True, args.frames * HOP)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0009, weight_decay=0.0004)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.steps, eta_min=0.000025
    )
    # Keep the cache bounded on small hosts. Draw continuous spans from a call,
    # always starting at the beginning so that peak history and the GRU agree.
    cache = torch.empty((args.cache, args.frames, 96))
    count = 0
    for step in range(1, args.steps + 1):
        fresh = 4 if count < 128 else args.fresh
        rows = prepare(train, rng, fresh)
        cache[(torch.arange(fresh) + count) % args.cache] = rows
        count += fresh
        selected = torch.randint(0, min(count, args.cache), (args.batch,))
        rows = cache[selected]
        opt.zero_grad(set_to_none=True)
        error = loss(net, rows)
        error.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step in (1, 25, args.steps) or step % 250 == 0:
            a, b, metric = measure()
            if metric < best:
                best = metric
                save_best(out / "best.pt", net, step, metric)
            print(
                step,
                "short",
                round(a, 6),
                "long",
                round(b, 6),
                "combined",
                round(metric, 6),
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
    p.add_argument("start", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=34710)
    p.add_argument("--frames", type=int, default=768)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--steps", type=int, default=9500)
    p.add_argument("--fresh", type=int, default=2)
    p.add_argument("--cache", type=int, default=2304)
    fit(p.parse_args())
