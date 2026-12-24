"""Fine-tune Micro on whole 40 s calls through its own gate: train.py OUT [options]

The loss is what the gate's output does to the call: caller sound removed, and other people's sound let through.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from net import SmallNet, load, pack, widen
from paths import RUNS, TRACKS, WEIGHTS

FRAMES, WIDTH = 1250, 104
KINDS = ["quiet", "noise", "voices", "both", "crowd", "six", "nobody", "rival"]
BANDS = torch.tensor([1, 1, 1, 1, 0.7, 0.5, 0.4, 0.3])
BANDS = BANDS / BANDS.sum()


def rows(name):
    size = (TRACKS / f"{name}.f16").stat().st_size // (FRAMES * WIDTH * 2)
    return np.memmap(TRACKS / f"{name}.f16", "<f2", "r", shape=(size, FRAMES, WIDTH))


def targets(e):
    """Energies, the caller's usual level per band, and when the caller is speaking."""
    c, v, n = (10 ** e).split(8, -1)
    total = c.sum(-1)
    loud = total > total.amax(1, keepdim=True) * 1e-3
    q = torch.where(loud, total, torch.nan).nanquantile(0.8, 1)
    here = q > 1e-7
    frame = (total > 0.6 * q[:, None]).float() * here[:, None]
    ref = (c * frame[..., None]).sum(1) / frame.sum(1).clamp_min(1)[:, None]
    other = v.mean(1) * 6
    ref = torch.where(here[:, None], ref, other).clamp_min(1e-7)
    ref = torch.maximum(ref, ref.amax(1, keepdim=True) * 1e-3)[:, None]
    share = 10 * torch.log10(total / q.clamp_min(1e-7)[:, None] + 1e-9)
    return c, v, n, ref, share, here


def gate(y, a):
    raw = a.y0 * y[..., 0] + a.y1 * y[..., 1]
    ramp = torch.arange(raw.shape[1]) * -np.log(a.rel)
    hold = (torch.cummax(raw.clamp_min(1e-6).log() + ramp, 1)[0] - ramp).exp()
    t = ((hold - a.lo) / (a.hi - a.lo)).clamp(0, 1)
    g = t * t * (3 - 2 * t)
    return raw, hold, g, g[..., None] * (1 - a.mask + a.mask * y[..., 8:] ** 2)


def compressed(x, ref):
    return (x / ref + 1e-3) ** 0.3 - 1e-3**0.3


def costs(g, c, v, n, ref):
    p = g * g
    # The recognizer hears a caller 10 dB down perfectly well, so only deep cuts count.
    lost = (compressed(c, ref) * 0.01 / (p + 0.01) * BANDS).sum(-1)
    alone = v / (v + c + 1e-9)
    # Nor does it mind others 10 dB down. They have to be gone, or half-open becomes the safe bet.
    leak = (compressed(v, ref) * p / (p + 0.01) * alone * BANDS).sum(-1)
    hiss = (compressed(p * n, ref) * (n / (n + c + 1e-9)) * BANDS).sum(-1)
    return lost, leak, hiss


def loss(net, x, a):
    y = net(x[..., :80])
    c, v, n, ref, share, here = targets(x[:, 1:, 80:])
    raw, hold, g, gains = gate(y, a)
    lost, leak, hiss = costs(gains, c, v, n, ref)
    main = a.keep * lost.mean() + leak.mean() + a.hiss * hiss.mean()
    # Direct label for the gate score, so frames far from the threshold still learn.
    on = ((share + 27) / 9).clamp(0, 1) * here[:, None]
    voice = v.sum(-1) / ref.sum(-1)
    off = (1 - on) * (0.15 + (voice / 0.03).clamp(0, 1))
    raw = raw.clamp(1e-4, 1 - 1e-4)
    bce = -(a.keep * on * raw.log() + off * (1 - raw).log()).mean()
    return main + a.label * bce, (lost, leak, hold, g, share, voice, here)


@torch.no_grad()
def judge(net, x, kinds, a):
    out = [loss(net, b, a)[1] for b in x.split(20)]
    lost, leak, hold, g, share, voice, here = (torch.cat(v) for v in zip(*out))
    on = (share > -18) & here[:, None]
    other = (share < -28) & (voice > 0.01)
    shut, through = (g < 0.25) & on, (g > 0.1) & other
    r = dict(lost=lost.mean(), leak=leak.mean(), cut=shut.sum() / on.sum(), passed=through.sum() / other.sum())
    # Words are lost in runs, so count stretches of 160 ms or more too.
    runs = torch.nn.functional.avg_pool1d(shut.float()[:, None], 5, 1)[:, 0] > 0.99
    r["runs"] = runs.sum() / on.sum()
    # Others let through if the threshold were set to cut 1% or 3% of the caller. Free of gate constants.
    for q in (1, 3):
        r[f"at{q}"] = (hold[other] > hold[on].kthvalue(max(1, int(on.sum() * q / 100)))[0]).float().mean()
    by = " ".join(f"{k}:{100 * shut[kinds == i].sum() / on[kinds == i].sum().clamp_min(1):.1f}/{100 * through[kinds == i].sum() / other[kinds == i].sum().clamp_min(1):.0f}" for i, k in enumerate(KINDS))
    return {k: float(v) for k, v in r.items()}, by


def text(r, by, a):
    return f"cost {a.keep * r['lost'] + r['leak']:.4f} lost {r['lost']:.4f} leak {r['leak']:.4f} cut {100 * r['cut']:.2f}% runs {100 * r['runs']:.2f}% passed {100 * r['passed']:.1f}% at1 {100 * r['at1']:.1f} at3 {100 * r['at3']:.1f} | {by}"


def stream(queue, seed, batch, frames):
    """Mix fresh calls in a second process."""
    from tracks import Mixer

    mixer, rng = Mixer(frames), np.random.default_rng(seed)
    while True:
        out = []
        for _ in range(batch):
            out.append(mixer.call(rng))
        queue.put(np.stack(out))


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out")
    p.add_argument("--start", default=str(WEIGHTS / "micro-32.nfw"), help="a packed .nfw, a .pt checkpoint, or none")
    p.add_argument("--data", default="a,b")
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--keep", type=float, default=2.0, help="how much worse a lost caller is than a leak")
    p.add_argument("--hiss", type=float, default=0.05)
    p.add_argument("--label", type=float, default=0.15)
    p.add_argument("--frames", type=int, default=625)
    p.add_argument("--masked", type=float, default=0.25)
    p.add_argument("--depth", type=float, default=0.95, help="band mask strength while training")
    p.add_argument("--judged", type=float, default=0.95, help="band mask strength when choosing a checkpoint")
    p.add_argument("--fresh", type=float, default=0.8, help="share of steps on freshly mixed calls")
    p.add_argument("--seed", type=int, default=1)
    for k, v in dict(y0=0.8, y1=0.2, lo=0.12, hi=0.56, rel=0.76, mask=0.0).items():
        p.add_argument(f"--{k}", type=float, default=v)
    return p.parse_args()


def main():
    a = options()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = RUNS / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a)))
    val = torch.from_numpy(np.array(rows("val"), "float32"))
    names = (TRACKS / "val.kinds").read_text().split()
    val = val[: len(names)]
    names = names[: len(val)]
    kinds = torch.tensor([KINDS.index(k) for k in names])
    if (TRACKS / "v-noise.json").exists():
        # Rivals from held-out voices, rooms and noises. Six-voice clips no longer count for the choice.
        from tracks import Mixer

        mixer, r2 = Mixer(FRAMES, "v"), np.random.default_rng(77)
        val = torch.cat([val, torch.from_numpy(np.stack([mixer.call(r2, "rival") for _ in range(100)]))])
        kinds = torch.cat([kinds, torch.full((100,), KINDS.index("rival"))])
        val, kinds = val[kinds != KINDS.index("six")], kinds[kinds != KINDS.index("six")]
    net = SmallNet(a.hidden) if a.start == "none" else load(a.start)
    if len(net.embed.bias) != a.hidden:
        net = widen(net, a.hidden)
    a.mask = a.judged
    print("start", text(*judge(net, val, kinds, a), a), flush=True)
    ema = {k: v.clone() for k, v in net.state_dict().items()}
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4, betas=(0.9, 0.98))
    at = lambda s: min(1, s / 100) * (0.04 + 0.96 * 0.5 * (1 + np.cos(np.pi * s / a.steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, at)
    import multiprocessing as mp

    queue = mp.get_context("spawn").Queue(6)
    if a.fresh:
        mp.get_context("spawn").Process(target=stream, args=(queue, a.seed, a.batch, a.frames), daemon=True).start()
    t, seen, best = time.time(), [], float("inf")
    for step in range(1, a.steps + 1):
        if step % 200 == 1:
            data = [rows(n) for n in a.data.split(",")]
            ends = np.cumsum([len(d) for d in data])
        if rng.random() < a.fresh:
            x = queue.get()
        else:
            pick = np.sort(rng.choice(ends[-1], a.batch, replace=False))
            x = np.stack([data[i][j - (ends[i - 1] if i else 0)] for j in pick for i in [int(np.searchsorted(ends, j, "right"))]]).astype("float32")
            at0 = int(rng.integers(0, FRAMES - a.frames + 1)) if a.frames < FRAMES and rng.random() < 0.6 else 0
            x = x[:, at0 : at0 + a.frames]
        # Mostly one broadband gain, sometimes with the band mask, so the weights work with both.
        a.mask = a.depth if rng.random() < a.masked else 0.0
        value, _ = loss(net, torch.from_numpy(x), a)
        a.mask = a.judged
        opt.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        opt.step()
        sched.step()
        seen.append(value.item())
        for k, v in net.state_dict().items():
            ema[k].lerp_(v, 0.01)
        if step % 200 == 0 or step in (20, a.steps):
            other = SmallNet(a.hidden)
            other.load_state_dict(ema)
            r, by = judge(other, val, kinds, a)
            print(step, f"{time.time() - t:.0f}s calls {ends[-1]} train {np.mean(seen[-200:]):.4f}", text(r, by, a), flush=True)
            torch.save(ema, out / "last.pt")
            cost = a.keep * r["lost"] + r["leak"]
            if cost < best:
                best = cost
                print("  kept", flush=True)
                torch.save(ema, out / "best.pt")
                pack(other, out / "best.nfw")


if __name__ == "__main__":
    main()
