"""Simulated calls as recipes: which stored 32 ms frame lands where, and how loud. A GPU renders them (net.render).

The odds and levels are those of ../tracks.py plus a few options. Only band energies are needed on the processor,
so a call takes about a millisecond instead of eleven.
"""

import json
from pathlib import Path

import numpy as np
from scipy import signal

RATE, FRAMES, BINS = 16000, 1250, 128
WINDOW = (0.25 + 0.75 * np.sin((np.arange(256) + 0.5) * np.pi / 256)).astype("float32")
KINDS = ["quiet", "noise", "voices", "both", "crowd", "six", "nobody", "rival"]
ODDS = [0.07, 0.09, 0.23, 0.20, 0.10, 0.05, 0.03, 0.23]
SCALE = 32 * 2 / (512 * np.square(np.tile(WINDOW, 2)).sum())
db = lambda v: np.float32(10 ** (v / 20))


def scaled(z, g):
    """z holds [source frame + 1, gain] per output frame; 0 is silence."""
    z = z.copy()
    z[:, 1:] *= g
    return z


class Tracks:
    """Names, energies and readers of every stored track. Frames are numbered through all files in this order."""

    def __init__(self, folder, names=("caller", "other", "dry", "noise"), pre="t", also=None, counts=None):
        """`also` maps a kind to another folder. Kinds without files are left out."""
        self.t, self.files, at = {}, [], 0
        first = folder
        for k in names:
            folder = (also or {}).get(k, first)
            if not (Path(folder) / f"{pre}-{k}.json").exists():
                continue
            who = np.array(json.loads((Path(folder) / f"{pre}-{k}.json").read_text()))
            who = who[: (counts or {}).get(k, len(who))]
            e = np.fromfile(Path(folder) / f"{pre}-{k}.e", "<f2", len(who) * FRAMES * 8).reshape(len(who), FRAMES, 8)
            self.t[k] = (at, e, who)
            self.files.append((Path(folder) / f"{pre}-{k}.z", len(who)))
            at += len(who)
        self.count = at


class Disk:
    """Stands in for the GPU's tensor of stored frames, and reads them from disk instead."""

    device = "cpu"

    def __init__(self, tracks):
        self.files = [np.memmap(p, "<f2", "r", shape=(n * FRAMES, 2 * BINS)) for p, n in tracks.files]
        self.starts = np.cumsum([0] + [n * FRAMES for _, n in tracks.files])

    def __getitem__(self, i):
        import torch

        i = i.numpy()
        out = np.empty((len(i), 2 * BINS), "float16")
        which = np.searchsorted(self.starts, i, "right") - 1
        for k in np.unique(which):
            on = np.flatnonzero(which == k)
            out[on] = self.files[k][i[on] - self.starts[k]]
        return torch.from_numpy(out)


class Mix:
    def __init__(self, tracks, frames=FRAMES, data=""):
        self.t, self.n, self.want = tracks.t, frames, set(filter(None, data.split(",")))
        odds = np.array(ODDS)
        if "alone" in self.want:
            odds[:2] *= 2
        if "rivals" in self.want:
            odds[-1] *= 1.7
        self.odds, self.kinds = odds / odds.sum(), list(KINDS)
        if "party" in self.want:
            self.kinds.append("party")
            self.odds = np.r_[self.odds * 0.75, 0.25]

    def track(self, rng, kind, avoid=()):
        at, e, who = self.t[kind]
        while True:
            i = int(rng.integers(len(who)))
            if who[i] < 0 or who[i] not in avoid:
                break
        by = int(rng.integers(FRAMES))
        frame = (by + np.arange(self.n)) % FRAMES
        z = np.stack([(at + i) * FRAMES + frame + 1.0, np.ones(self.n)], 1)
        e = 10 ** e[i, frame].astype("float32")
        if kind == "caller" and "drift" in self.want and rng.random() < 0.7:
            knots = np.cumsum(np.r_[-rng.uniform(0, 300), rng.uniform(5, 15, 12) * 31.25])
            g = db(1) ** np.interp(np.arange(len(z)), knots, rng.uniform(-8, 8, len(knots))).astype("float32")[:, None]
            z, e = scaled(z, g), e * g * g
        return z, e, int(who[i])

    def opened(self, rng, z, e, longest, ends_from, ends_to, most):
        """Open pauses of 2 s to `longest` where the caller had stopped talking anyway."""
        p = e.sum(1)
        quiet = p < np.quantile(p, 0.9) * 2e-3
        first = int(np.argmax(~quiet))
        z, e, quiet = np.roll(z, -first, 0), np.roll(e, -first, 0), np.roll(quiet, -first)
        still = np.convolve(quiet, np.ones(5), "full")[: len(p)] == 5
        ends = np.flatnonzero(still & ~np.r_[[True] * 5, quiet[:-5]])
        ends = ends[(ends > ends_from) & (ends < len(p) - ends_to)]
        cuts = np.sort(rng.choice(ends, min(len(ends), int(rng.integers(1, most))), replace=False)) if len(ends) else [len(p) // 2]
        zs, es, gone, at = [], [], [], 0
        for c in [*cuts, len(p)]:
            zs.append(z[at:c]), es.append(e[at:c]), gone.append(np.zeros(c - at, bool))
            if c < len(p):
                k = int(rng.uniform(2, longest) * RATE / 512)
                zs.append(np.zeros((k, 2))), es.append(np.zeros((k, 8), e.dtype)), gone.append(np.ones(k, bool))
            at = c
        return tuple(np.concatenate(v) for v in (zs, es, gone))

    def call(self, rng, kind=None):
        kind = kind or str(rng.choice(self.kinds, p=self.odds))
        n = self.n
        cz, ce, me = self.track(rng, "caller")
        if kind == "rival":
            cz, ce, gone = (v[:n] for v in self.opened(rng, cz, ce, 10, 90, 60, 5))
        if kind == "party":
            cz, ce, _ = self.opened(rng, cz, ce, 20, 60, 30, 4)
            by = int(rng.integers(0, max(1, len(cz) - n))) if rng.random() < 0.5 else 0
            cz, ce = cz[by : by + n], ce[by : by + n]
        if kind == "nobody":
            cz, ce = cz * 0, ce * 0
        vz, ve, nz, ne = [], np.zeros_like(ce), [], np.zeros_like(ce)
        loud = lambda q: max(np.quantile(q.sum(1), 0.9), 1e-12)
        if kind == "rival":
            for _ in range(rng.choice([1, 2], p=[0.75, 0.25])):
                z, e, _ = self.track(rng, "caller" if rng.random() < 0.2 else "other", [me])
                over = rng.random()
                on = np.ones(n, "float32") if over < 0.4 else np.where(gone, 1, 0 if over < 0.8 else db(-12)).astype("float32")
                g = np.sqrt(loud(ce) / loud(e)) * db(rng.uniform(-9, 3)) * on[:, None]
                vz.append(scaled(z, g))
                ve = ve + e * g * g
        elif kind == "party":
            used, top = [me], max(loud(ce), 1e-9)
            for _ in range(rng.integers(2, 5)):
                z, e, p = self.track(rng, "other", used)
                g = np.sqrt(top / loud(e)) * db(-rng.uniform(8, 40))
                vz.append(scaled(z, g))
                ve = ve + e * g * g
                used.append(p)
        elif kind not in ("quiet", "noise"):
            count = {"crowd": rng.integers(4, 8), "six": rng.integers(5, 8)}.get(kind) or rng.choice([1, 2, 3], p=[0.62, 0.26, 0.12])
            dry, used, power = kind == "six" and rng.random() < 0.7, [me], 0
            for _ in range(count):
                z, e, p = self.track(rng, "dry" if dry else "other", used)
                g = db(rng.normal(0, 1.5 if kind == "six" else 3))
                vz.append(scaled(z, g))
                ve, power = ve + e * g * g, power + g * g
                used.append(p)
            gap = rng.uniform(4, 40 if "far" in self.want else 26) if rng.random() < 0.86 else rng.uniform(-2, 5)
            if kind == "six":
                gap = rng.uniform(-3, 5)
            if getattr(self, "away", False):
                gap = max(gap, rng.uniform(4, 12))
            g = db(-gap) / np.sqrt(power)
            vz, ve = [scaled(z, g) for z in vz], ve * g * g
        if kind == "party":
            if rng.random() < 0.7:
                z, ne, _ = self.track(rng, "noise")
                g = db(-rng.uniform(25, 50))
                nz, ne = [scaled(z, g)], ne * g * g
        elif kind in ("noise", "both", "nobody") or (kind not in ("quiet", "six") and rng.random() < 0.6):
            z, ne, _ = self.track(rng, "noise")
            g = db(-(rng.uniform(6, 36) if rng.random() < 0.82 else rng.uniform(-4, 8)))
            nz, ne = [scaled(z, g)], ne * g * g
        return self.device(rng, [cz, *vz, *nz], ce, ve, ne)

    def device(self, rng, parts, ce, ve, ne, hush=0.6, hush_for=2):
        """Band limits, tilt, level and gain control, as numbers for the GPU to apply."""
        n = self.n
        high = rng.uniform(3200, 3900) if rng.random() < 0.34 else rng.uniform(6000, 7900)
        sos = signal.butter(2, [rng.uniform(20, 260), high], fs=RATE, btype="bandpass", output="sos")
        f = np.r_[(np.arange(BINS)) * 31.25, (np.arange(256) + 0.5) * 31.25]
        h = signal.sosfreqz(sos, f, fs=RATE)[1] * (1 - rng.uniform(-0.35, 0.55) * np.exp(-2j * np.pi * f / RATE))
        h, bands = np.abs(h[:BINS]), (np.abs(h[BINS:]) ** 2).reshape(8, 32).mean(1)
        h[:5] = np.maximum(h[:5], h[8] * 10 ** rng.uniform(-1.1, -0.5))
        e = np.concatenate([ce * bands, ve * bands, ne * bands], -1)
        power = e.sum(-1)
        g2 = (0.05 * 10 ** (rng.uniform(-22, 9) / 20)) ** 2 / max(power.mean() * SCALE, 1e-12)
        if rng.random() < 0.36:
            decay = np.exp(-0.032 / rng.uniform(0.15, 0.9))
            level = 10 * np.log10(1e-9 + signal.lfilter([1 - decay], [1, -decay], power * SCALE * g2))
            gain = ((rng.uniform(-32, -18) - level) * rng.uniform(0.3, 0.9)).clip(-12, 22)
            g2 = g2 * 10 ** (gain[:, None] / 10)
        g2 = np.broadcast_to(np.asarray(g2, "float32"), (n, 1)).copy()
        if rng.random() < hush:
            g2[: int(rng.uniform(0, hush_for) * RATE / 512)] = 0
        if rng.random() < 0.06:
            for _ in range(rng.integers(1, 5)):
                a = rng.integers(0, n - 4)
                g2[a : a + rng.integers(1, 4)] = 0
        return parts, h.astype("float32"), g2[:, 0], np.log10(e * g2 + 1e-10).astype("float32")

    @staticmethod
    def of(tracks, frames, data):
        if "real" in data.split(","):
            import real

            return real.Mix(tracks, frames, data)
        return Mix(tracks, frames, data)

    def batch(self, rng, size):
        """Everything the GPU needs for `size` calls: source frame, target frame, gain; then per call h, g2, energies."""
        src, dst, gain, hs, gs, es = [], [], [], [], [], []
        for b in range(size):
            parts, h, g2, e = self.call(rng)
            for z in parts:
                if isinstance(z, tuple):
                    src.append(z[0]), dst.append(z[1] + b * self.n), gain.append(z[2])
                    continue
                on = np.flatnonzero((z[:, 0] > 0) & (z[:, 1] != 0))
                src.append(z[on, 0] - 1), dst.append(on + b * self.n), gain.append(z[on, 1])
            hs.append(h), gs.append(g2), es.append(e)
        return (np.concatenate(src).astype("int32"), np.concatenate(dst).astype("int32"), np.concatenate(gain).astype("float32"),
                np.stack(hs), np.stack(gs).astype("float32"), np.stack(es))
