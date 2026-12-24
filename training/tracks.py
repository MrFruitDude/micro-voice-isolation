"""One person or one noise per 40 s track, kept as spectra, so calls can be mixed afresh for every batch.

The filter's analysis is linear up to the power step. Adding stored spectra therefore gives exactly the
features of the added waveforms, at a few milliseconds per call: tracks.py KIND COUNT SEED [val]
"""

import json
import sys

import numpy as np
from net import from_power
from paths import TRACKS
from scipy import fft, signal
from sim import FRAMES, RATE, SECONDS, WINDOW, C, Calls, Corpus, band_energy

BINS = 128


def analyse(x):
    z = fft.rfft(x.reshape(-1, 256, 2).mean(-1) * WINDOW, axis=-1)[:, :BINS]
    e = np.log10(band_energy(x[None])[0] + 1e-12)
    return np.stack([z.real, z.imag], -1).astype("float16"), np.pad(e, ((1, 0), (0, 0)), constant_values=-12).astype("float16")


def make(kind, count, seed, split="train"):
    sim, n = Calls(Corpus(split)), SECONDS * RATE
    pre = "t" if split == "train" else "v"
    who = []
    with (TRACKS / f"{pre}-{kind}.z").open("wb") as fz, (TRACKS / f"{pre}-{kind}.e").open("wb") as fe:
        for i in range(count):
            rng = np.random.default_rng([seed, i])
            p = int(rng.integers(len(sim.c.readers)))
            if kind == "noise":
                x, p = sim.noise(rng, n), -1
            else:
                pause = {"caller": [0.4, 1.2, 3.0], "other": [0.4, 1.5, 4.0], "dry": [0.2]}[kind]
                x = sim.turns(rng, p, n, rng.choice(pause))
                if kind == "caller" and rng.random() < 0.7:
                    x = sim.room(x, rng, rng.uniform(-30, -7) if rng.random() < 0.82 else rng.uniform(-7, 2))
                if kind == "other":
                    if rng.random() < 0.65:
                        sos = signal.butter(2, rng.uniform(1200, 7000), fs=RATE, output="sos")
                        x = signal.sosfilt(sos, x).astype("float32")
                    if rng.random() < 0.94:
                        x = sim.room(x, rng, rng.uniform(-3, 17))
            x = x * np.float32(0.05 / max(C.rms(x), 1e-6))
            z, e = analyse(x)
            fz.write(z.tobytes()), fe.write(e.tobytes())
            who.append(p)
            if i % 100 == 99:
                print(kind, i + 1, flush=True)
    (TRACKS / f"{pre}-{kind}.json").write_text(json.dumps(who))


class Mixer:
    """Fresh calls from stored tracks, following sim.py's odds."""

    # Realistic calls decide, so fewer dry six-voice clips and more rivals than sim.py.
    KINDS = [*Calls.KINDS, "rival"]
    ODDS = [0.07, 0.09, 0.23, 0.20, 0.10, 0.05, 0.03, 0.23]

    def __init__(self, frames=FRAMES, pre="t"):
        self.n = frames
        self.t = {}
        for k in ("caller", "other", "dry", "noise"):
            who = np.array(json.loads((TRACKS / f"{pre}-{k}.json").read_text()))
            self.t[k] = (np.memmap(TRACKS / f"{pre}-{k}.z", "<f2", "r", shape=(len(who), FRAMES, BINS, 2)),
                         np.memmap(TRACKS / f"{pre}-{k}.e", "<f2", "r", shape=(len(who), FRAMES, 8)), who)

    def track(self, rng, kind, avoid=()):
        z, e, who = self.t[kind]
        while True:
            i = int(rng.integers(len(who)))
            if who[i] < 0 or who[i] not in avoid:
                break
        by = int(rng.integers(FRAMES))
        at = [slice(by, min(FRAMES, by + self.n)), slice(0, max(0, by + self.n - FRAMES))]
        z = np.concatenate([z[i][k] for k in at]).astype("float32").view("complex64")[..., 0]
        e = np.concatenate([e[i][k] for k in at]).astype("float32")
        return z, 10**e, int(who[i])

    def silences(self, rng, z, e):
        """Start on the caller, then open pauses of 2 to 10 s where they had stopped talking anyway."""
        p = e.sum(1)
        quiet = p < np.quantile(p, 0.9) * 2e-3
        first = int(np.argmax(~quiet))
        z, e, quiet = np.roll(z, -first, 0), np.roll(e, -first, 0), np.roll(quiet, -first)
        # Ends of phrases, a few frames after the last sound, so quiet endings stay with the caller.
        still = np.convolve(quiet, np.ones(5), "full")[: len(p)] == 5
        ends = np.flatnonzero(still & ~np.r_[[True] * 5, quiet[:-5]])
        ends = ends[(ends > 90) & (ends < len(p) - 60)]
        cuts = np.sort(rng.choice(ends, min(len(ends), int(rng.integers(1, 5))), replace=False)) if len(ends) else [len(p) // 2]
        zs, es, gone, at = [], [], [], 0
        for c in [*cuts, len(p)]:
            zs.append(z[at:c]), es.append(e[at:c]), gone.append(np.zeros(c - at, bool))
            if c < len(p):
                k = int(rng.uniform(2, 10) * RATE / 512)
                zs.append(np.zeros((k, z.shape[1]), z.dtype)), es.append(np.zeros((k, 8), e.dtype)), gone.append(np.ones(k, bool))
            at = c
        return tuple(np.concatenate(v)[: self.n] for v in (zs, es, gone))

    def call(self, rng, kind=None):
        kind = kind or rng.choice(self.KINDS, p=self.ODDS)
        cz, ce, me = self.track(rng, "caller")
        if kind == "rival":
            cz, ce, gone = self.silences(rng, cz, ce)
        if kind == "nobody":
            cz, ce = cz * 0, ce * 0
        vz, ve, nz, ne = np.zeros_like(cz), np.zeros_like(ce), np.zeros_like(cz), np.zeros_like(ce)
        if kind == "rival":
            # Someone about as loud as the caller, talking mostly while the caller is silent. Sometimes just as near.
            for _ in range(rng.choice([1, 2], p=[0.75, 0.25])):
                z, e, _ = self.track(rng, "caller" if rng.random() < 0.2 else "other", [me])
                over = rng.random()
                on = np.ones(self.n, "float32") if over < 0.4 else np.where(gone, 1, 0 if over < 0.8 else C.db(-12)).astype("float32")
                # Compare the two while they talk, not over their pauses.
                loud = lambda q: np.quantile(q.sum(1), 0.9)
                g = np.sqrt(loud(ce) / max(loud(e), 1e-12)) * C.db(rng.uniform(-9, 3)) * on[:, None]
                vz, ve = vz + z * g, ve + e * g * g
        elif kind not in ("quiet", "noise"):
            count = {"crowd": rng.integers(4, 8), "six": rng.integers(5, 8)}.get(kind) or rng.choice([1, 2, 3], p=[0.62, 0.26, 0.12])
            dry, used, power = kind == "six" and rng.random() < 0.7, [me], 0
            for _ in range(count):
                z, e, p = self.track(rng, "dry" if dry else "other", used)
                g = C.db(rng.normal(0, 1.5 if kind == "six" else 3))
                vz, ve, power = vz + z * g, ve + e * g * g, power + g * g
                used.append(p)
            gap = rng.uniform(4, 26) if rng.random() < 0.86 else rng.uniform(-2, 5)
            if kind == "six":
                gap = rng.uniform(-3, 5)
            g = C.db(-gap) / np.sqrt(power)
            vz, ve = vz * g, ve * g * g
        if kind in ("noise", "both", "nobody") or (kind not in ("quiet", "six") and rng.random() < 0.6):
            nz, ne, _ = self.track(rng, "noise")
            g = C.db(-(rng.uniform(6, 36) if rng.random() < 0.82 else rng.uniform(-4, 8)))
            nz, ne = nz * g, ne * g * g
        # Device: band limits, tilt, level, gain control.
        high = rng.uniform(3200, 3900) if rng.random() < 0.34 else rng.uniform(6000, 7900)
        sos = signal.butter(2, [rng.uniform(20, 260), high], fs=RATE, btype="bandpass", output="sos")
        f = np.r_[(np.arange(BINS)) * 31.25, (np.arange(256) + 0.5) * 31.25]
        h = signal.sosfreqz(sos, f, fs=RATE)[1] * (1 - rng.uniform(-0.35, 0.55) * np.exp(-2j * np.pi * f / RATE))
        h, bands = np.abs(h[:BINS]), (np.abs(h[BINS:]) ** 2).reshape(8, 32).mean(1)
        # A short window leaks the voice into the cut lowest bins.
        h[:5] = np.maximum(h[:5], h[8] * 10 ** rng.uniform(-1.1, -0.5))
        x = (cz + vz + nz) * h.astype("float32")
        e = np.concatenate([ce * bands, ve * bands, ne * bands], -1)
        power = e.sum(-1)
        g2 = (0.05 * 10 ** (rng.uniform(-22, 9) / 20)) ** 2 / max(self.scale(power.mean()), 1e-12)
        if rng.random() < 0.36:
            decay = np.exp(-0.032 / rng.uniform(0.15, 0.9))
            level = 10 * np.log10(1e-9 + signal.lfilter([1 - decay], [1, -decay], self.scale(power) * g2))
            gain = ((rng.uniform(-32, -18) - level) * rng.uniform(0.3, 0.9)).clip(-12, 22)
            g2 = g2 * 10 ** (gain[:, None] / 10)
        g2 = np.broadcast_to(np.asarray(g2, "float32"), (self.n, 1)).copy()
        if rng.random() < 0.6:
            g2[: int(rng.uniform(0, 2) * RATE / 512)] = 0
        if rng.random() < 0.06:
            for _ in range(rng.integers(1, 5)):
                a = rng.integers(0, self.n - 4)
                g2[a : a + rng.integers(1, 4)] = 0
        # 16-bit rounding leaves a floor of its own.
        f = self.features((np.abs(x) ** 2).astype("float32") * g2 + np.float32(2e-8))
        return np.concatenate([f, np.log10(e * g2 + 1e-10)], -1).astype("float32")

    @staticmethod
    def scale(power):
        """Waveform power from summed band energies (8 bands of 32 bins, 512-point window)."""
        return power * 32 * 2 / (512 * np.square(np.tile(WINDOW, 2)).sum())

    @staticmethod
    def features(energy):
        return from_power(energy[None])[0]


if __name__ == "__main__":
    TRACKS.mkdir(parents=True, exist_ok=True)
    make(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:])
