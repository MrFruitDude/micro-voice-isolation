"""Long simulated calls with the caller, other voices and noise kept apart: sim.py NAME SPLIT SEED COUNT

Same recipe as calls.py, which makes the test calls, but on training voices, noises and rooms only.
Writes one row per 32 ms: 80 features, then log10 band energy (8 bands) of caller, voices, noise.
"""

import json
import subprocess
import sys
import time
from collections import defaultdict

import calls as C
import numpy as np
from net import WINDOW, features
from paths import PACKED, TRACKS
from scipy import fft, signal

RATE, SECONDS, HOP = 16000, 40, 512
FRAMES = SECONDS * RATE // HOP  # 1250


class Corpus:
    def __init__(self, split):
        P = PACKED
        rows = json.loads((P / "speech-train.json").read_text())
        self.speech = np.memmap(P / "speech-train.i16", "<i2", "r")
        readers = defaultdict(list)
        for who, at, n, text in rows:
            readers[who].append((at, n, text))
        keep = lambda i: (i % 10 == 0) == (split == "val")
        self.readers = [v for i, (_, v) in enumerate(sorted(readers.items())) if keep(i)]

        def bank(name):
            rows = json.loads((P / f"{name}-train.json").read_text())
            data = np.memmap(P / f"{name}-train.i16", "<i2", "r")
            return [data[a : a + n] for i, (a, n) in enumerate(rows) if keep(i)]

        self.noises, self.rooms = bank("noise"), bank("rooms")


class Calls(C.Calls):
    KINDS = ["quiet", "noise", "voices", "both", "crowd", "six", "nobody"]
    ODDS = [0.09, 0.12, 0.29, 0.22, 0.11, 0.13, 0.04]

    def call3(self, rng, n, kind=None):
        kind = kind or rng.choice(self.KINDS, p=self.ODDS)
        ids = rng.permutation(len(self.c.readers))
        caller = self.turns(rng, ids[0], n, rng.choice([0.4, 1.2, 3.0]))
        dry = kind == "six" and rng.random() < 0.7
        if rng.random() < 0.75 and not dry:
            wet = rng.uniform(-30, -7) if rng.random() < 0.82 else rng.uniform(-7, 2)
            caller = self.room(caller, rng, wet)
        caller = caller * np.float32(0.05 / max(C.rms(caller), 1e-5))
        voices, noise = np.zeros(n, "float32"), np.zeros(n, "float32")
        if kind not in ("quiet", "noise"):
            count = {"crowd": rng.integers(4, 8), "six": rng.integers(5, 8)}.get(kind) or rng.choice([1, 2, 3], p=[0.62, 0.26, 0.12])
            for i in range(count):
                other = self.turns(rng, ids[1 + i], n, 0.2 if kind == "six" else rng.choice([0.4, 1.5, 4.0]))
                if not dry:
                    if rng.random() < 0.65:
                        sos = signal.butter(2, rng.uniform(1200, 7000), fs=RATE, output="sos")
                        other = signal.sosfilt(sos, other).astype("float32")
                    if rng.random() < 0.94:
                        other = self.room(other, rng, rng.uniform(-3, 17))
                voices += other * C.db(rng.normal(0, 1.5 if kind == "six" else 3))
            gap = rng.uniform(4, 26) if rng.random() < 0.86 else rng.uniform(-2, 5)
            if kind == "six":
                gap = rng.uniform(-3, 5)
            voices *= np.float32(0.05 / max(C.rms(voices), 1e-5)) * C.db(-gap)
        if kind in ("noise", "both", "nobody") or (kind not in ("quiet", "six") and rng.random() < 0.6):
            x = self.noise(rng, n)
            gap = rng.uniform(6, 36) if rng.random() < 0.82 else rng.uniform(-4, 8)
            noise += x * np.float32(0.05 / max(C.rms(x), 1e-6)) * C.db(-gap)
        if kind == "nobody":
            caller[:] = 0
        return kind, *self.device3(rng, caller, voices, noise)

    def device3(self, rng, *parts):
        """calls.py's device(), acting on three signals instead of two."""
        n = len(parts[0])
        narrow = rng.random() < 0.34
        high = rng.uniform(3200, 3900) if narrow else rng.uniform(6000, 7900)
        sos = signal.butter(2, [rng.uniform(20, 260), high], fs=RATE, btype="bandpass", output="sos")
        x = signal.sosfilt(sos, np.stack(parts)).astype("float32")
        tilt = np.float32(rng.uniform(-0.35, 0.55))
        x[:, 1:] -= tilt * x[:, :-1].copy()
        x *= np.float32(0.05 * 10 ** (rng.uniform(-22, 9) / 20) / max(C.rms(x.sum(0)), 1e-5))
        if rng.random() < 0.36:
            blocks = x.sum(0).reshape(-1, 512)
            decay = np.exp(-0.032 / rng.uniform(0.15, 0.9))
            level = 10 * np.log10(1e-9 + signal.lfilter([1 - decay], [1, -decay], (blocks**2).mean(1)))
            gain = ((rng.uniform(-32, -18) - level) * rng.uniform(0.3, 0.9)).clip(-12, 22)
            x *= np.interp(np.arange(n) / 512, np.arange(len(gain)), 10 ** (gain / 20)).astype("float32")
        if rng.random() < 0.08:
            for _ in range(rng.integers(1, 6)):
                a = rng.integers(0, n - 1600)
                x[:, a : a + 160 * rng.integers(1, 8)] = 0
        if rng.random() < 0.6:
            # Calls start with the line open and nobody talking yet.
            x[:, : int(rng.uniform(0.1, 2.0) * RATE)] = 0
        peak = np.abs(x.sum(0)).max()
        if peak > 0.97:
            x *= np.float32(0.97 / peak)
        mix = x.sum(0)
        if narrow and rng.random() < 0.5:
            y = np.sign(mix) * np.log1p(255 * np.abs(mix)) / np.log(256)
            y = np.round(y * 127) / 127
            mix = np.sign(y) * np.expm1(np.abs(y) * np.log(256)) / 255
        if rng.random() < 0.35:
            mix = opus(mix, int(rng.choice([16, 24, 32, 48])))
        return x, (np.rint(mix * 32768).clip(-32768, 32767) / 32768).astype("float32")


def opus(x, kbps):
    raw = np.rint(x * 32767).clip(-32768, 32767).astype("<i2").tobytes()
    io_ = ["-f", "s16le", "-ar", "16000", "-ac", "1"]
    q = ["ffmpeg", "-v", "error", "-threads", "1"]
    a = subprocess.run([*q, *io_, "-i", "-", "-c:a", "libopus", "-application", "voip", "-compression_level", "3", "-b:a", f"{kbps}k", "-f", "ogg", "-"], input=raw, capture_output=True, check=True).stdout
    b = subprocess.run([*q, "-i", "-", *io_, "-"], input=a, capture_output=True, check=True).stdout
    y = np.frombuffer(b, "<i2").astype("float32") / 32768
    return np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]


def band_energy(x):
    """8 bands of 1 kHz for the stretch between adjacent block centers, as in train_micro.labels."""
    src = x[..., 256:-256].reshape(*x.shape[:-1], -1, 512)
    p = np.abs(fft.rfft(src * np.tile(WINDOW, 2), axis=-1)[..., :256]) ** 2
    return p.reshape(*p.shape[:-1], 8, 32).mean(-1)


def row(sim, rng, kind=None):
    kind, parts, mix = sim.call3(rng, SECONDS * RATE, kind)
    f = features(mix.reshape(1, -1, 256, 2).mean(-1))[0]
    e = np.log10(band_energy(parts) + 1e-10).transpose(1, 0, 2).reshape(FRAMES - 1, 24)
    return kind, np.concatenate([f, np.pad(e, ((1, 0), (0, 0)), constant_values=-10)], -1).astype("float16"), parts, mix


if __name__ == "__main__":
    TRACKS.mkdir(parents=True, exist_ok=True)
    out, split, seed, count = TRACKS / f"{sys.argv[1]}.f16", sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    sim = Calls(Corpus(split))
    t = time.time()
    with out.open("ab") as f, out.with_suffix(".kinds").open("a") as k:
        for i in range(count):
            kind, r, _, _ = row(sim, np.random.default_rng([seed, i]))
            f.write(r.tobytes())
            k.write(kind + "\n")
            if i % 50 == 49:
                f.flush(), k.flush()
                print(i + 1, round(time.time() - t), "s", flush=True)
