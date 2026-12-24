"""Simulated calls: one nearby caller, other people talking around them, and noise.

Returns the caller and everything else separately. The caller keeps the room and
microphone they were recorded with, because recognizers handle those well and the
filter should not have to rewrite the voice.
"""

import json
from collections import defaultdict

import numpy as np
import soxr
from paths import PACKED
from scipy import signal

RATE = 16000


def db(v):
    return np.float32(10 ** (v / 20))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype="float64")) + 1e-14))


def crop(x, n, rng):
    if len(x) < n:
        return np.resize(x, n).astype("float32") / 32768
    at = rng.integers(len(x) - n + 1)
    return x[at : at + n].astype("float32") / 32768


def fade(x, n=160):
    n = min(n, len(x) // 2)
    if n:
        ramp = np.linspace(0, 1, n, dtype="float32")
        x[:n] *= ramp
        x[-n:] *= ramp[::-1]
    return x


class Corpus:
    def __init__(self, speech, split):
        """Voices from the packed set `speech`, noise and rooms from the `split` bank."""

        def open_(name):
            rows = json.loads((PACKED / f"{name}.json").read_text())
            return rows, np.memmap(PACKED / f"{name}.i16", "<i2", "r")

        rows, self.speech = open_(f"speech-{speech}")
        readers = defaultdict(list)
        for who, at, n, text in rows:
            readers[who].append((at, n, text))
        self.readers = [v for _, v in sorted(readers.items())]
        rows, data = open_(f"noise-{split}")
        self.noises = [data[a : a + n] for a, n in rows]
        rows, data = open_(f"rooms-{split}")
        self.rooms = [data[a : a + n] for a, n in rows]


class Calls:
    def __init__(self, corpus):
        self.c = corpus

    def room(self, x, rng, level):
        tail = self.c.rooms[rng.integers(len(self.c.rooms))].astype("float32") / 32768
        wet = signal.oaconvolve(x, tail)[: len(x)].astype("float32")
        return x + wet * np.float32(rms(x) * 10 ** (level / 20) / (rms(wet) + 1e-9))

    def turns(self, rng, who, n, pause, whole=False, texts=None):
        """A person talking on and off for the whole call."""
        utterances = self.c.readers[who]
        speed = 1.0 if whole else rng.uniform(0.88, 1.14)
        out = np.zeros(n, "float32")
        at = int(rng.exponential(pause) * RATE)
        while at < n:
            a, size, text = utterances[rng.integers(len(utterances))]
            x = self.c.speech[a : a + size]
            if whole:
                if size > 14 * RATE or at + size + RATE // 2 > n:
                    if at + 5 * RATE > n:
                        break
                    at += RATE // 4
                    continue
                x = x.astype("float32") / 32768
                texts.append(text)
            else:
                x = crop(x, min(size, int(rng.uniform(1.0, 11.0) * RATE)), rng)
                if speed != 1:
                    x = soxr.resample(x, speed * RATE, RATE, quality="LQ")
                x = fade(x)
            x = x * np.float32(0.05 / rms(x)) * db(rng.normal(0, 2.5))
            size = min(len(x), n - at)
            out[at : at + size] += x[:size]
            at += size + int((0.15 + rng.exponential(pause)) * RATE)
        return out

    def noise(self, rng, n):
        kind = rng.random()
        if kind < 0.16:
            x = rng.standard_normal(n, dtype="float32")
            pole = -rng.uniform(-0.5, 0.99)
            return signal.lfilter([1.0], [1.0, pole], x).astype("float32")
        x = crop(self.c.noises[rng.integers(len(self.c.noises))], n, rng)
        if kind < 0.4:
            x = x + crop(self.c.noises[rng.integers(len(self.c.noises))], n, rng) * db(rng.uniform(-12, 3))
        return x

    def call(self, rng, n, kind=None, texts=None):
        kind = kind or rng.choice(
            ["quiet", "noise", "voices", "both", "crowd", "nobody"],
            p=[0.10, 0.18, 0.30, 0.28, 0.08, 0.06],
        )
        whole = texts is not None
        ids = rng.permutation(len(self.c.readers))
        caller = self.turns(rng, ids[0], n, rng.choice([0.4, 1.2, 3.0]), whole, texts)
        if kind == "nobody":
            caller[:] = 0
        if rng.random() < 0.75:
            # Mostly headsets and handsets, sometimes a laptop at arm's length.
            wet = rng.uniform(-30, -7) if rng.random() < 0.82 else rng.uniform(-7, 2)
            caller = self.room(caller, rng, wet)
        caller = caller * np.float32(0.05 / max(rms(caller), 1e-5)) if kind != "nobody" else caller
        bed = np.zeros(n, "float32")
        if kind in ("voices", "both", "crowd", "nobody"):
            count = rng.integers(4, 8) if kind == "crowd" else rng.choice([1, 2, 3], p=[0.62, 0.26, 0.12])
            for i in range(count):
                other = self.turns(rng, ids[1 + i], n, rng.choice([0.4, 1.5, 4.0]))
                if rng.random() < 0.65:
                    sos = signal.butter(2, rng.uniform(1200, 7000), fs=RATE, output="sos")
                    other = signal.sosfilt(sos, other).astype("float32")
                if rng.random() < 0.94:
                    other = self.room(other, rng, rng.uniform(-3, 17))
                bed += other * db(rng.normal(0, 3))
            gap = rng.uniform(4, 26) if rng.random() < 0.86 else rng.uniform(-2, 5)
            bed *= np.float32(0.05 / max(rms(bed), 1e-5)) * db(-gap)
        if kind in ("noise", "both", "nobody") or (kind != "quiet" and rng.random() < 0.6):
            x = self.noise(rng, n)
            gap = rng.uniform(6, 36) if rng.random() < 0.82 else rng.uniform(-4, 8)
            bed += x * np.float32(0.05 / max(rms(x), 1e-6)) * db(-gap)
        return self.device(rng, caller, bed)

    def device(self, rng, caller, bed):
        """Microphone, gain control and phone line. Everything acts on both signals."""
        n = len(caller)
        narrow = rng.random() < 0.34
        high = rng.uniform(3200, 3900) if narrow else rng.uniform(6000, 7900)
        sos = signal.butter(2, [rng.uniform(20, 260), high], fs=RATE, btype="bandpass", output="sos")
        pair = signal.sosfilt(sos, np.stack([caller, bed])).astype("float32")
        tilt = np.float32(rng.uniform(-0.35, 0.55))
        pair[:, 1:] -= tilt * pair[:, :-1].copy()
        pair *= np.float32(0.05 * 10 ** (rng.uniform(-22, 9) / 20) / max(rms(pair.sum(0)), 1e-5))
        if rng.random() < 0.36:
            blocks = pair.sum(0)[: n // 512 * 512].reshape(-1, 512)
            power = (blocks**2).mean(1)
            decay = np.exp(-0.032 / rng.uniform(0.15, 0.9))
            level = 10 * np.log10(1e-9 + signal.lfilter([1 - decay], [1, -decay], power))
            gain = ((rng.uniform(-32, -18) - level) * rng.uniform(0.3, 0.9)).clip(-12, 22)
            curve = np.interp(np.arange(n) / 512, np.arange(len(gain)), 10 ** (gain / 20))
            pair *= curve.astype("float32")
        if rng.random() < 0.08:
            for _ in range(rng.integers(1, 6)):
                a = rng.integers(0, n - 1600)
                pair[:, a : a + 160 * rng.integers(1, 8)] = 0
        peak = np.abs(pair.sum(0)).max()
        if peak > 0.97:
            pair *= np.float32(0.97 / peak)
        caller, bed = pair
        mix = caller + bed
        if narrow and rng.random() < 0.5:
            # G.711 companding, with the error assigned to the background.
            y = np.sign(mix) * np.log1p(255 * np.abs(mix)) / np.log(256)
            y = np.round(y * 127) / 127
            mix = np.sign(y) * np.expm1(np.abs(y) * np.log(256)) / 255
        mix = np.rint(mix * 32768) / 32768
        return caller, (mix - caller).astype("float32")
