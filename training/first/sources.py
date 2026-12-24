"""Speech, noise and rooms for the first network: Mini LibriSpeech and OpenSLR 28."""

import io
import zipfile

import numpy as np
import soundfile as sf
import soxr
import torch
from scipy import signal

RATE, HOP = 16000, 256


def rms(x):
    return np.sqrt(np.mean(x * x) + 1e-12)


def audio(data):
    x, sr = sf.read(data, dtype="float32")
    assert sr == RATE
    return x if x.ndim == 1 else x[:, 0].copy()


def crop(x, length, rng):
    if len(x) < length:
        return np.resize(x, length)
    start = rng.integers(len(x) - length + 1)
    return x[start : start + length].copy()


def color(x, rng):
    # Vary mic response and emphasize or roll off highs.
    gain = rng.uniform(-0.7, 0.9)
    x[1:] -= x[:-1] * gain
    return x


def scale(x, target):
    return x * np.float32(min(300.0, target / (rms(x) + 1e-7)))


class Sources:
    def __init__(self, root, train=True, limit=0, frames=128):
        self.length = (frames + 1) * HOP
        self.speech = []
        partition = "train-clean-5" if train else "dev-clean-2"
        for path in sorted((root / "LibriSpeech" / partition).glob("*/*/*.flac")):
            x = audio(path)
            if len(x) > self.length:
                self.speech.append(x)
            if limit and len(self.speech) >= limit:
                break
        self.noise, self.rooms = [], []
        rng = np.random.default_rng(1221)
        with zipfile.ZipFile(root / "rirs_noises.zip") as z:
            noises = sorted(
                p
                for p in z.namelist()
                if p.endswith(".wav") and "pointsource_noises/" in p
            )
            for idx, name in enumerate(rng.permutation(noises)):
                if (idx % 10 != 0) == train:
                    data = audio(io.BytesIO(z.read(name)))
                    if rms(data) > 1e-5:
                        self.noise.append(crop(data, min(12 * RATE, len(data)), rng))
                if limit and len(self.noise) >= limit:
                    break
            rooms = sorted(
                p for p in z.namelist() if p.endswith(".wav") and "simulated_rirs/" in p
            )
            rooms = np.random.default_rng(16).permutation(rooms)
            for name in rooms[:512] if train else rooms[512:608]:
                ir = audio(io.BytesIO(z.read(name)))
                peak = np.argmax(abs(ir))
                tail = ir[peak : peak + 6000].copy()
                tail[0] = 0
                if len(tail) > 500 and np.linalg.norm(tail) > 1e-5:
                    self.rooms.append(tail / np.linalg.norm(tail))
        print(
            partition,
            len(self.speech),
            "utterances,",
            len(self.rooms),
            "rooms,",
            len(self.noise),
            "noises",
            flush=True,
        )
        assert self.speech and self.noise and self.rooms

    def voice(self, rng):
        # Pitch and speed change together, preserving the broad spectral envelope.
        speed = rng.uniform(0.83, 1.2)
        n = int(self.length * speed) + 8
        x = crop(self.speech[rng.integers(len(self.speech))], n, rng)
        x = soxr.resample(x, speed * RATE, RATE, quality="LQ")[: self.length]
        return color(x, rng)

    def room(self, x, rng, db):
        response = self.rooms[rng.integers(len(self.rooms))]
        tail = signal.fftconvolve(x, response)[: len(x)]
        return x + scale(tail, rms(x) * 10 ** (db / 20))

    def mixture(self, rng):
        near = self.voice(rng)
        if rng.random() < 0.55:
            near = self.room(near, rng, rng.uniform(-26, -7))
        level = 10 ** (rng.uniform(-41, -17) / 20)
        near = scale(near, level)
        # Include noise-only sections and clips, and don't require a quiet lead-in.
        mode = rng.random()
        if mode < 0.04:
            near.fill(0.0)
        elif mode < 0.5:
            start = rng.integers(0, self.length)
            gap = rng.integers(RATE // 8, 5 * RATE // 4)
            near[start : min(self.length, start + gap)] = 0
        bed = np.zeros_like(near)
        if rng.random() < 0.52:
            num = rng.choice([1, 2, 4, 6], p=[0.5, 0.15, 0.20, 0.15])
            competing = np.zeros_like(near)
            for _ in range(num):
                x = self.voice(rng)
                competing += scale(x, 0.01)
            if num == 1 or rng.random() < 0.7:
                competing = self.room(competing, rng, rng.uniform(1.0, 14.0))
            bed += scale(competing, level * 10 ** (-rng.uniform(-4, 18) / 20))
        if rng.random() < 0.85:
            noise = crop(self.noise[rng.integers(len(self.noise))], self.length, rng)
            if rng.random() < 0.21 or rms(noise) < 1e-5:
                noise = rng.standard_normal(self.length, dtype=np.float32) * 0.05
                noise = signal.lfilter(
                    [np.float32(1.0)],
                    np.array([1.0, -rng.uniform(-0.4, 0.999)], np.float32),
                    noise,
                )
            if rng.random() < 0.15:
                t = np.arange(self.length, dtype=np.float32) / RATE
                freq = rng.uniform(45, 920)
                noise += np.sin(2 * np.pi * freq * t) * rms(noise)
            bed += scale(color(noise, rng), level * 10 ** (-rng.uniform(-6, 23) / 20))
        peak = max(1.0, abs(near + bed).max() / 0.99)
        return near / peak, bed / peak


def save_best(path, net, step, dev):
    temp = path.with_suffix(".tmp")
    torch.save({"weights": net.state_dict(), "step": step, "dev": dev}, temp)
    temp.replace(path)
