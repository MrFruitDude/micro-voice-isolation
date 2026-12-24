"""Long, synthetic conversations for the small filters. No benchmark inputs."""

import numpy as np
from scipy import signal
from sources import RATE, Sources, color, crop, rms, scale


def mute(x, start, end):
    # Smooth cuts so a model cannot learn to locate a transition by its click.
    left = min(start, 240)
    right = min(len(x) - end, 240)
    if left:
        x[start - left : start] *= np.linspace(1.0, 0.0, left)
    x[start:end] = 0
    if right:
        x[end : end + right] *= np.linspace(0.0, 1.0, right)


def tail_filter(x, rng, fmin=1300, fmax=7400):
    cutoff = rng.uniform(fmin, fmax)
    sos = signal.butter(2, cutoff, fs=RATE, output="sos").astype("float32")
    return signal.sosfilt(sos, x)


class Calls(Sources):
    def __init__(self, root, train, length, *, limit=0):
        # Keep the same readers and noise partition as the previous model.
        super().__init__(root, train=train, frames=128, limit=limit)
        self.length = length

    def mixture(self, rng):
        x = self.voice(rng)
        if rng.random() < 0.72:
            # Far hands-free callers need to remain audible when alone.
            x = self.room(
                x,
                rng,
                rng.uniform(-30, -5) if rng.random() < 0.85 else rng.uniform(-6, 3),
            )
        level = 10 ** rng.uniform(-2.05, -0.8)
        x = scale(x, level)
        n = len(x)
        mode = rng.random()
        if mode < 0.035:
            x.fill(0.0)
        elif mode < 0.88:
            start = 0 if mode < 0.14 else rng.integers(n // 9, n * 3 // 4)
            stop = n if mode > 0.74 else min(n, start + rng.integers(n // 12, n // 2))
            mute(x, start, stop)
        if rng.random() < 0.44:
            start = rng.integers(n // 20, 9 * n // 10)
            mute(x, start, min(n, start + rng.integers(RATE // 10, RATE)))

        bed = np.zeros_like(x)
        voices = rng.choice([0, 1, 2, 5], p=[0.22, 0.55, 0.12, 0.11])
        snr = rng.uniform(3, 29) if rng.random() < 0.88 else rng.uniform(-3, 8)
        for _ in range(voices):
            other = self.voice(rng)
            # Both direct sound and reflected energy reach the far microphone.
            if rng.random() < 0.93:
                other = self.room(other, rng, rng.uniform(-2, 16))
            if rng.random() < 0.67:
                other = tail_filter(other, rng)
            other = scale(other, 0.02)
            if rng.random() < 0.43:
                mute(other, 0, rng.integers(1, n // 3))
            if rng.random() < 0.25:
                mute(other, rng.integers(n * 2 // 3, n), n)
            bed += other
        if voices:
            bed = scale(bed, level * 10 ** (-snr / 20))
        if rng.random() < 0.93:
            noise = crop(self.noise[rng.integers(len(self.noise))], n, rng)
            if rms(noise) < 1e-5 or rng.random() < 0.28:
                noise = rng.standard_normal(n, dtype=np.float32) * 0.025
                poles = np.array([1.0, -rng.uniform(-0.45, 0.998)], np.float32)
                noise = signal.lfilter([np.float32(1.0)], poles, noise)
            ratio = rng.uniform(5, 36) if rng.random() < 0.83 else rng.uniform(-5, 12)
            bed += scale(color(noise, rng), level * 10 ** (-ratio / 20))

        # The microphone, voice channel and gain control affect both sources.
        if rng.random() < 0.32:
            cutoff = rng.uniform(2450, 6400)
            sos = signal.butter(3, cutoff, fs=RATE, output="sos").astype("float32")
            x, bed = signal.sosfilt(sos, np.stack([x, bed]))
        if rng.random() < 0.28:
            # Slow compressor. Keep the targets additive in the waveform.
            data = (x + bed).reshape(-1, 512)
            db = 10 * np.log10(1e-9 + (data * data).mean(-1))
            smoothed = signal.lfilter(
                [0.14], [1.0, -0.86], np.maximum(-60.0, db) + 35.0
            )
            gain = np.exp(-rng.uniform(0.015, 0.085) * smoothed).clip(0.25, 8)
            curve = np.interp(np.arange(n) / 512, np.arange(len(gain)), gain).astype(
                "float32"
            )
            x *= curve
            bed *= curve
        peak = max(1.0, np.abs(x + bed).max() / 0.97)
        return x / peak, bed / peak
