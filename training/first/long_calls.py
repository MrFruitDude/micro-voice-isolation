"""Offline caller simulations with long pauses, changing levels and device processing."""

from collections import defaultdict

import numpy as np
import soundfile as sf
import soxr
from mixtures import Calls, mute, tail_filter
from scipy import signal
from sources import RATE, color, crop, rms, scale


def db(value):
    return np.float32(10.0 ** (value / 20))


def curve(x, values, stride):
    return np.interp(np.arange(len(x)) / stride, np.arange(len(values)), values).astype(
        "float32"
    )


def smooth_db(x, seconds):
    blocks = x.reshape(-1, 512)
    p = np.mean(blocks * blocks, axis=1)
    decay = np.exp(-0.032 / seconds)
    return 10 * np.log10(
        1e-10
        + signal.lfilter([1 - decay], [1.0, -decay], p, zi=[p[:12].mean() * decay])[0]
    )


class LongCalls(Calls):
    """Persistent reader identities and room properties throughout each call."""

    def __init__(self, root, train, length):
        super().__init__(root, train, length)
        part = "train-clean-5" if train else "dev-clean-2"
        readers = defaultdict(list)
        # Sources retains utterances longer than (128+1) hops at construction.
        paths = sorted((root / "LibriSpeech" / part).glob("*/*/*.flac"))
        eligible = (p for p in paths if sf.info(p).frames > 129 * 256)
        for path, wav in zip(eligible, self.speech, strict=True):
            readers[path.name.split("-", 1)[0]].append(wav)
        self.readers = list(readers.values())

    def track(self, rng, reader):
        samples = self.readers[reader]
        speed = rng.uniform(0.86, 1.15)
        needed = int(self.length * speed) + 12
        clip = np.empty(needed, np.float32)
        position = 0
        while position < needed:
            audio = samples[rng.integers(len(samples))]
            size = min(needed - position, len(audio))
            segment = crop(audio, size, rng)
            fade = min(120, size // 2)
            if fade and position:
                segment[:fade] *= np.linspace(0.0, 1.0, fade)
            if fade and position + size < needed:
                segment[-fade:] *= np.linspace(1.0, 0.0, fade)
            clip[position : position + size] = scale(segment, db(rng.uniform(-31, -23)))
            position += size
        shifted = soxr.resample(clip, speed * RATE, RATE, quality="LQ")[: self.length]
        return color(shifted, rng)

    def voice_with_room(self, rng, idx, far):
        x = self.track(rng, idx)
        # A desk mic can be farther from the caller than a headset. Distinct
        # reflection strengths per talker give the network a relative cue.
        if far:
            if rng.random() < 0.67:
                x = tail_filter(x, rng, 1100, 7700)
            if rng.random() < 0.96:
                x = self.room(x, rng, rng.uniform(-4, 17))
        elif rng.random() < 0.85:
            x = self.room(
                x,
                rng,
                rng.uniform(-30, -5) if rng.random() < 0.80 else rng.uniform(-7, 4),
            )
        return x

    def mixture(self, rng):
        if rng.random() < 0.16:
            return super().mixture(rng)
        n = self.length
        count = int(rng.choice([0, 1, 2, 4], p=[0.28, 0.49, 0.16, 0.07]))
        ids = rng.choice(len(self.readers), count + 1, replace=False)
        caller = self.voice_with_room(rng, ids[0], False)
        level = db(
            rng.uniform(-43, -16) if rng.random() < 0.88 else rng.uniform(-53, -39)
        )
        caller = scale(caller, level)
        if rng.random() < 0.68:
            steps = rng.uniform(-6, 4, 1 + n // (2 * RATE))
            caller *= curve(caller, 10 ** (steps / 20), 2 * RATE)
        # Include long stretches of a lone competing speaker. Also include
        # the nearest talker starting late or never appearing.
        timing = rng.random()
        if timing < 0.035:
            caller.fill(0)
        elif timing < 0.90:
            a = rng.integers(n // 10, n * 6 // 10)
            b = min(n, a + rng.integers(n // 6, n * 3 // 4))
            if timing < 0.11:
                a, b = 0, a
            elif timing < 0.26:
                b = n
            mute(caller, a, b)
        for _ in range(rng.integers(1, 4)):
            a = rng.integers(0, n - RATE)
            mute(caller, a, min(n, a + rng.integers(RATE // 6, 2 * RATE)))
        bed = np.zeros_like(caller)
        if count:
            for idx in ids[1:]:
                z = scale(self.voice_with_room(rng, idx, True), 0.035)
                if rng.random() < 0.69:
                    mute(z, 0, rng.integers(n // 20, n * 2 // 5))
                if rng.random() < 0.56:
                    a = rng.integers(n // 3, n * 5 // 6)
                    mute(z, a, min(n, a + rng.integers(RATE // 3, n // 2)))
                bed += z
            margin = rng.uniform(5, 30) if rng.random() < 0.9 else rng.uniform(-2, 6)
            bed = scale(bed, level * db(-margin))
        if rng.random() < 0.90:
            noise = crop(self.noise[rng.integers(len(self.noise))], n, rng)
            if rms(noise) < 1e-5 or rng.random() < 0.20:
                noise = rng.standard_normal(n, dtype=np.float32)
                poles = np.array([1.0, -rng.uniform(-0.55, 0.997)], np.float32)
                noise = signal.lfilter([np.float32(0.2)], poles, noise)
            snr = (
                rng.uniform(8, 42)
                if count or rng.random() < 0.69
                else rng.uniform(-4, 12)
            )
            bed += scale(color(noise, rng), level * db(-snr))
        # Device color, high-pass and bandwidth limits act on both signals.
        hp = rng.uniform(25, 290)
        low = (
            rng.uniform(2750, 5100) if rng.random() < 0.36 else rng.uniform(6300, 7900)
        )
        sos = signal.butter(
            2, [hp, low], fs=RATE, btype="bandpass", output="sos"
        ).astype("float32")
        caller, bed = signal.sosfilt(sos, np.stack((caller, bed)))
        if rng.random() < 0.45:
            local = smooth_db(caller + bed, rng.uniform(0.18, 0.82))
            target = rng.uniform(-34, -18)
            gain = (target - local) * rng.uniform(0.35, 0.92)
            gain = curve(caller, 10 ** (gain.clip(-12, 24) / 20), 512)
            caller *= gain
            bed *= gain
        if rng.random() < 0.26:
            # A smooth input gate, such as a preceding device noise suppressor.
            local = smooth_db(caller + bed, 0.03)
            u = ((local - local.max() + rng.uniform(26, 45)) / 13).clip(0.0, 1.0)
            gain = curve(caller, (0.05 + 0.95 * u * u), 512)
            caller *= gain
            bed *= gain
        if rng.random() < 0.23:
            for _ in range(rng.integers(1, 7)):
                a = rng.integers(0, n - 1600)
                b = a + 160 * rng.integers(1, 10)
                caller[a:b] = 0
                bed[a:b] = 0
        # Quantize the mixture only. The target stays continuous and additive.
        peak = max(1.0, float(abs(caller + bed).max()) / 0.975)
        caller /= peak
        mixture = np.rint((caller + bed / peak) * 32768.0) / 32768.0
        return caller, mixture - caller
