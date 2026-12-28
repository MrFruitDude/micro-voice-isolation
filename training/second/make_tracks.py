"""Person and noise tracks of 40 s, kept as spectra: make_tracks.py FOLDER SEED caller=6500 other=6500 dry=400 noise=1000

The recipe of ../tracks.py. Sentences are cut and joined on the processor, rooms and spectra are done on the GPU.
"""

import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from recipes import BINS, FRAMES, RATE, WINDOW, db

N, SIZE = 40 * RATE, 16
rms = lambda x: float(np.sqrt(np.mean(np.square(x, dtype="float64")) + 1e-14))


class Bank:
    def __init__(self, folder):
        folder = Path(folder)
        self.data = np.memmap(folder / "speech.i16", "<i2", "r")
        readers = defaultdict(list)
        for who, at, n in json.loads((folder / "speech.json").read_text()):
            readers[who].append((at, n))
        self.readers = [v for _, v in sorted(readers.items())]
        noise = np.memmap(folder / "bank-noise.i16", "<i2", "r")
        self.noises = [noise[a : a + n] for a, n in json.loads((folder / "bank-noise.json").read_text())]

    def crop(self, x, n, rng):
        if len(x) < n:
            return np.resize(x, n).astype("float32") / 32768
        at = rng.integers(len(x) - n + 1)
        return x[at : at + n].astype("float32") / 32768

    def turns(self, rng, who, pause):
        import soxr

        rows, speed, out, at = self.readers[who], rng.uniform(0.88, 1.14), np.zeros(N, "float32"), int(rng.exponential(pause) * RATE)
        ramp = np.linspace(0, 1, 160, dtype="float32")
        while at < N:
            a, size = rows[rng.integers(len(rows))]
            x = self.crop(self.data[a : a + size], min(size, int(rng.uniform(1.0, 11.0) * RATE)), rng)
            x = soxr.resample(x, speed * RATE, RATE, quality="LQ")
            x[:160] *= ramp
            x[-160:] *= ramp[::-1]
            x = x * np.float32(0.05 / rms(x)) * db(rng.normal(0, 2.5))
            size = min(len(x), N - at)
            out[at : at + size] += x[:size]
            at += size + int((0.15 + rng.exponential(pause)) * RATE)
        return out

    def noise(self, rng):
        from scipy import signal

        kind = rng.random()
        if kind < 0.16:
            return signal.lfilter([1.0], [1.0, -rng.uniform(-0.5, 0.99)], rng.standard_normal(N, dtype="float32")).astype("float32")
        x = self.crop(self.noises[rng.integers(len(self.noises))], N, rng)
        if kind < 0.4:
            x = x + self.crop(self.noises[rng.integers(len(self.noises))], N, rng) * db(rng.uniform(-12, 3))
        return x


def work(queue, folder, kind, seed, numbers):
    """Joined sentences, and what the GPU has to do to them."""
    from scipy import signal

    os.environ["OMP_NUM_THREADS"] = "1"
    bank = Bank(folder)
    if kind in ("far", "near", "away", "bump", "floor"):
        import real

        places = real.Rooms(folder)
    rooms = len(json.loads((Path(folder) / "bank-rooms.json").read_text()))
    for i in range(0, len(numbers), SIZE):
        xs, who, room, level, shape = [], [], [], [], []
        for j in numbers[i : i + SIZE]:
            rng = np.random.default_rng([seed, j])
            p, r, l, h = int(rng.integers(len(bank.readers))), -1, 0.0, np.ones(N // 2 + 1, "complex64")
            if kind in ("far", "near", "away", "bump", "floor"):
                x, p = real.wave(kind, rng, bank, places, N)
            elif kind == "noise":
                x, p = bank.noise(rng), -1
            else:
                x = bank.turns(rng, p, rng.choice({"caller": [0.4, 1.2, 3.0], "other": [0.4, 1.5, 4.0], "dry": [0.2]}[kind]))
                if kind == "caller" and rng.random() < 0.7:
                    r, l = int(rng.integers(rooms)), rng.uniform(-30, -7) if rng.random() < 0.82 else rng.uniform(-7, 2)
                if kind == "other":
                    if rng.random() < 0.65:
                        sos = signal.butter(2, rng.uniform(1200, 7000), fs=RATE, output="sos")
                        h = np.interp(np.arange(N // 2 + 1), np.linspace(0, N // 2, 513), np.abs(signal.sosfreqz(sos, 513, fs=RATE)[1])).astype("complex64")
                    if rng.random() < 0.94:
                        r, l = int(rng.integers(rooms)), rng.uniform(-3, 17)
            xs.append(x), who.append(p), room.append(r), level.append(l), shape.append(h)
        queue.put((i // SIZE, np.stack(xs), who, room, np.array(level, "float32"), np.stack(shape) if kind == "other" else None))


def main():
    import torch

    folder, seed = Path(sys.argv[1]), int(sys.argv[2])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = json.loads((folder / "bank-rooms.json").read_text())
    data = np.fromfile(folder / "bank-rooms.i16", "<i2").astype("float32") / 32768
    tails = torch.zeros(len(rows), 8000)
    for i, (a, n) in enumerate(rows):
        tails[i, :n] = torch.from_numpy(data[a : a + n])
    window = torch.from_numpy(WINDOW).to(dev)
    level_of = lambda x: x.square().mean(-1, keepdim=True).sqrt()
    long = N + 8000 - 8000 % 512
    for q in sys.argv[3:]:
        kind, count = q.split("=")
        count, t = int(count) // SIZE * SIZE, time.time()
        if (folder / f"t-{kind}.json").exists():
            continue
        queue, workers = mp.get_context("spawn").Queue(6), 2
        blocks = [list(range(i, i + SIZE)) for i in range(0, count, SIZE)]
        for w in range(workers):
            mine = [j for b in blocks[w::workers] for j in b]
            mp.get_context("spawn").Process(target=work, args=(queue, str(folder), kind, seed + len(kind) * 1000 + ord(kind[0]), mine), daemon=True).start()
        who_all = []
        with (folder / f"t-{kind}.z").open("wb") as fz, (folder / f"t-{kind}.e").open("wb") as fe:
            for done in range(len(blocks)):
                _, x, who, room, level, shape = queue.get()
                x = torch.from_numpy(x).to(dev)
                if shape is not None:
                    x = torch.fft.irfft(torch.fft.rfft(x) * torch.from_numpy(shape).to(dev), N)
                room = torch.tensor(room)
                if (room >= 0).any():
                    tail = tails[room.clamp_min(0)].to(dev) * (room >= 0)[:, None].to(dev)
                    wet = torch.fft.irfft(torch.fft.rfft(x, long) * torch.fft.rfft(tail, long), long)[:, :N]
                    x = x + wet * level_of(x) * 10 ** (torch.from_numpy(level).to(dev)[:, None] / 20) / (level_of(wet) + 1e-9)
                x = x * 0.05 / level_of(x).clamp_min(1e-6)
                z = torch.view_as_real(torch.fft.rfft(x.view(len(x), FRAMES, 256, 2).mean(-1) * window)[..., :BINS]).half()
                p = torch.fft.rfft(x[:, 256:-256].reshape(len(x), FRAMES - 1, 512) * window.repeat(2))[..., :256].abs().square()
                e = (p.view(len(x), FRAMES - 1, 8, 32).mean(-1) + 1e-12).log10()
                e = torch.nn.functional.pad(e, (0, 0, 1, 0), value=-12).half()
                fz.write(z.cpu().numpy().tobytes()), fe.write(e.cpu().numpy().tobytes())
                who_all += who
                if done % 50 == 49:
                    print(kind, len(who_all), round(time.time() - t), "s", flush=True)
        (folder / f"t-{kind}.json").write_text(json.dumps(who_all))
        print(kind, len(who_all), "done", round(time.time() - t), "s", flush=True)


if __name__ == "__main__":
    main()
    for p in mp.active_children():
        p.kill()
    os._exit(0)
