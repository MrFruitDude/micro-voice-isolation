"""Calls that sound like real meetings: faint voices, long silences, somebody else first, a room that is never silent.

Also makes the tracks they need: other people and callers in more rooms, coughs and knocks, and room tone.
"""

import json
from pathlib import Path

import numpy as np
import recipes
from recipes import FRAMES, ODDS, RATE, db
from scipy import signal

SEC = RATE / 512
db2 = lambda v: 10 ** (np.asarray(v) / 20)


def phrases(e):
    """Stretches of speech in one track, cut only where the voice has died away."""
    p = e.sum(1)
    loud = np.quantile(p, 0.9)
    on = p > loud * 1.5e-3
    on = np.convolve(on, np.ones(5), "same") > 0
    d = np.diff(np.r_[0, on.astype(int), 0])
    out = []
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        while b < len(p) and p[b] > loud * 1e-5 and b - a < 500:
            b += 1
        if b - a >= 8:
            out.append((int(a), int(b)))
    return out, p, loud


class Mix(recipes.Mix):
    def __init__(self, tracks, frames=FRAMES, data="real", share=0.45, fresh=0.4):
        want = set(data.split(","))
        super().__init__(tracks, frames, ",".join(want - {"real", "open", "clean", "away", "away2", "dry"}))
        self.kinds.append("real")
        self.odds = np.r_[self.odds * (1 - share), share]
        self.opens = 0.7 if "open" in want else 0.0
        if "clean" in want:
            self.kinds.append("clean")
            self.odds = np.r_[self.odds * 0.9, 0.1]
        self.fresh = fresh
        self.back = 0.5 if "away2" in want else 0.35 if "away" in want else 0.0
        self.dry = 0.25 if "dry" in want else 0.0
        self.away = self.first = False
        self.kept = {}

    def track(self, rng, kind, avoid=()):
        if self.first and kind == "caller":
            self.first = False
            return super().track(rng, "away", avoid)
        if self.dry and kind == "other" and rng.random() < self.dry:
            return super().track(rng, "near" if rng.random() < 0.5 else "caller", avoid)
        new = {"other": "far", "caller": "near"}.get(kind)
        if new in self.t and rng.random() < self.fresh:
            kind = new
        return super().track(rng, kind, avoid)

    def call(self, rng, kind=None):
        kind = kind or str(rng.choice(self.kinds, p=self.odds))
        self.away = bool(self.back) and kind not in ("rival", "six", "nobody") and rng.random() < self.back
        self.first = self.away and kind != "real"
        if kind == "clean":
            cz, ce, _ = self.track(rng, "caller")
            z, ne, nothing = [], np.zeros_like(ce), np.zeros_like(ce)
            if rng.random() < 0.7:
                q, ne, _ = self.track(rng, "noise")
                g = db(-rng.uniform(45, 65))
                z, ne = [recipes.scaled(q, g)], ne * g * g
            return self.device(rng, [cz, *z], ce, nothing, ne)
        if kind != "real":
            return super().call(rng, kind)
        e = {k: np.zeros((self.n, 8), "float32") for k in ("caller", "voice", "noise")}
        parts = []
        for part, k, i, a, b, t, g in self.recipe(rng):
            at, store, _ = self.t[k]
            g = db2(g).astype("float32")
            parts.append(((at + i) * FRAMES + np.arange(a, b), np.arange(t, t + b - a), g))
            e[part][t : t + b - a] += 10 ** store[i, a:b].astype("float32") * (g * g)[:, None]
        return self.device(rng, parts, e["caller"], e["voice"], e["noise"], 0.2, 1.5)

    def pick(self, rng, kinds, avoid=()):
        kinds = [(k, w) for k, w in kinds if k in self.t]
        k = kinds[rng.choice(len(kinds), p=np.array([w for _, w in kinds]) / sum(w for _, w in kinds))][0]
        who = self.t[k][2]
        while True:
            i = int(rng.integers(len(who)))
            if who[i] < 0 or who[i] not in avoid:
                return k, i, int(who[i])

    def energy(self, kind, i):
        return 10 ** self.t[kind][1][i].astype("float32")

    def phrases(self, kind, i):
        if (kind, i) not in self.kept:
            self.kept[kind, i] = phrases(self.energy(kind, i))
        return self.kept[kind, i]

    def recipe(self, rng):
        n, out = self.n, []
        kind, i, me = self.pick(rng, [("away", 1)] if self.away else [("caller", 0.5), ("near", 0.3), ("talk", 0.35)])
        spans, p, loud = self.phrases(kind, i)
        # The wearer: short breaks or long silences, level different from phrase to phrase and drifting.
        long_, middle = rng.uniform(0.3, 0.95), rng.lognormal(np.log(5.5), 0.4)
        gap = lambda: min(40, rng.lognormal(np.log(middle), 0.8)) if rng.random() < long_ else 0.15 + rng.exponential(0.5)
        lead = gap() if rng.random() < 0.55 else rng.uniform(0, 1)
        opened = self.opens and rng.random() < self.opens
        if opened:
            lead = rng.uniform(3, 12)
        t = int(min(lead * SEC, n * (0.7 if rng.random() < 0.95 else 1.2)))
        knots = np.cumsum(np.r_[-rng.uniform(0, 300), rng.uniform(4, 15, 14) * SEC])
        drift = np.interp(np.arange(n), knots, rng.uniform(-1, 1, len(knots)) * rng.uniform(0, 8))
        vary, mine, levels, j = rng.uniform(1, 6), [], [], int(rng.integers(max(1, len(spans))))
        while t < n and spans:
            a, b = spans[j % len(spans)]
            b = min(b, a + n - t)
            g = drift[t : t + b - a] + rng.normal(0, vary)
            out.append(("caller", kind, i, a, b, t, g))
            levels.append(p[a:b] * 10 ** (g / 10))
            mine.append((t, t + b - a))
            t, j = t + b - a + int(gap() * SEC), j + 1
        # Everything else is set against how loud the wearer's loud moments are.
        ref = np.quantile(np.concatenate(levels), 0.9) if levels else loud
        # Other people: near or far, taking turns, mostly when the wearer is silent.
        near = rng.uniform(10, 20) if opened else np.clip(rng.normal(26, 9), 2, 44)
        if self.away:
            near = max(near, rng.uniform(5, 12))
        middles = [near] + ([near + rng.uniform(3, 14)] if rng.random() < 0.3 else [])
        polite = rng.beta(0.7, 1.3)
        blocked = [m for m in mine if rng.random() > polite]
        used = [me]
        for under in middles:
            people = []
            for _ in range(rng.choice([1, 2, 3, 4, 5], p=[0.28, 0.30, 0.22, 0.12, 0.08])):
                k, i, who = self.pick(rng, [("caller", 0.5), ("near", 0.5)] if self.dry and rng.random() < self.dry else [("other", 0.3), ("far", 0.55), ("talk", 0.3), ("caller", 0.05)], used)
                s, q, _ = self.phrases(k, i)
                if s:
                    used.append(who)
                    people.append([k, i, s, q, int(rng.integers(len(s))), np.clip(under + rng.normal(0, 4), 0, 46)])
            t, still, last = int(rng.uniform(-2, 1.5) * SEC), rng.lognormal(np.log(0.25), 0.8), -1
            while t < n and people:
                w = next(((a, b) for a, b in blocked if a <= t < b), None)
                if w:
                    t = w[1] + int(rng.uniform(0, 0.6) * SEC)
                    continue
                room = min((a for a, _ in blocked if a > t), default=n + 999) - t + int(0.4 * SEC)
                if room < 0.8 * SEC:
                    t += room
                    continue
                who = int(rng.integers(len(people)))
                if who == last and rng.random() < 0.7:
                    who = (who + 1) % len(people)
                k, i, s, q, at, level = people[who]
                people[who][4], last = at + 1, who
                a, b = next((s[(at + o) % len(s)] for o in range(len(s)) if np.diff(s[(at + o) % len(s)])[0] <= room), s[at % len(s)])
                if b - a > room:
                    b = a + max(6, room - 12) + int(np.argmin(q[a + max(6, room - 12) : a + room + 1]))
                a, t0 = a + max(0, -t), max(0, t)
                b = min(b, a + n - t0)
                if b - a >= 4:
                    g = 10 * np.log10(ref / max(np.quantile(q[a:b], 0.9), 1e-12)) - level + rng.normal(0, 2.5)
                    out.append(("voice", k, i, a, b, t0, np.full(b - a, g)))
                t += max(4, b - a) + int((rng.exponential(still) - (0.5 if rng.random() < 0.15 else 0)) * SEC)
        # A room is never silent: a steady floor, sometimes something louder on top, coughs and bumps.
        floor = np.clip(rng.normal(42, 7), 24, 60)
        if rng.random() < 0.8:
            floor = max(floor, near + rng.uniform(4, 14))
        beds = [([("floor", 1), ("noise", 0.25)], floor)]
        if rng.random() < 0.3:
            beds.append(([("noise", 1)], rng.uniform(22, 48)))
        if rng.random() < 0.35:
            beds.append(([("bump", 1)], rng.uniform(-3, 25)))
        for kinds, under in beds:
            if not any(k in self.t for k, _ in kinds):
                continue
            k, i, _ = self.pick(rng, kinds)
            q = self.energy(k, i).sum(1)
            top = np.quantile(q, 0.997 if k == "bump" else 0.5 if k == "floor" else 0.7)
            g, by, t = 10 * np.log10(ref / max(top, 1e-12)) - under, int(rng.integers(FRAMES)), 0
            while t < n:
                b = min(FRAMES, by + n - t)
                out.append(("noise", k, i, by, b, t, np.full(b - by, g)))
                t, by = t + b - by, 0
        return out


# ---- the new tracks, as waveforms


class Rooms:
    """Measured and better simulated rooms, always the whole response. The held-out ones never appear."""

    def __init__(self, folder):
        rows = json.loads((Path(folder) / "real-rooms.json").read_text())
        self.data = np.memmap(Path(folder) / "real-rooms.i16", "<i2", "r")
        names = sorted({r["room"] for r in rows if r["room"].startswith("mb")})
        held = {"air-meeting"} | set(names[::10])
        self.by = {}
        for r in rows:
            if r["room"] not in held and r["t60"] <= 2:
                self.by.setdefault(r["src"], []).append(r)

    def __call__(self, rng, x, src, tail):
        rows = self.by[src]
        rooms = sorted({r["room"] for r in rows}) if src in ("air", "handset") else None
        if rooms:
            room = rooms[rng.integers(len(rooms))]
            rows = [r for r in rows if r["room"] == room]
        r = rows[rng.integers(len(rows))]
        h = self.data[r["at"] : r["at"] + r["n"]].astype("float32") / 32768
        h[r["d"] + 40 :] *= np.float32(db2(tail))
        return signal.oaconvolve(x, h)[r["d"] : r["d"] + len(x)].astype("float32")


def colour(rng, x, spread):
    """A random slope above 1 kHz."""
    slope = rng.normal(0, spread)
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    return np.fft.irfft(np.fft.rfft(x) * db2((slope * np.log2(np.maximum(f, 1000) / 1000)).clip(-24, 18)), len(x)).astype("float32")


def steady(rng, n):
    """Room tone: shaped hiss, slowly breathing, sometimes with mains hum."""
    f = np.fft.rfftfreq(n, 1 / RATE)
    points = np.r_[0, np.geomspace(60, 8000, 9)]
    shape = np.interp(f, points, np.r_[-20, np.cumsum(rng.normal(-3, 4, 9))])
    x = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * db2(shape), n)
    x /= np.sqrt(np.mean(x**2))
    if rng.random() < 0.3:
        t, base = np.arange(n) / RATE, rng.choice([50, 60])
        x += sum(db2(rng.uniform(-24, -4)) * np.sin(2 * np.pi * base * k * t + rng.uniform(0, 6)) for k in range(1, 8))
    wave = np.interp(np.arange(n), np.linspace(0, n, 12), rng.normal(0, 1, 12))
    return (x * db2(wave)).astype("float32")


def bumps(rng, n, bank):
    """Coughs, knocks on the microphone and table, and short sharp sounds from the noise bank."""
    x = np.zeros(n, "float32")
    for _ in range(rng.integers(3, 14)):
        kind = rng.random()
        if kind < 0.35:
            m = int(rng.uniform(0.08, 0.5) * RATE)
            t = np.arange(m) / RATE
            y = np.sin(2 * np.pi * rng.uniform(35, 180) * t * (1 - 0.3 * t)) * np.exp(-t / rng.uniform(0.02, 0.12))
            y += rng.uniform(0.05, 0.8) * rng.standard_normal(m) * np.exp(-t / rng.uniform(0.002, 0.02))
        elif kind < 0.7:
            y = []
            for _ in range(rng.integers(1, 4)):
                m = int(rng.uniform(0.2, 0.45) * RATE)
                t = np.arange(m) / RATE
                noise = rng.standard_normal(m)
                for _ in range(3):
                    c = rng.uniform(350, 4500)
                    noise = noise + 3 * signal.sosfilt(signal.butter(1, [c * 0.8, min(7900, c * 1.25)], fs=RATE, btype="bandpass", output="sos"), noise)
                env = np.exp(-t / rng.uniform(0.02, 0.05)) + rng.uniform(0.15, 0.5) * np.exp(-(((t - 0.12) / rng.uniform(0.05, 0.12)) ** 2))
                buzz = signal.sawtooth(2 * np.pi * rng.uniform(90, 320) * t) * np.clip((t - 0.1) / 0.05, 0, 1) * np.exp(-t / 0.12)
                y += [noise / np.abs(noise).max() * env + rng.uniform(0, 0.6) * buzz, np.zeros(int(rng.uniform(0.03, 0.25) * RATE))]
            y = np.concatenate(y)
        else:
            z = bank[rng.integers(len(bank))]
            top = int(np.argmax(np.abs(z.astype("int32"))))
            y = z[max(0, top - 800) : top + int(rng.uniform(0.1, 0.8) * RATE)].astype("float64")
            m = min(200, len(y) // 2)
            y[:m] *= np.linspace(0, 1, m)
            y[len(y) - m :] *= np.linspace(1, 0, m)
        y = y / max(np.abs(y).max(), 1e-9) * db2(rng.uniform(-14, 0))
        a = int(rng.integers(0, n - len(y)))
        x[a : a + len(y)] += y.astype("float32")
    return x


def hall(rng, x):
    """A made room: noise dying away, faster in the high bands, after a few early reflections. Decay 0.4 to 3.2 s."""
    t60, drr = np.exp(rng.uniform(np.log(0.4), np.log(3.2))), rng.uniform(-10, 6)
    n = int(min(1.1 * t60, 3.3) * RATE)
    t, f = np.arange(n) / RATE, np.fft.rfftfreq(n, 1 / RATE)
    edges = np.r_[0, 250, 500, 1000, 2000, 4000, 8001]
    slow = np.linspace(rng.uniform(0.9, 1.4), rng.uniform(0.35, 0.8), 6)
    h = np.zeros(n)
    for a, b, k in zip(edges[:-1], edges[1:], slow):
        part = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * ((f >= a) & (f < b)), n)
        h += part / max(part.std(), 1e-9) * np.sqrt((b - a) / 8000) * 10 ** (-3 * t / (t60 * k))
    start = int(rng.uniform(0.002, 0.012) * RATE)
    h[:start] = 0
    h *= 1 - 0.7 * np.exp(-t / rng.uniform(0.003, 0.02))
    h *= np.sqrt(10 ** (-drr / 10) / max(np.square(h).sum(), 1e-12))
    for _ in range(rng.integers(2, 9)):
        h[int(rng.uniform(0.001, 0.05) * RATE)] += rng.choice([-1, 1]) * db2(-rng.uniform(3, 18))
    h[0] = 1.0
    return signal.oaconvolve(x, h)[: len(x)].astype("float32")


def wave(kind, rng, bank, rooms, n):
    """One new track: (waveform, reader or -1)."""
    p = int(rng.integers(len(bank.readers)))
    if kind == "floor":
        return steady(rng, n), -1
    if kind == "bump":
        return bumps(rng, n, bank.noises), -1
    if kind == "away":
        x = bank.turns(rng, p, rng.choice([0.2, 0.5, 1.0]))
        x = rooms(rng, x, rng.choice(["air", "mb"], p=[0.4, 0.6]), rng.normal(0, 3)) if rng.random() < 0.55 else hall(rng, x)
        return colour(rng, x, 1.5), p
    if kind == "far":
        x = colour(rng, bank.turns(rng, p, rng.choice([0.2, 0.5, 1.0])), 2.5)
        if rng.random() < 0.3:
            x = signal.sosfilt(signal.butter(2, rng.uniform(2000, 7000), fs=RATE, output="sos"), x).astype("float32")
        return rooms(rng, x, rng.choice(["air", "mb", "head"], p=[0.35, 0.3, 0.35]), rng.normal(0, 3)), p
    x = bank.turns(rng, p, rng.choice([0.2, 0.5]))
    how = rng.random()
    if how < 0.25:
        x = rooms(rng, x, "handset", rng.uniform(-16, 0))
    elif how < 0.8:
        x = rooms(rng, x, rng.choice(["air", "mb"]), rng.uniform(-28, -8))
    return colour(rng, x, 1.5), p


__all__ = ["Mix", "Rooms", "wave", "db", "ODDS"]
