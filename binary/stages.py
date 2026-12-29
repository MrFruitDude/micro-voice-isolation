"""Stops a finished program after each stage of its blocks and compares its memory with a plain calculation: stages.py [WIDTH] [BLOCKS]

Needs gdb and numpy. The plain calculation is in 64 bits, so small differences are expected and shown.
"""

import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build as B

width, blocks = int((sys.argv + ["128"])[1]), int((sys.argv + ["", "2"])[2] if len(sys.argv) > 2 else 2)
p = B.Program(width)
p.build()
text = p.c.lines
where = {t.rstrip(":"): p.c.base + at for at, n, t in text if not n}
stops = {"spectrum": where["80 features"], "features": where["the first layer"], "first": where["recurrent layer 1"], "one": where["recurrent layer 2"],
         "two": where["the last layer. It still sees the first layer of the step before"], "gate": where["the gate"]}  # fmt: skip
rooms = {"spectrum": [("power", "f", 128)], "features": [("inputs", "h", 80)], "first": [("hidden", "h", width)], "one": [("context", "h", 3 * width)],
         "two": [("context", "h", 3 * width)], "gate": [("y", "f", 16)]}  # fmt: skip
with tempfile.TemporaryDirectory() as d:
    script = [f"file {B.OUT}/micro-{width}", "set pagination off"] + [f"break *{a:#x}" for a in stops.values()]
    script += [f"run < {B.ROOT}/tests/data/call.pcm > /dev/null"]
    for b in range(blocks):
        for s in stops:
            for name, kind, n in rooms[s]:
                at = B.STATE_AT + 128 + getattr(p, name).disp
                script.append(f"dump binary memory {d}/{b}-{s} {at:#x} {at + n * struct.calcsize(kind):#x}")
            script.append("continue")
    (Path(d) / "x.gdb").write_text("\n".join(script + ["kill", "quit"]))
    said = subprocess.run(["gdb", "-nx", "-batch", "-x", f"{d}/x.gdb"], capture_output=True, text=True)
    got = {}
    for b in range(blocks):
        for s in stops:
            f = Path(d) / f"{b}-{s}"
            if f.exists():
                got[b, s] = np.frombuffer(f.read_bytes(), {"f": "<f4", "h": "<i2"}[rooms[s][0][1]]).astype(float)
    if len(got) < blocks * len(stops):
        print(said.stdout[-600:], said.stderr[-600:])

pcm = np.fromfile(B.ROOT / "tests/data/call.pcm", "<i2").astype(float)
sound = np.concatenate([np.zeros(259), pcm])
n = np.arange(256)
window = (0.25 + 0.75 * np.sin((n + 0.5) * np.pi / 256)) / 32768
nets = B.network(width)
sizes = np.repeat([2, 4, 8], [16, 8, 8])
edge = np.r_[np.cumsum(sizes) - sizes, 128]


def linear(q, m):
    inputs, tiles, w, scales, offsets = m
    w = np.array(w).reshape(tiles, inputs // 2, 2, 8, 2)
    if width == 128:
        top = np.maximum(1, np.abs(w).max((1, 4)))[:, None, :, :, None]
        w = np.round(w * 127 / top) * top / 127
    return np.einsum("tihoj,ij->tho", w, np.asarray(q, float).reshape(-1, 2)).ravel() * scales + offsets


bits = lambda x: np.float32(x).view(np.int32).astype(float)
log = lambda x: (bits(x + 1e-9) - 1065353216) * 2.0**-26 + 1
sigmoid = lambda x: 1 / (1 + np.exp(-x))
average, peak, top = np.zeros(32), np.full(8, -10.0), -10.0
previous, state = np.zeros(width), [np.zeros(width), np.zeros(width)]
short = lambda x, s: np.clip(np.round(x * s), -32768, 32767)


def compare(b, s, want):
    have = got.get((b, s))
    if have is None:
        print(f"block {b} {s:9} never reached")
        return
    off = np.abs(have - want)
    print(f"block {b} {s:9} largest difference {off.max():.3g} at {off.argmax()} (is {have[off.argmax()]:.6g}, should be {want[off.argmax()]:.6g}), largest value {np.abs(want).max():.3g}, {(off > 1e-3 * np.abs(want).max() + 2 * (s not in ('spectrum', 'gate'))).sum()} far off")


for b in range(blocks):
    x = sound[512 * b + 259 : 512 * b + 771].reshape(256, 2).mean(1) * window
    power = np.abs(np.fft.fft(x)[:128]) ** 2
    compare(b, "spectrum", power)
    bands = np.array([power[i:j].mean() for i, j in zip(edge[:-1], edge[1:])])
    level = log(bands)
    now = 0.09 * level + 0.91 * average / 8192
    average = short(now, 8192)
    coarse = log(bands.reshape(8, 4).mean(1))
    top = max(top - 0.003, coarse.max())
    peak = np.maximum(peak - 0.006, coarse)
    q = short(np.r_[level, level - now, coarse - peak, coarse - top], 4096)
    compare(b, "features", q)
    h = short(np.tanh(linear(q, nets[0])), 32767)
    compare(b, "first", h)
    x = h
    for i, s in enumerate(("one", "two")):
        wx, rh = linear(x, nets[1 + 2 * i]).reshape(3, -1), linear(state[i], nets[2 + 2 * i]).reshape(3, -1)
        z, r = sigmoid(wx[0] + rh[0]), sigmoid(wx[1] + rh[1])
        state[i] = short(z * state[i] / 32767 + (1 - z) * np.tanh(wx[2] + r * rh[2]), 32767)
        x = state[i]
        compare(b, s, np.r_[previous, state[0], state[1]])
    compare(b, "gate", sigmoid(linear(np.r_[previous, state[0], state[1]], nets[5])))
    previous = h
