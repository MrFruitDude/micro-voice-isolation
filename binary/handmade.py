"""Weights written by hand, without any training: handmade.py OUT.nfw [NAME=VALUE ...]

The file has the format and size of micro-32, so every Micro program runs it. Of its 16,816 numbers only about a hundred are not zero. Every one
follows from a rule below, in decibels and frames.

The idea: whoever is nearest is loudest. Remember how loud the caller gets, and let through only what comes close to that.

What the network is given, per 32 ms: 0-31 the level of 32 bands (one unit is 24.08 dB), 32-63 the same above its running average, 64-71 eight
wide bands below their own recent peak, 72-79 the same below the loudest of them.

First layer (previous step visible to the last layer):
  loud      the mean level of the speech bands, almost linear
First recurrent layer:
  now       a copy of `loud`
  peak      the caller's level. Rises within a few steps to anything louder, sinks slowly while the caller speaks more softly, and stays
            where it is while everything is far below it. This is the memory that tells near from far
  floor     the noise. The mirror image: sinks at once, rises slowly
  close     +1 if the sound is less than `strict` dB below `peak`, else -1
  near      the same with `lax` dB
  above     +1 if the sound is more than `clear` dB above `floor`
Second recurrent layer:
  turn      +1 as soon as `close` is, then sinks back over about `linger` steps: soft ends of words count while the caller has just been loud
Last layer: the gate opens when `turn`, `near` and `above` all say so.
"""

import struct
import sys

H = 32
DB = 1 / 24.08  # one decibel in units of the input
SET = dict(slope=0.25, zero=-0.5, attack=0.5, rest=2.5, rise=0.5, calm=2.5, strict=9.0, lax=20.0, clear=6.0, linger=0.93, sharp=0.5, turn=6.0, near=6.0, above=6.0,
           low=3, high=27, bands=0.0, band_db=14.0)  # fmt: skip
OPEN = 9.0  # far enough for a gate to be 0 or 1
LOUD = 0
NOW, PEAK, FLOOR, CLOSE, NEAR, ABOVE, SHAPE = 0, 1, 2, 3, 4, 5, 8
TURN = 0


def layers(p):
    """Matrices as {(output, input): weight} and offsets as {output: value}, in the network's own units."""
    from math import log

    unit = p["slope"] * DB  # one decibel in `loud`, `now`, `peak` and `floor`
    first, first0 = {}, {}
    bands = range(int(p["low"]), int(p["high"]) + 1)
    for b in bands:
        first[LOUD, b] = p["slope"] / len(bands)
    first0[LOUD] = -p["slope"] * p["zero"]
    # Eight wide bands below their own peak, for the band gains
    for b in range(8):
        first[SHAPE + b, 64 + b] = 0.5

    keep, replace, new = 0, H, 2 * H  # rows: how much of the old stays, what the new value sees of the old, the new value
    xa, ra, a0 = {}, {}, {replace + i: OPEN for i in range(H)}
    for i in range(H):
        a0[keep + i] = -OPEN  # by default a unit is new at every step
    xa[new + NOW, LOUD] = 1.0
    for unit_, sign, steep, stay in ((PEAK, 1, p["attack"], p["rest"]), (FLOOR, -1, p["rise"], p["calm"])):
        xa[new + unit_, LOUD] = 1.0
        xa[keep + unit_, LOUD] = -sign * steep / unit
        ra[keep + unit_, unit_] = sign * steep / unit
        a0[keep + unit_] = stay
    for unit_, other, db in ((CLOSE, PEAK, p["strict"]), (NEAR, PEAK, p["lax"]), (ABOVE, FLOOR, -p["clear"])):
        xa[new + unit_, LOUD] = p["sharp"] / unit
        ra[new + unit_, other] = -p["sharp"] / unit
        a0[new + unit_] = p["sharp"] * db
    for b in range(8):
        xa[new + SHAPE + b, SHAPE + b] = 1.0

    xb, rb, b0 = {}, {}, {replace + i: OPEN for i in range(H)}
    for i in range(H):
        b0[keep + i] = -OPEN
    linger = log(p["linger"] / (1 - p["linger"]))
    b0[keep + TURN] = (linger - 4) / 2  # `linger` while `close` is -1, almost nothing kept while it is +1
    xb[keep + TURN, CLOSE] = -(linger + 4) / 2
    xb[new + TURN, CLOSE] = 3.0

    last, last0 = {}, {}
    A, B = H, 2 * H  # where the two recurrent layers lie in what the last layer sees
    for y in (0, 1):
        last[y, B + TURN], last[y, A + NEAR], last[y, A + ABOVE] = p["turn"], p["near"], p["above"]
        last0[y] = -(p["turn"] + p["near"] + p["above"]) + 6.0
    # Eight gains of 1 kHz each. The network hears four of them; the others follow the highest.
    for y in range(2, 16):
        last0[y] = 6.0
    if p["bands"]:
        for y in range(8):
            wide = [0, 1, 2, 3] if y == 0 else [4, 5] if y == 1 else [6] if y == 2 else [7]
            for w in wide:
                last[8 + y, A + SHAPE + w] = p["bands"] / DB / 0.5 / len(wide)
            last0[8 + y] = p["bands"] * p["band_db"]
    return [(80, H, 4096, first, first0), (H, 3 * H, 32767, xa, a0), (H, 3 * H, 32767, ra, {}), (H, 3 * H, 32767, xb, b0), (H, 3 * H, 32767, rb, {}), (3 * H, 16, 32767, last, last0)]


def pack(all_layers):
    """The packed file: 16-bit weights in tiles of 16 outputs and pairs of inputs, then a scale and an offset for every output."""
    out = b""
    for inputs, outputs, unit, w, offset in all_layers:
        whole, scale = [[0] * inputs for _ in range(outputs)], [0.0] * outputs
        for o in range(outputs):
            row = {i: v for (q, i), v in w.items() if q == o and v}
            if row:
                # As fine as 16 bits and a sum of 32 bits allow
                step = max(max(map(abs, row.values())) / 32000, sum(map(abs, row.values())) / 60000)
                scale[o] = step / unit
                for i, v in row.items():
                    whole[o][i] = round(v / step)
        for tile in range(0, outputs, 16):
            for i in range(0, inputs, 2):
                out += struct.pack("<32h", *(whole[tile + o][i + k] for o in range(16) for k in (0, 1)))
        out += struct.pack(f"<{outputs}f", *scale) + struct.pack(f"<{outputs}f", *(offset.get(o, 0.0) for o in range(outputs)))
    return out


if __name__ == "__main__":
    settings = SET | {k: float(v) for k, _, v in (a.partition("=") for a in sys.argv[2:])}
    assert settings.keys() == SET.keys(), settings.keys() - SET.keys()
    made = layers(settings)
    data = pack(made)
    open(sys.argv[1], "wb").write(data)
    print(f"{sys.argv[1]}: {len(data)} bytes, {sum(len(w) for *_, w, _ in made)} weights and {sum(len(b) for *_, b in made)} offsets that are not zero")
