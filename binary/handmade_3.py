"""The third network written by hand, without any training: handmade_3.py OUT.nfw

Same file format and size as micro-32. It was the best of 73 designs on practice clips and was fixed before the recordings in the README were heard.

The idea: remember how loud the caller gets, separately in eight regions of the voice. A sharp start of a word counts extra, and a confident
syllable lets the softer sounds after it through. A strong new start can also pull an old, too loud memory down.

What the network is given, per 32 ms: 0-31 the level of 32 bands, 32-63 the same above its running average (64-79 are not used here).

First layer, one unit per region:
  0-7       level against a starting value
  8-15      rise above the running average
  16-31     left over from an earlier design, nothing reads them
First recurrent layer:
  0-7       level that rises quickly and sinks slowly
  8-15      level now
  16-23     a start was heard, kept for a syllable
  24-31     how suddenly the level went up
Second recurrent layer:
  0-7       the caller's level: rises to anything louder, sinks very slowly
  8-15      close to the caller's level right now?
  16-23     the same over several steps
  24-31     a confident syllable was heard. Lowers the bar for 8-15, a pause takes it away again
Last layer: two gate values from these votes, then gains for four regions and the bands above 4 kHz.
"""

import sys
from math import log

from handmade import H, pack

REGIONS = [(1, 3), (3, 5), (5, 8), (8, 12), (12, 16), (16, 22), (22, 27), (27, 32)]  # bands of 125 Hz; the lowest is rumble
VOTES = [0.14, 0.15, 0.14, 0.11, 0.10, 0.13, 0.12, 0.11]  # how much each region has to say
S = 0.16  # one unit of level (24.08 dB) in the network's memory
START, TILT = 0.5, 0.2  # the starting level, a little higher for low regions
MARGIN = 1.03  # how far below the caller's level still counts, in units of level
SHARED = 0.5  # half of the caller's level comes from all regions together


def layers():
    first, xa, ra, xb, rb, last = made = [({}, {}) for _ in range(6)]

    def row(layer, unit, terms, offset=0.0):
        weights, offsets = layer
        assert unit not in offsets
        offsets[unit] = offset
        weights.update({(unit, source): value for source, value in terms.items() if value})

    def cell(x, r, unit, terms, offset=0.0, keep=0.01, history=None):
        """A unit of a recurrent layer. keep=None: the caller of this function writes that row."""
        if keep is not None:
            row(x, unit, {}, log(keep / (1 - keep)))
        row(x, 2 * H + unit, terms, offset)
        if history:
            row(x, H + unit, {}, 10)
            row(r, 2 * H + unit, history)

    def mean(low, high, weight, shift=0):
        return {band + shift: weight / (high - low) for band in range(low, high)}

    for i, (low, high) in enumerate(REGIONS):
        row(first, i, mean(low, high, S), -S * (START + TILT * (0.5 - i / 7)))
        row(first, 8 + i, mean(low, high, 3, 32))
        row(first, 16 + i, mean(low, high, 4), 3)
        row(first, 24 + i, mean(low, high, 4, 32))

        cell(xa, ra, i, {i: 1}, keep=None)
        row(xa, i, {8 + i: -2}, 0.45)
        cell(xa, ra, 8 + i, {i: 1})
        cell(xa, ra, 16 + i, {8 + i: 2}, -1.05, None)
        row(xa, 16 + i, {8 + i: -3}, 2)
        cell(xa, ra, 24 + i, {i: 5 / S}, -1, None, {8 + i: -5 / S})
        row(xa, 24 + i, {i: -5 / S}, 2)
        row(ra, 24 + i, {8 + i: 5 / S})

        cell(xb, rb, i, {i: 1}, keep=None)
        row(xb, i, {i: -8 / S, 16 + i: -1.3}, 4)
        row(rb, i, {i: 8 / S})
        for unit, source, width, margin, keep in ((8 + i, 8 + i, 3.2, MARGIN, 0.12), (16 + i, i, 3.6, MARGIN - 0.02, 0.87)):
            memory = {j: -width * SHARED * vote / S for j, vote in enumerate(VOTES)}
            memory[i] -= width * (1 - SHARED) / S
            if unit == 8 + i:
                memory.update({24 + j: 0.8 * vote for j, vote in enumerate(VOTES)})
            cell(xb, rb, unit, {source: width / S}, margin * width, keep, memory)
        cell(xb, rb, 24 + i, {8 + i: 5 / S, 16 + i: 0.6}, 5 * (MARGIN - 0.18), None, {i: -5 / S})
        row(xb, 24 + i, {8 + i: -5 / S, 16 + i: 2}, 1 - 5 * (MARGIN - 0.18))
        row(rb, 24 + i, {i: 5 / S})

    # The last layer sees the first recurrent layer from 32 and the second from 64
    for out, groups, offset in ((0, {72: 14, 80: 1, 48: 3, 56: 2}, 0.2), (1, {72: 6, 80: 0.5, 48: 2, 56: 2}, 0.45)):
        row(last, out, {start + i: vote * weight for start, weight in groups.items() for i, vote in enumerate(VOTES)}, offset)
    steady = {80 + i: 0.8 * vote for i, vote in enumerate(VOTES)}
    for j, (low, high) in enumerate(((0, 16), (16, 24), (24, 28), (28, 32))):
        shares = [max(0, min(high, b) - max(low, a)) for a, b in REGIONS]
        row(last, 8 + j, {72 + i: 1.1 * share / sum(shares) for i, share in enumerate(shares)} | steady, 3)
    for j in range(12, 16):
        row(last, j, steady, 4)
    sizes = [(80, H, 4096)] + [(H, 3 * H, 32767)] * 4 + [(3 * H, 16, 32767)]
    return [(*size, *layer) for size, layer in zip(sizes, made)]


if __name__ == "__main__":
    all_layers = layers()
    data = pack(all_layers)
    with open(sys.argv[1], "wb") as out:
        out.write(data)
    print(f"{sys.argv[1]}: {len(data)} bytes, {sum(len(w) for *_, w, _ in all_layers)} weights and {sum(1 for *_, b in all_layers for v in b.values() if v)} offsets that are not zero")
