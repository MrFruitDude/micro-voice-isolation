"""Writes Micro as a finished Linux program for Intel and AMD, byte by byte: build.py [delay=48|16] [32|64|128|FILE.nfw ...]

No compiler, assembler or linker takes part, and no library is inside. The file is the ELF header, about 15 KB of instructions, the tables and
the network in the order a step reads it. It takes 16 kHz mono PCM16 on standard input and has no arguments:

    build/micro-128 <in.pcm >out.pcm

It writes the samples of `build/micro weights/micro-128.nfw`, bit for bit. build/micro-128.txt lists every instruction with its bytes. A FILE.nfw of
the same format, such as one from handmade.py, becomes build/FILE. After delay=16 a sample waits 16 ms at most instead of 48, and the name ends in -16ms.
"""

import re
import struct
import sys
from pathlib import Path

from x86 import R8, R9, R10, R12, R13, R14, R15, RAX, RBP, RBX, RCX, RDI, RDX, RSI, Block, Code, Mem

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build"
CODE_AT, STATE_AT = 0x400000, 0x10000000
HOP, SIDE, READ = 512, 3, 32768
# How far ahead of the sums weights are fetched, in bytes. Measured on an i5-8400: micro-128 gains 15 to 18%, micro-64 4%, micro-32 nothing.
AHEAD = {32: 0, 64: 1536, 128: 6144}
CARRY = 2 * (SIDE + HOP // 2)  # bytes kept from block to block

f32 = lambda v: struct.unpack("<f", struct.pack("<f", v))[0]
bits = lambda v: struct.unpack("<f", struct.pack("<I", v))[0]


def tables():
    """The tables of the assembly version, as numbers."""
    found, name = {}, None
    for line in (ROOT / "src/tables.s").read_text().splitlines():
        if line.startswith("TABLE"):
            name = line.split()[1]
            found[name] = []
        elif ".long" in line.split("//")[0]:
            found[name] += [bits(int(v, 16)) for v in line.split("//")[0].split(".long")[1].split(",")]
    return found


# ------------------------------------------------------------------------------------------------------------- the network


def network(width, file=None):
    """The packed file as matrices: (inputs, tiles, weights, scales, offsets)."""
    data, at = Path(file or ROOT / f"weights/micro-{width}.nfw").read_bytes(), 0
    three = 3 * width

    def take(count, kind):
        nonlocal at
        size = struct.calcsize(f"<{count}{kind}")
        at += size
        return struct.unpack(f"<{count}{kind}", data[at - size : at])

    out = []
    for inputs, outputs in [(80, width)] + [(width, three)] * 4 + [(three, 16)]:
        w = take(inputs * outputs, "h")
        out.append((inputs, outputs // 16, w, list(take(outputs, "f")), list(take(outputs, "f"))))
    assert at == len(data)
    return out


def coarse(inputs, w, scales):
    """One tile in 8 bits, with one factor for every output, in the arithmetic of the scored filter."""
    where = lambda i: i // 16 % 2 * 8 + i % 16 // 2
    largest = [1.0] * 16
    for i, v in enumerate(w):
        largest[where(i)] = max(largest[where(i)], abs(v))
    small = []
    for i, v in enumerate(w):
        x = f32(f32(v * 127.0) / largest[where(i)])
        small.append(int(abs(x) + 0.5) * (1 if x >= 0 else -1))
    return small, [f32(s * f32(top / 127.0)) for s, top in zip(scales, largest)]


def stream(matrix, sizes, narrow):
    """A matrix in the order the kernels read it: `sizes` tiles side by side, then their scales and offsets."""
    inputs, tiles, w, scales, offsets = matrix
    assert sum(sizes) == tiles
    out, first = bytearray(), 0
    for size in sizes:
        group, factors = [], []
        for t in range(first, first + size):
            tile, scale = w[t * inputs * 16 : (t + 1) * inputs * 16], scales[t * 16 : t * 16 + 16]
            if narrow:
                tile, scale = coarse(inputs, tile, scale)
            group.append(tile)
            factors += scale
        for pair in range(inputs // 2):
            for tile in group:
                low, high = tile[32 * pair : 32 * pair + 16], tile[32 * pair + 16 : 32 * pair + 32]
                if narrow:
                    # Outputs 0 to 7 in the even bytes, moved up by 128. Outputs 8 to 15 in the odd bytes. See `kernel`.
                    out += bytes(b for a, h in zip(low, high) for b in (a + 128, h & 255))
                else:
                    out += struct.pack("<32h", *low, *high)
        out += struct.pack(f"<{16 * size}f", *factors) + struct.pack(f"<{16 * size}f", *offsets[16 * first : 16 * (first + size)])
        first += size
    return out


# ------------------------------------------------------------------------------------------------------------- the program


class Program:
    def __init__(self, width, file=None, delay=48):
        assert delay in (16, 48)
        self.width, self.narrow, self.file, self.soon = width, width == 128, file, delay == 16
        self.c = Code(CODE_AT + 64 + 3 * 56)
        self.pool, self.known, self.at = bytearray(), {}, 0
        self.t = tables()
        self.spills = 0

    # Fixed numbers, reached from rbx
    def put(self, values, kind="f"):
        data = struct.pack(f"<{len(values)}{kind}", *values)
        if data not in self.known:
            size = min(32, len(data))
            self.pool += bytes(-len(self.pool) % size)
            self.known[data] = len(self.pool)
            self.pool += data
        return Mem(RBX, self.known[data] - 128)

    def all(self, value, kind="f"):
        return self.put([value] * (8 if kind != "h" else 16), kind)

    # Memory of the call, reached from rbp
    def room(self, name, size, align=32):
        self.at += -self.at % align
        setattr(self, name, Mem(RBP, self.at - 128))
        self.at += size

    def block(self):
        return Block(self.c, self.spill, 80)

    # -------------------------------------------------------------------------------- complex numbers on signed values
    # A number is (sign, value), or None for zero.
    def signed(self, b):
        memo = {}

        def do(key, make):
            if key not in memo:
                memo[key] = make()
            return memo[key]

        def add(x, y):
            if x is None or y is None:
                return x or y
            (p, u), (q, v) = x, y
            if p == q:
                pair = tuple(sorted((u, v), key=id))
                return p, do(("+", *map(id, pair)), lambda: b.op("addps", u, v))
            if ("-", id(v), id(u)) in memo:
                return -p, memo["-", id(v), id(u)]
            return p, do(("-", id(u), id(v)), lambda: b.op("subps", u, v))

        def neg(x):
            return None if x is None else (-x[0], x[1])

        def mul(x, m):
            return None if x is None else (x[0], do(("*", id(x[1]), id(m)), lambda: b.op("mulps", x[1], m)))

        def fma(x, m, z):
            """x·m + z, rounded once"""
            if x is None:
                return z
            if z is None:
                return mul(x, m)
            same = x[0] == z[0]
            return z[0], do(("f", same, id(x[1]), id(m), id(z[1])), lambda: b.fma(x[1], m, z[1], negate=not same))

        def turn(z, w):
            """z · (c - i s)"""
            (re, im), (c, s) = z, w
            return fma(re, c, mul(im, s)), fma(neg(re), s, mul(im, c))

        cadd = lambda a, b: (add(a[0], b[0]), add(a[1], b[1]))
        csub = lambda a, b: (add(a[0], neg(b[0])), add(a[1], neg(b[1])))
        quarter = lambda z: (z[1], neg(z[0]))

        def four(a, b, c, d):
            ac, bd, diff, cross = cadd(a, c), cadd(b, d), csub(a, c), quarter(csub(b, d))
            return cadd(ac, bd), cadd(diff, cross), csub(ac, bd), csub(diff, cross)

        def eight(a, v):
            even, odd = four(a[0], a[2], a[4], a[6]), four(a[1], a[3], a[5], a[7])
            minus = lambda z: (neg(z[0]), neg(z[1]))
            o3 = odd[3]
            # Three eighths: (re, im) · (-v - i v)
            third = (fma(neg(o3[0]), v, mul(o3[1], v)), fma(neg(o3[0]), v, neg(mul(o3[1], v))))
            odd = (odd[0], turn(odd[1], (v, v)), quarter(odd[2]), third)
            return [cadd(even[j], odd[j]) for j in range(4)] + [cadd(even[j], minus(odd[j])) for j in range(4)]

        self.real = lambda x: None if x is None else x[1] if x[0] > 0 else b.op("xorps", x[1], self.all(-0.0))
        return turn, four, eight, fma, mul

    def transpose(self, b, r):
        lo = [b.op("unpcklps", r[i], r[i + 1]) for i in (0, 2, 4, 6)]
        hi = [b.op("unpckhps", r[i], r[i + 1]) for i in (0, 2, 4, 6)]
        q = [b.op(k, x[i], x[i + 1]) for i in (0, 2) for x in (lo, hi) for k in ("unpcklpd", "unpckhpd")]
        return [b.op("perm2f128", q[i], q[i + 4], 0x20) for i in range(4)] + [b.op("perm2f128", q[i], q[i + 4], 0x31) for i in range(4)]

    def spectrum(self):
        """r14: the samples, with what was carried over before them. Leaves the energy of 128 bins in `power`."""
        self.c.note("the spectrum: 256 points, 4 x 8 across the vectors and 8 along them")
        b = self.block()
        turn, four, eight, fma, mul = self.signed(b)
        window, inner, outer = self.t["micro_window"], self.t["micro_inner"], self.t["micro_outer"]
        v = b.op("loadps", None, self.all(bits(0x3F3504F3)))
        ones = b.load(self.all(1, "h"))
        parts = []
        for s in range(4):
            time = []
            for j in range(8):
                n = s + 4 * j
                # Each point is the average of two samples. The half is in the window already.
                x = b.op("cvtdq2ps", None, b.op("pmaddwd", ones, Mem(R14, CARRY + 32 * n)))
                time.append(((1, b.op("mulps", x, self.put([q / 2 for q in window[8 * n : 8 * n + 8]]))), None))
            parts.append(eight(time, v))
        rows = [[None] * 8 for _ in range(4)]
        for i in range(8):
            z = [parts[0][i]]
            for s in (1, 2, 3):
                if i == 0:
                    z.append(parts[s][0])
                    continue
                c, si = inner[(i - 1) * 8 + 2 * (s - 1) : (i - 1) * 8 + 2 * s]
                si = -si if i <= 4 else si
                w = [b.op("broadcastss", None, self.put([q])) for q in (c, si)]
                z.append(turn(parts[s][i], w))
            for m, value in enumerate(four(*z)):
                rows[m][i] = value
        zero = None
        for m in range(4):
            sides = []
            for side in (0, 1):
                row = [self.real(z[side]) for z in rows[m]]
                if None in row:
                    zero = zero or b.load(self.all(0.0))
                    row = [q or zero for q in row]
                sides.append(self.transpose(b, row))
            z = [((1, sides[0][0]), (1, sides[1][0]))]
            for j in range(1, 8):
                at = lambda half, part: 112 * m + 56 * half + 8 * (j - 1) + part
                c, s = (self.put(outer[at(0, p) : at(0, p) + 4] + outer[at(1, p) : at(1, p) + 4]) for p in (0, 4))
                z.append(turn(((1, sides[0][j]), (1, sides[1][j])), (c, s)))
            for k, (re, im) in enumerate(eight(z, v)[:4]):
                b.store(self.power + 32 * (4 * k + m), b.fma(re[1], re[1], b.op("mulps", im[1], im[1])))
        b.done()

    def features(self):
        """80 loudness features, as shorts."""
        self.c.note("80 features")
        b, one = self.block(), 1.0

        def log(x):
            x = b.op("cvtdq2ps", None, b.op("psubd", b.op("addps", x, self.all(1e-9)), self.all(0x3F800000, "i")))
            return b.op("addps", b.op("mulps", x, self.all(2.0**-26)), self.all(one))

        def pool4(at):
            r = [b.op("insertf128", b.op("loadps:x", None, at + 16 * i), at + 16 * i + 64, 1) for i in range(4)]
            lo, hi = (b.op(k, r[0], r[1]) for k in ("unpcklps", "unpckhps")), (b.op(k, r[2], r[3]) for k in ("unpcklps", "unpckhps"))
            (a, c), (d, e) = lo, hi
            x = [b.op("unpcklpd", a, d), b.op("unpckhpd", a, d), b.op("unpcklpd", c, e), b.op("unpckhpd", c, e)]
            return b.op("mulps", b.op("addps", b.op("addps", b.op("addps", x[0], x[1]), x[2]), x[3]), self.all(0.25))

        def shorts(to, x, y, scale):
            x, y = (b.op("cvtps2dq", None, b.op("mulps", v, self.all(scale))) for v in (x, y))
            b.store(to, b.op("permq", None, b.op("packssdw", x, y), 0xD8))

        bands = []
        for i in (0, 1):
            x = b.op("haddps", b.load(self.power + 64 * i), self.power + 64 * i + 32)
            bands.append(b.op("mulps", b.op("permpd", None, x, 0xD8), self.all(0.5)))
        bands.append(pool4(self.power + 128))
        x = self.transpose(b, [b.load(self.power + 256 + 32 * i) for i in range(8)])
        total = x[0]
        for v in x[1:]:
            total = b.op("addps", total, v)
        bands.append(b.op("mulps", total, self.all(0.125)))
        level, above, average = [], [], []
        for i, x in enumerate(bands):
            b.store(self.bands + 32 * i, x)
            x = log(x)
            before = b.op("cvtdq2ps", None, b.op("pmovsxwd", None, self.average + 16 * i))
            now = b.op("addps", b.op("mulps", x, self.all(0.09)), b.op("mulps", before, self.all(bits(0x38E8F5C3))))
            level.append(x)
            average.append(now)
            above.append(b.op("subps", x, now))
            if i % 2:
                shorts(self.inputs + 32 * (i // 2), *level[-2:], 4096.0)
                shorts(self.inputs + 64 + 32 * (i // 2), *above[-2:], 4096.0)
                shorts(self.average + 32 * (i // 2), *average[-2:], 8192.0)
        b.done()
        b = self.block()
        x = log(pool4(self.bands))
        top = b.op("maxps", x, b.op("perm2f128", x, x, 1))
        top = b.op("maxps", top, b.op("permilps", None, top, 0x4E))
        top = b.op("maxps", top, b.op("permilps", None, top, 0xB1))
        top = b.op("maxps", top, b.op("subps", b.load(self.highest), self.all(0.003)))
        top = b.op("maxps", top, self.all(-10.0))
        peak = b.op("maxps", x, b.op("subps", b.load(self.peak), self.all(bits(0x3BC49BA6))))
        b.store(self.highest, top)
        b.store(self.peak, peak)
        shorts(self.inputs + 128, b.op("subps", x, peak), b.op("subps", x, top), 4096.0)
        b.done()

    # ------------------------------------------------------------------------------------------------- matrix products
    def kernel(self, tiles):
        """rsi weights, rdi inputs (shorts), r9 bytes of inputs, r10 groups, r8 outputs. rsi and r8 move on.

        8-bit weights: 32 bytes hold two weights of each of 16 outputs, a + 128 in the even bytes and h in the odd ones. As shorts they are
        256 h + a + 128, and shifted right by 8 they are h. With A the sums of the first and H those of the second, the outputs are H and
        A - 256 H - 128 (sum of the inputs), exactly, whatever overflows on the way. So nothing has to be unpacked, which only one of the
        processor's ports can do.
        """
        c = self.c
        c.align(16)
        c.label(f"kernel_{tiles}")
        if self.narrow:
            # 128 times the sum of all inputs
            c.v("xorps", 0, 0, 0, wide=False)
            c.v("loadps", 2, None, self.all(1, "h"))
            c.mov(RAX, R9)
            c.label(f"sum_{tiles}")
            c.v("pmaddwd", 1, 2, Mem(RDI, -32, RAX))
            c.v("paddd", 0, 0, 1)
            c.sub(RAX, 32)
            c.jump(f"sum_{tiles}", "nz")
            c.v("extracti128", 0, None, 1, 1)
            c.v("paddd", 0, 0, 1, wide=False)
            c.v("pshufd", 1, None, 0, 0x4E, wide=False)
            c.v("paddd", 0, 0, 1, wide=False)
            c.v("pshufd", 1, None, 0, 0xB1, wide=False)
            c.v("paddd", 0, 0, 1, wide=False)
            c.vshift("pslld", 0, 0, 7, wide=False)
            c.v("pbroadcastd", 0, None, 0)
            c.v("storeps", 0, None, self.shift)
        c.addr(RDI, R9)
        c.label(f"group_{tiles}")
        for k in range(2 * tiles):
            c.v("xorps", k, k, k, wide=False)
        c.mov(RAX, R9)
        c.neg(RAX)
        c.align(32)
        c.label(f"pair_{tiles}")
        c.v("pbroadcastd", 15, None, Mem(RDI, 0, RAX))
        ahead = AHEAD[self.width] if tiles > 1 else 0
        for line in range(ahead, ahead + tiles * (32 if self.narrow else 64), 64) if ahead else ():
            c.op([0x0F, 0x18], 1, Mem(RSI, line), f"prefetcht0 {Mem(RSI, line)}", w=0)
        for t in range(tiles):
            if self.narrow:
                c.v("loadps", 14, None, Mem(RSI, 32 * t))
                c.vshift("psraw", 13, 14, 8)
                c.v("pmaddwd", 14, 14, 15)
                c.v("pmaddwd", 13, 13, 15)
                c.v("paddd", 2 * t, 2 * t, 14)
                c.v("paddd", 2 * t + 1, 2 * t + 1, 13)
            else:
                for k in (0, 1):
                    c.v("pmaddwd", 14, 15, Mem(RSI, 64 * t + 32 * k))
                    c.v("paddd", 2 * t + k, 2 * t + k, 14)
        c.add(RSI, tiles * (32 if self.narrow else 64))
        c.add(RAX, 4)
        c.jump(f"pair_{tiles}", "nz")
        for t in range(tiles):
            if self.narrow:
                c.vshift("pslld", 14, 2 * t + 1, 8)
                c.v("psubd", 2 * t, 2 * t, 14)
                c.v("psubd", 2 * t, 2 * t, self.shift)
            for k in (0, 1):
                r, at = 2 * t + k, 64 * t + 32 * k
                c.v("cvtdq2ps", r, None, r)
                c.v("loadps", 14, None, Mem(RSI, 64 * tiles + at))
                c.v("fmadd132", r, 14, Mem(RSI, at))
                c.v("storeps", r, None, Mem(R8, at))
        c.add(RSI, 128 * tiles)
        c.add(R8, 64 * tiles)
        c.sub(R10, 1)
        c.jump(f"group_{tiles}", "nz")
        c.ret()

    def matrix(self, inputs, count, tiles, groups, out):
        c = self.c
        if inputs is not None:
            c.lea(RDI, inputs)
        c.set(R9, 2 * count)
        c.set(R10, groups)
        c.lea(R8, out)
        c.call(f"kernel_{tiles}")

    def tanh(self, b, x):
        a = self.all
        x = b.op("minps", b.op("maxps", x, a(-9.0)), a(9.0))
        s = b.op("mulps", x, x)
        p, q = (b.fma(s, b.op("loadps", None, a(bits(k))), a(bits(n))) for k, n in ((0x3267D661, 0x37ADA246), (0x3552334D, 0x39ACB423)))
        for k, n in ((0x3B6568BF, 0x3CD421F6), (0x3E090FE6, 0x3EEF3293), (0x3F7FFFFF, 0x3F800000)):
            p, q = b.fma(s, p, a(bits(k))), b.fma(s, q, a(bits(n)))
        x = b.op("divps", b.op("mulps", x, p), q)
        return b.op("minps", b.op("maxps", x, a(-1.0)), a(1.0))

    def sigmoid(self, b, x):
        half = self.all(0.5)
        return b.op("addps", b.op("mulps", self.tanh(b, b.op("mulps", x, half)), half), half)

    def pack(self, b, to, two):
        two = [b.op("cvtps2dq", None, b.op("mulps", v, self.all(32767.0))) for v in two]
        b.store(to, b.op("permq", None, b.op("packssdw", *two), 0xD8))

    def gru(self, number, state):
        c, h, one = self.c, self.width, self.all(1.0)
        c.lea(RDI, state)
        c.lea(RDX, self.wx)  # rsi stays at the next weights
        c.set(RCX, h // 16)
        c.align(32)
        c.label(f"gru_{number}")
        b, two = self.block(), []
        for k in (0, 32):
            wx, rh = (lambda gate, base=base: Mem(RDX, base + 4 * h * gate + k) for base in (0, self.rh.disp - self.wx.disp))
            z = self.sigmoid(b, b.op("addps", b.load(wx(0)), rh(0)))
            r = self.sigmoid(b, b.op("addps", b.load(wx(1)), rh(1)))
            n = self.tanh(b, b.op("addps", b.op("mulps", r, rh(2)), wx(2)))
            old = b.op("mulps", b.op("cvtdq2ps", None, b.op("pmovsxwd", None, Mem(RDI, k // 2))), self.all(bits(0x38000100)))
            two.append(b.op("addps", b.op("mulps", old, z), b.op("mulps", b.op("subps", b.load(one), z), n)))
        self.pack(b, Mem(RDI, 0), two)
        b.done()
        c.add(RDI, 32)
        c.add(RDX, 64)
        c.sub(RCX, 1)
        c.jump(f"gru_{number}", "nz")

    def predict(self):
        c, h = self.c, self.width
        first, second = self.context + 2 * h, self.context + 4 * h
        c.note("the first layer")
        c.lea(RSI, self.weights)
        self.matrix(self.inputs, 80, self.near, h // 16 // self.near, self.wx)
        c.lea(RDI, self.hidden)
        c.lea(R8, self.wx)
        c.set(RCX, h // 16)
        c.align(32)
        c.label("squash")
        b = self.block()
        self.pack(b, Mem(RDI, 0), [self.tanh(b, b.load(Mem(R8, k))) for k in (0, 32)])
        b.done()
        c.add(RDI, 32)
        c.add(R8, 64)
        c.sub(RCX, 1)
        c.jump("squash", "nz")
        for number, (x, state) in enumerate(((self.hidden, first), (first, second)), 1):
            c.note(f"recurrent layer {number}")
            self.matrix(x, h, 6, h // 32, self.wx)
            self.matrix(state, h, 6, h // 32, self.rh)
            self.gru(number, state)
        c.note("the last layer. It still sees the first layer of the step before")
        self.matrix(self.context, 3 * h, 1, 1, self.y)
        b = self.block()
        for k in (0, 32):
            b.store(self.y + k, self.sigmoid(b, b.load(self.y + k)))
        for k in range(0, 2 * h, 32):
            b.store(self.context + k, b.load(self.hidden + k))
        b.done()

    # ------------------------------------------------------------------------------------------------------- the sound
    def convolve(self, b, taps):
        """Sixteen samples at rsi through a symmetric filter of 7 points, to rdi. Outputs 0-3 and 8-11 apart from 4-7 and 12-15."""
        ones, x = b.fixed(11), lambda k: Mem(RSI, 2 * k)
        middle = b.op("loadps", None, x(3))
        sums = []
        for side, kind in enumerate(("punpcklwd", "punpckhwd")):
            y = b.op("mulps", b.op("cvtdq2ps", None, b.shift("psrad", b.op(kind, middle, middle), 16)), taps[0][side])
            for k in (1, 2, 3):
                pair = b.op("pmaddwd", b.op(kind, b.load(x(3 - k)), x(3 + k)), ones)
                y = b.op("addps", y, b.op("mulps", b.op("cvtdq2ps", None, pair), taps[k][side]))
            sums.append(b.op("cvtps2dq", None, y))
        b.store(Mem(RDI, 0), b.op("packssdw", *sums))

    def sound(self):
        c, x = self.c, dict(wide=False)
        y, one = self.y, self.put([1.0])
        low, high = f32(0.12), f32(0.56)
        mask = f32(0.86 if self.width == 32 else 0.95)
        c.note("the gate")
        c.v("loadss", 0, None, y, **x)
        c.v("mulss", 0, 0, self.put([0.8]), **x)
        c.v("loadss", 1, None, y + 4, **x)
        c.v("mulss", 1, 1, self.put([0.2]), **x)
        c.v("addss", 0, 0, 1, **x)
        c.v("loadss", 1, None, self.hold, **x)
        c.v("mulss", 1, 1, self.put([0.76]), **x)
        c.v("maxss", 0, 0, 1, **x)
        c.v("storess", 0, None, self.hold, **x)
        c.v("subss", 0, 0, self.put([low]), **x)
        c.v("divss", 0, 0, self.put([f32(high - low)]), **x)
        c.v("xorps", 2, 2, 2, **x)
        c.v("maxss", 0, 0, 2, **x)
        c.v("minss", 0, 0, one, **x)
        c.v("addss", 1, 0, 0, **x)
        c.v("loadss", 3, None, self.put([3.0]), **x)
        c.v("subss", 3, 3, 1, **x)
        c.v("mulss", 0, 0, 0, **x)
        c.v("mulss", 0, 0, 3, **x)
        c.v("broadcastss", 0, None, 0)
        c.note("eight band gains become four taps")
        c.v("loadps", 1, None, y + 32)
        c.v("mulps", 3, 1, self.all(mask))
        c.v("mulps", 3, 3, 1)
        c.v("addps", 3, 3, self.all(f32(1.0 - mask)))
        c.v("mulps", 3, 3, 0)
        c.v("storeps", 3, None, y + 32)
        basis = self.t["micro_basis"][32:64]  # the row for 16 kHz
        for band in range(8):
            c.v("broadcastss", 1, None, y + 32 + 4 * band, **x)
            c.v("mulps", 1, 1, self.put(basis[4 * band : 4 * band + 4]), **x)
            c.v("addps", 2, 2, 1, **x)
        # xmm2 holds the taps. The first quarter glides to them from those of the last block.
        c.v("loadps", 11, None, self.all(1, "h"))
        # With 16 ms a decision is for the 256 samples before it and the 256 after. Those after come in later, see `some`.
        c.lea(RSI, Mem(R14, 2 * HOP)) if self.soon else c.mov(RSI, R14)
        c.mov(RDI, R13)
        c.set(RCX, 16 if self.soon else 32)
        c.test(R15)
        c.jump("steady", "nz")
        c.v("loadps", 3, None, self.last, **x)
        c.v("subps", 4, 2, 3, **x)
        c.v("mulps", 4, 4, self.put([1 / 128] * 4), **x)
        c.v("loadps", 14, None, self.put([0.0, 1.0, 2.0, 3.0, 8.0, 9.0, 10.0, 11.0]))
        c.v("loadps", 15, None, self.put([4.0, 5.0, 6.0, 7.0, 12.0, 13.0, 14.0, 15.0]))
        for k in range(4):
            for source, to in ((3, self.start), (4, self.change)):
                c.v("permilps", 5, None, source, 0x55 * k, **x)
                c.v("broadcastss", 5, None, 5)
                c.v("storeps", 5, None, to + 32 * k)
        c.v("storeps", 2, None, self.last, **x)
        c.set(RCX, 8)
        c.align(32)
        c.label("glide")
        b = self.block()
        sides = b.fixed(14), b.fixed(15)
        taps = [[b.op("addps", b.op("mulps", side, self.change + 32 * k), self.start + 32 * k) for side in sides] for k in range(4)]
        self.convolve(b, taps)
        b.done()
        c.v("addps", 14, 14, self.all(16.0))
        c.v("addps", 15, 15, self.all(16.0))
        c.add(RSI, 32)
        c.add(RDI, 32)
        c.sub(RCX, 1)
        c.jump("glide", "nz")
        c.v("loadps", 2, None, self.last, **x)
        c.set(RCX, 8 if self.soon else 24)
        c.label("steady")
        c.v("storeps", 2, None, self.last, **x)
        c.v("ptest", 2, None, 2, **x)
        c.jump("silent", "z")
        for k in range(4):
            c.v("permilps", 12 + k, None, 2, 0x55 * k, **x)
            c.v("broadcastss", 12 + k, None, 12 + k)
        c.align(32)
        c.label("filter")
        b = self.block()
        taps = [[b.fixed(12 + k)] * 2 for k in range(4)]
        self.convolve(b, taps)
        b.done()
        c.add(RSI, 32)
        c.add(RDI, 32)
        c.sub(RCX, 1)
        c.jump("filter", "nz")
        c.ret()
        c.label("silent")
        c.v("xorps", 0, 0, 0, **x)
        c.label("zeros")
        c.v("storeps", 0, None, Mem(RDI, 0))
        c.add(RDI, 32)
        c.sub(RCX, 1)
        c.jump("zeros", "nz")
        c.ret()

    # ----------------------------------------------------------------------------------------------------- the program
    def system(self, number):
        self.c.set(RAX, number)
        self.c.raw([0x0F, 0x05], "syscall")

    def main(self):
        c = self.c
        c.note("Is the processor new enough? FMA, AVX, AVX2, and a system that keeps the long registers")
        cpuid, wants = [0x0F, 0xA2], 1 << 12 | 1 << 27 | 1 << 28
        c.set(RAX, 1)
        c.raw(cpuid, "cpuid")
        c.raw(b"\x81\xe1" + struct.pack("<I", wants), f"and ecx, {wants:#x}")
        c.raw(b"\x81\xf9" + struct.pack("<I", wants), f"cmp ecx, {wants:#x}")
        c.jump("too_old", "ne")
        c.set(RCX, 0)
        c.raw([0x0F, 0x01, 0xD0], "xgetbv")
        c.raw([0xF7, 0xD0], "not eax")
        c.raw([0xA8, 0x06], "test al, 6")
        c.jump("too_old", "nz")
        c.set(RAX, 7)
        c.set(RCX, 0)
        c.raw(cpuid, "cpuid")
        c.raw([0xF6, 0xC3, 0x20], "test bl, 0x20")
        c.jump("too_old", "z")
        c.set(RBX, self.pool_at + 128)
        c.set(RBP, STATE_AT + 128)
        c.v("loadps", 0, None, self.all(-10.0))
        c.v("storeps", 0, None, self.peak)
        c.v("storeps", 0, None, self.highest)
        c.set(R12, 0)  # bytes that wait for a whole block
        c.set(R15, 1)  # no block has gone through yet

        c.label("listen")
        c.set(RDI, 0)
        c.lea(RSI, Mem(RBP, self.sound_in.disp + CARRY, R12))
        c.set(RDX, READ)
        self.system(0)
        c.cmp(RAX, -4)  # interrupted
        c.jump("listen", "e")
        c.test(RAX)
        c.jump("fail", "s")
        c.jump("end", "z")
        c.addr(R12, RAX)
        c.lea(R14, self.sound_in)
        c.lea(R13, self.sound_out)
        c.jump("enough")
        c.label("blocks")
        c.call("block")
        c.sub(R12, 2 * HOP)
        c.label("enough")
        if self.soon:
            c.call("some")
        c.cmp(R12, 2 * HOP)
        c.jump("blocks", "ae")
        c.call("write")
        c.lea(RCX, Mem(R12, CARRY))
        c.call("keep")
        c.jump("listen")

        c.label("end")
        c.note("the rest, followed by silence")
        c.raw([0x49, 0x83, 0xE4, 0xFE], "and r12, -2")
        c.mov(RDX, R12)
        if self.soon:
            c.mov(RAX, self.given)
            c.subr(RDX, RAX)
            c.subr(RDX, RAX)
        else:
            c.lea(RAX, Mem(R12, HOP))
            c.test(R15)
            c.cmov(4, RDX, RAX, "e")
        c.mov(self.left, RDX)
        c.label("more")
        c.raw(c._rex(1, 0, RBP) + b"\x83" + c._rm(7, self.left) + b"\0", f"cmp {self.left}, 0")
        c.jump("done", "e")
        c.lea(RDI, Mem(RBP, self.sound_in.disp + CARRY, R12))
        c.set(RCX, 2 * HOP)
        c.subr(RCX, R12)
        c.set(RAX, 0)
        c.raw([0xF3, 0xAA], "rep stosb")
        c.lea(R14, self.sound_in)
        c.lea(R13, self.sound_out)
        if self.soon:
            c.set(R12, 2 * HOP)
            c.call("some")
        c.call("block")
        c.set(R12, 0)
        c.lea(RAX, self.sound_out)
        c.addr(RAX, R12)
        c.mov(RDX, self.left)
        c.addr(RAX, RDX)
        c.cmpr(R13, RAX)
        c.cmov(7, R13, RAX, "a")  # no more than what is owed
        c.lea(RAX, self.sound_out)
        c.addr(RDX, RAX)
        c.subr(RDX, R13)
        c.mov(self.left, RDX)
        c.call("write")
        c.set(RCX, CARRY)
        c.call("keep")
        c.jump("more")

        c.label("done")
        c.set(RDI, 0)
        self.system(231)
        c.label("fail")
        c.set(RDI, 1)
        self.system(231)
        c.label("too_old")
        text = b"micro: this processor is too old: Micro needs AVX2 and FMA\n"
        self.pool += text
        c.set(RSI, self.pool_at + len(self.pool) - len(text))
        c.set(RDX, len(text))
        c.set(RDI, 2)
        self.system(1)
        c.jump("fail")

        c.label("keep")
        c.note("rcx bytes at r14 move to the front")
        c.mov(RSI, R14)
        c.lea(RDI, self.sound_in)
        c.raw([0xF3, 0xA4], "rep movsb")
        c.ret()
        c.label("write")
        c.note("everything up to r13, in one piece if the reader takes it")
        c.lea(RSI, self.sound_out)
        c.label("rest")
        c.mov(RDX, R13)
        c.subr(RDX, RSI)
        c.jump("written", "z")
        c.set(RDI, 1)
        self.system(1)
        c.cmp(RAX, -4)
        c.jump("rest", "e")
        c.test(RAX)
        c.jump("fail", "s")
        c.addr(RSI, RAX)
        c.jump("rest")
        c.label("written")
        c.ret()

        if self.soon:
            c.align(32)
            c.label("some")
            c.note("up to 256 samples after the newest decision, as soon as the 3 behind each are here. Before the first decision they are silence")
            c.mov(RAX, R12)
            c.shift(RAX, True, 1)
            c.sub(RAX, SIDE)
            c.set(RDX, HOP // 2)
            c.cmpr(RAX, RDX)
            c.cmov(15, RAX, RDX, "g")
            c.mov(RDX, self.given)
            c.mov(RCX, RAX)
            c.subr(RCX, RDX)
            c.jump("nothing", "le")
            c.mov(self.given, RAX)
            c.lea(RSI, Mem(R14, HOP, RDX))
            c.addr(RSI, RDX)
            c.mov(RDI, R13)
            c.addr(R13, RCX)
            c.addr(R13, RCX)
            c.add(RCX, 15)
            c.shift(RCX, True, 4)
            c.v("loadps", 11, None, self.all(1, "h"))
            c.v("loadps", 2, None, self.last, wide=False)
            c.jump("steady")
            c.label("nothing")
            c.ret()

        c.align(32)
        c.label("block")
        c.note("one block of 32 ms at r14, to r13. Both move on. " + ("The last 3 samples wait for those behind them" if self.soon else "The first block's first half lies before the call, so it is given to nobody"))
        self.spectrum()
        self.features()
        self.predict()
        if self.soon:
            c.call("sound")
            c.add(R13, 2 * (HOP // 2 - SIDE))
            c.set(RAX, SIDE)
            c.neg(RAX)
            c.mov(self.given, RAX)
        else:
            c.mov(RAX, R15)
            c.shift(RAX, False, 9)
            c.subr(R13, RAX)
            c.call("sound")
            c.add(R13, 2 * HOP)
        c.add(R14, 2 * HOP)
        c.set(R15, 0)
        c.ret()
        c.align(32)
        c.label("sound")
        self.sound()
        for tiles in sorted({6, self.near, 1}):
            self.kernel(tiles)

    def rooms(self):
        self.at = 0
        for name, size in (
            ("last", 32), ("hold", 32), ("left", 32), ("shift", 32), ("average", 64), ("peak", 32), ("highest", 32), ("y", 64), ("bands", 128),
            ("inputs", 160), ("power", 512), ("hidden", 256), ("context", 768), ("start", 128), ("change", 128), ("wx", 1536), ("rh", 1536), ("spill", 80 * 32),
        ):  # fmt: skip
            self.room(name, size)
        if self.soon:
            self.room("given", 32)  # the next sample to give, counted from the start of the block that is coming in
        self.room("sound_in", CARRY + 2 * HOP + READ + 64)
        self.room("before_out", HOP)
        self.room("sound_out", 2 * HOP + READ + 2 * HOP)

    def build(self):
        self.near = {32: 2, 64: 4, 128: 4}[self.width]
        self.rooms()
        matrices = network(self.width, self.file)
        weights = stream(matrices[0], [self.near] * (self.width // 16 // self.near), self.narrow)
        for m in matrices[1:5]:
            weights += stream(m, [6] * (self.width // 32), self.narrow)
        weights += stream(matrices[5], [1], self.narrow)
        # Twice: the first time only to learn how long the code and the tables are.
        size = table = 1 << 14
        for _ in range(3):
            self.c, self.pool, self.known = Code(self.c.base), bytearray(), {}
            self.pool_at = -(-(self.c.base + size) // 64) * 64
            weights_at = -(-(self.pool_at + table) // 64) * 64
            self.weights = Mem(RBX, weights_at - self.pool_at - 128)
            self.main()
            code = self.c.finish()
            done = (size, table) == (len(code), len(self.pool))
            size, table = len(code), len(self.pool)
        assert done
        head = 64 + 3 * 56
        body = code + bytes(self.pool_at - self.c.base - size) + self.pool + bytes(weights_at - self.pool_at - table) + weights
        total = head + len(body)
        elf = struct.pack("<16sHHIQQQIHHHHHH", b"\x7fELF\x02\x01\x01", 2, 62, 1, self.c.base, 64, 0, 0, 64, 56, 3, 0, 0, 0)
        elf += struct.pack("<IIQQQQQQ", 1, 5, 0, CODE_AT, CODE_AT, total, total, 0x1000)  # everything here: read and run
        elf += struct.pack("<IIQQQQQQ", 1, 6, 0, STATE_AT, STATE_AT, 0, self.at, 0x1000)  # the call's memory: starts as zeros
        elf += struct.pack("<IIQQQQQQ", 0x6474E551, 6, 0, 0, 0, 0, 0, 16)  # the stack holds no code
        listing = [f"{self.c.base + at:x}  {code[at : at + n].hex(' '):32}  {text}" if n else f"\n{text}" for at, n, text in self.c.lines]
        return elf + body, "\n".join(listing), (size, table, len(weights))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    delay, whats = 48, []
    for what in sys.argv[1:]:
        if what.startswith("delay="):
            delay = int(what[6:])
        else:
            whats.append(what)
    for what in whats or ["32", "64", "128"]:
        if what.isdigit():
            program, path = Program(int(what), None, delay), OUT / f"micro-{what}"
        else:
            width = next(w for w in (32, 64, 128) if 24 * w * w + 360 * w + 128 == Path(what).stat().st_size)
            program, path = Program(width, what, delay), OUT / Path(what).stem
        if delay != 48:
            path = path.with_name(f"{path.name}-{delay}ms")
        data, listing, (code, table, weights) = program.build()
        path.write_bytes(data)
        path.chmod(0o755)
        path.with_suffix(".txt").write_text(listing + "\n")
        print(f"{path.relative_to(ROOT)}: {len(data)} bytes, of which {code} code, {table} tables, {weights} network")
