"""x86-64 instructions as bytes. No assembler: every encoding is spelled out here, from Intel's manual, volume 2.

`Code` collects bytes, labels and a listing. `Block` takes vector operations in the order they are thought of and puts them into the
16 registers, spilling what is needed latest.
"""

import struct

RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8, R9, R10, R11, R12, R13, R14, R15 = range(16)
GP = "rax rcx rdx rbx rsp rbp rsi rdi r8 r9 r10 r11 r12 r13 r14 r15".split()
GP32 = "eax ecx edx ebx esp ebp esi edi r8d r9d r10d r11d r12d r13d r14d r15d".split()


class Mem:
    """[base + index + disp]"""

    def __init__(self, base, disp=0, index=None):
        self.base, self.disp, self.index = base, disp, index

    def __add__(self, more):
        return Mem(self.base, self.disp + more, self.index)

    def __str__(self):
        return f"[{GP[self.base]}{'+' + GP[self.index] if self.index is not None else ''}{self.disp:+#x}]"


# name: (prefix 0/66/F3/F2 as 0..3, opcode map, opcode, W)
VEX = {
    "addps": (0, 1, 0x58, 0), "mulps": (0, 1, 0x59, 0), "subps": (0, 1, 0x5C, 0), "minps": (0, 1, 0x5D, 0), "divps": (0, 1, 0x5E, 0),
    "maxps": (0, 1, 0x5F, 0), "xorps": (0, 1, 0x57, 0), "unpcklps": (0, 1, 0x14, 0), "unpckhps": (0, 1, 0x15, 0), "shufps": (0, 1, 0xC6, 0),
    "cvtdq2ps": (0, 1, 0x5B, 0), "cvtps2dq": (1, 1, 0x5B, 0), "loadps": (0, 1, 0x10, 0), "storeps": (0, 1, 0x11, 0), "moveps": (0, 1, 0x28, 0),
    "packssdw": (1, 1, 0x6B, 0), "paddd": (1, 1, 0xFE, 0), "psubd": (1, 1, 0xFA, 0), "pmaddwd": (1, 1, 0xF5, 0), "pshufd": (1, 1, 0x70, 0),
    "punpcklwd": (1, 1, 0x61, 0), "punpckhwd": (1, 1, 0x69, 0), "pslld": (1, 1, 0x72, 0), "psraw": (1, 1, 0x71, 0), "pmovsxwd": (1, 2, 0x23, 0),
    "pbroadcastd": (1, 2, 0x58, 0), "broadcastss": (1, 2, 0x18, 0), "permd": (1, 2, 0x36, 0), "ptest": (1, 2, 0x17, 0),
    "perm2f128": (1, 3, 0x06, 0), "extracti128": (1, 3, 0x39, 0), "permq": (1, 3, 0x00, 1), "permilps": (1, 3, 0x04, 0),
    "addss": (2, 1, 0x58, 0), "mulss": (2, 1, 0x59, 0), "subss": (2, 1, 0x5C, 0), "minss": (2, 1, 0x5D, 0), "maxss": (2, 1, 0x5F, 0),
    "unpcklpd": (1, 1, 0x14, 0), "unpckhpd": (1, 1, 0x15, 0), "haddps": (3, 1, 0x7C, 0), "divss": (2, 1, 0x5E, 0), "psrad": (1, 1, 0x72, 0),
    "insertf128": (1, 3, 0x18, 0), "permpd": (1, 3, 0x01, 1), "loadss": (2, 1, 0x10, 0), "storess": (2, 1, 0x11, 0), "zeroupper": (0, 1, 0x77, 0),
}  # fmt: skip
for _form, _base in (("132", 0x98), ("213", 0xA8), ("231", 0xB8)):
    for _name, _more in (("fmadd", 0), ("fmsub", 2), ("fnmadd", 4), ("fnmsub", 6)):
        VEX[_name + _form] = (1, 2, _base + _more, 0)


class Code:
    def __init__(self, base):
        self.base, self.bytes, self.labels, self.holes, self.lines = base, bytearray(), {}, [], []

    def emit(self, data, text):
        self.lines.append((len(self.bytes), len(data), text))
        self.bytes += bytes(data)

    def note(self, text):
        self.lines.append((len(self.bytes), 0, text))

    def label(self, name):
        assert name not in self.labels, name
        self.labels[name] = len(self.bytes)
        self.note(name + ":")

    # ------------------------------------------------------------ ordinary instructions
    def _rm(self, reg, rm):
        """ModRM, SIB and displacement. `reg` and `rm` are taken modulo 8; the high bits go into REX or VEX."""
        if not isinstance(rm, Mem):
            return bytes([0xC0 | (reg & 7) << 3 | rm & 7])
        small = -128 <= rm.disp <= 127
        mod = 0 if rm.disp == 0 and rm.base & 7 != 5 else 1 if small else 2
        tail = b"" if mod == 0 else struct.pack("<b" if mod == 1 else "<i", rm.disp)
        if rm.index is None and rm.base & 7 != 4:
            return bytes([mod << 6 | (reg & 7) << 3 | rm.base & 7]) + tail
        index = 4 if rm.index is None else rm.index
        assert rm.index != 4
        return bytes([mod << 6 | (reg & 7) << 3 | 4, (index & 7) << 3 | rm.base & 7]) + tail

    def _rex(self, w, reg, rm):
        base, index = (rm.base, rm.index or 0) if isinstance(rm, Mem) else (rm, 0)
        value = 0x40 | w << 3 | (reg >> 3) << 2 | (index >> 3) << 1 | base >> 3
        return b"" if value == 0x40 else bytes([value])

    def op(self, opcode, reg, rm, text, w=1, tail=b""):
        self.emit(self._rex(w, reg, rm) + bytes(opcode) + self._rm(reg, rm) + tail, text)

    def mov(self, a, b):
        if isinstance(b, Mem):
            self.op([0x8B], a, b, f"mov {GP[a]}, {b}")
        elif isinstance(a, Mem):
            self.op([0x89], b, a, f"mov {a}, {GP[b]}")
        else:
            self.op([0x89], b, a, f"mov {GP[a]}, {GP[b]}")

    def set(self, a, value):
        """A number below 2^32, with the shortest encoding."""
        if value == 0:
            self.op([0x31], a, a, f"xor {GP32[a]}, {GP32[a]}", w=0)
        else:
            self.emit(self._rex(0, 0, a) + bytes([0xB8 | a & 7]) + struct.pack("<I", value), f"mov {GP32[a]}, {value:#x}")

    def _group(self, digit, name, a, value):
        small = -128 <= value <= 127
        self.op([0x83 if small else 0x81], digit, a, f"{name} {a if isinstance(a, Mem) else GP[a]}, {value:#x}", tail=struct.pack("<b" if small else "<i", value))

    def add(self, a, value):
        self._group(0, "add", a, value)

    def addr(self, a, b):
        self.op([0x01], b, a, f"add {GP[a]}, {GP[b]}")

    def subr(self, a, b):
        self.op([0x29], b, a, f"sub {GP[a]}, {GP[b]}")

    def sub(self, a, value):
        self._group(5, "sub", a, value)

    def cmp(self, a, value):
        self._group(7, "cmp", a, value)

    def cmpr(self, a, b):
        self.op([0x39], b, a, f"cmp {GP[a]}, {GP[b]}")

    def test(self, a):
        self.op([0x85], a, a, f"test {GP[a]}, {GP[a]}")

    def neg(self, a):
        self.op([0xF7], 3, a, f"neg {GP[a]}")

    def shift(self, a, right, by):
        self.op([0xC1], 5 if right else 4, a, f"{'shr' if right else 'shl'} {GP[a]}, {by}", tail=bytes([by]))

    def lea(self, a, m):
        self.op([0x8D], a, m, f"lea {GP[a]}, {m}")

    def cmov(self, cc, a, b, name):
        self.op([0x0F, 0x40 | cc], a, b, f"cmov{name} {GP[a]}, {GP[b]}")

    def raw(self, data, text):
        self.emit(data, text)

    CC = dict(b=2, ae=3, e=4, z=4, ne=5, nz=5, be=6, a=7, s=8, ns=9, l=12, ge=13, le=14, g=15)

    def jump(self, name, cc=None):
        """Near form always, patched at the end; backward jumps within reach use the two-byte form."""
        text = f"{'jmp' if cc is None else 'j' + cc} {name}"
        if name in self.labels and self.labels[name] - len(self.bytes) - 2 >= -128:
            self.emit([0xEB if cc is None else 0x70 | self.CC[cc], (self.labels[name] - len(self.bytes) - 2) & 255], text)
            return
        self.emit([0xE9] if cc is None else [0x0F, 0x80 | self.CC[cc]], text)
        self._hole(name)

    def call(self, name):
        self.emit([0xE8], f"call {name}")
        self._hole(name)

    def _hole(self, name):
        self.holes.append((len(self.bytes), name))
        self.bytes += bytes(4)
        at, size, text = self.lines[-1]
        self.lines[-1] = (at, size + 4, text)

    def ret(self):
        self.emit([0xC3], "ret")

    def align(self, n):
        """Padding with Intel's long no-ops, so loops start on a fetch boundary."""
        nops = [b"\x90", b"\x66\x90", b"\x0f\x1f\x00", b"\x0f\x1f\x40\x00", b"\x0f\x1f\x44\x00\x00", b"\x66\x0f\x1f\x44\x00\x00", b"\x0f\x1f\x80\0\0\0\0", b"\x0f\x1f\x84\0\0\0\0\0"]
        while pad := -(self.base + len(self.bytes)) % n:
            self.emit(nops[min(pad, 8) - 1], "no-op")

    # ------------------------------------------------------------ vector instructions
    def v(self, name, reg, a, rm, imm=None, wide=True):
        """name reg, a, rm: `a` is the middle operand (None if there is none), `rm` a register number or Mem."""
        pp, table, opcode, w = VEX[name]
        base, index = (rm.base, rm.index or 0) if isinstance(rm, Mem) else (rm, 0)
        r, x, b = reg >> 3, index >> 3, base >> 3
        last = (15 - (a or 0)) << 3 | wide << 2 | pp
        if table == 1 and not (w or x or b):
            head = [0xC5, (1 - r) << 7 | last]
        else:
            head = [0xC4, (1 - r) << 7 | (1 - x) << 6 | (1 - b) << 5 | table, w << 7 | last]
        unit = "y" if wide else "x"
        text = f"v{name} " + ", ".join([f"{unit}{reg}"] + ([f"{unit}{a}"] if a is not None else []) + [str(rm) if isinstance(rm, Mem) else f"{unit}{rm}"] + ([hex(imm)] if imm is not None else []))
        if "store" in name or name == "extracti128":
            text = f"v{name} {rm if isinstance(rm, Mem) else 'x' + str(rm)}, {unit}{reg}" + (f", {imm:#x}" if imm is not None else "")
        self.emit(bytes(head) + bytes([opcode]) + self._rm(reg, rm) + (b"" if imm is None else bytes([imm])), text)

    def vshift(self, name, dst, src, by, wide=True):
        """Shift by a constant: the ModRM register field holds the kind, the middle operand is the result."""
        self.v(name, {"pslld": 6, "psraw": 4, "psrad": 4}[name], dst, src, by, wide)
        self.lines[-1] = (*self.lines[-1][:2], f"v{name} {'y' if wide else 'x'}{dst}, {'y' if wide else 'x'}{src}, {by:#x}")

    def zeroupper(self):
        self.emit([0xC5, 0xF8, 0x77], "vzeroupper")

    def finish(self):
        for at, name in self.holes:
            struct.pack_into("<i", self.bytes, at, self.labels[name] - at - 4)
        return bytes(self.bytes)


class Value:
    """A vector somewhere: in a register, in memory, or both."""

    def __init__(self, home=None):
        self.home, self.reg, self.uses, self.fixed = home, None, [], False


class Block:
    """A stretch without jumps. Signs are kept beside the values, and zero is None, so nothing is computed that is known."""

    def __init__(self, code, spill, slots):
        self.code, self.spill, self.slots, self.list = code, spill, slots, []

    # What can be said
    def load(self, mem):
        return Value(mem)

    def fixed(self, reg):
        v = Value()
        v.reg, v.fixed = reg, True
        return v

    def op(self, name, a, b, imm=None):
        d = Value()
        self.list.append(("op", name, d, a, b, imm))
        return d

    def fma(self, a, b, c, minus=False, negate=False):
        """±(a·b) ± c"""
        d = Value()
        self.list.append(("fma", ("fnm" if negate else "fm") + ("sub" if minus else "add"), d, a, b, c))
        return d

    def shift(self, name, a, by):
        d = Value()
        self.list.append(("shift", name, d, a, None, by))
        return d

    def store(self, mem, a, wide=True):
        self.list.append(("store", mem, None, a, None, wide))

    # Putting it into registers
    def done(self):
        live, keep = set(), []
        for item in reversed(self.list):
            if item[0] == "store" or item[2] in live:
                keep.append(item)
                live.update(v for v in item[3:6] if isinstance(v, Value))
        self.list = keep[::-1]
        for i, item in enumerate(self.list):
            for v in item[3:6]:
                if isinstance(v, Value):
                    v.uses.append(i)
        taken = {v.reg for item in self.list for v in item[3:6] if isinstance(v, Value) and v.fixed}
        self.free, self.inside, self.unused = [r for r in range(16) if r not in taken], [], list(range(self.slots))
        self.now = 0
        for self.now, item in enumerate(self.list):
            self._one(*item)
        self.spilled = self.slots - min(map(len, [self.unused]))

    def _give(self, v):
        """A register for v, taken from the value needed latest if none is free."""
        if not self.free:
            out = max((q for q in self.inside if q not in self.pinned), key=lambda q: q.uses[0] if q.uses else 1 << 30)
            if out.home is None:
                out.home = self.spill + 32 * self.unused.pop(0)
                self.code.v("storeps", out.reg, None, out.home)
            self.inside.remove(out)
            self.free.append(out.reg)
            out.reg = None
        self.free.sort()
        v.reg = self.free.pop(0)
        self.inside.append(v)

    def _need(self, v):
        if v.reg is None:
            self._give(v)
            self.code.v("loadps", v.reg, None, v.home)
        return v.reg

    def _spent(self, *values):
        """Count this use. Values nobody needs any more give up their place."""
        for v in {id(q): q for q in values if isinstance(q, Value)}.values():
            while v.uses and v.uses[0] <= self.now:
                v.uses.pop(0)
            if not v.uses and not v.fixed:
                if v.reg is not None:
                    self.inside.remove(v)
                    self.free.append(v.reg)
                if v.home is not None and v.home.base == self.spill.base and self.spill.disp <= v.home.disp < self.spill.disp + 32 * self.slots:
                    self.unused.insert(0, (v.home.disp - self.spill.disp) // 32)

    def _ends(self, v):
        return isinstance(v, Value) and v.reg is not None and not v.fixed and v.uses and v.uses[-1] <= self.now

    def _one(self, kind, name, d, a, b, c):
        self.pinned = [v for v in (a, b, c) if isinstance(v, Value)]
        if kind == "store":
            self.code.v("storeps", self._need(a), None, name, wide=c)
            self._spent(a)
        elif kind == "shift":
            r = self._need(a)
            self._spent(a)
            self._give(d)
            self.code.vshift(name, d.reg, r, c)
        elif kind == "op":
            if name in ("addps", "mulps", "paddd") and (isinstance(a, Mem) or a.reg is None) and isinstance(b, Value) and b.reg is not None:
                a, b = b, a
            if isinstance(a, Mem):
                a = Value(a)
                a.uses = [self.now]
                self.pinned.append(a)
            left = None if a is None else self._need(a)
            right = b if isinstance(b, Mem) else b.home if b.reg is None else b.reg
            self._spent(a, b)
            self.pinned = []
            self._give(d)
            self.code.v(name.removesuffix(":x"), d.reg, left, right, c, wide=not name.endswith(":x"))
        else:
            if isinstance(a, Mem):
                a, b = b, a
            if isinstance(a, Mem):
                a = Value(a)
                a.uses = [self.now]
                self.pinned.append(a)
            far = [v for v in (a, b, c) if isinstance(v, Mem) or v.reg is None]
            # One operand may stay in memory. The others get registers.
            stay = next((v for v in (c, b) if any(v is f for f in far)), None)
            for v in (a, b, c):
                if v is not stay and isinstance(v, Mem):
                    raise AssertionError("two operands in memory")
                if v is not stay:
                    self._need(v)
            place = lambda v: v if isinstance(v, Mem) else v.home if v.reg is None else v.reg
            ra, rb, rc = place(a), place(b), place(c)
            ends = [self._ends(v) for v in (a, b, c)]
            twice = a is b
            self._spent(a, b, c)
            self.pinned = []
            if ends[2] and not twice or ends[2] and stay is not c and twice:
                self._take(d, rc)
                self.code.v(name + "231", rc, ra, rb)
            elif ends[0] and not twice:
                self._take(d, ra)
                self.code.v(*((name + "213", ra, rb, rc) if stay is not b else (name + "132", ra, rc, rb)))
            elif ends[1] and not twice and stay is not b:
                self._take(d, rb)
                self.code.v(name + "213", rb, ra, rc)
            else:
                self.pinned = [v for v in (a, b, c) if isinstance(v, Value) and v.uses]
                # A fresh register that is none of the three, then a copy.
                busy = [r for r in (ra, rb, rc) if not isinstance(r, Mem)]
                held = [r for r in self.free if r in busy]
                self.free = [r for r in self.free if r not in busy]
                self._give(d)
                self.free += held
                self.code.v("moveps", d.reg, None, ra)
                self.code.v(*((name + "213", d.reg, rb, rc) if stay is not b else (name + "132", d.reg, rc, rb)))

    def _take(self, d, reg):
        self.free.remove(reg)
        d.reg = reg
        self.inside.append(d)
