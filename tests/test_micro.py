"""Tests for the assembly, through the library and through the program: make test. Needs only Python's standard library.

MICRO_BUILD names the folder of the build to test, if it is not build/.
"""

import array
import ctypes as C
import hashlib
import math
import os
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import threading
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
RATES = [8000, 16000, 24000, 32000, 44100, 48000]
WIDTHS = [32, 64, 128]
DELAYS = [48, 33, 32, 16, 1]
BUILD = (ROOT / os.environ.get("MICRO_BUILD", "build")).resolve()
LIB = C.CDLL(str(BUILD / "micro-test.so"))
PROGRAM = str(BUILD / ("micro.exe" if os.name == "nt" else "micro"))
EMIT = C.CFUNCTYPE(None, C.c_void_p, C.c_void_p, C.c_size_t)


class Settings(C.Structure):
    _fields_ = [(n, C.c_float) for n in ("audible", "share", "low", "high", "release", "mask")]


def declare(name, result, *arguments):
    f = getattr(LIB, name)
    f.restype, f.argtypes = result, arguments
    return f


P, N = C.c_void_p, C.c_size_t
load = declare("micro_network_load", C.c_int, P, C.c_char_p, N)
width_of = declare("micro_network_width", C.c_int, P)
free_network = declare("micro_network_free", None, P)
settings_for = declare("micro_settings", None, C.POINTER(Settings), C.c_int)
new = declare("micro_new", C.c_int, P, P, C.c_uint32, P)
free = declare("micro_free", None, P)
process = declare("micro_process", None, P, P, N, EMIT, P)
finish = declare("micro_finish", None, P, EMIT, P)
pending = declare("micro_pending", N, P)
delay = declare("micro_delay_samples", N, P)
set_delay = declare("micro_set_delay", C.c_int, P, C.c_int)
error = declare("micro_error", C.c_char_p, C.c_int)
power = declare("micro_power", None, P, N, P)
tanh = declare("micro_tanh", None, P, N)
sigmoid = declare("micro_sigmoid", None, P, N)


def weights(width):
    return (ROOT / f"weights/micro-{width}.nfw").read_bytes()


def network(data):
    out = P()
    return load(C.byref(out), data, len(data)), out


NETWORKS = {w: network(weights(w))[1] for w in WIDTHS}


def pcm(name):
    return array.array("h", (ROOT / f"tests/data/{name}.pcm").read_bytes())


class Filter:
    def __init__(self, width, rate, ms=None):
        self.it, self.out = P(), bytearray()
        assert new(C.byref(self.it), NETWORKS[width], rate, None) == 0
        assert ms is None or set_delay(self.it, ms) == 0
        self.emit = EMIT(lambda _, x, n: self.out.extend(C.string_at(x, 2 * n)))

    def __del__(self):
        free(self.it)

    def process(self, samples):
        data = array.array("h", samples)
        process(self.it, data.buffer_info()[0], len(data), self.emit, None)

    def run(self, samples, packet):
        self.out.clear()
        for i in range(0, len(samples), packet):
            self.process(samples[i : i + packet])
            fed = min(i + packet, len(samples))
            assert fed == len(self.out) // 2 + pending(self.it)
            assert pending(self.it) < delay(self.it)
        finish(self.it, self.emit, None)
        assert len(self.out) == 2 * len(samples)
        return bytes(self.out)


def signal(n):
    return array.array("h", (int(12000 * math.cos(0.08 * i) + 6500 * math.sin(0.154 * i)) for i in range(n)))


def table(name):
    """The numbers of one table in src/tables.s."""
    text = (ROOT / "src/tables.s").read_text(encoding="utf-8").split(f"\nTABLE micro_{name}\n")[1].split("TABLE")[0]
    numbers = [int(x, 16) for line in text.splitlines() for x in re.findall(r"0x[0-9a-f]{8}", line.split("//")[0])]
    return struct.unpack(f"<{len(numbers)}f", struct.pack(f"<{len(numbers)}I", *numbers))


class Test(unittest.TestCase):
    def test_four_bit_downloads(self):
        """Each compact file expands to the scored weights and reproduces the reference call."""
        fixture = ROOT / "tests/data"
        call = (fixture / "call.pcm").read_bytes()
        expected = {name: digest for digest, name in
                    (line.split() for line in (fixture / "int4.sha256").read_text().splitlines())}
        names = {f"micro-{w}-int4{suffix}" for w in WIDTHS for suffix in ("", "-tuned")}
        self.assertEqual(set(expected), names)
        self.assertEqual({p.stem for p in (ROOT / "weights").glob("*.mlb")}, names)
        with tempfile.TemporaryDirectory() as tmp:
            for name in sorted(names):
                with self.subTest(name=name):
                    compact = ROOT / "weights" / (name + ".mlb")
                    native = pathlib.Path(tmp) / (name + ".nfw")
                    subprocess.run([sys.executable, ROOT / "scripts/unpack-int4.py", compact, native], check=True)
                    self.assertTrue(native.read_bytes() == compact.with_suffix(".nfw").read_bytes())
                    out = subprocess.run([PROGRAM, native], input=call, stdout=subprocess.PIPE, check=True).stdout
                    self.assertEqual(len(out), len(call))
                    self.assertEqual(hashlib.sha256(out).hexdigest(), expected[name])

    def test_unpacker_rejects_bad_files_and_preserves_existing_outputs(self):
        compact = ROOT / "weights/micro-32-int4.mlb"
        data = compact.read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            source, out = (pathlib.Path(tmp) / name for name in ("input.mlb", "output.nfw"))
            command = [sys.executable, ROOT / "scripts/unpack-int4.py", source, out]
            for damaged in (data[:4], b"bad!" + data[4:], data[:-1], data + b"\0"):
                source.write_bytes(damaged)
                self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
                self.assertFalse(out.exists())
            source.write_bytes(data)
            out.write_bytes(b"keep")
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            self.assertEqual(out.read_bytes(), b"keep")

    def test_output_matches_the_scored_filters(self):
        """The published scores belong to exact outputs."""
        call = pcm("call")
        for width, ms, name in [(32, 48, "micro-32"), (64, 48, "micro-64"), (128, 48, "micro-128"), (128, 16, "micro-128-16ms")]:
            f = Filter(width, 16000, ms)
            out = array.array("h", f.run(call, 1600))
            want = pcm(name)
            worst = max(abs(a - b) for a, b in zip(out, want))
            moved = sum(a != b for a, b in zip(out, want))
            print(f"{name}: largest difference {worst}, {moved} of {len(want)} samples differ")
            # Processors round differently. The scores were made on another one, with up to one step between them.
            self.assertTrue(worst <= 1 and moved * 1000 <= len(want))

    def test_packet_size_never_changes_the_sound(self):
        for width, ms in [(32, 48), (64, 48)] + [(128, ms) for ms in DELAYS]:
            for rate in RATES:
                f, samples = Filter(width, rate, ms), signal(rate + 1)
                whole = f.run(samples, len(samples))
                for packet in (rate // 50, rate // 10, 333):
                    self.assertTrue(f.run(samples, packet) == whole, (width, rate, ms, packet))

    def test_delay_is_as_asked(self):
        for rate in (8000, 16000, 24000, 32000, 48000):
            self.assertEqual(delay(Filter(64, rate).it) * 1000, 48 * rate)
            for ms in DELAYS:
                self.assertEqual(delay(Filter(64, rate, ms).it) * 1000, ms * rate)
        f = Filter(32, 44100)
        for ms in (0, 49, -1, 2**31 - 1):
            self.assertEqual(error(set_delay(f.it, ms)), b"unusable settings")
        self.assertEqual(delay(f.it), 2116)

    def test_nothing_waits_longer_than_the_delay(self):
        """`run` checks this after every packet, so here after every sample."""
        for ms in DELAYS:
            Filter(32, 16000, ms).run(signal(4000), 1)

    def test_setting_the_delay_forgets_the_call(self):
        f, samples = Filter(32, 16000), signal(5000)
        want = Filter(32, 16000, 16).run(samples, 160)
        f.process(samples)
        self.assertEqual(set_delay(f.it, 16), 0)
        self.assertEqual(pending(f.it), 0)
        self.assertEqual(f.run(samples, 160), want)

    def test_silence_and_short_inputs(self):
        for width in WIDTHS:
            for ms in DELAYS:
                f = Filter(width, 16000, ms)
                self.assertEqual(f.run(array.array("h", bytes(32000)), 320), bytes(32000))
                for n in (0, 1, 255, 256, 257, 511, 512, 513):
                    f.run(signal(n), 100)

    def test_unusable_rates_and_settings_are_errors(self):
        out, nan, inf = P(), math.nan, math.inf
        self.assertEqual(error(new(C.byref(out), NETWORKS[32], 22050, None)), b"unsupported sample rate")
        for name, value in [("mask", nan), ("mask", 1.5), ("mask", -0.1), ("release", 2), ("release", nan), ("low", 0.6)] + [
            (n, v) for n in ("audible", "share", "low", "high") for v in (nan, inf, -inf)
        ]:
            s = Settings()
            settings_for(s, 32)
            self.assertEqual(new(C.byref(out), NETWORKS[32], 16000, C.byref(s)), 0)
            free(out)
            setattr(s, name, value)
            self.assertEqual(error(new(C.byref(out), NETWORKS[32], 16000, C.byref(s))), b"unusable settings", (name, value))

    def test_damaged_files_are_errors(self):
        for width in WIDTHS:
            size = len(weights(width))
            self.assertEqual(width_of(NETWORKS[width]), width)
            self.assertEqual(error(network(b"\0" * (size - 1))[0]), b"not a Micro weights file")
            code, zeros = network(b"\0" * size)
            self.assertEqual(code, 0)
            free_network(zeros)
            self.assertEqual(error(network(b"\xff" * size)[0]), b"damaged Micro weights file")
            # Every single scale and offset counts. The last 128 bytes are those of the 16 outputs.
            for i in range(size - 128, size, 4):
                data = bytearray(weights(width))
                data[i : i + 4] = struct.pack("<f", math.inf)
                self.assertEqual(network(bytes(data))[0], 2)

    def test_shipped_weights_fit_signed_sums(self):
        """Every output's weights must fit a 32-bit sum for any 16-bit input, in any order."""
        for width in WIDTHS:
            data, at = weights(width), 0
            layers = [(80, width)] + [(width, 3 * width)] * 4 + [(3 * width, 16)]
            for inputs, outputs in layers:
                for _ in range(outputs // 16):
                    tile = struct.unpack_from(f"<{inputs * 16}h", data, at)
                    at += inputs * 32
                    sums, top = [0] * 16, [1] * 16
                    for i, v in enumerate(tile):
                        output = i // 16 % 2 * 8 + i % 16 // 2
                        sums[output] += abs(v)
                        top[output] = max(top[output], abs(v))
                    # In 8 bits a weight is at most 127, and rounding adds at most a half.
                    if width == 128:
                        sums = [s * 127 / t + inputs / 2 for s, t in zip(sums, top)]
                    self.assertLessEqual(max(sums) * 32768, 2**31 - 1)
                at += outputs * 8
            self.assertEqual(at, len(data))

    def test_all_bins_match_direct_transform(self):
        window = table("window")
        for n in (256, 512, 768, 1024, 1411, 1536):
            x = array.array("h", (((i * i * 149 + 2731 * i) + 32768) % 65536 - 32768 for i in range(n)))
            x.extend([0, 0])  # it may read this far
            points = []
            for k in range(256):
                group = x[k * n // 256 : (k + 1) * n // 256]
                points.append(sum(group) / len(group) * window[k])
            got = (C.c_float * 128)()
            power(x.buffer_info()[0], n, got)
            for k in range(128):
                re_ = sum(v * math.cos(math.tau * i * k / 256) for i, v in enumerate(points))
                im = sum(v * math.sin(math.tau * i * k / 256) for i, v in enumerate(points))
                want = re_ * re_ + im * im
                self.assertLessEqual(abs(got[k] - want), 0.00008 * (1 + want), (n, k))

    def test_tables_follow_their_formulas(self):
        close = lambda a, b, e: self.assertLessEqual(abs(a - b), e)
        for i, v in enumerate(table("window")):
            close(v * 32768, 0.25 + 0.75 * math.sin((i + 0.5) * math.pi / 256), 2e-7)
        inner = table("inner")
        self.assertEqual(len(inner), 56)
        for i in range(1, 8):
            for s in (1, 2, 3):
                at = 8 * (i - 1) + 2 * (s - 1)
                close(inner[at], math.cos(math.tau * s * i / 32), 4e-7)
                close(inner[at + 1], math.sin(math.tau * s * i / 32) * (-1 if i <= 4 else 1), 4e-7)
        outer = table("outer")
        self.assertEqual(len(outer), 448)
        at = 0
        for m in range(4):
            for g in (0, 4):
                for j in range(1, 8):
                    for f in (math.cos, math.sin):
                        for lane in range(4):
                            close(outer[at], f(math.tau * j * (8 * m + g + lane) / 256), 1e-6)
                            at += 1
        basis = table("basis")
        self.assertEqual(len(basis), 192)
        for r, rate in enumerate(RATES):
            want = [[0.0] * 4 for _ in range(8)]
            for i in range(64):
                f = (i + 0.5) / 64
                for k, taper in enumerate((1, 0.88, 0.6, 0.3)):
                    want[min(7, int(f * rate / 2000))][k] += math.cos(math.pi * f * k) * taper / 64
            for i, v in enumerate(v for band in want for v in band):
                close(basis[32 * r + i], v, 1e-6)

    def test_activation_error_is_bounded(self):
        x = [i * 0.001 for i in range(-20000, 20000)]
        for f, exact, bound in ((tanh, math.tanh, 5e-7), (sigmoid, lambda v: 1 / (1 + math.exp(-v)), 4e-7)):
            data = (C.c_float * len(x))(*x)
            inputs = list(data)
            f(data, len(x))
            self.assertLess(max(abs(a - exact(b)) for a, b in zip(data, inputs)), bound)

    def test_registers_are_kept(self):
        """Callers keep values in some registers across a call. No compiler checks that here."""
        changed = LIB.registers_changed
        changed.restype = C.c_long
        address = lambda f: C.cast(f, P)
        for width in WIDTHS:
            for rate in RATES:
                data, out, it, s = weights(width), P(), P(), Settings()
                self.assertEqual(changed(address(load), C.byref(out), data, N(len(data)), None, None), 0)
                self.assertEqual(changed(address(settings_for), C.byref(s), width, None, None, None), 0)
                self.assertEqual(changed(address(new), C.byref(it), out, rate, C.byref(s), None), 0)
                self.assertEqual(changed(address(set_delay), it, 16, None, None, None), 0)
                x, f = signal(rate), Filter(width, rate)
                samples = P(x.buffer_info()[0])
                self.assertEqual(changed(address(process), it, samples, N(len(x)), f.emit, None), 0)
                self.assertEqual(changed(address(finish), it, f.emit, None, None, None), 0)
                self.assertEqual(len(f.out), 2 * len(x))
                self.assertEqual(changed(address(free), it, None, None, None, None), 0)
                self.assertEqual(changed(address(free_network), out, None, None, None, None), 0)

    def test_program_matches_library(self):
        """However the bytes arrive. Odd sizes split samples between reads. A lone byte at the end is not a sample."""
        call = (ROOT / "tests/data/call.pcm").read_bytes()[:200_000]
        small, large = [1, 2, 3, 639, 1025, 8191, 8193], [3071, 8192, 8191, 1]
        for rate, ms, sizes in ((16000, 48, small), (48000, 48, large), (16000, 16, small), (48000, 31, large)):
            want = Filter(32, rate, ms).run(array.array("h", call), 1600)
            command = [PROGRAM, ROOT / "weights/micro-32.nfw", f"rate={rate}"] + [f"delay={ms}"] * (ms != 48)
            child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
            got = []
            reader = threading.Thread(target=lambda: got.append(child.stdout.read()))
            reader.start()
            at = i = 0
            while at < len(call):
                at += child.stdin.write(call[at : at + sizes[i % len(sizes)]])
                i += 1
            child.stdin.write(b"\7")
            child.stdin.close()
            reader.join()
            child.stdout.close()
            self.assertEqual(child.wait(), 0)
            self.assertTrue(got[0] == want)

    def test_any_file_name_works(self):
        with tempfile.TemporaryDirectory() as folder:
            name = pathlib.Path(folder) / "r\u00e9seau \u58f0.nfw"
            name.write_bytes(weights(32))
            p = subprocess.run([PROGRAM, str(name)], input=bytes(2000), capture_output=True)
            self.assertEqual((p.returncode, p.stdout, p.stderr), (0, bytes(2000), b""))

    def test_program_reports_errors(self):
        good = str(ROOT / "weights/micro-32.nfw")
        for arguments, words in [
            ([], "usage"),
            (["/nowhere"], "No such file"),
            ([str(ROOT / "README.md")], "not a Micro weights file"),
            ([good, "rate=22050"], "unsupported sample rate"),
            ([good, "rate=4294983296"], "unknown argument"),
            ([good, "rate=-1"], "unknown argument"),
            ([good, "mask=2"], "unusable settings"),
            ([good, "mask="], "unknown argument"),
            ([good, "delay=0"], "unusable settings"),
            ([good, "delay=49"], "unusable settings"),
            ([good, "delay="], "unknown argument"),
            ([good, "volume=1"], "unknown argument"),
        ]:
            p = subprocess.run([PROGRAM, *arguments], input=b"", capture_output=True)
            self.assertEqual((p.returncode, p.stdout), (1, b""), arguments)
            self.assertIn(words, p.stderr.decode())


if __name__ == "__main__":
    unittest.main()
