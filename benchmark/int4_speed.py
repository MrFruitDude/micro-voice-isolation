r"""Compare native Micro CPU time after expanding the weights to .nfw.

    python benchmark/int4_speed.py sample.wav --out speed.csv \
        --model stock=weights/micro-64.nfw --model int4=build/littlebit/int4-64.nfw \
        --unpack-out unpack.csv

Feed the same meeting audio back to back, in 20 ms packets or one bulk call.
Timings include ctypes and a Python callback counting samples. The empty_calls
control times just the packet loop and zero-length native calls, without output.
Nothing is subtracted. Disk I/O, model loading and initialization are excluded.
Optionally time conversion from compact bytes to a temporary .nfw with Python imports warm.
"""

import argparse
import csv
import ctypes as C
import io
import statistics
import sys
import tempfile
import time
import wave
from contextlib import ExitStack, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RATE = 16000
PACKET = RATE // 50
P, N = C.c_void_p, C.c_size_t
EMIT = C.CFUNCTYPE(None, P, P, N)


def audio(source, seconds):
    """Use sorted clips up to the requested duration. Repeat a short fixture."""
    files = sorted(source.glob("*.wav")) if source.is_dir() else [source]
    size = seconds * RATE * 2
    data = bytearray()
    for path in files:
        with wave.open(str(path), "rb") as f:
            if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (RATE, 1, 2):
                raise ValueError(f"{path}: expected mono 16 kHz PCM16")
            count = min(f.getnframes(), (size - len(data)) // 2)
            chunk = f.readframes(count)
            if len(chunk) != 2 * count:
                raise ValueError(f"{path}: truncated audio")
            data.extend(chunk)
        if len(data) == size:
            break
    if not data or not any(data):
        raise ValueError(f"{source}: no non-silent audio")
    if len(data) < size:
        data = (data * ((size + len(data) - 1) // len(data)))[:size]
    return (C.c_int16 * (size // 2)).from_buffer(data)


def library(path):
    lib = C.CDLL(str(path.resolve()))

    def declare(name, result, *args):
        f = getattr(lib, "micro_" + name)
        f.restype, f.argtypes = result, args

    declare("network_load", C.c_int, P, C.c_char_p, N)
    declare("network_free", None, P)
    declare("new", C.c_int, P, P, C.c_uint32, P)
    declare("free", None, P)
    declare("process", None, P, P, N, EMIT, P)
    declare("finish", None, P, EMIT, P)
    declare("error", C.c_char_p, C.c_int)
    return lib


def make_filter(lib, path, cleanup):
    data = path.read_bytes()
    net, state = P(), P()
    code = lib.micro_network_load(C.byref(net), data, len(data))
    if code:
        raise ValueError(f"{path}: {lib.micro_error(code).decode()}")
    cleanup.callback(lib.micro_network_free, net)
    code = lib.micro_new(C.byref(state), net, RATE, None)
    if code:
        raise ValueError(f"{path}: {lib.micro_error(code).decode()}")
    cleanup.callback(lib.micro_free, state)
    return state


def measure(lib, state, pcm, mode, empty):
    received = 0

    @EMIT
    def count(_, samples, n):
        nonlocal received
        received += n

    step = PACKET if mode == "stream" else len(pcm)
    size = 0 if empty else step
    ptr, process, finish = C.addressof(pcm), lib.micro_process, lib.micro_finish
    start = time.process_time_ns()
    for i in range(0, len(pcm), step):
        process(state, ptr + 2 * i, size, count, None)
    finish(state, count, None)  # flush and reset for the next trial
    elapsed = time.process_time_ns() - start
    if received != (0 if empty else len(pcm)) or elapsed <= 0:
        raise RuntimeError(f"invalid trial: {received} output samples, {elapsed} ns")
    return elapsed


def unpack(files, destination, rounds):
    """Use compact siblings of the native files. Verify every conversion outside the timer."""
    import torch

    sys.path.insert(0, str(ROOT / "training"))
    from littlebit import decode
    from net import pack

    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp, destination.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["model", "trial", "cpu_ns"])
        out = Path(tmp) / "test.nfw"
        for name, path in files.items():
            compact = path.with_suffix(".mlb")
            if not compact.is_file():
                continue
            original, data, times = path.read_bytes(), compact.read_bytes(), []
            for i in range(rounds + 1):
                with redirect_stdout(io.StringIO()):
                    start = time.process_time_ns()
                    pack(decode(data), out)
                    elapsed = time.process_time_ns() - start
                if out.read_bytes() != original:
                    raise ValueError(f"{compact} does not produce {path}")
                if i:
                    times.append(elapsed)
                    writer.writerow([name, i, elapsed])
            print(f"unpack {name:18} {statistics.median(times) / 1e6:8.3f} CPU ms")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("audio", type=Path, help="WAV file or directory of WAVs")
    p.add_argument("--model", action="append", required=True, metavar="LABEL=FILE.nfw")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--unpack-out", type=Path, help="time conversion of adjacent .mlb files into .nfw")
    p.add_argument("--rounds", type=int, default=11)
    p.add_argument("--seconds", type=int, default=300)
    p.add_argument("--lib", type=Path, default=ROOT / "build/micro-test.so")
    args = p.parse_args()
    if args.rounds < 1 or args.seconds < 1 or args.out.exists():
        p.error("use positive rounds and seconds and a new output file")
    if args.unpack_out and (args.unpack_out.exists() or args.unpack_out.resolve() == args.out.resolve()):
        p.error("choose a new, separate unpack output file")
    files = {}
    for spec in args.model:
        label, _, path = spec.partition("=")
        if not label or label == "empty_calls" or label in files or not Path(path).is_file():
            p.error(f"expected unique LABEL and existing weights: {spec}")
        files[label] = Path(path)
    if args.unpack_out and not any(path.with_suffix(".mlb").is_file() for path in files.values()):
        p.error("expected at least one matching .mlb file next to a .nfw")
    pcm = audio(args.audio, args.seconds)
    lib = library(args.lib)
    with ExitStack() as cleanup:
        states = {k: make_filter(lib, v, cleanup) for k, v in files.items()}
        states["empty_calls"] = next(iter(states.values()))
        f = cleanup.enter_context(args.out.open("x", newline=""))
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["round", "mode", "model", "audio_s", "cpu_ns", "cpu_ms_per_min"])
        for mode in ("stream", "bulk"):
            labels = list(states if mode == "stream" else files)
            times = {k: [] for k in labels}
            for i in range(args.rounds + 1):
                # Warm up once, then rotate which model gets the first turn.
                offset = i % len(labels)
                for label in labels[offset:] + labels[:offset]:
                    ns = measure(lib, states[label], pcm, mode, label == "empty_calls")
                    if i:
                        value = ns * 60 / args.seconds / 1e6
                        times[label].append(value)
                        writer.writerow([i, mode, label, args.seconds, ns, f"{value:.6f}"])
                f.flush()
            for name, values in times.items():
                print(f"{mode:6} {name:18} {statistics.median(values):8.3f} CPU ms/min", flush=True)
    if args.unpack_out:
        unpack(files, args.unpack_out, args.rounds)


if __name__ == "__main__":
    main()
