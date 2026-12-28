"""Processor time of two or more builds of Micro on a Mac or on Linux, side by side.

    speed.py NAME=PROGRAM [NAME=PROGRAM ...] [--rounds 15] [--hours 0.25] [--live 8]

bulk     one long call from a file, as fast as it goes
live     calls that arrive at the speed of speech, in packets of 100 and 20 ms, beside a program that only copies (cat)
start    an empty call: start, read the network, stop

Programs take turns in every round, in changing order. Figures are medians over the rounds, with the middle half in
brackets. Run it on a quiet machine: processor time moves with clock speed and with the kind of core a process gets.
The number of instructions moves much less.
Instructions and cycles include the system's own on a Mac. On Linux they are the program's only, and there is no peak. Many virtual machines
do not count them at all: they show as 0.
"""

import argparse
import ctypes
import os
import pathlib
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
CALL = ROOT / "tests/data/call.pcm"
WIDTHS = [32, 64, 128]
LIBC = ctypes.CDLL(None)


MAC = sys.platform == "darwin"


class Meter:
    """Seconds of processor time, instructions, cycles and peak bytes of the process this starts."""

    def __init__(self, command, whole, **pipes):
        # Linux: count from the start of the program when whole, or else from now on.
        self.counters = [] if MAC or not whole else [self.counter(0, event) for event in (1, 0)]
        self.child = subprocess.Popen(command, **pipes)
        if not MAC and not whole:
            self.counters = [self.counter(self.child.pid, event) for event in (1, 0)]

    @staticmethod
    def counter(pid, event):
        # For a program that has yet to start: off, inherited by it, and switched on when it starts.
        flags = 1 << 5 | 1 << 6 | (0 if pid else 1 | 1 << 1 | 1 << 12)
        settings = struct.pack("=IIQQQQQIIQ", 0, 64, event, 0, 0, 0, flags, 0, 0, 0)
        file = LIBC.syscall({"x86_64": 298, "aarch64": 241}[os.uname().machine], settings, pid, -1, -1, 0)
        # None: not allowed (perf_event_paranoid above 2), or a virtual machine without counters.
        return file if file >= 0 else None

    def read(self):
        pid = self.child.pid
        if not MAC:
            counts = [0 if f is None else struct.unpack("=Q", os.read(f, 8))[0] for f in self.counters]
            return int(pathlib.Path(f"/proc/{pid}/schedstat").read_text().split()[0]) / 1e9, *counts, None
        info = (ctypes.c_uint64 * 64)()
        if LIBC.proc_pid_rusage(pid, 4, info):
            raise OSError("proc_pid_rusage")
        ticks = (ctypes.c_uint32 * 2)()
        LIBC.mach_timebase_info(ticks)
        # After the 16-byte name: user and system time at 0 and 1, the peak footprint, instructions and cycles.
        return (info[2] + info[3]) * ticks[0] / ticks[1] / 1e9, info[2 + 29], info[2 + 30], info[2 + 28]

    def close(self):
        assert self.child.wait() == 0
        for f in self.counters:
            if f is not None:
                os.close(f)


def finished(command, source):
    """Run to the end. The process stays a zombie until it has been measured."""
    with open(source, "rb") as audio:
        meter = Meter(command, True, stdin=audio, stdout=subprocess.DEVNULL)
        information = ctypes.create_string_buffer(256)
        # Python on a Mac may lack os.waitid. 1 is P_PID, the flags are WEXITED | WNOWAIT.
        if LIBC.waitid(1, meter.child.pid, information, 0x24 if MAC else 0x01000004):
            raise OSError("waitid")
        result = meter.read()
        meter.close()
    return result


def live(commands, packet_ms, seconds, call):
    """Feed all commands at once at the speed of speech. Start-up and the first second are not counted."""
    size = 32 * packet_ms
    meters = [Meter(c, False, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) for c in commands]
    children = [m.child for m in meters]

    def drain(child):
        while child.stdout.read(65536):
            pass

    readers = [threading.Thread(target=drain, args=(c,)) for c in children]
    for r in readers:
        r.start()
    packets, before = seconds * 1000 // packet_ms, None
    warm = 1000 // packet_ms
    start = time.monotonic()
    for i in range(packets + warm):
        if i == warm:
            before = [m.read() for m in meters]
        packet = call[i * size % (len(call) - size) :][:size]
        # Spread the calls over the packet's time, so they do not all wake at once.
        for k, child in enumerate(children):
            wait = start + (i + k / len(children)) * packet_ms / 1000 - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            child.stdin.write(packet)
    time.sleep(packet_ms / 1000)
    after = [m.read() for m in meters]
    for meter, child, reader in zip(meters, children, readers):
        child.stdin.close()
        reader.join()
        meter.close()
        child.stdout.close()
    return [[(b - a) / seconds for a, b in zip(x[:3], y[:3])] for x, y in zip(before, after)]


def show(values, scale, digits):
    values = [v * scale for v in values]
    low, _, high = statistics.quantiles(values, n=4)
    return f"{statistics.median(values):.{digits}f} [{low:.{digits}f}-{high:.{digits}f}]"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("program", nargs="+", metavar="NAME=PROGRAM")
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--hours", type=float, default=0.25)
    p.add_argument("--live", type=int, default=8, metavar="SECONDS")
    p.add_argument("--live-rounds", type=int, default=5)
    a = p.parse_args()
    programs = dict(x.split("=", 1) for x in a.program)
    call = CALL.read_bytes()
    jobs = [(w, n) for w in WIDTHS for n in programs]
    command = {(w, n): [programs[n], str(ROOT / f"weights/micro-{w}.nfw")] for w, n in jobs}

    with tempfile.NamedTemporaryFile() as long:
        copies = max(1, round(a.hours * 3600 * 32000 / len(call)))
        for _ in range(copies):
            long.write(call)
        long.flush()
        seconds = copies * len(call) / 32000
        for title, source, rounds in (("bulk", long.name, a.rounds), ("start", os.devnull, a.rounds * 6)):
            results = {j: [] for j in jobs}
            for i in range(rounds):
                for j in jobs[i % len(jobs) :] + jobs[: i % len(jobs)]:
                    results[j].append(finished(command[j], source))
            print(f"\n{title}: {seconds:.0f} s of sound" if title == "bulk" else f"\n{title}")
            for (w, n), r in results.items():
                cpu, instructions, cycles, peak = zip(*r)
                memory = f" peak KB {statistics.median(peak) / 1024:.0f}" if MAC else ""
                print(
                    f"  micro-{w:<4}{n:10} CPU ms {show(cpu, 1e3, 2):26} million instructions {show(instructions, 1e-6, 2):28}"
                    f" million cycles {show(cycles, 1e-6, 2):26}{memory}",
                    flush=True,
                )
    for packet in (100, 20):
        results = {j: [] for j in jobs + [("", "cat")]}
        for i in range(a.live_rounds):
            order = list(results)[i % len(results) :] + list(results)[: i % len(results)]
            for j, r in zip(order, live([command.get(j, ["/bin/cat"]) for j in order], packet, a.live, call)):
                results[j].append(r)
        print(f"\nlive, {packet} ms packets")
        for (w, n), r in results.items():
            cpu, instructions, cycles = zip(*r)
            print(
                f"  {f'micro-{w}' if w else '':10}{n:10} % of a core {show(cpu, 100, 4):28}"
                f" million instructions/s {show(instructions, 1e-6, 3):24} million cycles/s {show(cycles, 1e-6, 3)}",
                flush=True,
            )


if __name__ == "__main__":
    main()
