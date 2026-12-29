"""The finished programs against other builds of Micro, on Linux: speed.py NAME=PROGRAM [NAME=PROGRAM ...] [--rounds N] [--live SECONDS]

Same measurements as benchmark/speed.py: one long call as fast as it goes, starting and stopping, and calls at the speed of speech in packets
of 100 and 20 ms. A name ending in ":own" is a folder of programs with their network inside (micro-32, micro-64, micro-128).
Cycles are those of the program itself, which other work on the machine disturbs least.
"""

import argparse
import os
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark"))
from speed import CALL, finished, live

p = argparse.ArgumentParser()
p.add_argument("program", nargs="+")
p.add_argument("--rounds", type=int, default=15)
p.add_argument("--live", type=int, default=10)
p.add_argument("--live-rounds", type=int, default=3)
p.add_argument("--widths", type=int, nargs="+", default=[32, 64, 128])
a = p.parse_args()
programs = dict(x.split("=", 1) for x in a.program)
command = {}
for w in a.widths:
    for n, path in programs.items():
        command[w, n] = [f"{path}/micro-{w}"] if n.endswith(":own") else [path, str(ROOT / f"weights/micro-{w}.nfw")]
call, jobs = CALL.read_bytes(), list(command)


def table(title, results, unit, scale):
    print(f"\n{title}")
    for w in a.widths:
        base = None
        for n in programs:
            cpu, instructions, cycles = (statistics.median(r[i] for r in results[w, n]) for i in range(3))
            column = 2 if cycles else 0
            low, high = (statistics.quantiles([r[column] for r in results[w, n]], n=4)[i] for i in (0, 2)) if len(results[w, n]) > 2 else (0, 0)
            now = cycles or cpu  # many virtual machines do not count cycles
            base = base or now
            print(f"  micro-{w:<4}{n:12} CPU {cpu * scale:9.4f} {unit}   million instructions {instructions / 1e6:9.3f}   million cycles {cycles / 1e6:9.3f} [{low / (1e6 if cycles else 1 / scale):.3f}-{high / (1e6 if cycles else 1 / scale):.3f}]  {now / base:.3f} of {next(iter(programs))}", flush=True)


with tempfile.NamedTemporaryFile(dir="/dev/shm") as long:
    copies = 900 * 32000 // len(call)
    long.write(call * copies)
    long.flush()
    for title, source, rounds in ((f"{copies * len(call) // 32000} seconds of sound in one go", long.name, a.rounds), ("start and stop", os.devnull, 4 * a.rounds)):
        results = {j: [] for j in jobs}
        for i in range(rounds):
            for j in jobs[i % len(jobs) :] + jobs[: i % len(jobs)]:
                results[j].append(finished(command[j], source))
        table(title, results, "ms", 1e3)
for packet in (100, 20) if a.live else ():
    results = {j: [] for j in jobs}
    for i in range(a.live_rounds):
        order = jobs[i % len(jobs) :] + jobs[: i % len(jobs)]
        for j, r in zip(order, live([command[j] for j in order], packet, a.live, call)):
            results[j].append(r)
    table(f"live, {packet} ms packets, per second of sound", results, "% of a core", 100)
