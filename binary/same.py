"""Do the finished programs write exactly the samples of the assembly version? same.py ASSEMBLY_PROGRAM [delay=16] [RECORDING.pcm ...]

Every recording goes in whole, and in pieces that end in the middle of samples. Without recordings: the test call, made signals and the
shortest inputs. Prints the first difference if there is one. delay=16 compares the programs of `build.py delay=16`, which needs an assembly
version that knows the setting.
"""

import os
import random
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
assembly, files = sys.argv[1], sys.argv[2:]
soon = "delay=16" in files
files = [f for f in files if f != "delay=16"]
draw = random.Random(1)
call = (ROOT / "tests/data/call.pcm").read_bytes()
short = lambda v: struct.pack(f"<{len(v)}h", *v)
sounds = {Path(f).name: Path(f).read_bytes() for f in files}
sounds |= {
    "the test call": call,
    "silence": bytes(64000),
    "loudest noise": short([draw.choice((-32768, 32767)) for _ in range(48000)]),
    "noise": short([int(draw.gauss(0, 3000)) for _ in range(48000)]),
    "loud, then nothing": call[:96000] + bytes(96000) + call[96000:],
    "all -32768": short([-32768] * 20000),
}
sounds |= {f"{n} bytes": call[60000 : 60000 + n] for n in (0, 1, 2, 3, 511, 512, 513, 1023, 1024, 1025, 1535, 1536, 2047, 2048, 2049, 3071, 3200, 33000, 65537)}


def whole(command, data):
    r = subprocess.run(command, input=data, capture_output=True)
    return r.stdout if r.returncode == 0 else f"exit {r.returncode} {r.stderr[:200]}".encode()


def pieces(command, data):
    """Fed in uneven pieces, so reads end anywhere."""
    p = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    out, at = [], 0
    if os.fork() == 0:
        p.stdout.close()
        while at < len(data):
            n = draw.choice((1, 7, 320, 639, 640, 3200, 5001))
            p.stdin.write(data[at : at + n])
            p.stdin.flush()
            at += n
        os._exit(0)
    p.stdin.close()
    out = p.stdout.read()
    p.wait()
    os.wait()
    return out


bad = checks = 0
for width in (32, 64, 128):
    program, old = [str(ROOT / f"build/micro-{width}{'-16ms' * soon}")], [assembly, str(ROOT / f"weights/micro-{width}.nfw")] + ["delay=16"] * soon
    for name, data in sounds.items():
        want = whole(old, data)
        for way in (whole, pieces) if len(data) < 300000 else (whole,):
            got = way(program, data)
            checks += 1
            if got != want:
                bad += 1
                at = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
                moved = sum(a != b for a, b in zip(got, want))
                print(f"micro-{width}, {name}, {way.__name__}: {len(got)} bytes for {len(want)}, {moved} differ, the first at {at}")
print(f"{checks} comparisons, {bad} differ")
sys.exit(bad > 0)
