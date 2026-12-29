"""Does a disassembler read the instructions the way build.py meant them? check_encoding.py [32|64|128 ...]     Needs objdump.

Compares name, registers, displacement and constant of every instruction in build/micro-WIDTH.txt with what objdump makes of the bytes.
"""

import re
import subprocess
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "build"
SAME = {"loadps": "movups", "storeps": "movups", "moveps": "movaps", "loadss": "movss", "storess": "movss", "broadcastss": "broadcastss"}


def plain(text):
    """The words and numbers of an instruction, without what the two writers do differently."""
    text = text.split("#")[0].split("<")[0].lower()
    text = re.sub(r"(ymmword|xmmword|dword|qword|byte|word) ptr|es:|ds:", " ", text)
    text = re.sub(r"\bymm(\d+)", r"y\1", re.sub(r"\bxmm(\d+)", r"x\1", text))
    head, _, rest = text.strip().partition(" ")
    numbers = lambda t: re.sub(r"(?<![a-z\d])(0x[\da-f]+|\d+)\b", lambda m: str(int(m[0], 0)), t)
    rest = re.sub(r"\*1\b", "", rest)
    rest = re.sub(r"0xf{8}[\da-f]{8}", lambda m: f"-{2**64 - int(m[0], 16)}", rest)
    rest = numbers(rest)
    rest = re.sub(r"\+0\b", "", rest)
    return head, re.findall(r"[a-z]+\d*|\d+|[-+]", rest)


bad = total = 0
for width in sys.argv[1:] or ["32", "64", "128"]:
    lines = [q.split("  ") for q in (OUT / f"micro-{width}.txt").read_text().splitlines() if re.match(r"^[\da-f]{6,}  ", q)]
    ours = {int(q[0], 16): (q[1].strip(), "  ".join(q[2:]).strip()) for q in lines}
    start, end = min(ours), max(a + len(b.split()) for a, (b, _) in ours.items())
    raw = subprocess.run(["objdump", "-D", "-b", "binary", "-m", "i386:x86-64", "-M", "intel", "--adjust-vma=0x400000", f"--start-address={start:#x}",
                          f"--stop-address={end:#x}", "--insn-width=15", str(OUT / f"micro-{width}")], capture_output=True, text=True, check=True).stdout  # fmt: skip
    theirs = {}
    for q in raw.splitlines():
        m = re.match(r"^\s*([\da-f]+):\t([\da-f ]+)\t(.*)$", q)
        if m:
            theirs[int(m[1], 16)] = (m[2].strip(), m[3])
    for at, (data, text) in ours.items():
        total += 1
        got = theirs.get(at)
        if got is None or got[0] != data:
            bad += 1
            print(f"{width} {at:x}: {data} {text} | read as {got}")
            continue
        if text.startswith(("j", "call", "no-op", "syscall", "rep", "cpuid", "xgetbv", "ret")):
            continue
        (a, x), (b, y) = plain(text), plain(got[1])
        a = "v" + SAME.get(a[1:], a[1:]) if a.startswith("v") else a
        b = b.removesuffix("ps") if a.startswith("vf") else b
        b = re.sub(r"pd$", "ps", b) if a.endswith("ps") and b.startswith("vmov") else b
        width_free = lambda v: [re.sub(r"^[xy](\d+)$", r"v\1", q) if "broadcast" in a or "pmov" in a or "extract" in a or "insert" in a else q for q in v]
        if a != b or width_free(x) != width_free(y):
            bad += 1
            if bad < 40:
                print(f"{width} {at:x}: {data} | meant {text} | read {got[1]}")
print(f"{total} instructions, {bad} read differently")
sys.exit(bad > 0)
