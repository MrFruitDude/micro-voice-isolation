"""The finished program as text to read, ones and zeros first: show.py [32|64|128] >FILE.txt"""

import sys
from pathlib import Path

import build

width = int((sys.argv + ["128"])[1])
program = build.Program(width)
data, _, (code, table, weights) = program.build()
bits = lambda b: " ".join(f"{q:08b}" for q in b)
start = program.c.base - build.CODE_AT
print(f"""Micro {width} as a finished Linux program: {len(data):,} bytes = {8 * len(data):,} ones and zeros.

  bytes 0 to {start - 1:<8,}  what tells Linux how to start it
  next {code:<12,}  the instructions, all of them below: the ones and zeros in the file, and what they mean
  next {table:<12,}  tables
  last {weights:<12,}  the network

The heart is at "pair_6:". That loop multiplies the weights and does most of the work.

THE START OF THE FILE
""")
for at in range(0, start, 8):
    piece = data[at : at + 8]
    print(f"{at:7}  {bits(piece):71}  {''.join(chr(q) if 32 < q < 127 else '.' for q in piece)}")
print("\nTHE INSTRUCTIONS")
for at, size, text in program.c.lines:
    if not size:
        print(f"\n{text}")
        continue
    piece = data[start + at : start + at + size]
    for i in range(0, size, 8):
        print(f"{start + at + i:7}  {bits(piece[i : i + 8]):71}  {text if i == 0 else ''}".rstrip())
at = len(data) - weights
print(f"\nTHE NETWORK, its first 256 of {weights:,} bytes\n")
for i in range(at, at + 256, 8):
    print(f"{i:7}  {bits(data[i : i + 8])}")
