# Micro as machine code, and a network written by hand

[Rust source](https://github.com/MrFruitDude/micro-voice-isolation/tree/main/src) · [Assembly source](https://github.com/MrFruitDude/micro-voice-isolation/tree/assembly/src) · [Machine-code generator](build.py) · [Instruction encoder](x86.py) · [Linux binaries](linux-x86_64/)

This branch contains two experiments based on the assembly release. Run the examples from the repository root.

## 1. The program, byte by byte

`build.py` writes a finished Linux program for Intel and AMD: the ELF header, about 15 KB of instructions, the tables and the network. It needs
Python and nothing else. No compiler, assembler or linker takes part. Every instruction is encoded in `x86.py`, and `build/micro-128.txt`
lists each one with its bytes.

```sh
python3 binary/build.py                          # build/micro-32, build/micro-64, build/micro-128
build/micro-128 <in.pcm >out.pcm                 # 16 kHz mono PCM16. No arguments, the network is inside
python3 binary/same.py path/to/assembly/micro    # the same samples as the assembly version?
python3 binary/check_encoding.py                 # does objdump read the bytes as they were meant?
python3 binary/speed.py assembly=path/to/micro binary:own=build
```

[Micro 128 in ones and zeros](linux-x86_64/micro-128-as-text.txt) lists all 2,526 instructions and the first 256 bytes of network data. The file also has 46 zero bytes between the instructions and tables for alignment. The listing uses short names for vector registers and instructions.

**The samples are those of asm-v0.1.0, bit for bit:** 147 comparisons over the three sizes, with the test call, noise, silence, full scale, inputs of
0 to 65,537 bytes, and pieces that end in the middle of a sample.

Measured against asm-v0.1.0 and Rust 0.2.0 on an i5-8400 that was busy with other work (load 10 to 15), medians:

| | micro-32 | micro-64 | micro-128 |
|---|---:|---:|---:|
| 14 min 56 s of looped audio, Rust | 49 ms | 88 ms | 210 ms |
| the same, assembly | 38 ms | 74 ms | 206 ms |
| **the same, this** | **31 ms** | **66 ms** | **145 ms** |
| Live call, 100 ms packets, assembly | 0.031% of a core | 0.039% | 0.062% |
| **the same, this** | **0.029%** | **0.039%** | **0.052%** |
| Its own cycles in that call, without the system's, against assembly | -20% | -12% | -26% |

The speedup comes from how the program handles weights and input. The assembly branch has since adopted the packed-weight optimisation on Intel. The table uses the earlier asm-v0.1.0 release.

- **8-bit weights are never unpacked** (micro-128). Unpacking needs one port of the processor that nothing else can stand in for. Here 32 bytes hold two
  weights of 16 outputs, `a + 128` in the even bytes and `h` in the odd ones. As shorts they are `256 h + a + 128`, and shifted right by 8 they are `h`. Two
  sums and one correction at the end give both, exactly.
- **Weights are fetched 6 KB ahead of the sums** (micro-128, 1.5 KB in micro-64). Saves another 15 to 18% of the cycles in micro-128.
- **One size, one sample rate**, so nothing is looked up or decided on the way, and no C library, so starting costs almost nothing.

**16 ms instead of 48:** `python3 binary/build.py delay=16` writes programs in which a sample waits 16 ms at most. They end in `-16ms`, and [micro-128-16ms](linux-x86_64/micro-128-16ms) is ready to run. The network is the same. 147 comparisons with the assembly version at the same delay show the same samples, bit for bit (`binary/same.py path/to/assembly/micro delay=16`, with an assembly version that knows the setting). Only `micro-128` was tested with less delay. It costs about 0.1 points of word error for one person alone and about one more lost first word in 100 beginnings.

Limits: Linux on x86-64 with AVX2 and FMA, 16 kHz, the settings each network was scored with, no library. Speed was measured on one processor only.

## 2. Weights without training

`handmade.py` writes a network in the format of micro-32 from rules in decibels and frames. 62 of its weights are not zero. Its docstring explains
every unit. In short: remember how loud the caller gets, and open only for sound that comes close to it and stands out from the noise.

- `hand-1.nfw` was fixed before anything was scored.
- `hand-2.nfw` has five settings changed by hand after 20 tries, looking at ICSI meetings, callers far away and callers alone. The dinners and the AMI meetings
  were not looked at.
- `hand-3.nfw`, from `handmade_3.py`, is the best of 73 further designs. It remembers the caller's loudness in eight regions of the voice, counts sudden
  starts of words extra, and lets the soft sounds after a confident syllable through. Every design was judged on practice clips of the same kind, and
  hand-3 was fixed before the recordings below were heard.

```sh
python3 binary/handmade.py hand.nfw strict=12 lax=30 linger=0.98 rest=5.5 attack=0.35     # hand-2.nfw again
python3 binary/handmade_3.py hand.nfw                                                     # hand-3.nfw again
build/micro hand.nfw <in.pcm >out.pcm                                                     # any Micro program runs it
python3 binary/build.py binary/hand-2.nfw                                                 # or make it a program of its own
```

Parakeet TDT 0.6B v2 word error rates (%) on 249 real recordings with other people talking. These clips helped us select Micro 128, so its result may be optimistic on new recordings.

| | All | Dinners (77) | AMI (72) | ICSI (100) |
|---|---:|---:|---:|---:|
| No filter | 110.6 | 137.5 | 106.2 | 93.6 |
| hand-2 | 39.4 | 49.5 | 39.0 | 32.1 |
| **hand-3** | **27.0** | **19.6** | **43.6** | **20.2** |
| micro-64, trained | 35.2 | 36.0 | 34.7 | 35.1 |
| micro-32, trained | 22.0 | 21.1 | 30.5 | 16.4 |
| micro-128, trained | 18.0 | 17.7 | 22.7 | 14.7 |
| DeepFilterNet3 | 43.4 | 42.5 | 62.4 | 29.7 |
| RNNoise | 64.4 | 80.6 | 61.9 | 54.0 |

Against no filter hand-2 saves 71 points [60, 82], against micro-32 it loses 17 [12, 23]. DeepFilterNet3 and RNNoise are made to remove noise, not other people. With
the caller alone (15 recordings) no difference to no filter is shown: 7.3 against 7.0. hand-1 was not heard.

hand-3 on the other tests, word error in %:

| | hand-3 | micro-32 | micro-128 | No filter |
|---|---:|---:|---:|---:|
| Caller alone, quiet (15 recordings) | 7.3 | 7.0 | 7.0 | 7.0 |
| Caller alone in rooms with echo (216 made clips) | 5.1 | 12.7 | 5.2 | 5.0 |
| The same with a second talker | 23.6 | 20.9 | 14.4 | 33.8 |

Where it is weak: it hardly lowers another voice that is 20 dB softer than the caller, and it shuts the caller out when they suddenly get 21 dB softer.
