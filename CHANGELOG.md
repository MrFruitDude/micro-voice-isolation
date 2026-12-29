# Changelog

New weights always get a new version number. Scores belong to the weights and settings they were measured with.

## 0.3.0 (2026-12-29)

**The delay can be shorter.** `delay=16` for the program, `delay_ms` in `Settings` for the library, from 1 to 48 ms. 48 stays the default, and there the filter writes the same samples as 0.2.0. All three networks are unchanged.

What 16 ms costs `micro-128`, on made calls of read speech in measured rooms that had no part in choosing it. Word error in %, Parakeet TDT 0.6B v2, with 95% intervals of the difference:

| | 48 ms | 16 ms | Difference |
|---|---:|---:|---:|
| One person alone (first test) | 3.21 | 3.33 | +0.12 [+0.04, +0.20] |
| The same, far away and with noise | 4.12 | 4.31 | +0.19 [+0.03, +0.35] |
| Another person talking (first test, 125 clips) | 28.74 | 28.82 | +0.09 [-0.89, +1.14] |
| Another person talking (second test, 726 clips) | 27.06 | 27.00 | -0.06 [-0.49, +0.34] |
| First words lost of 100, alone | 3.55 | 4.30 | +0.75 [+0.25, +1.30] |
| First words lost of 100, another person talking | 8.92 | 9.88 | +0.96 [+0.31, +1.64] |

The limits were set before each test. The first test missed one of six: with another person talking, the interval had to stay below +1.0, and 125 clips were too few to show that. The second, larger test was made for that question and passed. `micro-32` and `micro-64` were not tested with less delay.

- **Processor time is the same** in 100 ms packets, and about 5% more in 20 ms packets at 16 ms.
- **For your code:** `Settings` has a new field, so a place that lists every field needs `delay_ms: 48`. `Settings::for_width` sets it for you.
- **The 4-bit models** of the [assembly release](https://github.com/MrFruitDude/micro-voice-isolation/releases/tag/asm-v0.2.0) run here as well. Use their `.nfw` files.

## 0.2.0 (2026-12-28)

`micro-128` is a new network. `micro-32` and `micro-64` are unchanged, and so is every sample they write.

- **Advice changed: start with `micro-128`.** On 459 clips of real meetings it has 9.8% word error, against 10.8% for `micro-32` and 72.4% without a filter, heard by Parakeet TDT 0.6B v2. The lead over `micro-32` is small, comes from one of the two sets of meetings, and was measured on clips that also helped to choose the network.
- **The fault of the old one is fixed.** It let faint voices through in pauses. The new one was trained on calls that sound more like real meetings, and pays for a voice by whether a recognizer could read it.
- **Cheaper:** `micro-128` keeps its weights in 8 bits. About 0.08% of a core per live call in 100 ms packets, against 0.10% for the old one beside it.
- **Echo and distance, now measured.** With a caller alone in nine echoing rooms, `micro-128` has 4.5% word error, against 4.3% without a filter and 13.0% with `micro-32`. **Use `micro-32` only with a headset or very close to the microphone.** That was true of 0.1 as well, but not known.
- **Keep echo cancellation on.** Before the caller's first words, `micro-128` lets an assistant's voice from a loudspeaker through almost completely. After them it lets more through than `micro-32` when that voice is 20 dB quieter than the caller. That is the one of ten conditions of its last test that it failed. The README has the numbers.
- **A caller who is alone can lose a few words,** with `micro-32` as well as with `micro-128`. The README has the numbers.
- The training code of the new network is in `training/second/`.
- In the results files the old network is now called `micro-128-0.1`. It is still in the 0.1.1 release. This version reads its file too, but rounds it to 8 bits, so its samples change slightly.

**Which file to download:** `linux-x86_64` for Intel and AMD, `linux-arm64` for ARM, `macos-arm64` for Apple silicon, `macos-x86_64` for Intel Macs, `windows-x86_64` for Windows. The program is not signed by Apple, so macOS may ask you to allow it.

## 0.1.1 (2026-12-24)

The networks are the same as in 0.1.0, and so is every sample they write.

- **Advice changed: start with `micro-32` for real rooms.** On 77 real dinner-party clips it had 19.5% word error, against 33.3% for `micro-64`, 28.1% for `micro-128` and 102.4% without a filter.
- **Cheaper live calls:** 35 to 40% less processor time per call in 100 ms packets. The program writes once per packet instead of about five times.
- **One Linux download for every Intel and AMD processor.** `linux-x86_64` now also holds the faster build and starts it by itself. The separate `linux-x86_64-v3` is gone. Keep `micro` and `micro-v3` in the same folder.
- The program stops when its reader goes away. It used to keep working until its input ended.
- Damaged weights and unusable settings are refused. They used to turn the call into full-scale noise.
- `micro-64` now has a held-out score: 11.82% word error on 800 new simulated calls, against 19.72% without a filter.
- The processor figures in the README are new. The old ones were measured without a program reading the result, which hid part of the cost.
- **Correction:** METHOD.md said the simulated test rooms were not used in training. They are, at other positions.
- The scorer no longer counts drawn-out hums such as "hmmm" and "ummm" as words. Only the dinner-party scores change.

**Which file to download:** `linux-x86_64` for Intel and AMD, `linux-arm64` for ARM, `macos-arm64` for Apple silicon, `macos-x86_64` for Intel Macs, `windows-x86_64` for Windows. The program is not signed by Apple, so macOS may ask you to allow it.

## 0.1.0 (2026-12-24)

First release.

**Which file to download**

- Linux: `linux-x86_64-v3` for Intel and AMD processors from about 2015 on, which is the faster build. `linux-x86_64` works on older ones, `linux-arm64` on ARM.
- Mac: `macos-arm64` for Apple silicon, `macos-x86_64` for Intel. The program is not signed by Apple, so macOS may ask you to allow it.
- Windows: `windows-x86_64`.
- Each one contains the program and all three networks. The `.nfw` files are the networks alone, for use with the Rust library.

**What is in it**

- Three networks: `micro-32`, `micro-64` and `micro-128`. Start with `micro-64`.
- On 800 held-out simulated calls with other people talking, `micro-128` had 11.41% word error against 19.40% without a filter. `micro-64` has practice scores only. See the README for limits.
- Training code, checkpoints, the test-call generator and error counts for every call.
