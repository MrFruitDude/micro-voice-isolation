# Changelog

New weights always get a new version number. Scores belong to the weights and settings they were measured with.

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
