# Micro Studio

Offline Rust multi-speaker separation and diarization for mono 16 kHz recordings. It leaves the existing Micro speech-recognition assembly filter and weights untouched.

Given a single mono recording, Micro Studio discovers **1 to 16 speakers** automatically (even when everyone starts talking at once with zero solo turns), separates each person onto their own lossless-sum WAV track, writes a standard **`diarization.rttm`** timeline, and generates an interactive **listen.html** mixer.

- **[Separate individual speakers (v4)](speakers.md)** — setup (`95 MB` compact INT8 + PLDA/VBx bundle in [`v4-models.sha256`](v4-models.sha256), or original FP32), CLI usage, pure-Rust PLDA/VBx + surgical overlap-only separation.
- **[Held-out separation benchmarks](benchmark.md)** — `holdout-01` (`30/30` voices improved, `12/12` exact counts, `+16.75 dB` median overlap gain) and sealed unseen all-English [`holdout-02`](tests/heldout2/protocol.md) (`30/30` voices improved, `12/12` exact counts, **`+17.34 dB`** median overlap gain).
- **[Diarization & Whisper cpWER benchmarks](diarization-benchmark.md)** — real meetings (ICSI `Bdb001` + `pyannote_sample`) and overlapping speech with Whisper / WhisperX.
- **[Standard corpora & cost-performance Pareto](common-benchmarks.md)** — AMI-SDM, VoxConverse, head-to-head Nemotron-3 INT8, and `$/audio-hour` Pareto comparisons.

## Headline results (v4 — 95 MB compact INT8 bundle)

![Micro Studio v4 vs WhisperX and Whisper bar chart](../assets/studio-bars.png)

![Micro Studio v4 scorecard](../assets/studio-scorecard.png)

| Benchmark | Micro Studio v4 (`95 MB` INT8, CPU) | Baseline / Comparison |
| --- | --- | --- |
| **40C3 `holdout-01` (30 voices, 12 mixes)** | **30/30** improved · **12/12** exact counts · **+16.75 dB** median overlap SI-SDR (`15.77%` DER) | v3 (`327 MB`): `+16.74 dB` (`503 s` → `438 s`) |
| **40C3 sealed `holdout-02` (30 EN voices, 12 mixes)** | **30/30** improved · **12/12** exact counts · **+17.34 dB** median overlap SI-SDR (`414 s`) | v3 (`327 MB`): `+16.55 dB` (`517 s`) · v1: `+8.58 dB` |
| **40C3 Whisper `large-v3-turbo` cpWER (8 EN mixes)** | **13.66%** (**91.48%** overlap word recall) | WhisperX-style: 65.50% · Raw Whisper: 80.91% |
| **AMI-SDM `test` (16 meetings, 45 s) strict DER** | **18.73%** (`15.19%` `c=0.25`) · **`0.368×` RTF** · **`$0.0055/hr`** (`CX32`) | Beats Nemotron-3 INT8 (`25.16%` same clips, `$0.006/hr` GPU), community-1 (`19.9%`), Sortformer (`21.4%`), Nova-3 (`29.0%`) |
| **VoxConverse `test` (22 files) strict DER** | **10.96%** (**5.84%** `≤6` spk) · **`0.143×` RTF** · **`$0.0021/hr`** (`CX32`) · **`190 MB` med RSS** | Beats community-1 (`11.2%`) at `1/124th` Nova-3's cost while outputting isolated WAV stems |
| **Real meetings (ICSI `Bdb001` + sample) strict DER** | **18.29%** (`0.73×` RTF, `3.6×` faster than v3) · **28.61%** ICSI cpWER | WhisperX-style ICSI cpWER: 43.51% · Raw Whisper: 92.40% |

![Performance vs Cost Pareto frontier on AMI-SDM and VoxConverse](../assets/pareto-performance-cost.png)

Every multi-speaker run reconstructs the original input PCM16 **sample for sample** (`0` mismatches across `5,980,800` benchmark samples across `holdout-01` and `holdout-02`).

## Quick start (individual speakers)

See [speakers.md](speakers.md) to download and SHA-256-verify the five speaker models (`speakers.sha256`), then:

```sh
export ORT_DYLIB_PATH="/path/to/libonnxruntime.dylib"
cargo build --release --locked
target/release/micro-studio speakers meeting.wav out/take models auto
```

This writes `speaker-1.wav` … `speaker-N.wav`, `background.wav`, `original.wav`, `diarization.rttm`, and an interactive `listen.html` (for recordings up to five minutes; use `micro-studio clip out/take 10 25 out/excerpt.html` for longer files).

## Closest-voice mode

The original two-model closest-voice mode remains available when you only want foreground voice vs. other speech vs. background noise.

Open the generated **listen.html**. Play, then press **A** for the original, **B** for the mix or **C** for the processed voice. The mix starts with the main voice soloed. **All at 0 dB** restores the original. **Lift quiet solos** boosts quiet tracks for inspection without changing the WAVs. Point at the spectrum to read time, frequency and level.

| File | Contents |
| --- | --- |
| voice.wav | Estimated closest speaker, original gain |
| others.wav | Speech detected in the remainder, all other people together |
| noise.wav | Everything left, including room sound and any missed speech |
| studio.wav | Separate listening copy with low-cut, presence EQ, compression and peak control |
| original.wav | Input PCM samples |

Only the first three tracks belong in the sum. They reconstruct the original sample for sample at unity gain.

### Run closest-voice mode locally

Use Rust 1.92 or newer and a CPU [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases) shared library with API 24 or newer. Set `ORT_DYLIB_PATH` to its absolute path. No Python runtime is required.

Download the two closest-voice models once and verify them against `models.sha256`:

```sh
mkdir -p models
curl -fL https://raw.githubusercontent.com/Ground-State-Foundry/nearfield/6cf7da486b225a6e926b58b08c4f2ee837f39d50/src/nearfield/nearfield-v2.3-best.onnx -o models/nearfield-best.onnx
curl -fL https://raw.githubusercontent.com/Xiaobin-Rong/gtcrn/502ebfab64da7c4a9af78dcb9c6ceef1ebb01c73/stream/onnx_models/gtcrn_simple.onnx -o models/gtcrn_simple.onnx
(cd models && shasum -a 256 -c ../models.sha256)
cargo run --release --locked -- input.wav out/take models
target/release/micro-studio clip out/take 1.5 9.5 out/excerpt.html
```

1. [Nearfield Best v2.3](https://github.com/Ground-State-Foundry/nearfield/tree/v2.3.1) estimates the closest voice (257 complex frequency bins every 8 ms, 32 ms Hann windows, 48 ms look-ahead).
2. A soft time-frequency mask preserves recorded phase on dominant bins and complex network estimates during overlap, followed by a five-bin leakage recovery pass.
3. [GTCRN](https://github.com/Xiaobin-Rong/gtcrn/tree/502ebfab64da7c4a9af78dcb9c6ceef1ebb01c73) isolates speech in the remainder (16 ms hop, up to 16× temporary gain), and integer subtraction assigns the exact residual to `noise.wav`.
4. `studio.wav` adds a 65 Hz high-pass, broad 1.8 dB presence boost around 3.1 kHz, level matching, and a soft limiter.

The two closest-voice ONNX files total 3,089,502 bytes. Nearfield is copyright 2026 Ground State Foundry, Apache 2.0. GTCRN is copyright 2024 Rong Xiaobin, MIT. On macOS, CPU execution is requested explicitly because Core ML rejects a slice op in the graph under `ort` 2.0.0-rc.15 / ONNX Runtime 1.32.0.

## Unit & protocol tests

```sh
cargo test --release --locked
```

Runs 44 tests covering FFT/overlap-add, pure-Rust Cholesky/Jacobi PLDA/VBx clustering, silence-invariant WeSpeaker CMN, simultaneous cannot-link clustering, delayed echo rejection, optimal partial bipartite assignment, 3-source alignment, interior crossfading, cross-stem RTTM diarization, and the `holdout-01` & `holdout-02` protocol/scorer invariants.
