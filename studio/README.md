# Micro Studio

Offline Rust multi-speaker separation and diarization for mono 16 kHz recordings. It leaves the existing Micro speech-recognition assembly filter and weights untouched.

Given a single mono recording, Micro Studio discovers **1 to 16 speakers** automatically (even when everyone starts talking at once with zero solo turns), separates each person onto their own lossless-sum WAV track, writes a standard **`diarization.rttm`** timeline, and generates an interactive **listen.html** mixer.

- **[Separate individual speakers (v5)](speakers.md)** — setup (hybrid Nemotron-3 + pyannote INT8 fusion in [`v5-models.sha256`](v5-models.sha256), compact `95 MB` PLDA/VBx fallback in [`v4-models.sha256`](v4-models.sha256), or original FP32), CLI usage, and guided surgical overlap-only separation.
- **[Held-out separation benchmarks](benchmark.md)** — `holdout-01` (`30/30` voices improved, `12/12` exact counts, `+16.76 dB` median overlap gain), sealed unseen all-English [`holdout-02`](tests/heldout2/protocol.md) (`30/30`, `12/12`, `+16.95 dB`), and 4-simultaneous-speaker edge stress test (`4/4` exact, `+15.86 dB`).
- **[Diarization & Whisper cpWER benchmarks](diarization-benchmark.md)** — real meetings (`9.33%` strict DER on ICSI `Bdb001` + `pyannote_sample`) and overlapping speech with Whisper / WhisperX (`11.21%` cpWER).
- **[Standard corpora & cost-performance Pareto](common-benchmarks.md)** — AMI-SDM (`15.06%`), VoxConverse (`5.07%`), head-to-head Nemotron-3 INT8, and `$/audio-hour` Pareto comparisons.

## Headline results (v5 — Hybrid INT8 Fusion + Guided Surgical Separation)

![Micro Studio v5 vs WhisperX and Whisper bar chart](../assets/studio-bars.png)

![Micro Studio v5 scorecard](../assets/studio-scorecard.png)

| Benchmark | Micro Studio v5 (INT8 Fusion, CPU) | Baseline / Comparison |
| --- | --- | --- |
| **VoxConverse `test` (22 files) strict DER** | **5.07%** (**4.10%** `≤6`, **5.92%** `>6`) · **21/22** exact · **`0.139×` RTF** · **`$0.0021/hr`** | Crushes Nova-3 (`8.1%`, `$0.26`), precision-2 (`8.5%`, `$0.125`), Scribe v3 (`8.5%`), DiariZen v2 (`9.1%`), community-1 (`11.2%`) |
| **AMI-SDM `test` (16 meetings, 45 s) strict DER** | **15.06%** (`12.00%` `c=0.25`) · **`0.272×` RTF** · **`$0.0041/hr`** (`CX32`) | Beats precision-2 (`15.6%`, `$0.125`), community-1 (`19.9%`), Sortformer (`21.4%`), AssemblyAI (`25.0%`), Nemotron-3 INT8 (`25.16%` same clips), Nova-3 (`29.0%`) |
| **Real meetings (ICSI `Bdb001` + sample) strict DER** | **9.33%** (`3/3` exact, **`0.25%` conf**, `0.65×` RTF) · **24.32%** ICSI cpWER | Cuts v4 DER in half (`18.29%` → `9.33%`) · WhisperX ICSI cpWER: 43.51% · Raw Whisper: 92.40% |
| **40C3 `holdout-01` (30 voices, 12 mixes)** | **30/30** improved · **12/12** exact · **+16.76 dB** SI-SDR · **11.21%** Whisper cpWER (`91.5%` ovl recall) | WhisperX cpWER: 65.50% · Raw Whisper: 80.91% |
| **40C3 sealed `holdout-02` (30 EN voices, 12 mixes)** | **30/30** improved · **12/12** exact · **+16.95 dB** SI-SDR (`390.6 s`) | v3: `+16.55 dB` (`517 s`) · v1: `+8.58 dB` |
| **4-simultaneous-speaker edge stress test** | **4/4** exact · **+15.86 dB** median 4-way overlap gain (`+13.4` to `+18.3 dB`) · **`0` PCM err** | All 4 speakers talking at the exact same instant, 100% automatic |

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

Runs 46 tests covering FFT/overlap-add, pure-Rust Nemotron-3 + pyannote fusion & AOSC cache compression, Cholesky/Jacobi PLDA/VBx clustering, silence-invariant WeSpeaker CMN, simultaneous cannot-link clustering, delayed echo rejection, optimal partial bipartite assignment, 3–4 source alignment, interior crossfading, cross-stem RTTM diarization, and the `holdout-01` & `holdout-02` protocol/scorer invariants.
