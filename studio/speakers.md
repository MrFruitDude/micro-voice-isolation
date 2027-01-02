# One track per speaker

Micro Studio v4 processes a mono 16 kHz PCM16 WAV offline on CPU. It discovers **1 to 16 speakers** automatically (or uses manual reference clips), writes one aligned WAV per speaker, a lossless-sum `background.wav`, `original.wav`, a standard **`diarization.rttm`** timeline, and an interactive **`listen.html`** mixer for recordings up to five minutes.

## Compact v4 INT8 setup (`95 MB` total — recommended)

Use Rust 1.92+ and a CPU [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases) shared library (API 24+, set `ORT_DYLIB_PATH`). Micro Studio automatically prefers the `95 MB` INT8 + PLDA/VBx model bundle (3.4× smaller than FP32, `8.2 MB` active on non-overlapping recordings, and 5× faster on standard meetings) and falls back seamlessly to FP32 models when INT8 files are absent:

```sh
mkdir -p models
# 1. INT8 pyannote segmentation (1.5 MB) & WeSpeaker embedding (6.4 MB)
base=https://huggingface.co/FredrikKarlssonSpeech/pyannote-speaker-diarization-onnx/resolve/0a7a3bf63c16c6718a7411a3e3fe01598fc46550
curl -fL "$base/segmentation/model_int8.onnx" -o models/segmentation_int8.onnx
curl -fL "$base/embedding/model_int8.onnx" -o models/embedding_int8.onnx
# 2. Official PLDA + x-vector transforms (262 KB, CC BY 4.0)
base=https://huggingface.co/grikdotnet/Pyannote-Community-1-PLDA-VBx/resolve/main
curl -fL "$base/plda.npz" -o models/plda.npz
curl -fL "$base/xvec_transform.npz" -o models/xvec_transform.npz
# 3. GTCRN 1-speaker speech extractor (523 KB, MIT)
curl -fL https://raw.githubusercontent.com/Xiaobin-Rong/gtcrn/502ebfab64da7c4a9af78dcb9c6ceef1ebb01c73/stream/onnx_models/gtcrn_simple.onnx -o models/gtcrn_simple.onnx
# 4. MossFormer2 SS 16k (download FP32 or quantize MatMul/Gemm to QInt8 -> 86 MB zero-loss)
curl -fL https://huggingface.co/connlark/mossformer2-ss-16k-onnx/resolve/06c4a9c5ef79968986f4ac999347e47f362652f4/mossformer2-ss-16k.onnx -o models/mossformer2-ss-16k.onnx
cargo build --release --locked
```

Optional: dynamically quantize `mossformer2-ss-16k.onnx` MatMul/Gemm layers to `QInt8` (`mossformer2_int8_matmul.onnx`, `86 MB`, `±0.01 dB` zero-loss, `20%` faster) and verify the full `95 MB` bundle against [`v4-models.sha256`](v4-models.sha256).

### Original FP32 setup (`speakers.sha256`)

```sh
mkdir -p models
base=https://huggingface.co/Scicom-intl/voice-isolator-cpu/resolve/e5799ee4a33539658cc349a6d1b063694e382e87
for f in enroll step; do
  curl -fL "$base/$f.onnx" -o "models/$f.onnx"
done
base=https://huggingface.co/FredrikKarlssonSpeech/pyannote-speaker-diarization-onnx/resolve/0a7a3bf63c16c6718a7411a3e3fe01598fc46550
for f in segmentation embedding; do
  curl -fL "$base/$f/model.onnx" -o "models/$f.onnx"
done
base=https://huggingface.co/connlark/mossformer2-ss-16k-onnx/resolve/06c4a9c5ef79968986f4ac999347e47f362652f4
curl -fL "$base/mossformer2-ss-16k.onnx" -o models/mossformer2-ss-16k.onnx
(cd models && shasum -a 256 -c ../speakers.sha256)
cargo build --release --locked
```

## Usage

Choose a fresh output directory for each recording:

```sh
# Automatic discovery (1–16 speakers, works even with zero solo turns)
target/release/micro-studio speakers meeting.wav out/auto models auto

# Select a passage in seconds for each voice, in desired track order
target/release/micro-studio speakers meeting.wav out/picks models 0.2:3.7 6.5:10.5

# Or supply independent reference WAVs of each speaker
target/release/micro-studio speakers meeting.wav out/voices models a.wav b.wav c.wav

# Make a shorter listening page from exported WAVs
target/release/micro-studio clip out/voices 10 20 out/overlap.html
```

Open **listen.html**. Press play, then **Solo** or **Mute** each voice in sync across the 16-color speaker palette. **All at 0 dB** restores the exact original sum. Every track has its own WAV download, and `diarization.rttm` gives standard speaker turn timestamps (`SPEAKER ...`) ready for `pyannote.metrics` or downstream ASR.

## Architecture (v4)

1. **Pure-Rust PLDA/VBx diarization (`vbx.rs`, `8.2 MB` INT8, `0.046× RTF`)**: Applies headroom-clamped far-field gain (`compute_recording_gain`), runs 10 s sliding `segmentation_int8.onnx` + `embedding_int8.onnx`, and clusters speakers with a zero-dependency pure-Rust Cholesky/Jacobi PLDA transform (`plda.npz`, `xvec_transform.npz`) and 20-iteration VBx HMM (`fa=0.30, fb=4.0, d=0.70`), emitting frame-level speaker masks and voiceprint prototypes (`1..16` speakers).
2. **Surgical overlap-only separation (`unmix.rs`)**:
   - On standard meetings & broadcast audio (when VBx has abundant solo observations), clean solo frames route directly to their speaker WAV with smooth 20 ms raised-cosine fades (**0 MossFormer2 calls, 0 solo distortion, `190 MB` median RSS**).
   - `MossFormer2` (`mossformer2_int8_matmul.onnx` `86 MB` preferred, lazy-loaded!) runs **only** on contiguous overlapping spans (`±0.5 s` context), cutting AMI-SDM runtime `5.1×` (`1.86× → 0.37× RTF`) and VoxConverse runtime `5.7×` (`0.82× → 0.14× RTF`).
   - Single-speaker recordings use `gtcrn_simple.onnx` (`523 KB`) instead of loading `81 MB` `step.onnx`.
3. **Dense-overlap blind discovery fallback (`discover.rs`)**: When raw-mix VBx lacks solo turns (zero-solo simultaneous starts, buried quiet/short-turn voices, or heavy overlap with scarce solo data), Micro Studio seamlessly invokes Pass-1/Level-2 blind MossFormer2 discovery, echo/bleed verification, silence-immune WeSpeaker CMN, simultaneous cannot-link clustering, exact optimal partial bipartite assignment, iterative 3+ speaker peeling, and joint N-source least-squares alignment.
4. **Exact lossless PCM accounting & built-in RTTM (`diarize.rs`, `speakers.rs`)**:
   - Each speaker track is quantized to PCM16 and `noise.wav` is the exact integer remainder, reconstructing `original.wav` sample for sample (`0` mismatches).
   - Standard `diarization.rttm` is written directly from the VBx timeline (or cross-stem arbitrated neural VAD on blind-discovery runs).

## Licenses & model attribution

The Scicom graphs and Alibaba Speech Lab's MossFormer2 SS model (ONNX export by connlark) use **Apache 2.0**. The pyannote Community-1 segmentation and WeSpeaker models are ONNX conversions by Fredrik Karlsson Speech under **[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)**. Download the graphs separately and verify the unmodified files using [speakers.sha256](speakers.sha256). No model weights or audio files are committed to this repository.

## Development tests

Use the [held-out benchmarks](benchmark.md) (`holdout-01` and sealed `holdout-02`) for formal evaluation. [The three-person development test](tests/people.rs) mixes three dry voices with low background noise and verifies exact reconstruction, solo routing, finite three-way scores, and SI-SDR gains overall and during overlap:

```sh
export STUDIO_MODELS="$PWD/models" STUDIO_TEST_DIR="$PWD/out/three-person" STUDIO_AUTO=1
export STUDIO_A="$PWD/a.wav" STUDIO_B="$PWD/b.wav" STUDIO_C="$PWD/c.wav"
export STUDIO_REF_A="$PWD/other-a.wav" STUDIO_REF_B="$PWD/other-b.wav" STUDIO_REF_C="$PWD/other-c.wav"
cargo test --release --locked --test people -- --ignored --nocapture
```
