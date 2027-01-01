# One track per speaker

Micro Studio v3 processes a mono 16 kHz PCM16 WAV offline on CPU. It discovers **1 to 16 speakers** automatically (or uses manual reference clips), writes one aligned WAV per speaker, a lossless-sum `background.wav`, `original.wav`, a standard **`diarization.rttm`** timeline, and an interactive **`listen.html`** mixer for recordings up to five minutes.

## Setup

Use Rust 1.92+ and a CPU [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases) shared library (API 24+, set `ORT_DYLIB_PATH`). Run these commands from `studio/`:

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

## Architecture (v3)

1. **Mix-level timeline & far-field gain (`diarize.rs`)**: Computes a uniform recording-level headroom-clamped gain (`compute_recording_gain`, exact `1.0` for close-mic audio, up to `20×` for quiet far-field meetings) and runs [pyannote segmentation](https://huggingface.co/FredrikKarlssonSpeech/pyannote-speaker-diarization-onnx) once across the mix to classify every 4-second window (`STRIDE = 2 s`) as `Silent`, `CleanSolo`, `CleanTurnSwitch`, or `Overlap`.
2. **Overlap-gated blind speaker discovery (`discover.rs`)**:
   - Harvests clean solo turns directly with zero MossFormer2 calls when uncontested.
   - On `Overlap` windows (or when solo turns are scarce/simultaneous-start), runs Pass-1 [MossFormer2 SS](https://huggingface.co/connlark/mossformer2-ss-16k-onnx) and recursive Level-2 residual mining (`x - s_clean`) to extract pure single-speaker fragments even when everyone starts speaking at once.
   - Filters fragments with pyannote solo/overlap purity, FFT lagged echo/bleed rejection (`0..150 ms`), adaptive noise-floor gating, and pause-aware half-split verification.
   - Extracts **silence-immune WeSpeaker embeddings** (skipping dead frames before log-mel CMN) and clusters with **simultaneous-speech cannot-link agglomerative clustering** (`MAX_SPEAKERS = 16`), building purity-weighted voiceprint prototypes.
   - Caches Pass-1 MossFormer2 outputs and ONNX sessions so unmixing never duplicates work.
3. **Overlap-gated multi-speaker unmixing (`unmix.rs`)**:
   - `Silent` windows emit zeros directly; `CleanSolo` routes via WeSpeaker (with half-window consistency fallback to MossFormer2 if uncertain); `CleanTurnSwitch` crossfades cleanly at quiet turn boundaries.
   - `Overlap` windows run MossFormer2 with **exact optimal partial bipartite assignment** (top-`S` pruned for up to 16 speakers), iterative 3+ speaker peeling, cyclic 2-speaker refinement (skipping Pass 3b when residual `< 1.5%`), **joint N-source least-squares alignment**, and **50%-overlap interior crossfading** that discards 0.5 s block edges.
   - If only one speaker is found or enrolled, the [Scicom CPU voice isolator](https://huggingface.co/Scicom-intl/voice-isolator-cpu) extracts that voice causally.
4. **Exact lossless PCM accounting & built-in RTTM (`diarize.rs`, `speakers.rs`)**:
   - Each speaker track is quantized to PCM16 and `background.wav` is the exact integer remainder, so summing all stems reconstructs `original.wav` sample for sample (`0` mismatches).
   - Built-in cross-stem arbitrated neural VAD scores each separated stem against the mix timeline and writes `diarization.rttm`.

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
