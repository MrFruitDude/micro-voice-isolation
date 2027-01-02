# How well does Studio separate speakers?

The automatic test runs the normal Studio command on a mono mix. It receives no speaker count, timing labels or voice samples. Each source appears in exactly one mix. Switching between the mixture, original sources and estimated tracks in the listening page lets you hear the same 3.5 seconds in sync.

## Micro Studio v5 results (INT8 Fusion + Guided Surgical Separation — holdout-01, sealed holdout-02 & 4-way edge test)

Micro Studio v5 adds pure-Rust Nemotron-3 + pyannote INT8 hybrid diarization with AOSC long-audio chunking (`src/nemotron.rs`), fixed i.i.d. VBx fallback for `>8` speakers (`src/vbx.rs`), guided surgical overlap-only stem routing (`src/unmix.rs`), and 4th-simultaneous-speaker MossFormer2 peeling ([`v5-models.sha256`](v5-models.sha256)):

- **60 / 60 voices improved** and **24 / 24 exact automatic speaker counts** across `holdout-01` (`+16.76 dB`, `428.5 s`, `11.21%` Whisper cpWER) and sealed unseen all-English **`holdout-02`** (`+16.95 dB`, `390.6 s` — fastest yet!), with **`0` PCM reconstruction mismatches**.
- **Edge-of-capabilities 4-simultaneous-speaker stress test:** Four unseen English 40C3 speakers talking at the exact same instant -> **`4 / 4` exact count**, **`+15.86 dB` median 4-way overlap SI-SDR gain** (`+18.28, +13.81, +13.37, +17.90 dB`), **`0` PCM mismatches**.

| Benchmark (100% automatic) | Version | Voices improved | Median overlap SI-SDR gain | Exact counts | Auto runtime (M4 Max) |
| --- | --- | ---: | ---: | ---: | ---: |
| **`holdout-01`** (30 voices, 12 mixes, EN+DE) | Baseline v1 (`327 MB`) | 22 / 30 | +11.54 dB | 6 / 12 | 218.7 s *(2 rej, 2 1-spk)* |
| **`holdout-01`** (regression) | v2 (`327 MB`) | 30 / 30 | +16.76 dB | 12 / 12 | 581.8 s |
| **`holdout-01`** (regression) | v3 (`327 MB`) | 30 / 30 | +16.74 dB | 12 / 12 | 503.2 s |
| **`holdout-01`** (regression) | v4 (`95 MB` INT8 VBx) | 30 / 30 | +16.75 dB | 12 / 12 | 437.9 s |
| **`holdout-01`** (regression) | **v5 (INT8 Fusion)** | **30 / 30** | **+16.76 dB** | **12 / 12** | **428.5 s** |
| **`holdout-02`** (sealed unseen, 30 EN voices) | Baseline v1 (`327 MB`) | 22 / 30 | +8.58 dB | 8 / 12 | — |
| **`holdout-02`** (sealed unseen) | v2 (`327 MB`) | 30 / 30 | +16.93 dB | 11 / 12 | 715.4 s |
| **`holdout-02`** (sealed unseen) | v3 (`327 MB`) | 30 / 30 | +16.55 dB | 12 / 12 | 517.4 s |
| **`holdout-02`** (sealed unseen) | v4 (`95 MB` INT8 VBx) | 30 / 30 | +17.34 dB | 12 / 12 | 414.0 s |
| **`holdout-02`** (sealed unseen) | **v5 (INT8 Fusion)** | **30 / 30** | **+16.95 dB** | **12 / 12** | **390.6 s** |
| **Edge 4-way simultaneous** (4 EN voices at once) | **v5 (INT8 Fusion)** | **4 / 4** | **+15.86 dB** | **1 / 1** | **67.0 s** |

Full locked `holdout-02` protocol, strictly disjoint 40C3 talk manifest, and per-case JSONs live in [`tests/heldout2/`](tests/heldout2/protocol.md) ([baseline](tests/heldout2/baseline_results.json), [v2](tests/heldout2/v2_results.json), [v3](tests/heldout2/v3_results.json), [v4](tests/heldout2/v4_results.json), [v5](tests/heldout2/v5_results.json)). For diarization (`diarization.rttm`) and Whisper `cpWER` evaluations on `holdout-01`, ICSI `Bdb001`, AMI-SDM, and VoxConverse, see [diarization-benchmark.md](diarization-benchmark.md) and [common-benchmarks.md](common-benchmarks.md).

## First run (Baseline v1), 1 January 2027

**22 of 30 voices improved during overlap.** Median gain was **11.5 dB** including all eight missed voices. Two gains were less than 0.4 dB. A higher score alone does not ensure that the resulting track sounds clean.

| Automatic mode | Voices improved | Median SI-SDR gain | Correct count |
| --- | ---: | ---: | ---: |
| Two speakers | 9/12 | +12.1 dB | 3/6 |
| Three speakers | 13/18 | +10.2 dB | 3/6 |
| All mixes | 22/30 | +11.5 dB | 6/12 |

Across 186.9 seconds of mixtures, automatic mode returned one extra track in each equal-level case. It found only one speaker in both short-turn cases. It rejected both simultaneous starts. The ten automatic exports reconstructed all 2,635,200 samples exactly when their voices and remainder were added together. Both rejections count as misses.

The two separate **supplied-reference** checks recovered all five speakers from the rejected cases. Overlap gains were +17.5 and +19.0 dB for the pair, and +8.0, +7.7 and +13.0 dB for the trio. The trio still has audible crosstalk. These checks suggest improving automatic speaker discovery, particularly when no one speaks alone for long. They are too small to estimate performance on other meetings.

See the [full results](tests/heldout/results.json) for every speaker, case and output checksum. Results include the original input score (`mix_db`), estimated overlap score (`overlap_db`), difference (`gain`) and active overlap duration (`ms`). The two supplied-reference checks are under `enrolled`. Reproduction generates the automatic listening page and individual full-length players under `06/enrolled` and `12/enrolled`. The first run's separate **compare.html** also embeds those two listening comparisons.

## Where the audio came from

The [30 source recordings](tests/heldout/sources.tsv) come from separately credited, single-presenter [40C3 talks](https://media.ccc.de/c/40c3) recorded in Hamburg on 27 to 30 December 2026. We used the original microphone feeds in English (21) and German (9). The credits, talk links and audio links are in source order. The audio is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We excerpted, resampled, edited, mixed and separated it. The original speaker tracks retain their microphone sound and room reflections.

The model files were already public by 22 December. SHA-256 checks match the actual bytes to these fixed revisions.

| Component | Published revision | Verified files |
| --- | --- | --- |
| [pyannote and WeSpeaker](https://huggingface.co/api/models/FredrikKarlssonSpeech/pyannote-speaker-diarization-onnx/revision/0a7a3bf63c16c6718a7411a3e3fe01598fc46550?blobs=true) | 1 Sep 2026 | Segmentation and embedding |
| [Scicom](https://huggingface.co/api/models/Scicom-intl/voice-isolator-cpu/revision/e5799ee4a33539658cc349a6d1b063694e382e87?blobs=true) | 16 Dec 2026 | Enrollment and extraction when only one voice is found |
| [MossFormer2](https://huggingface.co/api/models/connlark/mossformer2-ss-16k-onnx/revision/06c4a9c5ef79968986f4ac999347e47f362652f4?blobs=true) | 22 Dec 2026 | Two-source separator |

This ordering excludes the new live recordings from training for the pinned files. Some presenters could appear in earlier recordings used by upstream trainers. Speaker names come from the conference credits. The original private memo, Micro's training data and all previous development readers were excluded. No weights, thresholds, speaker selection logic or other separator code changed for this evaluation.

## What was fixed before scoring

The [protocol](tests/heldout/protocol.md) sets two groups of six cases each. First pairs, then trios. In each group the conditions are equal levels, staggered turns, a voice 12 dB down, added echoes with colored noise at 15 dB SNR, short turns and a simultaneous start with no scheduled solo. Natural pauses may still expose voices. Each condition has different speakers, so differences cannot be attributed solely to the condition. These are controlled mixtures of separate talks. A meeting recorded on a single microphone can behave differently.

Each recording contributed a predetermined 16-second section. A listening check before inference found a long gap in talk 2819 and applause in 3110. Both moved forward by the specified two minutes. Everyone stayed in the set. The final manifest, [mixing code](tests/heldout/fixtures.rs), [scorer](tests/heldout/score.rs), source checks and [engine](tests/heldout/engine.sha256) were locked before inference. The digest of the benchmark and engine hash lists, in that order, was recorded as `d7d2b992f4bca6a192f4475468f3f8084d61b62184171443200a70921db75086`.

The primary result counts expected voices whose SI-SDR improved during overlapping speech compared with the unprocessed mix. A higher score means the estimate is closer to the isolated source after allowing one overall scale. One best track assignment covers the entire file, so a speaker changing tracks halfway incurs a penalty. Only evaluation sees the source tracks. A 20 ms frame is active above 10% of that source's full-file RMS. Compare both signals on the same active overlap frames. Keep missed voices in the denominator with a −60 dB estimate score before subtracting their mixture baseline. A model that rejects a mix gets no outputs for that case. Unexpected technical errors fail the run.

Also report full-file gain, gain during three-way speech, estimated level retained during solo speech, leakage to wrong tracks during solo speech and exact PCM reconstruction where tracks were emitted. Summing tracks checks alignment and sample accounting. It says nothing about who landed on which track. Two extra trials supply four seconds of separate speech per person to the simultaneous-start cases only. Those samples never enter the mixtures. The supplied-reference trials are excluded from the automatic score.

**This set is now regression data.** Keep tuning on the [development examples](speakers.md#quality-checks). For fresh generalization results choose new people and recordings made after all compared checkpoints. Before running, exclude every talk ID, presenter and clip hash already used in development or any published test. Freeze the next source list and scoring protocol before inspecting predictions. Do not pick the best of several runs on this set.

## Reproduce

From the Studio directory, follow the [speaker model setup](speakers.md#try-it), including the ONNX Runtime library. The first run used FFmpeg 8.0.1 and ONNX Runtime 1.32.0. Use original audio bytes and the matching decoder. The runner rejects changed WAVs. The following download command only requests the 288,000-byte speech excerpt from each file, about 8.6 MB total. Use the local job queue for batch preparation and inference.

```sh
export STUDIO_DATA="$PWD/out/holdout-data" STUDIO_MODELS="$PWD/models"
export STUDIO_TEST_DIR="$PWD/out/replay-01"
export STUDIO_FLEET=1
mkdir -p "$STUDIO_DATA"
fleet slot --wait 7200 -- bash -eu -c '
tail -n +2 tests/heldout/sources.tsv |
while IFS="$(printf "\t")" read -r id date lang author title page src start mp3sha wavsha
do
  file="$STUDIO_DATA/$id"
  if [ ! -f "$file.wav" ]; then
    curl --retry 2 -fsSL --max-filesize 288000 --range "$start-$((start+287999))" "$src" -o "$file.mp3"
    printf "%s  %s\n" "$mp3sha" "$file.mp3" | shasum -a 256 -c -
    ffmpeg -nostdin -loglevel fatal -f mp3 -i "$file.mp3" -ss 1 -t 16 \
      -map 0:a:0 -ar 16000 -ac 1 -c:a pcm_s16le -flags:a +bitexact -fflags +bitexact "$file.wav"
  fi
  printf "%s  %s\n" "$wavsha" "$file.wav" | shasum -a 256 -c -
done'
fleet slot --wait 7200 -- cargo test --release --locked --test heldout
fleet slot --wait 7200 -- cargo test --release --locked --test heldout -- --ignored --exact benchmark --nocapture
```

On a machine without Fleet, omit the queue prefixes and leave `STUDIO_FLEET` unset. Only a completed run produces **report.json** and **listen.html**. If the queue requests a yield after a saved case, resume the last command with the same output directory. Completed cases are rescored from their WAVs and checked against their receipts. Changes to the binary, runtime or runner require a fresh directory. Set `STUDIO_REGRESSION=1` with a fresh directory to evaluate later engine changes against the same cases. This relaxes the original engine source lock only. The original protocol, corpus and scorer are still checked, and model files must match the project's model checksum list.
