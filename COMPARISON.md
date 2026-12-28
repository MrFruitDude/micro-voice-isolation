# Micro beside other open-source filters

![Bar charts of word error and processor load for Micro, eight other filters and no filter](assets/comparison.png)

**In real meetings with other people talking, `micro-32` and Nearfield Fast are level, and no other filter tested was better than either. Micro needs about a thousandth of the processor load.** This is our own test, on 25 December 2026. Please check it.

> **Corrected on 25 December 2026.** The first version of this page used only the ICSI meetings and said `micro-32` had the lowest word error. On a second set of meetings, AMI, Nearfield Fast is ahead. Both sets are here now, and VoxLock has been added.

> **Since version 0.2.0** there is a new `micro-128`. It is not in these tables: both sets of meetings helped to choose it, so its score here would flatter it. It has its own test on [459 other clips](README.md#real-meetings). `micro-32` and `micro-64` have not changed.

## Word error

172 clips from real meetings, 9,000 words: 100 from the ICSI corpus (49 people) and 72 from the AMI corpus (72 meetings). Each clip follows one person's headset microphone while others talk in the same room. "Added" is mostly other people's speech. Lower is better. Brackets are 95% intervals that resample people (ICSI) and meetings (AMI). The recognizer is Parakeet TDT 0.6B v2.

| | Word error | Wrong | Missed | Added | Against `micro-32` | ICSI | AMI |
|---|---:|---:|---:|---:|---:|---:|---:|
| **micro-32** | **22.4%** | 3.6 | 5.6 | **13.2** | | **16.4%** | 30.5% |
| **Nearfield Fast** | **23.2%** | 3.6 | 5.3 | 14.4 | +0.8 [-5.7, +6.4] | 25.2% | **20.6%** |
| Scicom CPU † | 27.6% | 4.3 | 5.4 | 17.9 | +5.1 [-1.4, +10.9] | 29.7% | 24.7% |
| micro-128 of 0.1 | 30.6% | 4.0 | 5.7 | 20.9 | +8.2 [+4.3, +12.8] | 30.5% | 30.8% |
| Nearfield Best | 31.7% | 4.1 | 4.7 | 22.9 | +9.3 [+2.4, +15.5] | 34.3% | 28.2% |
| VoxLock † | 34.8% | 4.9 | 5.3 | 24.5 | +12.3 [+5.2, +19.3] | 39.0% | 29.2% |
| micro-64 | 34.9% | 4.4 | 5.1 | 25.4 | +12.5 [+8.4, +17.2] | 35.1% | 34.7% |
| DeepFilterNet3 * | 43.7% | 5.1 | 9.1 | 29.5 | +21.3 [+15.0, +28.5] | 29.7% | 62.4% |
| RNNoise * | 57.4% | 5.3 | 5.1 | 47.0 | +35.0 [+26.0, +45.1] | 54.0% | 61.9% |
| DTLN * | 58.6% | 5.6 | 4.6 | 48.4 | +36.2 [+27.7, +46.3] | 51.2% | 68.5% |
| GTCRN * | 69.1% | 6.3 | 3.8 | 59.0 | +46.7 [+37.1, +57.3] | 66.4% | 72.7% |
| WebRTC noise suppression * | 85.3% | 6.6 | 3.6 | 75.2 | +62.9 [+51.8, +75.3] | 82.8% | 88.7% |
| No filter | 99.0% | 7.3 | 3.5 | 88.2 | +76.6 [+65.2, +89.1] | 93.6% | 106.2% |

\* Made to remove noise, not other people's voices. This test asks them for something they were not built to do.

† Trained on recordings from the AMI corpus, perhaps on some of these meetings, so their AMI column may be flattering.

**A second recognizer** heard the ICSI clips. With Whisper large-v3, `micro-32` gets 21.5% and Nearfield Fast 29.1%. The AMI clips were heard by Parakeet only.

**When only the wearer talks, no filter helps much.** On 15 such clips (1,349 words, ICSI) every filter lands between 6.5% and 8.0%, against 7.0% without one. No difference from `micro-32` is shown.

## Processor load

One live call per program, 100 ms packets at the speed of speech, on an Intel i5-8400. Median of two or three streams over 60 seconds.

| | Share of one core | Delay | Parameters |
|---|---:|---:|---:|
| **micro-32** | **0.021%** | 48 ms | 16,816 |
| micro-64 | 0.042% | 48 ms | 58,192 |
| micro-128 of 0.1 | 0.103% | 48 ms | 214,672 |
| WebRTC noise suppression | 0.135% | **16 ms** | no network |
| RNNoise | 3.5% | 30 ms | 2,888,225 |
| DTLN | 9.0% | 32 ms | 987,778 |
| GTCRN | 9.5% | 32 ms | 48,228 |
| DeepFilterNet3 | 14.5% | 40 ms | 2,134,646 |
| Nearfield Best | 20.1% | 80 ms | 627,818 |
| Nearfield Fast | 21.0% | 48 ms | 627,818 |
| Scicom CPU | 31.8% | 20 ms | 22,149,561 |
| VoxLock | 77.3% | 32 ms | 24,666,123 |

- Each filter runs in the engine its own project offers. Another engine could make some of them cheaper, so this compares programs, not designs.
- Delay counts everything a host must wait for, including the block of sound being collected.
- The machine was quieter than for the figures in the [README](README.md#sizes), so Micro's are a little lower here.

## Where Micro is weaker

- **On the AMI meetings Nearfield Fast is clearly better:** 9.9 points, 95% interval 0.4 to 22.6.
- **Its two larger sizes of version 0.1 do worse.** Nearfield Fast beats both.
- **Meetings are not phone calls.** The rooms are quiet, the microphones are headsets, and everybody speaks English.

VoxLock has a handicap here: it passes sound through until it has heard 3 seconds of speech, and these clips are short. On long calls it should do better.

## How it was done

- **Same sound for everyone.** Each clip went through Opus at 48 kbit/s once, then through each filter from a fresh start, then to the recognizer. One listen per clip.
- **No tuning.** `micro-32` was finished before these clips were chosen, and no filter's settings were changed. We have since used both sets to choose between newer versions of Micro, so they will not be a fair test for those.
- **The ICSI clips** were picked from the transcripts alone, by a rule fixed in advance. **The AMI clips** and their transcripts come from a public benchmark with a non-commercial licence, so the list is not included and the clips are only numbered.
- **Filters were checked against their own projects.** For example, RNNoise against the project's own demo program, DeepFilterNet3 against its released program, Nearfield against its whole-file function.
- **Scoring** is the same as everywhere here: see [METHOD.md](METHOD.md#testing).

| | Version | Settings |
|---|---|---|
| [Nearfield](https://github.com/Ground-State-Foundry/nearfield) Fast, Best | v2.3.1, `6cf7da4` | defaults, clean-up on, onnxruntime 1.32.0 |
| [Scicom CPU](https://huggingface.co/Scicom-intl/voice-isolator-cpu) | `e5799ee` | general 22M model, live enrollment, onnxruntime 1.32.0 |
| [VoxLock](https://github.com/arbazsiddiqui/voxlock) | 1.3.1, `ece71a2` | live mode, int8, defaults, onnxruntime 1.32.0 |
| [DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet) | `7b14b89` | defaults, no post-filter, its Rust engine |
| [DTLN](https://github.com/breizhn/DTLN) | `1de1f15` | its real-time script, onnxruntime 1.32.0 |
| [RNNoise](https://github.com/xiph/rnnoise) | `70f1d25` | defaults, full-size model |
| [GTCRN](https://github.com/Xiaobin-Rong/gtcrn) | `502ebfa` | DNS3 weights, streaming model, onnxruntime 1.32.0 |
| [WebRTC](https://gitlab.freedesktop.org/pulseaudio/webrtc-audio-processing) | v2.1, `846fe90` | noise suppression only, level High |
| Parakeet TDT 0.6B v2 | `c00e387` | NeMo 3.1.0, defaults, whole clips |
| Whisper large-v3 | `Systran/faster-whisper-large-v3`, `edaa852` | faster-whisper 1.2.1, int8, beam 1 |

**Left out.** FastEnhancer's authors say the licence of its weights is unclear. Commercial filters are left out because vendor terms restrict publishing such comparisons.

## Check it yourself

Counts for every clip and filter: [real-meetings-172.csv](results/real-meetings-172.csv) is the main table, [real-meetings-115.csv](results/real-meetings-115.csv) adds the ICSI clips with only the wearer, and [real-meetings-115-whisper.csv](results/real-meetings-115-whisper.csv) has the second recognizer. The ICSI clips can be rebuilt, to score any filter that reads 16 kHz PCM16 on stdin and writes the same number of samples:

```sh
python benchmark/score.py table results/real-meetings-172.csv --vs micro-32
python benchmark/make_meetings.py data/meetings      # fetches 49 recordings, one after another
python benchmark/score.py run data/meetings --asr 'python benchmark/asr_whisper.py large-v3' \
  --filter micro-32='target/release/micro weights/micro-32.nfw' --filter mine='./my-filter'
```

**Credit.** The recordings come from the ICSI Meeting Corpus (Janin et al., ICASSP 2003) and the AMI Meeting Corpus (Carletta et al., 2005), both CC BY 4.0. The clips were cut and sent through Opus.
