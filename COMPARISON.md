# Micro beside other open-source filters

![Bar charts of word error and processor load for Micro, seven other filters and no filter](assets/comparison.png)

**In real meetings with other people talking, `micro-32` had the lowest word error of the 11 filters tested, at about 0.02% of a processor core per call.** This is our own test, on 25 December 2026. Please check it.

## Word error

100 clips from real meetings, 49 people, 5,141 words. Each clip follows one person's headset microphone while others talk in the same room. "Added" is mostly other people's speech. Lower is better. Brackets are 95% intervals that resample people.

| | Word error | Wrong | Missed | Added | Against `micro-32` | Whisper large-v3 |
|---|---:|---:|---:|---:|---:|---:|
| **micro-32** | **16.4%** | **3.0** | 6.4 | **6.9** | | **21.5%** |
| Nearfield Fast | 25.2% | 3.3 | 4.6 | 17.4 | +8.9 [+3.7, +14.9] | 29.1% |
| Scicom CPU | 29.7% | 3.5 | 5.5 | 20.7 | +13.3 [+7.2, +20.9] | 31.4% |
| DeepFilterNet3 * | 29.7% | 4.8 | 7.8 | 17.1 | +13.4 [+5.7, +22.4] | 33.9% |
| micro-128 | 30.5% | 3.9 | 6.4 | 20.2 | +14.2 [+8.1, +21.8] | 31.7% |
| Nearfield Best | 34.3% | 4.0 | 4.9 | 25.5 | +17.9 [+11.0, +25.8] | 35.9% |
| micro-64 | 35.1% | 4.6 | 5.7 | 24.8 | +18.7 [+11.9, +26.8] | 34.8% |
| DTLN * | 51.2% | 5.6 | 5.5 | 40.1 | +34.8 [+22.4, +50.3] | 33.0% |
| RNNoise * | 54.0% | 5.0 | 5.4 | 43.7 | +37.6 [+23.9, +53.2] | 52.4% |
| GTCRN * | 66.4% | 6.6 | **4.1** | 55.6 | +50.0 [+36.1, +66.3] | 63.2% |
| WebRTC noise suppression * | 82.8% | 6.8 | 4.5 | 71.5 | +66.4 [+49.6, +86.0] | 65.4% |
| No filter | 93.6% | 7.5 | 4.5 | 81.6 | +77.2 [+59.8, +97.3] | 75.8% |

\* Made to remove noise, not other people's voices. This test asks them for something they were not built to do.

All columns but the last use Parakeet TDT 0.6B v2.

**When only the wearer talks, no filter helps much.** On 15 such clips (1,349 words) every filter lands between 6.5% and 8.0%, against 7.0% without one. No difference from `micro-32` is shown.

## Processor load

One live call per program, 100 ms packets at the speed of speech, on an Intel i5-8400. Median of two or three streams over 60 seconds.

| | Share of one core | Delay | Parameters |
|---|---:|---:|---:|
| **micro-32** | **0.021%** | 48 ms | 16,816 |
| micro-64 | 0.042% | 48 ms | 58,192 |
| micro-128 | 0.103% | 48 ms | 214,672 |
| WebRTC noise suppression | 0.135% | **16 ms** | no network |
| RNNoise | 3.5% | 30 ms | 2,888,225 |
| DTLN | 9.0% | 32 ms | 987,778 |
| GTCRN | 9.5% | 32 ms | 48,228 |
| DeepFilterNet3 | 14.5% | 40 ms | 2,134,646 |
| Nearfield Best | 20.1% | 80 ms | 627,818 |
| Nearfield Fast | 21.0% | 48 ms | 627,818 |
| Scicom CPU | 31.8% | 20 ms | 22,149,561 |

- Each filter runs in the engine its own project offers. Another engine could make some of them cheaper, so this compares programs, not designs.
- Delay counts everything a host must wait for, including the block of sound being collected.
- The machine was quieter than for the figures in the [README](README.md#sizes), so Micro's are a little lower here.

## Where Micro is weaker

- **It misses more of the person you want.** `micro-32` missed 6.4% of the wearer's words, Nearfield Fast 4.6%. Micro wins by adding far fewer words from others.
- **Its two larger sizes do not lead.** Nearfield Fast beats both.
- **Nearfield Fast is close on other recordings.** On a second set of real recordings, 77 dinner-party clips, `micro-32` led by only 2.5 points, and that lead came from a few clips. We leave that set out of the tables because its clip list has a non-commercial licence.
- **Meetings are not phone calls.** The rooms are quiet, the microphones are headsets, and everybody speaks English.

## How it was done

- **Same sound for everyone.** Each clip went through Opus at 48 kbit/s once, then through each filter from a fresh start, then to the recognizer. One listen per clip.
- **No tuning.** `micro-32` was finished before these clips were chosen, and no filter's settings were changed. The clips were picked from the transcripts alone, by a rule fixed in advance. We have since used them to choose between newer versions of Micro, so they will not be a fair test for those.
- **Filters were checked against their own projects.** For example, RNNoise against the project's own demo program, DeepFilterNet3 against its released program, Nearfield against its whole-file function.
- **Scoring** is the same as everywhere here: see [METHOD.md](METHOD.md#testing).

| | Version | Settings |
|---|---|---|
| [Nearfield](https://github.com/Ground-State-Foundry/nearfield) Fast, Best | v2.3.1, `6cf7da4` | defaults, clean-up on, onnxruntime 1.32.0 |
| [Scicom CPU](https://huggingface.co/Scicom-intl/voice-isolator-cpu) | `e5799ee` | general 22M model, live enrollment, onnxruntime 1.32.0 |
| [DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet) | `7b14b89` | defaults, no post-filter, its Rust engine |
| [DTLN](https://github.com/breizhn/DTLN) | `1de1f15` | its real-time script, onnxruntime 1.32.0 |
| [RNNoise](https://github.com/xiph/rnnoise) | `70f1d25` | defaults, full-size model |
| [GTCRN](https://github.com/Xiaobin-Rong/gtcrn) | `502ebfa` | DNS3 weights, streaming model, onnxruntime 1.32.0 |
| [WebRTC](https://gitlab.freedesktop.org/pulseaudio/webrtc-audio-processing) | v2.1, `846fe90` | noise suppression only, level High |
| Parakeet TDT 0.6B v2 | `c00e387` | NeMo 3.1.0, defaults, whole clips |
| Whisper large-v3 | `Systran/faster-whisper-large-v3`, `edaa852` | faster-whisper 1.2.1, int8, beam 1 |

**Left out.** VoxLock was tested too, but its meeting clips have not been scored yet. FastEnhancer's authors say the licence of its weights is unclear. Commercial filters are left out because vendor terms restrict publishing such comparisons.

## Check it yourself

Counts for every clip and filter are in [results/real-meetings-115.csv](results/real-meetings-115.csv) and [results/real-meetings-115-whisper.csv](results/real-meetings-115-whisper.csv). To rebuild the clips and score any filter that reads 16 kHz PCM16 on stdin and writes the same number of samples:

```sh
python benchmark/score.py table results/real-meetings-115.csv --vs micro-32
python benchmark/make_meetings.py data/meetings      # fetches 49 recordings, one after another
python benchmark/score.py run data/meetings --asr 'python benchmark/asr_whisper.py large-v3' \
  --filter micro-32='target/release/micro weights/micro-32.nfw' --filter mine='./my-filter'
```

`score.py` pools both kinds of clip in its error column. The figures above are its `voices` column.

**Credit.** The recordings and transcripts come from the ICSI Meeting Corpus (Janin et al., ICASSP 2003), CC BY 4.0. The clips were cut and sent through Opus.
