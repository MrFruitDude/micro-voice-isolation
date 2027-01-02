# Micro voice isolation

[![CI](https://github.com/MrFruitDude/micro-voice-isolation/actions/workflows/assembly-ci.yml/badge.svg?branch=assembly)](https://github.com/MrFruitDude/micro-voice-isolation/actions/workflows/assembly-ci.yml) [![Release](https://img.shields.io/github/v/release/MrFruitDude/micro-voice-isolation?filter=asm-v*)](https://github.com/MrFruitDude/micro-voice-isolation/releases?q=asm-v)

A tiny streaming filter for voice calls, written entirely in assembly, for Linux, Mac and Windows. It keeps the person nearest the microphone and silences other people, so a speech recognizer writes down only the caller's words.

[Download the models on Hugging Face](https://huggingface.co/simonroetzer/micro-voice-isolation)

It is built for speech recognition, not for listening. It turns sound down and cannot restore a damaged voice.

## Optional 4-bit models

[Download all six models](https://github.com/MrFruitDude/micro-voice-isolation/releases/download/asm-v0.2.0/micro-int4-asm-v0.2.0.zip) or [get a program with all nine networks](https://github.com/MrFruitDude/micro-voice-isolation/releases/tag/asm-v0.2.0). The original three files are unchanged.

**Try `weights/micro-128-int4.nfw` first.** It made 2,781 word errors on 521 meeting clips, against 2,824 for the original. The small difference could be sampling variation. The compact file saves 68.7% on storage. CPU time after unpacking was within 1% of the original on Apple M4 Max.

| Model | Direct 4-bit | Tuned 4-bit | Compact size each |
|---|---|---|---:|
| Micro-32 | `micro-32-int4.nfw` | `micro-32-int4-tuned.nfw` | 16.0 kB |
| Micro-64 | `micro-64-int4.nfw` | `micro-64-int4-tuned.nfw` | 44.2 kB |
| Micro-128 | `micro-128-int4.nfw` | `micro-128-int4-tuned.nfw` | 137.5 kB |

The [program](#use-it) reads the ready-to-run `.nfw` files directly. For a smaller download, get the matching `.mlb` file and [unpacker](https://github.com/MrFruitDude/micro-voice-isolation/releases/download/asm-v0.2.0/unpack-int4.py). Run this once in the folder containing both files with Python 3.9 or newer. No extra packages are needed.

```sh
python3 unpack-int4.py micro-128-int4.mlb micro-128-int4.nfw
```

[All nine models compared on the same calls](https://github.com/MrFruitDude/micro-voice-isolation/blob/asm-v0.2.0/benchmark/INT4.md). The separate results below describe the original networks.

## Results

**Which size?** Use `micro-128` when other people may be talking. It is new in 0.2 and made the fewest errors on real meetings. `micro-32` is close behind there at a twelfth of the size, but only for callers close to the microphone. `micro-64` is still the 0.1 network and lets more of a real room through than either.

### Real meetings

459 clips (5.6 hours) of 102 people in real meetings, each recorded by the wearer's own headset microphone while others talk in the same room. Nobody in them is in the training data. The recognizer is Parakeet TDT 0.6B v2. Word error is the share of the wearer's words that it got wrong, missed or added. "Added" is mostly other people's speech. Lower is better.

| | Word error | Wrong | Missed | Added | AMI | NOTSOFAR-1 |
|---|---:|---:|---:|---:|---:|---:|
| No filter | 72.4% | 5.8 | **2.9** | 63.7 | 66.1% | 84.3% |
| micro-32 | 10.8% | 3.2 | 4.0 | 3.6 | 12.0% | 8.5% |
| **micro-128** | **9.8%** | **3.0** | 4.0 | **2.8** | **10.4%** | 8.5% |

`micro-128` is 1.05 points better than `micro-32` (95% interval 0.44 to 1.77). The whole lead comes from the AMI meetings.

**How far to trust this.** These clips were a sealed test for the forerunner of this network, which had 9.9% and passed by a rule fixed in advance. That forerunner then turned out to shut off callers who sit back from the microphone, and was never released. The network here is the repaired one. The same clips helped to choose the repair, so for this network they are practice. [METHOD.md](METHOD.md#testing) has the details.

**With nobody else talking**, 62 clips of 62 people: 6.7% with either network and without a filter. No difference is shown.

### Echo and distance

Made calls in nine measured rooms, with 150 callers and rooms that no version was trained or tuned on. Read speech, heard by Parakeet TDT 0.6B v2 sentence by sentence.

| Word error | No filter | micro-32 | micro-128 |
|---|---:|---:|---:|
| Caller alone, 0.5 m from the microphone | **3.0%** | 7.3% | 3.3% |
| Caller alone, 0.8 to 2 m | **4.3%** | 15.0% | 4.7% |
| Caller alone, 2 to 6 m | **5.5%** | 16.7% | 5.6% |
| Second person talking, 10 to 20 dB quieter | 32.5% | 23.2% | **13.9%** |

**`micro-32` cuts callers off in rooms with echo.** Use it only with a headset or very close to the microphone.

**Micro is not an echo canceller. Keep echo cancellation on.** This is how much of an assistant's voice still gets written down when it comes back through the caller's loudspeaker, in words of 100:

| The assistant's voice, compared with the caller's | 6 dB quieter | 12 dB | 20 dB | 30 dB |
|---|---:|---:|---:|---:|
| Before the caller's first words, micro-32 | 90 | 83 | 64 | 14 |
| Before the caller's first words, micro-128 | 100 | 100 | 96 | 3 |
| After the caller has spoken, micro-32 | 74 | 27 | 3 | 0 |
| After the caller has spoken, micro-128 | 57 | 30 | **12** | 0 |

`micro-128` met nine of the ten conditions fixed before this test. It failed one: at 20 dB, after the caller has spoken, it lets through 8.5 more words of 100 than `micro-32` (95% interval 4.7 to 12.7). It was released all the same, because `micro-32` costs callers far more in the same rooms. The test had no echo canceller in it.

### Beside other open-source filters

[![Bar charts of word error and processor load for Micro, eight other filters and no filter](assets/comparison.png)](COMPARISON.md)

In 172 clips of real meetings with other people talking, `micro-32` was level with the best of the other open-source filters we tested, Nearfield Fast, at about a thousandth of its processor load. Each of the two led on one of the two sets of meetings. The new `micro-128` is not in this comparison, because these clips helped to choose it. [COMPARISON.md](COMPARISON.md) has the full tables, where Micro is weaker, and how to check it.

### Real dinner parties

77 clips (57 minutes) from seven real dinner parties, recorded by the microphone each person was wearing while the others talked around them ([DiPCo](https://zenodo.org/records/8122551)). Word error is the share of the wearer's words that a hosted realtime speech recognizer got wrong, missed or added. "Added" is mostly other people's speech. Lower is better.

| | Word error | Wrong | Missed | Added |
|---|---:|---:|---:|---:|
| No filter | 102.4% | 6.8 | **1.8** | 93.8 |
| **micro-32** | **19.5%** | **6.7** | 3.6 | **9.2** |
| micro-64 | 33.3% | 6.7 | 3.2 | 23.4 |
| micro-128 of 0.1 | 28.1% | 6.7 | 3.7 | 17.6 |

This is a small, uneven sample: seven sessions, and one of them holds 33 of the clips. It is enough to show that the larger 0.1 networks do worse here, not by how much. The new `micro-128` was not scored with this recognizer. In every clip the wearer speaks first, which a real call does not promise.

### Simulated calls

These tables are from version 0.1. They show the old `micro-128`, which is still in [v0.1.1](https://github.com/MrFruitDude/micro-voice-isolation/releases/tag/v0.1.1). On simulated calls no lead of the new one over `micro-32` is shown.

**Held-out tests: 800 simulated calls each, with other people talking.** The speakers were never used in training or tuning, and each version was fixed before its calls were made. The two networks were tested on different calls and speakers, so compare each with its own "no filter" row.

| | Word error | Wrong | Missed | Added |
|---|---:|---:|---:|---:|
| No filter, first set | 19.40% | 3.90 | **1.12** | 14.38 |
| **micro-128 of 0.1** | **11.41%** | **3.71** | 1.28 | **6.42** |
| No filter, second set | 19.72% | 4.68 | **1.02** | 14.02 |
| **micro-64** | **11.82%** | **4.47** | 1.10 | **6.26** |

Both differences are about 8 points (95% intervals 7.1 to 9.0 and 7.0 to 8.9).

**Practice sets.** These were used to choose between versions, so expect them to flatter the result a little.

| Word error | No filter | micro-32 | micro-64 | micro-128 of 0.1 |
|---|---:|---:|---:|---:|
| 300 calls, other people talking | 16.01% | 11.46% | 9.75% | **9.51%** |
| 320 calls, rougher voices | 23.75% | 18.88% | **16.38%** | **16.38%** |
| 112 mixed calls | 18.38% | 16.82% | **15.11%** | 15.80% |

Counts for every call are in [results/](results/). Rebuild any table with `python benchmark/score.py table results/heldout-800.csv`.

### What it does not do

- **It does not help when nobody else is talking, and it can cost a few words.** On 300 simulated calls with a lone caller, word error was 5.1% with `micro-128` and 5.5% with `micro-32`, against 3.9% without a filter. Most of that comes from a few calls where the gate shuts on the caller for a second or more. The 62 real clips above showed no such harm.
- **It does not help in every crowd.** On the 16 crowd calls in that set it was also slightly worse (9.8 to 11.6% against 9.3%). On the three larger sets it helped in crowds.
- **It does not recognize a particular person.** It goes by loudness and closeness. Someone equally near the microphone gets through.
- **It is not proven on real phone or browser calls.** The real recordings above are meetings and dinner parties. The other calls are simulated from audiobook sentences.
- **It has not been tested behind a browser's own noise suppression**, which many real calls pass through first.
- **English only** in training and testing.

## Sizes

| | Parameters | File | CPU per live call, 100 ms packets | 20 ms packets |
|---|---:|---:|---:|---:|
| `micro-32`, smallest | 16,816 | 36 KB | 0.03% of a core | 0.08% |
| `micro-64` | 58,192 | 121 KB | 0.04% | 0.10% |
| **`micro-128`**, start here | 214,672 | 439 KB | 0.06% | 0.11% |

One program per call on an Apple M4 Max, with audio arriving at the speed of speech and another program reading the result. Read these as about right: they move from one minute to the next. In 20 ms packets most of the cost is moving the audio: a program that only copies it takes 0.07%. Delay is 48 ms for every size.

**Against the Rust version 0.2.0** on the same Mac, both writing the same samples:

| 15 minutes of sound in one go | micro-32 | micro-64 | micro-128 |
|---|---:|---:|---:|
| Processor time, Rust | 62 ms | 136 ms | 395 ms |
| **Processor time, assembly** | **30 ms** | **56 ms** | **96 ms** |

**On Intel and AMD the gain is smaller**, because the published 0.2.0 was already built for AVX2. A Fly.io machine with two dedicated AMD EPYC cores, and a desktop with an Intel i5-8400 that was also doing other work:

| 15 minutes of sound in one go | micro-32 | micro-64 | micro-128 |
|---|---:|---:|---:|
| AMD EPYC, Rust | 52 ms | 85 ms | 184 ms |
| **AMD EPYC, assembly** | **40 ms** | **72 ms** | **150 ms** |
| Intel i5-8400, Rust | 46 ms | 82 ms | 202 ms |
| **Intel i5-8400, assembly** | **36 ms** | **69 ms** | **194 ms** |

A live call on the Fly.io machine takes 0.09% of a core with `micro-32`, 0.10% with `micro-64` and 0.13% with `micro-128`, in 100 ms packets with another program reading the result. A program that only copies the sound takes 0.08%.

Measure your own machine with `benchmark/speed.py`, on a Mac or on Linux.

## Use it

Download a program whose release begins with `asm-` from [Releases](https://github.com/MrFruitDude/micro-voice-isolation/releases?q=asm-v). The networks are included. The releases without `asm-` are the Rust version, from the branch [`main`](https://github.com/MrFruitDude/micro-voice-isolation/tree/main).

| | Runs on |
|---|---|
| `linux-x86_64` | Intel and AMD servers and containers, including Fly.io |
| `linux-arm64` | ARM servers and containers |
| `macos-arm64` | Macs with Apple silicon |
| `macos-x86_64` | Intel Macs |
| `windows-x86_64` | Windows on Intel and AMD |

**Intel and AMD processors need AVX2 and FMA**, which nearly all have had since about 2015. On an older one the program says so and stops. The Linux programs are one file each and need nothing else in the container.

Build it for the computer you are on with clang, or for another one with [zig](https://ziglang.org):

```sh
make                        # build/micro and build/libmicro.a
make test                   # needs Python 3, and nothing installed
make TARGET=linux-x86_64    # build/linux-x86_64/, from any computer
```

ffmpeg reads and writes the audio files:

```sh
ffmpeg -v error -i call.wav -ar 16000 -ac 1 -f s16le - |
  build/micro weights/micro-128.nfw |
  ffmpeg -v error -ar 16000 -ac 1 -f s16le -i - filtered.wav
```

As a library, with one filter per microphone. It follows the normal C calling convention, so any language can call it. Link `build/libmicro.a`:

```c
typedef struct Network Network;
typedef struct Micro Micro;
typedef struct { float audible, share, low, high, release, mask; } MicroSettings;
typedef void (*MicroEmit)(void *context, const int16_t *samples, size_t n);

int micro_network_load(Network **out, const void *file, size_t size);  // share between calls
int micro_new(Micro **out, const Network *, uint32_t rate, const MicroSettings *);  // NULL: as scored
void micro_process(Micro *, const int16_t *packet, size_t n, MicroEmit, void *context);  // any packet size
void micro_finish(Micro *, MicroEmit, void *context);  // at the end of the call
const char *micro_error(int);  // what a result other than 0 means
void micro_free(Micro *);
void micro_network_free(Network *);  // after the last filter that uses it
```

[src/arm64/filter.s](src/arm64/filter.s) describes these and five smaller ones: `micro_reset`, `micro_pending`, `micro_delay_samples`, `micro_set_delay` and `micro_settings`.

**Less delay:** a sample waits 48 ms at most. `micro_set_delay(filter, 16)` or `delay=16` on the command line makes that 16 ms, and any number from 1 to 48 works. Only `micro-128` was tested with less, at 16 ms. The price is small: about 0.1 points of word error for one person alone, and about one more lost first word in 100 beginnings. [CHANGELOG.md](CHANGELOG.md) has the numbers.

It accepts 8, 16, 24, 32, 44.1 and 48 kHz. All scores above were measured at 16 kHz.

## Train it and test it

[METHOD.md](METHOD.md) explains how it works, how it was trained and how it was tested, including what went wrong.

```sh
pip install -r requirements.txt            # plus ffmpeg
export MICRO_DATA=/big/disk/micro          # about 25 GB
cd training
python prepare.py banks && python prepare.py train
python prepare.py test --readers 130
```

Then follow [the training steps](METHOD.md#training). To test any filter with any recognizer:

```sh
python benchmark/make_calls.py data/calls --seed 1224 --calls 800
python benchmark/score.py run data/calls --asr 'python benchmark/asr_whisper.py' \
  --filter micro-64='build/micro weights/micro-64.nfw'
```

Another recognizer will give other numbers.

## Micro Studio (multi-speaker separation)

For offline listening, diarization, and separating **1 to 16 speakers** (and up to **4 simultaneous talkers at once**) into individual lossless-sum WAV tracks on CPU, see **[studio/](studio/README.md)**. For the native macOS desktop app built **100% in Blood** (accepting any audio or video format via `ffmpeg` with live per-track Solo/Mute/Volume mixing and waveforms), see **[app/](app/README.md)**. Both leave the streaming Micro assembly filter and weights untouched.

- **5-Domain Unseen Held-Out Suite (138 unseen recordings, 96.8 min, zero test tuning, `0` PCM errors):** **Micro Studio v7** achieves **13.73%** aggregate strict DER (`107/138` exact counts, `0.35× RTF`) vs **17.83%** for standalone **NVIDIA Nemotron-3-Diarization INT8** (**`-4.10%`** overall win while also outputting lossless-sum isolated speaker tracks):
  - `AMI-SDM test WIDE (48 excerpts, 36 min)`: **17.48%** vs **25.79%** Nemotron-3 (**`-8.31%`**)
  - `AMI-IHM test (16 headset meetings)`: **15.31%** vs **26.38%** Nemotron-3 (**`-11.07%`**)
  - `AliMeeting Mandarin (6 far-field dense-overlap meetings)`: **16.50%** vs **17.50%** Nemotron-3 (**`-1.00%`**, `5/6` exact — down `12.75 pp` from v6!)
  - `CALLHOME English (28 unseen 8 kHz phone calls)`: **14.99%** vs **14.92%** Nemotron-3 (`28/28` exact, `0.23%` confusion)
  - `VoxConverse test WIDE (40 unseen clips, shards 1–10)`: **5.77%** vs **5.07%** Nemotron-3 (beating all commercial APIs `8.1–9.1%`)
- **Frozen Official Standard Corpora:** **15.28%** strict DER (`12.03%` `c=0.25`, **`8.98%`** `c=0.25 no-ovl`) on `AMI-SDM test (n=16)` (beating `pyannote precision-2` `15.6%` API!) and **4.99%** (`3.05%` `c=0.25`, `21/22` exact, `4.47%` on `>6` speakers) on `VoxConverse test (n=22)` at `0.13× RTF` (`$0.0020/audio-hr`).
- **Real meetings (`ICSI Bdb001` + sample):** **8.41%** strict DER (`3/3` exact counts, `0.34%` confusion, `4.42%` at `c=0.25`) and `85.44%` Whisper word recall.
- **Overlapping speech & edge-of-capabilities:** **60 / 60** voices improved and **24 / 24** exact counts across `holdout-01` (**`+16.90 dB`**, **`9.63%`** Whisper cpWER, **2× faster**) and sealed unseen `holdout-02` (**`+17.37 dB`**, **~2× faster** at `205.5 s`), plus **`+15.58 dB`** median gain (`4/4` exact, `0` PCM errors) with **4 speakers talking at the exact same instant**.

[![Micro Studio v7 vs NVIDIA Nemotron-3 across 5 unseen held-out domains](assets/wide-unseen-vs-nemotron.png)](studio/common-benchmarks.md)

[![Micro Studio v7 vs WhisperX and Whisper](assets/studio-bars.png)](studio/diarization-benchmark.md)

## Changes and releases

[CHANGELOG.md](CHANGELOG.md) lists what changed. [RELEASING.md](RELEASING.md) explains how a version is made and how to check a download.

## Licence

Code and weights: [Apache 2.0](LICENSE). Sources and credits: [NOTICE](NOTICE).
