# Micro voice isolation

[![CI](https://github.com/MrFruitDude/micro-voice-isolation/actions/workflows/ci.yml/badge.svg)](https://github.com/MrFruitDude/micro-voice-isolation/actions/workflows/ci.yml) [![Release](https://img.shields.io/github/v/release/MrFruitDude/micro-voice-isolation)](https://github.com/MrFruitDude/micro-voice-isolation/releases/latest)

A tiny streaming filter for voice calls, written in Rust. It keeps the person nearest the microphone and silences other people, so a speech recognizer writes down only the caller's words.

It is built for speech recognition, not for listening. It turns sound down and cannot restore a damaged voice.

## Results

**Which size?** In a real room with other people talking, use `micro-32`. The two larger networks are better on simulated calls but let more of the room through on real recordings. Fixing that is the current work.

### Beside other open-source filters

[![Bar charts of word error and processor load for Micro, eight other filters and no filter](assets/comparison.png)](COMPARISON.md)

In 172 clips of real meetings with other people talking, `micro-32` was level with the best of the other open-source filters we tested, Nearfield Fast, at about a thousandth of its processor load. Each of the two led on one of the two sets of meetings. `micro-64` and `micro-128` did worse. [COMPARISON.md](COMPARISON.md) has the full tables, where Micro is weaker, and how to check it.

### Real dinner parties

77 clips (57 minutes) from seven real dinner parties, recorded by the microphone each person was wearing while the others talked around them ([DiPCo](https://zenodo.org/records/8122551)). Word error is the share of the wearer's words that a hosted realtime speech recognizer got wrong, missed or added. "Added" is mostly other people's speech. Lower is better.

| | Word error | Wrong | Missed | Added |
|---|---:|---:|---:|---:|
| No filter | 102.4% | 6.8 | **1.8** | 93.8 |
| **micro-32** | **19.5%** | **6.7** | 3.6 | **9.2** |
| micro-64 | 33.3% | 6.7 | 3.2 | 23.4 |
| micro-128 | 28.1% | 6.7 | 3.7 | 17.6 |

This is a small, uneven sample: seven sessions, and one of them holds 33 of the clips. It is enough to show that the larger networks do worse here, not by how much. In every clip the wearer speaks first, which a real call does not promise.

### Simulated calls

**Held-out tests: 800 simulated calls each, with other people talking.** The speakers were never used in training or tuning, and each version was fixed before its calls were made. The two networks were tested on different calls and speakers, so compare each with its own "no filter" row.

| | Word error | Wrong | Missed | Added |
|---|---:|---:|---:|---:|
| No filter, first set | 19.40% | 3.90 | **1.12** | 14.38 |
| **micro-128** | **11.41%** | **3.71** | 1.28 | **6.42** |
| No filter, second set | 19.72% | 4.68 | **1.02** | 14.02 |
| **micro-64** | **11.82%** | **4.47** | 1.10 | **6.26** |

Both differences are about 8 points (95% intervals 7.1 to 9.0 and 7.0 to 8.9).

**Practice sets.** These were used to choose between versions, so expect them to flatter the result a little.

| Word error | No filter | micro-32 | micro-64 | micro-128 |
|---|---:|---:|---:|---:|
| 300 calls, other people talking | 16.01% | 11.46% | 9.75% | **9.51%** |
| 320 calls, rougher voices | 23.75% | 18.88% | **16.38%** | **16.38%** |
| 112 mixed calls | 18.38% | 16.82% | **15.11%** | 15.80% |

Counts for every call are in [results/](results/). Rebuild any table with `python benchmark/score.py table results/heldout-800.csv`.

### What it does not do

- **It does not help when nobody else is talking.** On the 16 quiet and 16 noise-only calls in the mixed set, every version was slightly worse than no filter (quiet: 4.0 to 4.3% against 3.7%).
- **It does not help in every crowd.** On the 16 crowd calls in that set it was also slightly worse (9.8 to 11.6% against 9.3%). On the three larger sets it helped in crowds.
- **It does not recognize a particular person.** It goes by loudness and closeness. Someone equally near the microphone gets through.
- **It is not proven on real phone or browser calls.** The real recordings above are meetings and dinner parties. The other calls are simulated from audiobook sentences.
- **It has not been tested behind a browser's own noise suppression**, which many real calls pass through first.
- **English only** in training and testing.

## Sizes

| | Parameters | File | CPU per live call, 100 ms packets | 20 ms packets |
|---|---:|---:|---:|---:|
| **`micro-32`**, start here | 16,816 | 36 KB | 0.03% of a core | 0.11% |
| `micro-64` | 58,192 | 121 KB | 0.04% | 0.14% |
| `micro-128` | 214,672 | 439 KB | 0.11% | 0.25% |

One program per call on an Intel i5-8400, with audio arriving at the speed of speech and another program reading the result. The machine was busy, so read these as about right. In 20 ms packets most of the cost is moving the audio: a program that only copies it takes 0.08%. Many calls inside one server process are cheaper: about 0.01%, 0.02% and 0.05% each with 100 calls on a thread. Delay is 48 ms for every size.

## Use it

Download the program for Linux, Mac or Windows from [Releases](https://github.com/MrFruitDude/micro-voice-isolation/releases/latest). The networks are included. ffmpeg reads and writes the audio files:

```sh
ffmpeg -v error -i call.wav -ar 16000 -ac 1 -f s16le - |
  ./micro weights/micro-32.nfw |
  ffmpeg -v error -ar 16000 -ac 1 -f s16le -i - filtered.wav
```

To build it yourself, with Rust 1.90 or newer:

```sh
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release
```

The Linux download for Intel and AMD holds this build too, and picks it by itself. Leave out `RUSTFLAGS` on other machines. Samples can then differ by a few steps out of 32,768. A test compares every build with the output of the filters that were scored.

As a library, with one filter per microphone:

```rust
use micro_voice_isolation::{Micro, Network, Settings};

let network = Network::from_bytes(&std::fs::read("weights/micro-32.nfw")?)?; // share between calls
let settings = Settings::for_width(network.width());
let mut filter = Micro::new(16_000, network.clone(), settings)?;
filter.process(&packet, |samples| send(samples)); // any packet size
filter.finish(|samples| send(samples)); // at the end of the call
```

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
  --filter micro-64='target/release/micro weights/micro-64.nfw'
```

Another recognizer will give other numbers.

## Changes and releases

[CHANGELOG.md](CHANGELOG.md) lists what changed. [RELEASING.md](RELEASING.md) explains how a version is made and how to check a download.

## Licence

Code and weights: [Apache 2.0](LICENSE). Sources and credits: [NOTICE](NOTICE).
