# Four-bit Micro on real meetings

**[Download all six models](https://github.com/MrFruitDude/micro-voice-isolation/releases/download/asm-v0.2.0/micro-int4-asm-v0.2.0.zip)** or [choose one file](https://github.com/MrFruitDude/micro-voice-isolation/releases/tag/asm-v0.2.0). Use `weights/micro-128-int4.nfw` directly with Micro. Files ending in `-int4-tuned.nfw` use the tuned weights.

For compact storage, keep the matching `.mlb` file. From the extracted folder, expand it once to a new file with Python 3.9 or newer. This command needs only the standard library.

```sh
python3 scripts/unpack-int4.py weights/micro-128-int4.mlb expanded.nfw
```

![Word error, size and CPU time for three versions of each Micro model](../assets/int4-by-model.png)

The highlighted column has the lowest observed word error and the most row wins. The rows overlap. Total errors and overall word error measure the same outcome. The tally describes these eight rows, with a point for every tied model. Only the six 4-bit files need unpacking.

**Direct 4-bit Micro-128 had the lowest word error.** It saved 69% of the file and made 43 fewer errors than the original across 31,024 words. Its small lead could be sampling variation. It made 42 fewer errors on AMI with competing speech, six more on NOTSOFAR-1 with competing speech and seven fewer on solo clips.

**Tuned Micro-64 improved most over its original.** It made 635 fewer errors when others spoke, including 915 fewer added words. It also missed 314 more caller words and made 24 more errors on solo clips. Its 44.2 kB file is a good option when size matters and other people are likely to talk.

**Keep stock Micro-32 for now.** Tuning recovered almost all the lost accuracy on clips with other voices, but it cost 58 errors on solo speech, including 47 more missed words.

## Word error

The [521 clips](../results/int4-meetings-521.csv) cover 6.2 hours from 238 meetings. The primary comparison uses 459 clips with other people talking, 102 speakers and 25,790 reference words. Solo speech accounts for 62 clips and 5,234 words. Lower is better. Changes are percentage points against the same size of stock model, with 95% intervals.

| Micro | Weights | Others talking | Change, others talking | Caller alone | All clips |
|---|---|---:|---:|---:|---:|
| 32 | Stock | 10.74% | | 6.55% | 10.03% |
| 32 | Direct | 11.38% | +0.64 [+0.13, +1.19] | 7.16% | 10.67% |
| 32 | Tuned | 10.74% | 0.00 [−0.55, +0.55] | 7.66% | 10.22% |
| 64 | Stock | 13.02% | | 6.23% | 11.88% |
| 64 | Direct | 13.77% | +0.74 [+0.01, +1.60] | 6.08% | 12.47% |
| 64 | Tuned | **10.56%** | −2.46 [−4.05, −0.99] | 6.69% | 9.91% |
| 128 | Stock | 9.73% | | 6.02% | 9.10% |
| 128 | Direct | **9.59%** | −0.14 [−0.46, +0.19] | **5.88%** | **8.96%** |
| 128 | Tuned | 9.86% | +0.14 [−0.11, +0.42] | 6.25% | 9.25% |

The apparent tie at 10.74% is 2,770 versus 2,769 errors. For solo speech, tuned Micro-32 lost 1.11 points [+0.19, +2.28] and tuned Micro-64 lost 0.46 [+0.04, +0.93]. A separate test with new speakers and rooms would help establish how well this transfers to live calls. The shipped models are unchanged.

### When other people spoke

| Micro | Weights | AMI | NOTSOFAR-1 | Wrong | Missed | Added |
|---|---|---:|---:|---:|---:|---:|
| 32 | Stock | 12.30% | 7.80% | 900 | 1,054 | 816 |
| 32 | Direct | 13.43% | 7.53% | 937 | 1,131 | 868 |
| 32 | Tuned | 12.17% | 8.05% | 876 | 1,144 | 749 |
| 64 | Stock | 15.14% | 9.04% | 943 | 824 | 1,592 |
| 64 | Direct | 16.39% | 8.84% | 997 | 813 | 1,741 |
| 64 | Tuned | 11.85% | 8.14% | 909 | 1,138 | 677 |
| 128 | Stock | 10.94% | 7.46% | 882 | 926 | 701 |
| 128 | Direct | 10.69% | 7.52% | 877 | 905 | 691 |
| 128 | Tuned | 11.10% | 7.53% | 894 | 961 | 689 |

## What we compared

- **Stock** uses the shipped weights and native ARM64 filter.
- **Direct** uses the [previous 4-bit files](https://github.com/MrFruitDude/micro-voice-isolation/blob/asm-v0.2.0/benchmark/LITTLEBIT.md). Each row of each GRU matrix has one FP16 scale. Two signed weights fit in a byte. Biases, the input projection and the output layer are FP16.
- **Tuned** uses that same file format. Each model learns the gate probabilities and band gains of stock Micro-128, with 4-bit rounding on each forward pass. Micro-128 itself also learns to compensate for the rounding.

All compact files expand to standard `.nfw` before filtering. The native filter still uses its existing 16-bit kernels for Micro-32 and Micro-64 and 8-bit weights for Micro-128 on this Mac.

## Speed and storage

**Every compact version ran within 1% of the original.** Times below are median CPU milliseconds per minute of audio on one Apple M4 Max. The last column is a separate one-time cost in CPU milliseconds.

| Micro | Weights | Bytes | 20 ms packets | One block | Unpack once |
|---|---|---:|---:|---:|---:|
| 32 | Stock | 36,224 | 2.538 | 1.688 | |
| 32 | Direct | 15,976 | 2.521 | 1.690 | 0.603 |
| 32 | Tuned | 15,976 | 2.531 | 1.677 | 0.570 |
| 64 | Stock | 121,472 | 4.368 | 3.405 | |
| 64 | Direct | 44,200 | 4.390 | 3.437 | 1.176 |
| 64 | Tuned | 44,200 | 4.338 | 3.393 | 1.206 |
| 128 | Stock | 439,424 | 7.320 | 6.201 | |
| 128 | Direct | 137,512 | 7.369 | 6.227 | 3.420 |
| 128 | Tuned | 137,512 | 7.329 | 6.221 | 3.237 |

Each filter processed the same 300 seconds after one warmup, rotating order over 11 rounds. The middle halves of the packet timings overlap at every width. The timer includes Python calls into the native library and callbacks. Empty packet calls alone took 0.799 ms/min. Nothing was subtracted. This measures back-to-back processing, excluding loading, audio transport, pacing and transcription. It does not measure end-to-end delay.

Unpack times measure the PyTorch converter in `training/littlebit.py`. The standalone standard-library unpacker has a different runtime. Timing starts with bytes in memory and Python already running. It includes decoding, reformatting, writing a temporary file and computing its checksum. Every conversion matched the file used for scoring. See the [timing trials](../results/int4-speed.csv) and [conversion trials](../results/int4-unpack.csv).

## How we separated tuning and scoring

1. Generate 560 synthetic 8.192-second calls from the training bank. Half use the usual simulator. The rest add a quieter talker, room reflections and a noise floor. Fit on 512 calls for 700 Adam steps and select the lowest validation loss on 48 others, checking every 50 steps including step zero. The seed is 2307.
2. On 115 ICSI development clips, compare that result with one stricter version that subtracts one from both gate logits. Pick the fewest word errors, counting each additional error on the 15 solo clips twice more. Break ties in favor of the unshifted model.
3. Freeze all three choices. Score the same 521 AMI and NOTSOFAR-1 clips with stock, direct and tuned weights. No speaker or meeting IDs overlap with ICSI. Both sets helped select the original Micro-128. The recognizer also trained on AMI. See [the original evaluation](../METHOD.md).
4. Use the cached mono 16 kHz PCM after 48 kbit/s Opus. Start the filter fresh on every clip with the default 48 ms delay. Transcribe each complete clip locally with Parakeet TDT 0.6B v2 (parakeet-mlx 0.8.2, greedy). The original published scores used a different inference backend. All comparisons here use fresh, matched runs. Only word counts are saved.

The stricter version won at all three sizes. On the [115 ICSI clips](../results/int4-icsi-115.csv) it reduced total errors from 906 to 892, 900 to 862, and 824 to 787 respectively. Solo errors increased by 4, 3 and 0. No settings changed after selection.

The primary measure is word error when others talk. Check the 62 clips with the wearer alone separately. Count wrong, missed and added words over reference words. Added words often come from other speakers. Intervals resample speakers within each corpus, keeping all their clips together, for 10,000 paired draws with seed 20261224. They describe this sample and one training run. They are not adjusted for multiple comparisons.

## How to run

Use the training dependencies (this run used PyTorch 2.16.0), a cached Parakeet model and `make for-tests` on Apple silicon. Set `MICRO_DATA` to the packed training bank. The meeting scorer accepts a folder with `calls.json` (key, kind, group, text) and `room16/KEY.pcm`. Use the original 115 ICSI and 521 AMI/NOTSOFAR-1 benchmark folders. Audio and reference transcripts are excluded from this report. Choose a new output directory.

```sh
out=build/int4-repeat
python training/littlebit.py fit "$out/direct" --int4-only
python training/int4_tune.py "$out"
set --
for w in 32 64 128; do
  for v in qat strict; do
    set -- "$@" --model "$v-$w=$out/$v-$w.nfw"
  done
done
python benchmark/littlebit_score.py "$ICSI" "$out/dev.csv" --meetings "$@"
python benchmark/int4_select.py "$out/dev.csv" "$out/choice.json"
set --
for w in 32 64 128; do
  name=$(python -c "import json; print(json.load(open('$out/choice.json'))['$w'])")
  set -- "$@" --model "stock-$w=weights/micro-$w.nfw" \
    --model "int4-$w=$out/direct/int4-$w.nfw" --model "tuned-$w=$out/$name.nfw"
done
python benchmark/littlebit_score.py "$MEETINGS" "$out/paired.csv" --meetings "$@"
python benchmark/int4_speed.py "$MEETING_WAV" --out "$out/speed.csv" --unpack-out "$out/decode.csv" "$@"
```

The speed fixture concatenates the first 16 clips with other voices in manifest order. The timer uses the first 300 seconds of that WAV. To unpack a saved model separately, run `python training/littlebit.py decode INPUT.mlb NEW.nfw`.
