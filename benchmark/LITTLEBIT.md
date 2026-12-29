# LittleBit on Micro

A storage experiment based on the [Short](https://youtube.com/shorts/urog0oiJ2H4), [LittleBit](https://arxiv.org/abs/2506.13771) and [LittleBit-2](https://arxiv.org/abs/2603.00042). The shipped models are unchanged.

See [4-bit accuracy and speed on 521 real meeting clips](INT4.md).

## Results on 200 simulated calls

Both LittleBit settings gave higher word error than the original at each width. The 4-bit control scored better than either LittleBit setting at every width. Unfiltered audio scored 10.19%.

| Model | File bytes | Word error | Change in points vs original (95% interval) | Wrong | Missed | Added |
|---|---:|---:|---:|---:|---:|---:|
| Micro-32 | 36,224 | 9.77% | | 553 | 887 | 170 |
| LittleBit-2 tiny | 11,256 | 10.99% | +1.21 [−0.25, +2.82] | 656 | 843 | 311 |
| LittleBit-2 wide | 12,840 | 10.14% | +0.36 [−0.78, +1.50] | 596 | 809 | 265 |
| 4-bit | 15,976 | **9.05%** | −0.73 [−1.55, −0.05] | 570 | 717 | 203 |
| Micro-64 | 121,472 | 8.60% | | 548 | 580 | 289 |
| LittleBit-2 tiny | 22,728 | 9.43% | +0.83 [−0.38, +2.05] | 598 | 620 | 336 |
| LittleBit-2 wide | 28,712 | 9.76% | +1.16 [+0.01, +2.41] | 593 | 666 | 349 |
| 4-bit | 44,200 | **8.55%** | −0.05 [−0.81, +0.81] | 504 | 575 | 330 |
| Micro-128 | 439,424 | **8.62%** | | 516 | 764 | 140 |
| LittleBit-2 tiny | 46,968 | 10.68% | +2.06 [+0.26, +4.01] | 558 | 871 | 330 |
| LittleBit-2 wide | 69,672 | 11.13% | +2.51 [+0.69, +4.48] | 582 | 975 | 277 |
| 4-bit | 137,512 | 8.83% | +0.21 [−0.56, +1.04] | 500 | 804 | 150 |

On these simulated calls, the 16 kB Micro-32 missed 170 fewer words but added 33 more. Micro-64 saved 64% of the file with only eight fewer errors overall, but added 41 more words. Stock Micro-128 had the fewest added words. The ranking changed on [real meetings](INT4.md).

Intervals use 10,000 paired bootstrap samples of calls within each kind. Changes use unrounded scores. The intervals describe variation across calls in this set, without adjustment for multiple comparisons or repeated speakers.

## What changed

Each of the two GRUs has an input matrix and a recurrent matrix. We compress all four. Each matrix gets one pair of binary factors and a second pair to approximate the remaining error. We use the shared rotation from LittleBit-2, algorithm 1, with 50 iterations. Each pair has FP16 scales for rows, columns and latent dimensions. The input projection, output layer and biases stay in FP16.

For a matrix with `3h` rows and `h` columns, the two paths take `2r(4h + 16) + 128h` bits at rank `r` per path. On Micro-128 the row and column scales alone cost 0.33 bits per GRU weight. The smaller models pay more. **0.1 bits per weight cannot fit this layout.** The two trials budget about 0.1 and 1 bit for the signs alone, then count every byte in the file.

| Model | Ranks per path, tiny / wide | GRU bits per weight, tiny / wide | Whole file bits per parameter, tiny / wide |
|---|---:|---:|---:|
| Micro-32 | 1 / 12 | 1.43 / 2.46 | 5.35 / 6.11 |
| Micro-64 | 2 / 24 | 0.76 / 1.73 | 3.12 / 3.95 |
| Micro-128 | 5 / 48 | 0.44 / 1.36 | 1.75 / 2.60 |

The compact `.mlb` file includes an 8-byte header. It expands to a normal `.nfw` before the native filter runs. Size refers to storage only. Micro-128 still rounds to 8 bits at load time. We did not measure a change in latency, CPU use or runtime memory.

## Test design

- **Fit.** Start from the three shipped networks. Match each one's gate probabilities and eight band gains using 320 simulated 4.096-second calls from the training bank. Use SmoothSign gradients, 500 Adam steps and 12 calls per step. Select the lowest loss every 50 steps on 32 other training-bank calls, including the initial model. One seed, 13771.
- **Control.** Round the same four matrices to signed 4-bit integers with one FP16 scale per row, without fine-tuning.
- **Score.** Use the same 200 simulated development calls for every model and for unfiltered audio. Each call lasts 40 seconds. There are 40 calls each in quiet, noise, other voices, voices with noise, and crowds. Audio is raw mono PCM16 at 16 kHz without Opus. These calls use separate readers, noise and rooms from calibration.
- **Measure.** Decode each saved file, run the native filter, then transcribe locally with Parakeet TDT 0.6B v2. Word error counts wrong, missing and extra words over 16,472 reference words. Extra words can indicate leaked voices. Missing words can indicate a cut-off caller. Neither identifies the cause on its own.

This is a short distillation run on simulated English calls. The results do not measure real meetings or a full retraining run.

## Reproduce

Use the training dependencies, the native `build/micro` binary and the packed training bank under `MICRO_DATA`. The local run used PyTorch 2.16.0 on Apple silicon, the LibriSpeech train-clean-100 bank and packed OpenSLR 28 rooms and noise. The optional scorer uses parakeet-mlx 0.8.2 and an existing Hugging Face cache for `mlx-community/parakeet-tdt-0.6b-v2`.

```sh
python training/test_littlebit.py
python training/littlebit.py fit build/littlebit
python training/littlebit.py decode build/littlebit/tiny-128.mlb build/expanded.nfw
```

The dev set contains `calls.json` with `id`, `kind` and `text` per call, plus `raw/ID.wav`. It was generated with [Calls.call](../training/calls.py) on LibriSpeech dev-clean and the dev noise and room banks. Use kinds in order `quiet,noise,voices,both,crowd`, 40 each. Seed the NumPy generator with `[4242, index]` for each zero-based global index. Sample whole sentences until a call has at least two. Use each mixture as recorded.

```sh
set -- --raw
for h in 32 64 128; do
  set -- "$@" --model "micro-$h=weights/micro-$h.nfw"
  for v in tiny wide int4; do
    set -- "$@" --model "$v-$h=build/littlebit/$v-$h.nfw"
  done
done
python benchmark/littlebit_score.py "$MICRO_DATA/devset" build/score.csv "$@"
python benchmark/score.py table results/littlebit-200.csv --vs micro-128
```

The last command only needs NumPy and the saved [per-call counts](../results/littlebit-200.csv). Pass `--vs micro-32` or `--vs micro-64` to change the reference.
