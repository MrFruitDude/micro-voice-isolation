# Method

## How the filter works

Every 32 ms:

1. **Listen.** Take the energy in 128 frequency bins of the last 32 ms and turn it into 80 numbers: the level in 32 bands, how each differs from its recent average, and how 8 wider bands compare with their recent peaks.
2. **Decide.** One dense layer and two small recurrent layers (32, 64 or 128 units) answer two questions: is the nearby caller speaking, and how much of each 1 kHz band belongs to them.
3. **Act.** The first answer opens or closes a gate. The second sets eight band gains while the gate is open. A 7-tap filter applies both to the original samples.

The gate shuts completely between the caller's phrases. That is where most of the benefit comes from: with no sound, a recognizer has nothing to write down. Between shipped sizes only the network changes.

Files hold 16-bit weights. `micro-128` was trained to work with 8 bits, so the filter rounds its weights to 8 bits when it loads them: there is half as much to read from memory on every step. The layout guarantees that no sum can overflow 32 bits, and a test checks it.

## Training

**Data.** Everything is public.

- Speech: LibriSpeech `train-clean-100` (251 readers, 42 h) and `train-other-500` (1,166 readers, 99 h, at most about 5 minutes each).
- Noise and rooms: the point-source noises and simulated rooms in OpenSLR 28.

**Simulated calls.** Each 40 s call has one nearby caller who talks on and off. Around them are other people further away, noise, or both, with random rooms, microphones, levels, gain control and band limits. Some calls have a "rival": one or two people about as loud as the caller, who mostly talk while the caller is silent.

Each person is stored as a spectrum, so new calls can be mixed for every training step in a few milliseconds ([tracks.py](training/tracks.py)).

**What the network is told off for.** The loss follows what a recognizer cares about ([train.py](training/train.py)):

- Losing the caller costs four times as much as letting someone else through.
- Turning the caller down by 10 dB costs little, because recognizers cope. Only deep cuts count.
- Other people have to be gone, not merely quieter.
- Background noise hardly counts, because recognizers cope with that too.

**Steps.**

```sh
cd training
python sim.py val val 99 240 && python sim.py a train 11 1050 && python sim.py b train 12 600
python tracks.py caller 4500 401 && python tracks.py other 3500 402
python tracks.py dry 300 403 && python tracks.py noise 700 404
for k in caller other dry noise; do python tracks.py $k 300 501 val; done
python train.py micro-64 --hidden 64 --steps 9000 --batch 16 --lr 1.2e-3 --keep 4 \
  --hiss 0.05 --label 0.1 --fresh 0.98 --masked 0.95 --seed 41
python export.py runs/micro-64/best.pt micro-64.nfw
```

The 9,000 training steps took about 75 minutes on two CPU threads, without a GPU.

**`micro-128` since 0.2** goes on from the 0.1 network of the same size, with other calls and another loss ([second/](training/second/)):

- **Calls like real meetings.** The 0.1 simulator had no voices more than 26 dB under the caller, short pauses, and often digital silence. Real meetings have fainter voices, long silences and somebody else talking first. 45% of the calls are now of that kind.
- **A leak costs what a recognizer can read of it.** Measured with an open recognizer: a sentence 44 dB under the caller is still written down when it stands alone in a pause, and hardly at all right beside the caller's own words. So the price of a voice depends on when it gets through, not only on how loud it is.
- **Losing the caller costs 1.5 times as much as letting someone else through,** down from four.
- **The last third of the steps uses weights rounded to 8 bits.**

**Then callers who sit back.** The first network trained this way did well in meetings and shut off a caller 1.5 m or more from the microphone in a room with echo. In its calls the room was louder than the direct voice for at most 3% of the callers, but for 31 to 80% of the other people, so it had learned that an echoing voice is somebody else. A second run goes on from it with callers at every distance in up to 35% of the calls, everybody else fainter than they are. That removed the fault within the first 1,000 of 16,000 steps.

```sh
cd training/second
python speech.py data                               # speech, noises and rooms from their sources
python rooms.py data rirs_noises.zip                # measured and better simulated rooms
python make_tracks.py data 1 caller=5600 other=4800 dry=304 noise=1008 far=2400 near=1408 away=1808 bump=208 floor=128
git show v0.1.1:weights/checkpoints/micro-128.pt >data/micro-128-0.1.pt
python train.py plan-1.json
cp runs/first/micro-128.pt data/micro-128-first.pt
python train.py plan-2.json
python ../export.py runs/second/micro-128.pt micro-128.nfw
```

That is about four hours on one small cloud GPU (T4). A second seed of each run gave nearly the same score on real recordings. The second run used slightly fewer caller and other tracks (5,200 and 4,400). The scripts were tidied for publishing and have not been run again from the start.

**This will not reproduce the shipped weights exactly.** They came out of a chain of runs, each starting from the one before:

| | Chain |
|---|---|
| micro-32 | From scratch on 1,515 utterances ([first/](training/first/)): 15,000 steps on 8 s mixtures, then 9,500 on 25 s ones. |
| micro-64 | micro-32, several short 32-unit runs, widened to 64 and trained 1,800 steps on clean readers, 3,000 steps with 186 varied readers, 9,000 steps with all readers (`--seed 41`). |
| micro-128 of 0.1 | The same 1,800-step network, widened to 128, 8,000 steps with 186 varied readers, 9,000 steps with all readers (`--seed 31`). |

The final [checkpoints](weights/checkpoints/) are included, so you can continue from them with `--start`. The scripts were tidied for publishing. The full chain has not been run again from the start.

The validation calls that pick the best checkpoint shared some readers with the later training runs. They were only used for that choice. The test sets below have their own readers.

## Testing

**A test call** is a new simulated call: whole LibriSpeech sentences as the caller, so the right answer is known, with other people around them. It goes through Opus at 48 kbit/s as it would from a browser, then the filter at 16 kHz, then a hosted realtime recognizer at 24 kHz in 100 ms packets, with one new session per call.

**Score.** Word error is wrong, missed and added words over the caller's words, after Whisper's English text normalizer. Hums such as "hmmm" and "ummm" are dropped from both sides, however long. Intervals are bootstraps over calls, or over sessions for the real recordings, comparing filters call by call.

**Sets**

| File | Calls | Speakers | Role |
|---|---:|---|---|
| `practice-300` | 300, others talking | LibriSpeech dev | Tuning |
| `practice-112` | 112 mixed | LibriSpeech test-other | Tuning |
| `practice-320` | 320, others talking | LibriSpeech dev-other | First held-out test, for an earlier version that did not pass by its own rule. Practice since |
| **`heldout-800`** | 800, others talking | 130 readers of `train-clean-360` | Held out for micro-128 of 0.1 |
| **`heldout-800-b`** | 800, others talking | the next 130 readers | Held out for micro-64 |
| **`real-meetings-521`** | 459 with others talking, 62 with the wearer alone | 76 people from AMI, 26 from NOTSOFAR-1 | Held out for the forerunner of micro-128 0.2, practice since |

In the results files `micro-128-0.1` is the old network.

For both held-out sets, the weights, the call recipe and the rule for judging were written down before any of the audio existed, and each was scored once. Remake the calls with `prepare.py test --readers 130` and `make_calls.py --seed 1224 --calls 800`, then `prepare.py test --name test2 --avoid test --readers 130` and `make_calls.py --speech test2 --seed 1225 --calls 800`.

**The tests of 0.2.** `real-meetings-521` was sealed before its candidate was chosen: clips picked from transcripts alone by a rule and a seed, people who are in no practice clip, checksums of audio, texts and scoring script. A win needed all of these: fewer errors than `micro-32` and than no filter, each with its whole 95% interval below zero; not behind `micro-32` in either corpus; and with the wearer alone, less than 2 points worse than no filter with the whole interval.

- **The candidate passed, the first condition barely:** 9.94% against 10.81%, a lead of 0.87 points [0.02, 1.73]. Two other ways of counting, reported beside the verdict, reach past zero: 0.87 [-0.25, 2.30] when the AMI people are drawn by their group of four, and 0.69 [-0.07, 1.43] when each clip's errors are capped at its word count.
- **It was not released,** because the next test found that it shuts off distant callers. In the results file it is `micro-128-close`.
- **The released network** is the repaired one: 9.76%, a lead of 1.05 points [0.44, 1.77]. Its recipe was chosen partly on these clips, so for it this is a practice score.

Intervals draw people, with all their clips, within each corpus. The recognizer was trained on AMI recordings, so the AMI column deserves the most doubt.

**The echo test.** `echo-rooms` is made calls in the nine rooms of the BUT Speech@FIT Reverb Database, with LibriSpeech `train-clean-360` readers and DEMAND noises, none of them used before. The network, the clips and ten conditions were fixed first, and it was scored once. Nine held. The tenth did not: at 20 dB under the caller, the assistant's voice should not have been written down clearly more often than with `micro-32`, and it was, by 8.5 words of 100. So this network did not pass the test as a whole. It was released with that stated, because the version before it does more harm. Each clip is filtered whole. Then the caller's sentences and the pauses are heard one by one (`parts`, which decides) and the clip as a whole (`whole`). In `parts` with a second talker, words written in the caller's pauses (`written`) count as errors too. These clips are practice from now on.

**One comparison is left out.** The held-out tests were set up to compare Micro with a commercial filter. Vendor terms restrict publishing that kind of comparison, so neither its name nor its results are here. The only filters Micro is compared with are open-source ones, in [COMPARISON.md](COMPARISON.md). The comparison with no filter comes from the same runs, but was not the question the tests were set up to answer. The recognizer is unnamed for the same kind of reason, and its transcripts are not included.

**Real recordings.** `real-dinner-77` holds 77 clips from seven DiPCo dinner parties, scored once with each version. The clip list and its corrected transcripts come from a public benchmark with a non-commercial licence, so they are not included. The recordings themselves are openly licensed.

`real-meetings-115` holds 115 clips from the ICSI Meeting Corpus: 100 with other people talking and 15 with only the wearer. An open recognizer scored them, so compare those numbers only with each other. `benchmark/meetings.json` lists the clips and `benchmark/make_meetings.py` rebuilds them. `micro-32` and `micro-64` were neither trained nor chosen on them. `micro-128` since 0.2 was partly chosen on them.

`real-meetings-172` joins those 100 clips with 72 from the AMI Meeting Corpus, whose clip list and transcripts come from the same non-commercial benchmark as the dinner parties. So its clips are numbered and the list is not included.

## Lessons

- **A network learns the easiest sign, not the right one.** Echo separated callers from other people in the training calls, so it became the rule, and no test had a distant caller to show it. Every property that differs between the two groups needs calls where it does not.
- **Simulated gains did not carry over to a real room.** The larger networks won on every simulated set and lost to the older `micro-32` at real dinner parties. The likely cause is that training never contained voices as faint as the ones across a real table, so the larger networks learned to let them through. Version 0.2 confirms it: the same network, trained on calls with faint voices, no longer loses.

- **Varied voices mattered most.** A version trained on clean readers looked best on the practice calls, then lost its lead on new speakers. Adding hundreds of readers with accents and poor microphones fixed that. Tuning the gate and making the network bigger did not.
- **Send audio at a realistic pace.** To save time, calls were first sent at 10 times normal speed. The recognizer then dropped the start of sentences after a pause, which punished filters that make clean pauses. Those scores were thrown away. The numbers here come from sending speech at 5 times normal speed and pauses at normal speed, without ever catching up in a burst.
- **Any set you have looked at is practice.** Each new claim needs new speakers.

## Limits

- All sets except the dinner parties and the meetings are simulated. They share one recipe, and the test sets share noise clips and rooms with each other. No speaker, noise clip or room recording is shared with training, but the simulated rooms are: the test uses other positions in rooms that training also used. So the held-out sets are new in voices and sentences, not in rooms.
- The held-out readers speak clearly. Scores on the rougher voices in `practice-320` are worse for every version.
- Audiobook sentences are not conversation.
- One language. One hosted recognizer for the simulated calls and the dinner parties, an open one for the meetings.
