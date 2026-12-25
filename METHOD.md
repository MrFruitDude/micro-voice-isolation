# Method

## How the filter works

Every 32 ms:

1. **Listen.** Take the energy in 128 frequency bins of the last 32 ms and turn it into 80 numbers: the level in 32 bands, how each differs from its recent average, and how 8 wider bands compare with their recent peaks.
2. **Decide.** One dense layer and two small recurrent layers (32, 64 or 128 units) answer two questions: is the nearby caller speaking, and how much of each 1 kHz band belongs to them.
3. **Act.** The first answer opens or closes a gate. The second sets eight band gains while the gate is open. A 7-tap filter applies both to the original samples.

The gate shuts completely between the caller's phrases. That is where most of the benefit comes from: with no sound, a recognizer has nothing to write down. Between shipped sizes only the network changes.

The weights are 16-bit integers. The layout guarantees that no sum can overflow 32 bits, and a test checks it.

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

**This will not reproduce the shipped weights exactly.** They came out of a chain of runs, each starting from the one before:

| | Chain |
|---|---|
| micro-32 | From scratch on 1,515 utterances ([first/](training/first/)): 15,000 steps on 8 s mixtures, then 9,500 on 25 s ones. |
| micro-64 | micro-32, several short 32-unit runs, widened to 64 and trained 1,800 steps on clean readers, 3,000 steps with 186 varied readers, 9,000 steps with all readers (`--seed 41`). |
| micro-128 | The same 1,800-step network, widened to 128, 8,000 steps with 186 varied readers, 9,000 steps with all readers (`--seed 31`). |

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
| **`heldout-800`** | 800, others talking | 130 readers of `train-clean-360` | Held out for micro-128 |
| **`heldout-800-b`** | 800, others talking | the next 130 readers | Held out for micro-64 |

For both held-out sets, the weights, the call recipe and the rule for judging were written down before any of the audio existed, and each was scored once. Remake the calls with `prepare.py test --readers 130` and `make_calls.py --seed 1224 --calls 800`, then `prepare.py test --name test2 --avoid test --readers 130` and `make_calls.py --speech test2 --seed 1225 --calls 800`.

**One comparison is left out.** The held-out tests were set up to compare Micro with a commercial filter. Vendor terms restrict publishing that kind of comparison, so neither its name nor its results are here. The only filters Micro is compared with are open-source ones, in [COMPARISON.md](COMPARISON.md). The comparison with no filter comes from the same runs, but was not the question the tests were set up to answer. The recognizer is unnamed for the same kind of reason, and its transcripts are not included.

**Real recordings.** `real-dinner-77` holds 77 clips from seven DiPCo dinner parties, scored once with each version. The clip list and its corrected transcripts come from a public benchmark with a non-commercial licence, so they are not included. The recordings themselves are openly licensed.

`real-meetings-115` holds 115 clips from the ICSI Meeting Corpus: 100 with other people talking and 15 with only the wearer. An open recognizer scored them, so compare those numbers only with each other. `benchmark/meetings.json` lists the clips and `benchmark/make_meetings.py` rebuilds them. No version in this repository was trained or chosen on them.

`real-meetings-172` joins those 100 clips with 72 from the AMI Meeting Corpus, whose clip list and transcripts come from the same non-commercial benchmark as the dinner parties. So its clips are numbered and the list is not included.

## Lessons

- **Simulated gains did not carry over to a real room.** The larger networks won on every simulated set and lost to the older `micro-32` at real dinner parties. The likely cause is that training never contained voices as faint as the ones across a real table, so the larger networks learned to let them through. This is being tested.

- **Varied voices mattered most.** A version trained on clean readers looked best on the practice calls, then lost its lead on new speakers. Adding hundreds of readers with accents and poor microphones fixed that. Tuning the gate and making the network bigger did not.
- **Send audio at a realistic pace.** To save time, calls were first sent at 10 times normal speed. The recognizer then dropped the start of sentences after a pause, which punished filters that make clean pauses. Those scores were thrown away. The numbers here come from sending speech at 5 times normal speed and pauses at normal speed, without ever catching up in a burst.
- **Any set you have looked at is practice.** Each new claim needs new speakers.

## Limits

- All sets except the dinner parties and the meetings are simulated. They share one recipe, and the test sets share noise clips and rooms with each other. No speaker, noise clip or room recording is shared with training, but the simulated rooms are: the test uses other positions in rooms that training also used. So the held-out sets are new in voices and sentences, not in rooms.
- The held-out readers speak clearly. Scores on the rougher voices in `practice-320` are worse for every version.
- Audiobook sentences are not conversation.
- One language, and one recognizer for everything except the meetings.
