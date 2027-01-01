# Studio holdout 02 • locked design

Select one original-language English (`eng`) microphone recording from each of 30 separately billed 40C3 solo talks recorded in Hamburg on 27 to 30 December 2026, after the latest pinned ONNX artifact on 22 December 2026. Exclude every talk ID and every presenter from `holdout-01` (`tests/heldout/sources.tsv`), as well as our private memo, training and development banks, previously evaluated speech, simultaneous interpretation feeds, multi-presenter panels/reviews, non-CC-BY-4.0 recordings, and repeat presenters.

## Deterministic selection rule (fixed before inspecting audio)

From `out/holdout-data/catalog.json` (214 40C3 events):
1. Require slug matching `^40c3-[0-9]{4}-` (main-stage 40C3 talks, excluding `c3lounge` music sets).
2. Require `original_language == "eng"` and English talk description (excluding catalog-mislabeled German talk `3738`).
3. Require exactly one credited person (`persons.len() == 1`), non-empty and not `"Unnamed speaker"`, and exclude multi-team review `3358` ("40C3 Infrastructure Review").
4. Require recording date in `2026-12-27`..=`2026-12-30`, talk duration `>= 900` seconds, and CC BY 4.0 license (`creativecommons.org/licenses/by/4.0`).
5. Exclude all 30 talk IDs and all 30 presenters (case-insensitive) from `tests/heldout/sources.tsv` (which also excludes repeat presenter talk `2813`), and exclude `2894` (metadata previously fetched during `holdout-01` preparation and first-name overlap with `holdout-01`).
6. Sort the 56 remaining eligible unique-presenter English talks by ascending `SHA-256("studio-holdout-02:" + id)` and take the first 30 with an original `eng` MP3 in `folder == "mp3"`. Zero model-based selection.

## Audio extraction and pre-inference quality check

Extract exactly 288,000 bytes starting at offset `5760000` (bytes `5760000..=6047999`) from each 128 kb/s MP3. Decode with FFmpeg 8.0.1 using `-ss 1 -t 16 -map 0:a:0 -ar 16000 -ac 1 -c:a pcm_s16le -flags:a +bitexact -fflags +bitexact` (discarding one second for decoder priming and keeping 16 seconds = 256,000 samples).

Before running any separator or model inference, inspect every isolated 16-second clip by acoustic screening and listening for clipping, music, applause, additional talkers, playback, or extended silence. For unusable clips, archive the initial excerpt (`*.first.{mp3,wav}`), advance the byte offset by `1,920,000` (2 minutes at 128 kb/s), re-decode, and re-verify:
- `2691` (Lawrence Piao): 3.82 s silent gap (`2.78–6.60 s`) at `5760000`; advanced to `7680000`, verified clean.
- `3793` (Özcan Oğuz): audience applause (`12.5–16.0 s`) at `5760000`; advanced to `7680000`, verified clean.
All other 28 clips passed at `5760000`. All 30 speakers remained in their deterministic order.

## Cases, scoring, and sealing

Cases 01 to 06 take two sources apiece; cases 07 to 12 take three apiece, using the exact same shared scene generator (`tests/heldout/fixtures.rs`) and scorer (`tests/heldout/score.rs`) as `holdout-01`. Each group runs equal levels, staggered turns, a final voice 12 dB down, added echoes and colored noise at 15 dB SNR, short turns, then a simultaneous start without scheduled solos. Every case uses new people with no sample reuse within a case. Use only the mono mix and `auto` for the primary trial; separately, for cases 06 and 12 only, supply the unused final four seconds (`12–16 s`) of each source as references and report those two diagnostic trials separately.

The primary outcome is the number of expected voices with positive active-overlap SI-SDR gain, alongside median overlap gain across all 30 expected voices and automatic speaker-count accuracy across all 12 cases (including documented discovery rejections scored as zero outputs and −60 dB before subtracting mixture baseline).

Lock the protocol, manifest, corpus checker, shared fixtures, and shared scorer via `tests/heldout2/benchmark.sha256` before viewing any separator output. Compare frozen baseline and candidate builds on the identical locked protocol via `STUDIO_BIN`. Never optimize, tune thresholds, or train on `holdout-02`.
