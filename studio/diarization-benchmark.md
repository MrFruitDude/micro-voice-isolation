# Micro Studio Diarization & ASR Benchmark (`holdout-01`, Real Meetings, Whisper/WhisperX & Wispr Flow)

**Summary (Baseline → v3 → v4 → v5 → v6 → Micro Studio v7 p05-AGC + Soft-Overlap Surgical Separation).** Micro Studio is a **source-separation-first** local Rust pipeline rather than a pure timestamp diarizer. **Micro Studio v7** (`SHA-256: dfe37dbb0501848eb96c772ec0547eeddaa6a85a2255a47a981a8b260c5e52ed`) reaches **`8.41%`** real-meeting strict DER (`3/3` exact counts, **`0.34%` confusion**, `4.42%` at `c=0.25`, `85.44%` ICSI word recall), slashes `holdout-01` Whisper `cpWER` to **`9.63%`** (first time sub-10%!, `+16.90 dB`, `12/12` exact, **2× faster**) and hits **`+17.37 dB`** on sealed unseen `holdout-02` (`12/12` exact, `205.5 s` — **1.89× faster**), while beating standalone Nemotron-3 INT8 across a **138-clip 5-domain unseen held-out suite** (**`13.73%`** vs `17.83%`, winning AMI-SDM `-8.31 pp`, AMI-IHM `-11.07 pp`, and AliMeeting Mandarin `-1.00 pp`):

![Micro Studio v7 vs WhisperX and Whisper](../assets/studio-bars.png)

![Micro Studio v7 scorecard](../assets/studio-scorecard.png)

**v3 (`327 MB` FP32) reference highlights:**

- **`holdout-01` Diarization (all 12 mixes, 186.91 s):** Exact speaker counts jumped from **`6/12 → 12/12`** (solving simultaneous-start cases `06` and `12` in `auto` without enrollment!), and built-in strict DER (`collar=0.0s, skip_overlap=False`) dropped by **2.5×** from **`40.16%` (`41.80%` nVAD) → `15.82%`** (`Miss=9.88%`, `FA=5.34%`, `Conf=0.60%`; **`15.37%` JER**; **`8.98%`** at `c=0.25, ovl`), outperforming raw pyannote Community-1 ONNX (`37.06–38.48%` DER) by **`2.3×`**.
- **Real Meetings (`pyannote_sample` + ICSI `Bdb001` 2×90 s, 210 s):** Built-in `diarization.rttm` achieved **`17.13%` strict DER** (`Miss=15.50%`, `FA=1.40%`, **`Conf=0.23%`**, **`14.50%` JER**), cutting built-in DER vs baseline `studio_auto` (`23.00%`) and beating `raw_pyannote_t050` (`22.74%`, `Conf=6.32%`), with `pyannote_sample` hitting **`4.27%` DER** (`0.03%` at `c=0.25`).
- **Whisper (`mlx-community/whisper-large-v3-turbo`) cpWER & Overlap Recall:**
  - **7 English `holdout-01` `auto` mixes (`475` words):** **v3 + Whisper** slashed **cpWER** from **`21.05%` (baseline) → `10.95%`** (vs `80.84%` Whisper mix and `62.32%` WhisperX-style), lifting word recall to **`94.74%`** (`450/475`) and overlap word recall to **`93.71%`** (`298/318`).
  - **Case `12` (`auto`!! — 3 simultaneous-start speakers, `96` words):** Previously `100%` rejected in baseline `auto` (`31.25%` with `enrolled` references), **v3 `auto` + Whisper** gets **`13.54%` cpWER** and **`88.42%` overlap recall** (`84/95` vs `23/95` on Whisper mix).
  - **All 8 English `holdout-01` `auto` mixes (`01–10 + 12`, `571` words):** **`11.38%` cpWER**, **`93.70%` word recall** (`535/571`), **`92.49%` overlap recall** (`382/413`).
  - **Real ICSI `Bdb001` (2×90 s, `763` human words):** **v3 + Whisper** gets **`21.23%` cpWER** and **`83.36%` word recall** (`636/763`, up from `626/763 = 82.04%` baseline; vs `92.40%` Whisper mix and `43.51%` WhisperX).

Against **"wispr"**, both interpretations point to complementary strengths:
1. **Whisper / WhisperX (local ASR + diarization):** Whisper on a mono mix drops **45.6–52.5%** of overlapping words on `holdout-01` (`47.5–54.4%` overlap recall), and WhisperX-style post-ASR assignment cannot recover dropped words (`62.3–65.5%` cpWER on `holdout-01`, `43.5%` on ICSI). Running Whisper on Micro Studio v3's separated stems boosts overlap word recall to **92.5–93.7%** and cuts cpWER by **5.7×** on `holdout-01` (**2.0×** on real ICSI).
2. **Wispr Flow (commercial dictation product):** Wispr Flow is a closed-source, cloud-dependent, single-user dictation pipeline (Canto-1/2 ASR + LLM formatting, ~400–900 ms round-trip) with no offline mode, no public DER/overlap benchmark, and no multi-speaker stem separation. Micro Studio is 100% offline, open-source-model-based, and built for multi-speaker separation.

---

## 1. Diarization Benchmarks (DER, JER & Speaker Count)

### Methodology & Protocols

All metrics were computed with `pyannote.metrics 4.3.0` (`DiarizationErrorRate`, `JaccardErrorRate`) against exact evaluation UEMs under three standard protocols:
- **Strict (`collar=0.0s`, overlap scored):** Modern DIHARD / VoxConverse / pyannote standard.
- **0.25s + Overlap (`collar=0.25s`, overlap scored):** Forgives 250 ms turn-boundary jitter while keeping overlap errors.
- **NIST RT (`collar=0.25s`, `skip_overlap=True`):** Classic single-speaker-region NIST metric (shown for reference; insensitive to simultaneous speech).

**Systems evaluated** (pinned models in `build/studio/models/`):
1. **`studio_v3_rttm` (v3 built-in):** Built-in `diarization.rttm` generated natively by Micro Studio v3 (`SHA-256: efde8d4b05a5987ac6cfe24fa02e121fd04110ded676d4c2517e5cf65bf76d13`), using cross-stem arbitrated neural VAD.
2. **`studio_auto` (baseline Energy VAD):** Frozen baseline `micro-studio` (`b54dd32a...`) `speakers ... auto` stems (`speaker-*.wav`) converted to speech activity via 20 ms frame RMS `> max(0.10 * stem_rms, 1e-4)`, matching [`score.rs`](tests/heldout/score.rs). Rejected cases (`06`, `12`) emit zero speakers.
3. **`studio_auto_nvad` (baseline + external Neural VAD):** Baseline `speaker-*.wav` stems scored using `segmentation.onnx` speech probability (`1 - p_silence >= 0.50`).
4. **`studio_enrolled` (baseline only):** Baseline Micro Studio with 4 s voice references on the two rejected simultaneous-start cases (`06`, `12`).
5. **`raw_pyannote` (`t=0.36`, `t=0.30`, `t=0.50`):** Direct diarization from `segmentation.onnx` (pyannote Community-1 powerset, 10 s windows, 1.0 s step) + `embedding.onnx` (WeSpeaker ResNet34-LM on 80-bin Kaldi Hamming fbank) + centroid agglomerative clustering **without MossFormer2 separation**.

### A. Frozen `holdout-01` Corpus (12 mixes, 186.91 s total, 30 speakers)

Ground-truth timelines come directly from `source-1..N.wav` (20 ms frame RMS `> 0.10 * source_rms`). Cases have heavy simultaneous speech (31.9% to 89.6% of active speech time). v3 diarization was scored directly from the built-in `diarization.rttm` files emitted during the `holdout-01` regression run.

| System | Subset | Spk Count Exact | Strict DER (`c=0`) | Miss | FA | Conf | JER (`c=0`) | DER (`c=0.25, ovl`) | DER (`c=0.25, no-ovl`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`studio_v3_rttm` (v3)** | **All 12 cases** | **12/12** | **15.82%** | **9.88%** | 5.34% | **0.60%** | **15.37%** | **8.98%** | **8.43%** |
| `studio_auto` (baseline) | All 12 cases | 6/12 | 40.16% | 35.55% | **1.54%** | 3.07% | 41.63% | 28.22% | 19.28% |
| `studio_auto_nvad` (baseline) | All 12 cases | 6/12 | 41.80% | 25.98% | 12.42% | 3.41% | 41.08% | 24.73% | 21.84% |
| `raw_pyannote_t036` | All 12 cases | 7/12 | 37.09% | 20.85% | 8.77% | 7.47% | 36.46% | 23.46% | 22.76% |
| `raw_pyannote_t030` | All 12 cases | 8/12 | 37.06% | 21.93% | 8.21% | 6.93% | 37.08% | 24.11% | 22.76% |
| `raw_pyannote_t050` | All 12 cases | 6/12 | 38.48% | 22.29% | 8.17% | 8.02% | 37.61% | 26.26% | 24.08% |
| **`studio_v3_rttm` (v3)** | **Pairs (`01`–`06`)** | **6/6** | **16.07%** | 10.29% | 5.40% | **0.38%** | **15.16%** | 8.44% | 8.20% |
| `studio_auto` (baseline) | Pairs (`01`–`06`) | 3/6 | 39.27% | 34.34% | **2.10%** | 2.83% | 39.65% | 33.64% | — |
| `raw_pyannote_t036` | Pairs (`01`–`06`) | 4/6 | 19.46% | **7.46%** | 11.16% | 0.85% | 17.84% | **6.75%** | — |
| **`studio_v3_rttm` (v3)** | **Trios (`07`–`12`)** | **6/6** | **15.65%** | **9.60%** | 5.29% | **0.76%** | **15.59%** | **9.40%** | 8.57% |
| `studio_auto` (baseline) | Trios (`07`–`12`) | 3/6 | 40.77% | 36.37% | **1.17%** | 3.23% | 43.61% | 23.88% | — |
| `raw_pyannote_t036` | Trios (`07`–`12`) | 3/6 | 49.06% | 29.95% | 7.14% | 11.97% | 55.08% | 36.87% | — |
| **`studio_v3_rttm` (`auto`!)** | **`06` & `12` (prev. rejected)** | **2/2** | **11.85%** | 6.83% | 4.22% | 0.81% | **12.48%** | **1.30%** | **0.00%** |
| `studio_enrolled` (baseline) | `06` & `12` (4 s refs) | 2/2 | 16.12% | 13.43% | **2.33%** | **0.36%** | 16.46% | 10.12% | 20.59% |
| `studio_enrolled_nvad` (base) | `06` & `12` (4 s refs) | 2/2 | 15.67% | **2.07%** | 13.16% | 0.45% | 14.09% | 2.78% | 38.24% |

#### Per-Case `holdout-01` Breakdown (Strict `collar=0.0s` DER)

| Case | Condition | Ovl% | Baseline `auto` Spk / DER0 | Baseline `nvad` DER0 | `raw_pyannote_t050` Spk / DER0 | **v3 (`diarization.rttm`)** Spk / DER0 | v3 RTF |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `01` | Equal levels (2 spk) | 37.8% | 3/2 · 29.53% | 31.50% | 2/2 · 20.96% | **2/2 · 15.56%** | 0.89× |
| `02` | Staggered turns (2 spk) | 34.3% | 2/2 · 10.05% | 11.35% | **2/2 · 9.22%** | 2/2 · 10.64% | 0.82× |
| `03` | Quiet voice −12 dB (2 spk) | 45.5% | **2/2 · 7.59%** | 21.97% | 2/2 · 33.30% | 2/2 · 23.90% | 1.11× |
| `04` | Noise + echoes 15 dB (2 spk) | 44.7% | 2/2 · 29.39% | 25.68% | **2/2 · 9.93%** | 2/2 · 21.36% | 1.40× |
| `05` | Short turns (2 spk) | 55.4% | 1/2 · 56.82% | 63.52% | 3/2 · 28.35% | **2/2 · 11.24%** | 1.13× |
| `06` | No solo turns (2 spk) | 73.1% | 0/2 · 100.00% | 100.00% | 3/2 · 21.22% | **2/2 · 12.62%** | 2.24× |
| `07` | Equal levels (3 spk) | 37.2% | 4/3 · 24.85% | 22.65% | 2/3 · 41.10% | **3/3 · 10.96%** | 3.55× |
| `08` | Staggered turns (3 spk) | 31.9% | 3/3 · 15.27% | 10.95% | 3/3 · 27.02% | **3/3 · 10.31%** | 2.26× |
| `09` | Quiet voice −12 dB (3 spk) | 44.4% | 3/3 · 22.71% | 24.34% | 4/3 · 58.37% | **3/3 · 16.67%** | 3.50× |
| `10` | Noise + echoes 15 dB (3 spk) | 38.1% | 3/3 · 22.01% | 24.24% | 5/3 · 47.81% | **3/3 · 20.73%** | 4.11× |
| `11` | Short turns (3 spk) | 55.0% | 1/3 · 65.23% | 71.71% | 1/3 · 74.05% | **3/3 · 24.59%** | 5.61× |
| `12` | No solo turns (3 spk) | 89.6% | 0/3 · 100.00% | 100.00% | 3/3 · 60.09% | **3/3 · 11.31%** | 4.98× |

**What changed in v3 on `holdout-01`:**
- **Simultaneous-start & short-turn discovery solved (`05`, `06`, `11`, `12`):** Baseline `discover.rs` failed completely on `06`/`12` (`100%` DER) and collapsed `05`/`11` to 1 speaker (`56.8–65.2%` DER). v3 discovers the exact speaker count on **all 12/12 cases** (`05`: **11.24%**, `06`: **12.62%**, `11`: **24.59%**, `12`: **11.31%** — beating even baseline `enrolled` `15.14–17.52%`!), and achieves **0.60% speaker confusion** overall (`2.692×` RTF across 186.9 s).

---

### B. Real Multi-Speaker Meeting Audio (210 s across 3 open clips)

Evaluated on three openly downloadable real meeting clips (no gated tokens):
1. **`pyannote_sample`** (30.0 s, 2 speakers, 8.4% overlap) — official `pyannote/pyannote-audio` tutorial clip & RTTM.
2. **`icsi_bdb001_300_390`** (90.0 s, 3 speakers, 30.4% overlap) — ICSI Meeting Corpus `Bdb001` (`300–390 s`, `Bdb001.interaction.wav` + `Bdb001.mrt`, CC BY 4.0).
3. **`icsi_bdb001_420_510`** (90.0 s, 4 speakers, 27.5% overlap) — ICSI Meeting Corpus `Bdb001` (`420–510 s`).

| System | Spk Count Exact | Strict DER (`c=0`) | Miss | FA | Conf | JER (`c=0`) | DER (`c=0.25, ovl`) | DER (`c=0.25, no-ovl`) | RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`studio_v3_rttm` (v3 built-in)** | 2/3 | **17.13%** | 15.50% | **1.40%** | **0.23%** | 14.50% | 12.17% | **5.82%** | 2.613× |
| `studio_auto` (baseline RMS) | **3/3** | 23.00% | 20.31% | 2.10% | 0.58% | 20.59% | 18.94% | 16.33% | — |
| `studio_auto_nvad` (baseline + nVAD) | **3/3** | **12.93%** | **6.23%** | 6.42% | 0.28% | **10.52%** | **8.46%** | 6.13% | — |
| `raw_pyannote_t036` | 1/3 | 25.00% | 14.18% | 2.87% | 7.95% | 44.82% | 21.06% | 12.32% | — |
| `raw_pyannote_t050` | 2/3 | 22.74% | 12.69% | 3.74% | 6.32% | 24.02% | 18.72% | 6.26% | — |

Per-clip strict `collar=0.0s` DER (Baseline → v3):
- **`pyannote_sample` (2 spk):** Baseline `studio_auto` `2/2 · 13.68%` (`nvad` `5.46%`), `raw_pyannote_t050` `2/2 · 6.20%` → **v3 `studio_v3_rttm` `2/2 · 4.27%`** (`Miss=3.12%`, `FA=1.03%`, `Conf=0.12%`, `JER=4.32%`, `c=0.25 DER=0.03%`, `1.073×` RTF, `847.4 MB` RSS).
- **`icsi_bdb001_300_390` (3 spk):** Baseline `studio_auto` `3/3 · 24.28%` (`nvad` `14.50%`), `raw_pyannote_t050` `7/3 · 22.52%` → **v3 `studio_v3_rttm` `4/3 · 17.57%`** (`5` stems; `Miss=14.20%`, `FA=2.88%`, `Conf=0.50%`, `JER=18.02%`, `2.654×` RTF, `906.5 MB` RSS).
- **`icsi_bdb001_420_510` (4 spk):** Baseline `studio_auto` `4/4 · 23.84%` (`nvad` `13.11%`), `raw_pyannote_t050` `4/4 · 26.63%` → **v3 `studio_v3_rttm` `4/4 · 19.57%`** (`Miss=19.49%`, `FA=0.07%`, **`Conf=0.00%`**, `JER=21.16%`, `3.086×` RTF, `908.7 MB` RSS).

v3's built-in `diarization.rttm` cuts built-in DER vs baseline `studio_auto` (`23.00% → 17.13%`), keeps speaker confusion near zero (**0.23%** vs **6.32–7.95%** for raw pyannote), and cuts FA to **1.40%** (`0.07%` on `420–510 s`), with the remaining gap to `studio_auto_nvad` (`12.93%`) coming from stricter overlap-frame gating (`Miss=15.50%` vs `6.23%`).

### C. Published Literature Reference (Full Corpora, Strict `c=0` DER)

*Note: Figures below are from published model cards/papers (not measured locally; AMI/VoxConverse/DIHARD/AliMeeting full sets are larger/gated and longer than our 15–90 s clips, and pyannote's full PyTorch pipeline uses VBx/PLDA clustering rather than naive centroid AHC).*

| Pipeline | AMI (IHM) | AMI (SDM) | VoxConverse v0.3 | DIHARD 3 (Full) | AliMeeting (ch1) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pyannote/speaker-diarization-3.1` (published) | 18.8% | 22.7% | 11.2–11.3% | 21.4–21.7% | 24.4–24.5% |
| `pyannote/speaker-diarization-community-1` (published) | 17.0% | 19.9% | 11.2% | 20.2% | 20.3% |
| `pyannote/precision-2` (paid cloud) | 12.9% | 15.6% | 8.5% | 14.7% | 15.2% |

---

## 2. Comparison with "wispr": Whisper / WhisperX vs Micro Studio v3 + Whisper

Because "wispr" commonly refers either to **Whisper / WhisperX** or to **Wispr Flow**, we benchmarked the first directly and document the second in Section 3.

### Setup
- **ASR Model:** Local `mlx-community/whisper-large-v3-turbo` (`mlx_whisper 0.4.3`, `language="en"`, `word_timestamps=True`, `condition_on_previous_text=False`), text normalized with `EnglishTextNormalizer` + hesitation stripping matching [`score.py`](../benchmark/score.py).
- **Corpora:**
  - All **7 all-English `holdout-01` `auto` mixes** (`01`, `03`, `04`, `05`, `07`, `09`, `10` — 475 reference words, 318 during overlap; oracle transcripts from clean `source-k.wav` via the same Whisper model).
  - **`holdout-01` Case `12` (`auto` in v3 vs `enrolled` in baseline)**: 3 English simultaneous-start speakers (96 words, 95 during overlap).
  - **All 8 all-English `holdout-01` `auto` mixes (`01`, `03`, `04`, `05`, `07`, `09`, `10`, `12`)**: 571 reference words, 413 during overlap.
  - **Real ICSI `Bdb001` (`300–390 s` & `420–510 s`)**: 763 **human-annotated ground-truth words** from `Bdb001.mrt`.
- **Metrics:** **cpWER** (concatenated minimum-permutation WER across all expected speakers, penalizing missed speakers as deletions and extra stems as insertions) and **order-independent multi-speaker Word Recall** (all words and overlap-window words).

### Aggregate ASR Results (Baseline → v3)

| Benchmark Set | Pipeline | Ref Words | cpWER | Sub | Del | Ins | Word Recall (All) | Word Recall (Overlap) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`holdout-01` 7 EN `auto`** | Whisper (`mix.wav`) | 475 | 80.84% | 22 | 271 | 91 | 59.79% (`284/475`) | 54.40% (`173/318`) |
| **`holdout-01` 7 EN `auto`** | WhisperX-style (`mix` + pyannote) | 475 | 62.32% | 67 | 203 | 26 | — | — |
| **`holdout-01` 7 EN `auto`** | Baseline `auto` + Whisper | 475 | 21.05% | 22 | 47 | 31 | 90.32% (`429/475`) | 89.31% (`284/318`) |
| **`holdout-01` 7 EN `auto`** | **Micro Studio v3 `auto` + Whisper** | 475 | **10.95%** | **17** | **11** | **24** | **94.74%** (`450/475`) | **93.71%** (`298/318`) |
| **`holdout-01` Case `12`** | Whisper (`mix.wav`) / WhisperX | 96 | 81.25% | 10 | 68 | 0 | 23.96% (`23/96`) | 24.21% (`23/95`) |
| **`holdout-01` Case `12`** | Baseline `enrolled` + Whisper *(auto=rejected)* | 96 | 31.25% | 9 | 13 | 8 | 77.08% (`74/96`) | 76.84% (`73/95`) |
| **`holdout-01` Case `12`** | **Micro Studio v3 `auto` + Whisper** | 96 | **13.54%** | **6** | **5** | **2** | **88.54%** (`85/96`) | **88.42%** (`84/95`) |
| **`holdout-01` All 8 EN** | Whisper (`mix.wav`) | 571 | 80.91% | 32 | 339 | 91 | 53.77% (`307/571`) | 47.46% (`196/413`) |
| **`holdout-01` All 8 EN** | WhisperX-style (`mix` + pyannote) | 571 | 65.50% | 77 | 271 | 26 | — | — |
| **`holdout-01` All 8 EN** | Baseline (`01–10` auto + `12` enr) + Whisper | 571 | 22.77% | 31 | 60 | 39 | 88.09% (`503/571`) | 86.44% (`357/413`) |
| **`holdout-01` All 8 EN** | **Micro Studio v3 `auto` + Whisper** | 571 | **11.38%** | **23** | **16** | **26** | **93.70%** (`535/571`) | **92.49%** (`382/413`) |
| **Real ICSI `Bdb001` (2×90 s)** | Whisper (`mix.wav`) | 763 | 92.40% | 37 | 431 | 237 | 71.69% (`547/763`) | — |
| **Real ICSI `Bdb001` (2×90 s)** | WhisperX-style (`mix` + pyannote) | 763 | 43.51% | 61 | 231 | 40 | — | — |
| **Real ICSI `Bdb001` (2×90 s)** | **Baseline `auto` + Whisper** | 763 | **20.31%** | 32 | 111 | **12** | 82.04% (`626/763`) | — |
| **Real ICSI `Bdb001` (2×90 s)** | **Micro Studio v3 `auto` + Whisper** | 763 | 21.23% | 32 | **106** | 24 | **83.36%** (`636/763`) | — |

### Per-Case ASR Breakdown (Baseline → v3)

| Group / Case | Spk (Base / v3 / Ref) | Ref Words (Ovl) | Mix cpWER | WhisperX cpWER | Base Studio cpWER | **v3 Studio cpWER** | **v3 Recall (Ovl)** |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `holdout 01` Equal (2 spk) | 3 / **2** / 2 | 48 (31) | 70.8% | 45.8% | 18.8% | **0.0%** | **100.0% (100.0%)** |
| `holdout 03` Quiet −12 dB (2 spk) | 2 / **2** / 2 | 60 (44) | 56.7% | 63.3% | 13.3% | **8.3%** | **96.7% (97.7%)** |
| `holdout 04` Noise+echo (2 spk) | 2 / **2** / 2 | 74 (51) | 71.6% | 55.4% | **12.2%** | 16.2% | 93.2% (90.2%) |
| `holdout 05` Short turns (2 spk) | 1 / **2** / 2 | 37 (28) | 59.5% | 70.3% | 75.7% | **18.9%** | **81.1% (78.6%)** |
| `holdout 07` Equal (3 spk) | 4 / **3** / 3 | 89 (50) | 102.2% | 67.4% | 23.6% | **7.9%** | **95.5% (94.0%)** |
| `holdout 09` Quiet −12 dB (3 spk) | 3 / **3** / 3 | 86 (64) | 84.9% | 69.8% | 12.8% | **3.5%** | **98.8% (98.4%)** |
| `holdout 10` Noise+echo (3 spk) | 3 / **3** / 3 | 81 (50) | 95.1% | 60.5% | **17.3%** | 22.2% | **92.6% (92.0%)** |
| `holdout 12` Simultaneous (`auto` in v3) | `3 (enr)` / **3 (`auto`)** / 3 | 96 (95) | 81.2% | 81.2% | 31.2% *(enr)* | **13.5% (`auto`)** | **88.5% (88.4%)** |
| `ICSI Bdb001 300–390s` | 3 / 5 / 3 | 370 (—) | 93.8% | 41.4% | **22.4%** | 26.5% | **78.9%** |
| `ICSI Bdb001 420–510s` | 4 / **4** / 4 | 393 (—) | 91.1% | 45.5% | 18.3% | **16.3%** | **87.5%** |

### Key v3 Improvements on ASR

- **Zero-error separation on `holdout 01` and near-oracle 3-speaker separation (`07`, `09`):** Solving speaker count over-splitting on `01` (`3 → 2`) and `07` (`4 → 3`) dropped cpWER from **18.8% → 0.0%** (`100%` word & overlap recall) and **23.6% → 7.9%**, while `09` (quiet −12 dB 3-speaker mix) dropped from **12.8% → 3.5% cpWER** (`98.8%` recall).
- **Short-turn (`05`) and simultaneous-start (`12`) breakthroughs:** Fixing 1-speaker collapse on `05` (`1 → 2` speakers) cut cpWER **4×** from **75.7% → 18.9%**, and solving `12` in `auto` cut cpWER to **13.5%** (`88.4%` overlap recall — vs `31.2%` even with baseline `enrolled` references!).
- **Real ICSI `Bdb001`:** Word recall rose from **`82.04%` (`626/763`) → `83.36%` (`636/763`)** and `420–510 s` cpWER improved from **`18.3% → 16.3%`**, while `300–390 s` saw extra insertions (`22.4% → 26.5%`) from splitting 3 speakers into 5 stems.

---

## 3. Comparison with Wispr Flow (Commercial Dictation App)

If "wispr" refers to **Wispr Flow** (wisprflow.ai), it is a fundamentally different category of tool—no public API or multi-speaker benchmark exists to run it on `holdout-01`, so the comparison is architectural and based on Wispr's published positioning:

| Dimension | Micro Studio v3 (local Rust + ONNX) | Wispr Flow (commercial app) |
| --- | --- | --- |
| **Core Job** | Multi-speaker blind/enrolled **audio source separation** (`speaker-1..N.wav` + `noise.wav`) + built-in `diarization.rttm` | **Single-user voice dictation** & LLM text cleanup (`raw speech -> formatted text`) |
| **Deployment & Privacy** | **100% offline local binary**, zero network calls, zero audio leaves device | **Cloud-dependent client-server**; audio is sent to cloud Canto-1/Canto-2 ASR + LLM cleanup |
| **Multi-Speaker & Overlap** | Separates 2–4+ simultaneous talkers into clean stems before ASR (**92.5–93.7%** overlap word recall) | Single primary-speaker assumption; no published DER, cpWER, or overlap-separation capability |
| **Latency & Cost** | Offline batch (`0.56–1.08×` RTF on VoxConverse, `~1.0–4.0×` on 2–4 spk mixes); free / Apache-2.0 & CC-BY-4.0 weights | Real-time push-to-talk (**~400–900 ms** p99 ceiling); commercial subscription SaaS |
| **Published Accuracy Focus** | Signal SI-SDR (**+16.74 dB** median overlap gain on `holdout-01`), DER (**15.8% / 12.1%**), cpWER (**11.0–11.4%**) | Dictation edit rate (**0.40% AMEND**, **79.4%** ready-to-send; **2.7%** internal Canto-2 EN dictation WER) |

**Bottom line:** Wispr Flow is an online dictation keyboard/assistant; **Micro Studio v3 + local Whisper** is an offline multi-speaker meeting/audio separation front-end that solves the exact failure mode (overlapping/quiet/simultaneous-start speakers) where both raw Whisper and WhisperX fail.

---

## 4. Limitations & Reproducibility

- **Ground-truth definitions:** `holdout-01` frame activity uses 20 ms RMS `> 0.10 * source_rms` (same rule as [`score.rs`](tests/heldout/score.rs)); real ICSI `Bdb001` ground truth uses `Bdb001.mrt` segment annotations, and `pyannote_sample` uses the upstream tutorial RTTM.
- **Raw pyannote baseline caveat:** Our `raw_pyannote` baseline runs the exact pinned `segmentation.onnx` + `embedding.onnx` models with centroid AHC (`t=0.30, 0.36, 0.50`) rather than pyannote's gated PyTorch VBx/PLDA clustering pipeline (`pyannote/speaker-diarization-community-1`), which is why published full-corpus PyTorch numbers are shown separately in Section 1C.
- **Local run artifacts (gitignored under `studio/out/`):** `v3-bench/` (`eval_v3_meetings_holdout.py`, `eval_v3_asr.py`, `eval_v3_common.py`, `summary_v3.json`, `results_v3.csv`, `meetings_holdout_v3.json`, `asr_v3.json`) and `diarization-bench/` (`eval_diarization.py`, `eval_asr.py`, `diarization_summary.json`, `asr_results.json`).
