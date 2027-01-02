# Micro Studio Standard-Corpus Diarization & Cost-Performance Benchmark (`AMI-SDM`, `VoxConverse` & Wide 5-Domain Unseen Suite)

## Micro Studio v7 Headline (p05 Noise-Floor AGC + Solo-Sufficiency Routing + Soft-Overlap Surgical Separation)

**Micro Studio v7** (`SHA-256: dfe37dbb0501848eb96c772ec0547eeddaa6a85a2255a47a981a8b260c5e52ed`, calibrated strictly on `AMI-SDM validation` + `VoxConverse dev` with **zero test-set tuning**) was evaluated head-to-head against standalone **NVIDIA Nemotron-3-Diarization INT8 (`101 MB`, no stems)** on a **138-clip (96.8 min) 5-domain brand-new unseen held-out suite** plus all frozen official suites:

### 1. Wide 5-Domain Unseen Held-Out Suite (138 Clips, Zero Test Tuning, `0` PCM Errors)

| Unseen Held-Out Corpus | Clips (Audio) | **Micro Studio v7 (`+ stems`, CPU)** | **Standalone Nemotron-3 INT8 (`no stems`)** | Delta (`v7 − Nem3`) | v7 Exact Spk | v7 RTF | PCM Err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AMI-SDM `test` WIDE** *(t=60/360/540s, disjoint)* | 48 (36.0 min) | **17.48%** *(c25: 13.78%)* | 25.79% *(c25: 23.13%)* | **-8.31%** | **25/48** *(vs 22/48)* | 0.375× | **0** |
| **AMI-IHM `test`** *(headset meetings)* | 16 (12.0 min) | **15.31%** *(c25: 12.07%)* | 26.38% *(c25: 24.52%)* | **-11.07%** | **14/16** *(vs 12/16)* | 0.383× | **0** |
| **AliMeeting Mandarin** *(far-field dense ovl)* | 6 (4.5 min) | **16.50%** *(c25: **10.35%**)* | 17.50% *(c25: 11.29%)* | **-1.00%** | **5/6** *(vs 5/6)* | 1.769× | **0** |
| **CALLHOME English** *(8 kHz telephone calls)* | 28 (21.0 min) | **14.99%** *(0.23% conf)* | 14.92% *(0.26% conf)* | +0.07% | **28/28** *(vs 28/28)* | 0.203× | **0** |
| **VoxConverse WIDE** *(unseen shards 1–10)* | 40 (23.3 min) | **5.77%** *(c25: 3.65%)* | 5.07% *(c25: 2.96%)* | +0.70% | **35/40** *(vs 35/40)* | 0.139× | **0** |
| **ALL 5 UNSEEN CORPORA (AGGREGATE)** | **138 (96.8 min)** | **13.73%** *(c25: **9.97%**)* | **17.83%** *(c25: 14.58%)* | **-4.10%** | **107/138** *(vs 102/138)* | **0.347×** | **0** |

*(Replacing v6's `>= 29%` blind-fallback heuristic with a principled solo-sufficiency check (`nem_ovl >= 0.58 || solo_ratio < 0.30`) cut `AliMeeting Mandarin` DER by **-12.75 pp** from `29.25% → 16.50%` and sped up `holdout-01`/`holdout-02` by **~2×**.)*

![Micro Studio v7 vs NVIDIA Nemotron-3 across 5 unseen held-out domains](../assets/wide-unseen-vs-nemotron.png)

### 2. Frozen Official Standard Corpora (`AMI-SDM test` 16 + `VoxConverse test` 22)

| Corpus / Slice | System | Stems? | Exact Spk | Strict DER (`c=0`) | Miss | FA | Conf | DER (`c=0.25`) | RTF (CPU) | `CX32` (`$/hr`) | Med RSS |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AMI-SDM `test` (`n=16`)** | **Micro Studio v7 (p05-AGC + Soft-Ovl)** | **Yes (`0` err)** | **10/16** | **15.28%** | 9.9% | **3.7%** | **1.7%** | **12.03%** | 0.358× | **$0.0054** | **506 MB** |
| **AMI-SDM `test` (`n=16`)** | Micro Studio v6 (HPF-AGC Fusion) | Yes (`0` err) | 10/16 | 15.72% | 9.8% | 4.1% | 1.8% | 12.52% | 0.280× | $0.0042 | 512 MB |
| **AMI-SDM `test` (`n=16`)** | Micro Studio v4 (`95 MB` VBx) | Yes (`0` err) | 6/16 | 18.73% | 9.2% | 3.3% | 6.3% | 15.19% | 0.368× | $0.0055 | 704 MB |
| **AMI-SDM `test` (`n=16`)** | `Nemotron-3 INT8` *(same 16 clips)* | No | 12/16 | 25.16% | 21.5% | 2.5% | 1.2% | 22.81% | 0.003× | $0.006 *(GPU)* | — |
| **AMI-SDM `test` (`n=16`)** | Micro Studio v3 (`327 MB`) | Yes | 7/16 | 26.85% | 13.0% | 6.7% | 7.2% | 23.01% | 1.864× | $0.0280 | 865 MB |
| **VoxConverse `test` All (`n=22`)** | **Micro Studio v7 (p05-AGC + Soft-Ovl)** | **Yes (`0` err)** | **21/22** | **4.99%** | **1.7%** | 3.1% | **0.3%** | **3.05%** | **0.135×** | **$0.0020** | **315 MB** |
| **VoxConverse `test` `≤6` (`n=11`)** | **Micro Studio v7 (p05-AGC + Soft-Ovl)** | **Yes (`0` err)** | **11/11** | **5.57%** | **1.0%** | 4.6% | **0.0%** | **4.01%** | **0.043×** | **$0.0006** | **236 MB** |
| **VoxConverse `test` `>6` (`n=11`)** | **Micro Studio v7 (p05-AGC + Soft-Ovl)** | **Yes (`0` err)** | **10/11** | **4.47%** | **2.2%** | **1.8%** | **0.5%** | **2.17%** | **0.226×** | **$0.0034** | **443 MB** |
| **VoxConverse `test` All (`n=22`)** | Micro Studio v6 (HPF-AGC Fusion) | Yes (`0` err) | 21/22 | 5.08% | 2.0% | 2.9% | 0.3% | 3.16% | 0.132× | $0.0020 | 311 MB |
| **VoxConverse `test` All (`n=22`)** | Micro Studio v4 (`95 MB` VBx) | Yes (`0` err) | 13/22 | 10.96% | 2.9% | 3.4% | 4.6% | 7.94% | 0.143× | $0.0021 | 190 MB |
| **VoxConverse `test` All (`n=22`)** | `Nemotron-3 INT8` *(same 22 clips)* | No | 21/22 | 4.01% | 2.0% | 1.8% | 0.2% | 2.03% | 0.003× | $0.006 *(GPU)* | — |

- **Real meetings (`ICSI Bdb001` + `pyannote_sample`, 210 s):** v7 holds **`8.41%`** strict DER (`3/3` exact, `0.34%` confusion, `4.42%` at `c=0.25`) and lifts ICSI Whisper word recall to **`85.44%`** (with `25.82%` cpWER due to extra insertions on quiet overlap stems).
- **Separation quality (`holdout-01` + sealed `holdout-02`):** v7 reaches **`+16.90 dB`** on `holdout-01` (`30/30`, `12/12`, **`9.63%`** Whisper cpWER — first time sub-10%!, **2× faster**) and a new record **`+17.37 dB`** on sealed unseen `holdout-02` (`30/30`, `12/12`, **`205.5 s` — 1.89× faster**), while holding **`+15.58 dB`** (`4/4` exact, `0` PCM errors) on the 4-way simultaneous edge test.

![Performance vs Cost Pareto frontier on AMI-SDM and VoxConverse](../assets/pareto-performance-cost.png)

![Competing diarization models on AMI-SDM and VoxConverse](../assets/competitors-bars.png)

![Competing diarization models scorecard](../assets/competitors-scorecard.png)

---

**Historical Baseline → v3 Details.** We evaluated **Micro Studio v3** (`SHA-256: efde8d4b05a5987ac6cfe24fa02e121fd04110ded676d4c2517e5cf65bf76d13`) against the frozen baseline `micro-studio` (`SHA-256: b54dd32ac89957ac5e7446a4a5022d98ad5fe748214568a6471fd6c7f0e7f4e4`) on the **exact same 38 clips totaling 1,490.0 s (24.83 min)** across two standard open corpora from HuggingFace (`diarizers-community/ami` config `sdm` split `test`, and `diarizers-community/voxconverse` split `test`), scored with `pyannote.metrics 4.3.0` under the strict **`collar=0.0 s, skip_overlap=False`** protocol. **v3** introduces built-in cross-stem arbitrated neural-VAD diarization (`diarization.rttm`), `MAX_SPEAKERS=16`, far-field adaptive discovery, and overlap-gated fast paths:

- **AMI-SDM (`n=16` official test meetings, 45 s excerpts = 720.0 s):**
  - **v3 (`studio_v3_rttm`, built-in `diarization.rttm`):** **26.85% DER** (`Miss=13.01%`, `FA=6.66%`, `Conf=7.17%`), **47.65% JER** (down from `67.79%` baseline `studio_auto` and `57.76%` `studio_auto_nvad`), **`7/16` exact speaker counts** (up from `3/16`, matching `raw_pyannote_t050`), **`1.864× RTF`**, `914.8 MB` max RSS (`$0.028/audio-hr` on Hetzner `CX32`, `$0.242/audio-hr` on Hetzner `CCX23`).
  - Baseline `studio_auto` (20 ms 10%-RMS stem gate): **53.59% DER** (`Miss=29.62%`, `FA=18.54%`, `Conf=5.43%`), `3/16` exact speaker counts, **`0.734× RTF`**, `838.7 MB` max RSS.
  - Baseline `studio_auto_nvad` (`segmentation.onnx` stem VAD): **26.67% DER** (`Miss=14.62%`, `FA=6.25%`, `Conf=5.80%`), `3/16` exact speaker counts, **`0.737× RTF`**, `838.7 MB` max RSS.
  - `raw_pyannote_t050` (same ONNX models, no MossFormer2): **21.18% DER** (`Miss=11.10%`, `FA=3.50%`, `Conf=6.58%`), `7/16` exact speaker counts, **`0.032× RTF`**.
- **VoxConverse (`n=22` files from unbiased shard `test-00000`, 35 s excerpts = 770.0 s):**
  - **All 22 files (`11` with `≤6` full-file speakers, `11` with `7–15` speakers):**
    - **v3 (`studio_v3_rttm`):** **12.06% DER** (`Miss=2.46%`, `FA=7.70%`, `Conf=1.90%`), **17.49% JER**, **9.60%** DER (`c=0.25, ovl`), `12/22` exact speaker counts, **`0.820× RTF`** (faster than baseline `0.851–0.854×`), `889.6 MB` max RSS (`$0.012/audio-hr` `CX32`, `$0.107/audio-hr` `CCX23`).
    - Baseline `studio_auto`: **23.63% DER** (`Miss=15.15%`, `FA=5.89%`, `Conf=2.59%`), `15/22` exact window speaker counts, **`0.851× RTF`**, `848.9 MB` max RSS.
    - Baseline `studio_auto_nvad`: **13.38% DER** (`Miss=2.06%`, `FA=9.05%`, `Conf=2.27%`), `15/22` exact window speaker counts, **`0.854× RTF`**, `848.9 MB` max RSS.
    - `raw_pyannote_t050`: **8.09% DER** (`Miss=2.58%`, `FA=3.89%`, `Conf=1.62%`), `16/22` exact speaker counts, **`0.033× RTF`**.
  - **`≤6`-speaker full-file subset (`n=11`, 385.0 s):**
    - **v3 (`studio_v3_rttm`):** **10.77% DER** (`Miss=1.40%`, `FA=8.57%`, `Conf=0.79%`; `8.78%` at `c=0.25`), **9.57% JER** (down from `10.49%`), `7/11` exact speaker counts, **`0.555× RTF`** (`$0.008/hr` `CX32`, `$0.072/hr` `CCX23`). *(Includes one noisy outlier `#12 xmyyy` at `76.38%` DER from `FA=76.15%`; 8/11 clips are `0.00–8.27%`.)*
    - Baseline `studio_auto_nvad`: **6.10% DER** (`Miss=1.36%`, `FA=4.50%`, `Conf=0.23%`; **`4.00%`** at `collar=0.25 s`), `10/11` exact speaker counts, **`0.430× RTF`**.
  - **`>6`-speaker full-file subset (`n=11`, 385.0 s — previously bottlenecked by 6-speaker cap & bleed):**
    - **v3 (`studio_v3_rttm`):** **13.21% DER** (`Miss=3.40%`, `FA=6.93%`, `Conf=2.88%` — down from `27.91%` baseline `studio_auto` and `19.84%` `studio_auto_nvad`!), **25.41% JER** (down from `33.13%`), `5/11` exact speaker counts, **`1.084× RTF`** (**15% faster** than baseline `1.277×`; `$0.016/hr` `CX32`, `$0.141/hr` `CCX23`).
    - Baseline `studio_auto_nvad`: **19.84% DER** (`Miss=2.68%`, `FA=13.09%`, `Conf=4.08%`), `5/11` exact speaker counts, **`1.277× RTF`**.
- **Cost & Pareto Positioning:** On M4 Max CPU, **Micro Studio v3** outputs built-in `diarization.rttm` alongside separated per-speaker WAV waveforms (`speaker-1..N.wav`) at **`0.820× RTF`** on VoxConverse (`0.065–0.152×` on single-speaker and non-overlapping 2-speaker fast paths!) and **`1.864× RTF`** on AMI-SDM (`$0.012–$0.028/audio-hr` on Hetzner `CX32`, `$0.107–$0.242/audio-hr` on dedicated Hetzner `CCX23`, or `$0.0016–$0.0084/audio-hr` in local electricity). On VoxConverse All (`12.06%` DER), v3 nearly halves baseline built-in DER (`23.63% → 12.06%`), beats `studio_auto_nvad` (`13.38%`), and approaches `pyannote community-1` (`11.2%`) while producing full separated audio stems offline on CPU.

---

## 1. Binary Verification, Hardware & Reproducible Setup

- **Evaluated v3 Binary (frozen snapshot):** `micro-studio` v3 (`target/release/micro-studio`)
  - `SHA-256`: `efde8d4b05a5987ac6cfe24fa02e121fd04110ded676d4c2517e5cf65bf76d13`
- **Evaluated Baseline Binary (frozen baseline):** `micro-studio` v1 baseline
  - `SHA-256`: `b54dd32ac89957ac5e7446a4a5022d98ad5fe748214568a6471fd6c7f0e7f4e4`
- **Models & Runtime:**
  - Models directory: `$STUDIO_MODELS` (`segmentation.onnx`, `embedding.onnx`, `mossformer2-ss-16k.onnx`, `step.onnx`, `enroll.onnx`, `gtcrn_simple.onnx`, `nearfield-best.onnx`, verified against `speakers.sha256` and `models.sha256`)
  - ONNX Runtime dylib: `$ORT_DYLIB_PATH` (`libonnxruntime.1.32.0.dylib`, CPU execution provider)
  - Hardware: Apple M4 Max (14 CPU cores, 36 GiB unified memory, macOS)
- **Local run artifacts (gitignored under `studio/out/`):** `v3-bench/` (`eval_v3_common.py`, `results_v3.csv`, `results_v3.json`, `summary_v3.json`, `pareto_v3.csv`, `rttms/`) and `common-bench/` (`run_bench.py`, `manifest_ami.json`, `manifest_vox.json`, `results.csv`, `summary.json`, `pareto_frontier.csv`).

---

## 2. Corpus Selection Rules & Scoring Protocol

Because full AMI-SDM (`16` meetings = `8.89 h`) and full VoxConverse test (`232` files = `43.35 h`) would take tens of CPU-hours in `micro-studio speakers` (which runs MossFormer2 separation over the full recording), we used **unbiased, deterministic, pre-registered excerpts** (`manifest_ami.json` and `manifest_vox.json` shared identically between baseline and v3):

1. **AMI-SDM (`diarizers-community/ami`, config `"sdm"`, split `"test"`):**
   - Covers **all 16 official test meetings** (`EN2002a–d`, `ES2004a–d`, `IS1009a–d`, `TS3003a–d`).
   - Deterministic fixed **45.0 s** excerpt `t = [180.0, 225.0] s` per meeting (`720.0 s` = `12.0 min` audio; `629.13 s` reference speech). Every meeting has `2–4` active speakers in this window (`mean = 2.75`, `0` single-speaker degenerate clips).
2. **VoxConverse (`diarizers-community/voxconverse`, split `"test"`):**
   - Evaluates **all 22 files in shard `test-00000-of-00011.parquet`**, preserving the exact split balance: **`11` files with `≤6` full-recording speakers** (`1–5` spk) and **`11` files with `>6` full-recording speakers** (`7–15` spk).
   - Deterministic **35.0 s** excerpt starting at `t = 0.25 × max_t` (`770.0 s` = `12.83 min` audio; `698.97 s` reference speech). Both `all (n=22)` and `≤6 spk (n=11)` / `>6 spk (n=11)` slices are reported separately.
3. **Scoring (`pyannote.metrics 4.3.0`):**
   - Primary metric: **`DiarizationErrorRate(collar=0.0, skip_overlap=False)`** (strict modern protocol matching `pyannote`, `DiariZen`, `Nemotron-3`, `Sortformer`).
   - Secondary metrics: `DER(c=0.25, ovl)`, `DER(c=0.25, no-ovl)`, and `JaccardErrorRate(c=0.0)`.
   - Systems:
     - **`studio_v3_rttm` (v3):** Built-in `diarization.rttm` emitted directly by `studio/out/v3-bin/micro-studio speakers ... auto` (cross-stem arbitrated neural VAD).
     - `studio_auto` (baseline): Baseline `micro-studio` stems gated by 20 ms frame RMS `> max(0.10 * stem_rms, 1e-4)`.
     - `studio_auto_nvad` (baseline + external nVAD): Baseline `speaker-*.wav` stems scored using external `segmentation.onnx` speech probability (`1 - p_silence >= 0.50`).
     - `raw_pyannote_t050` / `raw_pyannote_t036`: Direct `segmentation.onnx` (10 s windows, 1 s step) + `embedding.onnx` (80-bin Kaldi fbank) + centroid AHC at cosine similarity `0.50` / `0.36` without MossFormer2 separation.

---

## 3. Aggregate Empirical Results (Baseline → v3, Strict `collar=0.0s`, Overlap Scored)

| Corpus / Slice | System | Exact Spk | Strict DER (`c=0`) | Miss | FA | Conf | JER (`c=0`) | DER (`c=0.25, ovl`) | DER (`c=0.25, no-ovl`) | RTF (`elapsed/audio`) | Max RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AMI-SDM (`n=16`, 720 s)** | `studio_auto` (baseline RMS) | 3/16 | 53.59% | 29.62% | 18.54% | **5.43%** | 67.79% | 52.24% | 50.95% | 0.734× | 838.7 MB |
| **AMI-SDM (`n=16`, 720 s)** | `studio_auto_nvad` (baseline + nVAD) | 3/16 | 26.67% | 14.62% | 6.25% | 5.80% | 57.76% | 23.88% | 19.86% | 0.737× | 838.7 MB |
| **AMI-SDM (`n=16`, 720 s)** | **`studio_v3_rttm` (v3 built-in)** | **7/16** | 26.85% | 13.01% | 6.66% | 7.17% | **47.65%** | 23.01% | 18.36% | 1.864× | 914.8 MB |
| **AMI-SDM (`n=16`, 720 s)** | `raw_pyannote_t050` | 7/16 | **21.18%** | **11.10%** | 3.50% | 6.58% | 47.86% | **17.43%** | **12.49%** | **0.032×** | — |
| **AMI-SDM (`n=16`, 720 s)** | `raw_pyannote_t036` | **8/16** | 22.41% | 11.65% | **2.96%** | 7.80% | 49.25% | 18.89% | 14.62% | **0.032×** | — |
| **VoxConverse All (`n=22`, 770 s)** | `studio_auto` (baseline RMS) | 15/22 | 23.63% | 15.15% | 5.89% | 2.59% | 31.60% | 21.82% | 21.61% | 0.851× | 848.9 MB |
| **VoxConverse All (`n=22`, 770 s)** | `studio_auto_nvad` (baseline + nVAD) | 15/22 | 13.38% | **2.06%** | 9.05% | 2.27% | 21.81% | 10.60% | 10.58% | 0.854× | 848.9 MB |
| **VoxConverse All (`n=22`, 770 s)** | **`studio_v3_rttm` (v3 built-in)** | 12/22 | **12.06%** | 2.46% | 7.70% | 1.90% | **17.49%** | **9.60%** | **8.93%** | **0.820×** | 889.6 MB |
| **VoxConverse All (`n=22`, 770 s)** | `raw_pyannote_t050` | **16/22** | **8.09%** | 2.58% | 3.89% | **1.62%** | **15.37%** | **5.48%** | **4.59%** | **0.033×** | — |
| **VoxConverse `≤6` spk (`n=11`, 385 s)** | `studio_auto` (baseline RMS) | **10/11** | 18.81% | 16.69% | **1.83%** | 0.30% | 22.00% | 17.28% | 17.15% | **0.428×** | 842.8 MB |
| **VoxConverse `≤6` spk (`n=11`, 385 s)** | `studio_auto_nvad` (baseline + nVAD) | **10/11** | **6.10%** | **1.36%** | 4.50% | **0.23%** | 10.49% | **4.00%** | **4.00%** | 0.430× | 842.8 MB |
| **VoxConverse `≤6` spk (`n=11`, 385 s)** | **`studio_v3_rttm` (v3 built-in)** | 7/11 | 10.77% | 1.40% | 8.57% | 0.79% | **9.57%** | 8.78% | 8.62% | 0.555× | 863.3 MB |
| **VoxConverse `≤6` spk (`n=11`, 385 s)** | `raw_pyannote_t036` | **10/11** | **4.92%** | **0.83%** | 3.96% | **0.13%** | **5.60%** | **2.82%** | **2.75%** | **0.032×** | — |
| **VoxConverse `>6` spk (`n=11`, 385 s)** | `studio_auto` (baseline RMS) | 5/11 | 27.91% | 13.79% | 9.49% | 4.63% | 41.19% | 25.97% | 25.94% | 1.274× | 848.9 MB |
| **VoxConverse `>6` spk (`n=11`, 385 s)** | `studio_auto_nvad` (baseline + nVAD) | 5/11 | 19.84% | **2.68%** | 13.09% | 4.08% | 33.13% | 16.63% | 16.96% | 1.277× | 848.9 MB |
| **VoxConverse `>6` spk (`n=11`, 385 s)** | **`studio_v3_rttm` (v3 built-in)** | 5/11 | **13.21%** | 3.40% | **6.93%** | **2.88%** | **25.41%** | **10.35%** | **9.23%** | **1.084×** | 889.6 MB |
| **VoxConverse `>6` spk (`n=11`, 385 s)** | `raw_pyannote_t050` | **7/11** | **10.76%** | 4.13% | **3.68%** | 2.95% | **25.14%** | **7.74%** | **6.20%** | **0.035×** | — |

### Diagnostic Insights (Baseline → v3)

1. **Built-in `diarization.rttm` eliminates the need for external post-hoc VAD:** Compared to the baseline binary's built-in 10%-RMS gating (`studio_auto`), v3 cuts strict DER in half on both corpora (**53.59% → 26.85%** on AMI-SDM; **23.63% → 12.06%** on VoxConverse) while outputting `diarization.rttm` natively alongside `speaker-*.wav`.
2. **AMI-SDM discovery & speaker-count jump (`3/16 → 7/16`):** Baseline only discovered `>1` speaker on `9/16` AMI-SDM clips (falling back to 1 speaker on `7/16` clips), whereas v3 discovers multi-speaker activity on `14/16` clips, boosting exact speaker count accuracy from **`3/16 → 7/16`** and slashing JER from **`67.79%` (`57.76%` nVAD) → `47.65%`** (beating `raw_pyannote_t050`'s `47.86%`!). The higher AMI-SDM RTF (`0.737× → 1.864×`) directly reflects running separation on those newly discovered speakers (`7` 3–4 spk clips and `3` 5–7 spk clips vs only `2` in baseline).
3. **VoxConverse `>6`-speaker turnaround (`19.84% → 13.21%`) vs. `xmyyy` FA outlier on `≤6`:** Raising `MAX_SPEAKERS` and adding cross-stem arbitration dropped `>6`-speaker VoxConverse DER from **`19.84% → 13.21%`** (cutting FA nearly in half: `13.09% → 6.93%`) and sped up runtime from **`1.277× → 1.084× RTF`** via overlap-gated fast paths (`0.091–0.152×` RTF on non-overlapping 2-speaker clips `ytmef`, `gmmwm`, `jrfaz`). On `≤6` speakers, JER improved (`10.49% → 9.57%`) and 8/11 clips scored `0.00–8.27%`, while a single clip (`#12 xmyyy`, `76.38%` DER from `FA=76.15%`) accounts for the slice DER increase (`6.10% → 10.77%`).

---

## 4. Runtime, Memory & Compute Cost Derivations (`$/audio-hour`)

### Measured M4 Max CPU Profiling (`v3` vs Baseline)

Across all `38` clips (`1,490.0 s` audio), **Micro Studio v3** used **`1,973.04 s` wall-clock** (`10,021.04 s` total CPU user+sys time -> **`5.08` average active CPU cores**, vs `3.42` in baseline):

| Discovered Stems (`stems_found`) | v3 Clips (`AMI / Vox`) | Execution Path | v3 Measured RTF | v3 Median RSS | v3 Max RSS |
| ---: | ---: | --- | ---: | ---: | ---: |
| `1` speaker | `6` (`2 / 4`) | Fast `enroll.onnx` + `step.onnx` (`0.065–0.095×` clean; `0.36–0.85×` fallback) | **`0.347×`** (`0.065–0.850×`) | `542.8 MB` | `857.3 MB` |
| `2` speakers (fast path) | `3` (`0 / 3`) | Overlap-gated 2-spk fast path (`ytmef`, `gmmwm`, `jrfaz`) | **`0.115×`** (`0.091–0.152×`) | `143.8 MB` | `841.2 MB` |
| `2` speakers (MossFormer2) | `13` (`4 / 9`) | `MossFormer2` 2-speaker separation | **`0.669×`** (`0.394–0.926×`) | `857.2 MB` | `914.8 MB` |
| `3–4` speakers | `12` (`7 / 5`) | `MossFormer2` iterative peeling | **`2.028×`** (`0.908–4.039×`) | `864.4 MB` | `879.6 MB` |
| `5–8` speakers | `4` (`3 / 1`) | `MossFormer2` iterative peeling (`>4` stems) | **`3.273×`** (`1.647–4.034×`) | `881.2 MB` | `885.0 MB` |
| **All AMI-SDM (`16` clips)** | `16` | `2` 1-spk, `4` 2-spk, `7` 3–4 spk, `3` 5–7 spk | **`1.864×`** (base `0.737×`) | `865.4 MB` | `914.8 MB` |
| **All VoxConverse (`22` clips)** | `22` | `4` 1-spk, `12` 2-spk, `5` 3–4 spk, `1` 8-spk | **`0.820×`** (base `0.854×`) | `855.3 MB` | `889.6 MB` |
| **`raw_pyannote_t050` (ONNX)** | `38` | `segmentation.onnx` + `embedding.onnx` | **`0.032–0.033×`** | — | — |

### Compute Cost per Audio-Hour (`$/audio-hr`)

$$\text{Cost (\$/audio-hr)} = \text{RTF} \times \frac{\text{Instance Price (\$/hr)}}{\text{Concurrent Workers per Instance}}$$

| Deployment Target | Hourly Rate | Workers | v3 AMI-SDM (`1.864×`) | v3 VoxConverse All (`0.820×`) | v3 Vox `≤6` (`0.555×`) | v3 Vox `>6` (`1.084×`) | Baseline (`0.737× / 0.854×`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Local M4 Max electricity** (~15–30 W) | `$0.002–$0.0045` | 1 | **`$0.0037–$0.0084`** | **`$0.0016–$0.0037`** | **`$0.0011–$0.0025`** | **`$0.0022–$0.0049`** | `$0.0015–$0.0038` |
| **Hetzner `CX32`** (4 shared vCPU, 8 GB) | `$0.015` | 1 | **`$0.0280/hr`** | **`$0.0123/hr`** | **`$0.0083/hr`** | **`$0.0163/hr`** | `$0.011–$0.013/hr` |
| **Hetzner `CCX23`** (4 dedicated EPYC, 16 GB) | `$0.130` | 1 | **`$0.2423/hr`** | **`$0.1065/hr`** | **`$0.0722/hr`** | **`$0.1409/hr`** | `$0.096–$0.111/hr` |
| **AWS `c7g.2xlarge`** (8 Graviton3 vCPU, 16 GB) | `$0.290` | 2 (`$0.145/w`) | **`$0.2703/hr`** | **`$0.1188/hr`** | **`$0.0805/hr`** | **`$0.1571/hr`** | `$0.107–$0.124/hr` |
| **AWS `c7g.2xlarge`** (8 Graviton3 vCPU, 16 GB) | `$0.290` | 1 | **`$0.5405/hr`** | **`$0.2377/hr`** | **`$0.1611/hr`** | **`$0.3143/hr`** | `$0.214–$0.248/hr` |

*Note:* Cloud figures above apply M4 Max RTF directly; because M4 Max single-core throughput is roughly `1.2–1.5×` faster than Graviton3/EPYC per core, conservative cloud CPU costs scale by `~1.2–1.5×`.

---

## 5. Performance vs. Cost (`$/audio-hour`) & Pareto Frontier Comparison

> **Methodological caveat:** Micro Studio and `raw_pyannote_t050` rows are **measured locally** on our 38-clip standard-corpus benchmark (`16×45 s` AMI-SDM, `22×35 s` VoxConverse). Competitor DER rows are **published full-corpus** strict `c=0` figures (and cloud GPU self-hosted costs use AWS `g6.xlarge` L4 `$0.805/hr` / `g5.xlarge` A10G `$1.006/hr` on-demand rates).

| Model | Deployment / License | Stems? | AMI-SDM DER | VoxConverse DER | DIHARD 3 DER | Cost (`$/audio-hr`) | Cost / Hardware Basis |
| --- | --- | :---: | ---: | ---: | ---: | ---: | --- |
| **`NVIDIA Nemotron-3-Diarization`** | Open weights (NVIDIA Open) · GPU | No | **11.1%** | — | **12.7%** | **$0.004–$0.012** | Self-hosted GPU (`g6.xlarge` L4 `$0.805/hr` at `~0.005–0.015× RTF`) |
| **`DiariZen-Large v2`** | Open weights (**Non-Commercial**) · GPU | No | 13.9% | 9.1% | 14.5% | **$0.016–$0.040** | Self-hosted GPU (`g6.xlarge` at `~0.02–0.05× RTF`) |
| **`pyannote precision-2`** | Paid Cloud API | No | 15.6% | 8.5% | 14.7% | **$0.120–$0.130** | pyannoteAI batch API |
| **`pyannote community-1` (self-hosted)** | Open weights (`CC-BY-4.0`) · CPU | No | 19.9% | 11.2% | 20.2% | **$0.010–$0.020** | Self-hosted CPU (`c7g.2xlarge`, `~0.035–0.07× RTF`) |
| **`pyannote community-1` (API)** | Cloud API (`CC-BY-4.0` / API) | No | 19.9% | 11.2% | 20.2% | **$0.040** | pyannoteAI batch API |
| **`raw_pyannote_t050` (measured ONNX)** | Local/Cloud CPU (`CC-BY-4.0` / MIT) | No | 21.18% | **8.09%** (`5.08%` ≤6) | — | **$0.0001–$0.010** | Measured `0.033× RTF`: `$0.0001` M4 Max / `$0.004` `CCX23` |
| **`NVIDIA Sortformer v2.1`** | Open weights (NVIDIA Open) · GPU | No | 21.4% | — | 19.1% | **$0.002–$0.005** | Self-hosted GPU at `>200×` real-time (`<0.005× RTF`) |
| **`pyannote 3.1`** | Open weights (`MIT`) · CPU/GPU | No | 22.7% | 11.2% | 21.4% | **$0.005–$0.030** | Self-hosted GPU/CPU (`~0.03–0.10× RTF`) |
| **`AssemblyAI STT-3.7`** | Paid Cloud API (ASR + diarization) | No | 25.0% | — | — | **$0.230** (`$0.170` U2) | Universal-3 Pro (`$0.21+$0.02`) or Universal-2 (`$0.15+$0.02`) |
| **`Micro Studio v3 (built-in RTTM)` — M4 Max** | **Local CPU** (`Apache-2.0 / CC-BY-4.0`) | **Yes** | 26.85% | **12.06%** (`10.77%` ≤6) | — | **$0.0016–$0.0084** | Measured `0.820×` Vox (`0.555×` ≤6) / `1.864×` AMI local electricity |
| **`Micro Studio v3 (built-in RTTM)` — Cloud CPU** | **Self-hosted CPU** (`Apache-2.0 / CC-BY-4.0`) | **Yes** | 26.85% | **12.06%** (`10.77%` ≤6) | — | **$0.012–$0.541** | `$0.012–$0.028` `CX32`, `$0.107–$0.242` `CCX23`, `$0.119–$0.541` `c7g.2xl` |
| `Micro Studio baseline (auto + nVAD)` | Local/Cloud CPU (`Apache-2.0 / CC-BY-4.0`) | **Yes** | 26.67% | 13.38% (`6.10%` ≤6) | — | $0.0015–$0.248 | Baseline binary + external `segmentation.onnx` VAD |
| **`ElevenLabs Scribe v3`** | Paid Cloud API (ASR + diarization) | No | 26.7% | 8.5% | — | **$0.200–$0.220** | Batch `$0.20/hr`, Realtime `$0.22/hr` (diarization included) |
| **`Deepgram Nova-3`** | Paid Cloud API (ASR + diarization) | No | 29.0% | **8.1%** | — | **$0.258–$0.312** | Batch monolingual `$0.258/hr`, multilingual `$0.312/hr` |
| `Micro Studio baseline (auto 10%-RMS)` | Local/Cloud CPU (`Apache-2.0 / CC-BY-4.0`) | **Yes** | 53.59% | 23.63% (`18.81%` ≤6) | — | $0.0015–$0.247 | Baseline built-in 20 ms RMS gate |

---

## 6. Per-File Breakdown (Baseline vs. v3)

### A. AMI-SDM (`diarizers-community/ami`, `sdm`, `test` — all 16 meetings, `t=[180, 225]s`)

| # | Meeting | Full Dur | Ref Spk (Win / Full) | Ovl% | Baseline `auto` Spk / DER0 | Baseline `nvad` DER0 | **v3 (`diarization.rttm`)** Spk / DER0 (M / FA / C) | `raw_pyannote_t050` Spk / DER0 | v3 RTF | v3 Max RSS |
| ---: | --- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: |
| 00 | `EN2002b.Array1-01` | 1786.6 s | 3 / 4 | 17.6% | 2 · 35.47% | **19.08%** | 4 · 37.06% (15.5 / 9.8 / 11.8) | 4 · 30.93% | 3.48× | 874.1 MB |
| 01 | `TS3003a.Array1-01` | 1476.4 s | 3 / 4 | 6.7% | 3 · 91.85% | 60.47% | 7 · 45.81% (22.0 / 4.8 / 19.0) | **2 · 20.33%** | 3.76× | 885.0 MB |
| 02 | `ES2004c.Array1-01` | 2331.8 s | 3 / 4 | 11.9% | 2 · 39.65% | **16.97%** | 3 · 28.23% (11.9 / 6.5 / 9.9) | 3 · 20.53% | 1.38× | 862.7 MB |
| 03 | `ES2004b.Array1-01` | 2342.0 s | 3 / 4 | 2.1% | 2 · 131.17% | 63.84% | 3 · 55.24% (22.0 / 24.5 / 8.8) | **4 · 47.05%** | 1.89× | 869.1 MB |
| 04 | `TS3003b.Array1-01` | 2149.4 s | 2 / 4 | 0.0% | 2 · 67.54% | **18.25%** | 3 · 23.79% (7.6 / 14.6 / 1.7) | 3 · 22.90% | 2.00× | 859.8 MB |
| 05 | `IS1009a.Array1-01` | 805.7 s | 2 / 4 | 3.9% | 1 · 41.53% | 31.96% | **2 · 19.15%** (7.7 / 9.8 / 1.6) | 2 · 24.67% | 0.88× | 862.1 MB |
| 06 | `IS1009d.Array1-01` | 1925.8 s | 2 / 4 | 0.7% | 1 · 30.33% | 11.24% | 2 · 9.91% (8.9 / 0.4 / 0.6) | **1 · 4.06%** | 0.81× | 863.7 MB |
| 07 | `IS1009b.Array1-01` | 2026.9 s | 2 / 4 | 2.7% | 1 · 25.73% | 6.29% | 2 · 7.38% (5.3 / 1.5 / 0.5) | **3 · 4.06%** | 0.73× | 914.8 MB |
| 08 | `EN2002d.Array1-01` | 2207.8 s | 4 / 4 | 56.5% | 2 · 51.11% | 34.82% | 4 · 44.60% (17.6 / 13.0 / 14.0) | **6 · 33.89%** | 4.04× | 879.6 MB |
| 09 | `TS3003c.Array1-01` | 2280.4 s | 2 / 4 | 2.7% | 1 · 50.33% | 25.91% | **1 · 22.69%** (19.0 / 2.9 / 0.8) | 2 · 28.18% | 0.36× | 851.5 MB |
| 10 | `ES2004d.Array1-01` | 2222.2 s | 3 / 4 | 12.8% | 1 · 47.75% | 24.39% | 5 · 26.41% (9.3 / 9.9 / 7.2) | **2 · 12.27%** | 1.65× | 871.4 MB |
| 11 | `TS3003d.Array1-01` | 2591.6 s | 4 / 4 | 2.5% | 2 · 32.67% | 23.55% | **4 · 21.89%** (9.4 / 5.4 / 7.0) | 4 · 24.20% | 2.33× | 867.0 MB |
| 12 | `ES2004a.Array1-01` | 1049.0 s | 2 / 4 | 0.0% | 2 · 368.09% | 66.67% | **3 · 56.91%** (10.1 / 3.7 / 43.1) | 2 · 63.54% | 1.19× | 814.1 MB |
| 13 | `EN2002c.Array1-01` | 2889.6 s | 3 / 3 | 20.1% | 1 · 44.31% | 18.21% | 2 · 14.07% (13.9 / 0.1 / 0.0) | **3 · 9.73%** | 0.93× | 860.8 MB |
| 14 | `IS1009c.Array1-01` | 1789.2 s | 2 / 4 | 2.9% | 1 · 26.67% | 11.63% | 1 · 4.51% (2.8 / 1.7 / 0.0) | **2 · 3.96%** | 0.57× | 857.3 MB |
| 15 | `EN2002a.Array1-01` | 2142.4 s | 4 / 4 | 69.5% | 3 · 50.19% | 34.43% | 5 · 33.99% (20.1 / 5.3 / 8.6) | **5 · 30.48%** | 3.82× | 880.3 MB |

### B. VoxConverse (`diarizers-community/voxconverse`, `test` shard `00000`, `22` files × `35 s`)

| # | File | Full Dur | Ref Spk (Win / Full) | Ovl% | Baseline `auto` Spk / DER0 | Baseline `nvad` DER0 | **v3 (`diarization.rttm`)** Spk / DER0 (M / FA / C) | `raw_pyannote_t050` Spk / DER0 | v3 RTF |
| ---: | --- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: |
| 00 | `uedkc` | 1200.1 s | 2 / 7 | 0.0% | 2 · 19.18% | 7.20% | **2 · 3.70%** (0.5 / 3.2 / 0.0) | 2 · 4.07% | 0.51× |
| 01 | `heolf` | 1200.1 s | 3 / 12 | 0.0% | 2 · 13.71% | 13.18% | 2 · 6.65% (0.4 / 2.1 / 4.1) | **2 · 5.61%** | 0.45× |
| 02 | `otmpf` | 426.7 s | 1 / 3 | 0.0% | 1 · 16.40% | 0.17% | **1 · 0.00%** (0.0 / 0.0 / 0.0) | 1 · 0.17% | 0.10× |
| 03 | `myjoe` | 566.4 s | 2 / 2 | 2.6% | 2 · 15.10% | 5.97% | 3 · 6.05% (1.8 / 1.3 / 2.9) | **2 · 4.06%** | 1.46× |
| 04 | `jrfaz` | 1200.1 s | 2 / 9 | 0.0% | 2 · 19.64% | 4.44% | 2 · 7.42% (6.7 / 0.7 / 0.0) | **2 · 3.10%** | 0.15× |
| 05 | `kgjaa` | 1200.1 s | 3 / 10 | 0.3% | 2 · 27.65% | 12.31% | 2 · 6.18% (2.0 / 0.8 / 3.4) | **2 · 5.60%** | 0.45× |
| 06 | `ralnu` | 171.5 s | 4 / 8 | 32.5% | 4 · 38.86% | 23.24% | **4 · 16.51%** (9.7 / 6.2 / 0.6) | 4 · 18.58% | 1.63× |
| 07 | `mxduo` | 1200.1 s | 3 / 10 | 0.0% | 2 · 27.03% | **10.95%** | 2 · 12.16% (0.6 / 9.9 / 1.7) | 2 · 14.12% | 0.85× |
| 08 | `uqxlg` | 288.5 s | 3 / 15 | 0.0% | 3 · 38.15% | 34.18% | 4 · 17.14% (2.8 / 9.3 / 5.0) | **3 · 8.09%** | 1.50× |
| 09 | `sxqvt` | 310.2 s | 1 / 2 | 0.0% | 1 · 22.68% | 3.89% | 2 · 20.03% (1.4 / 15.9 / 2.8) | **1 · 2.65%** | 0.61× |
| 10 | `gmmwm` | 292.4 s | 2 / 2 | 0.0% | 2 · 13.35% | 5.44% | **2 · 5.08%** (0.2 / 4.9 / 0.0) | 3 · 7.08% | 0.10× |
| 11 | `mxdpo` | 184.3 s | 1 / 2 | 0.0% | 1 · 18.17% | **10.53%** | 1 · 20.48% (0.9 / 19.6 / 0.0) | 2 · 16.69% | 0.85× |
| 12 | `xmyyy` | 411.7 s | 2 / 5 | 0.0% | 1 · 30.01% | 29.44% | 3 · 76.38% (0.2 / 76.2 / 0.0) | **2 · 9.33%** | 1.92× |
| 13 | `zqidv` | 1002.0 s | 3 / 8 | 0.0% | 2 · 23.69% | 10.98% | **3 · 4.08%** (1.0 / 1.8 / 1.3) | 3 · 13.26% | 0.91× |
| 14 | `byapz` | 466.5 s | 2 / 15 | 0.0% | 2 · 13.55% | 5.20% | 2 · 10.90% (4.7 / 5.9 / 0.3) | **2 · 3.71%** | 0.65× |
| 15 | `zzyyo` | 1129.9 s | 6 / 12 | 16.6% | 4 · 38.08% | 40.05% | 8 · 43.22% (6.2 / 26.7 / 10.3) | **8 · 28.39%** | 4.03× |
| 16 | `ytmef` | 512.4 s | 2 / 4 | 0.0% | 2 · 18.73% | **2.12%** | 2 · 3.38% (1.7 / 1.7 / 0.0) | 2 · 2.18% | 0.09× |
| 17 | `svxzm` | 979.9 s | 1 / 1 | 0.0% | 1 · 24.79% | **3.87%** | 2 · 6.44% (1.5 / 2.3 / 2.7) | 1 · 3.99% | 0.39× |
| 18 | `vdlvr` | 1200.1 s | 2 / 4 | 0.5% | 2 · 15.97% | 12.62% | **2 · 8.27%** (0.5 / 7.7 / 0.0) | 2 · 9.63% | 0.46× |
| 19 | `ylgug` | 1200.0 s | 1 / 3 | 0.0% | 1 · 21.28% | **3.14%** | 1 · 7.09% (5.9 / 1.2 / 0.0) | 1 · 3.21% | 0.07× |
| 20 | `zzsba` | 1200.0 s | 3 / 11 | 0.1% | 2 · 41.93% | 49.59% | 2 · 10.70% (0.2 / 6.5 / 4.0) | **3 · 9.88%** | 0.78× |
| 21 | `cqfmj` | 114.0 s | 1 / 4 | 0.0% | 1 · 17.15% | 1.54% | 1 · 1.54% (1.2 / 0.4 / 0.0) | **1 · 1.47%** | 0.07× |
