//! Pure-Rust Nemotron-3 + pyannote hybrid speaker diarization (OpenMDW-1.1 / CC-BY-4.0).
//!
//! Combines NVIDIA Nemotron-3-Diarization INT8's ultra-low speaker confusion
//! and 8-speaker global tracking (`~0.003x RTF` on CPU) with pyannote
//! `segmentation_int8.onnx`'s far-field speech & overlap recall (`~0.005x RTF`),
//! plus Arrival-Order Speaker Cache (AOSC) chunking for multi-hour recordings.
use crate::{
    RATE,
    diarize::{self, CENTER, MixTimeline, STEP},
    discover::{Encoder, SpeakerProfile},
    separate::{resolve_model, session},
};
use anyhow::{Context, Result, ensure};
use ort::{environment::Environment, session::Session, value::TensorRef};
use std::{fs, ops::Range, path::Path};

pub(crate) const FRAME_10MS: usize = RATE / 100; // 160 samples = 10 ms
const NEM_SPKS: usize = 8;
const SUBSAMPLE: usize = 8;
const HIDDEN: usize = 512;
const SINGLE_PASS_MAX_FRAMES: usize = 9600; // 96 s single-pass full global attention

// Offline AOSC parameters from Nemotron-3 diar_config.json for >96 s audio.
const CHUNK_SUB: usize = 340; // 27.2 s (2720 mel frames)
const RIGHT_SUB: usize = 40; // 3.2 s (320 mel frames)
const SPKCACHE_LEN: usize = 264;
const FIFO_LEN: usize = 40;

// Dropout-adaptive fusion parameters calibrated strictly on AMI-SDM validation + VoxConverse dev.
// Measures model-agreement speech coverage `cov = P(max_k pn >= 0.50 | p_sp >= 0.70)` directly
// on the input recording: high-coverage (clean/close-mic/broadcast) stays sharp and blocks
// one-sided dilation into music/applause/pauses; low-coverage (far-field/reverberant) engages
// full boundary & overlap rescue.
const COV_LO: f32 = 0.92;
const COV_HI: f32 = 0.99;
const THR_CLEAN: f32 = 0.58;
const THR_DROP: f32 = 0.46;
const PYA_CLEAN: f32 = 0.78;
const PYA_DROP: f32 = 0.58;
const LO_CLEAN: f32 = 0.16;
const LO_DROP: f32 = 0.08;
const OV_PYA_CLEAN: f32 = 0.58;
const OV_PYA_DROP: f32 = 0.45;
const OV_LO: f32 = 0.20;
const BRIDGE_FRAMES: usize = 90; // ±0.90 s symmetric same-speaker turn bridge
const DIL_FRAMES: usize = 45; // ±0.45 s far-field boundary rescue (dropout-gated)
const MIN_OFF_FRAMES: usize = 12; // 0.12 s gap merge
const MIN_ON_FRAMES: usize = 12; // 0.12 s minimum segment
const MIN_SPK_FRAMES: usize = 20; // 0.20 s minimum total speech per speaker

/// Zero-phase 2nd-order Butterworth high-pass filter at 80 Hz (16 kHz sample rate).
/// Removes DC offset, HVAC hum, and table rumble before diarizer feature extraction.
fn highpass_80hz(audio: &[f32]) -> Vec<f32> {
    let n = audio.len();
    if n < 8 {
        return audio.to_vec();
    }
    let k = (std::f64::consts::PI * 80.0 / RATE as f64).tan();
    let sqrt2 = std::f64::consts::SQRT_2;
    let norm = 1.0 / (1.0 + sqrt2 * k + k * k);
    let b0 = norm;
    let b1 = -2.0 * norm;
    let b2 = norm;
    let a1 = 2.0 * (k * k - 1.0) * norm;
    let a2 = (1.0 - sqrt2 * k + k * k) * norm;

    let pad = 32usize.min(n - 1);
    let mut buf = Vec::with_capacity(n + 2 * pad);
    for i in (1..=pad).rev() {
        buf.push(f64::from(2.0 * audio[0] - audio[i]));
    }
    for &s in audio {
        buf.push(f64::from(s));
    }
    for i in 1..=pad {
        buf.push(f64::from(2.0 * audio[n - 1] - audio[n - 1 - i]));
    }

    let biquad_inplace = |data: &mut [f64]| {
        let (mut z1, mut z2) = (0.0f64, 0.0f64);
        for x in data.iter_mut() {
            let x0 = *x;
            let y0 = b0 * x0 + z1;
            z1 = b1 * x0 - a1 * y0 + z2;
            z2 = b2 * x0 - a2 * y0;
            *x = y0;
        }
    };
    biquad_inplace(&mut buf);
    buf.reverse();
    biquad_inplace(&mut buf);
    buf.reverse();
    buf[pad..pad + n].iter().map(|&v| v as f32).collect()
}

/// Domain-agnostic diarizer frontend conditioning (fed ONLY to pyannote + Nemotron-3;
/// raw waveform for separation & exact PCM reconstruction is never mutated):
/// 1. 80 Hz zero-phase high-pass filter (removes HVAC/table rumble & DC).
/// 2. Noise-gated 2.0 s slow AGC (never attenuates; never boosts silence below 1.5x
///    noise floor; smoothly levels distant quiet speakers up to 0.08 RMS).
/// 3. Smooth soft-knee tanh limiter above 0.85 so transients never clip.
pub(crate) fn condition_diar_audio(audio: &[f32]) -> Vec<f32> {
    let w = highpass_80hz(audio);
    let n = w.len();
    const FRAME: usize = 320; // 20 ms
    if n < FRAME {
        return w;
    }
    let nf = n / FRAME;
    let mut frms = Vec::with_capacity(nf);
    for i in 0..nf {
        let slice = &w[i * FRAME..(i + 1) * FRAME];
        let ms: f64 = slice.iter().map(|&s| f64::from(s) * f64::from(s)).sum::<f64>() / FRAME as f64;
        frms.push(ms.sqrt() as f32);
    }
    let mut sorted = frms.clone();
    sorted.sort_by(f32::total_cmp);
    // Use 5th percentile so dense 85%+ active-speech meetings don't pollute the noise floor.
    let nf_est = sorted[(nf * 5 / 100).min(nf - 1)].max(1e-5);
    let p90 = sorted[(nf * 90 / 100).min(nf - 1)];
    if p90 < 1e-6 {
        return w;
    }

    let base_g = if p90 < 0.035 {
        let peak = w.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let target = (0.05 / p90).min(20.0);
        if peak * target > 0.95 {
            (0.95 / peak.max(1e-6)).max(1.0)
        } else {
            target.max(1.0)
        }
    } else {
        1.0
    };

    let mut cs = Vec::with_capacity(nf + 1);
    cs.push(0.0f64);
    for &r in &frms {
        cs.push(cs.last().unwrap() + f64::from(r) * f64::from(r));
    }
    let half = 50usize; // ±1.0 s (2.0 s window)
    let mut raw_gains = vec![1.0f32; nf];
    for i in 0..nf {
        let lo = i.saturating_sub(half);
        let hi = (i + half + 1).min(nf);
        let loc_rms = ((cs[hi] - cs[lo]) / (hi - lo).max(1) as f64).sqrt() as f32;
        let gate = ((loc_rms / nf_est - 1.5) / 1.5).clamp(0.0, 1.0);
        let raw_g = (0.08 / loc_rms.max(5e-4)).clamp(1.0, 20.0);
        raw_gains[i] = (1.0 + gate * (raw_g - 1.0)).max(base_g);
    }

    // 0.42 s moving average (21 frames) to avoid pumping artifacts.
    const K: usize = 21;
    const HALF_K: usize = K / 2;
    let mut gains = vec![1.0f32; nf];
    for i in 0..nf {
        let mut sum = 0.0f32;
        for d in 0..K {
            let idx = (i + d).saturating_sub(HALF_K).min(nf - 1);
            sum += raw_gains[idx];
        }
        gains[i] = sum / K as f32;
    }

    let mut out = Vec::with_capacity(n);
    for (idx, &s) in w.iter().enumerate() {
        let g = gains[(idx / FRAME).min(nf - 1)];
        let b = s * g;
        let a = b.abs();
        let y = if a <= 0.85 {
            b
        } else {
            b.signum() * (0.85 + 0.14 * ((a - 0.85) / 0.14).tanh())
        };
        out.push(y);
    }
    out
}

pub(crate) struct FusionResult {
    /// Per-speaker activity masks on the 10 ms (`FRAME_10MS = 160`) grid.
    pub frame_masks: Vec<Vec<bool>>,
    /// Soft overlap mask on the 10 ms grid (2nd active speaker prob >= 0.12) used ONLY
    /// to guide surgical audio separation so subtle overlap edges never leak raw mix,
    /// without altering hard `diarization.rttm` masks.
    pub soft_ovl_mask: Vec<bool>,
    /// Reused MixTimeline (zero duplicate pyannote segmentation passes).
    pub timeline: MixTimeline,
    /// True when all 8 Nemotron speaker slots are active (fall back to 16-spk VBx).
    pub saturated: bool,
    /// Fraction of raw Nemotron active speech frames with >= 2 simultaneous speakers.
    pub nem_ovl_ratio: f32,
    /// Fraction of fused active speech frames with exactly 1 active speaker.
    pub solo_ratio: f32,
    /// Fraction of pyannote speech frames with overlap >= 0.50.
    pub pya_ovl_ratio: f32,
}

pub(crate) fn is_available(models: &Path) -> bool {
    models.join("diar_frontend.onnx").is_file()
        && (models.join("diar_step.int8.onnx").is_file() || models.join("diar_step.onnx").is_file())
}

/// Interpolate pyannote's 16.875 ms (`STEP = 270`) chunk posteriors onto the
/// 10 ms (`FRAME_10MS = 160`) grid for exact frame-aligned fusion with Nemotron-3.
fn pyannote_10ms_curves(timeline: &MixTimeline) -> (Vec<f32>, Vec<f32>, f32) {
    let n_10ms = timeline.len.div_ceil(FRAME_10MS).max(1);
    let mut sp_sum = vec![0.0f64; n_10ms];
    let mut ov_sum = vec![0.0f64; n_10ms];
    let mut cnt = vec![0.0f64; n_10ms];

    for chunk in &timeline.chunks {
        for (fi, row) in chunk.probs.iter().enumerate() {
            let s_pos = chunk.offset + CENTER + fi * STEP;
            if s_pos >= chunk.offset + chunk.len {
                break;
            }
            let g = ((s_pos as f64 / FRAME_10MS as f64).round() as usize).min(n_10ms - 1);
            sp_sum[g] += f64::from(1.0 - row[0]);
            ov_sum[g] += f64::from(row[4] + row[5] + row[6]);
            cnt[g] += 1.0;
        }
    }

    let valid: Vec<usize> = (0..n_10ms).filter(|&i| cnt[i] > 0.0).collect();
    if valid.is_empty() {
        return (vec![0.0; n_10ms], vec![0.0; n_10ms], 0.0);
    }
    let mut p_sp = vec![0.0f32; n_10ms];
    let mut p_ov = vec![0.0f32; n_10ms];
    let v_sp: Vec<f32> = valid.iter().map(|&i| (sp_sum[i] / cnt[i]) as f32).collect();
    let v_ov: Vec<f32> = valid.iter().map(|&i| (ov_sum[i] / cnt[i]) as f32).collect();

    let mut pos = 0usize;
    for t in 0..n_10ms {
        if t <= valid[0] {
            p_sp[t] = v_sp[0];
            p_ov[t] = v_ov[0];
        } else if t >= *valid.last().unwrap() {
            p_sp[t] = *v_sp.last().unwrap();
            p_ov[t] = *v_ov.last().unwrap();
        } else {
            while pos + 1 < valid.len() && valid[pos + 1] < t {
                pos += 1;
            }
            let a = valid[pos];
            let b = valid[pos + 1];
            let frac = (t - a) as f32 / (b - a).max(1) as f32;
            p_sp[t] = v_sp[pos] + frac * (v_sp[pos + 1] - v_sp[pos]);
            p_ov[t] = v_ov[pos] + frac * (v_ov[pos + 1] - v_ov[pos]);
        }
    }

    let mut sp_cnt = 0usize;
    let mut ov_cnt = 0usize;
    for t in 0..n_10ms {
        if p_sp[t] >= 0.50 {
            sp_cnt += 1;
            if p_ov[t] >= 0.50 {
                ov_cnt += 1;
            }
        }
    }
    let pya_ovl_ratio = if sp_cnt > 0 {
        ov_cnt as f32 / sp_cnt as f32
    } else {
        0.0
    };
    (p_sp, p_ov, pya_ovl_ratio)
}

/// Optional parse of the 512-float `silence_embed` array from `diar_config.json`
/// without pulling serde_json into the release binary.
fn load_silence_embed(models: &Path) -> Vec<f32> {
    let mut out = vec![0.0f32; HIDDEN];
    let Ok(text) = fs::read_to_string(models.join("diar_config.json")) else {
        return out;
    };
    let Some(key_pos) = text.find("\"silence_embed\"") else {
        return out;
    };
    let Some(lb) = text[key_pos..].find('[') else {
        return out;
    };
    let start = key_pos + lb + 1;
    let Some(rb) = text[start..].find(']') else {
        return out;
    };
    let vals: Vec<f32> = text[start..start + rb]
        .split(',')
        .filter_map(|s| s.trim().parse::<f32>().ok())
        .collect();
    if vals.len() == HIDDEN {
        out = vals;
    }
    out
}

/// Compress speaker-cache embeddings + frame probabilities to at most `max_len`
/// frames, allocating equal budget per active speaker and preferring high-margin
/// solo frames (Arrival-Order Speaker Cache compression).
fn compress_spkcache(
    embeds: &[[f32; HIDDEN]],
    probs: &[[f32; NEM_SPKS]],
    silence: &[f32],
    max_len: usize,
) -> (Vec<[f32; HIDDEN]>, Vec<[f32; NEM_SPKS]>) {
    let n = embeds.len().min(probs.len());
    if n <= max_len {
        return (embeds[..n].to_vec(), probs[..n].to_vec());
    }
    let per_spk = (max_len / NEM_SPKS).max(1);
    let mut chosen = vec![false; n];
    let mut kept_e = Vec::with_capacity(max_len);

    // Reserve highest-confidence solo-preferring frames per speaker in arrival order.
    for k in 0..NEM_SPKS {
        let mut scored: Vec<(usize, f32)> = (0..n)
            .filter_map(|i| {
                let p = probs[i][k];
                if p < 0.25 {
                    return None;
                }
                let others: f32 = (0..NEM_SPKS)
                    .filter(|&j| j != k)
                    .map(|j| probs[i][j])
                    .sum();
                let score = p - 0.5 * others;
                Some((i, score))
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        for &(idx, _) in scored.iter().take(per_spk.saturating_sub(1)) {
            if !chosen[idx] && kept_e.len() < max_len {
                chosen[idx] = true;
                kept_e.push((idx, embeds[idx], probs[idx]));
            }
        }
    }
    // Keep temporal ordering among selected frames.
    kept_e.sort_by_key(|x| x.0);
    let mut out_e: Vec<[f32; HIDDEN]> = kept_e.iter().map(|x| x.1).collect();
    let mut out_p: Vec<[f32; NEM_SPKS]> = kept_e.iter().map(|x| x.2).collect();
    if out_e.len() < max_len && silence.len() == HIDDEN {
        let mut sil = [0.0f32; HIDDEN];
        sil.copy_from_slice(silence);
        out_e.push(sil);
        out_p.push([0.0; NEM_SPKS]);
    }
    (out_e, out_p)
}

/// Run Nemotron-3 frontend + step model (single-pass for `<= 96 s`, chunked AOSC
/// for longer recordings) returning per-10ms 8-speaker probabilities `[T][8]`.
fn run_nemotron_probs(
    env: &Environment,
    models: &Path,
    boosted: &[f32],
) -> Result<Vec<[f32; NEM_SPKS]>> {
    let mut fe = session(env, &models.join("diar_frontend.onnx"))
        .context("loading Nemotron diar_frontend.onnx")?;
    let fe_out = fe.run(ort::inputs![
        "audio" => TensorRef::from_array_view(([1usize, boosted.len()], boosted))?
    ])?;
    let (fe_shape, fe_data) = fe_out[0].try_extract_tensor::<f32>()?;
    ensure!(
        fe_shape.len() == 3 && fe_shape[0] == 1 && fe_shape[2] == 128,
        "unexpected diar_frontend output shape: {fe_shape:?}"
    );
    let orig_frames = fe_shape[1] as usize;
    let mel_all = fe_data.to_vec();
    drop(fe_out);
    drop(fe);

    let step_path = resolve_model(models, "diar_step.int8.onnx", "diar_step.onnx");
    let mut step = session(env, &step_path).context("loading Nemotron diar_step")?;

    if orig_frames <= SINGLE_PASS_MAX_FRAMES {
        let pad = (SUBSAMPLE - (orig_frames % SUBSAMPLE)) % SUBSAMPLE;
        let padded_frames = orig_frames + pad;
        let mut mel = Vec::with_capacity(padded_frames * 128);
        mel.extend_from_slice(&mel_all[..orig_frames * 128]);
        mel.resize(padded_frames * 128, 0.0);

        let empty_cache: [f32; 0] = [];
        let out = step.run(ort::inputs![
            "features" => TensorRef::from_array_view(([1usize, padded_frames, 128], &mel[..]))?,
            "cache_embeds" => TensorRef::from_array_view(([1usize, 0, HIDDEN], &empty_cache[..]))?,
        ])?;
        let (p_shape, p_data) = out[1].try_extract_tensor::<f32>()?;
        ensure!(
            p_shape.len() == 3 && p_shape[2] == NEM_SPKS as i64,
            "unexpected diar_step probs shape: {p_shape:?}"
        );
        let t_out = (p_shape[1] as usize).min(orig_frames);
        let mut probs = Vec::with_capacity(t_out);
        for t in 0..t_out {
            let base = t * NEM_SPKS;
            probs.push(std::array::from_fn(|k| p_data[base + k]));
        }
        return Ok(probs);
    }

    // Long-recording AOSC chunking (> 96 s) in O(1) bounded memory.
    let silence = load_silence_embed(models);
    let chunk_mel = CHUNK_SUB * SUBSAMPLE;
    let right_mel = RIGHT_SUB * SUBSAMPLE;
    let mut spk_e: Vec<[f32; HIDDEN]> = Vec::new();
    let mut spk_p: Vec<[f32; NEM_SPKS]> = Vec::new();
    let mut fifo_e: Vec<[f32; HIDDEN]> = Vec::new();
    let mut fifo_p: Vec<[f32; NEM_SPKS]> = Vec::new();
    let mut all_probs: Vec<[f32; NEM_SPKS]> = Vec::with_capacity(orig_frames);

    let mut off = 0usize;
    while off < orig_frames {
        let valid_chunk = (orig_frames - off).min(chunk_mel);
        let end_ctx = (off + valid_chunk + right_mel).min(orig_frames);
        let raw_len = end_ctx - off;
        let pad = (SUBSAMPLE - (raw_len % SUBSAMPLE)) % SUBSAMPLE;
        let padded_len = raw_len + pad;
        let mut mel = Vec::with_capacity(padded_len * 128);
        mel.extend_from_slice(&mel_all[off * 128..end_ctx * 128]);
        mel.resize(padded_len * 128, 0.0);

        let cache_frames = spk_e.len() + fifo_e.len();
        let mut cache_flat = Vec::with_capacity(cache_frames * HIDDEN);
        for e in &spk_e {
            cache_flat.extend_from_slice(e);
        }
        for e in &fifo_e {
            cache_flat.extend_from_slice(e);
        }

        let out = step.run(ort::inputs![
            "features" => TensorRef::from_array_view(([1usize, padded_len, 128], &mel[..]))?,
            "cache_embeds" => TensorRef::from_array_view(([1usize, cache_frames, HIDDEN], &cache_flat[..]))?,
        ])?;
        let (e_shape, e_data) = out[0].try_extract_tensor::<f32>()?;
        let (p_shape, p_data) = out[1].try_extract_tensor::<f32>()?;
        let (fp_shape, fp_data) = out[2].try_extract_tensor::<f32>()?;

        let n_p = p_shape[1] as usize;
        let p_start = n_p.saturating_sub(padded_len);
        let take_p = valid_chunk.min(n_p.saturating_sub(p_start));
        for t in 0..take_p {
            let base = (p_start + t) * NEM_SPKS;
            all_probs.push(std::array::from_fn(|k| p_data[base + k]));
        }

        // Update FIFO & speaker cache from the committed chunk subsampled frames.
        let n_e = e_shape[1] as usize;
        let n_fp = fp_shape[1] as usize;
        let fp_start = n_fp.saturating_sub(n_e);
        let commit_sub = valid_chunk.div_ceil(SUBSAMPLE).min(n_e);
        for s in 0..commit_sub {
            let eb = s * HIDDEN;
            let mut ev = [0.0f32; HIDDEN];
            ev.copy_from_slice(&e_data[eb..eb + HIDDEN]);
            let fb = (fp_start + s).min(n_fp.saturating_sub(1)) * NEM_SPKS;
            let pv = std::array::from_fn(|k| fp_data[fb + k]);
            fifo_e.push(ev);
            fifo_p.push(pv);
        }
        if fifo_e.len() > FIFO_LEN {
            let spill = fifo_e.len() - FIFO_LEN;
            spk_e.extend(fifo_e.drain(..spill));
            spk_p.extend(fifo_p.drain(..spill));
            if spk_e.len() > SPKCACHE_LEN {
                let (ne, np) = compress_spkcache(&spk_e, &spk_p, &silence, SPKCACHE_LEN);
                spk_e = ne;
                spk_p = np;
            }
        }
        off += valid_chunk;
    }

    all_probs.truncate(orig_frames);
    Ok(all_probs)
}

/// Fuse Nemotron-3 10 ms probabilities with pyannote 10 ms speech/overlap curves
/// using dropout-adaptive thresholding and symmetric turn-bridging.
/// Returns `(ordered_frame_masks, soft_ovl_mask, saturated_8_spks, raw_nem_ovl_ratio, fused_solo_ratio)`.
fn fuse_timelines(
    pn: &[[f32; NEM_SPKS]],
    p_sp: &[f32],
    p_ov: &[f32],
) -> (Vec<Vec<bool>>, Vec<bool>, bool, f32, f32) {
    let t_len = pn.len().min(p_sp.len()).min(p_ov.len());
    if t_len == 0 {
        return (Vec::new(), Vec::new(), false, 0.0, 0.0);
    }

    // Measure model-agreement speech coverage `P(max_k pn >= 0.50 | p_sp >= 0.70)`
    // directly on the input recording to adapt smoothly between clean/broadcast audio
    // (alpha = 0) and far-field/reverberant audio with Nemotron dropouts (alpha = 1).
    let mut pya_conf_cnt = 0usize;
    let mut nem_cov_cnt = 0usize;
    let mut raw_sp = 0usize;
    let mut raw_ov = 0usize;
    for t in 0..t_len {
        let mut c = 0usize;
        let mut max_p = 0.0f32;
        for k in 0..NEM_SPKS {
            if pn[t][k] > max_p {
                max_p = pn[t][k];
            }
            if pn[t][k] >= 0.50 {
                c += 1;
            }
        }
        if p_sp[t] >= 0.70 {
            pya_conf_cnt += 1;
            if max_p >= 0.50 {
                nem_cov_cnt += 1;
            }
        }
        if c >= 1 {
            raw_sp += 1;
            if c >= 2 {
                raw_ov += 1;
            }
        }
    }
    let nem_ovl_ratio = if raw_sp > 0 {
        raw_ov as f32 / raw_sp as f32
    } else {
        0.0
    };
    let cov = if pya_conf_cnt >= 20 {
        nem_cov_cnt as f32 / pya_conf_cnt as f32
    } else {
        1.0
    };
    let alpha = ((COV_HI - cov) / (COV_HI - COV_LO)).clamp(0.0, 1.0);

    let eff_hi = THR_CLEAN + alpha * (THR_DROP - THR_CLEAN);
    let eff_pya = PYA_CLEAN + alpha * (PYA_DROP - PYA_CLEAN);
    let eff_lo = LO_CLEAN + alpha * (LO_DROP - LO_CLEAN);
    let eff_ov = OV_PYA_CLEAN + alpha * (OV_PYA_DROP - OV_PYA_CLEAN);
    let eff_edge_min = 0.06 * (1.0 - alpha);

    let mut bm = vec![[false; NEM_SPKS]; t_len];
    for t in 0..t_len {
        for k in 0..NEM_SPKS {
            if pn[t][k] >= eff_hi {
                bm[t][k] = true;
            }
        }
    }

    // 1. Rescue pyannote-confident speech & overlap frames using adaptive Nemotron thresholds.
    for t in 0..t_len {
        if p_sp[t] >= eff_pya {
            let any_on = bm[t].iter().any(|&v| v);
            if !any_on {
                let best_k = (0..NEM_SPKS)
                    .max_by(|&a, &b| pn[t][a].total_cmp(&pn[t][b]))
                    .unwrap_or(0);
                if pn[t][best_k] >= eff_lo {
                    bm[t][best_k] = true;
                }
            }
            if p_ov[t] >= eff_ov {
                let mut order = [0, 1, 2, 3, 4, 5, 6, 7];
                order.sort_by(|&a, &b| pn[t][b].total_cmp(&pn[t][a]));
                for &k in order.iter().take(2) {
                    if pn[t][k] >= OV_LO {
                        bm[t][k] = true;
                    }
                }
            }
        }
    }

    // 2. Symmetric turn-bridge (same speaker active before AND after within ±0.90 s)
    //    plus dropout-gated one-sided boundary rescue (±0.45 s only when alpha > 0.05).
    //    On clean/broadcast audio (alpha = 0), one-sided dilation is disabled so music,
    //    applause, and silent pauses cannot trigger false alarms.
    let any_before: Vec<bool> = bm.iter().map(|r| r.iter().any(|&v| v)).collect();
    for t in 0..t_len {
        if p_sp[t] >= eff_pya && !any_before[t] {
            let blo = t.saturating_sub(BRIDGE_FRAMES);
            let bhi = (t + BRIDGE_FRAMES + 1).min(t_len);
            let mut best_bridge = None;
            let mut best_bp = -1.0f32;
            for k in 0..NEM_SPKS {
                let left = t > blo && bm[blo..t].iter().any(|r| r[k]);
                let right = t + 1 < bhi && bm[t + 1..bhi].iter().any(|r| r[k]);
                if left && right && pn[t][k] > best_bp {
                    best_bp = pn[t][k];
                    best_bridge = Some(k);
                }
            }
            if let Some(k) = best_bridge {
                if alpha > 0.25 || pn[t][k] >= 0.02 {
                    bm[t][k] = true;
                }
            } else if alpha > 0.05 {
                let elo = t.saturating_sub(DIL_FRAMES);
                let ehi = (t + DIL_FRAMES + 1).min(t_len);
                let mut best_k = None;
                let mut best_p = -1.0f32;
                for k in 0..NEM_SPKS {
                    if bm[elo..ehi].iter().any(|r| r[k]) && pn[t][k] > best_p {
                        best_p = pn[t][k];
                        best_k = Some(k);
                    }
                }
                if let Some(k) = best_k
                    && pn[t][k] >= eff_edge_min
                {
                    bm[t][k] = true;
                }
            }
        }
    }

    // 3. Morphological smoothing + drop tiny ghost speakers + stable first-appearance sort.
    let mut kept: Vec<(usize, usize, Vec<bool>)> = Vec::new();
    for k in 0..NEM_SPKS {
        let mut mask: Vec<bool> = (0..t_len).map(|t| bm[t][k]).collect();
        diarize::morph_smooth(&mut mask, MIN_OFF_FRAMES, MIN_ON_FRAMES);
        let active_cnt = mask.iter().filter(|&&v| v).count();
        if active_cnt >= MIN_SPK_FRAMES
            && let Some(first) = mask.iter().position(|&v| v)
        {
            kept.push((first, k, mask));
        }
    }
    kept.sort_by_key(|x| x.0);
    let saturated = kept.len() >= NEM_SPKS;
    let kept_slots: Vec<usize> = kept.iter().map(|x| x.1).collect();
    let masks: Vec<Vec<bool>> = kept.into_iter().map(|x| x.2).collect();

    // Soft overlap mask across kept speaker slots (2nd highest prob >= 0.12) for
    // surgical audio separation boundaries without changing RTTM hard masks.
    let mut soft_ovl = vec![false; t_len];
    if kept_slots.len() >= 2 {
        for t in 0..t_len {
            let mut hi1 = 0.0f32;
            let mut hi2 = 0.0f32;
            for &k in &kept_slots {
                let p = pn[t][k];
                if p > hi1 {
                    hi2 = hi1;
                    hi1 = p;
                } else if p > hi2 {
                    hi2 = p;
                }
            }
            if hi1 >= 0.35 && hi2 >= 0.12 {
                soft_ovl[t] = true;
            }
        }
        diarize::morph_smooth(&mut soft_ovl, 6, 4);
    }

    let (mut f_sp, mut f_solo) = (0usize, 0usize);
    for t in 0..t_len {
        let mut c = 0usize;
        for m in &masks {
            if m[t] {
                c += 1;
            }
        }
        if c >= 1 {
            f_sp += 1;
            if c == 1 {
                f_solo += 1;
            }
        }
    }
    let solo_ratio = if f_sp > 0 {
        f_solo as f32 / f_sp as f32
    } else {
        0.0
    };
    (masks, soft_ovl, saturated, nem_ovl_ratio, solo_ratio)
}

/// Extract per-speaker WeSpeaker voiceprints from clean solo spans of the fused masks.
pub(crate) fn extract_profiles(
    encoder: &mut Encoder,
    audio: &[f32],
    rec_gain: f32,
    frame_masks: &[Vec<bool>],
) -> Result<Vec<SpeakerProfile>> {
    let n_spk = frame_masks.len();
    let n_frames = frame_masks.first().map_or(0, Vec::len);
    let n_samp = audio.len();
    let mut active_cnt = vec![0u8; n_frames];
    for m in frame_masks {
        for (fi, &on) in m.iter().enumerate() {
            if on {
                active_cnt[fi] = active_cnt[fi].saturating_add(1);
            }
        }
    }

    let mut profiles = Vec::with_capacity(n_spk);
    for m in frame_masks {
        // Collect contiguous solo spans first; fall back to all spans if scarce.
        let collect_spans = |solo_only: bool| -> Vec<Range<usize>> {
            let mut spans = Vec::new();
            let mut s = None;
            for fi in 0..n_frames {
                let ok = m[fi] && (!solo_only || active_cnt[fi] == 1);
                match (ok, s) {
                    (true, None) => s = Some(fi),
                    (false, Some(a)) => {
                        spans.push((a * FRAME_10MS).min(n_samp)..(fi * FRAME_10MS).min(n_samp));
                        s = None;
                    }
                    _ => {}
                }
            }
            if let Some(a) = s {
                spans.push((a * FRAME_10MS).min(n_samp)..n_samp);
            }
            spans
        };

        let solo_spans = collect_spans(true);
        let solo_tot: usize = solo_spans.iter().map(Range::len).sum();
        let spans = if solo_tot >= RATE / 2 {
            solo_spans
        } else {
            collect_spans(false)
        };

        let mut clip = Vec::new();
        let mut protos: Vec<Vec<f32>> = Vec::new();
        let mut sum_emb = vec![0.0f64; 256];
        let mut n_emb = 0usize;

        // Sort longest spans first for cleanest representative embeddings.
        let mut sorted = spans.clone();
        sorted.sort_by_key(|r| std::cmp::Reverse(r.len()));

        for r in &sorted {
            if clip.len() < 4 * RATE {
                let take = (4 * RATE - clip.len()).min(r.len());
                clip.extend_from_slice(&audio[r.start..r.start + take]);
            }
            if n_emb < 6 && r.len() >= RATE / 3 {
                let take = r.len().min(4 * RATE);
                let seg: Vec<f32> = audio[r.start..r.start + take]
                    .iter()
                    .map(|&v| (v * rec_gain).clamp(-1.0, 1.0))
                    .collect();
                if let Ok(v) = encoder.voice(&seg) {
                    for (acc, &x) in sum_emb.iter_mut().zip(&v) {
                        *acc += f64::from(x);
                    }
                    n_emb += 1;
                    if protos.len() < 4
                        && protos.iter().all(|p| {
                            let c: f32 = p.iter().zip(&v).map(|(&a, &b)| a * b).sum();
                            c < 0.85
                        })
                    {
                        protos.push(v);
                    }
                }
            }
        }

        // If individual spans were all short, concatenate up to 4 s for one embedding.
        if n_emb == 0 && !clip.is_empty() {
            let boosted: Vec<f32> = clip.iter().map(|&v| (v * rec_gain).clamp(-1.0, 1.0)).collect();
            if let Ok(v) = encoder.voice(&boosted) {
                for (acc, &x) in sum_emb.iter_mut().zip(&v) {
                    *acc += f64::from(x);
                }
                n_emb = 1;
                protos.push(v);
            }
        }

        let norm = sum_emb.iter().map(|&x| x * x).sum::<f64>().sqrt().max(1e-10);
        let centroid: Vec<f32> = if n_emb > 0 {
            sum_emb.into_iter().map(|x| (x / norm) as f32).collect()
        } else {
            vec![0.0; 256]
        };
        if protos.is_empty() {
            protos.push(centroid.clone());
        }
        profiles.push(SpeakerProfile {
            clip,
            centroid,
            prototypes: protos,
        });
    }
    Ok(profiles)
}

pub(crate) fn diarize(
    env: &Environment,
    models: &Path,
    detector: &mut Session,
    audio: &[f32],
) -> Result<Option<FusionResult>> {
    if !is_available(models) {
        return Ok(None);
    }
    // Preserve raw recording level stats for downstream profile/separation steps on raw audio.
    let raw_p90 = {
        let hop = RATE / 10;
        let mut rms: Vec<f32> = audio
            .chunks_exact(hop)
            .map(|c| {
                (c.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / hop as f64).sqrt()
                    as f32
            })
            .collect();
        if rms.is_empty() {
            0.0
        } else {
            rms.sort_by(f32::total_cmp);
            rms[(rms.len() * 90 / 100).min(rms.len() - 1)]
        }
    };
    let raw_rec_gain = diarize::compute_recording_gain(audio, raw_p90);

    // Condition a temporary copy for diarization only (80 Hz HPF + noise-gated slow AGC).
    let conditioned = condition_diar_audio(audio);
    let mut timeline = MixTimeline::analyze(detector, &conditioned)?;
    let (p_sp, p_ov, pya_ovl_ratio) = pyannote_10ms_curves(&timeline);
    timeline.rec_gain = raw_rec_gain;
    timeline.rec_p90_rms = raw_p90;

    let pn = run_nemotron_probs(env, models, &conditioned)?;
    let (frame_masks, soft_ovl_mask, saturated, nem_ovl_ratio, solo_ratio) =
        fuse_timelines(&pn, &p_sp, &p_ov);

    Ok(Some(FusionResult {
        frame_masks,
        soft_ovl_mask,
        timeline,
        saturated,
        nem_ovl_ratio,
        solo_ratio,
        pya_ovl_ratio,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hpf_80hz_attenuates_dc_and_preserves_speech_band() {
        let n = RATE;
        let dc_and_tone: Vec<f32> = (0..n)
            .map(|i| 0.5 + 0.2 * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / RATE as f32).sin())
            .collect();
        let out = highpass_80hz(&dc_and_tone);
        let mid = &out[n / 4..3 * n / 4];
        let mean = mid.iter().sum::<f32>() / mid.len() as f32;
        let rms = (mid.iter().map(|&x| x * x).sum::<f32>() / mid.len() as f32).sqrt();
        assert!(mean.abs() < 1e-3, "DC offset must be removed, got {mean}");
        let expected_rms = 0.2 / std::f32::consts::SQRT_2;
        assert!(
            (rms - expected_rms).abs() < 0.01,
            "1 kHz tone must pass intact: {rms} vs {expected_rms}"
        );
    }

    #[test]
    fn condition_diar_audio_preserves_silence_and_levels_quiet_speech() {
        // 3 s noise floor (0.0005) + 3 s quiet 400 Hz speech (0.005) + 3 s loud 400 Hz speech (0.12)
        let mut sig = Vec::with_capacity(9 * RATE);
        for i in 0..9 * RATE {
            let t = i as f32 / RATE as f32;
            let amp = if i < 3 * RATE {
                0.0005
            } else if i < 6 * RATE {
                0.005
            } else {
                0.12
            };
            sig.push(amp * (2.0 * std::f32::consts::PI * 400.0 * t).sin());
        }
        let cond = condition_diar_audio(&sig);
        let sil_rms = (cond[RATE..2 * RATE].iter().map(|&x| x * x).sum::<f32>() / RATE as f32).sqrt();
        let quiet_rms =
            (cond[4 * RATE..5 * RATE].iter().map(|&x| x * x).sum::<f32>() / RATE as f32).sqrt();
        let peak = cond.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        assert!(sil_rms < 0.002, "silence must stay unboosted, got {sil_rms}");
        assert!(quiet_rms > 0.03, "quiet speech must be leveled up, got {quiet_rms}");
        assert!(peak < 1.0, "soft limiter must prevent clipping, got {peak}");
    }

    #[test]
    fn fusion_rescues_far_field_speech_and_blocks_clean_tail_fa() {
        let t = 240; // 2.4 s at 10 ms
        let mut pn = vec![[0.0f32; NEM_SPKS]; t];
        let mut p_sp = vec![0.0f32; t];
        let p_ov = vec![0.0f32; t];

        // Far-field dropout case (low coverage < 0.86):
        // Speaker 0 confident in [0.20, 0.70] s, drops to 0.18 in [0.70, 1.20] s
        // while pyannote still detects speech at 0.85 -> must be rescued!
        for i in 20..70 {
            pn[i][0] = 0.85;
            p_sp[i] = 0.90;
        }
        for i in 70..120 {
            pn[i][0] = 0.18;
            p_sp[i] = 0.85;
        }
        // Brief ghost blip for Speaker 3 (5 frames = 50 ms) must be dropped.
        for i in 150..155 {
            pn[i][3] = 0.90;
            p_sp[i] = 0.90;
        }

        let (masks, _, saturated, _, solo_r) = fuse_timelines(&pn, &p_sp, &p_ov);
        assert!(!saturated);
        assert!((solo_r - 1.0).abs() < 1e-4, "single speaker must have solo_ratio == 1.0");
        assert_eq!(masks.len(), 1, "ghost speaker must be filtered");
        assert!(
            masks[0][20..120].iter().all(|&v| v),
            "far-field tail must be rescued when Nemotron drops out"
        );

        // Clean high-coverage case (coverage > 0.99): one-sided pyannote tail with
        // pn == 0.0 (music/applause) must NOT be blindly dilated!
        let mut pn_c = vec![[0.0f32; NEM_SPKS]; 500];
        let mut sp_c = vec![0.0f32; 500];
        let ov_c = vec![0.0f32; 500];
        for i in 0..450 {
            pn_c[i][0] = 0.92;
            sp_c[i] = 0.95;
        }
        for i in 450..454 {
            // Music/applause tail: pyannote fires 0.82, Nemotron is 0.0
            sp_c[i] = 0.82;
        }
        let (masks_c, _, _, _, solo_c) = fuse_timelines(&pn_c, &sp_c, &ov_c);
        assert_eq!(masks_c.len(), 1);
        assert!((solo_c - 1.0).abs() < 1e-4);
        assert!(
            masks_c[0][450..454].iter().all(|&v| !v),
            "clean audio must not blindly dilate into zero-prob music/applause tails"
        );
    }

    #[test]
    fn aosc_cache_compression_respects_budget_and_preserves_all_speakers() {
        let n = 400;
        let mut embeds = Vec::with_capacity(n);
        let mut probs = Vec::with_capacity(n);
        for i in 0..n {
            let mut e = [0.0f32; HIDDEN];
            e[0] = i as f32;
            embeds.push(e);
            let mut p = [0.0f32; NEM_SPKS];
            p[i % 4] = 0.92;
            probs.push(p);
        }
        let sil = vec![0.0f32; HIDDEN];
        let (ce, cp) = compress_spkcache(&embeds, &probs, &sil, SPKCACHE_LEN);
        assert!(ce.len() <= SPKCACHE_LEN);
        assert_eq!(ce.len(), cp.len());
        for k in 0..4 {
            assert!(
                cp.iter().any(|row| row[k] > 0.5),
                "speaker {k} must survive cache compression"
            );
        }
    }
}
