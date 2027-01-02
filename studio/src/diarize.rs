//! Dense pyannote segmentation timeline, overlap-gated window classification,
//! and cross-stem arbitrated neural-VAD diarization (`diarization.rttm`).
use crate::{RATE, unmix::dot};
use anyhow::{Context, Result, ensure};
use ort::{session::Session, value::TensorRef};
use std::{fs, ops::Range, path::Path};

pub(crate) const CHUNK: usize = 10 * RATE;
// SincNet uses kernels 251,3,5,3,5,3 with strides 10,3,1,3,1,3.
pub(crate) const STEP: usize = 270;
pub(crate) const CENTER: usize = 495;
pub(crate) const GRID_FRAME: usize = RATE / 50; // 320 samples = 20 ms
const TIMELINE_STEP: usize = 2 * RATE; // 2.0 s sliding chunks

pub(crate) struct ChunkSeg {
    pub offset: usize,
    pub len: usize,
    pub probs: Vec<[f32; 7]>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum WindowKind {
    Silent,
    CleanSolo,
    /// Non-overlapping sequential turns in local [0..win_len] sample coordinates.
    CleanTurnSwitch(Vec<Range<usize>>),
    Overlap,
}

pub(crate) struct MixTimeline {
    pub len: usize,
    pub p_speech: Vec<f32>,
    pub p_solo: Vec<f32>,
    pub p_ovl: Vec<f32>,
    pub chunks: Vec<ChunkSeg>,
    pub rec_gain: f32,
    pub rec_p90_rms: f32,
}

pub(crate) fn segment_probs_with_gain(
    model: &mut Session,
    slice: &[f32],
    gain: f32,
) -> Result<Vec<[f32; 7]>> {
    let n = slice.len().min(CHUNK);
    if n < CENTER + STEP {
        return Ok(Vec::new());
    }
    let rms = (dot(&slice[..n], &slice[..n]) / n as f64).sqrt() as f32;
    if rms * gain < 1e-5 {
        return Ok(Vec::new());
    }
    let mut chunk = vec![0.0f32; CHUNK];
    for (dst, &src) in chunk[..n].iter_mut().zip(&slice[..n]) {
        *dst = (src * gain).clamp(-1.0, 1.0);
    }
    let outputs = model.run(ort::inputs![
        "waveform" => TensorRef::from_array_view(([1usize, 1, CHUNK], &chunk[..]))?
    ])?;
    let (shape, scores) = outputs[0].try_extract_tensor::<f32>()?;
    ensure!(shape.last() == Some(&7), "expected 7 segmentation classes");
    let mut probs = Vec::new();
    for (i, row) in scores.chunks_exact(7).enumerate() {
        let t = CENTER + i * STEP;
        if t >= n {
            break;
        }
        probs.push(std::array::from_fn(|c| row[c].exp()));
    }
    Ok(probs)
}

pub(crate) fn segment_probs(
    model: &mut Session,
    slice: &[f32],
    boost: bool,
    base_gain: f32,
) -> Result<Vec<[f32; 7]>> {
    let n = slice.len().min(CHUNK);
    if n < CENTER + STEP {
        return Ok(Vec::new());
    }
    let rms = (dot(&slice[..n], &slice[..n]) / n as f64).sqrt() as f32;
    let eff_rms = rms * base_gain;
    if eff_rms < 1e-5 {
        return Ok(Vec::new());
    }
    let gain = if boost {
        let extra = (0.06 / eff_rms).clamp(1.0, 4.0);
        let peak = slice[..n].iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let headroom = if peak > 1e-6 { 0.85 / peak } else { 1.0 };
        (base_gain * extra).min(headroom).max(base_gain)
    } else {
        base_gain
    };
    segment_probs_with_gain(model, slice, gain)
}

/// Compute uniform recording-level boost for far-field / quiet recordings
/// (e.g. AMI-SDM at -45 to -55 dBFS). Normal-level recordings (`p90_rms >= 0.035`)
/// receive exact unity gain (`1.0`).
pub(crate) fn compute_recording_gain(audio: &[f32], p90_rms: f32) -> f32 {
    if p90_rms > 1e-5 && p90_rms < 0.035 {
        let target = 0.055 / p90_rms;
        let peak = audio.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let headroom = if peak > 1e-6 { 0.85 / peak } else { 1.0 };
        target.min(headroom).clamp(1.0, 20.0)
    } else {
        1.0
    }
}

fn fill_uncovered_edges(vals: &mut [f32], counts: &[u32]) {
    if vals.is_empty() {
        return;
    }
    if let Some(first) = counts.iter().position(|&c| c > 0) {
        let v = vals[first];
        for slot in &mut vals[..first] {
            *slot = v;
        }
    }
    if let Some(last) = counts.iter().rposition(|&c| c > 0) {
        let v = vals[last];
        for slot in &mut vals[last + 1..] {
            *slot = v;
        }
    }
}

fn chunk_starts(len: usize, step: usize) -> Vec<usize> {
    if len <= CHUNK {
        return vec![0];
    }
    let mut starts = Vec::new();
    let mut offset = 0;
    loop {
        starts.push(offset);
        if offset + CHUNK >= len {
            break;
        }
        offset = (offset + step).min(len - CHUNK);
    }
    starts
}

pub(crate) fn recording_stats(audio: &[f32]) -> (f32, f32) {
    let n_grid = audio.len().div_ceil(GRID_FRAME).max(1);
    let frame_rms = frame_rms_grid(audio, n_grid);
    let rec_p90_rms = percentile(&frame_rms, 0.90);
    let rec_gain = compute_recording_gain(audio, rec_p90_rms);
    (rec_gain, rec_p90_rms)
}

impl MixTimeline {
    pub(crate) fn from_chunks(
        audio: &[f32],
        chunks: Vec<ChunkSeg>,
        rec_gain: f32,
        rec_p90_rms: f32,
    ) -> Self {
        let len = audio.len();
        let n_grid = len.div_ceil(GRID_FRAME).max(1);
        let mut sp_sum = vec![0.0f64; n_grid];
        let mut sl_sum = vec![0.0f64; n_grid];
        let mut ov_sum = vec![0.0f64; n_grid];
        let mut cnt = vec![0u32; n_grid];

        for chunk in &chunks {
            for (i, row) in chunk.probs.iter().enumerate() {
                let sample = chunk.offset + CENTER + i * STEP;
                if sample >= chunk.offset + chunk.len {
                    break;
                }
                let g = (sample / GRID_FRAME).min(n_grid - 1);
                sp_sum[g] += f64::from(1.0 - row[0]);
                sl_sum[g] += f64::from(row[1] + row[2] + row[3]);
                ov_sum[g] += f64::from(row[4] + row[5] + row[6]);
                cnt[g] += 1;
            }
        }

        let mut p_speech = vec![0.0f32; n_grid];
        let mut p_solo = vec![0.0f32; n_grid];
        let mut p_ovl = vec![0.0f32; n_grid];
        for g in 0..n_grid {
            if cnt[g] > 0 {
                let inv = 1.0 / cnt[g] as f64;
                p_speech[g] = (sp_sum[g] * inv) as f32;
                p_solo[g] = (sl_sum[g] * inv) as f32;
                p_ovl[g] = (ov_sum[g] * inv) as f32;
            }
        }
        fill_uncovered_edges(&mut p_speech, &cnt);
        fill_uncovered_edges(&mut p_solo, &cnt);
        fill_uncovered_edges(&mut p_ovl, &cnt);

        Self {
            len,
            p_speech,
            p_solo,
            p_ovl,
            chunks,
            rec_gain,
            rec_p90_rms,
        }
    }

    pub(crate) fn analyze(detector: &mut Session, audio: &[f32]) -> Result<Self> {
        let len = audio.len();
        let (rec_gain, rec_p90_rms) = recording_stats(audio);
        let mut chunks = Vec::new();
        for offset in chunk_starts(len, TIMELINE_STEP) {
            let n = CHUNK.min(len - offset);
            let probs = segment_probs_with_gain(detector, &audio[offset..offset + n], rec_gain)?;
            chunks.push(ChunkSeg {
                offset,
                len: n,
                probs,
            });
        }
        Ok(Self::from_chunks(audio, chunks, rec_gain, rec_p90_rms))
    }

    pub(crate) fn grid_range(&self, range: &Range<usize>) -> Range<usize> {
        let g0 = (range.start / GRID_FRAME).min(self.p_speech.len());
        let g1 = range.end.div_ceil(GRID_FRAME).min(self.p_speech.len());
        g0..g1.max(g0)
    }

    pub(crate) fn max_ovl_in(&self, range: &Range<usize>) -> f32 {
        let gr = self.grid_range(range);
        self.p_ovl[gr]
            .iter()
            .copied()
            .fold(0.0f32, f32::max)
    }

    pub(crate) fn speech_fraction_in(&self, range: &Range<usize>) -> f32 {
        let gr = self.grid_range(range);
        if gr.is_empty() {
            return 0.0;
        }
        let active = self.p_speech[gr.clone()]
            .iter()
            .filter(|&&p| p >= 0.45)
            .count();
        active as f32 / gr.len() as f32
    }

    /// Classify a separation window (`range`, typically 4 s) into `Silent`,
    /// `CleanSolo`, `CleanTurnSwitch`, or `Overlap`, also returning the
    /// estimated number of active pyannote slots inside `range`.
    pub(crate) fn classify_window(
        &self,
        range: &Range<usize>,
        audio_slice: &[f32],
    ) -> (WindowKind, usize) {
        let g2 = f64::from(self.rec_gain) * f64::from(self.rec_gain);
        if dot(audio_slice, audio_slice) * g2 < 1e-8 {
            return (WindowKind::Silent, 0);
        }
        let gr = self.grid_range(range);
        if gr.is_empty() {
            return (WindowKind::Silent, 0);
        }
        let grid_speech_frames = self.p_speech[gr.clone()]
            .iter()
            .filter(|&&p| p >= 0.22)
            .count();
        let grid_max_ovl = self.p_ovl[gr.clone()]
            .iter()
            .copied()
            .fold(0.0f32, f32::max);

        // Pick the chunk that fully contains `range` and centers it best.
        let win_mid = (range.start + range.end) / 2;
        let best_chunk = self
            .chunks
            .iter()
            .filter(|c| c.offset <= range.start && c.offset + c.len >= range.end)
            .min_by_key(|c| (c.offset + c.len / 2).abs_diff(win_mid))
            .or_else(|| {
                self.chunks.iter().max_by_key(|c| {
                    range
                        .end
                        .min(c.offset + c.len)
                        .saturating_sub(range.start.max(c.offset))
                })
            });

        let Some(chunk) = best_chunk else {
            return if grid_speech_frames < 4 {
                (WindowKind::Silent, 0)
            } else {
                (WindowKind::Overlap, 2)
            };
        };

        // Collect all frames of the centered chunk falling inside `range`.
        let mut frames: Vec<(usize, [f32; 7])> = Vec::new();
        for (i, &row) in chunk.probs.iter().enumerate() {
            let t = chunk.offset + CENTER + i * STEP;
            if t >= range.start && t < range.end {
                frames.push((t - range.start, row));
            }
        }
        if frames.is_empty() {
            return if grid_speech_frames < 4 {
                (WindowKind::Silent, 0)
            } else {
                (WindowKind::Overlap, 2)
            };
        }

        let mut speech_cnt = 0usize;
        let mut ovl_sum = 0.0f32;
        let mut solo_ratio_sum = 0.0f32;
        let mut chunk_max_ovl = 0.0f32;
        let mut chunk_ovl_frames = 0usize;
        let mut slot_frames = [0usize; 4];
        let mut slot_ovl_frames = [0usize; 4];

        for &(_, row) in &frames {
            let p_sp = 1.0 - row[0];
            let p_sl = row[1] + row[2] + row[3];
            let p_ov = row[4] + row[5] + row[6];
            chunk_max_ovl = chunk_max_ovl.max(p_ov);
            if p_ov >= 0.15 {
                chunk_ovl_frames += 1;
            }
            if p_sp >= 0.22 {
                speech_cnt += 1;
            }
            if p_sp >= 0.35 {
                ovl_sum += p_ov;
                solo_ratio_sum += p_sl / p_sp.max(1e-4);
            }
            for s in 1..=3 {
                if row[s] >= 0.35 {
                    slot_frames[s] += 1;
                }
            }
            if row[4] >= 0.25 {
                slot_ovl_frames[1] += 1;
                slot_ovl_frames[2] += 1;
            }
            if row[5] >= 0.25 {
                slot_ovl_frames[1] += 1;
                slot_ovl_frames[3] += 1;
            }
            if row[6] >= 0.25 {
                slot_ovl_frames[2] += 1;
                slot_ovl_frames[3] += 1;
            }
        }

        if speech_cnt < 4 && grid_speech_frames < 4 {
            return (WindowKind::Silent, 0);
        }

        let active_slots = (1..=3)
            .filter(|&s| slot_frames[s] + slot_ovl_frames[s] >= 5)
            .count();
        let active_solo_slots: Vec<usize> = (1..=3).filter(|&s| slot_frames[s] >= 5).collect();
        let mut sorted_sf = [slot_frames[1], slot_frames[2], slot_frames[3]];
        sorted_sf.sort_unstable();
        let second_slot_frames = sorted_sf[1];

        let speech_hi_cnt = frames
            .iter()
            .filter(|&&(_, row)| 1.0 - row[0] >= 0.35)
            .count();
        let mean_ovl_sp = if speech_hi_cnt > 0 {
            ovl_sum / speech_hi_cnt as f32
        } else {
            0.0
        };
        let mean_solo_ratio = if speech_hi_cnt > 0 {
            solo_ratio_sum / speech_hi_cnt as f32
        } else {
            0.0
        };

        // Also check across ALL chunks covering `range` whether any other chunk
        // sees >= 2 distinct solo slots.
        let mut any_chunk_multi_slot = active_solo_slots.len() >= 2;
        let mut max_slots_any_chunk = active_slots;
        for c in &self.chunks {
            if c.offset + c.len <= range.start || c.offset >= range.end {
                continue;
            }
            let mut cs = [0usize; 4];
            let mut co = [0usize; 4];
            for (i, &row) in c.probs.iter().enumerate() {
                let t = c.offset + CENTER + i * STEP;
                if t < range.start || t >= range.end {
                    continue;
                }
                for s in 1..=3 {
                    if row[s] >= 0.35 {
                        cs[s] += 1;
                    }
                }
                if row[4] >= 0.25 {
                    co[1] += 1;
                    co[2] += 1;
                }
                if row[5] >= 0.25 {
                    co[1] += 1;
                    co[3] += 1;
                }
                if row[6] >= 0.25 {
                    co[2] += 1;
                    co[3] += 1;
                }
            }
            let c_solo = (1..=3).filter(|&s| cs[s] >= 5).count();
            let c_all = (1..=3).filter(|&s| cs[s] + co[s] >= 5).count();
            if c_solo >= 2 {
                any_chunk_multi_slot = true;
            }
            max_slots_any_chunk = max_slots_any_chunk.max(c_all);
        }

        // Require multi-frame or multi-chunk-averaged overlap confirmation so a
        // single 17 ms noise/reverb spike does not push a clean solo window into
        // MossFormer2 separation.
        let grid_ovl_frames = self.p_ovl[gr.clone()]
            .iter()
            .filter(|&&p| p >= 0.15)
            .count();
        let has_real_overlap = grid_ovl_frames >= 3
            || grid_max_ovl >= 0.25
            || (chunk_ovl_frames >= 4 && chunk_max_ovl >= 0.20)
            || mean_ovl_sp >= 0.04;

        if has_real_overlap {
            return (WindowKind::Overlap, max_slots_any_chunk.max(2));
        }

        if !any_chunk_multi_slot
            && active_solo_slots.len() <= 1
            && second_slot_frames < 4
            && mean_solo_ratio >= 0.85
        {
            return (WindowKind::CleanSolo, 1);
        }

        // Attempt CleanTurnSwitch: non-overlapping sequential solo turns in the window.
        if let Some(segs) = extract_clean_turn_segments(&frames, range.len()) {
            return (WindowKind::CleanTurnSwitch(segs), max_slots_any_chunk.max(2));
        }

        (WindowKind::Overlap, max_slots_any_chunk.max(2))
    }
}

/// Extract contiguous non-overlapping single-slot turns in local coordinates
/// `[0..win_len]` when there is no overlap in the window. Returns `None` if
/// turns are fragmented, interleaved rapidly, or leave >12% of speech uncovered.
fn extract_clean_turn_segments(
    frames: &[(usize, [f32; 7])],
    win_len: usize,
) -> Option<Vec<Range<usize>>> {
    let mut raw: Vec<(usize, usize, usize)> = Vec::new(); // (slot, start_sample, end_sample)
    let mut total_speech = 0usize;
    let mut covered_speech = 0usize;

    for &(t, row) in frames {
        let p_sp = 1.0 - row[0];
        if p_sp >= 0.35 {
            total_speech += 1;
        }
        let best_slot = (1..=3).max_by(|&a, &b| row[a].total_cmp(&row[b]))?;
        let p_best = row[best_slot];
        if p_best >= 0.45 && (row[4] + row[5] + row[6]) < 0.08 {
            if p_sp >= 0.35 {
                covered_speech += 1;
            }
            let lo = t.saturating_sub(STEP);
            let hi = (t + STEP).min(win_len);
            if let Some(last) = raw.last_mut()
                && last.0 == best_slot
                && lo <= last.2 + RATE * 45 / 100
            {
                last.2 = last.2.max(hi);
            } else {
                raw.push((best_slot, lo, hi));
            }
        }
    }

    if total_speech == 0 || (covered_speech as f32 / total_speech as f32) < 0.88 {
        return None;
    }

    // Filter out tiny blips (< 0.25 s) and ensure <= 3 clean turns.
    let kept: Vec<(usize, usize, usize)> = raw
        .into_iter()
        .filter(|&(_, s, e)| e.saturating_sub(s) >= RATE / 4)
        .collect();
    if kept.len() < 2 || kept.len() > 3 {
        return None;
    }
    // Check that consecutive turns do not overlap and are separated or cleanly ordered.
    for pair in kept.windows(2) {
        if pair[0].0 == pair[1].0 || pair[1].1 < pair[0].2 {
            return None;
        }
    }
    Some(kept.into_iter().map(|(_, s, e)| s..e).collect())
}

/// Apply morphological smoothing to a boolean activity mask:
/// 1) Fill internal gaps `<= gap_frames`,
/// 2) Remove isolated active islands `< min_frames`.
pub(crate) fn morph_smooth(mask: &mut [bool], gap_frames: usize, min_frames: usize) {
    let n = mask.len();
    if n == 0 {
        return;
    }
    if gap_frames > 0 {
        let mut i = 0;
        while i < n {
            if !mask[i] {
                let mut j = i;
                while j < n && !mask[j] {
                    j += 1;
                }
                if i > 0 && j < n && (j - i) <= gap_frames {
                    mask[i..j].fill(true);
                }
                i = j;
            } else {
                i += 1;
            }
        }
    }
    if min_frames > 1 {
        let mut i = 0;
        while i < n {
            if mask[i] {
                let mut j = i;
                while j < n && mask[j] {
                    j += 1;
                }
                if (j - i) < min_frames {
                    mask[i..j].fill(false);
                }
                i = j;
            } else {
                i += 1;
            }
        }
    }
}

/// Compute per-frame (20 ms grid) speech probabilities on a single separated
/// stem, skipping completely silent 10 s chunks so runtime scales with active
/// speaker-seconds rather than `N * duration`.
fn stem_speech_probs(
    detector: &mut Session,
    stem: &[f32],
    n_grid: usize,
    rec_gain: f32,
) -> Result<Vec<f32>> {
    let mut sp_sum = vec![0.0f64; n_grid];
    let mut cnt = vec![0u32; n_grid];
    let step = 5 * RATE;
    for offset in chunk_starts(stem.len(), step) {
        let n = CHUNK.min(stem.len() - offset);
        let slice = &stem[offset..offset + n];
        let rms = (dot(slice, slice) / n.max(1) as f64).sqrt();
        if rms * f64::from(rec_gain) < 1e-5 {
            continue;
        }
        let probs = segment_probs_with_gain(detector, slice, rec_gain)?;
        for (i, row) in probs.iter().enumerate() {
            let sample = offset + CENTER + i * STEP;
            if sample >= offset + n {
                break;
            }
            let g = (sample / GRID_FRAME).min(n_grid - 1);
            sp_sum[g] += f64::from(1.0 - row[0]);
            cnt[g] += 1;
        }
    }
    let mut out = vec![0.0f32; n_grid];
    for g in 0..n_grid {
        if cnt[g] > 0 {
            out[g] = (sp_sum[g] / cnt[g] as f64) as f32;
        }
    }
    // Only fill edges if that stem actually had active speech near the edge.
    if n_grid >= 3 {
        if cnt[0] == 0 && cnt[1] > 0 && out[1] >= 0.45 {
            out[0] = out[1];
        }
        if cnt[n_grid - 1] == 0 && cnt[n_grid - 2] > 0 && out[n_grid - 2] >= 0.45 {
            out[n_grid - 1] = out[n_grid - 2];
        }
    }
    Ok(out)
}

fn frame_rms_grid(x: &[f32], n_grid: usize) -> Vec<f32> {
    let mut rms = vec![0.0f32; n_grid];
    for (g, chunk) in x.chunks(GRID_FRAME).enumerate().take(n_grid) {
        rms[g] = (dot(chunk, chunk) / chunk.len().max(1) as f64).sqrt() as f32;
    }
    rms
}

fn percentile(vals: &[f32], q: f32) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(f32::total_cmp);
    let idx = ((sorted.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx]
}

/// Arbitrate per-stem neural-VAD speech probabilities against per-frame stem
/// RMS dominance, mix-level overlap posteriors, and adaptive noise floor.
///
/// Suppresses ghost crosstalk false alarms while preserving quiet (`-12 dB`)
/// simultaneous overlaps and far-field (`-53 dBFS`) voices.
pub(crate) fn arbitrate_frames(
    mix_rms: &[f32],
    mix_p_speech: &[f32],
    mix_p_ovl: &[f32],
    stem_probs: &[Vec<f32>],
    stem_rms: &[Vec<f32>],
) -> Vec<Vec<bool>> {
    let n_stems = stem_probs.len();
    let n_grid = mix_rms.len();
    if n_stems == 0 || n_grid == 0 {
        return Vec::new();
    }

    // Adaptive silence floor derived from the mix itself so both broadcast
    // (-18 dBFS) and distant AMI-SDM (-53 dBFS) recordings work cleanly.
    let mix_p90 = percentile(mix_rms, 0.90);
    let mix_p10 = percentile(mix_rms, 0.10);
    let abs_floor = (mix_p90 * 0.015).max(1.5e-5).min(2e-3);
    // For quiet far-field audio, noise floor sits close to speech; keep floor conservative.
    let noise_gate = (mix_p10 * 0.85).min(mix_p90 * 0.06);

    let mut masks = vec![vec![false; n_grid]; n_stems];

    if n_stems == 1 {
        for t in 0..n_grid {
            let p_stem = stem_probs[0][t];
            let p_mix = mix_p_speech[t];
            let r_stem = stem_rms[0][t];
            let r_mix = mix_rms[t];
            // Single-speaker mode: raw mix neural VAD protects quiet far-field
            // speakers from close-mic denoiser suppression (Scicom step.onnx),
            // while denoised stem VAD confirms speech during noisy passages.
            let mix_active = r_mix >= abs_floor && p_mix >= 0.50;
            let stem_active = r_stem >= abs_floor && p_stem >= 0.55 && p_mix >= 0.20;
            masks[0][t] = mix_active || stem_active;
        }
        morph_smooth(&mut masks[0], 7, 4);
        return masks;
    }

    // Multi-speaker cross-stem arbitration.
    for t in 0..n_grid {
        let m_sp = mix_p_speech[t];
        let m_ovl = mix_p_ovl[t];

        // Find the strongest stem with plausible speech at frame t.
        let mut dom_rms = 0.0f32;
        let mut dom_idx = None;
        for k in 0..n_stems {
            let r = stem_rms[k][t];
            let p = stem_probs[k][t];
            if r >= abs_floor && p >= 0.42 && r > dom_rms {
                dom_rms = r;
                dom_idx = Some(k);
            }
        }
        let Some(dom_k) = dom_idx else {
            continue;
        };

        // Dominant stem gate: require slightly higher confidence if the raw
        // mix itself says silence (suppresses phantom noise-floor speech).
        let dom_thresh = if m_sp < 0.20 {
            0.68
        } else if m_sp < 0.40 {
            0.54
        } else {
            0.46
        };
        let dom_active = stem_probs[dom_k][t] >= dom_thresh
            && (stem_rms[dom_k][t] >= noise_gate || stem_probs[dom_k][t] >= 0.62);
        if dom_active {
            masks[dom_k][t] = true;
        }

        // Secondary stems: cross-stem dominance gating, strictly overlap-aware so
        // real `-12 dB` simultaneous overlaps pass while window-crossfade transitions
        // and solo crosstalk bleed never generate extra-overlap false alarms.
        for k in 0..n_stems {
            if k == dom_k {
                continue;
            }
            let r = stem_rms[k][t];
            let p = stem_probs[k][t];
            if r < abs_floor || p < 0.48 {
                continue;
            }
            let rel_db = 20.0 * (r / dom_rms.max(1e-12)).log10();
            let keep = if m_ovl >= 0.38 {
                // Mix confirms overlap: allow quiet secondary speakers down to -15 dB.
                rel_db >= -15.0 && p >= 0.50
            } else if m_ovl >= 0.25 {
                // Moderate overlap evidence: require strong secondary energy and VAD.
                rel_db >= -9.0 && p >= 0.65
            } else {
                // Mix strongly indicates solo speech: never emit a second simultaneous
                // speaker (eliminates 1s crossfade and solo-bleed overlap FA).
                false
            };
            if keep {
                masks[k][t] = true;
            }
        }
    }

    for mask in &mut masks {
        // Fill intra-speech dips <= 140 ms (7 frames), drop blips < 80 ms (4 frames).
        morph_smooth(mask, 7, 4);
    }
    masks
}

fn sanitize_file_id(input: &Path) -> String {
    let raw = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("audio");
    let cleaned: String = raw
        .chars()
        .map(|c| if c.is_whitespace() { '_' } else { c })
        .collect();
    if cleaned.is_empty() {
        "audio".to_owned()
    } else {
        cleaned
    }
}

pub(crate) fn format_rttm_step(
    file_id: &str,
    masks: &[Vec<bool>],
    total_samples: usize,
    frame_samples: usize,
) -> String {
    let max_sec = total_samples as f64 / RATE as f64;
    let frame_sec = frame_samples as f64 / RATE as f64;
    let mut segs: Vec<(f64, f64, usize)> = Vec::new();
    for (k, mask) in masks.iter().enumerate() {
        let mut start = None;
        for (i, &on) in mask.iter().enumerate() {
            match (on, start) {
                (true, None) => start = Some(i),
                (false, Some(s)) => {
                    let t0 = s as f64 * frame_sec;
                    let t1 = (i as f64 * frame_sec).min(max_sec);
                    if t1 > t0 + 1e-4 {
                        segs.push((t0, t1 - t0, k + 1));
                    }
                    start = None;
                }
                _ => {}
            }
        }
        if let Some(s) = start {
            let t0 = s as f64 * frame_sec;
            let t1 = (mask.len() as f64 * frame_sec).min(max_sec);
            if t1 > t0 + 1e-4 {
                segs.push((t0, t1 - t0, k + 1));
            }
        }
    }
    segs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
    let mut out = String::new();
    for (t0, dur, spk) in segs {
        use std::fmt::Write;
        let _ = writeln!(
            out,
            "SPEAKER {file_id} 1 {t0:.3} {dur:.3} <NA> <NA> speaker-{spk} <NA> <NA>"
        );
    }
    out
}

pub(crate) fn format_rttm(file_id: &str, masks: &[Vec<bool>], total_samples: usize) -> String {
    format_rttm_step(file_id, masks, total_samples, GRID_FRAME)
}

pub(crate) fn write_rttm_masks(
    input: &Path,
    out_dir: &Path,
    masks: &[Vec<bool>],
    total_samples: usize,
    frame_samples: usize,
) -> Result<()> {
    let file_id = sanitize_file_id(input);
    let rttm = format_rttm_step(&file_id, masks, total_samples, frame_samples);
    fs::write(out_dir.join("diarization.rttm"), rttm)
        .with_context(|| format!("writing {}", out_dir.join("diarization.rttm").display()))?;
    Ok(())
}

pub(crate) fn write_rttm(
    detector: &mut Session,
    input: &Path,
    out_dir: &Path,
    mix: &[f32],
    mix_tl: &MixTimeline,
    stem_tracks: &[Vec<i16>],
) -> Result<()> {
    let n_grid = mix_tl.p_speech.len();
    let mix_rms = frame_rms_grid(mix, n_grid);
    let mut stem_probs = Vec::with_capacity(stem_tracks.len());
    let mut stem_rms = Vec::with_capacity(stem_tracks.len());
    for track in stem_tracks {
        let f: Vec<f32> = track.iter().map(|&x| f32::from(x) / 32768.0).collect();
        stem_rms.push(frame_rms_grid(&f, n_grid));
        stem_probs.push(stem_speech_probs(detector, &f, n_grid, mix_tl.rec_gain)?);
    }
    let masks = arbitrate_frames(
        &mix_rms,
        &mix_tl.p_speech,
        &mix_tl.p_ovl,
        &stem_probs,
        &stem_rms,
    );
    let file_id = sanitize_file_id(input);
    let rttm = format_rttm(&file_id, &masks, mix.len());
    fs::write(out_dir.join("diarization.rttm"), rttm)
        .with_context(|| format!("writing {}", out_dir.join("diarization.rttm").display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn morphological_smoothing_fills_brief_dips_and_drops_blips() {
        let mut mask = vec![false; 30];
        // Active span with a 4-frame dip in the middle -> should bridge.
        mask[2..8].fill(true);
        mask[12..18].fill(true);
        // Isolated 2-frame blip -> should drop.
        mask[24..26].fill(true);
        morph_smooth(&mut mask, 5, 4);
        assert!(mask[2..18].iter().all(|&v| v));
        assert!(mask[18..].iter().all(|&v| !v));
    }

    #[test]
    fn cross_stem_arbitration_suppresses_bleed_and_preserves_quiet_overlap() {
        let n = 20;
        let mix_rms = vec![0.10f32; n];
        let mix_p_speech = vec![0.95f32; n];
        // First 10 frames: solo speech (mix_p_ovl = 0.01) with -18 dB bleed on stem 2.
        // Last 10 frames: real overlap (mix_p_ovl = 0.85) with -12 dB quiet voice on stem 2.
        let mut mix_p_ovl = vec![0.01f32; n];
        mix_p_ovl[10..].fill(0.85);
        let stem_probs = vec![vec![0.95f32; n], vec![0.75f32; n]];
        let mut r2 = vec![0.0125f32; n]; // -18 dB relative to 0.10
        r2[10..].fill(0.0251); // -12 dB relative to 0.10
        let stem_rms = vec![vec![0.10f32; n], r2];

        let masks = arbitrate_frames(&mix_rms, &mix_p_speech, &mix_p_ovl, &stem_probs, &stem_rms);
        assert!(masks[0].iter().all(|&v| v));
        assert!(masks[1][..10].iter().all(|&v| !v), "bleed must be suppressed");
        assert!(
            masks[1][10..].iter().all(|&v| v),
            "-12 dB overlap must be preserved"
        );

        // Even an equal-level (0 dB) window-crossfade copy during solo speech
        // (mix_p_ovl = 0.02) must NOT emit simultaneous double-speaker FA.
        let solo_ovl = vec![0.02f32; n];
        let equal_rms = vec![vec![0.10f32; n], vec![0.095f32; n]];
        let high_probs = vec![vec![0.92f32; n], vec![0.90f32; n]];
        let solo_masks = arbitrate_frames(&mix_rms, &mix_p_speech, &solo_ovl, &high_probs, &equal_rms);
        assert!(solo_masks[0].iter().all(|&v| v));
        assert!(
            solo_masks[1].iter().all(|&v| !v),
            "solo crossfade must not trigger overlap FA"
        );

        // Single-speaker far-field mode: if close-mic denoiser suppresses the
        // stem (stem_rms = 0, stem_prob = 0) while mix neural VAD is high,
        // speaker-1 activity is still preserved without Miss regression.
        let ff_mix_rms = vec![0.0025f32; n];
        let ff_mix_sp = vec![0.92f32; n];
        let ff_mix_ovl = vec![0.01f32; n];
        let ff_stem_p = vec![vec![0.0f32; n]];
        let ff_stem_r = vec![vec![0.0f32; n]];
        let ff_masks = arbitrate_frames(
            &ff_mix_rms,
            &ff_mix_sp,
            &ff_mix_ovl,
            &ff_stem_p,
            &ff_stem_r,
        );
        assert!(
            ff_masks[0].iter().all(|&v| v),
            "single-speaker far-field speech must survive denoiser suppression"
        );
    }

    #[test]
    fn rttm_formatting_is_sorted_and_standard() {
        let masks = vec![
            vec![false, true, true, false, false],
            vec![true, true, false, true, true],
        ];
        let text = format_rttm("meeting 01", &masks, 5 * GRID_FRAME);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].starts_with("SPEAKER meeting 01 1 0.000 0.040 <NA> <NA> speaker-2"));
        assert!(lines[1].starts_with("SPEAKER meeting 01 1 0.020 0.040 <NA> <NA> speaker-1"));
        assert!(lines[2].starts_with("SPEAKER meeting 01 1 0.060 0.040 <NA> <NA> speaker-2"));
    }

    #[test]
    fn recording_gain_boosts_far_field_and_preserves_normal_audio() {
        let normal: Vec<f32> = (0..RATE).map(|i| 0.12 * (i as f32 * 0.05).sin()).collect();
        assert_eq!(compute_recording_gain(&normal, 0.085), 1.0);

        // -53 dBFS far-field audio (~0.0022 RMS) gets boosted cleanly without clipping.
        let far_field: Vec<f32> = (0..RATE).map(|i| 0.003 * (i as f32 * 0.05).sin()).collect();
        let gain = compute_recording_gain(&far_field, 0.0022);
        assert!(gain >= 12.0 && gain <= 20.0);
        assert!(0.003 * gain <= 0.85);
    }
}
