//! Automatic speaker discovery combining pyannote segmentation, blind
//! MossFormer2 source separation (including recursive Level-2 peeling for
//! 3+ simultaneous voices), echo/bleed verification, silence-immune WeSpeaker
//! embeddings, and simultaneous-speech-aware agglomerative clustering.
//! ONNX inputs: FredrikKarlssonSpeech/pyannote-speaker-diarization-onnx.
use crate::{
    RATE,
    diarize::{self, CENTER, GRID_FRAME, MixTimeline, STEP, WindowKind},
    separate::{resolve_model, session},
    speakers::MAX_SPEAKERS,
    unmix::{self, CachedWindow, dot},
};
use anyhow::{Context, Result, ensure};
use ort::{environment::Environment, session::Session, value::TensorRef};
use realfft::{RealFftPlanner, RealToComplex};
use std::{f32::consts::TAU, ops::Range, path::Path, sync::Arc};

const BANDS: usize = 80;
const MAX_CLIP: usize = 4 * RATE;
const MIN_TURN_SAMPLES: usize = RATE * 60 / 100; // 0.60 s
const AHC_DISJOINT_MERGE: f32 = 0.35;
const AHC_SIMULTANEOUS_MERGE: f32 = 0.54;

#[derive(Clone)]
pub(crate) struct SpeakerProfile {
    pub clip: Vec<f32>,
    pub centroid: Vec<f32>,
    pub prototypes: Vec<Vec<f32>>,
}

pub(crate) struct Discovered {
    pub speakers: Vec<SpeakerProfile>,
    pub cache: Vec<CachedWindow>,
    pub encoder: Encoder,
    pub moss: Option<Session>,
    pub detector: Session,
    pub timeline: MixTimeline,
}

struct Turn {
    range: Range<usize>,
    quality: f32,
    density: f32,
}

struct StreamAnalysis {
    turns: Vec<Turn>,
    speech_dur_s: f32,
    solo_dur_s: f32,
    ovl_dur_s: f32,
    ovl_ratio: f32,
    active_slots: usize,
    slot_spans: Vec<Range<usize>>,
}

struct Fragment {
    range: Range<usize>,
    audio: Vec<f32>,
    emb: Vec<f32>,
    duration_s: f32,
    purity: f32,
    is_raw_solo: bool,
    level: u8,
    group_id: Option<usize>,
    stream_id: u8,
}

// Extract clean single-speaker turns from pyannote probabilities.
// Silence inside a phrase is allowed; another speaker or overlap ends the turn.
// Only trim boundary clearance where adjacent to another voice/overlap so
// genuine short solo phrases bounded by silence keep their full duration.
fn solo_turns_from_probs(
    probs: &[[f32; 7]],
    audio: Option<&[f32]>,
    offset: usize,
    end: usize,
    min_len: usize,
) -> Vec<Turn> {
    let mean_p = audio.map_or(0.0, |s| dot(s, s) / s.len().max(1) as f64);
    let silence_floor = mean_p * 0.0005; // -33 dB below window mean
    let mut turns = Vec::new();
    for slot in 1..=3 {
        let mut active: Vec<(usize, usize, f32)> = Vec::new();
        let mut flush = |frames: &mut Vec<(usize, usize, f32)>| {
            if let (Some(&(first_idx, first_t, _)), Some(&(last_idx, last_t, _))) =
                (frames.first(), frames.last())
            {
                let trim_left = if first_idx > 0 && probs[first_idx - 1][0] < 0.55 {
                    2 * STEP
                } else {
                    0
                };
                let trim_right = if last_idx + 1 < probs.len() && probs[last_idx + 1][0] < 0.55 {
                    2 * STEP
                } else {
                    0
                };
                let start = (first_t + trim_left).min(end);
                let stop = last_t.saturating_sub(trim_right).min(end);
                let confidence = frames.iter().map(|&(_, _, p)| p).sum::<f32>() * STEP as f32;
                let min_conf = min_len as f32 * 0.78;
                if stop >= start + min_len && confidence >= min_conf {
                    let density = confidence / (last_t + STEP - first_t) as f32;
                    let length = (stop - start) as f32 / MAX_CLIP as f32;
                    if density >= 0.54 {
                        turns.push(Turn {
                            range: start..stop,
                            quality: density * length.sqrt(),
                            density,
                        });
                    }
                }
            }
            frames.clear();
        };
        for (i, row) in probs.iter().enumerate() {
            let local_t = CENTER + i * STEP;
            let t = offset + local_t;
            if t >= end {
                break;
            }
            let audio_silent = audio.is_some_and(|s| {
                let lo = local_t.saturating_sub(STEP / 2);
                let hi = (local_t + STEP / 2).min(s.len());
                hi > lo && dot(&s[lo..hi], &s[lo..hi]) / (hi - lo) as f64 <= silence_floor
            });
            let p = row[slot];
            let ovl = row[4] + row[5] + row[6];
            if let Some(&(_, first_t, _)) = active.first()
                && t > first_t + MAX_CLIP
            {
                flush(&mut active);
            }
            if !audio_silent && p >= 0.52 && ovl <= 0.25 {
                active.push((i, t, p));
            } else if (!audio_silent && 1.0 - p - row[0] > 0.35)
                || active
                    .last()
                    .is_some_and(|&(_, prev_t, _)| t > prev_t + RATE * 22 / 100)
            {
                flush(&mut active);
            }
        }
        flush(&mut active);
    }
    turns
}

fn analyze_stream(
    model: &mut Session,
    slice: &[f32],
    offset: usize,
    rec_gain: f32,
) -> Result<StreamAnalysis> {
    let probs = diarize::segment_probs(model, slice, true, rec_gain)?;
    let frame_s = STEP as f32 / RATE as f32;
    let mut speech_frames = 0usize;
    let mut solo_frames = 0usize;
    let mut ovl_frames = 0usize;
    let mut slot_frames = [0usize; 4];
    for row in &probs {
        let p_speech = 1.0 - row[0];
        let p_ovl = row[4] + row[5] + row[6];
        let p_solo = row[1] + row[2] + row[3];
        if p_speech >= 0.50 {
            speech_frames += 1;
        }
        if p_ovl >= 0.32 {
            ovl_frames += 1;
        }
        if p_solo >= 0.52 && p_ovl <= 0.25 {
            solo_frames += 1;
        }
        for s in 1..=3 {
            if row[s] >= 0.52 && p_ovl <= 0.25 {
                slot_frames[s] += 1;
            }
        }
    }
    let active_slots = (1..=3)
        .filter(|&s| slot_frames[s] as f32 * frame_s >= 0.35)
        .count();
    let dominant_slot = (1..=3).max_by_key(|&s| slot_frames[s]).unwrap_or(1);

    let turns = solo_turns_from_probs(
        &probs,
        Some(slice),
        offset,
        offset + slice.len(),
        MIN_TURN_SAMPLES,
    );

    // Collect merged active spans for the dominant slot (fallback when short
    // speech bursts are separated by brief pauses inside one clean stream).
    let mut slot_spans: Vec<Range<usize>> = Vec::new();
    let pad = 2 * STEP;
    for (i, row) in probs.iter().enumerate() {
        let p_ovl = row[4] + row[5] + row[6];
        if row[dominant_slot] >= 0.52 && p_ovl <= 0.22 {
            let t = CENTER + i * STEP;
            let lo = t.saturating_sub(pad);
            let hi = (t + pad).min(slice.len());
            if let Some(last) = slot_spans.last_mut()
                && lo <= last.end + STEP
            {
                last.end = last.end.max(hi);
            } else {
                slot_spans.push(lo..hi);
            }
        }
    }

    let speech_dur_s = speech_frames as f32 * frame_s;
    let solo_dur_s = solo_frames as f32 * frame_s;
    let ovl_dur_s = ovl_frames as f32 * frame_s;
    let ovl_ratio = ovl_frames as f32 / speech_frames.max(1) as f32;

    Ok(StreamAnalysis {
        turns,
        speech_dur_s,
        solo_dur_s,
        ovl_dur_s,
        ovl_ratio,
        active_slots,
        slot_spans,
    })
}

fn raw_candidates_from_timeline(
    timeline: &MixTimeline,
    audio: &[f32],
    turn_power_floor: f64,
) -> (Vec<Turn>, Vec<(Range<usize>, usize)>) {
    let mut turns = Vec::new();
    let mut chunk_slots = Vec::new();
    let frame_s = STEP as f32 / RATE as f32;
    for chunk in &timeline.chunks {
        let offset = chunk.offset;
        let n = chunk.len;
        let mut slot_active = [0usize; 4];
        for row in &chunk.probs {
            for s in 1..=3 {
                if row[s] >= 0.50 {
                    slot_active[s] += 1;
                }
            }
            if row[4] >= 0.40 {
                slot_active[1] += 1;
                slot_active[2] += 1;
            }
            if row[5] >= 0.40 {
                slot_active[1] += 1;
                slot_active[3] += 1;
            }
            if row[6] >= 0.40 {
                slot_active[2] += 1;
                slot_active[3] += 1;
            }
        }
        let active_n = (1..=3)
            .filter(|&s| slot_active[s] as f32 * frame_s >= 0.35)
            .count();
        chunk_slots.push((offset..offset + n, active_n));
        turns.extend(solo_turns_from_probs(
            &chunk.probs,
            Some(&audio[offset..offset + n]),
            offset,
            offset + n,
            MIN_TURN_SAMPLES,
        ));
    }
    turns.sort_by(|a, b| b.quality.total_cmp(&a.quality));
    let mut selected: Vec<Turn> = Vec::new();
    for turn in turns {
        let a = &turn.range;
        if selected.iter().any(|other| {
            let b = &other.range;
            let shared = a.end.min(b.end).saturating_sub(a.start.max(b.start));
            shared * 2 >= a.len().min(b.len())
        }) {
            continue;
        }
        let mean_power = dot(&audio[a.clone()], &audio[a.clone()]) / a.len().max(1) as f64;
        if mean_power > turn_power_floor {
            selected.push(turn);
        }
    }
    (selected, chunk_slots)
}

// Detect whether `weak` is linear bleed or a delayed room echo (0..150 ms) of
// `strong` using exact FFT cross-correlation and centered 10 ms RMS envelope
// correlation. Independent speakers (even at -12 dB) remain uncorrelated.
pub(crate) fn is_echo_or_bleed(weak: &[f32], strong: &[f32]) -> bool {
    let n = weak.len().min(strong.len());
    if n < 320 {
        return true;
    }
    let w = &weak[..n];
    let s = &strong[..n];
    let ew = dot(w, w);
    let es = dot(s, s);
    if ew < 1e-12 || es < 1e-12 {
        return true;
    }
    let denom = (ew * es).sqrt();
    let zero_corr = (dot(w, s) / denom).abs();
    if zero_corr > 0.45 {
        return true;
    }
    if ew >= 0.30 * es {
        return false;
    }

    // FFT cross-correlation across lags -150ms .. +150ms.
    let max_lag = (RATE * 15 / 100).min(n / 2);
    let fft_len = (n + max_lag).next_power_of_two();
    let mut planner = RealFftPlanner::<f32>::new();
    let fwd = planner.plan_fft_forward(fft_len);
    let inv = planner.plan_fft_inverse(fft_len);
    let mut scratch = vec![
        realfft::num_complex::Complex32::default();
        fwd.get_scratch_len().max(inv.get_scratch_len())
    ];
    let mut buf_s = vec![0.0f32; fft_len];
    let mut buf_w = vec![0.0f32; fft_len];
    buf_s[..n].copy_from_slice(s);
    buf_w[..n].copy_from_slice(w);
    let mut spec_s = fwd.make_output_vec();
    let mut spec_w = fwd.make_output_vec();
    if fwd
        .process_with_scratch(&mut buf_s, &mut spec_s, &mut scratch)
        .is_ok()
        && fwd
            .process_with_scratch(&mut buf_w, &mut spec_w, &mut scratch)
            .is_ok()
    {
        for (cw, cs) in spec_w.iter_mut().zip(&spec_s) {
            *cw = *cw * cs.conj();
        }
        spec_w[0].im = 0.0;
        if let Some(last) = spec_w.last_mut() {
            last.im = 0.0;
        }
        let mut corr = vec![0.0f32; fft_len];
        if inv
            .process_with_scratch(&mut spec_w, &mut corr, &mut scratch)
            .is_ok()
        {
            let scale = 1.0 / (fft_len as f64 * denom);
            let mut peak = 0.0f64;
            for lag in 0..=max_lag {
                peak = peak.max((f64::from(corr[lag]) * scale).abs());
            }
            for lag in 1..=max_lag {
                peak = peak.max((f64::from(corr[fft_len - lag]) * scale).abs());
            }
            if peak > 0.25 {
                return true;
            }
        }
    }

    // Centered 10 ms RMS envelope lag correlation for phase-distorted echoes/bleed.
    if ew < 0.12 * es {
        let hop = RATE / 100; // 10 ms
        let env = |sig: &[f32]| -> Vec<f64> {
            let mut v: Vec<f64> = sig
                .chunks_exact(hop)
                .map(|f| (dot(f, f) / hop as f64).sqrt())
                .collect();
            let mean = v.iter().sum::<f64>() / v.len().max(1) as f64;
            for x in &mut v {
                *x -= mean;
            }
            v
        };
        let ew_env = env(w);
        let es_env = env(s);
        let len_e = ew_env.len();
        if len_e >= 40 {
            let nw: f64 = ew_env.iter().map(|v| v * v).sum();
            let ns: f64 = es_env.iter().map(|v| v * v).sum();
            if nw > 1e-12 && ns > 1e-12 {
                let d = (nw * ns).sqrt();
                let mut peak_e = 0.0f64;
                for lag in -15isize..=15 {
                    let mut sum = 0.0;
                    for t in 0..len_e {
                        let j = t as isize - lag;
                        if j >= 0 && (j as usize) < len_e {
                            sum += ew_env[t] * es_env[j as usize];
                        }
                    }
                    peak_e = peak_e.max(sum / d);
                }
                if peak_e > 0.72 {
                    return true;
                }
            }
        }
    }

    false
}

// Kaldi filterbank used by pyannote's WeSpeakerResNet34. Triangles are
// linear in mel, not Hz. Exclude Nyquist. Only store nonzero coefficients.
// Skips digital-silence / dead-gap frames before log-mel CMN so interior
// pauses do not bias cepstral normalization and distort speaker embeddings.
struct Filterbank {
    fft: Arc<dyn RealToComplex<f32>>,
    hamming: [f32; 400],
    filters: [Vec<(usize, f32)>; BANDS],
}

impl Filterbank {
    fn new() -> Self {
        let mel = |f: f32| (f / 700.).ln_1p();
        let step = (mel(8000.) - mel(20.)) / (BANDS + 1) as f32;
        let filters = std::array::from_fn(|i| {
            let center = mel(20.) + (i + 1) as f32 * step;
            (0..256)
                .filter_map(|j| {
                    let weight = 1. - (mel(j as f32 * RATE as f32 / 512.) - center).abs() / step;
                    (weight > 0.).then_some((j, weight))
                })
                .collect()
        });
        Self {
            fft: RealFftPlanner::new().plan_fft_forward(512),
            hamming: std::array::from_fn(|i| 0.54 - 0.46 * (TAU * i as f32 / 399.).cos()),
            filters,
        }
    }

    fn compute_spans(&self, spans: &[&[f32]]) -> Result<Vec<f32>> {
        let mut x = self.fft.make_input_vec();
        let mut y = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();
        let total_frames: usize = spans
            .iter()
            .filter(|s| s.len() >= 400)
            .map(|s| s.windows(400).step_by(160).len())
            .sum();
        ensure!(total_frames > 0, "empty voice features");

        // Measure per-frame energy to filter out silent gaps before CMN.
        let mut energies = Vec::with_capacity(total_frames);
        let mut sum_e = 0.0f64;
        for &clip in spans {
            if clip.len() < 400 {
                continue;
            }
            for frame in clip.windows(400).step_by(160) {
                let dc = frame.iter().sum::<f32>() / 400.0;
                let e = frame.iter().map(|&s| (s - dc) * (s - dc)).sum::<f32>() / 400.0;
                energies.push(e);
                sum_e += f64::from(e);
            }
        }
        let mean_e = (sum_e / energies.len().max(1) as f64) as f32;
        let floor = (mean_e * 0.005).max(1e-10);
        let active_frames = energies.iter().filter(|&&e| e > floor).count();
        let use_vad = active_frames >= 12;

        let kept_est = if use_vad { active_frames } else { total_frames };
        let mut values = Vec::with_capacity(kept_est * BANDS);
        let mut sum = [0.; BANDS];
        let mut kept = 0usize;
        let mut idx = 0usize;
        for &clip in spans {
            if clip.len() < 400 {
                continue;
            }
            for frame in clip.windows(400).step_by(160) {
                let e = energies[idx];
                idx += 1;
                if use_vad && e <= floor {
                    continue;
                }
                let dc = frame.iter().sum::<f32>() / 400.;
                let mut previous = frame[0] - dc;
                for (j, &sample) in frame.iter().enumerate() {
                    let current = sample - dc;
                    x[j] = (current - 0.97 * previous) * self.hamming[j] * 32768.;
                    previous = current;
                }
                x[400..].fill(0.);
                self.fft
                    .process_with_scratch(&mut x, &mut y, &mut scratch)?;
                for (i, filter) in self.filters.iter().enumerate() {
                    let power = filter
                        .iter()
                        .map(|&(j, w)| y[j].norm_sqr() * w)
                        .sum::<f32>();
                    let log = power.max(f32::EPSILON).ln();
                    sum[i] += log;
                    values.push(log);
                }
                kept += 1;
            }
        }
        ensure!(kept > 0, "empty voice features");
        for (j, value) in values.iter_mut().enumerate() {
            *value -= sum[j % BANDS] / kept as f32;
        }
        Ok(values)
    }
}

pub(crate) fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot_v = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(u, v)| u * v).sum::<f32>();
    dot_v(a, b) / (dot_v(a, a) * dot_v(b, b)).sqrt().max(1e-12)
}

fn normalize(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.iter().map(|x| x / norm).collect()
}

pub(crate) struct Encoder {
    model: Session,
    filters: Filterbank,
}

impl Encoder {
    pub fn new(env: &Environment, models: &Path) -> Result<Self> {
        let emb_path = resolve_model(models, "embedding_int8.onnx", "embedding.onnx");
        Ok(Self {
            model: session(env, &emb_path).context("loading WeSpeaker")?,
            filters: Filterbank::new(),
        })
    }

    pub fn voice_raw(&mut self, clip: &[f32]) -> Result<Vec<f32>> {
        let x = self.filters.compute_spans(&[clip])?;
        let outputs = self.model.run(ort::inputs![
            "fbank" => TensorRef::from_array_view(([1, x.len() / BANDS, BANDS], &x[..]))?
        ])?;
        let embedding = outputs[0].try_extract_tensor::<f32>()?.1;
        let norm = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        ensure!(
            embedding.len() == 256 && norm.is_finite() && norm > 1e-8,
            "unexpected speaker embedding"
        );
        Ok(embedding.to_vec())
    }

    pub fn voice(&mut self, clip: &[f32]) -> Result<Vec<f32>> {
        self.voice_spans(&[clip])
    }

    pub fn voice_spans(&mut self, spans: &[&[f32]]) -> Result<Vec<f32>> {
        let x = self.filters.compute_spans(spans)?;
        let outputs = self.model.run(ort::inputs![
            "fbank" => TensorRef::from_array_view(([1, x.len() / BANDS, BANDS], &x[..]))?
        ])?;
        let embedding = outputs[0].try_extract_tensor::<f32>()?.1;
        let norm = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        ensure!(
            embedding.len() == 256 && norm.is_finite() && norm > 1e-8,
            "unexpected speaker embedding"
        );
        Ok(embedding.iter().map(|x| x / norm).collect())
    }
}

// Verify internal speaker consistency of a turn before admitting it to the
// clustering pool. If a turn longer than 1.8 s contains a speaker switch
// (e.g. rapid turn-taking merged by segmentation or mid-window owner swap),
// split at the quietest interior point and recursively verify each half.
// A clear silence pause (>= 80 ms) allows splitting at a slightly higher
// dissimilarity than continuous speech, catching similar-voiced rapid turns
// without shattering continuous single-speaker solo turns.
#[allow(clippy::too_many_arguments)]
fn push_verified_fragments(
    clip: &[f32],
    global_start: usize,
    purity: f32,
    is_raw_solo: bool,
    level: u8,
    group_id: Option<usize>,
    stream_id: u8,
    min_mean_power: f64,
    encoder: &mut Encoder,
    out: &mut Vec<Fragment>,
) -> bool {
    if clip.len() < MIN_TURN_SAMPLES {
        return false;
    }
    let mean_p = dot(clip, clip) / clip.len() as f64;
    if mean_p < min_mean_power {
        return false;
    }
    let split_thresh = RATE * 18 / 10; // 1.8 s
    let min_half = RATE * 85 / 100; // 0.85 s
    if clip.len() > split_thresh && clip.len() >= 2 * min_half {
        let lo = min_half;
        let hi = clip.len() - min_half;
        if lo <= hi {
            // Find the quietest 110 ms window in [lo..hi] to locate real turn pauses.
            let win = RATE * 11 / 100; // 110 ms
            let mut mid = clip.len() / 2;
            let mut min_e = f64::INFINITY;
            for pos in (lo..=hi).step_by(RATE / 100) {
                let a = pos.saturating_sub(win / 2);
                let b = (pos + win / 2).min(clip.len());
                let e = dot(&clip[a..b], &clip[a..b]) / (b - a).max(1) as f64;
                if e < min_e {
                    min_e = e;
                    mid = pos;
                }
            }
            let has_pause = min_e < 0.002 * mean_p; // < -27 dB silence valley for 110 ms
            let thresh = if has_pause { 0.35 } else { 0.22 };
            let left = &clip[..mid];
            let right = &clip[mid..];
            if let (Ok(el), Ok(er)) = (encoder.voice(left), encoder.voice(right))
                && cosine(&el, &er) < thresh
            {
                push_verified_fragments(
                    left,
                    global_start,
                    purity,
                    is_raw_solo,
                    level,
                    group_id,
                    stream_id,
                    min_mean_power,
                    encoder,
                    out,
                );
                push_verified_fragments(
                    right,
                    global_start + mid,
                    purity,
                    is_raw_solo,
                    level,
                    group_id,
                    stream_id,
                    min_mean_power,
                    encoder,
                    out,
                );
                return true;
            }
        }
    }
    if let Ok(emb) = encoder.voice(clip) {
        out.push(Fragment {
            range: global_start..(global_start + clip.len()),
            audio: clip.to_vec(),
            emb,
            duration_s: clip.len() as f32 / RATE as f32,
            purity,
            is_raw_solo,
            level,
            group_id,
            stream_id,
        });
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn emit_stream_fragments(
    stream: &[f32],
    dominant: Option<&[f32]>,
    timeline: &MixTimeline,
    offset: usize,
    ana: &StreamAnalysis,
    encoder: &mut Encoder,
    base_purity: f32,
    level: u8,
    group_id: Option<usize>,
    stream_id: u8,
    min_mean_power: f64,
    out: &mut Vec<Fragment>,
) -> Result<()> {
    // Guard against room noise / diffuse reverb / background music sitting in a
    // weak secondary stream (`dominant` is >= 8 dB louder) during SOLO speech:
    // accept a weak secondary fragment only if the mix timeline confirms overlap
    // during that span OR the dominant stream is quiet during that span.
    let span_is_plausible = |ls: usize, le: usize| -> bool {
        let Some(dom) = dominant else {
            return true;
        };
        let e_self = dot(&stream[ls..le], &stream[ls..le]);
        let e_dom = dot(&dom[ls..le], &dom[ls..le]);
        if e_self >= 0.15 * e_dom {
            return true;
        }
        // Weak relative to dominant during this exact span: require mix overlap confirmation.
        timeline.max_ovl_in(&(offset + ls..offset + le)) >= 0.12
    };

    let before = out.len();
    for turn in &ana.turns {
        let local_start = turn.range.start.saturating_sub(offset);
        let local_end = turn.range.end.saturating_sub(offset).min(stream.len());
        if local_end < local_start + MIN_TURN_SAMPLES {
            continue;
        }
        if !span_is_plausible(local_start, local_end) {
            continue;
        }
        let clip = &stream[local_start..local_end];
        push_verified_fragments(
            clip,
            offset + local_start,
            (base_purity * turn.density).clamp(0.3, 1.0),
            false,
            level,
            group_id,
            stream_id,
            min_mean_power,
            encoder,
            out,
        );
    }
    let emitted = out.len() > before;
    if !emitted && ana.ovl_ratio < 0.14 && ana.active_slots <= 1 && !ana.slot_spans.is_empty() {
        let total_samples: usize = ana.slot_spans.iter().map(|r| r.len()).sum();
        if total_samples >= MIN_TURN_SAMPLES {
            let first = ana.slot_spans.first().unwrap().start;
            let last = ana.slot_spans.last().unwrap().end;
            if span_is_plausible(first, last) {
                let slices: Vec<&[f32]> = ana.slot_spans.iter().map(|r| &stream[r.clone()]).collect();
                if let Ok(emb) = encoder.voice_spans(&slices) {
                    let concat: Vec<f32> = slices.iter().flat_map(|s| s.iter().copied()).collect();
                    out.push(Fragment {
                        range: (offset + first)..(offset + last),
                        audio: concat,
                        emb,
                        duration_s: total_samples as f32 / RATE as f32,
                        purity: (base_purity * 0.85).clamp(0.3, 1.0),
                        is_raw_solo: false,
                        level,
                        group_id,
                        stream_id,
                    });
                }
            }
        }
    }
    Ok(())
}

fn stream_quick_embedding(
    stream: &[f32],
    offset: usize,
    ana: &StreamAnalysis,
    encoder: &mut Encoder,
) -> Option<Vec<f32>> {
    if let Some(best_turn) = ana.turns.iter().max_by(|a, b| a.quality.total_cmp(&b.quality)) {
        let start = best_turn.range.start.saturating_sub(offset);
        let end = best_turn.range.end.saturating_sub(offset).min(stream.len());
        if end >= start + MIN_TURN_SAMPLES {
            return encoder.voice(&stream[start..end]).ok();
        }
    }
    let total: usize = ana.slot_spans.iter().map(|r| r.len()).sum();
    if total >= MIN_TURN_SAMPLES {
        let slices: Vec<&[f32]> = ana.slot_spans.iter().map(|r| &stream[r.clone()]).collect();
        return encoder.voice_spans(&slices).ok();
    }
    None
}

fn union_duration_s(ranges: &[Range<usize>]) -> f32 {
    if ranges.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<(usize, usize)> = ranges.iter().map(|r| (r.start, r.end)).collect();
    sorted.sort_unstable();
    let mut total = 0usize;
    let (mut cur_s, mut cur_e) = sorted[0];
    for (s, e) in sorted.into_iter().skip(1) {
        if s <= cur_e {
            cur_e = cur_e.max(e);
        } else {
            total += cur_e - cur_s;
            cur_s = s;
            cur_e = e;
        }
    }
    total += cur_e - cur_s;
    total as f32 / RATE as f32
}

fn independent_span_count(ranges: &[Range<usize>]) -> usize {
    let mut sorted: Vec<Range<usize>> = ranges.to_vec();
    sorted.sort_by_key(|r| r.start);
    let mut kept: Vec<Range<usize>> = Vec::new();
    for r in sorted {
        let overlaps = kept.iter().any(|k| {
            let shared = r.end.min(k.end).saturating_sub(r.start.max(k.start));
            shared * 2 >= r.len().min(k.len())
        });
        if !overlaps {
            kept.push(r);
        }
    }
    kept.len()
}

// Total unique seconds where cluster A and cluster B co-occur simultaneously
// on DIFFERENT separated streams of the same separation group (cannot-link).
fn simultaneous_overlap_s(a: &[usize], b: &[usize], frags: &[Fragment]) -> f32 {
    let mut spans = Vec::new();
    for &i in a {
        let fi = &frags[i];
        let Some(gi) = fi.group_id else {
            continue;
        };
        for &j in b {
            let fj = &frags[j];
            if fj.group_id == Some(gi) && fi.stream_id != fj.stream_id {
                let s = fi.range.start.max(fj.range.start);
                let e = fi.range.end.min(fj.range.end);
                if e > s + RATE / 4 {
                    spans.push(s..e);
                }
            }
        }
    }
    union_duration_s(&spans)
}

fn cluster_centroid(indices: &[usize], frags: &[Fragment], weights: &[f32]) -> Vec<f32> {
    let dim = frags[0].emb.len();
    let mut acc = vec![0.0f32; dim];
    for &i in indices {
        let w = weights[i];
        for (a, &v) in acc.iter_mut().zip(&frags[i].emb) {
            *a += w * v;
        }
    }
    normalize(&acc)
}

fn cluster_fragments(frags: &[Fragment]) -> Vec<Vec<usize>> {
    let m = frags.len();
    if m == 0 {
        return Vec::new();
    }
    let weights: Vec<f32> = frags
        .iter()
        .map(|f| {
            let raw_bonus = if f.is_raw_solo { 1.25 } else { 1.0 };
            f.duration_s.min(3.5) * f.purity * raw_bonus
        })
        .collect();
    let mut sim = vec![vec![0.0f32; m]; m];
    for i in 0..m {
        sim[i][i] = 1.0;
        for j in (i + 1)..m {
            let c = cosine(&frags[i].emb, &frags[j].emb);
            sim[i][j] = c;
            sim[j][i] = c;
        }
    }

    let avg_link = |ca: &[usize], cb: &[usize]| -> f32 {
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        for &i in ca {
            for &j in cb {
                let w = weights[i] * weights[j];
                num += w * sim[i][j];
                den += w;
            }
        }
        if den > 0.0 { num / den } else { -1.0 }
    };

    // Weighted average-linkage Agglomerative Hierarchical Clustering with
    // simultaneous-speech cannot-link awareness: two clusters talking at the
    // same instant on separate streams require a much higher similarity to merge.
    let mut clusters: Vec<Vec<usize>> = (0..m).map(|i| vec![i]).collect();
    loop {
        if clusters.len() <= 1 {
            break;
        }
        let mut best_pair = None;
        let mut best_margin = 0.0f32;
        for a in 0..clusters.len() {
            for b in (a + 1)..clusters.len() {
                let avg = avg_link(&clusters[a], &clusters[b]);
                let co_s = simultaneous_overlap_s(&clusters[a], &clusters[b], frags);
                let thresh = if co_s >= 0.50 {
                    AHC_SIMULTANEOUS_MERGE
                } else {
                    AHC_DISJOINT_MERGE
                };
                let margin = avg - thresh;
                if margin >= 0.0 && (best_pair.is_none() || margin > best_margin) {
                    best_margin = margin;
                    best_pair = Some((a, b));
                }
            }
        }
        let Some((a, b)) = best_pair else {
            break;
        };
        let merged = clusters.remove(b);
        clusters[a].extend(merged);
    }

    // Secondary centroid merge respecting simultaneous-speech cannot-link:
    // - Simultaneous clusters (co_s >= 0.50 s) only merge on overwhelming agreement (>= 0.58).
    // - Temporally disjoint clusters (e.g. clean solo vs -12 dB separated overlap, or a
    //   1-second solo tail) merge cleanly at >= 0.36 (or >= 0.32 when one side is <= 1.8 s).
    loop {
        if clusters.len() <= 1 {
            break;
        }
        let centroids: Vec<Vec<f32>> = clusters
            .iter()
            .map(|c| cluster_centroid(c, frags, &weights))
            .collect();
        let durs: Vec<f32> = clusters
            .iter()
            .map(|c| {
                let rs: Vec<Range<usize>> = c.iter().map(|&i| frags[i].range.clone()).collect();
                union_duration_s(&rs)
            })
            .collect();
        let spans: Vec<usize> = clusters
            .iter()
            .map(|c| {
                let rs: Vec<Range<usize>> = c.iter().map(|&i| frags[i].range.clone()).collect();
                independent_span_count(&rs)
            })
            .collect();
        let has_raw: Vec<bool> = clusters
            .iter()
            .map(|c| c.iter().any(|&i| frags[i].is_raw_solo))
            .collect();
        let mut best_pair = None;
        let mut best_c = f32::NEG_INFINITY;
        for a in 0..clusters.len() {
            for b in (a + 1)..clusters.len() {
                let c = cosine(&centroids[a], &centroids[b]);
                let avg = avg_link(&clusters[a], &clusters[b]);
                let co_s = simultaneous_overlap_s(&clusters[a], &clusters[b], frags);
                let ok = if co_s >= 0.50 {
                    c >= 0.58 && avg >= 0.45
                } else {
                    let single_span =
                        (spans[a] <= 1 && !has_raw[a]) || (spans[b] <= 1 && !has_raw[b]);
                    let small = durs[a].min(durs[b]) <= 1.80 || single_span;
                    (c >= 0.36 && avg >= 0.22) || (small && c >= 0.32 && avg >= 0.20)
                };
                if ok && c > best_c {
                    best_c = c;
                    best_pair = Some((a, b));
                }
            }
        }
        let Some((a, b)) = best_pair else {
            break;
        };
        let merged = clusters.remove(b);
        clusters[a].extend(merged);
    }

    clusters
}

#[allow(clippy::too_many_arguments)]
fn mine_cached_window(
    w: &CachedWindow,
    audio: &[f32],
    timeline: &MixTimeline,
    chunk_slots: &[(Range<usize>, usize)],
    frag_power_floor: f64,
    detector: &mut Session,
    encoder: &mut Encoder,
    moss: &mut Session,
    next_group: &mut usize,
    frags: &mut Vec<Fragment>,
) -> Result<()> {
    let rec_gain = timeline.rec_gain;
    let range = &w.range;
    let x_w = &audio[range.clone()];
    let ex = dot(x_w, x_w);
    if ex < frag_power_floor * x_w.len().max(1) as f64 {
        return Ok(());
    }
    let e0 = dot(&w.pair[0], &w.pair[0]);
    let e1 = dot(&w.pair[1], &w.pair[1]);
    let (sa, sb, ea, eb) = if e0 >= e1 {
        (&w.pair[0], &w.pair[1], e0, e1)
    } else {
        (&w.pair[1], &w.pair[0], e1, e0)
    };

    let ana_a = if ea > 0.015 * ex {
        Some(analyze_stream(detector, sa, range.start, rec_gain)?)
    } else {
        None
    };
    let sb_valid = eb > 0.015 * ex && !is_echo_or_bleed(sb, sa);
    let ana_b = if sb_valid {
        Some(analyze_stream(detector, sb, range.start, rec_gain)?)
    } else {
        None
    };

    let leftover: Vec<f32> = x_w
        .iter()
        .zip(sa)
        .zip(sb)
        .map(|((&v, &a), &b)| v - a - b)
        .collect();
    let e_left = dot(&leftover, &leftover);
    let leftover_has_speech = if e_left > 0.012 * ex
        && !is_echo_or_bleed(&leftover, sa)
        && !is_echo_or_bleed(&leftover, sb)
    {
        analyze_stream(detector, &leftover, range.start, rec_gain)?.speech_dur_s >= 0.45
    } else {
        false
    };

    let raw_3_slots = chunk_slots
        .iter()
        .any(|(cr, slots)| *slots >= 3 && range.end.min(cr.end) > range.start.max(cr.start));
    let a_ovl = ana_a
        .as_ref()
        .is_some_and(|a| a.ovl_dur_s >= 0.20 || a.ovl_ratio >= 0.10 || a.active_slots >= 2);
    let b_ovl = ana_b
        .as_ref()
        .is_some_and(|b| b.ovl_dur_s >= 0.20 || b.ovl_ratio >= 0.10 || b.active_slots >= 2);

    // Probe Level-2 whenever a 3rd simultaneous speaker could be present:
    // overlap inside either stream, speech in leftover, or 3 active pyannote slots
    // alongside two active streams (never on bare non-speech room noise).
    let need_level2 = ea > 0.02 * ex
        && (a_ovl || b_ovl || leftover_has_speech || (eb > 0.02 * ex && raw_3_slots));

    let mut handled_level2 = false;
    if need_level2 {
        let a_clean_score = ana_a
            .as_ref()
            .map_or(-1.0, |a| a.solo_dur_s * (1.0 - a.ovl_ratio));
        let b_clean_score = ana_b
            .as_ref()
            .map_or(-1.0, |b| b.solo_dur_s * (1.0 - b.ovl_ratio));
        let (s_clean, ana_clean) = if a_clean_score >= b_clean_score {
            (sa, ana_a.as_ref())
        } else {
            (sb, ana_b.as_ref())
        };

        let rest: Vec<f32> = x_w.iter().zip(s_clean).map(|(&v, &c)| v - c).collect();
        let e_rest = dot(&rest, &rest);
        if e_rest > 0.015 * ex {
            let [z0, z1] = unmix::pair(moss, &rest)?;
            let ez0 = dot(&z0, &z0);
            let ez1 = dot(&z1, &z1);
            let (za, zb, eza, ezb) = if ez0 >= ez1 {
                (&z0, &z1, ez0, ez1)
            } else {
                (&z1, &z0, ez1, ez0)
            };
            if ezb > 0.012 * e_rest
                && !is_echo_or_bleed(zb, za)
                && !is_echo_or_bleed(zb, s_clean)
                && !is_echo_or_bleed(za, s_clean)
            {
                let ana_za = analyze_stream(detector, za, range.start, rec_gain)?;
                let ana_zb = analyze_stream(detector, zb, range.start, rec_gain)?;
                if ana_za.solo_dur_s >= 0.45 && ana_zb.solo_dur_s >= 0.45 {
                    if let (Some(e_za), Some(e_zb)) = (
                        stream_quick_embedding(za, range.start, &ana_za, encoder),
                        stream_quick_embedding(zb, range.start, &ana_zb, encoder),
                    ) && cosine(&e_za, &e_zb) < 0.52
                    {
                        let g2 = *next_group;
                        *next_group += 1;
                        emit_stream_fragments(
                            za,
                            Some(s_clean),
                            timeline,
                            range.start,
                            &ana_za,
                            encoder,
                            0.84,
                            2,
                            Some(g2),
                            1,
                            frag_power_floor,
                            frags,
                        )?;
                        emit_stream_fragments(
                            zb,
                            Some(za),
                            timeline,
                            range.start,
                            &ana_zb,
                            encoder,
                            0.82,
                            2,
                            Some(g2),
                            2,
                            frag_power_floor,
                            frags,
                        )?;

                        if let Some(ac) = ana_clean {
                            if ac.ovl_ratio < 0.14 && eza > 0.0 {
                                emit_stream_fragments(
                                    s_clean,
                                    None,
                                    timeline,
                                    range.start,
                                    ac,
                                    encoder,
                                    0.90,
                                    1,
                                    Some(g2),
                                    0,
                                    frag_power_floor,
                                    frags,
                                )?;
                            } else {
                                let rem_c: Vec<f32> =
                                    x_w.iter().zip(za).map(|(&v, &u)| v - u).collect();
                                let [rc0, rc1] = unmix::pair(moss, &rem_c)?;
                                let g3 = *next_group;
                                *next_group += 1;
                                for (si, rc) in [&rc0, &rc1].into_iter().enumerate() {
                                    if dot(rc, rc) > 0.015 * ex && !is_echo_or_bleed(rc, za) {
                                        let ana_rc =
                                            analyze_stream(detector, rc, range.start, rec_gain)?;
                                        if ana_rc.ovl_ratio < 0.20 {
                                            emit_stream_fragments(
                                                rc,
                                                Some(za),
                                                timeline,
                                                range.start,
                                                &ana_rc,
                                                encoder,
                                                0.84,
                                                2,
                                                Some(g3),
                                                si as u8,
                                                frag_power_floor,
                                                frags,
                                            )?;
                                        }
                                    }
                                }
                            }
                        }
                        handled_level2 = true;
                    }
                }
            }
        }
    }

    if !handled_level2 {
        let g1 = *next_group;
        *next_group += 1;
        if let Some(aa) = &ana_a
            && aa.ovl_ratio < 0.25
        {
            emit_stream_fragments(
                sa,
                None,
                timeline,
                range.start,
                aa,
                encoder,
                0.92,
                1,
                Some(g1),
                0,
                frag_power_floor,
                frags,
            )?;
        }
        if let Some(ab) = &ana_b
            && ab.ovl_ratio < 0.25
        {
            emit_stream_fragments(
                sb,
                Some(sa),
                timeline,
                range.start,
                ab,
                encoder,
                0.90,
                1,
                Some(g1),
                1,
                frag_power_floor,
                frags,
            )?;
        }
    }
    Ok(())
}

fn covered_by_existing(range: &Range<usize>, frags: &[Fragment]) -> bool {
    frags.iter().any(|f| {
        let shared = range
            .end
            .min(f.range.end)
            .saturating_sub(range.start.max(f.range.start));
        shared * 2 >= range.len().min(f.range.len())
    })
}

pub(crate) fn discover(env: &Environment, models: &Path, audio: &[f32]) -> Result<Discovered> {
    let seg_path = resolve_model(models, "segmentation_int8.onnx", "segmentation.onnx");
    let mut detector = session(env, &seg_path).context("loading segmentation")?;
    let timeline = MixTimeline::analyze(&mut detector, audio)?;
    let encoder = Encoder::new(env, models)?;
    discover_with_sessions(env, models, audio, detector, encoder, timeline)
}

pub(crate) fn discover_with_sessions(
    env: &Environment,
    models: &Path,
    audio: &[f32],
    mut detector: Session,
    mut encoder: Encoder,
    timeline: MixTimeline,
) -> Result<Discovered> {
    let debug = std::env::var_os("STUDIO_DEBUG").is_some();
    let rec_p90_power = f64::from(timeline.rec_p90_rms).powi(2);
    let turn_power_floor = (rec_p90_power * 1e-4).clamp(1e-10, 1e-7);
    let frag_power_floor = (rec_p90_power * 1e-5).clamp(1e-11, 1e-8);

    let (raw_turns, chunk_slots) =
        raw_candidates_from_timeline(&timeline, audio, turn_power_floor);

    let mut moss: Option<Session> = None;

    // Classify every 4s separation window using the dense MixTimeline so Pass-1
    // MossFormer2 runs ONLY on Overlap windows (plus scarce-solo fallback).
    let wins = unmix::windows(audio.len());
    let win_classes: Vec<(WindowKind, usize)> = wins
        .iter()
        .map(|range| timeline.classify_window(range, &audio[range.clone()]))
        .collect();

    let total_speech_s = timeline
        .p_speech
        .iter()
        .filter(|&&p| p >= 0.45)
        .count() as f32
        * GRID_FRAME as f32
        / RATE as f32;
    let total_solo_s = timeline
        .p_solo
        .iter()
        .filter(|&&p| p >= 0.45)
        .count() as f32
        * GRID_FRAME as f32
        / RATE as f32;
    let raw_turn_ranges: Vec<Range<usize>> = raw_turns.iter().map(|t| t.range.clone()).collect();
    let raw_solo_s = union_duration_s(&raw_turn_ranges);
    let overlap_win_count = win_classes
        .iter()
        .filter(|(k, _)| matches!(k, WindowKind::Overlap))
        .count();
    let scarce_solo = total_speech_s >= 1.0
        && (raw_turns.is_empty()
            || raw_solo_s < 0.35 * total_speech_s
            || total_solo_s < 0.35 * total_speech_s);

    let mut cache: Vec<CachedWindow> = Vec::new();
    let mut sep_needed = vec![false; wins.len()];
    for (i, (range, (kind, _))) in wins.iter().zip(&win_classes).enumerate() {
        let run_pass1 = match kind {
            WindowKind::Silent => false,
            WindowKind::Overlap => true,
            WindowKind::CleanSolo | WindowKind::CleanTurnSwitch(_) => {
                (scarce_solo && timeline.max_ovl_in(range) >= 0.04)
                    || (raw_turns.is_empty()
                        && overlap_win_count == 0
                        && timeline.speech_fraction_in(range) >= 0.15)
            }
        };
        if run_pass1 {
            sep_needed[i] = true;
            if moss.is_none() {
                moss = Some(unmix::separator(env, models).context("opening MossFormer2 SS")?);
            }
            let separated = unmix::pair(moss.as_mut().unwrap(), &audio[range.clone()])?;
            cache.push(CachedWindow {
                range: range.clone(),
                pair: separated,
            });
        }
    }

    if debug {
        eprintln!(
            "[debug] timeline: len={} p90_rms={:.5} rec_gain={:.2} speech={:.1}s solo={:.1}s raw_solo={:.1}s pass1={}/{}",
            timeline.len,
            timeline.rec_p90_rms,
            timeline.rec_gain,
            total_speech_s,
            total_solo_s,
            raw_solo_s,
            cache.len(),
            wins.len(),
        );
    }

    let mut frags: Vec<Fragment> = Vec::new();
    let mut next_group = 0usize;

    // Source 1: Verify raw pyannote solo turns against any cached Pass-1 MossFormer2
    // windows. Reject false-solo detections that actually contain overlapping speech.
    // If a raw turn inside an uncached CleanSolo/CleanTurnSwitch window triggers an
    // internal speaker-consistency split, pyannote missed a switch or overlap inside
    // that window — escalate that window to Pass-1 MossFormer2 and re-verify!
    let check_contaminated = |a: &Range<usize>, cache: &[CachedWindow]| -> bool {
        let best_win = cache
            .iter()
            .filter(|w| a.end.min(w.range.end) > a.start.max(w.range.start) + RATE / 4)
            .max_by_key(|w| a.end.min(w.range.end).saturating_sub(a.start.max(w.range.start)));
        if let Some(w) = best_win {
            let ov_s = a.start.max(w.range.start);
            let ov_e = a.end.min(w.range.end);
            let ls = ov_s - w.range.start;
            let le = ov_e - w.range.start;
            let s0 = &w.pair[0][ls..le];
            let s1 = &w.pair[1][ls..le];
            let e0 = dot(s0, s0);
            let e1 = dot(s1, s1);
            let (major, minor, e_maj, e_min) = if e0 >= e1 {
                (s0, s1, e0, e1)
            } else {
                (s1, s0, e1, e0)
            };
            let minor_ratio = e_min / (e_maj + e_min + 1e-12);
            if minor_ratio > 0.06 && !is_echo_or_bleed(minor, major) {
                return true;
            }
        }
        false
    };

    for turn in &raw_turns {
        let a = &turn.range;
        if check_contaminated(a, &cache) {
            continue;
        }
        let before_len = frags.len();
        let clip = &audio[a.clone()];
        let was_split = push_verified_fragments(
            clip,
            a.start,
            turn.density.clamp(0.5, 1.0),
            true,
            0,
            None,
            0,
            frag_power_floor,
            &mut encoder,
            &mut frags,
        );
        if was_split {
            // Check if the best-covering window was uncached; if so, escalate it!
            if let Some((wi, range)) = wins
                .iter()
                .enumerate()
                .filter(|(_, r)| a.end.min(r.end) > a.start.max(r.start) + RATE / 4)
                .max_by_key(|(_, r)| a.end.min(r.end).saturating_sub(a.start.max(r.start)))
                && !sep_needed[wi]
            {
                sep_needed[wi] = true;
                if moss.is_none() {
                    moss = Some(unmix::separator(env, models).context("opening MossFormer2 SS")?);
                }
                let separated = unmix::pair(moss.as_mut().unwrap(), &audio[range.clone()])?;
                cache.push(CachedWindow {
                    range: range.clone(),
                    pair: separated,
                });
                if check_contaminated(a, &cache) {
                    frags.truncate(before_len);
                }
            }
        }
    }

    // Source 1b: Harvest clean non-overlapping segments from CleanTurnSwitch and
    // uncovered CleanSolo windows (e.g. speakers with short choppy bursts) without
    // spending MossFormer2 calls.
    for (range, (kind, _)) in wins.iter().zip(&win_classes) {
        match kind {
            WindowKind::CleanTurnSwitch(segs) => {
                for seg in segs {
                    let gs = range.start + seg.start;
                    let ge = (range.start + seg.end).min(audio.len());
                    if ge >= gs + MIN_TURN_SAMPLES && !covered_by_existing(&(gs..ge), &frags) {
                        push_verified_fragments(
                            &audio[gs..ge],
                            gs,
                            0.84,
                            true,
                            0,
                            None,
                            0,
                            frag_power_floor,
                            &mut encoder,
                            &mut frags,
                        );
                    }
                }
            }
            WindowKind::CleanSolo => {
                if timeline.speech_fraction_in(range) >= 0.15
                    && !covered_by_existing(range, &frags)
                {
                    let gr = timeline.grid_range(range);
                    let mut spans: Vec<Range<usize>> = Vec::new();
                    for g in gr {
                        if timeline.p_speech[g] >= 0.45 && timeline.p_ovl[g] < 0.12 {
                            let s = (g * GRID_FRAME).max(range.start);
                            let e = ((g + 1) * GRID_FRAME).min(range.end);
                            if let Some(last) = spans.last_mut()
                                && s <= last.end + GRID_FRAME * 2
                            {
                                last.end = last.end.max(e);
                            } else {
                                spans.push(s..e);
                            }
                        }
                    }
                    let total_samples: usize = spans.iter().map(|r| r.len()).sum();
                    if total_samples >= MIN_TURN_SAMPLES {
                        let slices: Vec<&[f32]> =
                            spans.iter().map(|r| &audio[r.clone()]).collect();
                        let concat: Vec<f32> =
                            slices.iter().flat_map(|s| s.iter().copied()).collect();
                        let mean_p = dot(&concat, &concat) / concat.len().max(1) as f64;
                        if mean_p > turn_power_floor
                            && let Ok(emb) = encoder.voice_spans(&slices)
                        {
                            let first = spans.first().unwrap().start;
                            let last = spans.last().unwrap().end;
                            frags.push(Fragment {
                                range: first..last,
                                audio: concat,
                                emb,
                                duration_s: total_samples as f32 / RATE as f32,
                                purity: 0.80,
                                is_raw_solo: true,
                                level: 0,
                                group_id: None,
                                stream_id: 0,
                            });
                        }
                    }
                }
            }
            WindowKind::Silent | WindowKind::Overlap => {}
        }
    }

    // Source 2: Mine clean fragments from Level-1 and (when needed) Level-2
    // MossFormer2 separated streams on cached Overlap windows.
    if let Some(moss_sess) = moss.as_mut() {
        for w in &cache {
            mine_cached_window(
                w,
                audio,
                &timeline,
                &chunk_slots,
                frag_power_floor,
                &mut detector,
                &mut encoder,
                moss_sess,
                &mut next_group,
                &mut frags,
            )?;
        }
    }

    // Blind fallback: if overlap-gated discovery found zero fragments despite
    // non-silent audio, run Pass-1 MossFormer2 on remaining non-silent windows.
    if frags.is_empty() {
        for (i, (range, (kind, _))) in wins.iter().zip(&win_classes).enumerate() {
            if sep_needed[i] || matches!(kind, WindowKind::Silent) {
                continue;
            }
            if moss.is_none() {
                moss = Some(unmix::separator(env, models).context("opening MossFormer2 SS")?);
            }
            let separated = unmix::pair(moss.as_mut().unwrap(), &audio[range.clone()])?;
            let w = CachedWindow {
                range: range.clone(),
                pair: separated,
            };
            mine_cached_window(
                &w,
                audio,
                &timeline,
                &chunk_slots,
                frag_power_floor,
                &mut detector,
                &mut encoder,
                moss.as_mut().unwrap(),
                &mut next_group,
                &mut frags,
            )?;
            cache.push(w);
        }
    }

    ensure!(
        !frags.is_empty(),
        "no reliable solo turns found. Provide a clean reference WAV for each speaker"
    );

    if debug {
        eprintln!("[debug] total fragments: {}", frags.len());
        for (i, f) in frags.iter().enumerate() {
            eprintln!(
                "  frag[{i:02}]: {:.2}..{:.2} s (dur={:.2}, lvl={}, raw={}, grp={:?}/s{}, pur={:.2})",
                f.range.start as f32 / RATE as f32,
                f.range.end as f32 / RATE as f32,
                f.duration_s,
                f.level,
                f.is_raw_solo,
                f.group_id,
                f.stream_id,
                f.purity,
            );
        }
    }

    let weights: Vec<f32> = frags
        .iter()
        .map(|f| {
            let raw_bonus = if f.is_raw_solo { 1.25 } else { 1.0 };
            f.duration_s.min(3.5) * f.purity * raw_bonus
        })
        .collect();
    let raw_clusters = cluster_fragments(&frags);

    struct ClusterInfo {
        indices: Vec<usize>,
        centroid: Vec<f32>,
        union_dur_s: f32,
        independent_spans: usize,
        has_raw_solo: bool,
        has_level0_or_1: bool,
        max_purity: f32,
        first: usize,
    }

    let mut infos: Vec<ClusterInfo> = raw_clusters
        .into_iter()
        .map(|indices| {
            let centroid = cluster_centroid(&indices, &frags, &weights);
            let ranges: Vec<Range<usize>> =
                indices.iter().map(|&i| frags[i].range.clone()).collect();
            let union_dur_s = union_duration_s(&ranges);
            let independent_spans = independent_span_count(&ranges);
            let has_raw_solo = indices.iter().any(|&i| frags[i].is_raw_solo);
            let has_level0_or_1 = indices.iter().any(|&i| frags[i].level <= 1);
            let max_purity = indices
                .iter()
                .map(|&i| frags[i].purity)
                .fold(0.0f32, f32::max);
            let first = indices
                .iter()
                .map(|&i| frags[i].range.start)
                .min()
                .unwrap_or(0);
            ClusterInfo {
                indices,
                centroid,
                union_dur_s,
                independent_spans,
                has_raw_solo,
                has_level0_or_1,
                max_purity,
                first,
            }
        })
        .collect();

    infos.sort_by(|a, b| b.union_dur_s.total_cmp(&a.union_dur_s));
    let strongest_dur = infos.first().map_or(0.0f32, |c| c.union_dur_s);

    if debug {
        eprintln!("[debug] raw clusters before pruning: {}", infos.len());
        for (ci, c) in infos.iter().enumerate() {
            let sims: Vec<String> = infos[..ci]
                .iter()
                .map(|o| {
                    format!(
                        "{:.2}(co={:.1}s)",
                        cosine(&c.centroid, &o.centroid),
                        simultaneous_overlap_s(&c.indices, &o.indices, &frags)
                    )
                })
                .collect();
            eprintln!(
                "  cluster[{ci}]: dur={:.2}s frags={} spans={} raw={} l01={} pur={:.2} sims=[{}]",
                c.union_dur_s,
                c.indices.len(),
                c.independent_spans,
                c.has_raw_solo,
                c.has_level0_or_1,
                c.max_purity,
                sims.join(", ")
            );
        }
    }

    let mut kept: Vec<ClusterInfo> = Vec::new();
    for info in infos {
        // Rule 1: a lone 1-fragment cluster must be a clean verified raw solo
        // turn (never a one-off separation artifact). In longer recordings where
        // one speaker already spans >= 15 s, require >= 1.40 s to avoid splitting
        // a single brief cough/head-turn into a phantom extra speaker.
        let enough_support = if info.indices.len() == 1 {
            if strongest_dur >= 15.0 {
                info.has_raw_solo && info.union_dur_s >= 1.40 && info.max_purity >= 0.80
            } else {
                info.has_raw_solo && info.union_dur_s >= 0.85 && info.max_purity >= 0.72
            }
        } else {
            info.union_dur_s >= 1.20
                || (info.independent_spans >= 2 && info.union_dur_s >= 0.85)
                || (info.has_raw_solo && info.union_dur_s >= 0.65 && info.max_purity >= 0.65)
        };
        if !enough_support {
            continue;
        }
        // Rule 2: Level-2-only cluster must appear across multiple spans or >= 1.8 s.
        if !info.has_level0_or_1 && info.independent_spans < 2 && info.union_dur_s < 1.80 {
            continue;
        }
        // Rule 3: guard against small degraded/bleed split of an already-kept stronger speaker
        // (only when they do NOT speak simultaneously).
        let is_degraded_copy = kept.iter().any(|k| {
            let sim = cosine(&info.centroid, &k.centroid);
            let co = simultaneous_overlap_s(&info.indices, &k.indices, &frags);
            co < 0.50
                && !info.has_raw_solo
                && ((info.union_dur_s < 3.50
                    && info.union_dur_s < 0.40 * strongest_dur
                    && sim >= 0.32)
                    || (info.independent_spans <= 1 && info.union_dur_s < 1.80 && sim >= 0.28))
        });
        if is_degraded_copy {
            continue;
        }
        kept.push(info);
    }

    ensure!(
        !kept.is_empty(),
        "no confident voice references. Supply clean reference WAVs"
    );
    if kept.len() > MAX_SPEAKERS {
        eprintln!(
            "Found {} candidate voices; keeping the {MAX_SPEAKERS} most active speakers",
            kept.len()
        );
        kept.truncate(MAX_SPEAKERS);
    }

    kept.sort_by_key(|c| c.first);

    let init_centroids: Vec<Vec<f32>> = kept.iter().map(|c| c.centroid.clone()).collect();
    let mut speakers = Vec::with_capacity(kept.len());
    for (idx, info) in kept.iter().enumerate() {
        let margin_of = |i: usize| -> (f32, f32) {
            let own = cosine(&frags[i].emb, &init_centroids[idx]);
            let other = init_centroids
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != idx)
                .map(|(_, c)| cosine(&frags[i].emb, c))
                .fold(0.0f32, f32::max);
            (own, own - other)
        };

        // Exclude ambiguous/mixed fragments that closely match another speaker
        // so voiceprints and prototypes stay sharp even in 3-way simultaneous mixes.
        let disc_core: Vec<usize> = info
            .indices
            .iter()
            .copied()
            .filter(|&i| {
                let (own, margin) = margin_of(i);
                own >= 0.36 && margin >= 0.15
            })
            .collect();
        let soft_core: Vec<usize> = if disc_core.is_empty() {
            info.indices
                .iter()
                .copied()
                .filter(|&i| cosine(&frags[i].emb, &init_centroids[idx]) >= 0.36)
                .collect()
        } else {
            disc_core
        };
        let active_indices = if soft_core.is_empty() {
            &info.indices
        } else {
            &soft_core
        };

        let disc_weights: Vec<f32> = (0..frags.len())
            .map(|i| {
                let (_, margin) = margin_of(i);
                weights[i] * margin.max(0.05).powi(2)
            })
            .collect();
        let centroid = cluster_centroid(active_indices, &frags, &disc_weights);

        let mut ranked: Vec<usize> = active_indices.to_vec();
        ranked.sort_by(|&a, &b| {
            let (_, ma) = margin_of(a);
            let (_, mb) = margin_of(b);
            let sa = weights[a] * ma.max(0.01);
            let sb = weights[b] * mb.max(0.01);
            sb.total_cmp(&sa)
        });
        let mut prototypes = Vec::new();
        let mut proto_ranges: Vec<Range<usize>> = Vec::new();
        for &i in &ranked {
            if prototypes.len() >= 4 {
                break;
            }
            let (own, margin) = margin_of(i);
            if own < 0.48 || margin < 0.20 {
                continue;
            }
            let r = &frags[i].range;
            let overlaps = proto_ranges.iter().any(|p| {
                let shared = r.end.min(p.end).saturating_sub(r.start.max(p.start));
                shared * 2 >= r.len().min(p.len())
            });
            if !overlaps || prototypes.is_empty() {
                prototypes.push(frags[i].emb.clone());
                proto_ranges.push(r.clone());
            }
        }
        if prototypes.is_empty() {
            prototypes.push(centroid.clone());
        }

        let best_idx = ranked[0];
        let best_range = &frags[best_idx].range;
        let previous: Vec<_> = speakers
            .iter()
            .map(|s: &SpeakerProfile| format!("{:.2}", cosine(&s.centroid, &centroid)))
            .collect();
        eprintln!(
            "Speaker {}: {:.2} to {:.2} s, {:.1} s across {} fragment(s) ({} spans), cosine to earlier voices [{}]",
            idx + 1,
            best_range.start as f32 / RATE as f32,
            best_range.end as f32 / RATE as f32,
            info.union_dur_s,
            info.indices.len(),
            info.independent_spans,
            previous.join(", ")
        );

        speakers.push(SpeakerProfile {
            clip: frags[best_idx].audio.clone(),
            centroid,
            prototypes,
        });
    }

    Ok(Discovered {
        speakers,
        cache,
        encoder,
        moss,
        detector,
        timeline,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diarize::CHUNK;

    fn log_to_probs(scores: &[f32]) -> Vec<[f32; 7]> {
        scores
            .chunks_exact(7)
            .map(|row| std::array::from_fn(|c| row[c].exp()))
            .collect()
    }

    #[test]
    fn exclude_overlap_and_keep_solo_turns_separate() {
        let mut scores = vec![-40.; 320 * 7];
        for (i, row) in scores.chunks_exact_mut(7).enumerate() {
            row[match i {
                0..=100 => 1,
                101..=210 => 4,
                _ => 2,
            }] = 0.;
        }
        let probs = log_to_probs(&scores);
        let turns = solo_turns_from_probs(&probs, None, 0, CHUNK, RATE);
        assert_eq!(turns.len(), 2);
        assert!(turns[0].range.end < CENTER + STEP * 101);
        assert!(turns[1].range.start > CENTER + STEP * 210);
        assert!(solo_turns_from_probs(&probs[101..210], None, 0, CHUNK, RATE).is_empty());
    }

    #[test]
    fn ignore_silence_and_truncate_padded_window() {
        let mut scores = vec![-40.; 180 * 7];
        for row in scores.chunks_exact_mut(7) {
            row[0] = 0.;
        }
        let probs = log_to_probs(&scores);
        assert!(solo_turns_from_probs(&probs, None, 0, CHUNK, RATE).is_empty());
        for row in scores.chunks_exact_mut(7) {
            row.swap(0, 1);
        }
        let probs = log_to_probs(&scores);
        assert!(solo_turns_from_probs(&probs, None, RATE, RATE + RATE / 2, RATE).is_empty());
        let turns = solo_turns_from_probs(&probs, None, RATE, 3 * RATE, RATE);
        assert_eq!(turns.len(), 1);
        assert!(turns[0].range.start >= RATE && turns[0].range.end < 3 * RATE);
    }

    #[test]
    fn agglomerative_clustering_respects_simultaneous_cannot_link() {
        let make = |start: usize, emb: Vec<f32>, group_id: Option<usize>, stream_id: u8| Fragment {
            range: start..start + RATE,
            audio: vec![0.1; RATE],
            emb: normalize(&emb),
            duration_s: 1.0,
            purity: 0.9,
            is_raw_solo: group_id.is_none(),
            level: if group_id.is_some() { 1 } else { 0 },
            group_id,
            stream_id,
        };
        // Two moderately similar voices (cosine ~0.44) speaking simultaneously must NOT merge.
        let frags = vec![
            make(0, vec![1.0, 0.0, 0.0], Some(0), 0),
            make(0, vec![0.44, 0.90, 0.0], Some(0), 1),
            make(2 * RATE, vec![0.98, 0.15, 0.0], Some(1), 0),
            make(2 * RATE, vec![0.42, 0.91, 0.0], Some(1), 1),
        ];
        let clusters = cluster_fragments(&frags);
        assert_eq!(clusters.len(), 2);

        // Two temporally disjoint halves of the same voice (cosine ~0.38) MUST merge.
        let disjoint = vec![
            make(0, vec![1.0, 0.0, 0.0], None, 0),
            make(4 * RATE, vec![0.38, 0.92, 0.0], Some(1), 0),
        ];
        let clusters2 = cluster_fragments(&disjoint);
        assert_eq!(clusters2.len(), 1);
    }

    #[test]
    fn echo_detector_catches_delayed_reflections_and_allows_independent_quiet_signal() {
        let n = 4 * RATE;
        let mut seed = 12345u32;
        let mut rand_sig = || -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed as i32) as f32 / i32::MAX as f32
                })
                .collect()
        };
        let strong = rand_sig();
        let independent_quiet: Vec<f32> = rand_sig().into_iter().map(|v| v * 0.25).collect();
        assert!(!is_echo_or_bleed(&independent_quiet, &strong));

        let mut echo = vec![0.0f32; n];
        let delay = 37 * 16; // 37 ms
        for i in delay..n {
            echo[i] = 0.25 * strong[i - delay];
        }
        assert!(is_echo_or_bleed(&echo, &strong));
    }

    #[test]
    fn features_have_eighty_centered_bands_and_skip_digital_silence() {
        let x: Vec<_> = (0..RATE).map(|n| (n as f32 * 0.1).sin()).collect();
        let fb = Filterbank::new();
        let values = fb.compute_spans(&[&x]).unwrap();
        assert_eq!(values.len(), 98 * BANDS);
        for b in 0..BANDS {
            let sum: f32 = values[b..].iter().step_by(BANDS).sum();
            assert!(sum.abs() / 98. < 0.001);
        }
        // Padding with 1 s or 5 s of digital silence skips all pure-zero frames
        // (keeping only the 2 straddling boundary frames) so CMN is invariant to
        // arbitrarily long silent gaps.
        let mut padded_1s = x.clone();
        padded_1s.extend(vec![0.0f32; RATE]);
        let mut padded_5s = x.clone();
        padded_5s.extend(vec![0.0f32; 5 * RATE]);
        let v1 = fb.compute_spans(&[&padded_1s]).unwrap();
        let v5 = fb.compute_spans(&[&padded_5s]).unwrap();
        assert!(v1.len() <= values.len() + 3 * BANDS);
        assert_eq!(v1, v5);
    }
}
