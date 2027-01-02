//! Per-person extraction from a single channel. Use a fixed enrollment
//! for one target and joint separation for multiple targets.
use crate::{
    RATE,
    diarize::{self, MixTimeline, STEP},
    discover::{self, Encoder, SpeakerProfile},
    nemotron::{self, FRAME_10MS},
    quantize, read, save,
    separate::{extract_speech_gtcrn, resolve_model, runtime, session},
    vbx::{self, Plda},
};
use anyhow::{Context, Result, ensure};
use ort::{session::Session, value::TensorRef};
use realfft::{RealFftPlanner, num_complex::Complex32};
use std::{
    f32::consts::PI,
    path::{Path, PathBuf},
    time::Instant,
};

pub const MAX_SPEAKERS: usize = 16;
pub const NAMES: [&str; MAX_SPEAKERS] = [
    "speaker-1",
    "speaker-2",
    "speaker-3",
    "speaker-4",
    "speaker-5",
    "speaker-6",
    "speaker-7",
    "speaker-8",
    "speaker-9",
    "speaker-10",
    "speaker-11",
    "speaker-12",
    "speaker-13",
    "speaker-14",
    "speaker-15",
    "speaker-16",
];
pub fn names(count: usize) -> Vec<&'static str> {
    let mut names = vec!["original"];
    names.extend_from_slice(&NAMES[..count]);
    names.push("noise");
    names
}

const HOP: usize = 160;
const WIN: usize = 2 * HOP;
const BINS: usize = WIN / 2 + 1;
const RING: usize = 999;
const HEADS: usize = 6;
const DIM: usize = 64;
const LAYERS: usize = 8;
const BATCH: usize = 50;
const STATES: [(&str, [usize; 3]); 6] = [
    ("hb0", [1, 32, 128]),
    ("cb0", [1, 32, 128]),
    ("hb1", [1, 32, 128]),
    ("cb1", [1, 32, 128]),
    ("hm0", [1, 1, 384]),
    ("cm0", [1, 1, 384]),
];

fn window() -> [f32; WIN] {
    std::array::from_fn(|i| (PI * i as f32 / WIN as f32).sin())
}

struct Spectrum {
    re: Vec<f32>,
    im: Vec<f32>,
}

impl Spectrum {
    fn from_signal(x: &[f32]) -> Result<Self> {
        // One leading and one trailing half-window. Frame t is centered
        // on input t*HOP, including the frame at the end of the file.
        let size = (x.len().div_ceil(HOP) + 1) * BINS;
        let mut re = Vec::with_capacity(size);
        let mut im = Vec::with_capacity(size);
        let fft = RealFftPlanner::new().plan_fft_forward(WIN);
        let mut scratch = fft.make_scratch_vec();
        let mut freq = fft.make_output_vec();
        let w = window();
        for t in 0..size / BINS {
            let mut block = [0.; WIN];
            for (j, sample) in block.iter_mut().enumerate() {
                let index = (t * HOP + j).wrapping_sub(HOP);
                *sample = w[j] * x.get(index).copied().unwrap_or(0.);
            }
            fft.process_with_scratch(&mut block, &mut freq, &mut scratch)?;
            re.extend(freq.iter().map(|v| v.re));
            im.extend(freq.iter().map(|v| v.im));
        }
        Ok(Self { re, im })
    }

    fn signal(&self, len: usize) -> Result<Vec<f32>> {
        let ifft = RealFftPlanner::new().plan_fft_inverse(WIN);
        let mut scratch = ifft.make_scratch_vec();
        let w = window();
        let mut out = vec![0.; len];
        for t in 0..self.re.len() / BINS {
            let mut freq: [Complex32; BINS] = std::array::from_fn(|j| {
                let i = t * BINS + j;
                Complex32::new(self.re[i], self.im[i])
            });
            freq[0].im = 0.;
            freq[BINS - 1].im = 0.;
            let mut block = [0.; WIN];
            ifft.process_with_scratch(&mut freq, &mut block, &mut scratch)?;
            for (j, y) in block.iter().enumerate() {
                if let Some(slot) = out.get_mut((t * HOP + j).wrapping_sub(HOP)) {
                    *slot += w[j] * y / WIN as f32;
                }
            }
        }
        Ok(out)
    }
}

fn enroll(model: &mut Session, samples: &[f32]) -> Result<Vec<f32>> {
    let x = Spectrum::from_signal(samples)?;
    let power: Vec<_> = x
        .re
        .iter()
        .zip(x.im)
        .map(|(r, i)| (r * r + i * i + 1e-8).ln())
        .collect();
    let frames = power.len() / BINS;
    let mut mask = vec![0f32; frames];
    mask[..samples.len() / HOP].fill(1.);
    let out = model.run(ort::inputs![
        "logpow" => TensorRef::from_array_view(([1,frames,BINS], &power[..]))?,
        "mask" => TensorRef::from_array_view(([1,frames], &mask[..]))?,
    ])?;
    let emb = out[0].try_extract_tensor::<f32>()?.1;
    ensure!(
        emb.len() == 256 && emb.iter().all(|v| v.is_finite()),
        "invalid speaker vector"
    );
    Ok(emb.to_vec())
}

// Attention sees a circular history and the current block. Mask unwritten
// slots, stale slots and future rows, including when a block wraps around.
fn attention(start: usize, n: usize) -> Vec<f32> {
    let mut bias = vec![-1e9; n * (RING + n)];
    for (j, row) in bias.chunks_exact_mut(RING + n).enumerate() {
        for prev in (start + j).saturating_sub(RING)..start {
            row[prev % RING] = 0.;
        }
        row[RING..=RING + j].fill(0.);
    }
    bias
}

fn extract(model: &mut Session, x: &Spectrum, emb: &[f32]) -> Result<Spectrum> {
    let frames = x.re.len() / BINS;
    let mut y = Spectrum {
        re: Vec::with_capacity(x.re.len()),
        im: Vec::with_capacity(x.im.len()),
    };
    // Never carry speaker-specific recurrent memory into the next voice.
    let mut states = STATES.map(|(_, shape)| vec![0f32; shape.iter().product()]);
    let mut cache = vec![vec![0f32; HEADS * RING * DIM]; 2 * LAYERS];
    let rates: [f64; DIM / 2] =
        std::array::from_fn(|i| 10000f64.powf(-2. * i as f64 / DIM as f64));
    for start in (0..frames).step_by(BATCH) {
        let n = BATCH.min(frames - start);
        let part = start * BINS..(start + n) * BINS;
        let mut cos = Vec::with_capacity(n * DIM / 2);
        let mut sin = Vec::with_capacity(n * DIM / 2);
        for t in start..start + n {
            for rate in rates {
                let (s, c) = (t as f64 * rate).sin_cos();
                cos.push(c as f32);
                sin.push(s as f32);
            }
        }
        let bias = attention(start, n);
        let mut inputs = ort::inputs![
            "re" => TensorRef::from_array_view(([1,n,BINS], &x.re[part.clone()]))?,
            "im" => TensorRef::from_array_view(([1,n,BINS], &x.im[part]))?,
            "emb" => TensorRef::from_array_view(([1,256], emb))?,
            "cos" => TensorRef::from_array_view(([n,DIM/2], &cos[..]))?,
            "sin" => TensorRef::from_array_view(([n,DIM/2], &sin[..]))?,
            "bias" => TensorRef::from_array_view(([1,1,n,RING+n], &bias[..]))?,
        ];
        for ((name, shape), values) in STATES.iter().zip(&states) {
            inputs.push((
                (*name).into(),
                TensorRef::from_array_view((*shape, &values[..]))?.into(),
            ));
        }
        for (i, buf) in cache.iter().enumerate() {
            let key = if i < LAYERS { "k" } else { "v" };
            inputs.push((
                format!("{key}{}", i % LAYERS).into(),
                TensorRef::from_array_view(([1, HEADS, RING, DIM], &buf[..]))?.into(),
            ));
        }
        let out = model.run(inputs)?;
        ensure!(
            out.len() == 4 + STATES.len(),
            "expected the 22M base step graph"
        );
        for (i, buf) in [&mut y.re, &mut y.im].into_iter().enumerate() {
            let estimate = out[i].try_extract_tensor::<f32>()?.1;
            ensure!(
                estimate.len() == n * BINS && estimate.iter().all(|v| v.is_finite()),
                "invalid estimate"
            );
            buf.extend_from_slice(estimate);
        }
        for (i, state) in states.iter_mut().enumerate() {
            let next = out[4 + i].try_extract_tensor::<f32>()?.1;
            ensure!(next.len() == state.len(), "unexpected recurrent state");
            state.copy_from_slice(next);
        }
        for kind in 0..2 {
            let delta = out[2 + kind].try_extract_tensor::<f32>()?.1;
            ensure!(
                delta.len() == LAYERS * HEADS * n * DIM,
                "unexpected attention shape"
            );
            for (index, chunk) in delta.chunks_exact(n * DIM).enumerate() {
                let layer = &mut cache[kind * LAYERS + index / HEADS];
                for (j, row) in chunk.chunks_exact(DIM).enumerate() {
                    let dest = ((index % HEADS) * RING + (start + j) % RING) * DIM;
                    layer[dest..dest + DIM].copy_from_slice(row);
                }
            }
        }
    }
    Ok(y)
}

fn floats(pcm: &[i16]) -> Vec<f32> {
    pcm.iter().map(|&x| f32::from(x) / 32768.).collect()
}

fn reference(spec: &Path, audio: &[f32]) -> Result<Vec<f32>> {
    if !spec.is_file()
        && let Some((a, b)) = spec.to_str().and_then(|s| s.split_once(':'))
    {
        let time = |t: &str| -> Result<usize> {
            let s = t.parse::<f64>().context("invalid reference time")?;
            ensure!(s.is_finite() && s >= 0., "invalid reference time");
            Ok((s * RATE as f64).round() as usize)
        };
        let span = time(a)?..time(b)?;
        return Ok(audio.get(span).context("reference outside input")?.to_vec());
    }
    Ok(floats(&read(spec, None)?))
}

fn active_slice(clip: &[f32]) -> &[f32] {
    let frame = RATE / 50;
    let power = crate::unmix::dot(clip, clip);
    let threshold = power * frame as f64 / clip.len().max(1) as f64 * 0.012;
    let mut active = clip
        .chunks(frame)
        .enumerate()
        .filter(|(_, f)| crate::unmix::dot(f, f) > threshold)
        .map(|(i, _)| i);
    let Some(first) = active.next() else {
        return clip;
    };
    let last = active.next_back().unwrap_or(first);
    let trimmed = &clip[first.saturating_sub(2) * frame..((last + 3) * frame).min(clip.len())];
    if trimmed.len() >= RATE / 2 {
        trimmed
    } else {
        clip
    }
}

// Write in the input's integer domain. Limit the current sample only as
// much as required to leave enough headroom for all remaining stems.
fn mix_tracks(original: Vec<i16>, voices: Vec<Vec<f32>>) -> Vec<Vec<i16>> {
    let n = voices.len();
    let mut tracks = vec![Vec::with_capacity(original.len()); n + 1];
    let (lo, hi) = (i32::from(i16::MIN), i32::from(i16::MAX));
    for (i, &sample) in original.iter().enumerate() {
        let mut left = i32::from(sample);
        for (j, v) in voices.iter().enumerate() {
            let slots = (n - j) as i32;
            let value = i32::from(quantize(v[i]))
                .clamp(lo.max(left - slots * hi), hi.min(left - slots * lo));
            tracks[j].push(value as i16);
            left -= value;
        }
        tracks[n].push(left as i16);
    }
    tracks.insert(0, original);
    tracks
}

pub fn run(input: &Path, out: &Path, models: &Path, refs: &[PathBuf]) -> Result<()> {
    let start = Instant::now();
    ensure!(!out.exists(), "choose a new output directory");
    ensure!(
        (1..=MAX_SPEAKERS).contains(&refs.len()),
        "use auto or 1 to 16 solo references"
    );
    let original = read(input, None)?;
    let audio = floats(&original);
    let env = runtime()?;
    let auto = refs.len() == 1 && refs[0] == Path::new("auto");

    let (n, voices, mut detector, timeline, direct_rttm) = if auto {
        let seg_path = resolve_model(models, "segmentation_int8.onnx", "segmentation.onnx");
        let mut detector = session(&env, &seg_path).context("loading segmentation")?;
        if let Some(fr) = nemotron::diarize(&env, models, &mut detector, &audio)? {
            // 1. Saturated (8 speakers): hand off to 16-speaker PLDA/VBx.
            // 2. Extreme simultaneous overlap (>= 58% raw overlap or < 30% solo speech)
            //    or buried quiet voice: hand off to blind MossFormer2 discovery.
            // 3. Real meetings/podcasts/interviews (1-7 speakers, including dense
            //    30-45% overlap meetings with solo turns): zero-confusion Nemotron+pyannote
            //    RTTM + surgical overlap-only separation.
            let dense_overlap = fr.frame_masks.is_empty()
                || fr.nem_ovl_ratio >= 0.58
                || (fr.frame_masks.len() >= 2 && fr.solo_ratio < 0.30)
                || (fr.frame_masks.len() < 2 && fr.pya_ovl_ratio >= 0.12);

            if fr.saturated
                && let Some(plda) = Plda::load(models)?
            {
                let mut encoder = Encoder::new(&env, models)?;
                let vr = vbx::diarize(&mut detector, &mut encoder, &plda, &audio)?;
                let timeline =
                    MixTimeline::from_chunks(&audio, vr.chunks, vr.rec_gain, vr.rec_p90_rms);
                let n = vr.speakers.len().max(1);
                let voices = if vr.speakers.len() <= 1 {
                    drop(encoder);
                    vec![extract_speech_gtcrn(&env, models, &audio)?]
                } else {
                    crate::unmix::separate_surgical(
                        &env,
                        models,
                        &audio,
                        &vr.speakers,
                        &vr.frame_masks,
                        None,
                        STEP,
                        &timeline,
                        encoder,
                    )?
                };
                (n, voices, detector, timeline, Some((vr.frame_masks, STEP)))
            } else if !dense_overlap {
                let n = fr.frame_masks.len();
                let voices = if n == 1 {
                    if models.join("gtcrn_simple.onnx").is_file() {
                        vec![extract_speech_gtcrn(&env, models, &audio)?]
                    } else {
                        let mut encoder = Encoder::new(&env, models)?;
                        let profiles = nemotron::extract_profiles(
                            &mut encoder,
                            &audio,
                            fr.timeline.rec_gain,
                            &fr.frame_masks,
                        )?;
                        drop(encoder);
                        let mut sc_enc = session(&env, &models.join("enroll.onnx"))
                            .context("opening Scicom speaker encoder")?;
                        let vector = enroll(&mut sc_enc, &profiles[0].clip)?;
                        drop(sc_enc);
                        let mut step = session(&env, &models.join("step.onnx"))
                            .context("opening Scicom voice isolator")?;
                        let x = Spectrum::from_signal(&audio)?;
                        vec![extract(&mut step, &x, &vector)?.signal(original.len())?]
                    }
                } else {
                    let mut encoder = Encoder::new(&env, models)?;
                    let profiles = nemotron::extract_profiles(
                        &mut encoder,
                        &audio,
                        fr.timeline.rec_gain,
                        &fr.frame_masks,
                    )?;
                    crate::unmix::separate_surgical(
                        &env,
                        models,
                        &audio,
                        &profiles,
                        &fr.frame_masks,
                        Some(&fr.soft_ovl_mask),
                        FRAME_10MS,
                        &fr.timeline,
                        encoder,
                    )?
                };
                (
                    n,
                    voices,
                    detector,
                    fr.timeline,
                    Some((fr.frame_masks, FRAME_10MS)),
                )
            } else {
                let raw_timeline = MixTimeline::analyze(&mut detector, &audio)?;
                let encoder = Encoder::new(&env, models)?;
                let discovered = discover::discover_with_sessions(
                    &env,
                    models,
                    &audio,
                    detector,
                    encoder,
                    raw_timeline,
                )?;
                let n = discovered.speakers.len();
                ensure!((1..=MAX_SPEAKERS).contains(&n), "expected 1 to 16 speakers");
                let detector = discovered.detector;
                let timeline = discovered.timeline;
                let voices = if n == 1 {
                    let clip = discovered.speakers[0].clip.clone();
                    drop(discovered.encoder);
                    drop(discovered.moss);
                    drop(discovered.cache);
                    if models.join("gtcrn_simple.onnx").is_file() {
                        vec![extract_speech_gtcrn(&env, models, &audio)?]
                    } else {
                        let mut sc_enc = session(&env, &models.join("enroll.onnx"))
                            .context("opening Scicom speaker encoder")?;
                        let vector = enroll(&mut sc_enc, &clip)?;
                        drop(sc_enc);
                        let mut step = session(&env, &models.join("step.onnx"))
                            .context("opening Scicom voice isolator")?;
                        let x = Spectrum::from_signal(&audio)?;
                        vec![extract(&mut step, &x, &vector)?.signal(original.len())?]
                    }
                } else {
                    crate::unmix::separate_profiles(
                        &env,
                        models,
                        &audio,
                        &discovered.speakers,
                        Some(discovered.encoder),
                        discovered.moss,
                        &discovered.cache,
                        &timeline,
                    )?
                };
                (n, voices, detector, timeline, None)
            }
        } else if let Some(plda) = Plda::load(models)? {
            let mut encoder = Encoder::new(&env, models)?;
            let vr = vbx::diarize(&mut detector, &mut encoder, &plda, &audio)?;
            let timeline = MixTimeline::from_chunks(&audio, vr.chunks, vr.rec_gain, vr.rec_p90_rms);

            // Use blind MossFormer2 discovery when raw-mix VBx lacks enough solo
            // observations to estimate all speakers reliably (zero-solo starts,
            // buried quiet/short-turn voices, or heavy overlap with scarce solo data).
            let needs_blind = vr.speakers.is_empty()
                || vr.solo_ratio < 0.25
                || (vr.speakers.len() < 2 && vr.ovl_ratio >= 0.12)
                || (vr.ovl_ratio >= 0.15 && vr.n_train < 24);

            if !needs_blind {
                let n = vr.speakers.len();
                let voices = if n == 1 {
                    drop(encoder);
                    if models.join("gtcrn_simple.onnx").is_file() {
                        vec![extract_speech_gtcrn(&env, models, &audio)?]
                    } else {
                        let mut sc_enc = session(&env, &models.join("enroll.onnx"))
                            .context("opening Scicom speaker encoder")?;
                        let vector = enroll(&mut sc_enc, &vr.speakers[0].clip)?;
                        drop(sc_enc);
                        let mut step = session(&env, &models.join("step.onnx"))
                            .context("opening Scicom voice isolator")?;
                        let x = Spectrum::from_signal(&audio)?;
                        vec![extract(&mut step, &x, &vector)?.signal(original.len())?]
                    }
                } else {
                    crate::unmix::separate_surgical(
                        &env,
                        models,
                        &audio,
                        &vr.speakers,
                        &vr.frame_masks,
                        None,
                        STEP,
                        &timeline,
                        encoder,
                    )?
                };
                (n, voices, detector, timeline, Some((vr.frame_masks, STEP)))
            } else {
                let discovered = discover::discover_with_sessions(
                    &env, models, &audio, detector, encoder, timeline,
                )?;
                let n = discovered.speakers.len();
                ensure!((1..=MAX_SPEAKERS).contains(&n), "expected 1 to 16 speakers");
                let detector = discovered.detector;
                let timeline = discovered.timeline;
                let voices = if n == 1 {
                    let clip = discovered.speakers[0].clip.clone();
                    drop(discovered.encoder);
                    drop(discovered.moss);
                    drop(discovered.cache);
                    if models.join("gtcrn_simple.onnx").is_file() {
                        vec![extract_speech_gtcrn(&env, models, &audio)?]
                    } else {
                        let mut sc_enc = session(&env, &models.join("enroll.onnx"))
                            .context("opening Scicom speaker encoder")?;
                        let vector = enroll(&mut sc_enc, &clip)?;
                        drop(sc_enc);
                        let mut step = session(&env, &models.join("step.onnx"))
                            .context("opening Scicom voice isolator")?;
                        let x = Spectrum::from_signal(&audio)?;
                        vec![extract(&mut step, &x, &vector)?.signal(original.len())?]
                    }
                } else {
                    crate::unmix::separate_profiles(
                        &env,
                        models,
                        &audio,
                        &discovered.speakers,
                        Some(discovered.encoder),
                        discovered.moss,
                        &discovered.cache,
                        &timeline,
                    )?
                };
                (n, voices, detector, timeline, None)
            }
        } else {
            let timeline = MixTimeline::analyze(&mut detector, &audio)?;
            let encoder = Encoder::new(&env, models)?;
            let discovered = discover::discover_with_sessions(
                &env, models, &audio, detector, encoder, timeline,
            )?;
            let n = discovered.speakers.len();
            ensure!((1..=MAX_SPEAKERS).contains(&n), "expected 1 to 16 speakers");
            let detector = discovered.detector;
            let timeline = discovered.timeline;
            let voices = if n == 1 {
                let clip = discovered.speakers[0].clip.clone();
                drop(discovered.encoder);
                drop(discovered.moss);
                drop(discovered.cache);
                let mut encoder = session(&env, &models.join("enroll.onnx"))
                    .context("opening Scicom speaker encoder")?;
                let vector = enroll(&mut encoder, &clip)?;
                drop(encoder);
                let mut step = session(&env, &models.join("step.onnx"))
                    .context("opening Scicom voice isolator")?;
                let x = Spectrum::from_signal(&audio)?;
                vec![extract(&mut step, &x, &vector)?.signal(original.len())?]
            } else {
                crate::unmix::separate_profiles(
                    &env,
                    models,
                    &audio,
                    &discovered.speakers,
                    Some(discovered.encoder),
                    discovered.moss,
                    &discovered.cache,
                    &timeline,
                )?
            };
            (n, voices, detector, timeline, None)
        }
    } else {
        let clips = refs
            .iter()
            .map(|r| reference(r, &audio))
            .collect::<Result<Vec<_>>>()?;
        let n = clips.len();
        ensure!(
            (1..=MAX_SPEAKERS).contains(&n),
            "expected 1 to 16 speakers"
        );
        for (i, clip) in clips.iter().enumerate() {
            ensure!(!clips[..i].contains(clip), "duplicate speaker reference");
            ensure!(
                (RATE..=30 * RATE).contains(&clip.len()),
                "use 1 to 30 seconds per speaker"
            );
            ensure!(
                clip.iter().any(|s| s.abs() > 1e-4),
                "silent speaker reference"
            );
        }
        let seg_path = resolve_model(models, "segmentation_int8.onnx", "segmentation.onnx");
        let mut detector = session(&env, &seg_path).context("loading segmentation")?;
        let timeline = MixTimeline::analyze(&mut detector, &audio)?;
        let voices = if n == 1 {
            let mut encoder = session(&env, &models.join("enroll.onnx"))
                .context("opening Scicom speaker encoder")?;
            let vector = enroll(&mut encoder, &clips[0])?;
            drop(encoder);
            let mut step = session(&env, &models.join("step.onnx"))
                .context("opening Scicom voice isolator")?;
            let x = Spectrum::from_signal(&audio)?;
            vec![extract(&mut step, &x, &vector)?.signal(original.len())?]
        } else {
            let mut encoder = Encoder::new(&env, models)?;
            let mut profiles = Vec::with_capacity(n);
            for clip in clips {
                let centroid = encoder.voice(active_slice(&clip))?;
                let prototypes = vec![centroid.clone()];
                profiles.push(SpeakerProfile {
                    clip,
                    centroid,
                    prototypes,
                });
            }
            crate::unmix::separate_profiles(
                &env,
                models,
                &audio,
                &profiles,
                Some(encoder),
                None,
                &[],
                &timeline,
            )?
        };
        (n, voices, detector, timeline, None)
    };

    let tracks = mix_tracks(original, voices);
    save(out, &names(n), &tracks)?;
    if let Some((masks, frame_step)) = direct_rttm {
        diarize::write_rttm_masks(input, out, &masks, audio.len(), frame_step)?;
    } else {
        diarize::write_rttm(&mut detector, input, out, &audio, &timeline, &tracks[1..=n])?;
    }
    println!(
        "{n} speaker tracks and residual in {:.2} s",
        start.elapsed().as_secs_f32()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_and_padding_preserve_boundaries() -> Result<()> {
        for n in [1, 159, 160, 161, 320, 8933] {
            let x: Vec<_> = (0..n).map(|i| (0.16 * i as f32).cos()).collect();
            let y = Spectrum::from_signal(&x)?.signal(n)?;
            assert_eq!(x.len(), y.len());
            assert!(x.iter().zip(y).all(|(a, b)| (a - b).abs() < 1e-5));
        }
        Ok(())
    }

    #[test]
    fn history_mask_matches_causal_window_before_and_after_wrap() {
        for start in [0, 50, 990, 999, 1000, 3040] {
            for (j, row) in attention(start, BATCH)
                .chunks_exact(RING + BATCH)
                .enumerate()
            {
                assert_eq!(
                    row.iter().filter(|&&x| x == 0.).count(),
                    (start + j + 1).min(RING + 1)
                );
                assert!(row[RING + j + 1..].iter().all(|&v| v < 0.));
                if start >= RING {
                    assert_eq!(row[(start - 1) % RING], 0.);
                    if j > 0 {
                        assert!(row[(start - RING) % RING] < 0.);
                    }
                }
            }
        }
    }

    #[test]
    fn every_track_count_round_trips_extreme_pcm() {
        for n in 1..=MAX_SPEAKERS {
            for v in [-1.1, -0.4, 0., 0.9, 1.3] {
                let tracks = mix_tracks(vec![i16::MAX, 0, i16::MIN], vec![vec![v; 3]; n]);
                for (i, &sample) in tracks[0].iter().enumerate() {
                    assert_eq!(
                        tracks[1..].iter().map(|t| i32::from(t[i])).sum::<i32>(),
                        i32::from(sample)
                    );
                }
            }
        }
    }
}
