//! Two complementary complex spectral estimates. Model input conventions are
//! documented in Nearfield v2.3.1 (core.py) and GTCRN (stream/gtcrn_stream.py).
use anyhow::{Context, Result, ensure};
use ort::{environment::Environment, session::Session, value::TensorRef};
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex32};
use std::{
    f32::consts::PI,
    path::{Path, PathBuf},
    sync::Arc,
};

const N: usize = 512;
const BINS: usize = N / 2 + 1;
const WIDTH: usize = BINS * 2;
const LOOK: usize = 6; // Nearfield Best, 48 ms
const BATCH: usize = 64;

pub(crate) fn resolve_model(models: &Path, preferred: &str, fallback: &str) -> PathBuf {
    let pref = models.join(preferred);
    if pref.is_file() {
        pref
    } else {
        models.join(fallback)
    }
}

pub(crate) fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(2, |n| n.get().clamp(1, 4))
}

pub(crate) fn session_threaded(env: &Environment, file: &Path, threads: usize) -> ort::Result<Session> {
    Session::builder(env)?
        // On macOS the default policy auto-selects Core ML, whose Espresso
        // compiler rejects the slice bounds in the streaming graph.
        .with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU)?
        .with_intra_threads(threads)?
        .with_inter_threads(1)?
        .commit_from_file(file)
}

pub(crate) fn session(env: &Environment, file: &Path) -> ort::Result<Session> {
    session_threaded(env, file, default_threads())
}

/// Lightweight 523 KB GTCRN single-speaker speech extractor (160x smaller and
/// ~10x faster than Scicom step.onnx for single-speaker auto mode).
pub(crate) fn extract_speech_gtcrn(
    env: &Environment,
    models: &Path,
    audio: &[f32],
) -> Result<Vec<f32>> {
    let mut speech =
        session(env, &models.join("gtcrn_simple.onnx")).context("loading GTCRN")?;
    let rms = (energy(audio) / audio.len().max(1) as f32).sqrt();
    let gain = if rms > 1e-6 && rms < 0.05 {
        (0.05 / rms).clamp(1.0, 16.0)
    } else {
        1.0
    };
    let mut out = background_speech(audio, &mut speech, gain)?;
    if gain > 1.0 {
        for s in &mut out {
            *s /= gain;
        }
    }
    Ok(out)
}

pub(crate) fn runtime() -> Result<Environment> {
    let lib = std::env::var_os("ORT_DYLIB_PATH")
        .context("Set ORT_DYLIB_PATH to the ONNX Runtime library")?;
    Ok(ort::init_from(lib)?.with_telemetry(false).build()?)
}

pub fn separate(audio: &[f32], models: &Path) -> Result<(Vec<f32>, Vec<f32>)> {
    let env = runtime()?;
    let mut near =
        session(&env, &models.join("nearfield-best.onnx")).context("loading Nearfield Best")?;
    let mut voice = foreground(audio, &mut near)?;
    drop(near);
    let mut residual: Vec<_> = audio.iter().zip(&voice).map(|(x, y)| x - y).collect();
    reduce_bleed(&mut voice, &mut residual)?;
    let mut speech = session(&env, &models.join("gtcrn_simple.onnx")).context("loading GTCRN")?;
    // Let quiet background voices reach the denoiser at a usable level.
    // Undo the gain before subtraction. All three stems keep their levels.
    let rms = (energy(&residual) / residual.len() as f32).sqrt();
    let gain = (0.05 / rms.max(1e-6)).clamp(1., 16.);
    let mut others = background_speech(&residual, &mut speech, gain)?;
    for s in &mut others {
        *s /= gain;
    }
    Ok((voice, others))
}

fn energy(x: &[f32]) -> f32 {
    x.iter().map(|v| v * v).sum()
}

// A small error on a loud syllable can exceed the whole background. Compare
// the two estimates around each frequency. Return likely leakage to the
// foreground, leaving independent frequencies available at the same instant.
// Back off in crowded recordings where the residual is itself strong.
fn reduce_bleed(voice: &mut [f32], residual: &mut [f32]) -> Result<()> {
    let ratio = energy(residual) / (energy(voice) + 1e-15);
    let strength = 1.0 / (1.0 + (ratio / 0.08).powi(2));
    if strength < 0.01 {
        return Ok(());
    }
    let mut fft = Transform::new(voice.len(), 256);
    let mut main = [0.; WIDTH];
    let mut other = [0.; WIDTH];
    let mut recent = [0f32; BINS];
    for t in 0..fft.frames() {
        fft.analyze(voice, t, &mut main)?;
        fft.analyze(residual, t, &mut other)?;
        for (i, z) in fft.freq.iter_mut().enumerate() {
            let bins = 2 * i.saturating_sub(2)..2 * (i + 3).min(BINS);
            // Remember the short decay of the preceding syllable, too.
            recent[i] = energy(&main[bins.clone()]).max(0.55 * recent[i]);
            let leak = 0.09 * recent[i];
            let keep = 1. - strength * (leak / (leak + energy(&other[bins]) + 1e-15));
            *z *= keep;
        }
        fft.add_frame(t)?;
    }
    for ((v, r), cleaned) in voice.iter_mut().zip(residual).zip(fft.finish()?) {
        *v += *r - cleaned;
        *r = cleaned;
    }
    Ok(())
}

// Keep input phase where one source dominates, with a softer complex
// correction when both sources share a bin. This prevents small model gain
// errors from leaving an intelligible copy of the main voice in the residual.
fn refine(x: Complex32, estimate: Complex32) -> Complex32 {
    let wanted = estimate.norm_sqr();
    let rest = (x - estimate).norm_sqr();
    let share = wanted / (wanted + rest + 1e-18);
    let blend = 0.15 + 0.55 * 4.0 * share * (1.0 - share);
    x * (share * (1.0 - blend)) + estimate * blend
}

fn foreground(audio: &[f32], model: &mut Session) -> Result<Vec<f32>> {
    let mut fft = Transform::new(audio.len(), 128);
    let mut state = vec![0f32; 4 * 64 * 128];
    // The first LOOK spectra are silence. 'x' is the current spectrum,
    // 'xd' the one being reconstructed. Preserve both history and GRU state
    // across batches, including when flushing a short final block.
    let mut block = vec![0f32; WIDTH * (BATCH + LOOK)];
    let frames = fft.frames() + LOOK;
    for start in (0..frames).step_by(BATCH) {
        let n = (frames - start).min(BATCH);
        for i in 0..n {
            let pos = WIDTH * (i + LOOK);
            fft.analyze(audio, start + i, &mut block[pos..pos + WIDTH])?;
        }
        let delayed = &block[..n * WIDTH];
        let current = &block[LOOK * WIDTH..(LOOK + n) * WIDTH];
        let output = model.run(ort::inputs![
            "x" => TensorRef::from_array_view(([n, BINS, 2], current))?,
            "xd" => TensorRef::from_array_view(([n, BINS, 2], delayed))?,
            "state" => TensorRef::from_array_view(([4usize, 64, 128], &state[..]))?,
        ])?;
        let prediction = output[0].try_extract_tensor::<f32>()?.1;
        ensure!(
            prediction.len() == delayed.len(),
            "unexpected Nearfield spectrum size"
        );
        state.copy_from_slice(output[1].try_extract_tensor::<f32>()?.1);
        for (i, (x, y)) in delayed
            .chunks_exact(WIDTH)
            .zip(prediction.chunks_exact(WIDTH))
            .enumerate()
        {
            if let Some(t) = (start + i).checked_sub(LOOK) {
                fft.synthesize(t, x, y)?;
            }
        }
        block.copy_within(n * WIDTH..(n + LOOK) * WIDTH, 0);
    }
    fft.finish()
}

// On the residual rather than on the original, a quiet second voice no
// longer has to compete with the loudest voice for the speech estimate.
fn background_speech(audio: &[f32], model: &mut Session, gain: f32) -> Result<Vec<f32>> {
    let mut fft = Transform::new(audio.len(), 256);
    let mut conv = vec![0f32; 2 * 16 * 16 * 33];
    let mut tra = vec![0f32; 2 * 3 * 16];
    let mut inter = vec![0f32; 2 * 33 * 16];
    let mut x = [0f32; WIDTH];
    for t in 0..fft.frames() {
        fft.analyze(audio, t, &mut x)?;
        for v in &mut x {
            *v *= gain;
        }
        let output = model.run(ort::inputs![
            TensorRef::from_array_view(([1, BINS, 1, 2], &x[..]))?,
            TensorRef::from_array_view(([2usize, 1, 16, 16, 33], &conv[..]))?,
            TensorRef::from_array_view(([2usize, 3, 1, 1, 16], &tra[..]))?,
            TensorRef::from_array_view(([2usize, 1, 33, 16], &inter[..]))?,
        ])?;
        fft.synthesize(t, &x, output[0].try_extract_tensor::<f32>()?.1)?;
        conv.copy_from_slice(output[1].try_extract_tensor::<f32>()?.1);
        tra.copy_from_slice(output[2].try_extract_tensor::<f32>()?.1);
        inter.copy_from_slice(output[3].try_extract_tensor::<f32>()?.1);
    }
    fft.finish()
}

struct Transform {
    hop: usize,
    window: [f32; N],
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
    scratch: Vec<Complex32>,
    time: [f32; N],
    freq: [Complex32; BINS],
    samples: Vec<f32>,
}

impl Transform {
    fn new(len: usize, hop: usize) -> Self {
        let mut planner = RealFftPlanner::new();
        let forward = planner.plan_fft_forward(N);
        let inverse = planner.plan_fft_inverse(N);
        let scratch =
            vec![Complex32::default(); forward.get_scratch_len().max(inverse.get_scratch_len())];
        let window = std::array::from_fn(|i| {
            let root = (PI * i as f32 / N as f32).sin();
            if hop == N / 2 { root } else { root * root }
        });
        Self {
            hop,
            window,
            forward,
            inverse,
            scratch,
            time: [0.; N],
            freq: [Complex32::default(); BINS],
            samples: vec![0.; len],
        }
    }

    // Center the first frame at zero. Include every frame that contributes
    // to the last sample, even for recordings shorter than a single hop.
    fn frames(&self) -> usize {
        (self.samples.len() + N / 2).div_ceil(self.hop)
    }

    fn analyze(&mut self, x: &[f32], t: usize, dst: &mut [f32]) -> Result<()> {
        for (i, s) in self.time.iter_mut().enumerate() {
            let j = (t * self.hop + i).wrapping_sub(N / 2);
            *s = x.get(j).copied().unwrap_or(0.) * self.window[i];
        }
        self.forward
            .process_with_scratch(&mut self.time, &mut self.freq, &mut self.scratch)?;
        for (pair, z) in dst.chunks_exact_mut(2).zip(self.freq.iter()) {
            pair.copy_from_slice(&[z.re, z.im]);
        }
        Ok(())
    }

    fn synthesize(&mut self, t: usize, x: &[f32], y: &[f32]) -> Result<()> {
        ensure!(y.len() == WIDTH, "unexpected model output size");
        for (i, z) in self.freq.iter_mut().enumerate() {
            let bin = |v: &[f32]| Complex32::new(v[2 * i], v[2 * i + 1]);
            *z = refine(bin(x), bin(y));
        }
        self.add_frame(t)
    }

    fn add_frame(&mut self, t: usize) -> Result<()> {
        self.freq[0].im = 0.;
        self.freq[BINS - 1].im = 0.;
        self.inverse
            .process_with_scratch(&mut self.freq, &mut self.time, &mut self.scratch)?;
        let start = t * self.hop;
        let a = (N / 2).saturating_sub(start);
        let b = N.min((self.samples.len() + N / 2).saturating_sub(start));
        for i in a..b {
            self.samples[start + i - N / 2] += self.time[i] * self.window[i];
        }
        Ok(())
    }

    fn finish(mut self) -> Result<Vec<f32>> {
        // Periodic Hann at 4x overlap sums to 1.5 after squaring. At the
        // start only, compensate for the missing frame centered at -128.
        for (i, v) in self.samples.iter_mut().enumerate() {
            let norm = if self.hop == N / 2 {
                1.0
            } else if i < self.hop {
                1.5 - self.window[N - self.hop + i].powi(2)
            } else {
                1.5
            };
            *v /= N as f32 * norm;
            ensure!(v.is_finite(), "non-finite output at sample {i}");
        }
        Ok(self.samples)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn return_leaked_tone_without_muting_a_simultaneous_quiet_tone() -> Result<()> {
        let wave = |bin: f32| -> Vec<f32> {
            (0..16000)
                .map(|i| (2. * PI * bin * i as f32 / N as f32).sin())
                .collect()
        };
        let mut voice = wave(16.);
        let far = wave(58.);
        let mut residual: Vec<_> = voice
            .iter()
            .zip(&far)
            .map(|(v, f)| v * 0.08 + f * 0.025)
            .collect();
        reduce_bleed(&mut voice, &mut residual)?;
        let projection = |x: &[f32]| -> f32 {
            residual.iter().zip(x).map(|(r, s)| r * s).sum::<f32>() / energy(x)
        };
        assert!(projection(&voice).abs() < 0.015);
        assert!((projection(&far) - 0.025).abs() < 0.001);
        Ok(())
    }

    #[test]
    fn unity_mask_restores_boundaries_and_partial_batches() -> Result<()> {
        for hop in [128, 256] {
            for n in [1, 127, 256, 513, BATCH * hop + 3] {
                let x: Vec<_> = (0..n).map(|i| (i as f32 * 0.071).cos()).collect();
                let mut fft = Transform::new(n, hop);
                let mut spectrum = [0.; WIDTH];
                for t in 0..fft.frames() {
                    fft.analyze(&x, t, &mut spectrum)?;
                    fft.synthesize(t, &spectrum, &spectrum)?;
                }
                for (a, b) in x.iter().zip(fft.finish()?) {
                    assert!((a - b).abs() < 1e-5, "hop {hop}, length {n}");
                }
            }
        }
        Ok(())
    }
}
