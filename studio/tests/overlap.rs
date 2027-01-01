//! Opt-in listening fixture using two different clean readers and deterministic noise.
//! Set STUDIO_TARGET, STUDIO_OTHER, STUDIO_TEST_DIR (empty), STUDIO_MODELS and
//! ORT_DYLIB_PATH, then run the overlap test with --ignored --nocapture.
//! STUDIO_EQUAL=1 gives both voices equal clip RMS for a diagnostic stress run.

use anyhow::{Context, Result, ensure};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use std::{env, fs, path::Path, process::Command};

const RATE: usize = 16_000;
const FRAME: usize = RATE / 50;
const SPEC: WavSpec = WavSpec {
    channels: 1,
    sample_rate: RATE as u32,
    bits_per_sample: 16,
    sample_format: SampleFormat::Int,
};

// Stay in integer PCM units so we can check reconstruction without a tolerance.
fn read(path: impl AsRef<Path>) -> Result<Vec<f64>> {
    let mut wav = WavReader::open(path.as_ref())?;
    ensure!(
        wav.spec() == SPEC,
        "expected 16 kHz PCM16 mono at {:?}",
        path.as_ref()
    );
    Ok(wav
        .samples::<i16>()
        .map(|s| s.map(f64::from))
        .collect::<Result<_, _>>()?)
}

fn write(path: &Path, samples: &[f64]) -> Result<()> {
    let mut wav = WavWriter::create(path, SPEC)?;
    for &x in samples {
        ensure!(x == x as i16 as f64, "fixture overflow");
        wav.write_sample(x as i16)?;
    }
    Ok(wav.finalize()?)
}

// Optional comparison with the existing assembly filter. Its pipe accepts
// headerless PCM16. Read a file, so a full stdout pipe cannot block stdin.
fn micro_control(dir: &Path, mix: &[f64]) -> Result<Option<Vec<f64>>> {
    let Some(bin) = env::var_os("STUDIO_MICRO") else {
        return Ok(None);
    };
    let path = dir.join("mix.pcm");
    let pcm: Vec<_> = mix.iter().flat_map(|&v| (v as i16).to_le_bytes()).collect();
    fs::write(&path, pcm)?;
    let res = Command::new(bin)
        .arg(env::var_os("STUDIO_MICRO_WEIGHTS").context("missing STUDIO_MICRO_WEIGHTS")?)
        .stdin(fs::File::open(path)?)
        .output()?;
    ensure!(
        res.status.success() && res.stdout.len() == mix.len() * 2,
        "Micro failed or returned a different length: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let filtered: Vec<_> = res
        .stdout
        .chunks_exact(2)
        .map(|b| f64::from(i16::from_le_bytes([b[0], b[1]])))
        .collect();
    write(&dir.join("micro.wav"), &filtered)?;
    Ok(Some(filtered))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn rms(x: &[f64]) -> f64 {
    (dot(x, x) / x.len() as f64).sqrt()
}

fn fixture(mut voice: Vec<f64>, other: Vec<f64>, other_db: f64) -> Result<[Vec<f64>; 3]> {
    ensure!(voice != other, "supply different readers");
    let n = voice.len().max(other.len() + 2 * RATE + RATE / 5);
    voice.resize(n, 0.0);
    let mut room = vec![0.0; n];
    let mut low = 0.0;
    for (i, sample) in other.iter().enumerate() {
        low += 0.52 * (sample - low);
        // Direct path and four reflections, delayed by 13, 31, 57 and 103 ms.
        for (ms, gain) in [(0, 1.0), (13, 0.6), (31, -0.45), (57, 0.32), (103, 0.2)] {
            room[2 * RATE + i + ms * 16] += gain * low;
        }
    }
    let mut seed = 19_u32;
    let noise = (0..n)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as i32 as f64
        })
        .collect();
    let mut refs = [voice, room, noise];
    for (track, db) in refs.iter_mut().zip([0.0, other_db, -16.0]) {
        let level = rms(track);
        ensure!(level > 0.0, "silent reference");
        let gain = 10_f64.powf(db / 20.0) / level;
        track.iter_mut().for_each(|x| *x *= gain);
    }
    let peak = (0..n)
        .map(|i| refs.iter().map(|r| r[i].abs()).sum::<f64>())
        .fold(0.0, f64::max);
    let gain = (30_000.0 / peak).min(1_700.0);
    refs.iter_mut()
        .flatten()
        .for_each(|x| *x = (*x * gain).round());
    Ok(refs)
}

// One projection across all selected samples, after removing each signal's mean.
fn si_sdr(reference: &[f64], estimate: &[f64], frames: &[bool]) -> f64 {
    let select = |x: &[f64]| {
        let mut y: Vec<f64> = x
            .chunks(FRAME)
            .zip(frames)
            .filter(|(_, keep)| **keep)
            .flat_map(|(f, _)| f.iter().copied())
            .collect();
        let mean = y.iter().sum::<f64>() / y.len() as f64;
        y.iter_mut().for_each(|v| *v -= mean);
        y
    };
    let s = select(reference);
    let y = select(estimate);
    let projected = dot(&s, &y).powi(2) / dot(&s, &s);
    10.0 * (projected / (dot(&y, &y) - projected).max(1e-12)).log10()
}

#[test]
#[ignore = "needs two clean readers, ONNX Runtime and local models"]
fn separate_known_overlap() -> Result<()> {
    let dir = std::path::PathBuf::from(env::var("STUDIO_TEST_DIR")?);
    fs::create_dir_all(&dir)?;
    ensure!(
        dir.read_dir()?.next().is_none(),
        "use an empty STUDIO_TEST_DIR"
    );
    let stress = env::var("STUDIO_EQUAL").as_deref() == Ok("1");
    let other_db = if stress { 0.0 } else { -8.0 };
    eprintln!("Other voice {other_db:+} dB, noise -16 dB relative to target (clip RMS)");
    let refs = fixture(
        read(env::var("STUDIO_TARGET")?)?,
        read(env::var("STUDIO_OTHER")?)?,
        other_db,
    )?;
    let names = ["voice", "others", "noise"];
    for (name, r) in names.iter().zip(&refs) {
        write(&dir.join(format!("ref-{name}.wav")), r)?;
    }
    let n = refs[0].len();
    let mix: Vec<f64> = (0..n).map(|i| refs.iter().map(|r| r[i]).sum()).collect();
    let input = dir.join("mix.wav");
    write(&input, &mix)?;
    let micro = micro_control(&dir, &mix)?;
    let out = dir.join("separated");
    let status = Command::new(env!("CARGO_BIN_EXE_micro-studio"))
        .arg(input)
        .arg(&out)
        .arg(env::var("STUDIO_MODELS")?)
        .status()?;
    ensure!(status.success(), "separation failed ({status})");
    let load = |name: &str| -> Result<Vec<f64>> {
        let y = read(out.join(format!("{name}.wav"))).with_context(|| name.to_owned())?;
        ensure!(y.len() == n, "{name} has the wrong sample count");
        Ok(y)
    };
    let stems = [load("voice")?, load("others")?, load("noise")?];
    ensure!(rms(&load("studio")?) > 0.0, "silent studio render");
    for (i, &x) in mix.iter().enumerate() {
        assert_eq!(stems.iter().map(|s| s[i]).sum::<f64>(), x, "sample {i}");
    }

    // An optimistic broadband control, independent of Micro. Even this control
    // knows the clean target when selecting one least-squares gain per frame.
    let mut oracle = mix.clone();
    for (x, s) in oracle.chunks_mut(FRAME).zip(refs[0].chunks(FRAME)) {
        let gain = (dot(x, s) / dot(x, x).max(1.0)).clamp(0.0, 1.0);
        x.iter_mut().for_each(|v| *v *= gain);
    }
    let thresholds = [0.1 * rms(&refs[0]), 0.1 * rms(&refs[1])];
    let overlap: Vec<bool> = refs[0]
        .chunks(FRAME)
        .zip(refs[1].chunks(FRAME))
        .map(|(a, b)| rms(a) > thresholds[0] && rms(b) > thresholds[1])
        .collect();
    let active = overlap.iter().filter(|&&b| b).count();
    ensure!(
        active >= 50,
        "need at least one second with both voices active"
    );
    eprintln!(
        "Exact reconstruction of {n} samples. Overlap: {active}/{} frames (20 ms, both > -20 dB relative to own RMS).",
        overlap.len()
    );
    let all = vec![true; overlap.len()];
    let mut improved = true;
    for (region, frames) in [("whole", &all), ("overlap", &overlap)] {
        for (i, name) in names.iter().enumerate() {
            let before = si_sdr(&refs[i], &mix, frames);
            let after = si_sdr(&refs[i], &stems[i], frames);
            eprintln!(
                "{region} {name} SI-SDR: {before:.2} to {after:.2} dB ({:+.2})",
                after - before
            );
            if i == 0 {
                improved &= after > before;
                if let Some(control) = &micro {
                    eprintln!(
                        "{region} Micro SI-SDR: {:.2} dB",
                        si_sdr(&refs[i], control, frames)
                    );
                }
                eprintln!(
                    "{region} oracle frame gain: {:.2} dB",
                    si_sdr(&refs[i], &oracle, frames)
                );
            }
        }
    }
    if stress {
        eprintln!("Equal-level diagnostic only. Target improved in both regions: {improved}");
    } else {
        ensure!(
            improved,
            "target SI-SDR must improve over the mixture both overall and during overlap"
        );
    }
    Ok(())
}
