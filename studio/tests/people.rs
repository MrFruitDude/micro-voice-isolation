//! Opt-in 25.2 s listening test. STUDIO_{A,B,C}: different readers (11-12.5 s
//! recommended). STUDIO_REF_{A,B,C}: other words by those same readers.
//! STUDIO_AUTO also checks automatic enrollment on this exact mixture.

use anyhow::{Context, Result, ensure};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

const MS: usize = 16; // samples at 16 kHz
const FRAME: usize = 20 * MS;
const N: usize = 25_200 * MS;
const INTRO: [usize; 3] = [80, 3200, 6330];
const SPEC: WavSpec = WavSpec {
    channels: 1,
    sample_rate: 16_000,
    bits_per_sample: 16,
    sample_format: SampleFormat::Int,
};
type Track = Vec<f64>; // integer PCM units after rendering

fn read(path: &Path) -> Result<Track> {
    let mut wav = WavReader::open(path).with_context(|| path.display().to_string())?;
    ensure!(
        wav.spec() == SPEC,
        "expected mono 16 kHz PCM16 in {}",
        path.display()
    );
    Ok(wav
        .samples::<i16>()
        .map(|x| x.map(f64::from))
        .collect::<Result<_, _>>()?)
}

fn write(path: &Path, x: &[f64]) -> Result<()> {
    let mut wav = WavWriter::create(path, SPEC)?;
    for &v in x {
        ensure!(v == v as i16 as f64, "fixture overflow");
        wav.write_sample(v as i16)?;
    }
    Ok(wav.finalize()?)
}

fn power(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64
}

// Find a quiet boundary, then ease 10 ms on each side to avoid clicks.
fn cut(x: &[f64], from_ms: usize, to_ms: usize) -> usize {
    let energy = |&ms: &usize| power(&x[(ms - 15) * MS..(ms + 15) * MS]);
    (from_ms..=to_ms)
        .min_by(|a, b| energy(a).total_cmp(&energy(b)))
        .unwrap()
        * MS
}

fn place(dst: &mut [f64], ms: usize, x: &[f64]) {
    for (i, &v) in x.iter().enumerate() {
        let ramp = i.min(x.len() - 1 - i).min(10 * MS) as f64 / (10 * MS) as f64;
        dst[ms * MS + i] = v * ramp;
    }
}

fn fixture(inputs: &[Track; 3]) -> Result<[Track; 4]> {
    let mut refs = std::array::from_fn(|_| vec![0.; N]);
    // Solo A,B,C, pause, then AB, ABC, BC, AC. No material is repeated.
    for (i, x) in inputs.iter().enumerate() {
        ensure!(
            x.len() >= 11_000 * MS,
            "speaker {} needs at least 11 s",
            i + 1
        );
        let end = if x.len() <= 12_500 * MS {
            x.len()
        } else {
            cut(x, 12_000, 12_480)
        };
        let intro = cut(x, 2520, 2980);
        let mid = if i == 0 { cut(x, 9250, 9750) } else { end };
        place(&mut refs[i], INTRO[i], &x[..intro]);
        place(&mut refs[i], [10100, 11400, 14500][i], &x[intro..mid]);
        if i == 0 {
            place(&mut refs[i], 21600, &x[mid..end]);
        }
        let level = power(&x[..end]).sqrt();
        ensure!(level > 0., "silent reader");
        refs[i].iter_mut().for_each(|v| *v /= level);
    }
    // Low, steady air noise, faded to digital silence from 9.50 to 9.95 s.
    let (mut seed, mut air) = (46_u32, 0.);
    for (i, x) in refs[3].iter_mut().enumerate() {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        air += 0.11 * (seed as i32 as f64 / i32::MAX as f64 - air);
        let gap = (9500 * MS).saturating_sub(i) + i.saturating_sub(9950 * MS);
        *x = air * gap.min(i).min(N - 1 - i).min(40 * MS) as f64 / (40 * MS) as f64;
    }
    let noise_gain = 10_f64.powf(-32. / 20.) / power(&refs[3]).sqrt();
    refs[3].iter_mut().for_each(|v| *v *= noise_gain);
    let peak = (0..N)
        .map(|i| refs.iter().map(|r| r[i].abs()).sum::<f64>())
        .fold(0., f64::max);
    let gain = (30_000. / peak).min(3000.);
    refs.iter_mut()
        .flatten()
        .for_each(|v| *v = (*v * gain).round());
    Ok(refs)
}

// Squared correlation is the zero-mean SI-SDR projection's share of energy.
// Pool all selected samples first, with one scale per region, never per frame.
fn correlation(s: &[f64], y: &[f64], keep: &[bool]) -> f64 {
    let (mut ss, mut yy, mut sy, mut u, mut v, mut n) = (0., 0., 0., 0., 0., 0.);
    for ((a, b), &include) in s.chunks(FRAME).zip(y.chunks(FRAME)).zip(keep) {
        if !include {
            continue;
        }
        n += a.len() as f64;
        for (&x, &z) in a.iter().zip(b) {
            ss += x * x;
            yy += z * z;
            sy += x * z;
            u += x;
            v += z;
        }
    }
    if n == 0. || ss <= u * u / n || yy <= v * v / n {
        return 0.;
    }
    ((sy - u * v / n).powi(2) / ((ss - u * u / n) * (yy - v * v / n))).clamp(0., 1.)
}

fn db(ratio: f64) -> f64 {
    10. * ratio.log10()
}

fn score(s: &[f64], y: &[f64], frames: &[bool]) -> f64 {
    let r = correlation(s, y, frames);
    db(r / (1. - r))
}

fn evaluate(out: &Path, refs: &[Track; 4], mix: &[f64], auto: bool) -> Result<()> {
    ensure!(
        !out.join("speaker-4.wav").exists(),
        "more than three speakers reported"
    );
    let load = |name: &str| -> Result<Track> {
        let x = read(&out.join(format!("{name}.wav")))?;
        ensure!(
            x.len() == N,
            "{name} has {} samples instead of {N}",
            x.len()
        );
        Ok(x)
    };
    let tracks = [load("speaker-1")?, load("speaker-2")?, load("speaker-3")?];
    let noise = load("noise")?;
    let mismatches = (0..N)
        .filter(|&i| noise[i] + tracks.iter().map(|y| y[i]).sum::<f64>() != mix[i])
        .count();
    let original = load("original")? == mix;
    let player = out
        .join("listen.html")
        .metadata()
        .is_ok_and(|m| m.len() > 0);
    eprintln!(
        "PCM mismatches {mismatches}/{N}, original matches {original}, player present {player}"
    );
    let mut ok = mismatches == 0 && original && player;
    let all = vec![true; N / FRAME];
    let mut map = [0, 1, 2];
    if auto {
        // Resolve arbitrary output labels once. No reassignment at speaker changes.
        let scores: [[f64; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| correlation(&refs[i], &tracks[j], &all))
        });
        let total = |p: [usize; 3]| (0..3).map(|i| scores[i][p[i]]).sum::<f64>();
        for p in [[0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
            if total(p) > total(map) {
                map = p;
            }
        }
    }
    eprintln!(
        "A, B, C assigned to speaker tracks {:?} for the entire recording",
        map.map(|i| i + 1)
    );
    // A 20 ms frame is active above -20 dB relative to that reader's full-track RMS.
    let active: [Vec<bool>; 3] = std::array::from_fn(|i| {
        let threshold = 0.01 * power(&refs[i]);
        refs[i]
            .chunks(FRAME)
            .map(|frame| power(frame) > threshold)
            .collect()
    });
    let count: Vec<_> = (0..all.len())
        .map(|k| active.iter().filter(|a| a[k]).count())
        .collect();
    for (i, name) in ["A", "B", "C"].iter().enumerate() {
        let y = &tracks[map[i]];
        let solo = INTRO[i] * MS..(INTRO[i] + 3000) * MS;
        let clean = power(&refs[i][solo.clone()]);
        let wrong: f64 = (0..3)
            .filter(|&j| j != map[i])
            .map(|j| power(&tracks[j][solo.clone()]))
            .sum();
        let own = power(&y[solo]);
        eprintln!(
            "{name} solo intro vs reference: own {:+.2} dB, other two tracks combined {:+.2} dB",
            db(own / clean),
            db(wrong / clean)
        );
        ok &= clean > 0. && own > wrong;
        let overlap: Vec<_> = (0..all.len())
            .map(|k| active[i][k] && count[k] >= 2)
            .collect();
        let triple: Vec<_> = count.iter().map(|&c| c == 3).collect();
        for (region, mask) in [("whole", &all), ("overlap", &overlap), ("triple", &triple)] {
            let frames = mask.iter().filter(|&&b| b).count();
            let before = score(&refs[i], mix, mask);
            let after = score(&refs[i], y, mask);
            eprintln!(
                "{name} {region} ({frames} frames) SI-SDR {before:.2} to {after:.2} dB ({:+.2})",
                after - before
            );
            ok &= frames > 0 && after.is_finite() && (region == "triple" || after > before);
        }
    }
    ensure!(
        ok,
        "check PCM identity, player, solo routing, overlap coverage and whole/overlap improvement above"
    );
    Ok(())
}

#[test]
#[ignore = "needs six local speech clips, ONNX Runtime and models"]
fn separate_people() -> Result<()> {
    let path = |key: &str| {
        env::var_os(key)
            .map(PathBuf::from)
            .with_context(|| format!("set {key}"))
    };
    let dir = path("STUDIO_TEST_DIR")?;
    fs::create_dir_all(&dir)?;
    ensure!(
        dir.read_dir()?.next().is_none(),
        "use an empty STUDIO_TEST_DIR"
    );
    let models = path("STUDIO_MODELS")?;
    let input = [
        read(&path("STUDIO_A")?)?,
        read(&path("STUDIO_B")?)?,
        read(&path("STUDIO_C")?)?,
    ];
    let enroll = [
        path("STUDIO_REF_A")?,
        path("STUDIO_REF_B")?,
        path("STUDIO_REF_C")?,
    ];
    for i in 0..3 {
        let sample = read(&enroll[i])?;
        ensure!(
            power(&sample) > 0. && !input.contains(&sample),
            "use independent enrollment speech"
        );
        ensure!(
            !input[..i].contains(&input[i]) && !enroll[..i].contains(&enroll[i]),
            "duplicate speaker input"
        );
    }
    let refs = fixture(&input)?;
    let mix: Track = (0..N).map(|i| refs.iter().map(|r| r[i]).sum()).collect();
    for (name, r) in ["a", "b", "c", "noise"].iter().zip(&refs) {
        write(&dir.join(format!("ref-{name}.wav")), r)?;
    }
    write(&dir.join("mix.wav"), &mix)?;
    let mut failures = Vec::new();
    for auto in [false, true] {
        if auto && env::var_os("STUDIO_AUTO").is_none() {
            continue;
        }
        let mode = if auto { "auto" } else { "explicit" };
        eprintln!("Testing {mode} enrollment");
        let out = dir.join(mode);
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_micro-studio"));
        cmd.arg("speakers")
            .arg(dir.join("mix.wav"))
            .arg(&out)
            .arg(&models);
        if auto {
            cmd.arg("auto");
        } else {
            cmd.args(&enroll);
        }
        let result = (|| -> Result<()> {
            let status = cmd.status()?;
            ensure!(status.success(), "CLI failed ({status})");
            evaluate(&out, &refs, &mix, auto)
        })();
        if let Err(e) = result {
            failures.push(format!("{mode}: {e:#}"));
        }
    }
    ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}
