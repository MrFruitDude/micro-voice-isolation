//! Six fixed scenes with known sources. The separator gets only the sum.
use anyhow::{Result, ensure};

pub const MS: usize = 16;
pub const LABELS: [&str; 6] = [
    "Equal levels",
    "Staggered turns",
    "Quiet voice",
    "Noise + echoes",
    "Short turns",
    "No solo turns",
];

pub struct Scene {
    pub mix: Vec<i16>,
    pub refs: Vec<Vec<i16>>,
    pub excerpt_ms: usize,
}

fn rms(samples: &[f64]) -> f64 {
    (samples.iter().map(|x| x * x).sum::<f64>() / samples.len() as f64).sqrt()
}

// Pairs (destination, duration) in milliseconds. Each segment consumes
// fresh source samples in order, with 10 ms ramps at both splice points.
fn turns(scene: usize, n: usize, i: usize) -> Vec<(usize, usize)> {
    match scene {
        0 => vec![(100 + 3600 * i, 3400), (n * 3600 + 300 + 420 * i, 7100)],
        1 => [
            vec![(100, 8800)],
            vec![(4100, 9700)],
            vec![(6000, 4200), (14000, 5100)],
        ][i]
            .clone(),
        2 => vec![
            (100 + 3200 * i, 3000),
            (n * 3200 + 200 + 300 * (n - 1 - i), 7600),
        ],
        3 => vec![
            (100 + 3500 * (n - 1 - i), 3300),
            (n * 3500 + 100 + 520 * i, 7150),
        ],
        4 => vec![
            (100 + 1350 * i, 1200),
            (n * 1350 + 200 + i * 220, 4200),
            (n * 1350 + 5200 + (n - 1 - i) * 1050, 940),
            (n * 2400 + 5500 + i * 160, 3100),
        ],
        5 => vec![(100, 10800)],
        _ => unreachable!(),
    }
}

pub fn fixture(scene: usize, clips: &[Vec<i16>]) -> Result<Scene> {
    let n = clips.len();
    ensure!((2..=3).contains(&n) && scene < 6, "invalid scene");
    let schedule: Vec<_> = (0..n).map(|i| turns(scene, n, i)).collect();
    let end = schedule.iter().flatten().map(|(a, b)| a + b).max().unwrap() + 200;
    let mut tracks = vec![vec![0.; end * MS]; n];
    for (i, (x, y)) in clips.iter().zip(&mut tracks).enumerate() {
        ensure!(x.len() == 16000 * MS, "need 16 s per speaker");
        let mut pos = 0;
        for &(start, duration) in &schedule[i] {
            let len = duration * MS;
            ensure!(pos + len <= 12000 * MS, "reference leakage");
            for (k, &v) in x[pos..pos + len].iter().enumerate() {
                let fade = k.min(len - 1 - k).min(10 * MS) as f64 / (10 * MS) as f64;
                let at = start * MS + k;
                let dry = f64::from(v) * fade;
                y[at] += dry;
                if scene == 3 {
                    y[at + (37 + i * 7) * MS] += 0.34 * dry;
                    y[at + (83 + i * 11) * MS] -= 0.19 * dry;
                }
            }
            pos += len;
        }
        let level = rms(y) * (y.len() as f64 / pos as f64).sqrt();
        ensure!(level > 1., "silent source");
        let gain = if scene == 2 && i + 1 == n {
            10f64.powf(-12. / 20.)
        } else {
            1.
        };
        y.iter_mut().for_each(|v| *v *= gain / level);
    }
    let mut noise = vec![0.; end * MS];
    if scene == 3 {
        let mut seed = 0x7b120526_u32 + n as u32;
        let mut air = 0.;
        for v in &mut noise {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            air += 0.14 * (f64::from(seed as i32) / f64::from(i32::MAX) - air);
            *v = air;
        }
        let clean: Vec<f64> = (0..noise.len())
            .map(|k| tracks.iter().map(|y| y[k]).sum())
            .collect();
        let scale = rms(&clean) / rms(&noise) * 10f64.powf(-15. / 20.);
        noise.iter_mut().for_each(|v| *v *= scale);
    }
    // One common gain leaves headroom even for same-sign peaks. Quantize
    // the references first so the ground truth adds back up in integer PCM.
    let peak = (0..noise.len())
        .map(|k| noise[k].abs() + tracks.iter().map(|y| y[k].abs()).sum::<f64>())
        .fold(0., f64::max);
    let gain = (30000. / peak).min(3400.);
    let refs: Vec<Vec<i16>> = tracks
        .iter()
        .map(|y| y.iter().map(|v| (v * gain).round() as i16).collect())
        .collect();
    let mix = noise
        .iter()
        .enumerate()
        .map(|(k, v)| {
            let total =
                (v * gain).round() as i32 + refs.iter().map(|r| i32::from(r[k])).sum::<i32>();
            i16::try_from(total)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let excerpt_ms = [
        n * 3600 + 1000,
        if n == 2 { 4600 } else { 5850 },
        n * 3200 + 950,
        n * 3500 + 1200,
        n * 1350 + 600,
        3100,
    ][scene];
    Ok(Scene {
        mix,
        refs,
        excerpt_ms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reference_tail_never_enters_mixture() -> Result<()> {
        for n in [2, 3] {
            let x = vec![vec![750; 16000 * MS]; n];
            let mut y = x.clone();
            for track in &mut y {
                track[12000 * MS..].fill(-32768);
            }
            for scene in 0..6 {
                let a = fixture(scene, &x)?;
                let b = fixture(scene, &y)?;
                assert_eq!(a.mix, b.mix);
                assert_eq!(a.refs, b.refs);
                assert!((a.excerpt_ms + 3500) * MS <= a.mix.len());
                assert!(a.mix.iter().all(|s| s.unsigned_abs() < 32767));
            }
        }
        Ok(())
    }
}
