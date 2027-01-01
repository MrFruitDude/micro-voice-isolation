//! One assignment per recording. Gains subtract the mixture's SI-SDR on
//! exactly the same samples. A missing estimate scores -60 dB, not a skipped row.

use anyhow::{Result, ensure};

const FRAME: usize = 320; // 20 ms at 16 kHz

#[derive(Debug)]
pub struct Report {
    pub speakers: Vec<Speaker>,
    pub mismatches: usize,
    pub extra_db: f64,
}

#[derive(Debug)]
pub struct Speaker {
    pub output: Option<usize>,
    pub whole: f64,
    pub whole_gain: f64,
    pub overlap: Option<f64>,
    pub overlap_gain: Option<f64>,
    pub overlap_ms: usize,
    pub triple_gain: Option<f64>,
    pub solo_leak_db: Option<f64>,
    pub retention_db: Option<f64>,
}

fn energy(x: &[i16]) -> f64 {
    x.iter().map(|&v| f64::from(v).powi(2)).sum()
}

fn db(signal: f64, reference: f64) -> f64 {
    if signal == 0. {
        return -60.;
    }
    (10. * (signal / reference).log10()).clamp(-60., 60.)
}

// Accumulate across all selected frames before removing the two means.
// Squared correlation is the fraction of energy in the SI-SDR projection.
#[derive(Default)]
struct Pair {
    n: usize,
    x: f64,
    y: f64,
    xx: f64,
    yy: f64,
    xy: f64,
}

impl Pair {
    fn add(&mut self, reference: &[i16], estimate: &[i16]) {
        self.n += reference.len();
        for (&x, &y) in reference.iter().zip(estimate) {
            let (x, y) = (f64::from(x), f64::from(y));
            self.x += x;
            self.y += y;
            self.xx += x * x;
            self.yy += y * y;
            self.xy += x * y;
        }
    }

    fn r2(&self) -> f64 {
        let n = self.n as f64;
        if n == 0. || self.xx <= self.x * self.x / n || self.yy <= self.y * self.y / n {
            return 0.;
        }
        let cov = self.xy - self.x * self.y / n;
        (cov.powi(2) / ((self.xx - self.x * self.x / n) * (self.yy - self.y * self.y / n)))
            .clamp(0., 1.)
    }
}

fn correlation(reference: &[i16], estimate: &[i16]) -> f64 {
    let mut pair = Pair::default();
    pair.add(reference, estimate);
    pair.r2()
}

fn si_sdr(r2: f64) -> f64 {
    db(r2, 1. - r2)
}

// Rectangular Hungarian assignment. Minimize 1 - r², padding a shortage of
// outputs with zero-correlation columns. Index 0 is the temporary free column.
fn assign(scores: &[Vec<f64>], outputs: usize) -> Vec<Option<usize>> {
    let cols = scores.len().max(outputs);
    let mut row_cost = vec![0.; scores.len() + 1];
    let mut col_cost = vec![0.; cols + 1];
    let mut owner = vec![0; cols + 1];
    let mut previous = vec![0; cols + 1];
    for row in 1..=scores.len() {
        owner[0] = row;
        let mut column = 0;
        let mut seen = vec![false; cols + 1];
        let mut slack = vec![f64::INFINITY; cols + 1];
        while owner[column] != 0 {
            seen[column] = true;
            let i = owner[column];
            let (mut delta, mut next) = (f64::INFINITY, 0);
            for j in 1..=cols {
                if seen[j] {
                    continue;
                }
                let weight = scores[i - 1].get(j - 1).copied().unwrap_or(0.);
                let cost = 1. - weight - row_cost[i] - col_cost[j];
                if cost < slack[j] {
                    slack[j] = cost;
                    previous[j] = column;
                }
                if slack[j] < delta {
                    delta = slack[j];
                    next = j;
                }
            }
            for j in 0..=cols {
                if seen[j] {
                    row_cost[owner[j]] += delta;
                    col_cost[j] -= delta;
                } else {
                    slack[j] -= delta;
                }
            }
            column = next;
        }
        while column != 0 {
            owner[column] = owner[previous[column]];
            column = previous[column];
        }
    }
    let mut map = vec![None; scores.len()];
    for (j, &i) in owner.iter().skip(1).take(outputs).enumerate() {
        if i != 0 {
            map[i - 1] = Some(j);
        }
    }
    map
}

#[derive(Default)]
struct Region {
    input: Pair,
    output: Pair,
}

impl Region {
    fn scores(&self) -> Option<(f64, f64)> {
        let after = si_sdr(self.output.r2());
        (self.input.n > 0).then(|| (after, after - si_sdr(self.input.r2())))
    }
}

pub fn score(
    refs: &[Vec<i16>],
    mix: &[i16],
    outputs: &[Vec<i16>],
    remainder: &[i16],
) -> Result<Report> {
    ensure!(!mix.is_empty(), "empty mixture");
    ensure!(
        remainder.len() == mix.len() && refs.iter().chain(outputs).all(|x| x.len() == mix.len()),
        "all references and outputs must match the mixture length"
    );
    let mismatches = mix
        .iter()
        .enumerate()
        .filter(|&(k, &x)| {
            let sum = outputs.iter().map(|y| i64::from(y[k])).sum::<i64>();
            sum + i64::from(remainder[k]) != i64::from(x)
        })
        .count();
    let weights: Vec<Vec<_>> = refs
        .iter()
        .map(|s| outputs.iter().map(|y| correlation(s, y)).collect())
        .collect();
    let map = assign(&weights, outputs.len());
    let extra = outputs
        .iter()
        .enumerate()
        .filter(|(j, _)| !map.contains(&Some(*j)))
        .map(|(_, y)| energy(y))
        .sum();
    let extra_db = db(extra, energy(mix));

    // Voice active above 10% of its own full-recording RMS. Include a partial
    // last frame, weighted by its actual length in every metric.
    let mut counts = vec![0usize; mix.len().div_ceil(FRAME)];
    let active: Vec<Vec<_>> = refs
        .iter()
        .map(|s| {
            let threshold = 0.01 * energy(s) / s.len() as f64;
            s.chunks(FRAME)
                .zip(&mut counts)
                .map(|(frame, count)| {
                    let on = energy(frame) > threshold * frame.len() as f64;
                    *count += usize::from(on);
                    on
                })
                .collect()
        })
        .collect();
    let mut speakers = Vec::with_capacity(refs.len());
    for (i, s) in refs.iter().enumerate() {
        let output = map[i];
        let whole = si_sdr(output.map_or(0., |j| weights[i][j]));
        let whole_gain = whole - si_sdr(correlation(s, mix));
        let (mut overlap, mut triple) = (Region::default(), Region::default());
        let (mut solo, mut own, mut wrong) = (0., 0., 0.);
        for (k, frame) in s.chunks(FRAME).enumerate() {
            if !active[i][k] {
                continue;
            }
            let start = k * FRAME;
            let range = start..start + frame.len();
            if counts[k] == 1 {
                solo += energy(frame);
                for (j, y) in outputs.iter().enumerate() {
                    let power = energy(&y[range.clone()]);
                    if Some(j) == output {
                        own += power;
                    } else {
                        wrong += power;
                    }
                }
            } else {
                for region in [&mut overlap, &mut triple].into_iter().take(counts[k] - 1) {
                    region.input.add(frame, &mix[range.clone()]);
                    if let Some(j) = output {
                        region.output.add(frame, &outputs[j][range.clone()]);
                    }
                }
            }
        }
        let overlap_ms = (overlap.input.n + 8) / 16;
        let (overlap, overlap_gain) = overlap.scores().unzip();
        speakers.push(Speaker {
            output,
            whole,
            whole_gain,
            overlap,
            overlap_gain,
            overlap_ms,
            triple_gain: triple.scores().map(|(_, gain)| gain),
            solo_leak_db: (solo > 0.).then(|| db(wrong, solo)),
            retention_db: (solo > 0.).then(|| db(own, solo)),
        });
    }
    Ok(Report {
        speakers,
        mismatches,
        extra_db,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Orthogonal zero-mean square waves. Active wherever their bit is set.
    fn fixture(masks: &[u8]) -> (Vec<Vec<i16>>, Vec<i16>) {
        let sources: Vec<Vec<i16>> = (0..3)
            .map(|i| {
                (0..masks.len() * FRAME)
                    .map(|k| {
                        if masks[k / FRAME] & (1 << i) == 0 {
                            0
                        } else if k & (1 << i) == 0 {
                            100
                        } else {
                            -100
                        }
                    })
                    .collect()
            })
            .collect();
        let mix = (0..sources[0].len())
            .map(|k| sources.iter().map(|s| s[k]).sum())
            .collect();
        (sources, mix)
    }

    #[test]
    fn identity_and_fixed_permutation() -> Result<()> {
        let (refs, mix) = fixture(&[1, 2, 4, 3, 7]);
        let mut tracks = refs.clone();
        tracks.swap(0, 2);
        let r = score(&refs, &mix, &tracks, &vec![0; mix.len()])?;
        assert_eq!(r.mismatches, 0);
        assert_eq!(r.extra_db, -60.);
        for (i, s) in r.speakers.iter().enumerate() {
            assert_eq!(s.output, Some(2 - i));
            assert_eq!(s.whole, 60.);
            assert_eq!(s.overlap, Some(60.));
            assert_eq!(s.overlap_ms, if i == 2 { 20 } else { 40 });
            assert!((s.triple_gain.unwrap() - 63.0103).abs() < 0.001);
            assert_eq!(s.retention_db, Some(0.));
            assert_eq!(s.solo_leak_db, Some(-60.));
        }
        Ok(())
    }

    #[test]
    fn mid_recording_swap_is_not_reassigned() -> Result<()> {
        let (refs, mix) = fixture(&[7, 7]);
        let mut tracks = refs.clone();
        let (first, rest) = tracks.split_at_mut(1);
        first[0][FRAME..].swap_with_slice(&mut rest[0][FRAME..]);
        let r = score(&refs, &mix, &tracks, &vec![0; mix.len()])?;
        assert_eq!(r.mismatches, 0);
        assert!((r.speakers[0].whole + 4.7712).abs() < 0.001);
        assert_eq!(r.speakers[1].retention_db, None);
        Ok(())
    }

    #[test]
    fn missing_and_silent_outputs_are_penalized() -> Result<()> {
        let (refs, mix) = fixture(&[1, 2, 4, 7]);
        let silence = vec![0; mix.len()];
        for tracks in [
            vec![],
            vec![refs[2].clone()],
            vec![refs[2].clone(), silence.clone()],
        ] {
            let r = score(&refs, &mix, &tracks, &silence)?;
            assert_eq!(
                r.speakers.iter().filter(|s| s.output.is_some()).count(),
                tracks.len()
            );
            for s in &r.speakers[..2] {
                assert_eq!(s.whole, -60.);
                assert_eq!(s.overlap, Some(-60.));
                assert_eq!(s.retention_db, Some(-60.));
            }
            if !tracks.is_empty() {
                assert_eq!(r.speakers[2].output, Some(0));
            }
        }
        Ok(())
    }

    #[test]
    fn extra_track_leaks_and_pcm_mismatch_is_counted() -> Result<()> {
        let (mut refs, _) = fixture(&[1]);
        refs.truncate(1);
        let mix = &refs[0];
        let tracks = vec![mix.clone(), mix.iter().map(|v| v / 2).collect()];
        let mut remainder: Vec<_> = tracks[1].iter().map(|v| -v).collect();
        remainder[0] += 1;
        let r = score(&refs, mix, &tracks, &remainder)?;
        assert_eq!(r.mismatches, 1);
        assert!((r.extra_db + 6.0206).abs() < 0.001);
        assert_eq!(r.speakers[0].solo_leak_db, Some(r.extra_db));
        assert_eq!(r.speakers[0].overlap, None);
        assert_eq!(r.speakers[0].overlap_ms, 0);
        assert!(score(&refs, mix, &tracks, &[]).is_err());
        Ok(())
    }
}
