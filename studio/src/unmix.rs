//! Separate simultaneous voices first, then match the unordered outputs to
//! the same set of reference voices in every window. Uses exact optimal
//! bipartite assignment, iterative 3+ speaker peeling with cyclic 2-speaker
//! refinement, joint multi-source least-squares alignment, and interior
//! crossfading across 50%-overlapped windows.
use crate::{
    RATE,
    diarize::{GRID_FRAME, MixTimeline, WindowKind},
    discover::{Encoder, SpeakerProfile, cosine},
    separate::resolve_model,
};
use anyhow::{Context, Result, ensure};
use ort::{
    environment::Environment,
    session::{Session, builder::AutoDevicePolicy},
    value::TensorRef,
};
use std::{f32::consts::PI, ops::Range, path::Path};

pub(crate) const BLOCK: usize = 4 * RATE;
pub(crate) const STRIDE: usize = 2 * RATE;
const FRAME: usize = RATE / 50;

pub(crate) struct CachedWindow {
    pub range: Range<usize>,
    pub pair: [Vec<f32>; 2],
}

pub(crate) fn windows(len: usize) -> Vec<Range<usize>> {
    if len <= BLOCK {
        return vec![0..len];
    }
    let mut list = Vec::new();
    let mut offset = 0;
    loop {
        let end = offset + BLOCK;
        if end >= len {
            if list.last().is_none_or(|r: &Range<usize>| r.end < len) {
                list.push(len - BLOCK..len);
            }
            break;
        }
        list.push(offset..end);
        offset += STRIDE;
    }
    list
}

pub(crate) fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&v, &w)| f64::from(v) * f64::from(w))
        .sum()
}

fn solve_linear(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let (pivot_row, pivot_val) = (col..n)
            .map(|r| (r, a[r][col].abs()))
            .max_by(|x, y| x.1.total_cmp(&y.1))?;
        if pivot_val < 1e-24 || !pivot_val.is_finite() {
            return None;
        }
        a.swap(col, pivot_row);
        b.swap(col, pivot_row);
        let diag = a[col][col];
        for r in (col + 1)..n {
            let factor = a[r][col] / diag;
            a[r][col] = 0.0;
            for c in (col + 1)..n {
                a[r][c] -= factor * a[col][c];
            }
            b[r] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i][j] * x[j];
        }
        x[i] = sum / a[i][i];
        if !x[i].is_finite() {
            return None;
        }
    }
    Some(x)
}

// The separator has arbitrary scale and polarity. Solve the joint N-variable
// least-squares problem together, damping nearly collinear predictions and
// preventing large opposing copies from amplifying noise or bleed.
pub(crate) fn align_n(x: &[f32], streams: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let n = streams.len();
    if n == 0 {
        return Vec::new();
    }
    let ex = dot(x, x);
    if ex < 1e-16 {
        return vec![vec![0.0; x.len()]; n];
    }
    let mut gram = vec![vec![0.0; n]; n];
    let mut rhs = vec![0.0; n];
    let mut trace = 0.0;
    for i in 0..n {
        rhs[i] = dot(&streams[i], x);
        for j in i..n {
            let v = dot(&streams[i], &streams[j]);
            gram[i][j] = v;
            gram[j][i] = v;
        }
        trace += gram[i][i];
    }
    if trace < 1e-16 {
        return vec![vec![0.0; x.len()]; n];
    }

    let solve_with_reg = |reg_scale: f64| -> Option<Vec<f64>> {
        let reg = trace * reg_scale + 1e-16;
        let mut a = gram.clone();
        for i in 0..n {
            a[i][i] += reg;
        }
        let g = solve_linear(a, rhs.clone())?;
        let energy_sum: f64 = g
            .iter()
            .enumerate()
            .map(|(i, &gi)| gi * gi * gram[i][i])
            .sum();
        if energy_sum <= 1.5 * ex {
            Some(g)
        } else {
            None
        }
    };

    let gains = solve_with_reg(1e-5)
        .or_else(|| solve_with_reg(1e-2))
        .unwrap_or_else(|| {
            let reg = trace * 1e-5 + 1e-16;
            let best_i = (0..n)
                .max_by(|&i, &j| {
                    let si = rhs[i] * rhs[i] / (gram[i][i] + reg);
                    let sj = rhs[j] * rhs[j] / (gram[j][j] + reg);
                    si.total_cmp(&sj)
                })
                .unwrap_or(0);
            let mut g = vec![0.0; n];
            g[best_i] = rhs[best_i] / (gram[best_i][best_i] + reg);
            g
        });

    streams
        .iter()
        .zip(gains)
        .map(|(s, g)| s.iter().map(|&v| v * g as f32).collect())
        .collect()
}

fn align(x: &[f32], a: &[f32], b: &[f32]) -> [Vec<f32>; 2] {
    let aa = dot(a, a);
    let ab = dot(a, b);
    let bb = dot(b, b);
    let ax = dot(a, x);
    let bx = dot(b, x);
    let reg = (aa + bb) * 1e-5 + 1e-16;
    let det = (aa + reg) * (bb + reg) - ab * ab;
    let mut ga = (ax * (bb + reg) - bx * ab) / det;
    let mut gb = (bx * (aa + reg) - ax * ab) / det;
    if ga * ga * aa + gb * gb * bb > 1.5 * dot(x, x) {
        if ax * ax * (bb + reg) >= bx * bx * (aa + reg) {
            ga = ax / (aa + reg);
            gb = 0.;
        } else {
            gb = bx / (bb + reg);
            ga = 0.;
        }
    }
    [
        a.iter().map(|v| v * ga as f32).collect(),
        b.iter().map(|v| v * gb as f32).collect(),
    ]
}

pub(crate) fn pair(model: &mut Session, x: &[f32]) -> Result<[Vec<f32>; 2]> {
    let rms = (dot(x, x) / x.len().max(1) as f64).sqrt() as f32;
    if rms < 1e-6 {
        return Ok([vec![0.; x.len()], vec![0.; x.len()]]);
    }
    let y: Vec<_> = x.iter().map(|v| v * (0.1 / rms)).collect();
    let out = model.run(ort::inputs![
        "mix" => TensorRef::from_array_view(([1, x.len()], &y[..]))?,
    ])?;
    let separated = out[0].try_extract_tensor::<f32>()?.1;
    ensure!(
        separated.len() == 2 * x.len() && separated.iter().all(|s| s.is_finite()),
        "invalid MossFormer output"
    );
    let (a, b) = separated.split_at(x.len());
    Ok(align(x, a, b))
}

pub(crate) fn separator(env: &Environment, models: &Path) -> ort::Result<Session> {
    let moss_path = resolve_model(
        models,
        "mossformer2_int8_matmul.onnx",
        "mossformer2-ss-16k.onnx",
    );
    Session::builder(env)?
        .with_auto_device(AutoDevicePolicy::PreferCPU)?
        .with_intra_threads(6)?
        .with_inter_threads(1)?
        .with_memory_pattern(false)?
        .commit_from_file(moss_path)
}

// Exact maximum-weight partial injective assignment between S streams and K speakers
// (S <= 4, K <= 16). By pigeonhole, each stream only ever needs its top S speakers
// above `floor`, keeping exact search instant even at K = 16.
pub(crate) fn optimal_assign(scores: &[Vec<f32>], floor: f32) -> Vec<Option<usize>> {
    let s_count = scores.len();
    let k_count = scores.first().map_or(0, Vec::len);
    if s_count == 0 || k_count == 0 {
        return vec![None; s_count];
    }
    let cands: Vec<Vec<(usize, f32)>> = scores
        .iter()
        .map(|row| {
            let mut v: Vec<(usize, f32)> = row
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, sc)| sc > floor)
                .collect();
            v.sort_by(|a, b| b.1.total_cmp(&a.1));
            v.truncate(s_count);
            v
        })
        .collect();

    let mut best_weight = -1.0f32;
    let mut best_map = vec![None; s_count];
    let mut cur_map = vec![None; s_count];
    let mut used = vec![false; k_count];

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        s: usize,
        cands: &[Vec<(usize, f32)>],
        floor: f32,
        cur_weight: f32,
        used: &mut [bool],
        cur_map: &mut [Option<usize>],
        best_weight: &mut f32,
        best_map: &mut [Option<usize>],
    ) {
        if s == cands.len() {
            if cur_weight > *best_weight {
                *best_weight = cur_weight;
                best_map.copy_from_slice(cur_map);
            }
            return;
        }
        // Option 1: leave stream s unmatched.
        cur_map[s] = None;
        dfs(
            s + 1,
            cands,
            floor,
            cur_weight,
            used,
            cur_map,
            best_weight,
            best_map,
        );
        // Option 2: assign stream s to an unused candidate speaker k above floor.
        for &(k, score) in &cands[s] {
            if !used[k] {
                used[k] = true;
                cur_map[s] = Some(k);
                dfs(
                    s + 1,
                    cands,
                    floor,
                    cur_weight + (score - floor),
                    used,
                    cur_map,
                    best_weight,
                    best_map,
                );
                used[k] = false;
            }
        }
    }

    dfs(
        0,
        &cands,
        floor,
        0.0,
        &mut used,
        &mut cur_map,
        &mut best_weight,
        &mut best_map,
    );
    best_map
}

// Optimal bipartite matching, followed by solo over-split reclaim: if an
// unmatched stream clearly matches an already-assigned speaker (and does NOT
// match any other speaker), return it to that speaker rather than dropping it.
fn assign_with_reclaim(scores: &[Vec<f32>], floor: f32, reclaim: f32) -> Vec<Option<usize>> {
    let mut map = optimal_assign(scores, floor);
    for (s, slot) in map.iter_mut().enumerate() {
        if slot.is_some() || scores[s].is_empty() {
            continue;
        }
        let mut ranked: Vec<(usize, f32)> = scores[s].iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let (top_k, top_val) = ranked[0];
        let second_val = ranked.get(1).map_or(-1.0, |x| x.1);
        if top_val >= reclaim && top_val - second_val >= 0.25 {
            *slot = Some(top_k);
        }
    }
    map
}

fn top_two(scores: &[f32]) -> (usize, f32, f32) {
    let mut best_k = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    let mut second_v = f32::NEG_INFINITY;
    for (k, &v) in scores.iter().enumerate() {
        if v > best_v {
            second_v = best_v;
            best_v = v;
            best_k = k;
        } else if v > second_v {
            second_v = v;
        }
    }
    if !best_v.is_finite() {
        best_v = 0.0;
    }
    if !second_v.is_finite() {
        second_v = -1.0;
    }
    (best_k, best_v, second_v)
}

/// Partition `x` across sequential non-overlapping turn segments assigned to
/// `owners`, using smooth Hann crossfades at speaker boundaries so every sample
/// sums cleanly to `x` without clicks.
fn route_turn_segments(
    x: &[f32],
    segs: &[Range<usize>],
    owners: &[usize],
    k_count: usize,
) -> Vec<Vec<f32>> {
    let n = x.len();
    let mut block = vec![vec![0.0f32; n]; k_count];
    if segs.is_empty() || segs.len() != owners.len() || n == 0 {
        return block;
    }

    // Choose split boundaries at the quietest point between consecutive turns.
    let m = segs.len();
    let mut mids = Vec::with_capacity(m.saturating_sub(1));
    let win = (RATE * 4 / 100).max(160); // 40 ms energy window
    for i in 0..m - 1 {
        let lo = segs[i].end.min(n);
        let hi = segs[i + 1].start.min(n).max(lo);
        let mid = if hi > lo + win {
            let mut best_pos = (lo + hi) / 2;
            let mut best_e = f64::INFINITY;
            for pos in (lo..=hi).step_by(RATE / 100) {
                let a = pos.saturating_sub(win / 2).max(lo);
                let b = (pos + win / 2).min(hi);
                if b > a {
                    let e = dot(&x[a..b], &x[a..b]) / (b - a) as f64;
                    if e < best_e {
                        best_e = e;
                        best_pos = pos;
                    }
                }
            }
            best_pos
        } else {
            (lo + hi) / 2
        };
        mids.push(mid);
    }

    // Build contiguous ownership intervals covering [0..n].
    let mut starts = vec![0usize; m];
    let mut ends = vec![n; m];
    for i in 0..m - 1 {
        ends[i] = mids[i];
        starts[i + 1] = mids[i];
    }

    // Compute per-boundary fade half-widths (up to 25 ms each side, non-overlapping).
    let max_half = RATE * 25 / 1000; // 400 samples = 25 ms
    let mut fade_half = vec![0usize; m.saturating_sub(1)];
    for i in 0..m - 1 {
        if owners[i] != owners[i + 1] {
            let left_avail = (ends[i] - starts[i]) / 2;
            let right_avail = (ends[i + 1] - starts[i + 1]) / 2;
            fade_half[i] = max_half.min(left_avail).min(right_avail);
        }
    }

    for i in 0..m {
        let k = owners[i];
        let s = starts[i];
        let e = ends[i];
        let left_fade = if i > 0 { fade_half[i - 1] } else { 0 };
        let right_fade = if i + 1 < m { fade_half[i] } else { 0 };
        let core_s = (s + left_fade).min(e);
        let core_e = e.saturating_sub(right_fade).max(core_s);
        for pos in core_s..core_e {
            block[k][pos] += x[pos];
        }
    }

    for i in 0..m - 1 {
        let half = fade_half[i];
        if half == 0 {
            continue;
        }
        let mid = mids[i];
        let f0 = mid - half;
        let f1 = mid + half;
        let span = (f1 - f0) as f32;
        let k_a = owners[i];
        let k_b = owners[i + 1];
        for pos in f0..f1 {
            let t = (pos - f0) as f32 / span;
            let alpha = 0.5 - 0.5 * (PI * t).cos();
            block[k_a][pos] += x[pos] * (1.0 - alpha);
            block[k_b][pos] += x[pos] * alpha;
        }
    }

    block
}

fn best(scores: &[f32]) -> (usize, f32) {
    let (k, v, _) = top_two(scores);
    (k, v)
}

fn residual_vec(x: &[f32], subtract: &[&[f32]]) -> Vec<f32> {
    let mut out = x.to_vec();
    for s in subtract {
        for (v, &u) in out.iter_mut().zip(s.iter()) {
            *v -= u;
        }
    }
    out
}

struct Matcher {
    encoder: Encoder,
    profiles: Vec<SpeakerProfile>,
    active_hint: Option<Vec<bool>>,
    surgical_hint: bool,
}

impl Matcher {
    fn score_embedding(&self, emb: &[f32]) -> Vec<f32> {
        let use_hint = self
            .active_hint
            .as_ref()
            .filter(|h| h.len() == self.profiles.len() && h.iter().filter(|&&v| v).count() >= 2);
        let hint_bonus = if self.surgical_hint { 0.14 } else { 0.10 };
        self.profiles
            .iter()
            .enumerate()
            .map(|(k, p)| {
                let c = cosine(&p.centroid, emb);
                let base = if p.prototypes.len() <= 1 {
                    c
                } else {
                    let best_proto = p
                        .prototypes
                        .iter()
                        .map(|q| cosine(q, emb))
                        .fold(f32::NEG_INFINITY, f32::max);
                    0.75 * c + 0.25 * best_proto
                };
                if let Some(hint) = use_hint
                    && hint[k]
                {
                    base + hint_bonus
                } else {
                    base
                }
            })
            .collect()
    }

    // Return (speaker similarity scores, active speech duration in seconds).
    // If ref_mean_power > 0, active frames must also exceed a small fraction
    // of the stream's window-average power so near-silent echo/hiss spans
    // are recognized as inactive rather than normalized up to speech.
    fn scores_with_dur(&mut self, x: &[f32], ref_mean_power: f64) -> Result<(Vec<f32>, f32)> {
        let power = dot(x, x);
        let mean_p = power / x.len().max(1) as f64;
        if power < 1e-11 || (ref_mean_power > 0.0 && mean_p < 0.004 * ref_mean_power) {
            return Ok((vec![0.; self.profiles.len()], 0.0));
        }
        let frame_floor = mean_p.max(0.04 * ref_mean_power) * 0.012 * FRAME as f64;
        let active_indices: Vec<usize> = x
            .chunks(FRAME)
            .enumerate()
            .filter(|(_, f)| dot(f, f) > frame_floor)
            .map(|(i, _)| i)
            .collect();
        let min_dur = if self.surgical_hint { 0.10 } else { 0.16 };
        let active_dur = active_indices.len() as f32 * FRAME as f32 / RATE as f32;
        if active_indices.is_empty() || active_dur < min_dur {
            return Ok((vec![0.; self.profiles.len()], 0.0));
        }
        let first = *active_indices.first().unwrap();
        let last = *active_indices.last().unwrap();
        let clip = &x[first.saturating_sub(2) * FRAME..((last + 3) * FRAME).min(x.len())];
        let min_clip = if self.surgical_hint { RATE / 8 } else { RATE / 5 };
        if clip.len() < min_clip {
            return Ok((vec![0.; self.profiles.len()], 0.0));
        }
        let v = self.encoder.voice(clip)?;
        Ok((self.score_embedding(&v), active_dur))
    }

    fn scores(&mut self, x: &[f32]) -> Result<Vec<f32>> {
        Ok(self.scores_with_dur(x, 0.0)?.0)
    }

    // Jointly assign all streams across overlapping local spans, enforcing
    // mutual exclusion so two separated streams do not pile onto one speaker.
    // Gates out inactive echo/bleed spans during other speakers' solo turns.
    fn place_streams(
        &mut self,
        ys: &[Vec<f32>],
        globals: &[Vec<f32>],
        block: &mut [Vec<f32>],
    ) -> Result<()> {
        let s_count = ys.len();
        let k_count = self.profiles.len();
        if s_count == 0 || k_count == 0 {
            return Ok(());
        }
        let len = ys[0].len();
        let step = RATE / 2;
        let radius = RATE;
        let stream_mean: Vec<f64> = ys
            .iter()
            .map(|y| dot(y, y) / y.len().max(1) as f64)
            .collect();
        let max_stream_mean = stream_mean.iter().copied().fold(0.0f64, f64::max);

        // Identify streams that are pure echo/bleed of a much louder stream
        // across the whole window unless they clearly match a distinct speaker.
        let global_map = assign_with_reclaim(globals, 0.08, 0.42);
        let mut echo_suppressed = vec![false; s_count];
        for i in 0..s_count {
            if stream_mean[i] < 0.25 * max_stream_mean {
                let is_echo = (0..s_count).any(|j| {
                    j != i
                        && stream_mean[j] > 3.0 * stream_mean[i]
                        && crate::discover::is_echo_or_bleed(&ys[i], &ys[j])
                });
                if is_echo {
                    // Only suppress if it doesn't strongly match a different speaker.
                    let assigned_to_other = global_map[i].is_some_and(|k| {
                        let own_best = globals[i][k];
                        let taken_by_louder = (0..s_count)
                            .any(|j| j != i && stream_mean[j] > 3.0 * stream_mean[i] && global_map[j] == Some(k));
                        !taken_by_louder && own_best >= 0.28
                    });
                    if !assigned_to_other {
                        echo_suppressed[i] = true;
                    }
                }
            }
        }

        let mut prev_gains = vec![vec![0.0f32; k_count]; s_count];
        let mut anchors: Vec<usize> = (0..=len).step_by(step).collect();
        if *anchors.last().unwrap_or(&0) != len {
            anchors.push(len);
        }

        for (idx, &t) in anchors.iter().enumerate() {
            let mut joint_mat = vec![vec![0.0f32; k_count]; s_count];
            let mut active_stream = vec![false; s_count];

            for s in 0..s_count {
                if echo_suppressed[s] || stream_mean[s] < 1e-11 {
                    continue;
                }
                // Tight local energy check (±0.30 s around t) prevents pre/post-onset
                // echo bleed from opening a speaker's gate during another voice's solo.
                let tight_r = RATE * 3 / 10;
                let t_lo = t.saturating_sub(tight_r);
                let t_hi = (t + tight_r).min(len);
                let tight_mean =
                    dot(&ys[s][t_lo..t_hi], &ys[s][t_lo..t_hi]) / (t_hi - t_lo).max(1) as f64;
                if tight_mean < 0.012 * stream_mean[s] {
                    continue;
                }
                let lo = t.saturating_sub(radius);
                let hi = (t + radius).min(len);
                let slice = &ys[s][lo..hi];
                let (local, dur) = self.scores_with_dur(slice, stream_mean[s])?;
                let min_local_dur = if self.surgical_hint { 0.10 } else { 0.16 };
                if dur < min_local_dur {
                    // No meaningful speech in this 2s local window around t.
                    // Keep stream gated off so residual noise/echo does not
                    // leak onto wrong tracks during another speaker's solo.
                    continue;
                }
                active_stream[s] = true;
                let w_local = if dur >= 0.85 {
                    0.72
                } else {
                    0.42 + 0.30 * ((dur - min_local_dur) / (0.85 - min_local_dur)).clamp(0.0, 1.0)
                };
                let w_global = 1.0 - w_local;
                for k in 0..k_count {
                    joint_mat[s][k] = w_local * local[k] + w_global * globals[s][k];
                }
            }

            let assign_floor = if self.surgical_hint { 0.03 } else { 0.06 };
            let owners = assign_with_reclaim(&joint_mat, assign_floor, 0.42);
            let mut next_gains = vec![vec![0.0f32; k_count]; s_count];
            for s in 0..s_count {
                if !active_stream[s] {
                    continue;
                }
                if let Some(k) = owners[s] {
                    let sc = joint_mat[s][k];
                    next_gains[s][k] = if self.surgical_hint {
                        ((sc - 0.02) / 0.10).clamp(0.0, 1.0)
                    } else {
                        ((sc - 0.04) / 0.11).clamp(0.0, 1.0)
                    };
                }
            }

            if idx > 0 {
                let prev_t = anchors[idx - 1];
                let span = t - prev_t;
                for s in 0..s_count {
                    for k in 0..k_count {
                        let a = prev_gains[s][k];
                        let b = next_gains[s][k];
                        if a == 0.0 && b == 0.0 {
                            continue;
                        }
                        for j in 0..span {
                            let pos = prev_t + j;
                            let alpha = (j as f32 / span as f32 * 2.0 - 0.5).clamp(0.0, 1.0);
                            block[k][pos] += ys[s][pos] * (a + alpha * (b - a));
                        }
                    }
                }
            }
            prev_gains = next_gains;
        }
        Ok(())
    }

    /// Overlap-gated fast path for CleanSolo windows: match directly to the best
    /// enrolled speaker with WeSpeaker (0 MossFormer2 calls, 100% lossless speech).
    /// Also checks half-window speaker consistency on active spans >= 1.8 s so a
    /// pyannote-missed turn switch or hidden overlap falls back to MossFormer2.
    fn try_clean_solo(&mut self, x: &[f32]) -> Result<Option<Vec<Vec<f32>>>> {
        let k_count = self.profiles.len();
        let power = dot(x, x);
        if power < 1e-11 {
            return Ok(Some(vec![vec![0.0; x.len()]; k_count]));
        }
        let (sc, dur) = self.scores_with_dur(x, 0.0)?;
        if dur < 0.16 {
            return Ok(None);
        }
        let (k1, s1, s2) = top_two(&sc);
        if !(s1 >= 0.24 && (s1 - s2 >= 0.08 || s1 >= 0.42)) {
            return Ok(None);
        }
        // Consistency check on long solo windows: split active speech in two and
        // confirm both halves match speaker k1 (costs ~10 ms vs ~2000 ms MossFormer2).
        if dur >= 1.80 {
            let mean_p = power / x.len().max(1) as f64;
            let frame_floor = mean_p * 0.012 * FRAME as f64;
            let active_idx: Vec<usize> = x
                .chunks(FRAME)
                .enumerate()
                .filter(|(_, f)| dot(f, f) > frame_floor)
                .map(|(i, _)| i)
                .collect();
            if let (Some(&first), Some(&last)) = (active_idx.first(), active_idx.last()) {
                let lo = first * FRAME;
                let hi = ((last + 1) * FRAME).min(x.len());
                if hi >= lo + RATE * 18 / 10 {
                    let mid = (lo + hi) / 2;
                    let (sl, dl) = self.scores_with_dur(&x[lo..mid], 0.0)?;
                    let (sr, dr) = self.scores_with_dur(&x[mid..hi], 0.0)?;
                    if dl >= 0.45 && dr >= 0.45 {
                        let (kl, vl, _) = top_two(&sl);
                        let (kr, vr, _) = top_two(&sr);
                        if kl != k1 || kr != k1 || vl < 0.18 || vr < 0.18 {
                            return Ok(None);
                        }
                    }
                }
            }
        }
        let mut block = vec![vec![0.0; x.len()]; k_count];
        block[k1].copy_from_slice(x);
        Ok(Some(block))
    }

    /// Overlap-gated fast path for CleanTurnSwitch windows: match each clean
    /// non-overlapping turn segment directly with WeSpeaker and crossfade smoothly
    /// at speaker boundaries (0 MossFormer2 calls). Returns `None` if any turn
    /// is uncertain so caller falls back to MossFormer2.
    fn try_clean_turn_switch(
        &mut self,
        x: &[f32],
        segs: &[Range<usize>],
    ) -> Result<Option<Vec<Vec<f32>>>> {
        if segs.is_empty() {
            return Ok(None);
        }
        let mut owners = Vec::with_capacity(segs.len());
        for seg in segs {
            if seg.end > x.len() || seg.start >= seg.end {
                return Ok(None);
            }
            let (sc, dur) = self.scores_with_dur(&x[seg.clone()], 0.0)?;
            if dur < 0.16 {
                return Ok(None);
            }
            let (k1, s1, s2) = top_two(&sc);
            if s1 >= 0.22 && (s1 - s2 >= 0.06 || s1 >= 0.40) {
                owners.push(k1);
            } else {
                return Ok(None);
            }
        }
        Ok(Some(route_turn_segments(
            x,
            segs,
            &owners,
            self.profiles.len(),
        )))
    }

    // Refine a 3-stream split [st0, st1, st2] assigned to speakers [k0, k1, k2]
    // using cyclic 2-speaker MossFormer2 passes on clean 2-speaker residuals.
    fn refine_trio(
        &mut self,
        model: &mut Session,
        x: &[f32],
        mut st: [Vec<f32>; 3],
        mut sc: [Vec<f32>; 3],
        ks: [usize; 3],
        est_slots: usize,
    ) -> Result<([Vec<f32>; 3], [Vec<f32>; 3])> {
        let ex = dot(x, x);
        // Pick anchor in {1, 2} (streams produced from Pass 2 on a 2-speaker residual)
        // preferring the stronger, more confident speaker so subtracting it leaves
        // a clean 2-speaker mixture for st[0] and the remaining speaker.
        let strength = |idx: usize| -> f64 {
            let rms = (dot(&st[idx], &st[idx]) / x.len().max(1) as f64).sqrt();
            rms * f64::from(sc[idx][ks[idx]].max(0.05))
        };
        let anchor = if strength(1) >= strength(2) { 1 } else { 2 };
        let other = 3 - anchor;

        // Pass 3a: separate x - st[anchor] to clean st[0] (which came from a 3-spk mix)
        // and st[other].
        let rem_a = residual_vec(x, &[&st[anchor]]);
        let [ra, rb] = pair(model, &rem_a)?;
        let sra = self.scores(&ra)?;
        let srb = self.scores(&rb)?;
        let (cand0, sc0, cando, sco) = if sra[ks[0]] + srb[ks[other]] >= srb[ks[0]] + sra[ks[other]]
        {
            (ra, sra, rb, srb)
        } else {
            (rb, srb, ra, sra)
        };
        let prev_sum = sc[0][ks[0]] + sc[other][ks[other]];
        let new_sum = sc0[ks[0]] + sco[ks[other]];
        let mut updated_0 = false;
        let mut res_frac_3a = 1.0f64;
        let mut st0_changed = true;
        if sc0[ks[0]] > 0.12 && sco[ks[other]] > 0.12 && new_sum >= 0.85 * prev_sum {
            let old_aligned = align_n(x, &[st[0].clone(), st[anchor].clone(), st[other].clone()]);
            let old_res = residual_vec(x, &[&old_aligned[0], &old_aligned[1], &old_aligned[2]]);
            let new_aligned = align_n(x, &[cand0.clone(), st[anchor].clone(), cando.clone()]);
            let new_res = residual_vec(x, &[&new_aligned[0], &new_aligned[1], &new_aligned[2]]);
            let new_res_e = dot(&new_res, &new_res);
            if new_res_e <= 1.25 * dot(&old_res, &old_res) + 0.015 * ex {
                let e_old0 = dot(&st[0], &st[0]);
                let e_new0 = dot(&cand0, &cand0);
                let c0 = dot(&st[0], &cand0);
                let r2 = if e_old0 > 1e-12 && e_new0 > 1e-12 {
                    (c0 * c0) / (e_old0 * e_new0)
                } else {
                    0.0
                };
                st0_changed = r2 < 0.96;
                st[0] = cand0;
                sc[0] = sc0;
                st[other] = cando;
                sc[other] = sco;
                updated_0 = true;
                res_frac_3a = new_res_e / ex.max(1e-12);
            }
        }

        // Pass 3b: now that st[0] is cleanly extracted from a 2-speaker mix,
        // re-separate x - st[0] to remove any residual st[0] leakage from st[1] and st[2].
        // Skip redundant Pass 3b when Pass 3a residual energy is already < 1.5% AND
        // either st[0] barely changed (x - st[0] matches Pass 2) or <= 2 active slots
        // with very low residual (< 0.8%).
        let skip_3b = res_frac_3a < 0.015 && (!st0_changed || (est_slots <= 2 && res_frac_3a < 0.008));
        if updated_0 && !skip_3b {
            let rem_b = residual_vec(x, &[&st[0]]);
            let [qa, qb] = pair(model, &rem_b)?;
            let sqa = self.scores(&qa)?;
            let sqb = self.scores(&qb)?;
            let (cand1, sc1, cand2, sc2) = if sqa[ks[1]] + sqb[ks[2]] >= sqb[ks[1]] + sqa[ks[2]] {
                (qa, sqa, qb, sqb)
            } else {
                (qb, sqb, qa, sqa)
            };
            let prev_12 = sc[1][ks[1]] + sc[2][ks[2]];
            let new_12 = sc1[ks[1]] + sc2[ks[2]];
            if sc1[ks[1]] > 0.12 && sc2[ks[2]] > 0.12 && new_12 >= 0.88 * prev_12 {
                let old_aligned = align_n(x, &[st[0].clone(), st[1].clone(), st[2].clone()]);
                let old_res = residual_vec(x, &[&old_aligned[0], &old_aligned[1], &old_aligned[2]]);
                let new_aligned = align_n(x, &[st[0].clone(), cand1.clone(), cand2.clone()]);
                let new_res = residual_vec(x, &[&new_aligned[0], &new_aligned[1], &new_aligned[2]]);
                if dot(&new_res, &new_res) <= 1.25 * dot(&old_res, &old_res) + 0.015 * ex {
                    st[1] = cand1;
                    sc[1] = sc1;
                    st[2] = cand2;
                    sc[2] = sc2;
                }
            }
        }

        let aligned = align_n(x, &st);
        let [a0, a1, a2]: [Vec<f32>; 3] = aligned.try_into().unwrap();
        Ok(([a0, a1, a2], sc))
    }

    fn try_peel(
        &mut self,
        model: &mut Session,
        x: &[f32],
        anchor: &Vec<f32>,
        anchor_scores: &Vec<f32>,
    ) -> Result<Option<([Vec<f32>; 3], [Vec<f32>; 3], [usize; 3])>> {
        let rest = residual_vec(x, &[anchor]);
        let e_rest = dot(&rest, &rest);
        if e_rest < 0.004 * dot(x, x) {
            return Ok(None);
        }
        let [z0, z1] = pair(model, &rest)?;
        let ez0 = dot(&z0, &z0);
        let ez1 = dot(&z1, &z1);
        if ez0.min(ez1) < 0.003 * e_rest {
            return Ok(None);
        }
        let sz0 = self.scores(&z0)?;
        let sz1 = self.scores(&z1)?;
        let all_scores = [anchor_scores.clone(), sz0.clone(), sz1.clone()];
        let map3 = optimal_assign(&all_scores, 0.10);
        if let [Some(k0), Some(k1), Some(k2)] = map3.as_slice() {
            if sz0[*k1] > 0.13 && sz1[*k2] > 0.13 {
                return Ok(Some((
                    [anchor.clone(), z0, z1],
                    [anchor_scores.clone(), sz0, sz1],
                    [*k0, *k1, *k2],
                )));
            }
        }
        Ok(None)
    }

    fn split(
        &mut self,
        model: &mut Session,
        x: &[f32],
        cached_pair: Option<&[Vec<f32>; 2]>,
        est_slots: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let k_count = self.profiles.len();
        let mut block = vec![vec![0.; x.len()]; k_count];
        let power = dot(x, x);
        if power < 1e-11 {
            return Ok(block);
        }
        let mut ys = match cached_pair {
            Some(p) => p.clone(),
            None => pair(model, x)?,
        };
        let mut scores = [self.scores(&ys[0])?, self.scores(&ys[1])?];
        if best(&scores[0]).1 < best(&scores[1]).1 {
            ys.swap(0, 1);
            scores.swap(0, 1);
        }

        if k_count == 2 {
            self.place_streams(&ys, &scores, &mut block)?;
            return Ok(block);
        }

        // K >= 3: check whether a third speaker is active in this window.
        let e0 = dot(&ys[0], &ys[0]);
        let e1 = dot(&ys[1], &ys[1]);
        let leftover = residual_vec(x, &[&ys[0], &ys[1]]);
        let e_left = dot(&leftover, &leftover);

        // Fast path for clean single-speaker solo windows.
        if e1 < 0.004 * power && e_left < 0.004 * power {
            self.place_streams(&ys, &scores, &mut block)?;
            return Ok(block);
        }

        let map2 = optimal_assign(&scores, 0.08);
        let left_scores = if e_left > 0.003 * power {
            Some(self.scores(&leftover)?)
        } else {
            None
        };
        let leftover_has_new = left_scores.as_ref().is_some_and(|ls| {
            let (kl, sc_l) = best(ls);
            sc_l > 0.12 && map2[0] != Some(kl) && map2[1] != Some(kl)
        });
        let clean_two_speaker = est_slots <= 2
            && e_left < 0.012 * power
            && !leftover_has_new
            && matches!(
                map2.as_slice(),
                [Some(k0), Some(k1)]
                    if k0 != k1
                        && scores[0][*k0] >= 0.72
                        && scores[1][*k1] >= 0.72
                        && (0..k_count)
                            .filter(|&k| k != *k0 && k != *k1)
                            .all(|k| scores[0][k] < 0.18 && scores[1][k] < 0.18)
            );
        let need_peel = !clean_two_speaker
            && (leftover_has_new
                || (e1 > 0.015 * power
                    && (e_left > 0.020 * power || est_slots >= 3 || best(&scores[1]).1 < 0.75)));

        if need_peel {
            let mut trio = self.try_peel(model, x, &ys[0], &scores[0])?;
            // Fallback: if peeling ys[0] didn't isolate 3 distinct speakers, try peeling ys[1].
            if trio.is_none() && best(&scores[1]).1 > 0.22 && e0 > 0.02 * power {
                trio = self.try_peel(model, x, &ys[1], &scores[1])?;
            }
            // Quiet-leftover fallback: ys[0] and ys[1] already isolated two loud speakers,
            // while a quiet 3rd speaker sits in x - ys[0] - ys[1].
            if trio.is_none()
                && leftover_has_new
                && let [Some(k0), Some(k1)] = map2.as_slice()
                && let Some(ls) = &left_scores
            {
                let (kl, sc_l) = best(ls);
                if sc_l > 0.15 {
                    let [la, lb] = pair(model, &leftover)?;
                    let sla = self.scores(&la)?;
                    let slb = self.scores(&lb)?;
                    let (best_q, best_sq) = if sla[kl] >= slb[kl] && sla[kl] >= sc_l {
                        (la, sla)
                    } else if slb[kl] >= sc_l {
                        (lb, slb)
                    } else {
                        (leftover.clone(), ls.clone())
                    };
                    trio = Some((
                        [ys[0].clone(), ys[1].clone(), best_q],
                        [scores[0].clone(), scores[1].clone(), best_sq],
                        [*k0, *k1, kl],
                    ));
                }
            }

            if let Some((st, sc, ks)) = trio {
                let (refined_st, refined_sc) =
                    self.refine_trio(model, x, st, sc, ks, est_slots)?;
                let mut streams: Vec<Vec<f32>> = refined_st.into_iter().collect();
                let mut stream_scores: Vec<Vec<f32>> = refined_sc.into_iter().collect();

                // Optional 4th+ speaker residual recovery when K >= 4.
                if k_count >= 4 {
                    let rem = residual_vec(x, &[&streams[0], &streams[1], &streams[2]]);
                    if dot(&rem, &rem) > 0.015 * power {
                        let s_rem = self.scores(&rem)?;
                        let (kr, scr) = best(&s_rem);
                        if scr > 0.18 && !ks.contains(&kr) {
                            let [la, lb] = pair(model, &rem)?;
                            let sla = self.scores(&la)?;
                            let slb = self.scores(&lb)?;
                            let (best4, sc4) = if sla[kr] >= slb[kr] && sla[kr] >= scr {
                                (la, sla)
                            } else if slb[kr] >= scr {
                                (lb, slb)
                            } else {
                                (rem, s_rem)
                            };
                            streams.push(best4);
                            stream_scores.push(sc4);
                            streams = align_n(x, &streams);
                        }
                    }
                }

                self.place_streams(&streams, &stream_scores, &mut block)?;
                return Ok(block);
            }
        }

        self.place_streams(&ys, &scores, &mut block)?;
        self.recover(x, block)
    }

    fn recover(&mut self, x: &[f32], mut block: Vec<Vec<f32>>) -> Result<Vec<Vec<f32>>> {
        if block.len() < 3 {
            return Ok(block);
        }
        let mut remaining = x.to_vec();
        for stem in &block {
            for (v, y) in remaining.iter_mut().zip(stem) {
                *v -= y;
            }
        }
        let power = dot(&remaining, &remaining);
        if power > 0.006 * dot(x, x) {
            let scores = self.scores(&remaining)?;
            let (who, score) = best(&scores);
            if score > 0.18 && dot(&block[who], &block[who]) < power {
                let ys = [remaining];
                let gs = [scores];
                self.place_streams(&ys, &gs, &mut block)?;
            }
        }
        Ok(block)
    }
}

fn blend_window(
    tracks: &mut [Vec<f32>],
    block: Vec<Vec<f32>>,
    prev_end: Option<usize>,
    range: &Range<usize>,
) {
    let cur_start = range.start;
    let cur_end = range.end;
    let Some(prev_end) = prev_end else {
        for (track, part) in tracks.iter_mut().zip(block) {
            track[cur_start..cur_end].copy_from_slice(&part[..cur_end - cur_start]);
        }
        return;
    };
    let ov = prev_end.saturating_sub(cur_start);
    let margin = (ov / 4).min(RATE / 2);
    let fade_end = prev_end.saturating_sub(margin);
    let fade_start = (cur_start + margin)
        .max(fade_end.saturating_sub(RATE))
        .min(fade_end);
    let fade_len = fade_end - fade_start;

    for (track, part) in tracks.iter_mut().zip(block) {
        if fade_len > 0 {
            for pos in fade_start..fade_end {
                let j = pos - cur_start;
                let alpha = 0.5 - 0.5 * (PI * (pos - fade_start) as f32 / fade_len as f32).cos();
                track[pos] += alpha * (part[j] - track[pos]);
            }
        }
        let tail_start = fade_end.max(cur_start);
        for pos in tail_start..cur_end {
            track[pos] = part[pos - cur_start];
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn separate_profiles(
    env: &Environment,
    models: &Path,
    audio: &[f32],
    profiles: &[SpeakerProfile],
    encoder: Option<Encoder>,
    mut moss: Option<Session>,
    cache: &[CachedWindow],
    timeline: &MixTimeline,
) -> Result<Vec<Vec<f32>>> {
    let debug = std::env::var_os("STUDIO_DEBUG").is_some();
    ensure!(timeline.len == audio.len(), "timeline length mismatch");
    let encoder = match encoder {
        Some(e) => e,
        None => Encoder::new(env, models)?,
    };
    let mut matcher = Matcher {
        encoder,
        profiles: profiles.to_vec(),
        active_hint: None,
        surgical_hint: false,
    };
    let mut tracks = vec![vec![0.; audio.len()]; profiles.len()];
    let wins = windows(audio.len());
    let mut prev_end = None;
    let mut n_silent = 0usize;
    let mut n_solo = 0usize;
    let mut n_switch = 0usize;
    let mut n_overlap = 0usize;
    let mut n_fallback = 0usize;

    for range in &wins {
        let x = &audio[range.clone()];
        let cached = cache.iter().find(|c| c.range == *range).map(|c| &c.pair);
        let (kind, est_slots) = timeline.classify_window(range, x);
        // If discovery already escalated this window into `cache` (e.g. an Overlap
        // window or a CleanSolo window that failed internal speaker consistency),
        // reuse the cached MossFormer2 pair rather than bypassing separation.
        let fast_block = if cached.is_some() {
            n_overlap += 1;
            None
        } else {
            match &kind {
                WindowKind::Silent => {
                    n_silent += 1;
                    Some(vec![vec![0.0; x.len()]; profiles.len()])
                }
                WindowKind::CleanSolo => match matcher.try_clean_solo(x)? {
                    Some(b) => {
                        n_solo += 1;
                        Some(b)
                    }
                    None => {
                        n_fallback += 1;
                        None
                    }
                },
                WindowKind::CleanTurnSwitch(segs) => match matcher.try_clean_turn_switch(x, segs)? {
                    Some(b) => {
                        n_switch += 1;
                        Some(b)
                    }
                    None => {
                        n_fallback += 1;
                        None
                    }
                },
                WindowKind::Overlap => {
                    n_overlap += 1;
                    None
                }
            }
        };

        let block = match fast_block {
            Some(b) => b,
            None => {
                if moss.is_none() {
                    moss = Some(separator(env, models).context("opening MossFormer2 SS")?);
                }
                matcher.split(moss.as_mut().unwrap(), x, cached, est_slots)?
            }
        };

        blend_window(&mut tracks, block, prev_end, range);
        prev_end = Some(range.end);
        eprintln!("Matched voices up to {:.1} s", range.end as f32 / RATE as f32);
    }
    if debug {
        eprintln!(
            "[debug] unmix windows ({}): silent={} clean_solo={} turn_switch={} overlap={} fallback={}",
            wins.len(),
            n_silent,
            n_solo,
            n_switch,
            n_overlap,
            n_fallback
        );
    }
    Ok(tracks)
}

/// Surgical overlap-only separation guided by a diarization timeline
/// (either Nemotron-3 + pyannote 10 ms fusion or PLDA/VBx 16.875 ms masks).
///
/// - `0` active speakers -> zeros (goes cleanly to `noise.wav`)
/// - `1` active speaker `k` -> routes `audio` directly to `tracks[k]` with
///   smooth 20 ms raised-cosine fades (0 MossFormer2 calls, 0 solo distortion)
/// - `>= 2` active speakers -> lazy-loads MossFormer2 ONLY for contiguous
///   overlap spans (padded ±0.25 s for context), guided by the diarizer's
///   active speaker set, and crossfades cleanly back into the solo tracks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn separate_surgical(
    env: &Environment,
    models: &Path,
    audio: &[f32],
    profiles: &[SpeakerProfile],
    frame_masks: &[Vec<bool>],
    soft_ovl_mask: Option<&[bool]>,
    frame_step: usize,
    timeline: &MixTimeline,
    encoder: Encoder,
) -> Result<Vec<Vec<f32>>> {
    let n_spk = profiles.len();
    let n_samp = audio.len();
    let mut tracks = vec![vec![0.0f32; n_samp]; n_spk];
    if n_spk == 0 || n_samp == 0 || frame_masks.is_empty() {
        return Ok(tracks);
    }
    let n_frames = frame_masks[0].len();

    // Sustained pyannote overlap (>= 0.35 for >= 60 ms) + optional soft Nemotron overlap
    // catches subtle overlap boundaries without altering hard RTTM masks.
    let mut sustained_ovl: Vec<bool> = timeline.p_ovl.iter().map(|&p| p >= 0.35).collect();
    crate::diarize::morph_smooth(&mut sustained_ovl, 3, 3);

    // 1. Direct solo routing + collect overlap frame indices
    let mut ovl_frames = vec![false; n_frames];
    let mut solo_owner = vec![None::<usize>; n_frames];
    for fi in 0..n_frames {
        let mut active_cnt = 0usize;
        let mut last_k = 0usize;
        for (k, m) in frame_masks.iter().enumerate() {
            if fi < m.len() && m[fi] {
                active_cnt += 1;
                last_k = k;
            }
        }
        let g = ((fi * frame_step) / GRID_FRAME).min(sustained_ovl.len().saturating_sub(1));
        let soft_ovl = sustained_ovl.get(g).copied().unwrap_or(false)
            || soft_ovl_mask
                .and_then(|sm| sm.get(fi).copied())
                .unwrap_or(false);
        if active_cnt == 1 {
            solo_owner[fi] = Some(last_k);
            if soft_ovl {
                ovl_frames[fi] = true;
            }
        } else if active_cnt >= 2 {
            ovl_frames[fi] = true;
        }
    }

    // Pad solo audio routing up to ±120 ms into unoccupied silence frames
    // (never encroaching on overlap or another speaker) so word onsets/tails
    // and brief breaths stay natural for both listening and Whisper ASR,
    // while leaving `diarization.rttm` masks strictly untouched.
    let collar = (RATE * 12 / 100).div_ceil(frame_step);
    let mut padded_solo = solo_owner.clone();
    for fi in 0..n_frames {
        if padded_solo[fi].is_some() || ovl_frames[fi] {
            continue;
        }
        let mut best_k = None;
        for dist in 1..=collar {
            let left = fi.checked_sub(dist).and_then(|j| (!ovl_frames[j]).then_some(solo_owner[j]).flatten());
            let right = (fi + dist < n_frames)
                .then(|| (!ovl_frames[fi + dist]).then_some(solo_owner[fi + dist]).flatten())
                .flatten();
            if let Some(k) = left.or(right) {
                best_k = Some(k);
                break;
            }
        }
        padded_solo[fi] = best_k;
    }

    // Fill solo frames with smooth 20 ms raised-cosine boundary fades
    let fade_n = (RATE / 50).min(frame_step); // <= 1 frame
    for fi in 0..n_frames {
        if let Some(k) = padded_solo[fi] {
            let s0 = (fi * frame_step).min(n_samp);
            let s1 = ((fi + 1) * frame_step).min(n_samp);
            if s1 <= s0 {
                continue;
            }
            tracks[k][s0..s1].copy_from_slice(&audio[s0..s1]);
            let prev_same = fi > 0 && padded_solo[fi - 1] == Some(k);
            let next_same = fi + 1 < n_frames && padded_solo[fi + 1] == Some(k);
            if !prev_same {
                let len = fade_n.min(s1 - s0);
                for j in 0..len {
                    let w = 0.5 - 0.5 * (PI * (j as f32 + 0.5) / len as f32).cos();
                    tracks[k][s0 + j] *= w;
                }
            }
            if !next_same {
                let len = fade_n.min(s1 - s0);
                for j in 0..len {
                    let w = 0.5 + 0.5 * (PI * (j as f32 + 0.5) / len as f32).cos();
                    tracks[k][s1 - len + j] *= w;
                }
            }
        }
    }

    // 2. Build merged overlap sample spans (merge gaps <= 0.40 s, pad ±0.25 s)
    let mut raw_spans: Vec<Range<usize>> = Vec::new();
    let mut cur_start = None;
    for (fi, &ov) in ovl_frames.iter().enumerate() {
        match (ov, cur_start) {
            (true, None) => cur_start = Some(fi),
            (false, Some(a)) => {
                raw_spans.push((a * frame_step).min(n_samp)..(fi * frame_step).min(n_samp));
                cur_start = None;
            }
            _ => {}
        }
    }
    if let Some(a) = cur_start {
        raw_spans.push((a * frame_step).min(n_samp)..n_samp);
    }
    if raw_spans.is_empty() {
        return Ok(tracks);
    }

    let pad = RATE / 4; // 0.25 s context on each side
    let merge_gap = RATE * 2 / 5; // 0.40 s
    let mut spans: Vec<Range<usize>> = Vec::new();
    for r in raw_spans {
        let lo = r.start.saturating_sub(pad);
        let hi = (r.end + pad).min(n_samp);
        if let Some(last) = spans.last_mut()
            && lo <= last.end + merge_gap
        {
            last.end = last.end.max(hi);
        } else {
            spans.push(lo..hi);
        }
    }

    // Lazy-load MossFormer2 ONLY when overlap spans exist!
    let mut moss = separator(env, models).context("opening MossFormer2 SS")?;
    let mut matcher = Matcher {
        encoder,
        profiles: profiles.to_vec(),
        active_hint: None,
        surgical_hint: true,
    };

    // Build a smooth per-frame surgical blend mask so MossFormer2 gets full >= 1.5 s
    // context, while replacing tracks across actual overlap frames plus ±200 ms boundary
    // margin (covering diarizer onset/offset latency) and leaving distant solo speech lossless.
    let ovl_core_frames = (RATE * 20 / 100).div_ceil(frame_step); // 200 ms
    let ovl_ramp_frames = (RATE * 8 / 100).div_ceil(frame_step).max(1); // 80 ms
    let mut ovl_dist = vec![usize::MAX; n_frames];
    for fi in 0..n_frames {
        if ovl_frames[fi] {
            ovl_dist[fi] = 0;
        } else if fi > 0 && ovl_dist[fi - 1] < usize::MAX {
            ovl_dist[fi] = ovl_dist[fi - 1] + 1;
        }
    }
    for fi in (0..n_frames.saturating_sub(1)).rev() {
        if ovl_dist[fi + 1] < usize::MAX && ovl_dist[fi + 1] + 1 < ovl_dist[fi] {
            ovl_dist[fi] = ovl_dist[fi + 1] + 1;
        }
    }

    for span in spans {
        // Ensure at least 1.5 s window for stable MossFormer2 separation when possible
        let min_win = (RATE * 3 / 2).min(n_samp);
        let mut lo = span.start;
        let mut hi = span.end;
        if hi - lo < min_win {
            let need = min_win - (hi - lo);
            lo = lo.saturating_sub(need / 2);
            hi = (lo + min_win).min(n_samp);
            lo = hi.saturating_sub(min_win);
        }
        let span_len = hi - lo;
        let sub_audio = &audio[lo..hi];
        let sub_wins = windows(span_len);
        let mut sub_tracks = vec![vec![0.0f32; span_len]; n_spk];
        let mut prev_end = None;
        for w in &sub_wins {
            // Estimate active speakers and true peak simultaneous count in this sub-window.
            // Using max simultaneous speakers (rather than distinct speakers anywhere in 4 s)
            // avoids expensive 3-speaker peeling on 2-way overlaps flanked by a 3rd solo turn.
            let f0 = (lo + w.start) / frame_step;
            let f1 = (lo + w.end).div_ceil(frame_step).min(n_frames);
            let mut active_set = vec![false; n_spk];
            let mut max_simul = 0usize;
            for fi in f0..f1 {
                let mut sim = 0usize;
                for (k, m) in frame_masks.iter().enumerate() {
                    if fi < m.len() && m[fi] {
                        active_set[k] = true;
                        sim += 1;
                    }
                }
                if sim > max_simul {
                    max_simul = sim;
                }
            }
            // Allow split()'s residual-energy guard to peel a 3rd speaker whenever >= 3
            // speakers are active in the window and overlap is present; split() skips
            // Pass 2/3 automatically whenever 2 streams already explain the window cleanly.
            let n_win_spks = active_set.iter().filter(|&&v| v).count();
            let has_ovl = ovl_frames[f0..f1].iter().any(|&v| v);
            let est_slots = if n_win_spks >= 3 && (max_simul >= 2 || has_ovl) {
                n_win_spks
            } else {
                max_simul.max(2)
            };
            matcher.active_hint = Some(active_set);
            let block = matcher.split(&mut moss, &sub_audio[w.clone()], None, est_slots)?;
            blend_window(&mut sub_tracks, block, prev_end, w);
            prev_end = Some(w.end);
        }

        // Crossfade separated audio ONLY where overlap occurs (with smooth 60 ms ramps),
        // keeping surrounding context solo frames 100% lossless.
        let xfade = (RATE * 6 / 100).min(span_len / 4);
        for j in 0..span_len {
            let pos = lo + j;
            let fi = (pos / frame_step).min(n_frames.saturating_sub(1));
            let d = ovl_dist[fi];
            let w_ovl = if d <= ovl_core_frames {
                1.0f32
            } else if d < ovl_core_frames + ovl_ramp_frames {
                let frac = (d - ovl_core_frames) as f32 / ovl_ramp_frames as f32;
                0.5 + 0.5 * (PI * frac).cos()
            } else {
                0.0f32
            };
            if w_ovl <= 0.0 {
                continue;
            }
            let w_edge = if xfade > 0 && j < xfade {
                0.5 - 0.5 * (PI * (j as f32 + 0.5) / xfade as f32).cos()
            } else if xfade > 0 && j >= span_len - xfade {
                let tail = span_len - 1 - j;
                0.5 - 0.5 * (PI * (tail as f32 + 0.5) / xfade as f32).cos()
            } else {
                1.0
            };
            let w = w_ovl * w_edge;
            for k in 0..n_spk {
                tracks[k][pos] = tracks[k][pos] * (1.0 - w) + sub_tracks[k][j] * w;
            }
        }
    }

    Ok(tracks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restore_independent_gain_and_polarity() {
        let [a, b] = align(&[1., 2., 1.], &[-2., 0., -2.], &[0., 0.4, 0.]);
        for (i, expected) in [1., 2., 1.].iter().enumerate() {
            assert!((a[i] + b[i] - expected).abs() < 0.002);
        }
    }

    #[test]
    fn singular_outputs_do_not_amplify() {
        let x = [1., 0., -1.];
        for y in [x, [0.; 3], [-1., 1e-3, 1.]] {
            let [a, b] = align(&x, &x, &y);
            assert!(dot(&a, &a) + dot(&b, &b) <= 1.5 * dot(&x, &x));
        }
    }

    #[test]
    fn joint_three_source_alignment_restores_gains() {
        let s1 = vec![1., 0., 0., 1., 0., 0.];
        let s2 = vec![0., -2., 0., 0., -2., 0.];
        let s3 = vec![0., 0., 0.5, 0., 0., 0.5];
        let x: Vec<f32> = (0..6).map(|i| 0.7 * s1[i] - 0.3 * s2[i] + 1.6 * s3[i]).collect();
        let aligned = align_n(&x, &[s1, s2, s3]);
        for i in 0..6 {
            let sum = aligned[0][i] + aligned[1][i] + aligned[2][i];
            assert!((sum - x[i]).abs() < 0.002);
        }
    }

    #[test]
    fn optimal_bipartite_assignment_prevents_collisions() {
        // Stream 0 prefers spk 0 (0.8) over spk 1 (0.1).
        // Stream 1 slightly prefers spk 0 (0.40) over spk 1 (0.35).
        // Optimal matching must assign (0 -> 0, 1 -> 1), not both to 0.
        let scores = vec![vec![0.80, 0.10], vec![0.40, 0.35]];
        let map = optimal_assign(&scores, 0.06);
        assert_eq!(map, vec![Some(0), Some(1)]);

        // Reclaim handles solo over-split when stream 1 has no match for spk 1.
        let solo_split = vec![vec![0.80, 0.02], vec![0.60, 0.01]];
        let map2 = assign_with_reclaim(&solo_split, 0.06, 0.42);
        assert_eq!(map2, vec![Some(0), Some(0)]);
    }

    #[test]
    fn interior_crossfade_reconstructs_all_lengths() {
        for len in [RATE, 3 * RATE, 4 * RATE, 6 * RATE, 11 * RATE + 1600, 19 * RATE + 3840] {
            let signal: Vec<f32> = (0..len).map(|i| (i as f32 * 0.013).sin()).collect();
            let mut tracks = vec![vec![0.0; len]];
            let mut prev_end = None;
            for r in windows(len) {
                blend_window(&mut tracks, vec![signal[r.clone()].to_vec()], prev_end, &r);
                prev_end = Some(r.end);
            }
            for (a, b) in signal.iter().zip(&tracks[0]) {
                assert!((a - b).abs() < 1e-5, "mismatch for len {len}");
            }
        }
    }

    #[test]
    fn optimal_assign_handles_sixteen_speakers() {
        let mut scores = vec![vec![0.05f32; 16]; 3];
        scores[0][14] = 0.85;
        scores[0][2] = 0.70;
        scores[1][14] = 0.65;
        scores[1][9] = 0.60;
        scores[2][3] = 0.55;
        let map = optimal_assign(&scores, 0.08);
        assert_eq!(map, vec![Some(14), Some(9), Some(3)]);
    }

    #[test]
    fn clean_turn_switch_crossfade_preserves_exact_sum() {
        let n = 4 * RATE;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.023).sin()).collect();
        let segs = vec![0..RATE + 8000, RATE + 12000..3 * RATE];
        let block = route_turn_segments(&x, &segs, &[0, 2], 4);
        for i in 0..n {
            let sum = block[0][i] + block[1][i] + block[2][i] + block[3][i];
            assert!((sum - x[i]).abs() < 1e-5, "mismatch at sample {i}");
        }
        assert!(block[1].iter().all(|&v| v == 0.0));
        assert!(block[3].iter().all(|&v| v == 0.0));
        assert!((block[0][0] - x[0]).abs() < 1e-5);
        assert!((block[2][n - 1] - x[n - 1]).abs() < 1e-5);
    }
}
