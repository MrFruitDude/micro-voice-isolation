//! Listening copy only. The actual stems stay at their original gain.
use std::f32::consts::{FRAC_1_SQRT_2, TAU};

use super::RATE;

pub fn master(voice: &[f32]) -> Vec<f32> {
    let mut audio = voice.to_owned();
    // Second-order Butterworth high-pass at 65 Hz, then a broad 1.8 dB
    // presence lift at 3.1 kHz. Both sections use normalized biquads.
    let (s, c) = (TAU * 65. / RATE as f32).sin_cos();
    let alpha = s * FRAC_1_SQRT_2;
    let b = (1. + c) / 2.;
    filter(
        &mut audio,
        [b, -2. * b, b],
        [1. + alpha, -2. * c, 1. - alpha],
    );
    let (s, c) = (TAU * 3100. / RATE as f32).sin_cos();
    let alpha = s / (2. * 0.85);
    let a = 10f32.powf(1.8 / 40.);
    filter(
        &mut audio,
        [1. + alpha * a, -2. * c, 1. - alpha * a],
        [1. + alpha / a, -2. * c, 1. - alpha / a],
    );

    // Use the upper fifth of 50 ms block levels as a speech anchor,
    // flooring the reference for long pauses. Keep make-up gain bounded.
    let level = |x: &[f32]| (x.iter().map(|s| s * s).sum::<f32>() / x.len() as f32).sqrt();
    let mut levels: Vec<_> = audio.chunks(RATE / 20).map(level).collect();
    let peak = levels.iter().copied().fold(0f32, f32::max);
    let idx = levels.len() * 4 / 5;
    let anchor = levels
        .select_nth_unstable_by(idx, f32::total_cmp)
        .1
        .max(peak * 0.25)
        .max(1e-5);
    let mut env = 0.;
    for v in &mut audio {
        let power = *v * *v;
        let speed = if power > env { 0.006 } else { 0.0004 };
        env += (power - env) * speed;
        *v /= (env.sqrt() / anchor).max(1.0).sqrt();
    }
    // Set the output level after compression, with a cap for sparse speech.
    let makeup = (0.112 / level(&audio).max(1e-5))
        .min(0.23 / anchor)
        .clamp(0.125, 8.0);
    for v in &mut audio {
        let y = *v * makeup;
        *v = if y.abs() > 0.70 {
            y.signum() * (0.70 + 0.24 * ((y.abs() - 0.70) / 0.24).tanh())
        } else {
            y
        };
    }
    audio
}

fn filter(audio: &mut [f32], b: [f32; 3], a: [f32; 3]) {
    let (mut z1, mut z2) = (0., 0.);
    for x in audio {
        let y = (b[0] * *x + z1) / a[0];
        z1 = b[1] * *x - a[1] * y + z2;
        z2 = b[2] * *x - a[2] * y;
        *x = y;
    }
}
