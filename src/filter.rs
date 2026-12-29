//! Turns the network's estimates into sound: one gate for the caller and a gain for each of 8 bands.
use crate::estimator::{Network, State};
use crate::spectrum;
use std::f32::consts::PI;
use std::sync::{Arc, OnceLock};
use wide::{f32x8 as F, i16x8 as S, i32x8 as I};

const SIDE: usize = 3;
/// Samples filtered at a time.
const PIECE: usize = 512;
type Taps = [f32; SIDE + 1];
type Basis = [Taps; 8];
const RATES: [u32; 6] = [8000, 16000, 24000, 32000, 44100, 48000];

/// How the network's estimates become gains.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Weights of the two "is the caller speaking" outputs in the gate score.
    pub audible: f32,
    pub share: f32,
    /// The gate is closed below `low` and fully open above `high`.
    pub low: f32,
    pub high: f32,
    /// What remains of the gate score after each 32 ms, so word endings survive.
    pub release: f32,
    /// How strongly the 8 band gains act while the gate is open, 0 to 1.
    pub mask: f32,
    /// A sample leaves at the latest this many ms after it came in, 1 to 48. Less delay costs a few beginnings of words.
    pub delay_ms: u32,
}

impl Settings {
    /// The settings each network was scored with.
    pub fn for_width(width: usize) -> Self {
        Self {
            audible: 0.80,
            share: 0.20,
            low: 0.12,
            high: 0.56,
            release: 0.76,
            mask: if width == 32 { 0.86 } else { 0.95 },
            delay_ms: 48,
        }
    }

    fn usable(&self) -> bool {
        [self.audible, self.share, self.low, self.high]
            .iter()
            .all(|v| v.is_finite())
            && self.low < self.high
            && (0. ..=1.).contains(&self.release)
            && (0. ..=1.).contains(&self.mask)
            && (1..=48).contains(&self.delay_ms)
    }
}

// Fit the predicted gains with a short, symmetric FIR. The output retains
// the original bandwidth, including speech above the analysis Nyquist limit.
struct Filter {
    basis: &'static Basis,
    settings: Settings,
    hold: f32,
}

impl Filter {
    fn basis(rate: u32) -> Basis {
        let mut basis = [[0.; SIDE + 1]; 8];
        // Integrate in the source clock. Extend the top band above 8 kHz.
        for i in 0..64 {
            let f = (i as f32 + 0.5) / 64.;
            let band = (f * rate as f32 / 2000.) as usize;
            for (k, v) in basis[band.min(7)].iter_mut().enumerate() {
                *v += (PI * f * k as f32).cos() * [1., 0.88, 0.60, 0.30][k] / 64.;
            }
        }
        basis
    }

    fn new(rate: u32, settings: Settings) -> Result<Self, &'static str> {
        static BASES: [OnceLock<Basis>; RATES.len()] = [const { OnceLock::new() }; RATES.len()];
        let slot = RATES.iter().position(|&r| r == rate).ok_or("unsupported sample rate")?;
        Ok(Self {
            basis: BASES[slot].get_or_init(|| Self::basis(rate)),
            settings,
            hold: 0.,
        })
    }

    fn predict(&mut self, y: &[f32; 16]) -> Taps {
        let p = &self.settings;
        let score = p.audible * y[0] + p.share * y[1];
        self.hold = score.max(self.hold * p.release);
        let t = ((self.hold - p.low) / (p.high - p.low)).clamp(0., 1.);
        let gain = t * t * (3. - 2. * t);
        let mut taps = [0.; SIDE + 1];
        for (basis, &m) in self.basis.iter().zip(&y[8..]) {
            let mask = gain * ((1. - p.mask) + p.mask * m * m);
            for (t, b) in taps.iter_mut().zip(basis) {
                *t += mask * b;
            }
        }
        taps
    }
}

/// `x` begins 3 samples before the first output, which lies `at` samples into the ramp.
fn convolve<const RAMP: bool>(x: &[i16], dst: &mut [i16], taps: Taps, delta: Taps, at: usize) {
    let (blocks, tail) = dst.as_chunks_mut::<8>();
    for (i, out) in blocks.iter_mut().enumerate() {
        let chunk = &x[i * 8..i * 8 + 14];
        let load = |j: usize| {
            let raw: [i16; 8] = chunk[j..j + 8].try_into().unwrap();
            I::from_i16x8(S::from_array(raw)).round_float()
        };
        let coeff = |k: usize| {
            let start = F::splat(taps[k]);
            if RAMP {
                let time = F::from_array([0., 1., 2., 3., 4., 5., 6., 7.]) + F::splat((8 * i + at) as f32);
                start + time * F::splat(delta[k])
            } else {
                start
            }
        };
        let y = load(3) * coeff(0)
            + (load(2) + load(4)) * coeff(1)
            + (load(1) + load(5)) * coeff(2)
            + (load(0) + load(6)) * coeff(3);
        *out = S::from_i32x8_saturate(y.fast_round_int()).to_array();
    }
    // Only 44.1 kHz leaves a partial vector.
    for (n, out) in tail.iter_mut().enumerate() {
        let i = blocks.len() * 8 + n;
        let t = |k: usize| taps[k] + delta[k] * (i + at) as f32;
        let a = x[i + 3] as f32;
        let b = x[i + 2] as f32 + x[i + 4] as f32;
        let c = x[i + 1] as f32 + x[i + 5] as f32;
        let d = x[i] as f32 + x[i + 6] as f32;
        *out = (a * t(0) + b * t(1) + c * t(2) + d * t(3)).round_ties_even() as i16;
    }
}

/// The filter for one mono PCM16 microphone.
///
/// Every 32 ms the newest block of sound gives a decision. A sample leaves at the latest `delay` samples after it came in, under the
/// newest decision there is at that moment. With 48 ms that decision has always heard 16 ms or more beyond the sample.
pub struct Micro {
    network: Arc<Network>,
    tables: &'static spectrum::Tables,
    state: State,
    filter: Filter,
    /// The newest samples, silence before the call. The last one is sample number `taken` - 1 of the call.
    sound: Vec<i16>,
    block: usize,
    delay: usize,
    ramp: usize,
    /// Samples taken in, and given back.
    taken: usize,
    given: usize,
    /// Gains before and after the newest decision.
    old: Taps,
    new: Taps,
}

impl Micro {
    /// Rates: 8, 16, 24, 32, 44.1 and 48 kHz. Settings must be finite, with `low` below `high`.
    pub fn new(rate: u32, network: Arc<Network>, settings: Settings) -> Result<Self, &'static str> {
        if !settings.usable() {
            return Err("unusable settings");
        }
        let filter = Filter::new(rate, settings)?;
        let block = (rate as usize * 32 + 500) / 1000;
        let delay = rate as usize * settings.delay_ms as usize / 1000;
        let mut sound = Vec::with_capacity(2 * block + delay + SIDE);
        sound.resize(block + delay + SIDE, 0);
        Ok(Self {
            state: State::new(&network),
            network,
            tables: spectrum::Tables::shared(),
            filter,
            sound,
            block,
            delay,
            ramp: rate as usize / 125,
            taken: 0,
            given: 0,
            old: [0.; SIDE + 1],
            new: [0.; SIDE + 1],
        })
    }

    /// Delay to allow for when the host needs one output sample per input sample.
    pub fn delay_samples(&self) -> usize {
        self.delay
    }

    /// Samples taken in but not yet given back.
    pub fn pending(&self) -> usize {
        self.taken - self.given
    }

    /// Forget the call. Use it before another person takes the microphone.
    pub fn reset(&mut self) {
        self.state = State::new(&self.network);
        self.filter.hold = 0.;
        self.sound.clear();
        self.sound.resize(self.block + self.delay + SIDE, 0);
        self.taken = 0;
        self.given = 0;
        self.old.fill(0.);
        self.new.fill(0.);
    }

    fn decide(&mut self) {
        let power = spectrum::power(&self.sound[self.sound.len() - self.block..], self.tables);
        let next = self.filter.predict(&self.state.predict(&self.network, &power));
        // The first gains have nothing to come from.
        self.old = if self.taken == self.block { next } else { self.new };
        self.new = next;
        let spare = self.sound.len() - (self.block + self.delay + SIDE);
        self.sound.drain(..spare);
    }

    /// Give back every sample that the decision made after `from` samples is meant for. The next decision comes too late for them.
    fn give(&mut self, from: usize, emit: &mut impl FnMut(&[i16])) {
        // `now` is when a sample is due, so the decision is for those due from `from` until the next one.
        let end = (from + self.block).min(self.taken + self.delay - SIDE);
        let mut out = [0i16; PIECE];
        while self.given + self.delay < end {
            let now = self.given + self.delay;
            let into = now - from;
            let ramping = into < self.ramp && self.old != self.new;
            let mut n = (end - now).min(PIECE);
            if ramping {
                n = n.min(self.ramp - into);
            }
            let at = self.sound.len() + self.given - self.taken - SIDE;
            let x = &self.sound[at..at + n + 2 * SIDE];
            if ramping {
                let delta = std::array::from_fn(|k| (self.new[k] - self.old[k]) / self.ramp as f32);
                convolve::<true>(x, &mut out[..n], self.old, delta, into);
            } else if self.new == [0.; SIDE + 1] {
                out[..n].fill(0);
            } else {
                convolve::<false>(x, &mut out[..n], self.new, [0.; SIDE + 1], 0);
            }
            emit(&out[..n]);
            self.given += n;
        }
    }

    /// Take any number of samples. `emit` gets the filtered ones, aligned with the input, as they become ready.
    pub fn process(&mut self, mut samples: &[i16], mut emit: impl FnMut(&[i16])) {
        while !samples.is_empty() {
            let from = self.taken / self.block * self.block;
            let n = samples.len().min(from + self.block - self.taken);
            self.sound.extend_from_slice(&samples[..n]);
            self.taken += n;
            samples = &samples[n..];
            self.give(from, &mut emit);
            if self.taken == from + self.block {
                self.decide();
                self.give(self.taken, &mut emit);
            }
        }
    }

    /// Give back the remaining samples and forget the call.
    pub fn finish(&mut self, mut emit: impl FnMut(&[i16])) {
        let mut left = self.pending();
        let silence = [0; PIECE];
        while left != 0 {
            self.process(&silence, |x| {
                let n = left.min(x.len());
                emit(&x[..n]);
                left -= n;
            });
        }
        self.reset();
    }
}
