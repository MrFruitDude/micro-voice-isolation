//! Turns the network's estimates into sound: one gate for the caller and a gain for each of 8 bands.
use crate::estimator::{Network, State};
use crate::spectrum;
use std::f32::consts::PI;
use std::sync::{Arc, OnceLock};
use wide::{f32x8 as F, i16x8 as S, i32x8 as I};

const SIDE: usize = 3;
const MAX_HOP: usize = 48_000 * 32 / 1000;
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
        }
    }

    fn usable(&self) -> bool {
        [self.audible, self.share, self.low, self.high]
            .iter()
            .all(|v| v.is_finite())
            && self.low < self.high
            && (0. ..=1.).contains(&self.release)
            && (0. ..=1.).contains(&self.mask)
    }
}

// Fit the predicted gains with a short, symmetric FIR. The output retains
// the original bandwidth, including speech above the analysis Nyquist limit.
struct Filter {
    basis: &'static Basis,
    settings: Settings,
    last: Taps,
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
            last: [0.; SIDE + 1],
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

    fn apply(&mut self, x: &[i16], y: &mut [i16], prediction: &[f32; 16], first: bool) {
        let next = self.predict(prediction);
        let n = y.len();
        assert!(x.len() >= n + SIDE * 2);
        let blend = if first { 0 } else { n / 4 };
        let (ramp, rest) = y.split_at_mut(blend);
        if blend != 0 {
            let delta: Taps = std::array::from_fn(|k| (next[k] - self.last[k]) / blend as f32);
            convolve::<true>(x, ramp, self.last, delta);
        }
        if next == [0.; SIDE + 1] {
            rest.fill(0);
        } else {
            convolve::<false>(&x[blend..], rest, next, [0.; SIDE + 1]);
        }
        self.last = next;
    }
}

fn convolve<const RAMP: bool>(x: &[i16], dst: &mut [i16], taps: Taps, delta: Taps) {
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
                let time = F::from_array([0., 1., 2., 3., 4., 5., 6., 7.]) + F::splat((8 * i) as f32);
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
        let t = |k: usize| taps[k] + delta[k] * i as f32;
        let a = x[i + 3] as f32;
        let b = x[i + 2] as f32 + x[i + 4] as f32;
        let c = x[i + 1] as f32 + x[i + 5] as f32;
        let d = x[i] as f32 + x[i + 6] as f32;
        *out = (a * t(0) + b * t(1) + c * t(2) + d * t(3)).round_ties_even() as i16;
    }
}

/// The filter for one mono PCM16 microphone.
pub struct Micro {
    network: Arc<Network>,
    tables: &'static spectrum::Tables,
    state: State,
    filter: Filter,
    input: Box<[i16]>,
    hop: usize,
    filled: usize,
    first: bool,
}

impl Micro {
    /// Rates: 8, 16, 24, 32, 44.1 and 48 kHz. Settings must be finite, with `low` below `high`.
    pub fn new(rate: u32, network: Arc<Network>, settings: Settings) -> Result<Self, &'static str> {
        if !settings.usable() {
            return Err("unusable settings");
        }
        let filter = Filter::new(rate, settings)?;
        let hop = (rate as usize * 32 + 500) / 1000;
        Ok(Self {
            state: State::new(&network),
            network,
            tables: spectrum::Tables::shared(),
            filter,
            input: vec![0; SIDE + hop / 2 + hop].into_boxed_slice(),
            hop,
            filled: 0,
            first: true,
        })
    }

    /// Delay to allow for when the host needs one output sample per input sample: 48 ms.
    pub fn delay_samples(&self) -> usize {
        self.input.len() - SIDE
    }

    /// Samples taken in but not yet given back.
    pub fn pending(&self) -> usize {
        self.filled + if self.first { 0 } else { self.hop / 2 }
    }

    /// Forget the call. Use it before another person takes the microphone.
    pub fn reset(&mut self) {
        self.state = State::new(&self.network);
        self.filter.last.fill(0.);
        self.filter.hold = 0.;
        self.input.fill(0);
        self.filled = 0;
        self.first = true;
    }

    fn advance(&mut self) -> &[i16] {
        let hop = self.hop;
        let split = SIDE + hop / 2;
        let power = spectrum::power(&self.input[split..], self.tables);
        let gains = self.state.predict(&self.network, &power);
        let mut scratch = [0; MAX_HOP];
        self.filter.apply(&self.input, &mut scratch[..hop], &gains, self.first);
        let start = if self.first { hop / 2 } else { 0 };
        self.input.copy_within(hop.., 0);
        // Only the last half-hop and the FIR margin carry over. Use the rest
        // as a queue, overwriting output with new input at the same rate.
        self.input[split..split + start].fill(0);
        self.input[split + start..].copy_from_slice(&scratch[start..hop]);
        self.first = false;
        self.filled = 0;
        &self.input[split + start..]
    }

    /// Take any number of samples. `emit` gets the filtered ones, aligned with the input, as they become ready.
    pub fn process(&mut self, mut samples: &[i16], mut emit: impl FnMut(&[i16])) {
        let hop = self.hop;
        while !samples.is_empty() {
            let n = samples.len().min(hop - self.filled);
            let start = SIDE + hop / 2 + self.filled;
            self.input[start..start + n].copy_from_slice(&samples[..n]);
            self.filled += n;
            samples = &samples[n..];
            if self.filled == hop {
                emit(self.advance());
            }
        }
    }

    /// Give back the remaining samples and forget the call.
    pub fn finish(&mut self, mut emit: impl FnMut(&[i16])) {
        let mut left = self.pending();
        while left != 0 {
            let start = SIDE + self.hop / 2 + self.filled;
            self.input[start..].fill(0);
            let output = self.advance();
            let n = left.min(output.len());
            emit(&output[..n]);
            left -= n;
        }
        self.reset();
    }
}
