//! The network: 80 features, one dense layer, two GRUs and 16 outputs, once per 32 ms.
//! The order of the packed layers matches `pack` in training/net.py.
use crate::math::{Matrix, gru, sigmoid, tanh};
use bytemuck::{Pod, Zeroable};
use std::sync::Arc;
use wide::{f32x8 as V, i8x16, i16x8 as Narrow, i16x16 as Pair, i32x8 as Acc};

/// Shared, read-only weights. Load once and clone the `Arc` for every call.
pub struct Network(Weights);

enum Weights {
    W32(Box<w32::Parameters>),
    W64(Box<w64::Parameters>),
    W128(Box<w128::Parameters>),
}

impl Network {
    /// Read a packed `.nfw` file. Its size says which network it is.
    pub fn from_bytes(bytes: &[u8]) -> Result<Arc<Self>, &'static str> {
        let weights = match bytes.len() {
            w32::BYTES => w32::Parameters::load(bytes).map(Weights::W32),
            w64::BYTES => w64::Parameters::load(bytes).map(Weights::W64),
            w128::BYTES => w128::Parameters::load(bytes).map(Weights::W128),
            _ => return Err("not a Micro weights file"),
        };
        Ok(Arc::new(Self(weights.ok_or("damaged Micro weights file")?)))
    }

    /// Units per layer: 32, 64 or 128.
    pub fn width(&self) -> usize {
        match self.0 {
            Weights::W32(_) => 32,
            Weights::W64(_) => 64,
            Weights::W128(_) => 128,
        }
    }
}

// Stored in place: a call holds one, and boxing would only add a pointer to follow.
#[expect(clippy::large_enum_variant)]
#[derive(Clone)]
enum Memory {
    W32(w32::State),
    W64(w64::State),
    W128(w128::State),
}

/// Everything the network remembers about one call.
#[derive(Clone)]
pub(crate) struct State {
    history: History,
    memory: Memory,
}

impl State {
    pub(crate) fn new(network: &Network) -> Self {
        let memory = match network.0 {
            Weights::W32(_) => Memory::W32(Default::default()),
            Weights::W64(_) => Memory::W64(Default::default()),
            Weights::W128(_) => Memory::W128(Default::default()),
        };
        Self {
            history: History::default(),
            memory,
        }
    }

    pub(crate) fn predict(&mut self, network: &Network, power: &[f32; 128]) -> [f32; 16] {
        let features = quantize(&self.history.features(power), 4096.);
        match (&network.0, &mut self.memory) {
            (Weights::W32(w), Memory::W32(s)) => s.predict(w, &features),
            (Weights::W64(w), Memory::W64(s)) => s.predict(w, &features),
            (Weights::W128(w), Memory::W128(s)) => s.predict(w, &features),
            _ => unreachable!("state and network are created together"),
        }
    }
}

/// Running averages and peaks behind the loudness features.
#[derive(Clone)]
struct History {
    avg: [i16; 32],
    peak: [f32; 8],
    maximum: f32,
}

impl Default for History {
    fn default() -> Self {
        Self {
            avg: [0; 32],
            peak: [-10.; 8],
            maximum: -10.,
        }
    }
}

// The exponent gives the integer log2. Using the mantissa linearly avoids
// transcendental functions and exactly matches the feature used in training.
fn log_energy(power: f32) -> f32 {
    ((power + 1e-9).to_bits() as i32 - 1065353216) as f32 * (1. / 67108864.) + 1.
}

fn pool<const WIDTH: usize>(power: &[f32], dst: &mut [f32]) {
    for (x, y) in power.as_chunks::<WIDTH>().0.iter().zip(dst) {
        *y = x.iter().sum::<f32>() / WIDTH as f32;
    }
}

impl History {
    fn features(&mut self, power: &[f32; 128]) -> [f32; 80] {
        let mut bands = [0.; 32];
        pool::<2>(&power[..32], &mut bands[..16]);
        pool::<4>(&power[32..64], &mut bands[16..24]);
        pool::<8>(&power[64..], &mut bands[24..]);
        let mut features = [0.; 80];
        let mut avg = [0.; 32];
        for i in 0..32 {
            let value = log_energy(bands[i]);
            avg[i] = 0.09 * value + (0.91 / 8192.) * self.avg[i] as f32;
            features[i] = value;
            features[i + 32] = value - avg[i];
        }
        self.avg = quantize(&avg, 8192.);
        let mut coarse = [0.; 8];
        pool::<4>(&bands, &mut coarse);
        let coarse = coarse.map(log_energy);
        self.maximum = (self.maximum - 0.003).max(coarse.into_iter().fold(-10., f32::max));
        for i in 0..8 {
            self.peak[i] = (self.peak[i] - 0.006).max(coarse[i]);
            features[i + 64] = coarse[i] - self.peak[i];
            features[i + 72] = coarse[i] - self.maximum;
        }
        features
    }
}

#[inline(always)]
fn quantize<const N: usize>(x: &[f32; N], scale: f32) -> [i16; N] {
    assert_eq!(N % 8, 0);
    let scale = V::splat(scale);
    let mut q = [0i16; N];
    for (dst, src) in q.as_chunks_mut::<8>().0.iter_mut().zip(x.as_chunks::<8>().0) {
        let values = (V::from_array(*src) * scale).fast_round_int();
        *dst = Narrow::from_i32x8_saturate(values).to_array();
    }
    q
}

/// How a weight is kept in memory. Files always hold 16 bits.
trait Stored: Pod + Into<i64> {
    fn widen(row: [Self; 16]) -> Pair;

    /// Take over one tile of a file. Returns the factor by which each output's scale changes.
    fn store<const IN: usize>(file: &[[i16; 16]; IN], tile: &mut [[Self; 16]; IN]) -> [f32; 16];
}

impl Stored for i16 {
    #[inline(always)]
    fn widen(row: [Self; 16]) -> Pair {
        Pair::from_array(row)
    }

    fn store<const IN: usize>(file: &[[i16; 16]; IN], tile: &mut [[Self; 16]; IN]) -> [f32; 16] {
        *tile = *file;
        [1.; 16]
    }
}

/// Half the memory to read on every step, for a network that was trained with weights this coarse.
impl Stored for i8 {
    #[inline(always)]
    fn widen(row: [Self; 16]) -> Pair {
        Pair::from_i8x16(i8x16::from_array(row))
    }

    fn store<const IN: usize>(file: &[[i16; 16]; IN], tile: &mut [[Self; 16]; IN]) -> [f32; 16] {
        // Two rows hold two inputs for each of the 16 outputs: eight outputs in the first row, eight in the second.
        let output = |row: usize, column: usize| row % 2 * 8 + column / 2;
        let mut largest = [1f32; 16];
        for (r, row) in file.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                let top = &mut largest[output(r, c)];
                *top = top.max(f32::from(v).abs());
            }
        }
        for (r, (row, dst)) in file.iter().zip(tile).enumerate() {
            for (c, (&v, w)) in row.iter().zip(dst).enumerate() {
                *w = (f32::from(v) * 127. / largest[output(r, c)]).round() as i8;
            }
        }
        largest.map(|top| top / 127.)
    }
}

/// The sums of `G` tiles, side by side. Memory is the slow part: a live call mostly finds its weights in no cache.
#[inline(always)]
fn dot<W: Stored, const N: usize, const G: usize>(q: &[i16; N], tiles: &[[[W; 16]; N]; G]) -> [[Acc; 2]; G] {
    let mut acc = [[Acc::ZERO; 2]; G];
    let tiles = tiles.each_ref().map(|t| t.as_chunks::<2>().0);
    for (i, pair) in q.as_chunks::<2>().0.iter().enumerate() {
        let lanes: Pair = bytemuck::cast(Acc::splat(bytemuck::cast(*pair)));
        for (sum, rows) in acc.iter_mut().zip(tiles) {
            sum[0] += W::widen(rows[i][0]).dot(lanes);
            sum[1] += W::widen(rows[i][1]).dot(lanes);
        }
    }
    acc
}

#[inline(always)]
fn linear<W: Stored, const N: usize, const T: usize, const O: usize>(
    q: &[i16; N],
    matrix: &Matrix<W, N, T>,
    unscale: &[f32; O],
    bias: &[f32; O],
) -> [f32; O] {
    assert_eq!(O, T * 16);
    assert_eq!(N % 2, 0);
    let mut acc = [[Acc::ZERO; 2]; T];
    // The 12 sums of 6 tiles fit in AVX2's 16 registers, so nothing but weights moves through memory.
    let (groups, rest) = matrix.as_chunks::<6>();
    let (sums, last) = acc.as_chunks_mut::<6>();
    for (sum, tiles) in sums.iter_mut().zip(groups) {
        *sum = dot(q, tiles);
    }
    for (sum, tile) in last.iter_mut().zip(rest) {
        [*sum] = dot(q, std::array::from_ref(tile));
    }
    let mut output = [0.; O];
    for (((y, total), s), b) in output
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(acc.as_flattened())
        .zip(unscale.as_chunks::<8>().0)
        .zip(bias.as_chunks::<8>().0)
    {
        *y = total
            .round_float()
            .mul_add(V::from_array(*s), V::from_array(*b))
            .to_array();
    }
    output
}

struct Reader<'a> {
    rest: &'a [u8],
    finite: bool,
}

impl Reader<'_> {
    fn fill<T: Pod>(&mut self, out: &mut [T]) {
        let out: &mut [u8] = bytemuck::cast_slice_mut(out);
        let (now, rest) = self.rest.split_at(out.len());
        out.copy_from_slice(now);
        self.rest = rest;
    }

    /// A single number that is not finite would make every sample full scale.
    fn numbers(&mut self, out: &mut [f32]) {
        self.fill(out);
        self.finite &= out.iter().all(|v| v.is_finite());
    }

    /// A matrix and the scale of each of its outputs.
    fn matrix<W: Stored, const IN: usize, const TILES: usize>(
        &mut self,
        out: &mut Matrix<W, IN, TILES>,
        scales: &mut [f32],
    ) {
        let mut file = [[0; 16]; IN];
        let factors = out.each_mut().map(|tile| {
            self.fill(file.as_flattened_mut());
            W::store(&file, tile)
        });
        self.numbers(scales);
        for (scale, factor) in scales.iter_mut().zip(factors.as_flattened()) {
            *scale *= factor;
        }
    }
}

/// Every output's weights must fit a 32-bit sum for any 16-bit input, including partial sums.
#[cfg(test)]
fn bounded<W: Stored, const IN: usize, const TILES: usize>(matrix: &Matrix<W, IN, TILES>) -> bool {
    matrix.iter().all(|tile| {
        (0..16).all(|column| {
            let lane = column % 8 * 2;
            let sum: i64 = tile
                .as_chunks::<2>()
                .0
                .iter()
                .flat_map(|pair| &pair[column / 8][lane..lane + 2])
                .map(|&v| v.into().abs())
                .sum();
            sum * 32768 <= i64::from(i32::MAX)
        })
    })
}

// Array lengths cannot depend on a generic width in stable Rust, so each width is its own module.
macro_rules! width {
    ($name:ident, $h:literal, $weight:ty) => {
        mod $name {
            use super::*;

            const H: usize = $h;
            const H3: usize = 3 * H;
            /// Of the file: 16-bit weights, then a scale and an offset for every output.
            pub(super) const BYTES: usize = 2 * (80 * H + 4 * H * H3 + H3 * 16) + 8 * (H + 4 * H3 + 16);

            #[repr(C)]
            #[derive(Clone, Copy, Zeroable)]
            struct Layer {
                input: Matrix<$weight, H, { H3 / 16 }>,
                input_scale: [f32; H3],
                input_bias: [f32; H3],
                recurrent: Matrix<$weight, H, { H3 / 16 }>,
                recurrent_scale: [f32; H3],
                recurrent_bias: [f32; H3],
            }

            #[repr(C, align(64))]
            #[derive(Clone, Copy, Zeroable)]
            pub(super) struct Parameters {
                embedding: Matrix<$weight, 80, { H / 16 }>,
                embedding_scale: [f32; H],
                bias: [f32; H],
                first: Layer,
                second: Layer,
                head: Matrix<$weight, H3, 1>,
                head_scale: [f32; 16],
                offset: [f32; 16],
            }

            impl Parameters {
                pub(super) fn load(bytes: &[u8]) -> Option<Box<Self>> {
                    let mut p: Box<Self> = bytemuck::zeroed_box();
                    let mut r = Reader {
                        rest: bytes,
                        finite: true,
                    };
                    r.matrix(&mut p.embedding, &mut p.embedding_scale);
                    r.numbers(&mut p.bias);
                    for layer in [&mut p.first, &mut p.second] {
                        r.matrix(&mut layer.input, &mut layer.input_scale);
                        r.numbers(&mut layer.input_bias);
                        r.matrix(&mut layer.recurrent, &mut layer.recurrent_scale);
                        r.numbers(&mut layer.recurrent_bias);
                    }
                    r.matrix(&mut p.head, &mut p.head_scale);
                    r.numbers(&mut p.offset);
                    assert!(r.rest.is_empty());
                    r.finite.then_some(p)
                }

                #[cfg(test)]
                pub(super) fn bounded(&self) -> bool {
                    let layer = |l: &Layer| bounded(&l.input) && bounded(&l.recurrent);
                    bounded(&self.embedding) && layer(&self.first) && layer(&self.second) && bounded(&self.head)
                }
            }

            impl Layer {
                fn run(&self, x: &[i16; H], state: &mut [i16; H]) {
                    let wx = linear(x, &self.input, &self.input_scale, &self.input_bias);
                    let rh = linear(
                        state,
                        &self.recurrent,
                        &self.recurrent_scale,
                        &self.recurrent_bias,
                    );
                    let mut hidden = state.map(|v| v as f32 * (1. / 32767.));
                    gru(&mut hidden, &wx, &rh);
                    *state = quantize(&hidden, 32767.);
                }
            }

            #[derive(Clone)]
            pub(super) struct State {
                previous: [i16; H],
                first: [i16; H],
                second: [i16; H],
            }

            impl Default for State {
                fn default() -> Self {
                    Self {
                        previous: [0; H],
                        first: [0; H],
                        second: [0; H],
                    }
                }
            }

            impl State {
                pub(super) fn predict(&mut self, w: &Parameters, features: &[i16; 80]) -> [f32; 16] {
                    let h = linear(features, &w.embedding, &w.embedding_scale, &w.bias).map(tanh);
                    let h = quantize(&h, 32767.);
                    w.first.run(&h, &mut self.first);
                    w.second.run(&self.first, &mut self.second);
                    let context: [i16; H3] = bytemuck::cast([self.previous, self.first, self.second]);
                    self.previous = h;
                    linear(&context, &w.head, &w.head_scale, &w.offset).map(sigmoid)
                }
            }
        }
    };
}
width!(w32, 32, i16);
width!(w64, 64, i16);
width!(w128, 128, i8);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipped_weights_fit_signed_accumulators() {
        for width in [32, 64, 128] {
            let path = format!("{}/weights/micro-{width}.nfw", env!("CARGO_MANIFEST_DIR"));
            let network = Network::from_bytes(&std::fs::read(path).unwrap()).unwrap();
            assert_eq!(network.width(), width);
            assert!(match &network.0 {
                Weights::W32(w) => w.bounded(),
                Weights::W64(w) => w.bounded(),
                Weights::W128(w) => w.bounded(),
            });
        }
        assert!(Network::from_bytes(&[0; 100]).is_err());
        assert!(Network::from_bytes(&[0; w32::BYTES]).is_ok());
        assert!(Network::from_bytes(&[255; w32::BYTES]).is_err());
    }
}
