//! A fixed, analysis-only 256-point transform. The first pass operates on
//! eight interleaved sequences at once. After the transpose each lane is a bin.
use std::f32::consts::{FRAC_1_SQRT_2, PI, TAU};
use std::sync::OnceLock;
use wide::f32x8 as V;

#[derive(Default, Clone, Copy)]
struct Complex {
    re: V,
    im: V,
}

impl Complex {
    fn phase(angle: impl Fn(usize) -> f32) -> Self {
        Self {
            re: V::from_array(std::array::from_fn(|i| angle(i).cos())),
            im: V::from_array(std::array::from_fn(|i| angle(i).sin())),
        }
    }

    #[inline(always)]
    fn rotate(self, w: Self) -> Self {
        Self {
            re: self.re.mul_sub(w.re, self.im * w.im),
            im: self.re.mul_add(w.im, self.im * w.re),
        }
    }

    #[inline(always)]
    fn add(self, b: Self) -> Self {
        Self {
            re: self.re + b.re,
            im: self.im + b.im,
        }
    }

    #[inline(always)]
    fn sub(self, b: Self) -> Self {
        Self {
            re: self.re - b.re,
            im: self.im - b.im,
        }
    }

    #[inline(always)]
    fn turn(self) -> Self {
        Self {
            re: self.im,
            im: -self.re,
        }
    }

    #[inline(always)]
    fn power(self) -> V {
        self.re.mul_add(self.re, self.im * self.im)
    }
}

pub(crate) struct Tables {
    window: [V; 32],
    inner: [Complex; 22],
    outer: [[Complex; 8]; 4],
}

impl Tables {
    pub(crate) fn shared() -> &'static Self {
        static TABLES: OnceLock<Tables> = OnceLock::new();
        TABLES.get_or_init(|| Self {
            window: std::array::from_fn(|n| {
                V::from_array(std::array::from_fn(|j| {
                    let i = (8 * n + j) as f32;
                    (0.25 + 0.75 * ((i + 0.5) * PI / 256.).sin()) / 32768.
                }))
            }),
            inner: std::array::from_fn(|i| Complex::phase(|_| -TAU * i as f32 / 32.)),
            outer: std::array::from_fn(|m| {
                std::array::from_fn(|j| Complex::phase(|k| -TAU * (j * (8 * m + k)) as f32 / 256.))
            }),
        })
    }
}

#[inline(always)]
fn four(a: Complex, b: Complex, c: Complex, d: Complex) -> [Complex; 4] {
    let (ac, bd) = (a.add(c), b.add(d));
    let (diff, cross) = (a.sub(c), b.sub(d).turn());
    [ac.add(bd), diff.add(cross), ac.sub(bd), diff.sub(cross)]
}

#[inline(always)]
fn eight(a: [Complex; 8]) -> [Complex; 8] {
    let even = four(a[0], a[2], a[4], a[6]);
    let odd = four(a[1], a[3], a[5], a[7]);
    let v = V::splat(FRAC_1_SQRT_2);
    let odd = [
        odd[0],
        odd[1].rotate(Complex { re: v, im: -v }),
        odd[2].turn(),
        odd[3].rotate(Complex { re: -v, im: -v }),
    ];
    std::array::from_fn(|j| {
        if j < 4 {
            even[j].add(odd[j])
        } else {
            even[j - 4].sub(odd[j - 4])
        }
    })
}

// Samples remain in PCM units until windowing. Analyze a uniform average of
// each 125 us, while the synthesis filter operates on the original samples.
#[inline(always)]
fn window<const STRIDE: usize>(samples: &[i16], w: &Tables) -> [V; 32] {
    assert_eq!(samples.len(), STRIDE * 256);
    let mut result = [V::ZERO; 32];
    for ((out, &win), group) in result
        .iter_mut()
        .zip(&w.window)
        .zip(samples.chunks_exact(STRIDE * 8))
    {
        let mut lane = [0.; 8];
        for (y, x) in lane.iter_mut().zip(group.as_chunks::<STRIDE>().0) {
            *y = x.iter().map(|&v| i32::from(v)).sum::<i32>() as f32;
        }
        *out = V::from_array(lane) * (win * V::splat(1. / STRIDE as f32));
    }
    result
}

fn analyze(x: &[V; 32], w: &Tables) -> [f32; 128] {
    let mut parts = [[Complex::default(); 8]; 4];
    for (s, output) in parts.iter_mut().enumerate() {
        let values = std::array::from_fn(|j| Complex {
            re: x[s + 4 * j],
            im: V::ZERO,
        });
        *output = eight(values);
    }

    let mut freq = [[Complex::default(); 8]; 4];
    for i in 0..8 {
        let z = four(
            parts[0][i],
            parts[1][i].rotate(w.inner[i]),
            parts[2][i].rotate(w.inner[2 * i]),
            parts[3][i].rotate(w.inner[3 * i]),
        );
        for j in 0..4 {
            freq[j][i] = z[j];
        }
    }

    let mut power = [0.; 128];
    for (m, row) in freq.into_iter().enumerate() {
        let re = V::transpose(row.map(|z| z.re));
        let im = V::transpose(row.map(|z| z.im));
        let z = eight(std::array::from_fn(|j| {
            Complex {
                re: re[j],
                im: im[j],
            }
            .rotate(w.outer[m][j])
        }));
        for (b, bin) in z[..4].iter().enumerate() {
            let start = b * 32 + m * 8;
            power[start..start + 8].copy_from_slice(&bin.power().to_array());
        }
    }
    power
}

pub(crate) fn power(samples: &[i16], w: &Tables) -> [f32; 128] {
    let time = match samples.len() {
        256 => window::<1>(samples, w),
        512 => window::<2>(samples, w),
        768 => window::<3>(samples, w),
        1024 => window::<4>(samples, w),
        1536 => window::<6>(samples, w),
        // A 44.1 kHz block does not contain an integer number of samples per 125 us.
        _ => std::array::from_fn(|i| {
            let mut lane = [0.; 8];
            for (j, v) in lane.iter_mut().enumerate() {
                let k = i * 8 + j;
                let lo = k * samples.len() / 256;
                let hi = (k + 1) * samples.len() / 256;
                *v = samples[lo..hi].iter().map(|&x| x as f32).sum::<f32>() / (hi - lo) as f32;
            }
            V::from_array(lane) * w.window[i]
        }),
    };
    analyze(&time, w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_bins_match_direct_transform() {
        let samples: [i16; 256] = std::array::from_fn(|i| (i * i * 149 + 2731 * i) as i16);
        let w = Tables::shared();
        let x = window::<1>(&samples, w).map(|v| v.to_array());
        let got = power(&samples, w);
        for (k, actual) in got.into_iter().enumerate() {
            let (mut real, mut imaginary) = (0., 0.);
            for (i, &v) in x.as_flattened().iter().enumerate() {
                let phase = -std::f64::consts::TAU * (i * k) as f64 / 256.;
                let (sin, cos) = phase.sin_cos();
                real += f64::from(v) * cos;
                imaginary += f64::from(v) * sin;
            }
            let want = (real * real + imaginary * imaginary) as f32;
            assert!(
                (actual - want).abs() <= 0.00008 * (1. + want),
                "bin {k}: {actual} vs {want}"
            );
        }
    }
}
