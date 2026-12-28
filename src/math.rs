//! Matrix layout and activations. Adapted from a Rust port of Nearfield (Apache-2.0, see NOTICE).

/// Rows are stored in tiles of 16 outputs, so one tile updates 16 independent sums.
pub(crate) type Matrix<W, const IN: usize, const TILES: usize> = [[[W; 16]; IN]; TILES];

#[inline(always)]
fn mac(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_feature = "fma", target_arch = "aarch64")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

// Least-squares odd rational fit on [-9, 9]. Unlike scalar libm calls,
// these operations vectorize across all the gates of a layer.
#[inline(always)]
pub(crate) fn tanh(x: f32) -> f32 {
    let x = x.clamp(-9., 9.);
    let s = x * x;
    let p = mac(s, 1.349_471_4e-8, 2.069_877_2e-5);
    let p = mac(s, p, 3.500_506e-3);
    let p = mac(s, p, 0.133_849_71);
    let p = mac(s, p, 0.999_999_94);
    let q = mac(s, 7.830_575e-7, 3.294_061e-4);
    let q = mac(s, q, 0.025_895_1);
    let q = mac(s, q, 0.467_182_73);
    let q = mac(s, q, 1.);
    (x * p / q).clamp(-1., 1.)
}

#[inline(always)]
pub(crate) fn sigmoid(x: f32) -> f32 {
    0.5 + 0.5 * tanh(x * 0.5)
}

/// GRU step with the reset gate applied after the recurrent product. Order: update, reset, new.
pub(crate) fn gru<const H: usize>(h: &mut [f32; H], wx: &[f32], rh: &[f32]) {
    assert_eq!(wx.len(), H * 3);
    assert_eq!(rh.len(), H * 3);
    for i in 0..H {
        let z = sigmoid(wx[i] + rh[i]);
        let r = sigmoid(wx[H + i] + rh[H + i]);
        let n = tanh(wx[2 * H + i] + r * rh[2 * H + i]);
        h[i] = z * h[i] + (1. - z) * n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_error_is_bounded() {
        for i in -20000..=20000 {
            let x = i as f32 * 0.001;
            assert!((tanh(x) - x.tanh()).abs() < 5e-7);
            assert!((sigmoid(x) - 1. / (1. + (-x).exp())).abs() < 4e-7);
        }
    }
}
