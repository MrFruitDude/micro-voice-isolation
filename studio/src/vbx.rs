//! Pure-Rust PLDA + VBx speaker diarization on top of pyannote segmentation
//! and WeSpeaker embeddings (Apache-2.0 BUTSpeechFIT/VBx equations, zero
//! external linear-algebra or zip crates).
use crate::{
    RATE,
    diarize::{self, CENTER, CHUNK, ChunkSeg, STEP},
    discover::{Encoder, SpeakerProfile},
    speakers::MAX_SPEAKERS,
};
use anyhow::{Context, Result, bail, ensure};
use ort::session::Session;
use std::{collections::HashMap, fs, ops::Range, path::Path};

const VBX_FA: f64 = 0.10;
const VBX_FB: f64 = 0.80;
const VBX_LOOP_P: f64 = 0.0;
const VBX_AHC_DIST: f64 = 0.60;
const VBX_MAX_ITER: usize = 20;
const VBX_TOL: f64 = 1e-4;
const MIN_OFF_SEC: f64 = 0.10;
const MIN_ON_SEC: f64 = 0.12;
const VBX_STEP_SAMPLES: usize = RATE; // 1.0 s sliding chunks

const POWERSET: [[f32; 3]; 7] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 1.0, 0.0],
    [1.0, 0.0, 1.0],
    [0.0, 1.0, 1.0],
];

/// Parsed NumPy array (1D or 2D f64).
struct NpyArray {
    shape: Vec<usize>,
    data: Vec<f64>,
}

/// Read all uncompressed (`ZIP_STORED`, method 0) `.npy` entries from an `.npz` file.
fn read_npz(path: &Path) -> Result<HashMap<String, NpyArray>> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let mut map = HashMap::new();
    let mut pos = 0usize;
    while pos + 30 <= bytes.len() {
        if &bytes[pos..pos + 4] != b"PK\x03\x04" {
            break;
        }
        let method = u16::from_le_bytes([bytes[pos + 8], bytes[pos + 9]]);
        let comp_sz =
            u32::from_le_bytes([bytes[pos + 18], bytes[pos + 19], bytes[pos + 20], bytes[pos + 21]])
                as usize;
        let name_len = u16::from_le_bytes([bytes[pos + 26], bytes[pos + 27]]) as usize;
        let extra_len = u16::from_le_bytes([bytes[pos + 28], bytes[pos + 29]]) as usize;
        let name_start = pos + 30;
        let data_start = name_start + name_len + extra_len;
        let data_end = data_start + comp_sz;
        ensure!(data_end <= bytes.len(), "truncated zip entry in {}", path.display());
        ensure!(
            method == 0,
            "compressed npz entry not supported (method={method}) in {}",
            path.display()
        );
        let name = std::str::from_utf8(&bytes[name_start..name_start + name_len])
            .context("invalid zip entry name")?;
        if let Some(key) = name.strip_suffix(".npy") {
            let arr = parse_npy(&bytes[data_start..data_end])?;
            map.insert(key.to_owned(), arr);
        }
        pos = data_end;
    }
    Ok(map)
}

fn parse_npy(buf: &[u8]) -> Result<NpyArray> {
    ensure!(buf.len() >= 10 && &buf[..6] == b"\x93NUMPY", "invalid npy magic");
    let major = buf[6];
    let (hdr_start, hdr_len) = if major == 1 {
        (8usize, u16::from_le_bytes([buf[8], buf[9]]) as usize)
    } else if major == 2 || major == 3 {
        ensure!(buf.len() >= 12, "truncated npy v2 header");
        (
            12usize,
            u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize,
        )
    } else {
        bail!("unsupported npy version {major}");
    };
    let body_start = if major == 1 {
        10 + hdr_len
    } else {
        hdr_start + hdr_len
    };
    ensure!(body_start <= buf.len(), "truncated npy header");
    let hdr_bytes = if major == 1 {
        &buf[10..body_start]
    } else {
        &buf[hdr_start..body_start]
    };
    let hdr = std::str::from_utf8(hdr_bytes).context("invalid npy header utf8")?;

    // Parse descr (<f8 or <f4) and shape tuple.
    let is_f64 = hdr.contains("'<f8'") || hdr.contains("\"<f8\"") || hdr.contains("'=f8'");
    let is_f32 = hdr.contains("'<f4'") || hdr.contains("\"<f4\"") || hdr.contains("'=f4'");
    ensure!(is_f64 || is_f32, "unsupported npy dtype in header: {hdr}");

    let shape_pos = hdr.find("'shape'").or_else(|| hdr.find("\"shape\"")).context("missing shape")?;
    let lp = hdr[shape_pos..].find('(').context("missing shape '('")? + shape_pos + 1;
    let rp = hdr[lp..].find(')').context("missing shape ')'")? + lp;
    let shape: Vec<usize> = hdr[lp..rp]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().context("invalid shape dim"))
        .collect::<Result<Vec<_>>>()?;

    let total: usize = shape.iter().product();
    let payload = &buf[body_start..];
    let mut data = Vec::with_capacity(total);
    if is_f64 {
        ensure!(payload.len() >= total * 8, "truncated f64 npy body");
        for chunk in payload[..total * 8].chunks_exact(8) {
            data.push(f64::from_le_bytes(chunk.try_into().unwrap()));
        }
    } else {
        ensure!(payload.len() >= total * 4, "truncated f32 npy body");
        for chunk in payload[..total * 4].chunks_exact(4) {
            data.push(f64::from(f32::from_le_bytes(chunk.try_into().unwrap())));
        }
    }
    Ok(NpyArray { shape, data })
}

/// Invert a general square matrix (n x n, row-major) via Gauss-Jordan with partial pivoting.
fn invert_square(a: &[f64], n: usize) -> Result<Vec<f64>> {
    let mut m = a.to_vec();
    let mut inv = vec![0.0f64; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0;
    }
    for col in 0..n {
        let mut piv_r = col;
        let mut piv_v = m[col * n + col].abs();
        for r in (col + 1)..n {
            let v = m[r * n + col].abs();
            if v > piv_v {
                piv_v = v;
                piv_r = r;
            }
        }
        ensure!(piv_v > 1e-18, "singular matrix in PLDA inversion");
        if piv_r != col {
            for c in 0..n {
                m.swap(col * n + c, piv_r * n + c);
                inv.swap(col * n + c, piv_r * n + c);
            }
        }
        let d = m[col * n + col];
        for c in 0..n {
            m[col * n + c] /= d;
            inv[col * n + c] /= d;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let f = m[r * n + col];
            if f != 0.0 {
                for c in 0..n {
                    m[r * n + c] -= f * m[col * n + c];
                    inv[r * n + c] -= f * inv[col * n + c];
                }
            }
        }
    }
    Ok(inv)
}

/// Cholesky factorization A = L * L^T for symmetric positive-definite n x n matrix.
fn cholesky(a: &[f64], n: usize) -> Result<Vec<f64>> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                ensure!(sum > 1e-18, "non-positive-definite matrix in Cholesky");
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

/// Invert a lower-triangular n x n matrix L.
fn invert_lower(l: &[f64], n: usize) -> Vec<f64> {
    let mut inv = vec![0.0f64; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0 / l[i * n + i];
        for j in 0..i {
            let mut sum = 0.0;
            for k in j..i {
                sum += l[i * n + k] * inv[k * n + j];
            }
            inv[i * n + j] = -sum / l[i * n + i];
        }
    }
    inv
}

/// Cyclic Jacobi symmetric eigensolver for n x n symmetric matrix A.
/// Returns (eigenvalues_desc, eigenvectors_as_rows_desc) where `v_i` is row `i`.
fn jacobi_eigh_desc(mut a: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..60 {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq < 1e-14 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let h = t * apq;
                a[p * n + p] = app - h;
                a[q * n + q] = aqq + h;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * n + p];
                    let arq = a[r * n + q];
                    let np = c * arp - s * arq;
                    let nq = s * arp + c * arq;
                    a[r * n + p] = np;
                    a[p * n + r] = np;
                    a[r * n + q] = nq;
                    a[q * n + r] = nq;
                }
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off < 1e-13 {
            break;
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j * n + j].total_cmp(&a[i * n + i]));
    let evals: Vec<f64> = order.iter().map(|&i| a[i * n + i]).collect();
    let mut evecs_cols = vec![0.0f64; n * n];
    for (new_c, &old_c) in order.iter().enumerate() {
        for r in 0..n {
            evecs_cols[r * n + new_c] = v[r * n + old_c];
        }
    }
    (evals, evecs_cols)
}

/// Matrix multiply C = A (m x k) * B (k x n).
fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    for i in 0..m {
        for p in 0..k {
            let aip = a[i * k + p];
            if aip == 0.0 {
                continue;
            }
            let b_row = &b[p * n..(p + 1) * n];
            let c_row = &mut c[i * n..(i + 1) * n];
            for j in 0..n {
                c_row[j] += aip * b_row[j];
            }
        }
    }
    c
}

pub(crate) struct Plda {
    mean1: Vec<f64>,   // (256,)
    lda: Vec<f64>,     // (256, 128) row-major
    mean2: Vec<f64>,   // (128,)
    mean: Vec<f64>,    // (128,)
    tr_mat: Vec<f64>,  // (128, 128) row-major: x_out = (norm - mean) * tr_mat^T
    pub psi: Vec<f64>, // (128,)
}

impl Plda {
    pub(crate) fn load(models_dir: &Path) -> Result<Option<Self>> {
        let xvec_path = models_dir.join("xvec_transform.npz");
        let plda_path = models_dir.join("plda.npz");
        if !xvec_path.is_file() || !plda_path.is_file() {
            return Ok(None);
        }
        let xv = read_npz(&xvec_path)?;
        let pl = read_npz(&plda_path)?;

        let mean1 = xv.get("mean1").context("missing mean1")?;
        let lda = xv.get("lda").context("missing lda")?;
        let mean2 = xv.get("mean2").context("missing mean2")?;
        let mu = pl.get("mu").context("missing mu")?;
        let tr = pl.get("tr").context("missing tr")?;
        let psi_src = pl.get("psi").context("missing psi")?;

        ensure!(
            mean1.shape == [256] && lda.shape == [256, 128] && mean2.shape == [128],
            "invalid xvec_transform shapes"
        );
        ensure!(
            mu.shape == [128] && tr.shape == [128, 128] && psi_src.shape == [128],
            "invalid plda shapes"
        );

        let d = 128usize;
        // Compute tr^T * tr and (tr^T / psi_src) * tr
        let mut tr_t = vec![0.0f64; d * d];
        let mut tr_t_div = vec![0.0f64; d * d];
        for r in 0..d {
            for c in 0..d {
                let val = tr.data[r * d + c];
                tr_t[c * d + r] = val;
                tr_t_div[c * d + r] = val / psi_src.data[r];
            }
        }
        let w_inv_src = matmul(&tr_t, &tr.data, d, d, d);
        let b_inv_src = matmul(&tr_t_div, &tr.data, d, d, d);
        let within = invert_square(&w_inv_src, d)?;
        let between = invert_square(&b_inv_src, d)?;

        // Generalized symmetric eigenproblem: between * u = lambda * within * u.
        // Factor within = L * L^T, solve M * y = lambda * y where M = L^-1 * between * L^-T,
        // then u = L^-T * y.
        let l = cholesky(&within, d)?;
        let l_inv = invert_lower(&l, d);
        let mut l_inv_t = vec![0.0f64; d * d];
        for r in 0..d {
            for c in 0..d {
                l_inv_t[c * d + r] = l_inv[r * d + c];
            }
        }
        let tmp = matmul(&l_inv, &between, d, d, d);
        let mut m_sym = matmul(&tmp, &l_inv_t, d, d, d);
        // Symmetrize numerically
        for r in 0..d {
            for c in (r + 1)..d {
                let avg = 0.5 * (m_sym[r * d + c] + m_sym[c * d + r]);
                m_sym[r * d + c] = avg;
                m_sym[c * d + r] = avg;
            }
        }
        let (evals, y_cols) = jacobi_eigh_desc(m_sym, d);
        // u_cols = L^-T * y_cols; tr_mat = u_cols^T (each row is an eigenvector)
        let u_cols = matmul(&l_inv_t, &y_cols, d, d, d);
        let mut tr_mat = vec![0.0f64; d * d];
        for r in 0..d {
            for c in 0..d {
                tr_mat[c * d + r] = u_cols[r * d + c];
            }
        }
        let psi: Vec<f64> = evals.into_iter().map(|v| v.max(0.0)).collect();

        Ok(Some(Self {
            mean1: mean1.data.clone(),
            lda: lda.data.clone(),
            mean2: mean2.data.clone(),
            mean: mu.data.clone(),
            tr_mat,
            psi,
        }))
    }

    pub(crate) fn transform_one(&self, emb: &[f32]) -> Vec<f64> {
        // centered = l2_norm(emb - mean1) * sqrt(256)
        let mut c = [0.0f64; 256];
        let mut n2 = 0.0f64;
        for i in 0..256 {
            let v = f64::from(emb[i]) - self.mean1[i];
            c[i] = v;
            n2 += v * v;
        }
        let scale1 = 16.0 / n2.sqrt().max(1e-10);
        for v in &mut c {
            *v *= scale1;
        }
        // projected = c @ lda - mean2
        let mut p = [0.0f64; 128];
        for j in 0..128 {
            p[j] = -self.mean2[j];
        }
        for i in 0..256 {
            let ci = c[i];
            let row = &self.lda[i * 128..(i + 1) * 128];
            for j in 0..128 {
                p[j] += ci * row[j];
            }
        }
        let mut p2 = 0.0f64;
        for &v in &p {
            p2 += v * v;
        }
        let scale2 = (128.0f64).sqrt() / p2.sqrt().max(1e-10);
        let mut shifted = [0.0f64; 128];
        for j in 0..128 {
            shifted[j] = p[j] * scale2 - self.mean[j];
        }
        // out = shifted @ tr_mat^T  -> out[r] = dot(shifted, tr_mat[r])
        let mut out = vec![0.0f64; 128];
        for r in 0..128 {
            let row = &self.tr_mat[r * 128..(r + 1) * 128];
            let mut s = 0.0;
            for j in 0..128 {
                s += shifted[j] * row[j];
            }
            out[r] = s;
        }
        out
    }

    pub(crate) fn score_lda(&self, enroll: &[f64], test: &[f64]) -> f64 {
        let mut s = 0.0f64;
        let mut log_sum = 0.0f64;
        for j in 0..128 {
            let p = self.psi[j];
            let inv_tot = 1.0 / (1.0 + p);
            let inv_2 = 1.0 / (1.0 + 2.0 * p);
            let gamma = -0.25 * (inv_2 + 1.0 - 2.0 * inv_tot);
            let cross = -0.5 * (inv_2 - 1.0);
            s += enroll[j] * cross * test[j]
                + (enroll[j] * enroll[j] + test[j] * test[j]) * gamma;
            log_sum += (1.0 + 2.0 * p).ln() - 2.0 * (1.0 + p).ln();
        }
        s - 0.5 * log_sum
    }
}

fn l2_norm_f32(v: &[f32]) -> Vec<f32> {
    let n = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt().max(1e-10) as f32;
    v.iter().map(|&x| x / n).collect()
}

fn logsumexp(xs: &[f64]) -> f64 {
    let m = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return m;
    }
    let s: f64 = xs.iter().map(|&x| (x - m).exp()).sum();
    m + s.ln()
}

/// Centroid-linkage AHC on L2-normalized vectors, stopping at Euclidean distance > `dist_thr`.
fn centroid_ahc(vecs: &[Vec<f32>], dist_thr: f64) -> Vec<usize> {
    let n = vecs.len();
    if n == 0 {
        return Vec::new();
    }
    let d = vecs[0].len();
    struct Cl {
        members: Vec<usize>,
        centroid: Vec<f64>,
    }
    let mut clusters: Vec<Cl> = vecs
        .iter()
        .enumerate()
        .map(|(i, v)| Cl {
            members: vec![i],
            centroid: v.iter().map(|&x| f64::from(x)).collect(),
        })
        .collect();

    let thr2 = dist_thr * dist_thr;
    loop {
        if clusters.len() <= 1 {
            break;
        }
        let mut best_d2 = f64::INFINITY;
        let mut best_pair = None;
        for a in 0..clusters.len() {
            for b in (a + 1)..clusters.len() {
                let mut d2 = 0.0;
                for j in 0..d {
                    let diff = clusters[a].centroid[j] - clusters[b].centroid[j];
                    d2 += diff * diff;
                }
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_pair = Some((a, b));
                }
            }
        }
        let Some((a, b)) = best_pair else { break };
        if best_d2 > thr2 {
            break;
        }
        let cb = clusters.remove(b);
        let ca = &mut clusters[a];
        let na = ca.members.len() as f64;
        let nb = cb.members.len() as f64;
        let tot = na + nb;
        for j in 0..d {
            ca.centroid[j] = (ca.centroid[j] * na + cb.centroid[j] * nb) / tot;
        }
        ca.members.extend(cb.members);
    }

    let mut labels = vec![0usize; n];
    for (ci, cl) in clusters.iter().enumerate() {
        for &m in &cl.members {
            labels[m] = ci;
        }
    }
    labels
}

fn forward_backward(
    ll: &[Vec<f64>],
    tr: &[Vec<f64>],
    pi: &[f64],
) -> (Vec<Vec<f64>>, f64, Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let t_len = ll.len();
    let k_len = pi.len();
    let ltr: Vec<Vec<f64>> = tr
        .iter()
        .map(|row| row.iter().map(|&v| (v + 1e-8).ln()).collect())
        .collect();
    let mut fwd = vec![vec![0.0f64; k_len]; t_len];
    let mut bwd = vec![vec![0.0f64; k_len]; t_len];
    for k in 0..k_len {
        fwd[0][k] = ll[0][k] + (pi[k] + 1e-8).ln();
    }
    let mut buf = vec![0.0f64; k_len];
    for t in 1..t_len {
        for j in 0..k_len {
            for i in 0..k_len {
                buf[i] = fwd[t - 1][i] + ltr[i][j];
            }
            fwd[t][j] = ll[t][j] + logsumexp(&buf);
        }
    }
    for t in (0..t_len.saturating_sub(1)).rev() {
        for i in 0..k_len {
            for j in 0..k_len {
                buf[j] = ltr[i][j] + ll[t + 1][j] + bwd[t + 1][j];
            }
            bwd[t][i] = logsumexp(&buf);
        }
    }
    let total = logsumexp(&fwd[t_len - 1]);
    let mut gamma = vec![vec![0.0f64; k_len]; t_len];
    for t in 0..t_len {
        for k in 0..k_len {
            gamma[t][k] = (fwd[t][k] + bwd[t][k] - total).exp();
        }
    }
    (gamma, total, fwd, bwd)
}

fn vbx_refine(
    feats: &[Vec<f64>],
    psi: &[f64],
    initial: Vec<Vec<f64>>,
    mut pi: Vec<f64>,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let n = feats.len();
    let k_len = pi.len();
    let dim = psi.len();
    let mut gamma = initial;
    let sqrt_psi: Vec<f64> = psi.iter().map(|&p| p.sqrt()).collect();
    let const_t: Vec<f64> = feats
        .iter()
        .map(|f| {
            let s2: f64 = f.iter().map(|&x| x * x).sum();
            -0.5 * (s2 + dim as f64 * (2.0 * std::f64::consts::PI).ln())
        })
        .collect();
    let rho: Vec<Vec<f64>> = feats
        .iter()
        .map(|f| f.iter().zip(&sqrt_psi).map(|(&x, &sp)| x * sp).collect())
        .collect();

    let mut prev_obj = f64::NEG_INFINITY;
    let ratio = VBX_FA / VBX_FB;
    for it in 0..VBX_MAX_ITER {
        // gamma_sum[k] = sum_t gamma[t][k]
        let mut g_sum = vec![0.0f64; k_len];
        for row in &gamma {
            for k in 0..k_len {
                g_sum[k] += row[k];
            }
        }
        // inv[k][d], alpha[k][d]
        let mut inv = vec![vec![0.0f64; dim]; k_len];
        let mut alpha = vec![vec![0.0f64; dim]; k_len];
        let mut quad_term = vec![0.0f64; k_len];
        let mut kl_sum = 0.0f64;
        for k in 0..k_len {
            let mut g_rho = vec![0.0f64; dim];
            for t in 0..n {
                let g = gamma[t][k];
                if g == 0.0 {
                    continue;
                }
                for d in 0..dim {
                    g_rho[d] += g * rho[t][d];
                }
            }
            let mut q = 0.0;
            for d in 0..dim {
                let iv = 1.0 / (1.0 + ratio * g_sum[k] * psi[d]);
                let al = ratio * iv * g_rho[d];
                inv[k][d] = iv;
                alpha[k][d] = al;
                q += (iv + al * al) * psi[d];
                kl_sum += iv.ln() - iv - al * al + 1.0;
            }
            quad_term[k] = 0.5 * q;
        }

        let mut ll = vec![vec![0.0f64; k_len]; n];
        for t in 0..n {
            for k in 0..k_len {
                let mut dot_ra = 0.0;
                for d in 0..dim {
                    dot_ra += rho[t][d] * alpha[k][d];
                }
                ll[t][k] = VBX_FA * (dot_ra - quad_term[k] + const_t[t]);
            }
        }

        let mut tr = vec![vec![0.0f64; k_len]; k_len];
        for i in 0..k_len {
            for j in 0..k_len {
                tr[i][j] = (1.0 - VBX_LOOP_P) * pi[j] + if i == j { VBX_LOOP_P } else { 0.0 };
            }
        }

        let (new_gamma, total, fwd, bwd) = forward_backward(&ll, &tr, &pi);
        let obj = total + VBX_FB * 0.5 * kl_sum;
        gamma = new_gamma;

        let mut new_pi = gamma[0].clone();
        if n > 1 {
            for t in 0..(n - 1) {
                let lse_f = logsumexp(&fwd[t]);
                for k in 0..k_len {
                    new_pi[k] += (1.0 - VBX_LOOP_P)
                        * pi[k]
                        * (lse_f + ll[t + 1][k] + bwd[t + 1][k] - total).exp();
                }
            }
        }
        let pi_sum: f64 = new_pi.iter().sum::<f64>().max(1e-12);
        for v in &mut new_pi {
            *v /= pi_sum;
        }
        pi = new_pi;
        if it > 0 && obj - prev_obj < VBX_TOL {
            break;
        }
        prev_obj = obj;
    }
    (gamma, pi)
}

/// Exact maximum-weight rectangular assignment for small `R <= 3` rows and `C` columns.
fn best_rect_assign(sim: &[Vec<f64>]) -> Vec<(usize, usize)> {
    let r_len = sim.len();
    let c_len = sim.first().map_or(0, Vec::len);
    if r_len == 0 || c_len == 0 {
        return Vec::new();
    }
    let m = r_len.min(c_len);
    let mut best_val = f64::NEG_INFINITY;
    let mut best_pairs = Vec::new();
    let mut used_c = vec![false; c_len];
    let mut cur = Vec::with_capacity(m);

    fn dfs(
        row: usize,
        r_len: usize,
        c_len: usize,
        target: usize,
        sim: &[Vec<f64>],
        used_c: &mut [bool],
        cur: &mut Vec<(usize, usize)>,
        sum: f64,
        best_val: &mut f64,
        best_pairs: &mut Vec<(usize, usize)>,
    ) {
        if cur.len() == target {
            if sum > *best_val {
                *best_val = sum;
                *best_pairs = cur.clone();
            }
            return;
        }
        if row >= r_len || cur.len() + (r_len - row) < target {
            return;
        }
        // Option 1: assign row to an unused col
        for c in 0..c_len {
            if !used_c[c] {
                used_c[c] = true;
                cur.push((row, c));
                dfs(
                    row + 1,
                    r_len,
                    c_len,
                    target,
                    sim,
                    used_c,
                    cur,
                    sum + sim[row][c],
                    best_val,
                    best_pairs,
                );
                cur.pop();
                used_c[c] = false;
            }
        }
        // Option 2: skip row (only if r_len > target)
        if r_len - row > target - cur.len() {
            dfs(
                row + 1,
                r_len,
                c_len,
                target,
                sim,
                used_c,
                cur,
                sum,
                best_val,
                best_pairs,
            );
        }
    }

    dfs(
        0,
        r_len,
        c_len,
        m,
        sim,
        &mut used_c,
        &mut cur,
        0.0,
        &mut best_val,
        &mut best_pairs,
    );
    best_pairs
}

pub(crate) struct VbxResult {
    pub speakers: Vec<SpeakerProfile>,
    /// Per-speaker activity on the `STEP` (270 samples = 16.875 ms) grid.
    pub frame_masks: Vec<Vec<bool>>,
    /// Raw pyannote chunks from the 1.0 s pass (reused to build MixTimeline with zero extra work).
    pub chunks: Vec<ChunkSeg>,
    pub rec_gain: f32,
    pub rec_p90_rms: f32,
    pub ovl_ratio: f32,
    pub solo_ratio: f32,
    pub n_train: usize,
}

fn chunk_starts_step(len: usize, step: usize) -> Vec<usize> {
    if len <= CHUNK {
        return vec![0];
    }
    let mut starts = Vec::new();
    let mut off = 0usize;
    loop {
        starts.push(off);
        if off + CHUNK >= len {
            break;
        }
        off = (off + step).min(len - CHUNK);
    }
    starts
}

/// Clean boolean mask on `STEP` grid: merge gaps <= `min_off_s`, drop islands < `min_on_s`.
fn clean_step_mask(mask: &mut [bool], min_off_s: f64, min_on_s: f64) {
    let frame_s = STEP as f64 / RATE as f64;
    let gap_f = (min_off_s / frame_s).floor() as usize;
    let min_f = (min_on_s / frame_s).ceil() as usize;
    diarize::morph_smooth(mask, gap_f, min_f);
}

pub(crate) fn diarize(
    detector: &mut Session,
    encoder: &mut Encoder,
    plda: &Plda,
    audio: &[f32],
) -> Result<VbxResult> {
    let n_samp = audio.len();
    let (rec_gain, rec_p90_rms) = diarize::recording_stats(audio);
    let starts = chunk_starts_step(n_samp, VBX_STEP_SAMPLES);
    let n_chunks = starts.len();

    let mut chunks = Vec::with_capacity(n_chunks);
    let mut acts: Vec<Vec<[f32; 3]>> = Vec::with_capacity(n_chunks);
    let mut embs_raw: Vec<[Option<Vec<f32>>; 3]> = Vec::with_capacity(n_chunks);
    let mut train_mask: Vec<[bool; 3]> = Vec::with_capacity(n_chunks);
    let mut slot_clips: Vec<[Option<Vec<f32>>; 3]> = Vec::with_capacity(n_chunks);

    let mut sp_frames_tot = 0usize;
    let mut sl_frames_tot = 0usize;
    let mut ov_frames_tot = 0usize;

    let mut boosted = vec![0.0f32; n_samp];
    for (dst, &s) in boosted.iter_mut().zip(audio) {
        *dst = (s * rec_gain).clamp(-1.0, 1.0);
    }

    for &st in &starts {
        let seg_len = CHUNK.min(n_samp - st);
        let probs = diarize::segment_probs_with_gain(detector, &audio[st..st + seg_len], rec_gain)?;
        let n_f = probs.len();
        let mut act = vec![[0.0f32; 3]; n_f];
        for (fi, row) in probs.iter().enumerate() {
            if CENTER + fi * STEP >= seg_len {
                break;
            }
            let best_c = (0..7)
                .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                .unwrap_or(0);
            act[fi] = POWERSET[best_c];
            let s_cnt = (act[fi][0] + act[fi][1] + act[fi][2]) as usize;
            if s_cnt >= 1 {
                sp_frames_tot += 1;
            }
            if s_cnt == 1 {
                sl_frames_tot += 1;
            } else if s_cnt >= 2 {
                ov_frames_tot += 1;
            }
        }

        let mut c_emb: [Option<Vec<f32>>; 3] = [None, None, None];
        let mut c_tr = [false; 3];
        let mut c_clip: [Option<Vec<f32>>; 3] = [None, None, None];

        for slot in 0..3 {
            let mut solo_idx = Vec::new();
            let mut all_idx = Vec::new();
            for (fi, a) in act.iter().enumerate() {
                if a[slot] > 0.0 {
                    all_idx.push(fi);
                    if a[0] + a[1] + a[2] == 1.0 {
                        solo_idx.push(fi);
                    }
                }
            }
            let use_idx = if solo_idx.len() >= 18 {
                &solo_idx
            } else {
                &all_idx
            };
            if use_idx.len() < 10 {
                continue;
            }
            let mut cat = Vec::with_capacity(use_idx.len() * STEP);
            for &fi in use_idx {
                let s0 = (CENTER + fi * STEP).saturating_sub(STEP / 2);
                let s1 = (s0 + STEP).min(seg_len);
                if s1 > s0 {
                    cat.extend_from_slice(&boosted[st + s0..st + s1]);
                }
            }
            if cat.len() < 1200 {
                continue;
            }
            if let Ok(raw_v) = encoder.voice_raw(&cat) {
                c_emb[slot] = Some(raw_v);
                if solo_idx.len() >= 30 {
                    c_tr[slot] = true;
                }
                // Keep a clean raw-audio clip (unboosted) for SpeakerProfile
                if solo_idx.len() >= 18 {
                    let mut raw_cat = Vec::with_capacity(solo_idx.len().min(240) * STEP);
                    for &fi in solo_idx.iter().take(240) {
                        let s0 = (CENTER + fi * STEP).saturating_sub(STEP / 2);
                        let s1 = (s0 + STEP).min(seg_len);
                        if s1 > s0 {
                            raw_cat.extend_from_slice(&audio[st + s0..st + s1]);
                        }
                    }
                    c_clip[slot] = Some(raw_cat);
                }
            }
        }

        chunks.push(ChunkSeg {
            offset: st,
            len: seg_len,
            probs,
        });
        acts.push(act);
        embs_raw.push(c_emb);
        train_mask.push(c_tr);
        slot_clips.push(c_clip);
    }

    let ovl_ratio = if sp_frames_tot > 0 {
        ov_frames_tot as f32 / sp_frames_tot as f32
    } else {
        0.0
    };
    let solo_ratio = if sp_frames_tot > 0 {
        sl_frames_tot as f32 / sp_frames_tot as f32
    } else {
        0.0
    };

    // Collect valid & training observations
    let mut valid_coords = Vec::new();
    let mut train_coords = Vec::new();
    for ci in 0..n_chunks {
        for slot in 0..3 {
            let has_act = acts[ci].iter().any(|a| a[slot] > 0.0);
            if has_act && embs_raw[ci][slot].is_some() {
                valid_coords.push((ci, slot));
                if train_mask[ci][slot] {
                    train_coords.push((ci, slot));
                }
            }
        }
    }
    let n_train = train_coords.len();
    let use_coords = if train_coords.len() >= 2 {
        &train_coords
    } else {
        &valid_coords
    };

    if use_coords.is_empty() {
        return Ok(VbxResult {
            speakers: Vec::new(),
            frame_masks: Vec::new(),
            chunks,
            rec_gain,
            rec_p90_rms,
            ovl_ratio,
            solo_ratio,
            n_train,
        });
    }

    let mut labels = vec![[-2i32; 3]; n_chunks];
    let mut centroids: Vec<Vec<f32>>;

    if use_coords.len() == 1 {
        for &(ci, sl) in &valid_coords {
            labels[ci][sl] = 0;
        }
        let e0 = embs_raw[use_coords[0].0][use_coords[0].1].as_ref().unwrap();
        centroids = vec![e0.clone()];
    } else {
        let mut plda_reps: Vec<Vec<f64>>;
        let ex: Vec<&Vec<f32>> = use_coords
            .iter()
            .map(|&(ci, sl)| embs_raw[ci][sl].as_ref().unwrap())
            .collect();
        let norm_ex: Vec<Vec<f32>> = ex.iter().map(|v| l2_norm_f32(v)).collect();
        let groups = centroid_ahc(&norm_ex, VBX_AHC_DIST);
        let n_g = groups.iter().copied().max().unwrap_or(0) + 1;
        let mut init = vec![vec![1e-6f64; n_g]; ex.len()];
        for (i, &g) in groups.iter().enumerate() {
            init[i][g] = 1.0;
            let s: f64 = init[i].iter().sum();
            for v in &mut init[i] {
                *v /= s;
            }
        }
        let tr_ex: Vec<Vec<f64>> = ex.iter().map(|v| plda.transform_one(v)).collect();
        let pi0 = vec![1.0 / n_g as f64; n_g];
        let (post, pi) = vbx_refine(&tr_ex, &plda.psi, init, pi0);

        let mut active: Vec<usize> = pi
            .iter()
            .enumerate()
            .filter(|&(_, &p)| p > 1e-7)
            .map(|(k, _)| k)
            .collect();
        if active.is_empty() {
            let best_k = pi
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(k, _)| k);
            active.push(best_k);
        }
        // Cap to MAX_SPEAKERS by descending prior weight
        if active.len() > MAX_SPEAKERS {
            active.sort_by(|&a, &b| pi[b].total_cmp(&pi[a]));
            active.truncate(MAX_SPEAKERS);
        }

        centroids = Vec::with_capacity(active.len());
        plda_reps = Vec::with_capacity(active.len());
        for &ak in &active {
            let mut w_sum = 0.0f64;
            let mut c = vec![0.0f64; 256];
            let mut pr = vec![0.0f64; 128];
            for i in 0..ex.len() {
                let w = post[i][ak];
                w_sum += w;
                for d in 0..256 {
                    c[d] += w * f64::from(ex[i][d]);
                }
                for d in 0..128 {
                    pr[d] += w * tr_ex[i][d];
                }
            }
            let inv_w = 1.0 / w_sum.max(1e-8);
            centroids.push(c.into_iter().map(|v| (v * inv_w) as f32).collect());
            plda_reps.push(pr.into_iter().map(|v| v * inv_w).collect());
        }

        let mut cnorm: Vec<Vec<f32>> = centroids.iter().map(|c| l2_norm_f32(c)).collect();

        // Per-chunk optimal Hungarian assignment + PLDA LLR unmatched fallback
        for ci in 0..n_chunks {
            let s_idx: Vec<usize> = (0..3)
                .filter(|&sl| {
                    embs_raw[ci][sl].is_some() && acts[ci].iter().any(|a| a[sl] > 0.0)
                })
                .collect();
            if s_idx.is_empty() {
                continue;
            }
            let mut sim = vec![vec![0.0f64; cnorm.len()]; s_idx.len()];
            for (ri, &sl) in s_idx.iter().enumerate() {
                let vn = l2_norm_f32(embs_raw[ci][sl].as_ref().unwrap());
                for (cj, cn) in cnorm.iter().enumerate() {
                    sim[ri][cj] = vn
                        .iter()
                        .zip(cn)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                }
            }
            let assigned_pairs = best_rect_assign(&sim);
            let mut matched_slots = [false; 3];
            for (ri, cj) in assigned_pairs {
                labels[ci][s_idx[ri]] = cj as i32;
                matched_slots[s_idx[ri]] = true;
            }
            for &sl in &s_idx {
                if matched_slots[sl] {
                    continue;
                }
                let sv = embs_raw[ci][sl].as_ref().unwrap();
                let tsv = plda.transform_one(sv);
                let mut scored: Vec<(usize, f64)> = plda_reps
                    .iter()
                    .enumerate()
                    .map(|(k, pr)| (k, plda.score_lda(&tsv, pr)))
                    .collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                for &(cl, _) in &scored {
                    let conflict = (0..3).any(|other| {
                        labels[ci][other] == cl as i32
                            && acts[ci]
                                .iter()
                                .any(|a| a[sl] > 0.0 && a[other] > 0.0)
                    });
                    if !conflict {
                        labels[ci][sl] = cl as i32;
                        break;
                    }
                }
                if labels[ci][sl] < 0 {
                    if centroids.len() < MAX_SPEAKERS {
                        let new_k = centroids.len();
                        labels[ci][sl] = new_k as i32;
                        centroids.push(sv.clone());
                        plda_reps.push(tsv);
                        cnorm.push(l2_norm_f32(sv));
                    } else {
                        labels[ci][sl] = scored[0].0 as i32;
                    }
                }
            }
        }
    }

    let k_raw = labels
        .iter()
        .flat_map(|row| row.iter())
        .copied()
        .filter(|&v| v >= 0)
        .max()
        .map_or(0, |m| (m + 1) as usize);
    if k_raw == 0 {
        return Ok(VbxResult {
            speakers: Vec::new(),
            frame_masks: Vec::new(),
            chunks,
            rec_gain,
            rec_p90_rms,
            ovl_ratio,
            solo_ratio,
            n_train,
        });
    }

    // Global frame-level reconstruction on STEP (270 samples) grid
    let frame_step_s = STEP as f64 / RATE as f64;
    let dur_s = n_samp as f64 / RATE as f64;
    let n_glob = (dur_s / frame_step_s).ceil() as usize + 1;
    let mut acc = vec![vec![0.0f32; k_raw]; n_glob];
    let mut cnt_spk = vec![0.0f32; n_glob];
    let mut cov = vec![0.0f32; n_glob];

    for (ci, &st) in starts.iter().enumerate() {
        let off = ((st as f64 / RATE as f64) / frame_step_s).round() as usize;
        for (fi, loc) in acts[ci].iter().enumerate() {
            let gf = off + fi;
            if gf >= n_glob || st + CENTER + fi * STEP >= n_samp {
                break;
            }
            cnt_spk[gf] += loc[0] + loc[1] + loc[2];
            cov[gf] += 1.0;
            for sl in 0..3 {
                if loc[sl] > 0.0 && labels[ci][sl] >= 0 {
                    acc[gf][labels[ci][sl] as usize] += 1.0;
                }
            }
        }
    }

    let mut raw_masks = vec![vec![false; n_glob]; k_raw];
    for gf in 0..n_glob {
        let sc = ((cnt_spk[gf] / cov[gf].max(1.0) + 0.5).floor() as usize).min(k_raw);
        if sc == 0 {
            continue;
        }
        let mut order: Vec<usize> = (0..k_raw).filter(|&k| acc[gf][k] > 0.0).collect();
        order.sort_by(|&a, &b| acc[gf][b].total_cmp(&acc[gf][a]));
        for &k in order.iter().take(sc) {
            raw_masks[k][gf] = true;
        }
    }

    // Apply morphological cleanup & drop speakers that vanish after cleanup
    for mask in &mut raw_masks {
        clean_step_mask(mask, MIN_OFF_SEC, MIN_ON_SEC);
    }

    // Order surviving speakers by first active frame (stable speaker-1..K ordering)
    let mut kept: Vec<(usize, usize)> = raw_masks
        .iter()
        .enumerate()
        .filter_map(|(k, m)| m.iter().position(|&v| v).map(|first| (first, k)))
        .collect();
    kept.sort_unstable();
    if kept.len() > MAX_SPEAKERS {
        kept.truncate(MAX_SPEAKERS);
    }

    let mut frame_masks = Vec::with_capacity(kept.len());
    let mut speakers = Vec::with_capacity(kept.len());
    for &(_, old_k) in &kept {
        frame_masks.push(raw_masks[old_k].clone());

        // Gather diverse prototypes and best solo clip for SpeakerProfile
        let centroid_norm = l2_norm_f32(&centroids[old_k]);
        let mut protos: Vec<Vec<f32>> = vec![centroid_norm.clone()];
        let mut best_clip: Vec<f32> = Vec::new();
        for ci in 0..n_chunks {
            for sl in 0..3 {
                if labels[ci][sl] == old_k as i32 {
                    if let Some(ev) = &embs_raw[ci][sl] {
                        let en = l2_norm_f32(ev);
                        if protos.len() < 4
                            && protos.iter().all(|p| {
                                let c: f32 = p.iter().zip(&en).map(|(&a, &b)| a * b).sum();
                                c < 0.85
                            })
                        {
                            protos.push(en);
                        }
                    }
                    if let Some(cl) = &slot_clips[ci][sl]
                        && cl.len() > best_clip.len()
                    {
                        best_clip = cl.clone();
                    }
                }
            }
        }
        // Fallback clip from reconstructed mask if no solo clip captured
        if best_clip.len() < RATE / 2 {
            let mut spans: Vec<Range<usize>> = Vec::new();
            let mut s = None;
            for (fi, &on) in raw_masks[old_k].iter().enumerate() {
                match (on, s) {
                    (true, None) => s = Some(fi),
                    (false, Some(a)) => {
                        spans.push((a * STEP).min(n_samp)..(fi * STEP).min(n_samp));
                        s = None;
                    }
                    _ => {}
                }
            }
            if let Some(a) = s {
                spans.push((a * STEP).min(n_samp)..n_samp);
            }
            for r in spans {
                if best_clip.len() >= 4 * RATE {
                    break;
                }
                let take = (4 * RATE - best_clip.len()).min(r.len());
                best_clip.extend_from_slice(&audio[r.start..r.start + take]);
            }
        }
        speakers.push(SpeakerProfile {
            clip: best_clip,
            centroid: centroid_norm,
            prototypes: protos,
        });
    }

    Ok(VbxResult {
        speakers,
        frame_masks,
        chunks,
        rec_gain,
        rec_p90_rms,
        ovl_ratio,
        solo_ratio,
        n_train,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jacobi_and_cholesky_solve_generalized_eigenproblem() -> Result<()> {
        // 3x3 SPD within and symmetric between
        let within = vec![
            4.0, 1.0, 0.5,
            1.0, 3.0, 0.2,
            0.5, 0.2, 2.0,
        ];
        let between = vec![
            2.0, 0.3, 0.1,
            0.3, 5.0, 0.4,
            0.1, 0.4, 1.5,
        ];
        let n = 3;
        let l = cholesky(&within, n)?;
        let l_inv = invert_lower(&l, n);
        let mut l_inv_t = vec![0.0; n * n];
        for r in 0..n {
            for c in 0..n {
                l_inv_t[c * n + r] = l_inv[r * n + c];
            }
        }
        let m = matmul(&matmul(&l_inv, &between, n, n, n), &l_inv_t, n, n, n);
        let (evals, y_cols) = jacobi_eigh_desc(m, n);
        let u_cols = matmul(&l_inv_t, &y_cols, n, n, n);
        // Verify between * u_k == evals[k] * within * u_k
        for k in 0..n {
            let u: Vec<f64> = (0..n).map(|r| u_cols[r * n + k]).collect();
            let bu = matmul(&between, &u, n, n, 1);
            let wu = matmul(&within, &u, n, n, 1);
            for r in 0..n {
                assert!(
                    (bu[r] - evals[k] * wu[r]).abs() < 1e-10,
                    "eigen mismatch at k={k} r={r}: {} vs {}",
                    bu[r],
                    evals[k] * wu[r]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn vbx_separates_two_distinct_clusters() {
        let psi = vec![1.0; 128];
        let mut feats = Vec::new();
        for i in 0..16 {
            let mut v = vec![0.0; 128];
            if i < 8 {
                for d in 0..8 {
                    v[d] = 3.0;
                }
            } else {
                for d in 8..16 {
                    v[d] = 3.0;
                }
            }
            feats.push(v);
        }
        let mut init = vec![vec![1e-6; 2]; 16];
        for i in 0..16 {
            init[i][usize::from(i >= 8)] = 1.0;
        }
        let (post, pi) = vbx_refine(&feats, &psi, init, vec![0.5, 0.5]);
        assert!(pi[0] > 0.2 && pi[1] > 0.2, "unexpected pi={pi:?}");
        for i in 0..16 {
            assert!(post[i][usize::from(i >= 8)] > 0.9);
        }
    }
}
