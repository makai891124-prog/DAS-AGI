//! Row-wise kernels of the H2Q block (LayerNorm, exact GELU, quaternion gate, causal attention, cross-entropy), forward and
//! backward, generic over `f32`/`f64`.  Each backward is the hand-derived adjoint and is checked against finite
//! differences in `h2q::verify` and `tests/h2q.rs`.

use super::gemm::{Mat, Shared, View, gemm_seq};
use rayon::prelude::*;

pub const LN_EPS: f64 = 1e-5;
const ROWS_PER_TASK: usize = 32;

// ------------------------------------------------------------------ LayerNorm

/// `out = (x - mean) / sqrt(var + eps) * w + b` per row; saves the row mean and reciprocal std for the backward.
pub fn ln_fwd<R: Mat>(
    x: &[R],
    w: &[R],
    b: &[R],
    out: &mut [R],
    mu: &mut [R],
    rstd: &mut [R],
    h: usize,
) {
    let eps = R::from_f64(LN_EPS);
    let inv_h = R::from_f64(1.0 / h as f64);
    out.par_chunks_mut(h)
        .zip(x.par_chunks(h))
        .zip(mu.par_iter_mut().zip(rstd.par_iter_mut()))
        .for_each(|((o, xr), (m, rs))| {
            let mut s = R::ZERO;
            for &v in xr {
                s += v;
            }
            let mean = s * inv_h;
            let mut q = R::ZERO;
            for &v in xr {
                let d = v - mean;
                q += d * d;
            }
            let r = R::ONE / (q * inv_h + eps).sqrt();
            *m = mean;
            *rs = r;
            for i in 0..h {
                o[i] = (xr[i] - mean) * r * w[i] + b[i];
            }
        });
}

/// Gradient w.r.t. the input (overwrites `dx`); `dw` and `db` are accumulated.
#[allow(clippy::too_many_arguments)]
pub fn ln_bwd<R: Mat>(
    x: &[R],
    w: &[R],
    mu: &[R],
    rstd: &[R],
    dy: &[R],
    dx: &mut [R],
    dw: &mut [R],
    db: &mut [R],
    h: usize,
) {
    let inv_h = R::from_f64(1.0 / h as f64);
    let rows = x.len() / h;
    let (sw, sb) = dx
        .par_chunks_mut(h * ROWS_PER_TASK)
        .enumerate()
        .map(|(ci, dxc)| {
            let mut pw = vec![R::ZERO; h];
            let mut pb = vec![R::ZERO; h];
            let r0 = ci * ROWS_PER_TASK;
            for (ri, dxr) in dxc.chunks_mut(h).enumerate() {
                let r = r0 + ri;
                if r >= rows {
                    break;
                }
                let (xr, dyr) = (&x[r * h..(r + 1) * h], &dy[r * h..(r + 1) * h]);
                let (m, rs) = (mu[r], rstd[r]);
                let (mut m1, mut m2) = (R::ZERO, R::ZERO);
                for i in 0..h {
                    let xh = (xr[i] - m) * rs;
                    let g = dyr[i] * w[i];
                    m1 += g;
                    m2 += g * xh;
                    pw[i] += dyr[i] * xh;
                    pb[i] += dyr[i];
                }
                let (m1, m2) = (m1 * inv_h, m2 * inv_h);
                for i in 0..h {
                    let xh = (xr[i] - m) * rs;
                    dxr[i] = rs * (dyr[i] * w[i] - m1 - xh * m2);
                }
            }
            (pw, pb)
        })
        .reduce(
            || (vec![R::ZERO; h], vec![R::ZERO; h]),
            |(mut a, mut b), (c, d)| {
                for i in 0..h {
                    a[i] += c[i];
                    b[i] += d[i];
                }
                (a, b)
            },
        );
    for i in 0..h {
        dw[i] += sw[i];
        db[i] += sb[i];
    }
}

// ------------------------------------------------------------------ GELU (exact, erf form)

const FRAC_1_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
const FRAC_1_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

pub fn gelu_fwd<R: Mat>(x: &[R], out: &mut [R]) {
    let (half, s) = (R::from_f64(0.5), R::from_f64(FRAC_1_SQRT_2));
    out.par_chunks_mut(4096)
        .zip(x.par_chunks(4096))
        .for_each(|(o, xc)| {
            for i in 0..o.len() {
                o[i] = half * xc[i] * (R::ONE + (xc[i] * s).erf());
            }
        });
}

/// `dx = dy * gelu'(x)`.
pub fn gelu_bwd<R: Mat>(x: &[R], dy: &[R], dx: &mut [R]) {
    let (half, s, c) = (
        R::from_f64(0.5),
        R::from_f64(FRAC_1_SQRT_2),
        R::from_f64(FRAC_1_SQRT_2PI),
    );
    dx.par_chunks_mut(4096)
        .zip(x.par_chunks(4096).zip(dy.par_chunks(4096)))
        .for_each(|(o, (xc, dc))| {
            for i in 0..o.len() {
                let v = xc[i];
                let cdf = half * (R::ONE + (v * s).erf());
                let pdf = c * (-(v * v) * half).exp();
                o[i] = dc[i] * (cdf + v * pdf);
            }
        });
}

// ------------------------------------------------------------------ quaternion gate

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    /// Adjacent 4-tuples (the original).
    Adjacent,
    /// The four component blocks of the Hamilton layer output.
    Component,
    None,
}

#[inline(always)]
fn gate_index(mode: Gate, i: usize, c: usize, q: usize) -> usize {
    match mode {
        Gate::Adjacent => 4 * i + c,
        _ => i + c * q,
    }
}

/// `y <- y / sqrt(r^2 + i^2 + j^2 + k^2 + 1e-6) * r` on each quaternion (`r` = its first component).
pub fn gate_fwd<R: Mat>(mode: Gate, y: &[R], out: &mut [R], cdim: usize) {
    if mode == Gate::None {
        out.copy_from_slice(y);
        return;
    }
    let q = cdim / 4;
    let eps = R::from_f64(1e-6);
    out.par_chunks_mut(cdim)
        .zip(y.par_chunks(cdim))
        .for_each(|(o, yr)| {
            for i in 0..q {
                let g = [
                    yr[gate_index(mode, i, 0, q)],
                    yr[gate_index(mode, i, 1, q)],
                    yr[gate_index(mode, i, 2, q)],
                    yr[gate_index(mode, i, 3, q)],
                ];
                let n = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2] + g[3] * g[3] + eps).sqrt();
                let k = g[0] / n;
                for c in 0..4 {
                    o[gate_index(mode, i, c, q)] = g[c] * k;
                }
            }
        });
}

pub fn gate_bwd<R: Mat>(mode: Gate, y: &[R], dout: &[R], dy: &mut [R], cdim: usize) {
    if mode == Gate::None {
        dy.copy_from_slice(dout);
        return;
    }
    let q = cdim / 4;
    let eps = R::from_f64(1e-6);
    dy.par_chunks_mut(cdim)
        .zip(y.par_chunks(cdim).zip(dout.par_chunks(cdim)))
        .for_each(|(d, (yr, go))| {
            for i in 0..q {
                let ix = [
                    gate_index(mode, i, 0, q),
                    gate_index(mode, i, 1, q),
                    gate_index(mode, i, 2, q),
                    gate_index(mode, i, 3, q),
                ];
                let g = [yr[ix[0]], yr[ix[1]], yr[ix[2]], yr[ix[3]]];
                let n2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2] + g[3] * g[3] + eps;
                let n = n2.sqrt();
                let a = go[ix[0]] * g[0] + go[ix[1]] * g[1] + go[ix[2]] * g[2] + go[ix[3]] * g[3];
                let r = g[0];
                let t = r * a / (n2 * n);
                for c in 0..4 {
                    let mut v = go[ix[c]] * r / n - g[c] * t;
                    if c == 0 {
                        v += a / n;
                    }
                    d[ix[c]] = v;
                }
            }
        });
}

// ------------------------------------------------------------------ attention

/// Geometry of the multi-head causal attention over a fused `[q | k | v]` buffer of shape `(B*T, 3*half)`.
#[derive(Clone, Copy, Debug)]
pub struct AttnShape {
    pub b: usize,
    pub t: usize,
    pub heads: usize,
    pub half: usize,
    /// `true`: the original `reshape(B, H, T, -1)` of a `(B, T, C)` tensor (no transpose); `false`: the intended head split.
    pub orig: bool,
}

impl AttnShape {
    pub fn hd(&self) -> usize {
        self.half / self.heads
    }

    /// Where row `trow` of head `head` lives inside one batch element: `(token, first column)`.
    #[inline(always)]
    fn chunk(&self, head: usize, trow: usize) -> (usize, usize) {
        let hd = self.hd();
        if self.orig {
            let p = (head * self.t + trow) * hd;
            (p / self.half, p % self.half)
        } else {
            (trow, head * hd)
        }
    }

    pub fn probs_len(&self) -> usize {
        self.b * self.heads * self.t * self.t
    }
}

struct Scr<R> {
    q: Vec<R>,
    k: Vec<R>,
    v: Vec<R>,
    o: Vec<R>,
    d: Vec<R>,
}

fn scratch<R: Mat>(s: &AttnShape) -> Scr<R> {
    let n = s.t * s.hd();
    Scr {
        q: vec![R::ZERO; n],
        k: vec![R::ZERO; n],
        v: vec![R::ZERO; n],
        o: vec![R::ZERO; n],
        d: vec![R::ZERO; s.t * s.t],
    }
}

fn gather<R: Mat>(s: &AttnShape, qkv: &[R], bi: usize, head: usize, which: usize, dst: &mut [R]) {
    let (hd, w) = (s.hd(), 3 * s.half);
    for tr in 0..s.t {
        let (tok, c0) = s.chunk(head, tr);
        let src = (bi * s.t + tok) * w + which * s.half + c0;
        dst[tr * hd..(tr + 1) * hd].copy_from_slice(&qkv[src..src + hd]);
    }
}

/// Causal attention for every `(batch, head)`; `probs` receives the softmax matrices (needed by the backward) and `out`
/// the merged `(B*T, half)` result.
pub fn attn_fwd<R: Mat>(s: &AttnShape, qkv: &[R], probs: &mut [R], out: &mut [R]) {
    let (t, hd, half) = (s.t, s.hd(), s.half);
    let scale = R::from_f64((hd as f64).powf(-0.5));
    let pp = Shared::new(probs);
    let op = Shared::new(out);
    (0..s.b * s.heads).into_par_iter().for_each_init(
        || scratch::<R>(s),
        |sc, idx| {
            let (bi, head) = (idx / s.heads, idx % s.heads);
            gather(s, qkv, bi, head, 0, &mut sc.q);
            gather(s, qkv, bi, head, 1, &mut sc.k);
            gather(s, qkv, bi, head, 2, &mut sc.v);
            // SAFETY: each (batch, head) owns its own T*T block of `probs`.
            let p = unsafe { pp.slice(idx * t * t, t * t) };
            gemm_seq(
                t,
                t,
                hd,
                View::rm(&sc.q, hd),
                View::rm(&sc.k, hd).t(),
                p,
                t,
                false,
            );
            for i in 0..t {
                let row = &mut p[i * t..(i + 1) * t];
                let mut mx = row[0] * scale;
                for v in row.iter().take(i + 1) {
                    mx = mx.max(*v * scale);
                }
                let mut z = R::ZERO;
                for v in row.iter_mut().take(i + 1) {
                    *v = (*v * scale - mx).exp();
                    z += *v;
                }
                let inv = R::ONE / z;
                for v in row.iter_mut().take(i + 1) {
                    *v *= inv;
                }
                for v in row.iter_mut().skip(i + 1) {
                    *v = R::ZERO;
                }
            }
            gemm_seq(
                t,
                hd,
                t,
                View::rm(p, t),
                View::rm(&sc.v, hd),
                &mut sc.o,
                hd,
                false,
            );
            for tr in 0..t {
                let (tok, c0) = s.chunk(head, tr);
                let dst = (bi * t + tok) * half + c0;
                // SAFETY: (head, row) -> (token, column block) is a bijection, so destinations are disjoint.
                unsafe { op.slice(dst, hd) }.copy_from_slice(&sc.o[tr * hd..(tr + 1) * hd]);
            }
        },
    );
}

/// Adjoint of [`attn_fwd`]: `dqkv` (overwritten) from `dout` of shape `(B*T, half)`.
pub fn attn_bwd<R: Mat>(s: &AttnShape, qkv: &[R], probs: &[R], dout: &[R], dqkv: &mut [R]) {
    let (t, hd, half) = (s.t, s.hd(), s.half);
    let w = 3 * half;
    let scale = R::from_f64((hd as f64).powf(-0.5));
    let dp = Shared::new(dqkv);
    struct Bw<R> {
        base: Scr<R>,
        go: Vec<R>,
        dq: Vec<R>,
        dk: Vec<R>,
        dv: Vec<R>,
    }
    (0..s.b * s.heads).into_par_iter().for_each_init(
        || {
            let n = t * hd;
            Bw {
                base: scratch::<R>(s),
                go: vec![R::ZERO; n],
                dq: vec![R::ZERO; n],
                dk: vec![R::ZERO; n],
                dv: vec![R::ZERO; n],
            }
        },
        |sc, idx| {
            let (bi, head) = (idx / s.heads, idx % s.heads);
            gather(s, qkv, bi, head, 0, &mut sc.base.q);
            gather(s, qkv, bi, head, 1, &mut sc.base.k);
            gather(s, qkv, bi, head, 2, &mut sc.base.v);
            for tr in 0..t {
                let (tok, c0) = s.chunk(head, tr);
                let src = (bi * t + tok) * half + c0;
                sc.go[tr * hd..(tr + 1) * hd].copy_from_slice(&dout[src..src + hd]);
            }
            let p = &probs[idx * t * t..(idx + 1) * t * t];
            // dV = P^T dO ; dP = dO V^T
            gemm_seq(
                t,
                hd,
                t,
                View::rm(p, t).t(),
                View::rm(&sc.go, hd),
                &mut sc.dv,
                hd,
                false,
            );
            gemm_seq(
                t,
                t,
                hd,
                View::rm(&sc.go, hd),
                View::rm(&sc.base.v, hd).t(),
                &mut sc.base.d,
                t,
                false,
            );
            for i in 0..t {
                let (pr, dr) = (&p[i * t..(i + 1) * t], &mut sc.base.d[i * t..(i + 1) * t]);
                let mut dot = R::ZERO;
                for j in 0..=i {
                    dot += pr[j] * dr[j];
                }
                for j in 0..t {
                    dr[j] = if j <= i {
                        pr[j] * (dr[j] - dot) * scale
                    } else {
                        R::ZERO
                    };
                }
            }
            // dQ = dS K ; dK = dS^T Q
            gemm_seq(
                t,
                hd,
                t,
                View::rm(&sc.base.d, t),
                View::rm(&sc.base.k, hd),
                &mut sc.dq,
                hd,
                false,
            );
            gemm_seq(
                t,
                hd,
                t,
                View::rm(&sc.base.d, t).t(),
                View::rm(&sc.base.q, hd),
                &mut sc.dk,
                hd,
                false,
            );
            for tr in 0..t {
                let (tok, c0) = s.chunk(head, tr);
                let dst = (bi * t + tok) * w + c0;
                // SAFETY: bijective (head, row) -> (token, column block) map: all writes are disjoint.
                unsafe {
                    dp.slice(dst, hd)
                        .copy_from_slice(&sc.dq[tr * hd..(tr + 1) * hd]);
                    dp.slice(dst + half, hd)
                        .copy_from_slice(&sc.dk[tr * hd..(tr + 1) * hd]);
                    dp.slice(dst + 2 * half, hd)
                        .copy_from_slice(&sc.dv[tr * hd..(tr + 1) * hd]);
                }
            }
        },
    );
}

// ------------------------------------------------------------------ bias

/// `x[r][c] += b[c]` for every row of the `(rows x b.len())` matrix `x`.
pub fn add_bias<R: Mat>(x: &mut [R], b: &[R]) {
    let w = b.len();
    x.par_chunks_mut(w * ROWS_PER_TASK).for_each(|chunk| {
        for row in chunk.chunks_mut(w) {
            for (v, bb) in row.iter_mut().zip(b) {
                *v += *bb;
            }
        }
    });
}

/// `out[c] += sum_r x[r][ld_off + c]` for `c < w`, where `x` has row length `ld`.
pub fn col_sum_slice<R: Mat>(x: &[R], ld: usize, off: usize, w: usize, out: &mut [R]) {
    let part = x
        .par_chunks(ld * 64)
        .map(|chunk| {
            let mut acc = vec![R::ZERO; w];
            for row in chunk.chunks(ld) {
                for (a, v) in acc.iter_mut().zip(&row[off..off + w]) {
                    *a += *v;
                }
            }
            acc
        })
        .reduce(
            || vec![R::ZERO; w],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(&b) {
                    *x += *y;
                }
                a
            },
        );
    for (o, p) in out.iter_mut().zip(&part) {
        *o += *p;
    }
}

/// `out[c] += sum_r x[r][c]` for a `(rows x cols)` matrix.
pub fn col_sum_acc<R: Mat>(x: &[R], cols: usize, out: &mut [R]) {
    col_sum_slice(x, cols, 0, cols, out);
}

// ------------------------------------------------------------------ cross-entropy

/// Mean cross-entropy of `logits (n x v)` against byte targets; writes `dlogits = (softmax - onehot) / n` when asked.
/// Returns the summed (not averaged) loss in `f64`.
pub fn cross_entropy<R: Mat>(
    logits: &[R],
    targets: &[u8],
    v: usize,
    dlogits: Option<&mut [R]>,
) -> f64 {
    let n = targets.len();
    let inv_n = R::from_f64(1.0 / n as f64);
    let rows = logits.par_chunks(v).zip(targets.par_iter());
    match dlogits {
        Some(d) => d
            .par_chunks_mut(v)
            .zip(rows)
            .map(|(dr, (lr, &y))| ce_row(lr, y as usize, Some((dr, inv_n))))
            .sum(),
        None => rows.map(|(lr, &y)| ce_row::<R>(lr, y as usize, None)).sum(),
    }
}

fn ce_row<R: Mat>(l: &[R], y: usize, d: Option<(&mut [R], R)>) -> f64 {
    let mut mx = l[0];
    for &v in l {
        mx = mx.max(v);
    }
    let mut z = R::ZERO;
    for &v in l {
        z += (v - mx).exp();
    }
    let lse = mx + z.ln();
    if let Some((dr, inv_n)) = d {
        let invz = R::ONE / z;
        for (i, &v) in l.iter().enumerate() {
            dr[i] = (v - mx).exp() * invz * inv_n;
        }
        dr[y] -= inv_n;
    }
    (lse - l[y]).to_f64()
}
