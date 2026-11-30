//! Quaternion linear scans, the CPU counterpart of `hyperworld/cuda/hw_kernels.cu`.
//!
//! The recurrence `h_t = c_t h_{t-1} + b_t` (Hamilton product) is associative in the pair `(c, b)`:
//! `(c2, b2) o (c1, b1) = (c2 c1, c2 b1 + b2)`.  Per batch element, time is cut into `S` segments and
//!
//! 1. every segment reduces to one pair (parallel over `batch x segment`),
//! 2. the segment pairs are chained into per-segment carry-in states (sequential over `S`, tiny),
//! 3. every segment re-runs its recurrence from its carry-in and writes the states (parallel).
//!
//! With `S = 1` only phase 3 runs.  The adjoint `G_t = gh_t + conj(c_{t+1}) G_{t+1}` is the same recurrence in
//! reverse time, so the same three phases serve the backward pass.  Layout is `[B][T][K][4]` (w, x, y, z), the
//! same as the CUDA extension, so tensors can be handed over without a copy.

use crate::real::Real;
use rayon::prelude::*;

pub type Q<R> = [R; 4];

#[inline(always)]
pub fn qmul<R: Real>(a: &Q<R>, b: &Q<R>) -> Q<R> {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

#[inline(always)]
pub fn qadd<R: Real>(a: &Q<R>, b: &Q<R>) -> Q<R> {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

#[inline(always)]
pub fn qconj<R: Real>(a: &Q<R>) -> Q<R> {
    [a[0], -a[1], -a[2], -a[3]]
}

#[inline(always)]
pub fn qone<R: Real>() -> Q<R> {
    [R::ONE, R::ZERO, R::ZERO, R::ZERO]
}

#[inline(always)]
pub fn qzero<R: Real>() -> Q<R> {
    [R::ZERO; 4]
}

#[inline(always)]
fn ld<R: Real>(s: &[R], i: usize) -> Q<R> {
    let q = &s[i..i + 4];
    [q[0], q[1], q[2], q[3]]
}

#[inline(always)]
fn st<R: Real>(s: &mut [R], i: usize, q: &Q<R>) {
    s[i..i + 4].copy_from_slice(q);
}

/// `(batch, time, channels)`; every element is a quaternion (4 reals).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub b: usize,
    pub t: usize,
    pub k: usize,
}

impl Shape {
    pub fn new(b: usize, t: usize, k: usize) -> Self {
        Shape { b, t, k }
    }
    pub fn elems(&self) -> usize {
        self.b * self.t * self.k * 4
    }
    pub fn lanes(&self) -> usize {
        self.b * self.k
    }
    fn per_b(&self) -> usize {
        self.t * self.k * 4
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Par {
    /// Single thread, no rayon.
    Off,
    /// Use rayon when there is enough work to amortise the fork/join.
    Auto,
    /// Always use rayon.
    On,
}

#[derive(Clone, Copy, Debug)]
pub struct ScanOpts {
    /// Number of time segments per batch element; 0 picks automatically.
    pub segments: usize,
    pub par: Par,
}

impl ScanOpts {
    pub const AUTO: ScanOpts = ScanOpts {
        segments: 0,
        par: Par::Auto,
    };
    pub const SERIAL: ScanOpts = ScanOpts {
        segments: 1,
        par: Par::Off,
    };
}

impl Default for ScanOpts {
    fn default() -> Self {
        ScanOpts::AUTO
    }
}

/// Quaternion products below which a parallel region costs more than it saves (measured: ~10 ns/product/thread).
const PAR_MIN_PRODUCTS: usize = 1 << 15;

fn use_par(par: Par, products: usize) -> bool {
    match par {
        Par::Off => false,
        Par::On => true,
        Par::Auto => rayon::current_num_threads() > 1 && products >= PAR_MIN_PRODUCTS,
    }
}

/// Returns `(L, S)`: segment length and the actual number of segments.
fn plan(opts: ScanOpts, s: Shape, par: bool) -> (usize, usize) {
    let t = s.t.max(1);
    let want = if opts.segments > 0 {
        opts.segments
    } else if !par {
        1
    } else {
        let threads = rayon::current_num_threads();
        // enough independent jobs per thread, but keep segments long: phase 1 repeats the products of phase 3
        ((threads * 4).div_ceil(s.b.max(1))).min(t / 512).max(1)
    };
    let want = want.clamp(1, t);
    let l = t.div_ceil(want);
    (l, t.div_ceil(l))
}

fn run<T: Send, F: Fn(T) + Sync + Send>(par: bool, items: Vec<T>, f: F) {
    if par {
        items.into_par_iter().for_each(f);
    } else {
        items.into_iter().for_each(f);
    }
}

// ----------------------------------------------------------------------------------------- forward

/// Phase 1 for one `(batch element, segment)`: reduce `t0..t1` to the pair `(C, V)` per channel.
fn reduce_fwd<R: Real, const HB: bool>(
    cb: &[R],
    bb: &[R],
    k: usize,
    t0: usize,
    t1: usize,
    out: &mut [R],
) {
    let mut cs = vec![qone::<R>(); k];
    let mut vs = vec![qzero::<R>(); k];
    for t in t0..t1 {
        let row = t * k * 4;
        for ki in 0..k {
            let a = ld(cb, row + ki * 4);
            cs[ki] = qmul(&a, &cs[ki]);
            if HB {
                vs[ki] = qadd(&qmul(&a, &vs[ki]), &ld(bb, row + ki * 4));
            }
        }
    }
    for ki in 0..k {
        st(out, ki * 8, &cs[ki]);
        st(out, ki * 8 + 4, &vs[ki]);
    }
}

/// Phase 3: re-run the recurrence of one segment from its carry-in and write the states.
fn apply_fwd<R: Real, const HB: bool>(
    cb: &[R],
    bb: &[R],
    carry: &[R],
    k: usize,
    t0: usize,
    t1: usize,
    hseg: &mut [R],
) {
    let mut s: Vec<Q<R>> = (0..k).map(|ki| ld(carry, ki * 4)).collect();
    for t in t0..t1 {
        let row = t * k * 4;
        let orow = (t - t0) * k * 4;
        for ki in 0..k {
            let a = ld(cb, row + ki * 4);
            let mut n = qmul(&a, &s[ki]);
            if HB {
                n = qadd(&n, &ld(bb, row + ki * 4));
            }
            s[ki] = n;
            st(hseg, orow + ki * 4, &n);
        }
    }
}

/// `h_t = c_t h_{t-1} + b_t` with `h_{-1} = h0` (`[B][K][4]`).  `b = None` gives the pure product scan.
pub fn linear_scan_fwd<R: Real>(
    c: &[R],
    b: Option<&[R]>,
    h0: &[R],
    s: Shape,
    opts: ScanOpts,
) -> Vec<R> {
    assert_eq!(c.len(), s.elems());
    assert_eq!(h0.len(), s.b * s.k * 4);
    if let Some(b) = b {
        assert_eq!(b.len(), s.elems());
    }
    let mut h = vec![R::ZERO; s.elems()];
    if s.elems() == 0 {
        return h;
    }
    let par = use_par(opts.par, s.b * s.t * s.k);
    let (l, nseg) = plan(opts, s, par);
    let (k, per_b) = (s.k, s.per_b());
    let hb = b.is_some();
    let empty: &[R] = &[];
    let bsrc = b.unwrap_or(empty);

    // carry-in states [B][S][K][4]; with one segment it is just h0
    let mut carry = vec![R::ZERO; s.b * nseg * k * 4];
    if nseg == 1 {
        carry.copy_from_slice(h0);
    } else {
        let mut seg = vec![R::ZERO; s.b * nseg * k * 8];
        let items: Vec<_> = seg.chunks_mut(k * 8).enumerate().collect();
        run(par, items, |(i, out)| {
            let (bi, m) = (i / nseg, i % nseg);
            let (t0, t1) = (m * l, ((m + 1) * l).min(s.t));
            let cb = &c[bi * per_b..(bi + 1) * per_b];
            let bb = if hb {
                &bsrc[bi * per_b..(bi + 1) * per_b]
            } else {
                empty
            };
            if hb {
                reduce_fwd::<R, true>(cb, bb, k, t0, t1, out);
            } else {
                reduce_fwd::<R, false>(cb, bb, k, t0, t1, out);
            }
        });
        let items: Vec<_> = carry
            .chunks_mut(nseg * k * 4)
            .zip(seg.chunks(nseg * k * 8))
            .enumerate()
            .collect();
        run(par, items, |(bi, (cr, sg))| {
            let mut state: Vec<Q<R>> = (0..k).map(|ki| ld(h0, (bi * k + ki) * 4)).collect();
            for m in 0..nseg {
                for ki in 0..k {
                    st(cr, (m * k + ki) * 4, &state[ki]);
                    let o = (m * k + ki) * 8;
                    state[ki] = qadd(&qmul(&ld(sg, o), &state[ki]), &ld(sg, o + 4));
                }
            }
        });
    }

    let mut items = Vec::with_capacity(s.b * nseg);
    for (bi, hbuf) in h.chunks_mut(per_b).enumerate() {
        for (m, piece) in hbuf.chunks_mut(l * k * 4).enumerate() {
            items.push((bi, m, piece));
        }
    }
    run(par, items, |(bi, m, piece)| {
        let (t0, t1) = (m * l, ((m + 1) * l).min(s.t));
        let cb = &c[bi * per_b..(bi + 1) * per_b];
        let bb = if hb {
            &bsrc[bi * per_b..(bi + 1) * per_b]
        } else {
            empty
        };
        let cr = &carry[(bi * nseg + m) * k * 4..(bi * nseg + m + 1) * k * 4];
        if hb {
            apply_fwd::<R, true>(cb, bb, cr, k, t0, t1, piece);
        } else {
            apply_fwd::<R, false>(cb, bb, cr, k, t0, t1, piece);
        }
    });
    h
}

pub fn identity_state<R: Real>(b: usize, k: usize) -> Vec<R> {
    let mut h0 = vec![R::ZERO; b * k * 4];
    for q in h0.chunks_mut(4) {
        q[0] = R::ONE;
    }
    h0
}

/// Running product `P_t = a_t ... a_1` (left order, `P_0 = 1`).
pub fn prefix_product<R: Real>(a: &[R], s: Shape, opts: ScanOpts) -> Vec<R> {
    linear_scan_fwd(a, None, &identity_state::<R>(s.b, s.k), s, opts)
}

/// Running product `P_t = a_1 ... a_t` (right order) through the conjugation identity.
pub fn prefix_product_right<R: Real>(a: &[R], s: Shape, opts: ScanOpts) -> Vec<R> {
    let conj: Vec<R> = a
        .chunks_exact(4)
        .flat_map(|q| qconj(&[q[0], q[1], q[2], q[3]]))
        .collect();
    prefix_product(&conj, s, opts)
        .chunks_exact(4)
        .flat_map(|q| qconj(&[q[0], q[1], q[2], q[3]]))
        .collect()
}

// ---------------------------------------------------------------------------------------- backward

/// Adjoint coefficient at time `t`: `conj(c_{t+1})` and zero past the end.
#[inline(always)]
fn adj_coef<R: Real>(cb: &[R], k: usize, tt: usize, t: usize, ki: usize) -> Q<R> {
    if t + 1 < tt {
        qconj(&ld(cb, ((t + 1) * k + ki) * 4))
    } else {
        qzero()
    }
}

fn reduce_bwd<R: Real>(
    cb: &[R],
    ghb: &[R],
    k: usize,
    tt: usize,
    t0: usize,
    t1: usize,
    out: &mut [R],
) {
    let mut cs = vec![qone::<R>(); k];
    let mut vs = vec![qzero::<R>(); k];
    for t in (t0..t1).rev() {
        for ki in 0..k {
            let a = adj_coef(cb, k, tt, t, ki);
            cs[ki] = qmul(&a, &cs[ki]);
            vs[ki] = qadd(&qmul(&a, &vs[ki]), &ld(ghb, (t * k + ki) * 4));
        }
    }
    for ki in 0..k {
        st(out, ki * 8, &cs[ki]);
        st(out, ki * 8 + 4, &vs[ki]);
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_bwd<R: Real>(
    cb: &[R],
    ghb: &[R],
    hb: &[R],
    h0b: &[R],
    carry: &[R],
    k: usize,
    tt: usize,
    t0: usize,
    t1: usize,
    gseg: &mut [R],
    dcseg: &mut [R],
) {
    let mut s: Vec<Q<R>> = (0..k).map(|ki| ld(carry, ki * 4)).collect();
    for t in (t0..t1).rev() {
        let o = (t - t0) * k * 4;
        for ki in 0..k {
            let a = adj_coef(cb, k, tt, t, ki);
            let g = qadd(&qmul(&a, &s[ki]), &ld(ghb, (t * k + ki) * 4));
            s[ki] = g;
            st(gseg, o + ki * 4, &g);
            let hprev = if t > 0 {
                ld(hb, ((t - 1) * k + ki) * 4)
            } else {
                ld(h0b, ki * 4)
            };
            st(dcseg, o + ki * 4, &qmul(&g, &qconj(&hprev)));
        }
    }
}

pub struct ScanGrads<R> {
    /// `dL/dc` (same shape as `c`).
    pub dc: Vec<R>,
    /// `dL/db`, equal to the adjoint states `G_t`.
    pub db: Vec<R>,
    /// `dL/dh0` (`[B][K][4]`).
    pub dh0: Vec<R>,
}

/// Backward of [`linear_scan_fwd`]: `h` are the forward states and `gh = dL/dh`.
pub fn linear_scan_bwd<R: Real>(
    c: &[R],
    h: &[R],
    h0: &[R],
    gh: &[R],
    s: Shape,
    opts: ScanOpts,
) -> ScanGrads<R> {
    assert_eq!(c.len(), s.elems());
    assert_eq!(h.len(), s.elems());
    assert_eq!(gh.len(), s.elems());
    let mut g = vec![R::ZERO; s.elems()];
    let mut dc = vec![R::ZERO; s.elems()];
    let mut dh0 = vec![R::ZERO; s.b * s.k * 4];
    if s.elems() == 0 {
        return ScanGrads { dc, db: g, dh0 };
    }
    let par = use_par(opts.par, 2 * s.b * s.t * s.k);
    let (l, nseg) = plan(opts, s, par);
    let (k, per_b, tt) = (s.k, s.per_b(), s.t);

    let mut carry = vec![R::ZERO; s.b * nseg * k * 4]; // adjoint carry-in: state of the later segments, zero at the end
    if nseg > 1 {
        let mut seg = vec![R::ZERO; s.b * nseg * k * 8];
        let items: Vec<_> = seg.chunks_mut(k * 8).enumerate().collect();
        run(par, items, |(i, out)| {
            let (bi, m) = (i / nseg, i % nseg);
            let (t0, t1) = (m * l, ((m + 1) * l).min(tt));
            reduce_bwd(
                &c[bi * per_b..(bi + 1) * per_b],
                &gh[bi * per_b..(bi + 1) * per_b],
                k,
                tt,
                t0,
                t1,
                out,
            );
        });
        let items: Vec<_> = carry
            .chunks_mut(nseg * k * 4)
            .zip(seg.chunks(nseg * k * 8))
            .enumerate()
            .collect();
        run(par, items, |(_, (cr, sg))| {
            let mut state = vec![qzero::<R>(); k];
            for m in (0..nseg).rev() {
                for ki in 0..k {
                    st(cr, (m * k + ki) * 4, &state[ki]);
                    let o = (m * k + ki) * 8;
                    state[ki] = qadd(&qmul(&ld(sg, o), &state[ki]), &ld(sg, o + 4));
                }
            }
        });
    }

    let mut items = Vec::with_capacity(s.b * nseg);
    for (bi, (gb, dcb)) in g.chunks_mut(per_b).zip(dc.chunks_mut(per_b)).enumerate() {
        for (m, (gp, dp)) in gb
            .chunks_mut(l * k * 4)
            .zip(dcb.chunks_mut(l * k * 4))
            .enumerate()
        {
            items.push((bi, m, gp, dp));
        }
    }
    run(par, items, |(bi, m, gp, dp)| {
        let (t0, t1) = (m * l, ((m + 1) * l).min(tt));
        let r = bi * per_b..(bi + 1) * per_b;
        let cr = &carry[(bi * nseg + m) * k * 4..(bi * nseg + m + 1) * k * 4];
        apply_bwd(
            &c[r.clone()],
            &gh[r.clone()],
            &h[r],
            &h0[bi * k * 4..(bi + 1) * k * 4],
            cr,
            k,
            tt,
            t0,
            t1,
            gp,
            dp,
        );
    });
    for bi in 0..s.b {
        for ki in 0..k {
            let c0 = ld(c, bi * per_b + ki * 4);
            let g0 = ld(&g, bi * per_b + ki * 4);
            st(&mut dh0, (bi * k + ki) * 4, &qmul(&qconj(&c0), &g0));
        }
    }
    ScanGrads { dc, db: g, dh0 }
}

// ------------------------------------------------------------------------------------- reset scan

pub struct ResetGrads<R> {
    pub da: Vec<R>,
    pub dlam: Vec<R>,
    pub danchor: Vec<R>,
}

/// `h_t = lam_t a_t h_{t-1} + (1 - lam_t) anchor_t`, `h_0 = 1`; `lam` is `[B][T][K]`, `a` and `anchor` `[B][T][K][4]`.
pub fn reset_scan_fwd<R: Real>(
    a: &[R],
    lam: &[R],
    anchor: &[R],
    s: Shape,
    opts: ScanOpts,
) -> Vec<R> {
    let (c, b) = reset_coeffs(a, lam, anchor);
    linear_scan_fwd(&c, Some(&b), &identity_state::<R>(s.b, s.k), s, opts)
}

fn reset_coeffs<R: Real>(a: &[R], lam: &[R], anchor: &[R]) -> (Vec<R>, Vec<R>) {
    let mut c = vec![R::ZERO; a.len()];
    let mut b = vec![R::ZERO; a.len()];
    for (i, l) in lam.iter().enumerate() {
        for j in 0..4 {
            c[i * 4 + j] = *l * a[i * 4 + j];
            b[i * 4 + j] = (R::ONE - *l) * anchor[i * 4 + j];
        }
    }
    (c, b)
}

pub fn reset_scan_bwd<R: Real>(
    a: &[R],
    lam: &[R],
    anchor: &[R],
    h: &[R],
    gh: &[R],
    s: Shape,
    opts: ScanOpts,
) -> ResetGrads<R> {
    let (c, _) = reset_coeffs(a, lam, anchor);
    let g = linear_scan_bwd(&c, h, &identity_state::<R>(s.b, s.k), gh, s, opts);
    let mut da = vec![R::ZERO; a.len()];
    let mut danchor = vec![R::ZERO; a.len()];
    let mut dlam = vec![R::ZERO; lam.len()];
    for (i, l) in lam.iter().enumerate() {
        let mut acc = R::ZERO;
        for j in 0..4 {
            let (dc, db) = (g.dc[i * 4 + j], g.db[i * 4 + j]);
            da[i * 4 + j] = *l * dc;
            danchor[i * 4 + j] = (R::ONE - *l) * db;
            acc += dc * a[i * 4 + j] - db * anchor[i * 4 + j];
        }
        dlam[i] = acc;
    }
    ResetGrads { da, dlam, danchor }
}

// ------------------------------------------------------------------------------------ sign channel

/// Running product of +-1 values along time (parity counting) for `[B][T][K]` inputs.
pub fn sign_cumprod<R: Real>(sig: &[R], b: usize, t: usize, k: usize) -> Vec<R> {
    let mut out = vec![R::ONE; sig.len()];
    out.par_chunks_mut(t * k.max(1))
        .zip(sig.par_chunks(t * k.max(1)))
        .for_each(|(o, x)| {
            let mut cur = vec![R::ONE; k];
            for ti in 0..t {
                for ki in 0..k {
                    if x[ti * k + ki] < R::ZERO {
                        cur[ki] = -cur[ki];
                    }
                    o[ti * k + ki] = cur[ki];
                }
            }
        });
    let _ = b;
    out
}

/// Backward of [`sign_cumprod`]: `d sig_k = sig_k * sum_{t>=k} g_t s_t` because `1 / sig = sig`.
pub fn sign_cumprod_bwd<R: Real>(sig: &[R], s: &[R], g: &[R], t: usize, k: usize) -> Vec<R> {
    let mut out = vec![R::ZERO; sig.len()];
    out.par_chunks_mut(t * k)
        .zip(sig.par_chunks(t * k))
        .zip(s.par_chunks(t * k))
        .zip(g.par_chunks(t * k))
        .for_each(|(((o, x), sv), gv)| {
            let mut acc = vec![R::ZERO; k];
            for ti in (0..t).rev() {
                for ki in 0..k {
                    acc[ki] += gv[ti * k + ki] * sv[ti * k + ki];
                    o[ti * k + ki] = x[ti * k + ki] * acc[ki];
                }
            }
        });
    out
}

// ------------------------------------------------------------------------------------ exp / quad

/// `exp` of pure quaternions `g` (`[n][3]`) to unit quaternions (`[n][4]`).  `live` has one flag per `k`
/// consecutive quaternions; a zero flag forces the identity (and a zero gradient).
pub fn qexp_fwd<R: Real>(g: &[R], live: Option<&[u8]>, k: usize) -> Vec<R> {
    let n = g.len() / 3;
    let mut out = vec![R::ZERO; n * 4];
    out.par_chunks_mut(4096 * 4)
        .enumerate()
        .for_each(|(ci, o)| {
            for (j, q) in o.chunks_exact_mut(4).enumerate() {
                let i = ci * 4096 + j;
                if live.is_some_and(|l| l[i / k] == 0) {
                    q.copy_from_slice(&qone::<R>());
                } else {
                    q.copy_from_slice(&crate::hc::exp_pure::<R, 4>(&g[i * 3..i * 3 + 3]));
                }
            }
        });
    out
}

pub fn qexp_bwd<R: Real>(gq: &[R], g: &[R], live: Option<&[u8]>, k: usize) -> Vec<R> {
    let n = g.len() / 3;
    let mut out = vec![R::ZERO; n * 3];
    out.par_chunks_mut(4096 * 3)
        .enumerate()
        .for_each(|(ci, o)| {
            for (j, d) in o.chunks_exact_mut(3).enumerate() {
                let i = ci * 4096 + j;
                if live.is_some_and(|l| l[i / k] == 0) {
                    continue;
                }
                let ga = ld(gq, i * 4);
                crate::hc::exp_pure_bwd::<R, 4>(&g[i * 3..i * 3 + 3], &ga, d);
            }
        });
    out
}

/// Upper triangle of `q q^T` (10 numbers per quaternion).
pub fn quad_fwd<R: Real>(q: &[R]) -> Vec<R> {
    let n = q.len() / 4;
    let mut out = vec![R::ZERO; n * 10];
    out.par_chunks_mut(4096 * 10)
        .enumerate()
        .for_each(|(ci, o)| {
            for (j, f) in o.chunks_exact_mut(10).enumerate() {
                crate::hc::quad::<R, 4>(&ld(q, (ci * 4096 + j) * 4), f);
            }
        });
    out
}

pub fn quad_bwd<R: Real>(gf: &[R], q: &[R]) -> Vec<R> {
    let n = q.len() / 4;
    let mut out = vec![R::ZERO; n * 4];
    out.par_chunks_mut(4096 * 4)
        .enumerate()
        .for_each(|(ci, o)| {
            for (j, d) in o.chunks_exact_mut(4).enumerate() {
                let i = ci * 4096 + j;
                d.copy_from_slice(&crate::hc::quad_bwd::<R, 4>(
                    &ld(q, i * 4),
                    &gf[i * 10..i * 10 + 10],
                ));
            }
        });
    out
}

/// Sequential reference: the plain triple loop over time, used by tests and as the single-thread baseline.
pub fn linear_scan_reference<R: Real>(c: &[R], b: Option<&[R]>, h0: &[R], s: Shape) -> Vec<R> {
    let mut h = vec![R::ZERO; s.elems()];
    for bi in 0..s.b {
        for ki in 0..s.k {
            let mut cur = ld(h0, (bi * s.k + ki) * 4);
            for t in 0..s.t {
                let i = ((bi * s.t + t) * s.k + ki) * 4;
                cur = qmul(&ld(c, i), &cur);
                if let Some(b) = b {
                    cur = qadd(&cur, &ld(b, i));
                }
                st(&mut h, i, &cur);
            }
        }
    }
    h
}
