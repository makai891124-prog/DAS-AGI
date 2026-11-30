//! Hypercomplex algebras of dimension D = 1, 2, 4, 8 (R, C, H, O) from one const-evaluated Cayley-Dickson table.
//!
//! The doubling rule is the one used by `hyperworld/octonion.py::omul_cd`:
//! `(p, q)(r, s) = (p r - s* q,  s p + q r*)`.  Starting from R it produces exactly the Hamilton product
//! (`ij = k`) at D = 4 and the Python octonion product at D = 8, which `tests/` checks against independent code.
//!
//! The multiplication table is built at compile time, so `mul::<f32, 4>` unrolls into the same 16 multiply-adds
//! as a hand-written quaternion product and `mul::<f32, 8>` into 64.

use crate::real::Real;

const fn conj_sign(i: usize) -> i8 {
    if i == 0 { 1 } else { -1 }
}

/// `e_i * e_j = sign * e_k` in the Cayley-Dickson algebra of dimension `d`.
pub const fn basis_mul(d: usize, i: usize, j: usize) -> (usize, i8) {
    if d == 1 {
        return (0, 1);
    }
    let h = d / 2;
    if i < h && j < h {
        basis_mul(h, i, j)
    } else if i < h {
        let (k, s) = basis_mul(h, j - h, i);
        (h + k, s)
    } else if j < h {
        let (k, s) = basis_mul(h, i - h, j);
        (h + k, s * conj_sign(j))
    } else {
        let (k, s) = basis_mul(h, j - h, i - h);
        (k, -s * conj_sign(j - h))
    }
}

const fn build<const D: usize>() -> [[(u8, i8); D]; D] {
    let mut t = [[(0u8, 0i8); D]; D];
    let mut i = 0;
    while i < D {
        let mut j = 0;
        while j < D {
            let (k, s) = basis_mul(D, i, j);
            t[i][j] = (k as u8, s);
            j += 1;
        }
        i += 1;
    }
    t
}

pub struct Alg<const D: usize>;

impl<const D: usize> Alg<D> {
    /// `TABLE[i][j] = (k, sign)` with `e_i e_j = sign e_k`.
    pub const TABLE: [[(u8, i8); D]; D] = build::<D>();
    /// Number of entries of the upper triangle of `h h^T` (the sign-blind quadratic readout).
    pub const QUAD: usize = D * (D + 1) / 2;
}

#[inline(always)]
pub fn identity<R: Real, const D: usize>() -> [R; D] {
    let mut o = [R::ZERO; D];
    o[0] = R::ONE;
    o
}

#[inline(always)]
pub fn mul<R: Real, const D: usize>(a: &[R; D], b: &[R; D]) -> [R; D] {
    let mut o = [R::ZERO; D];
    for i in 0..D {
        for j in 0..D {
            let (k, s) = Alg::<D>::TABLE[i][j];
            let v = a[i] * b[j];
            if s > 0 {
                o[k as usize] += v;
            } else {
                o[k as usize] -= v;
            }
        }
    }
    o
}

/// Gradients of `mul`: given `gout = dL/d(a b)` returns `(dL/da, dL/db)`.
#[inline(always)]
pub fn mul_bwd<R: Real, const D: usize>(a: &[R; D], b: &[R; D], gout: &[R; D]) -> ([R; D], [R; D]) {
    let mut ga = [R::ZERO; D];
    let mut gb = [R::ZERO; D];
    for i in 0..D {
        for j in 0..D {
            let (k, s) = Alg::<D>::TABLE[i][j];
            let g = gout[k as usize];
            if s > 0 {
                ga[i] += g * b[j];
                gb[j] += g * a[i];
            } else {
                ga[i] -= g * b[j];
                gb[j] -= g * a[i];
            }
        }
    }
    (ga, gb)
}

#[inline(always)]
pub fn conj<R: Real, const D: usize>(a: &[R; D]) -> [R; D] {
    let mut o = *a;
    for v in o.iter_mut().skip(1) {
        *v = -*v;
    }
    o
}

#[inline(always)]
pub fn norm2<R: Real, const D: usize>(a: &[R; D]) -> R {
    let mut s = R::ZERO;
    for v in a {
        s += *v * *v;
    }
    s
}

pub const EXP_EPS: f64 = 1e-12;

/// `exp` of a pure element `g` (length D-1): `(cos n, sin(n)/n * g)` with `n = sqrt(|g|^2 + 1e-12)`, a unit element.
/// The `1e-12` is the one in `hyperworld/algebra.py::qexp` (keeps the gradient finite at g = 0).
#[inline(always)]
pub fn exp_pure<R: Real, const D: usize>(g: &[R]) -> [R; D] {
    debug_assert_eq!(g.len(), D - 1);
    let mut n2 = R::from_f64(EXP_EPS);
    for v in g {
        n2 += *v * *v;
    }
    let n = n2.sqrt();
    let s = n.sin() / n;
    let mut o = [R::ZERO; D];
    o[0] = n.cos();
    for (i, v) in g.iter().enumerate() {
        o[i + 1] = s * *v;
    }
    o
}

/// d(sin n / n)/dn, with a series near zero where the closed form cancels catastrophically.
#[inline(always)]
fn dsinc<R: Real>(n: R, sin_n: R, cos_n: R) -> R {
    if n < R::from_f64(0.05) {
        let n2 = n * n;
        n * (R::from_f64(-1.0 / 3.0)
            + n2 * (R::from_f64(1.0 / 30.0) - n2 * R::from_f64(1.0 / 840.0)))
    } else {
        (n * cos_n - sin_n) / (n * n)
    }
}

/// Backward of `exp_pure`: `ga` is the gradient w.r.t. the D output coordinates; writes the D-1 gradients into `dg`.
#[inline(always)]
pub fn exp_pure_bwd<R: Real, const D: usize>(g: &[R], ga: &[R; D], dg: &mut [R]) {
    let mut n2 = R::from_f64(EXP_EPS);
    for v in g {
        n2 += *v * *v;
    }
    let n = n2.sqrt();
    let (sn, cs) = (n.sin(), n.cos());
    let s = sn / n;
    let ds = dsinc(n, sn, cs);
    let mut dot = R::ZERO;
    for i in 0..D - 1 {
        dot += ga[i + 1] * g[i];
    }
    let radial = (-ga[0] * sn + dot * ds) / n;
    for i in 0..D - 1 {
        dg[i] = s * ga[i + 1] + radial * g[i];
    }
}

/// Upper triangle of `h h^T` in `torch.triu_indices(D, D)` order: (0,0),(0,1),...,(0,D-1),(1,1),...
#[inline(always)]
pub fn quad<R: Real, const D: usize>(h: &[R; D], out: &mut [R]) {
    let mut n = 0;
    for i in 0..D {
        for j in i..D {
            out[n] = h[i] * h[j];
            n += 1;
        }
    }
}

#[inline(always)]
pub fn quad_bwd<R: Real, const D: usize>(h: &[R; D], gq: &[R]) -> [R; D] {
    let mut gh = [R::ZERO; D];
    let mut n = 0;
    for i in 0..D {
        for j in i..D {
            gh[i] += gq[n] * h[j];
            gh[j] += gq[n] * h[i];
            n += 1;
        }
    }
    gh
}

/// The 8x8 (or DxD) left-multiplication matrix `L(a)`, row-major: `L(a) b = a b`.
pub fn lmat<R: Real, const D: usize>(a: &[R; D]) -> Vec<R> {
    let mut m = vec![R::ZERO; D * D];
    for i in 0..D {
        for j in 0..D {
            let (k, s) = Alg::<D>::TABLE[i][j];
            let v = a[i];
            let e = &mut m[k as usize * D + j];
            if s > 0 {
                *e += v;
            } else {
                *e -= v;
            }
        }
    }
    m
}

/// Associator `(a b) c - a (b c)`; zero exactly for D <= 4, nonzero for octonions.
pub fn associator<R: Real, const D: usize>(a: &[R; D], b: &[R; D], c: &[R; D]) -> [R; D] {
    let l = mul(&mul(a, b), c);
    let r = mul(a, &mul(b, c));
    let mut o = [R::ZERO; D];
    for i in 0..D {
        o[i] = l[i] - r[i];
    }
    o
}
