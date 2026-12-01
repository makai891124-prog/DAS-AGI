//! Token propagation of a cell by an exact quaternion scan (the Rust twin of `hyperworld.stream.QuatMixer(kind='H')`).
//!
//! ```text
//! g_t = W_g x_t + b_g              x_t in R^h, g_t in R^{3 K}: K pure quaternions
//! a_t = exp(g_t)                   K unit quaternions (exact Lie exponential)
//! p_t = a_t ... a_1                running product, the state of K parallel rotations (associative scan)
//! f_t = upper triangle of p_t p_t^T (10 numbers per quaternion; invariant to the sign of p_t)
//! y_t = W_o f_t + b_o              y_t in R^h
//! ```
//!
//! The scan is `crate::scan::prefix_product` (segmented, rayon-parallel over time), so the cost is linear in the length
//! and the state never leaves the unit sphere.  The backward is the adjoint scan of `crate::scan::linear_scan_bwd`.

use super::gemm::{Mat, View, gemm};
use super::ops::{add_bias, col_sum_acc};
use crate::scan::{
    ScanOpts, Shape, identity_state, linear_scan_bwd, prefix_product, qexp_bwd, qexp_fwd, quad_bwd,
    quad_fwd,
};

/// Parameters of one scan mixer, as slices of the flat parameter vector.
pub struct ScanW<'a, R> {
    pub gen_w: &'a [R], // (3K, h)
    pub gen_b: &'a [R], // (3K)
    pub out_w: &'a [R], // (h, 10K)
    pub out_b: &'a [R], // (h)
}

/// What the backward needs from the forward.
pub struct ScanActs<R> {
    pub g: Vec<R>,
    pub a: Vec<R>,
    pub q: Vec<R>,
    pub f: Vec<R>,
}

impl<R> Default for ScanActs<R> {
    fn default() -> Self {
        ScanActs {
            g: Vec::new(),
            a: Vec::new(),
            q: Vec::new(),
            f: Vec::new(),
        }
    }
}

impl<R> ScanActs<R> {
    /// Number of stored scalars.
    pub fn len(&self) -> usize {
        self.g.len() + self.a.len() + self.q.len() + self.f.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Gradient slices (overwritten, not accumulated, except the two biases which are accumulated).
pub struct ScanG<'a, R> {
    pub gen_w: &'a mut [R],
    pub gen_b: &'a mut [R],
    pub out_w: &'a mut [R],
    pub out_b: &'a mut [R],
}

/// `y = mixer(x)` for `x: (b*t, h)`; fills `acts` for the backward.
pub fn scan_fwd<R: Mat>(
    x: &[R],
    w: &ScanW<R>,
    b: usize,
    t: usize,
    h: usize,
    kq: usize,
    acts: &mut ScanActs<R>,
    y: &mut [R],
) {
    let n = b * t;
    let mut g = vec![R::ZERO; n * 3 * kq];
    gemm(
        n,
        3 * kq,
        h,
        View::rm(x, h),
        View::rm(w.gen_w, h).t(),
        &mut g,
        3 * kq,
        false,
    );
    add_bias(&mut g, w.gen_b);
    let a = qexp_fwd(&g, None, 1);
    let q = prefix_product(&a, Shape::new(b, t, kq), ScanOpts::AUTO);
    let f = quad_fwd(&q);
    gemm(
        n,
        h,
        10 * kq,
        View::rm(&f, 10 * kq),
        View::rm(w.out_w, 10 * kq).t(),
        y,
        h,
        false,
    );
    add_bias(y, w.out_b);
    *acts = ScanActs { g, a, q, f };
}

/// Backward of [`scan_fwd`]: writes the parameter gradients and `dx` (overwritten).
#[allow(clippy::too_many_arguments)]
pub fn scan_bwd<R: Mat>(
    dy: &[R],
    x: &[R],
    w: &ScanW<R>,
    acts: &ScanActs<R>,
    b: usize,
    t: usize,
    h: usize,
    kq: usize,
    g: ScanG<R>,
    dx: &mut [R],
) {
    let n = b * t;
    gemm(
        h,
        10 * kq,
        n,
        View::rm(dy, h).t(),
        View::rm(&acts.f, 10 * kq),
        g.out_w,
        10 * kq,
        false,
    );
    col_sum_acc(dy, h, g.out_b);
    let mut df = vec![R::ZERO; n * 10 * kq];
    gemm(
        n,
        10 * kq,
        h,
        View::rm(dy, h),
        View::rm(w.out_w, 10 * kq),
        &mut df,
        10 * kq,
        false,
    );
    let dq = quad_bwd(&df, &acts.q);
    let shape = Shape::new(b, t, kq);
    let sg = linear_scan_bwd(
        &acts.a,
        &acts.q,
        &identity_state::<R>(b, kq),
        &dq,
        shape,
        ScanOpts::AUTO,
    );
    let dg = qexp_bwd(&sg.dc, &acts.g, None, 1);
    gemm(
        3 * kq,
        h,
        n,
        View::rm(&dg, 3 * kq).t(),
        View::rm(x, h),
        g.gen_w,
        h,
        false,
    );
    col_sum_acc(&dg, 3 * kq, g.gen_b);
    gemm(
        n,
        h,
        3 * kq,
        View::rm(&dg, 3 * kq),
        View::rm(w.gen_w, h),
        dx,
        h,
        false,
    );
}
