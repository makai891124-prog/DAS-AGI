//! Dense matrix products for the H2Q core: `matrixmultiply` micro-kernels tiled over rayon tasks.
//!
//! Every operand is a strided [`View`] (element `(i, j)` at `i * rs + j * cs`), so transposes and column blocks of a wider
//! matrix (the two halves of the model dimension, the q/k/v slices of a fused projection) cost nothing.

use crate::real::Real;
use rayon::prelude::*;

/// Scalar types with a BLAS-style `gemm` and the error function (needed by the exact GELU).
pub trait Mat: Real {
    /// # Safety
    /// Same contract as `matrixmultiply::{sgemm, dgemm}`: all three matrices must be valid for the given strides.
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemm_raw(
        m: usize,
        k: usize,
        n: usize,
        a: *const Self,
        rsa: isize,
        csa: isize,
        b: *const Self,
        rsb: isize,
        csb: isize,
        beta: Self,
        c: *mut Self,
        rsc: isize,
        csc: isize,
    );
    fn erf(self) -> Self;
}

impl Mat for f32 {
    #[inline]
    unsafe fn gemm_raw(
        m: usize,
        k: usize,
        n: usize,
        a: *const f32,
        rsa: isize,
        csa: isize,
        b: *const f32,
        rsb: isize,
        csb: isize,
        beta: f32,
        c: *mut f32,
        rsc: isize,
        csc: isize,
    ) {
        unsafe { matrixmultiply::sgemm(m, k, n, 1.0, a, rsa, csa, b, rsb, csb, beta, c, rsc, csc) }
    }
    #[inline]
    fn erf(self) -> f32 {
        libm::erff(self)
    }
}

impl Mat for f64 {
    #[inline]
    unsafe fn gemm_raw(
        m: usize,
        k: usize,
        n: usize,
        a: *const f64,
        rsa: isize,
        csa: isize,
        b: *const f64,
        rsb: isize,
        csb: isize,
        beta: f64,
        c: *mut f64,
        rsc: isize,
        csc: isize,
    ) {
        unsafe { matrixmultiply::dgemm(m, k, n, 1.0, a, rsa, csa, b, rsb, csb, beta, c, rsc, csc) }
    }
    #[inline]
    fn erf(self) -> f64 {
        libm::erf(self)
    }
}

/// A strided read-only matrix view.
#[derive(Clone, Copy)]
pub struct View<'a, R> {
    pub d: &'a [R],
    pub rs: usize,
    pub cs: usize,
}

impl<'a, R: Copy> View<'a, R> {
    /// Row-major matrix with `cols` columns.
    pub fn rm(d: &'a [R], cols: usize) -> Self {
        View { d, rs: cols, cs: 1 }
    }

    pub fn t(self) -> Self {
        View {
            d: self.d,
            rs: self.cs,
            cs: self.rs,
        }
    }

    /// Sub-matrix starting at `(r0, c0)`.
    pub fn at(self, r0: usize, c0: usize) -> Self {
        View {
            d: &self.d[r0 * self.rs + c0 * self.cs..],
            rs: self.rs,
            cs: self.cs,
        }
    }
}

struct SendPtr<R>(*mut R);
unsafe impl<R> Send for SendPtr<R> {}
unsafe impl<R> Sync for SendPtr<R> {}

fn last_index(rows: usize, cols: usize, rs: usize, cs: usize) -> usize {
    if rows == 0 || cols == 0 {
        0
    } else {
        (rows - 1) * rs + (cols - 1) * cs + 1
    }
}

fn check<R>(m: usize, n: usize, k: usize, a: &View<R>, b: &View<R>, c: &[R], ldc: usize) {
    assert!(
        a.d.len() >= last_index(m, k, a.rs, a.cs),
        "gemm: A view too small"
    );
    assert!(
        b.d.len() >= last_index(k, n, b.rs, b.cs),
        "gemm: B view too small"
    );
    assert!(c.len() >= last_index(m, n, ldc, 1), "gemm: C too small");
}

/// `C[m x n] (+)= A[m x k] * B[k x n]`; `C` is row-major with leading dimension `ldc`, starting at `c[0]`.
/// With `acc == false` the destination is overwritten.  Large products are cut into tiles that run on the rayon pool.
#[allow(clippy::too_many_arguments)]
pub fn gemm<R: Mat>(
    m: usize,
    n: usize,
    k: usize,
    a: View<R>,
    b: View<R>,
    c: &mut [R],
    ldc: usize,
    acc: bool,
) {
    if m == 0 || n == 0 {
        return;
    }
    check(m, n, k, &a, &b, c, ldc);
    if k == 0 {
        if !acc {
            for i in 0..m {
                c[i * ldc..i * ldc + n].fill(R::ZERO);
            }
        }
        return;
    }
    let beta = if acc { R::ONE } else { R::ZERO };
    let threads = rayon::current_num_threads();
    let work = m * n * k;
    let (nm, nn) = if threads <= 1 || work < (1 << 17) {
        (1, 1)
    } else {
        let target = threads * 2;
        let nm = target.min((m / 24).max(1));
        let nn = (target / nm).min((n / 24).max(1)).max(1);
        (nm, nn)
    };
    let (ptr_a, ptr_b) = (a.d.as_ptr() as usize, b.d.as_ptr() as usize);
    let cp = SendPtr(c.as_mut_ptr());
    let (rsa, csa, rsb, csb) = (a.rs as isize, a.cs as isize, b.rs as isize, b.cs as isize);
    let (mt, nt) = (m.div_ceil(nm), n.div_ceil(nn));
    (0..nm * nn).into_par_iter().for_each(|t| {
        let (ti, tj) = (t / nn, t % nn);
        let (i0, j0) = (ti * mt, tj * nt);
        if i0 >= m || j0 >= n {
            return;
        }
        let (mm, nn_) = (mt.min(m - i0), nt.min(n - j0));
        let cp = &cp;
        // SAFETY: tiles of C are disjoint, operands are only read, and the bounds were checked above.
        unsafe {
            R::gemm_raw(
                mm,
                k,
                nn_,
                (ptr_a as *const R).offset(i0 as isize * rsa),
                rsa,
                csa,
                (ptr_b as *const R).offset(j0 as isize * csb),
                rsb,
                csb,
                beta,
                cp.0.add(i0 * ldc + j0),
                ldc as isize,
                1,
            );
        }
    });
}

/// Single-threaded `gemm` for use inside an already parallel loop.
#[allow(clippy::too_many_arguments)]
pub fn gemm_seq<R: Mat>(
    m: usize,
    n: usize,
    k: usize,
    a: View<R>,
    b: View<R>,
    c: &mut [R],
    ldc: usize,
    acc: bool,
) {
    if m == 0 || n == 0 {
        return;
    }
    check(m, n, k, &a, &b, c, ldc);
    let beta = if acc { R::ONE } else { R::ZERO };
    if k == 0 {
        if !acc {
            for i in 0..m {
                c[i * ldc..i * ldc + n].fill(R::ZERO);
            }
        }
        return;
    }
    // SAFETY: bounds checked above.
    unsafe {
        R::gemm_raw(
            m,
            k,
            n,
            a.d.as_ptr(),
            a.rs as isize,
            a.cs as isize,
            b.d.as_ptr(),
            b.rs as isize,
            b.cs as isize,
            beta,
            c.as_mut_ptr(),
            ldc as isize,
            1,
        );
    }
}

/// Raw pointer that may be shared between rayon tasks writing disjoint regions.
pub struct Shared<R>(pub *mut R);
unsafe impl<R> Send for Shared<R> {}
unsafe impl<R> Sync for Shared<R> {}

impl<R> Shared<R> {
    pub fn new(s: &mut [R]) -> Self {
        Shared(s.as_mut_ptr())
    }

    /// # Safety
    /// The caller guarantees that no two tasks touch overlapping ranges and that `off + len` is in bounds.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice(&self, off: usize, len: usize) -> &mut [R] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(off), len) }
    }
}
