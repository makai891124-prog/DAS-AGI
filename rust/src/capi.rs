//! C ABI of the crate (`cdylib`): the scan primitives and the model loss/gradient, for ctypes / FFI callers.
//!
//! All arrays are contiguous row-major; time is the middle axis of `[B][T][K][4]` quaternion tensors, exactly as in
//! `hyperworld/cuda`.  Every function returns 0 on success and a negative code on invalid arguments.  The thread count
//! is controlled by `RAYON_NUM_THREADS` (read when the library is first used).
//!
//! # Safety
//! Every pointer argument must be non-null, aligned, and point to at least as many elements as the shape arguments
//! imply (documented per function in `hyperworld/rust.py`); output buffers must not alias inputs.
#![allow(clippy::missing_safety_doc)]

use crate::model::{Cfg, HwSeq, Mode};
use crate::real::Real;
use crate::scan::{self, Par, ScanOpts, Shape};
use crate::train::{AdamW, clip_grad_norm};
use crate::word::Batch;
use std::slice;

unsafe fn sl<'a, T>(p: *const T, n: usize) -> &'a [T] {
    unsafe { slice::from_raw_parts(p, n) }
}

unsafe fn slm<'a, T>(p: *mut T, n: usize) -> &'a mut [T] {
    unsafe { slice::from_raw_parts_mut(p, n) }
}

fn opts(par: i32, segments: i32) -> ScanOpts {
    let par = match par {
        1 => Par::Off,
        2 => Par::On,
        _ => Par::Auto,
    };
    ScanOpts {
        segments: segments.max(0) as usize,
        par,
    }
}

fn ok(args: &[usize]) -> bool {
    args.iter().all(|&a| a > 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn hw_abi_version() -> i32 {
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn hw_num_threads() -> i32 {
    rayon::current_num_threads() as i32
}

macro_rules! scan_api {
    ($t:ty, $prefix:ident, $fwd:ident, $bwd:ident, $exp:ident, $expb:ident, $quad:ident, $quadb:ident, $sgn:ident) => {
        /// `h_t = a_t h_{t-1}` from the identity; `out` has the shape of `a`.  `par`: 0 auto, 1 serial, 2 parallel.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $prefix(
            a: *const $t,
            b: i64,
            t: i64,
            k: i64,
            par: i32,
            segments: i32,
            out: *mut $t,
        ) -> i32 {
            let s = Shape::new(b as usize, t as usize, k as usize);
            if !ok(&[s.b, s.t, s.k]) {
                return -1;
            }
            let r = scan::prefix_product(unsafe { sl(a, s.elems()) }, s, opts(par, segments));
            unsafe { slm(out, s.elems()) }.copy_from_slice(&r);
            0
        }

        /// `h_t = c_t h_{t-1} + b_t` with initial state `h0` (`[B][K][4]`); `bb` may be null.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $fwd(
            c: *const $t,
            bb: *const $t,
            h0: *const $t,
            b: i64,
            t: i64,
            k: i64,
            par: i32,
            segments: i32,
            out: *mut $t,
        ) -> i32 {
            let s = Shape::new(b as usize, t as usize, k as usize);
            if !ok(&[s.b, s.t, s.k]) {
                return -1;
            }
            let bias = if bb.is_null() {
                None
            } else {
                Some(unsafe { sl(bb, s.elems()) })
            };
            let r = scan::linear_scan_fwd(
                unsafe { sl(c, s.elems()) },
                bias,
                unsafe { sl(h0, s.b * s.k * 4) },
                s,
                opts(par, segments),
            );
            unsafe { slm(out, s.elems()) }.copy_from_slice(&r);
            0
        }

        /// Backward of the linear scan.  `db` may be null; `dh0` has shape `[B][K][4]`.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $bwd(
            c: *const $t,
            h: *const $t,
            h0: *const $t,
            gh: *const $t,
            b: i64,
            t: i64,
            k: i64,
            par: i32,
            segments: i32,
            dc: *mut $t,
            db: *mut $t,
            dh0: *mut $t,
        ) -> i32 {
            let s = Shape::new(b as usize, t as usize, k as usize);
            if !ok(&[s.b, s.t, s.k]) {
                return -1;
            }
            let g = scan::linear_scan_bwd(
                unsafe { sl(c, s.elems()) },
                unsafe { sl(h, s.elems()) },
                unsafe { sl(h0, s.b * s.k * 4) },
                unsafe { sl(gh, s.elems()) },
                s,
                opts(par, segments),
            );
            unsafe { slm(dc, s.elems()) }.copy_from_slice(&g.dc);
            if !db.is_null() {
                unsafe { slm(db, s.elems()) }.copy_from_slice(&g.db);
            }
            unsafe { slm(dh0, s.b * s.k * 4) }.copy_from_slice(&g.dh0);
            0
        }

        /// Unit quaternions `exp(g)` of `n` pure quaternions (`g`: `[n][3]`, `out`: `[n][4]`).
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $exp(g: *const $t, n: i64, out: *mut $t) -> i32 {
            if n <= 0 {
                return -1;
            }
            let n = n as usize;
            let r = scan::qexp_fwd(unsafe { sl(g, n * 3) }, None, 1);
            unsafe { slm(out, n * 4) }.copy_from_slice(&r);
            0
        }

        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $expb(gq: *const $t, g: *const $t, n: i64, out: *mut $t) -> i32 {
            if n <= 0 {
                return -1;
            }
            let n = n as usize;
            let r = scan::qexp_bwd(unsafe { sl(gq, n * 4) }, unsafe { sl(g, n * 3) }, None, 1);
            unsafe { slm(out, n * 3) }.copy_from_slice(&r);
            0
        }

        /// Upper triangle of `q q^T` (10 per quaternion).
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $quad(q: *const $t, n: i64, out: *mut $t) -> i32 {
            if n <= 0 {
                return -1;
            }
            let n = n as usize;
            let r = scan::quad_fwd(unsafe { sl(q, n * 4) });
            unsafe { slm(out, n * 10) }.copy_from_slice(&r);
            0
        }

        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $quadb(gf: *const $t, q: *const $t, n: i64, out: *mut $t) -> i32 {
            if n <= 0 {
                return -1;
            }
            let n = n as usize;
            let r = scan::quad_bwd(unsafe { sl(gf, n * 10) }, unsafe { sl(q, n * 4) });
            unsafe { slm(out, n * 4) }.copy_from_slice(&r);
            0
        }

        /// Running product of +-1 signs along time for `[B][T][K]` input.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $sgn(sig: *const $t, b: i64, t: i64, k: i64, out: *mut $t) -> i32 {
            if b <= 0 || t <= 0 || k <= 0 {
                return -1;
            }
            let n = (b * t * k) as usize;
            let r = scan::sign_cumprod(unsafe { sl(sig, n) }, b as usize, t as usize, k as usize);
            unsafe { slm(out, n) }.copy_from_slice(&r);
            0
        }
    };
}

scan_api!(
    f64,
    hw_prefix_product_f64,
    hw_linear_scan_fwd_f64,
    hw_linear_scan_bwd_f64,
    hw_qexp_fwd_f64,
    hw_qexp_bwd_f64,
    hw_quad_fwd_f64,
    hw_quad_bwd_f64,
    hw_sign_cumprod_f64
);
scan_api!(
    f32,
    hw_prefix_product_f32,
    hw_linear_scan_fwd_f32,
    hw_linear_scan_bwd_f32,
    hw_qexp_fwd_f32,
    hw_qexp_bwd_f32,
    hw_quad_fwd_f32,
    hw_quad_bwd_f32,
    hw_sign_cumprod_f32
);

fn run_model<R: Real, const D: usize>(
    cfg: Cfg,
    params: &[R],
    batch: &Batch,
    mode: Mode,
    grad: *mut R,
    stats: &mut [f64; 2],
) -> i32 {
    let m = HwSeq::<R, D>::from_params(cfg, params.to_vec());
    let st = m.loss_grad(batch, mode);
    if !grad.is_null() {
        unsafe { slm(grad, st.grad.len()) }.copy_from_slice(&st.grad);
    }
    stats[0] = st.loss_sum;
    stats[1] = st.correct as f64;
    0
}

/// Number of parameters of `HwSeq` for the given configuration (`dim` is 4 or 8), or -1.
#[unsafe(no_mangle)]
pub extern "C" fn hw_model_num_params(dim: i32, v: i64, c: i64, ks: i64, kq: i64) -> i64 {
    let (d, w) = (dim as i64, 1 + ks);
    if (dim != 4 && dim != 8) || v <= 0 || c <= 0 || ks < 0 || kq <= 0 {
        return -1;
    }
    ks * v + ks + kq * (d - 1) * v * w + kq * (d - 1) + c * (kq * (d * (d + 1) / 2) * w) + c
}

macro_rules! model_api {
    ($t:ty, $name:ident) => {
        /// Mean cross-entropy loss gradient of `HwSeq` at the last token.  `tok` is `[B][T]` bytes (0 = padding),
        /// `len`/`label` are `[B]` int64.  `stats` receives `[sum of losses, number correct]`.
        /// `mode`: 0 fused (last token only), 1 dense (torch dataflow).  `grad` may be null.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            dim: i32,
            v: i64,
            c: i64,
            ks: i64,
            kq: i64,
            params: *const $t,
            tok: *const u8,
            len: *const i64,
            label: *const i64,
            b: i64,
            t: i64,
            mode: i32,
            grad: *mut $t,
            stats: *mut f64,
        ) -> i32 {
            let n = hw_model_num_params(dim, v, c, ks, kq);
            if n < 0 || b <= 0 || t <= 0 {
                return -1;
            }
            let (bs, tt) = (b as usize, t as usize);
            let lens: Vec<usize> = unsafe { sl(len, bs) }.iter().map(|&x| x as usize).collect();
            if lens.iter().any(|&l| l == 0 || l > tt) {
                return -2;
            }
            let labels: Vec<usize> = unsafe { sl(label, bs) }
                .iter()
                .map(|&x| x as usize)
                .collect();
            if labels.iter().any(|&l| l >= c as usize) {
                return -3;
            }
            let batch = Batch {
                tok: unsafe { sl(tok, bs * tt) }.to_vec(),
                label: labels,
                len: lens,
                lmax: tt,
            };
            let cfg = Cfg {
                v: v as usize,
                c: c as usize,
                ks: ks as usize,
                kq: kq as usize,
                init_scale: 1.0,
            };
            let mode = if mode == 1 { Mode::Dense } else { Mode::Last };
            let p = unsafe { sl(params, n as usize) };
            let mut st = [0.0f64; 2];
            let rc = if dim == 8 {
                run_model::<$t, 8>(cfg, p, &batch, mode, grad, &mut st)
            } else {
                run_model::<$t, 4>(cfg, p, &batch, mode, grad, &mut st)
            };
            unsafe { slm(stats, 2) }.copy_from_slice(&st);
            rc
        }
    };
}

model_api!(f64, hw_model_loss_grad_f64);
model_api!(f32, hw_model_loss_grad_f32);

/// Clips `g` to `max_norm`, then applies `steps` AdamW updates (lr, no weight decay) with that same gradient to `p`;
/// `out_norm` receives the unclipped norm.  A hook for comparing the optimiser with `torch.optim.AdamW`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hw_adamw_clip_f64(
    p: *mut f64,
    g: *mut f64,
    n: i64,
    lr: f64,
    steps: i32,
    max_norm: f64,
    out_norm: *mut f64,
) -> i32 {
    if n <= 0 || steps <= 0 {
        return -1;
    }
    let (p, g) = (unsafe { slm(p, n as usize) }, unsafe { slm(g, n as usize) });
    let mut opt = AdamW::<f64>::new(n as usize);
    let norm = clip_grad_norm(g, max_norm);
    for _ in 0..steps {
        opt.step(p, g, lr);
    }
    unsafe { *out_norm = norm };
    0
}
