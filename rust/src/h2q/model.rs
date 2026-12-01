//! The H2Q-Transformer core in Rust: Hamilton-Kronecker layers (HKL), the two-stream coupled block with quaternion
//! attention, a byte-level language model head, and a forward/backward pass with two activation-memory modes.
//!
//! Source of the architecture: <https://github.com/makai891124-prog/H2Q-Transformer> (MIT, `main.py`).  Everything here is
//! checked against that code through golden files (`tests/data/h2q_golden.*`, made by `tools/make_h2q_golden.py`).
//!
//! ```text
//! W      = sum_r H_r (x) B_r              H_r: real 4s x 4s representation of an s x s quaternion matrix (shared "bank")
//! y      = x W^T + bias                   B_r: f x f real factors (per layer), D = 4 s f
//! block  : y1 = x1 + F(x2),  y2 = x2 + G(y1)        (x = [x1 | x2], each of width D)
//!          F = Attn(LN(.)) ; attention = q,k,v HKL, causal softmax, quaternion gate, o HKL
//!          G = HKL(GELU(HKL(LN(.))))
//! loss   = CE + axiom * 0.01 * sum_{HKL, r} || B_r^T B_r - I ||_F
//! ```
//!
//! The weight W is materialised once per layer and applied by one GEMM (the structured form does `R (4 s f (f + 4 s))`
//! multiply-adds per token against `16 s^2 f^2` for the dense product, which is about the same at the original rank 8), and
//! the gradient of W is projected back onto the factors `H_r` and `B_r`.
//!
//! [`Memory::Reversible`] never stores the layer inputs: the backward pass reconstructs them from the layer outputs with the
//! inverse of the coupling (`x2 = y2 - G(y1)`, `x1 = y1 - F(x2)`), so activation memory does not grow with depth.

use super::gemm::{Mat, View, gemm};
use super::hscan::{HDims, HScanActs, HScanG, HScanW, hscan_bwd, hscan_fwd};
use super::ops::*;
use super::scanmix::{ScanActs, ScanG, ScanW, scan_bwd, scan_fwd};
use crate::rng::Rng;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Structure {
    /// `H_r` is the quaternion-matrix representation of `A_r` (original).
    Hamilton,
    /// `H_r` is an unconstrained `4s x 4s` matrix (same shape, no quaternion structure).
    Free,
    /// Plain dense weights.
    Dense,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadLayout {
    /// The original reshape without a transpose (a token only sees its own `T/H`-token block).
    Orig,
    /// The intended head split.
    Heads,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixer {
    /// Causal softmax attention (original).
    Attn,
    /// The attention is replaced by an exact quaternion scan (see `scanmix`).
    QScan,
    /// Gated attention plus the scan features, added before `W_o`.
    Both,
    /// The attention is replaced by a scan over products of Householder reflections (see `hscan`).
    HScan,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Memory {
    /// Keep the input of every layer.
    Store,
    /// Keep only the last output and reconstruct the inputs while going backwards.
    Reversible,
}

#[derive(Clone, Debug)]
pub struct Cfg {
    pub vocab: usize,
    pub dim: usize,
    pub factor: usize,
    pub rank: usize,
    pub depth: usize,
    pub seq: usize,
    pub heads: usize,
    pub structure: Structure,
    pub layout: HeadLayout,
    pub gate: Gate,
    pub shared_bank: bool,
    pub axiom: f64,
    pub mixer: Mixer,
    /// Quaternion channels of the scan.
    pub scan_quats: usize,
    /// Learned position embedding; `false` makes the model position-free (the scan carries the order).
    pub pos: bool,
    /// Householder scan: reflections per token and channel (`scan_quats` is also its channel count).
    pub house_k: usize,
    /// Householder scan: per-token on/off switch of every reflection (straight-through), so the parity can be odd.
    pub house_gate: bool,
}

impl Cfg {
    /// The configuration of the original `main.py` (1,127,968 parameters).
    pub fn original() -> Cfg {
        Cfg {
            vocab: 256,
            dim: 768,
            factor: 32,
            rank: 8,
            depth: 12,
            seq: 128,
            heads: 8,
            structure: Structure::Hamilton,
            layout: HeadLayout::Orig,
            gate: Gate::Adjacent,
            shared_bank: true,
            axiom: 0.1,
            mixer: Mixer::Attn,
            scan_quats: 8,
            pos: true,
            house_k: 4,
            house_gate: true,
        }
    }

    pub fn half(&self) -> usize {
        self.dim / 2
    }

    pub fn has_attn(&self) -> bool {
        matches!(self.mixer, Mixer::Attn | Mixer::Both)
    }

    /// Quaternion scan.
    pub fn has_scan(&self) -> bool {
        matches!(self.mixer, Mixer::QScan | Mixer::Both)
    }

    /// Householder scan.
    pub fn has_hscan(&self) -> bool {
        self.mixer == Mixer::HScan
    }

    /// Reflections per token over all channels of the Householder scan.
    pub fn house_units(&self) -> usize {
        self.scan_quats * self.house_k
    }

    /// The HKLs of a layer that carry orthogonal factors, in parameter order.
    fn hkls<'a>(&self, li: &'a LayerIx) -> Vec<&'a HklIx> {
        let mut v = Vec::with_capacity(6);
        if self.has_attn() {
            v.extend([&li.q, &li.k, &li.v]);
        }
        v.extend([&li.o, &li.f1, &li.f2]);
        v
    }

    /// `s`: the quaternion-matrix size, `half = 4 s f`.
    pub fn sub(&self) -> usize {
        self.half() / (4 * self.factor)
    }

    pub fn check(&self) {
        assert!(
            self.dim % 2 == 0 && self.half() % (4 * self.factor) == 0,
            "dim/2 must be a multiple of 4*factor"
        );
        assert!(
            !self.has_attn() || self.half() % (self.heads * 4) == 0,
            "head dim must be a multiple of 4"
        );
        assert!(
            !(self.has_scan() || self.has_hscan()) || self.scan_quats >= 1,
            "the scan needs at least one channel"
        );
        assert!(
            !self.has_hscan() || self.house_k >= 1,
            "the Householder scan needs at least one reflection"
        );
        assert!(self.vocab <= 256, "tokens are bytes");
    }

    fn bank_len(&self) -> usize {
        let s = self.sub();
        match self.structure {
            Structure::Hamilton => self.rank * 4 * s * s,
            Structure::Free => self.rank * 16 * s * s,
            Structure::Dense => 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct HklIx {
    /// `B` factors `(R, f, f)`, or the dense weight `(D, D)`.
    pub w: usize,
    pub bias: usize,
}

/// Offsets of one scan mixer: `gen (3K x h)`, its bias, `out (h x 10K)`, its bias, contiguous in this order.
#[derive(Clone, Debug)]
pub struct ScanIx {
    pub gen_w: usize,
    pub gen_b: usize,
    pub out_w: usize,
    pub out_b: usize,
}

/// Offsets of one Householder scan mixer, contiguous in this order: `u (4CK x h)`, bias, `gate (CK x h)`, bias (both
/// empty without gate), `out (h x 16C)`, bias.
#[derive(Clone, Debug)]
pub struct HScanIx {
    pub u_w: usize,
    pub u_b: usize,
    pub g_w: usize,
    pub g_b: usize,
    pub out_w: usize,
    pub out_b: usize,
}

#[derive(Clone, Debug)]
pub struct LayerIx {
    pub n1w: usize,
    pub n1b: usize,
    /// `q`, `k`, `v` are placeholders (offset 0) when the mixer has no attention.
    pub q: HklIx,
    pub k: HklIx,
    pub v: HklIx,
    pub o: HklIx,
    pub scan: Option<ScanIx>,
    pub hscan: Option<HScanIx>,
    pub n2w: usize,
    pub n2b: usize,
    pub f1: HklIx,
    pub f2: HklIx,
    pub bank: usize,
}

#[derive(Clone, Debug)]
pub struct Ix {
    pub tok: usize,
    pub pos: usize,
    pub banks: Vec<usize>,
    pub layers: Vec<LayerIx>,
    pub head_w: usize,
    pub head_b: usize,
    pub n: usize,
}

fn layout(cfg: &Cfg) -> Ix {
    let (h, f, r) = (cfg.half(), cfg.factor, cfg.rank);
    let mut off = 0usize;
    let mut take = |n: usize| {
        let o = off;
        off += n;
        o
    };
    let nb = if cfg.structure == Structure::Dense {
        0
    } else if cfg.shared_bank {
        1
    } else {
        cfg.depth
    };
    let banks: Vec<usize> = (0..nb).map(|_| take(cfg.bank_len())).collect();
    let tok = take(cfg.vocab * cfg.dim);
    let pos = take(if cfg.pos { cfg.seq * cfg.dim } else { 0 });
    let wlen = if cfg.structure == Structure::Dense {
        h * h
    } else {
        r * f * f
    };
    let hkl = |t: &mut dyn FnMut(usize) -> usize| HklIx {
        w: t(wlen),
        bias: t(h),
    };
    let kq = cfg.scan_quats;
    let mut layers = Vec::new();
    for l in 0..cfg.depth {
        let n1w = take(h);
        let n1b = take(h);
        let (q, k, v) = if cfg.has_attn() {
            (hkl(&mut take), hkl(&mut take), hkl(&mut take))
        } else {
            let none = HklIx { w: 0, bias: 0 };
            (none.clone(), none.clone(), none)
        };
        let o = hkl(&mut take);
        let scan = cfg.has_scan().then(|| ScanIx {
            gen_w: take(3 * kq * h),
            gen_b: take(3 * kq),
            out_w: take(h * 10 * kq),
            out_b: take(h),
        });
        let hscan = cfg.has_hscan().then(|| {
            let nu = cfg.house_units();
            let gl = if cfg.house_gate { nu } else { 0 };
            HScanIx {
                u_w: take(4 * nu * h),
                u_b: take(4 * nu),
                g_w: take(gl * h),
                g_b: take(gl),
                out_w: take(h * 16 * kq),
                out_b: take(h),
            }
        });
        let n2w = take(h);
        let n2b = take(h);
        let f1 = hkl(&mut take);
        let f2 = hkl(&mut take);
        let bank = if cfg.shared_bank { 0 } else { l };
        layers.push(LayerIx {
            n1w,
            n1b,
            q,
            k,
            v,
            o,
            scan,
            hscan,
            n2w,
            n2b,
            f1,
            f2,
            bank,
        });
    }
    let head_w = take(cfg.vocab * cfg.dim);
    let head_b = take(cfg.vocab);
    Ix {
        tok,
        pos,
        banks,
        layers,
        head_w,
        head_b,
        n: off,
    }
}

// block (row, col) of [[r,-i,-j,-k],[i,r,-k,j],[j,k,r,-i],[k,-j,i,r]]: component index and sign
const HAM_IDX: [usize; 16] = [0, 1, 2, 3, 1, 0, 3, 2, 2, 3, 0, 1, 3, 2, 1, 0];
const HAM_SGN: [i8; 16] = [1, -1, -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, -1, 1, 1];

/// `(R,4,s,s)` quaternion-matrix components -> `(R,4s,4s)` real left-multiplication matrices.
pub fn hamilton_expand<R: Mat>(a: &[R], rank: usize, s: usize) -> Vec<R> {
    let s4 = 4 * s;
    let mut h = vec![R::ZERO; rank * s4 * s4];
    for r in 0..rank {
        for blk in 0..16 {
            let (row, col) = (blk / 4, blk % 4);
            let sg = if HAM_SGN[blk] > 0 { R::ONE } else { -R::ONE };
            for x in 0..s {
                for y in 0..s {
                    h[r * s4 * s4 + (row * s + x) * s4 + col * s + y] =
                        sg * a[((r * 4) + HAM_IDX[blk]) * s * s + x * s + y];
                }
            }
        }
    }
    h
}

/// Adjoint of [`hamilton_expand`]: accumulates into `da`.
pub fn hamilton_adjoint<R: Mat>(dh: &[R], rank: usize, s: usize, da: &mut [R]) {
    let s4 = 4 * s;
    for r in 0..rank {
        for blk in 0..16 {
            let (row, col) = (blk / 4, blk % 4);
            let neg = HAM_SGN[blk] < 0;
            for x in 0..s {
                for y in 0..s {
                    let g = dh[r * s4 * s4 + (row * s + x) * s4 + col * s + y];
                    let t = &mut da[((r * 4) + HAM_IDX[blk]) * s * s + x * s + y];
                    if neg {
                        *t -= g;
                    } else {
                        *t += g;
                    }
                }
            }
        }
    }
}

/// `W[(k f + j), (s f + i)] = sum_r H[r][k][s] B[r][j][i]`, i.e. `sum_r H_r (x) B_r` in `np.kron` order.
pub fn build_weight<R: Mat>(h: &[R], b: &[R], rank: usize, s4: usize, f: usize, w: &mut [R]) {
    let d = s4 * f;
    w.par_chunks_mut(d).enumerate().for_each(|(row, wr)| {
        let (k, j) = (row / f, row % f);
        wr.fill(R::ZERO);
        for r in 0..rank {
            let brow = &b[r * f * f + j * f..r * f * f + (j + 1) * f];
            for sp in 0..s4 {
                let hv = h[r * s4 * s4 + k * s4 + sp];
                let dst = &mut wr[sp * f..(sp + 1) * f];
                for i in 0..f {
                    dst[i] += hv * brow[i];
                }
            }
        }
    });
}

/// Adjoint of [`build_weight`]: accumulates `dH` (`R*s4*s4`) and `dB` (`R*f*f`) from `dW`.
pub fn project_weight_grad<R: Mat>(
    dw: &[R],
    h: &[R],
    b: &[R],
    rank: usize,
    s4: usize,
    f: usize,
    dh: &mut [R],
    db: &mut [R],
) {
    let d = s4 * f;
    dh.par_chunks_mut(s4 * s4)
        .zip(db.par_chunks_mut(f * f))
        .enumerate()
        .take(rank)
        .for_each(|(r, (dhr, dbr))| {
            for k in 0..s4 {
                for sp in 0..s4 {
                    let hv = h[r * s4 * s4 + k * s4 + sp];
                    let mut acc = R::ZERO;
                    for j in 0..f {
                        let drow = &dw[(k * f + j) * d + sp * f..(k * f + j) * d + (sp + 1) * f];
                        let brow = &b[r * f * f + j * f..r * f * f + (j + 1) * f];
                        let dbrow = &mut dbr[j * f..(j + 1) * f];
                        for i in 0..f {
                            acc += drow[i] * brow[i];
                            dbrow[i] += hv * drow[i];
                        }
                    }
                    dhr[k * s4 + sp] += acc;
                }
            }
        });
}

/// Materialised weights of one layer.
pub struct LayerW<R> {
    wqkv: Vec<R>,
    bqkv: Vec<R>,
    wo: Vec<R>,
    bo: Vec<R>,
    w1: Vec<R>,
    b1: Vec<R>,
    w2: Vec<R>,
    b2: Vec<R>,
}

/// Activations of one block (re-used for every layer) and the backward scratch.
pub struct Ws<R> {
    n: usize,
    b: usize,
    t: usize,
    a1: Vec<R>,
    qkv: Vec<R>,
    probs: Vec<R>,
    att: Vec<R>,
    gt: Vec<R>,
    fo: Vec<R>,
    a2: Vec<R>,
    hp: Vec<R>,
    ha: Vec<R>,
    go: Vec<R>,
    mu1: Vec<R>,
    rs1: Vec<R>,
    mu2: Vec<R>,
    rs2: Vec<R>,
    y1: Vec<R>,
    t1: Vec<R>,
    t2: Vec<R>,
    t3: Vec<R>,
    dqkv: Vec<R>,
    dwqkv: Vec<R>,
    dwo: Vec<R>,
    dw1: Vec<R>,
    dw2: Vec<R>,
    sacts: ScanActs<R>,
    hacts: HScanActs<R>,
    sy: Vec<R>,
    sdx: Vec<R>,
}

impl<R: Mat> Ws<R> {
    pub fn new(cfg: &Cfg, b: usize, t: usize) -> Self {
        let (n, h) = (b * t, cfg.half());
        let z = |k: usize| vec![R::ZERO; k];
        let (na, ns) = (
            cfg.has_attn() as usize,
            (cfg.has_scan() || cfg.has_hscan()) as usize,
        );
        Ws {
            n,
            b,
            t,
            a1: z(n * h),
            qkv: z(na * n * 3 * h),
            probs: z(na * b * cfg.heads * t * t),
            att: z(na * n * h),
            gt: z(n * h),
            fo: z(n * h),
            a2: z(n * h),
            hp: z(n * h),
            ha: z(n * h),
            go: z(n * h),
            mu1: z(n),
            rs1: z(n),
            mu2: z(n),
            rs2: z(n),
            y1: z(n * h),
            t1: z(n * h),
            t2: z(n * h),
            t3: z(n * h),
            dqkv: z(na * n * 3 * h),
            dwqkv: z(na * 3 * h * h),
            dwo: z(h * h),
            dw1: z(h * h),
            dw2: z(h * h),
            sacts: ScanActs::default(),
            hacts: HScanActs::default(),
            sy: z(ns * n * h),
            sdx: z(ns * n * h),
        }
    }

    /// Bytes held by the workspace (independent of depth).
    pub fn bytes(&self) -> usize {
        let e = std::mem::size_of::<R>();
        let n = [
            &self.a1,
            &self.qkv,
            &self.probs,
            &self.att,
            &self.gt,
            &self.fo,
            &self.a2,
            &self.hp,
            &self.ha,
            &self.go,
            &self.mu1,
            &self.rs1,
            &self.mu2,
            &self.rs2,
            &self.y1,
            &self.t1,
            &self.t2,
            &self.t3,
            &self.dqkv,
            &self.dwqkv,
            &self.dwo,
            &self.dw1,
            &self.dw2,
            &self.sy,
            &self.sdx,
        ]
        .iter()
        .map(|v| v.len())
        .sum::<usize>();
        e * (n + self.sacts.len() + self.hacts.len())
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub ce: f64,
    pub ortho: f64,
    pub total: f64,
}

#[derive(Clone)]
pub struct H2Q<R> {
    pub cfg: Cfg,
    pub p: Vec<R>,
    pub ix: Ix,
}

fn orthogonal(rng: &mut Rng, n: usize) -> Vec<f64> {
    // Gram-Schmidt on a Gaussian matrix: Haar-distributed (positive diagonal of R)
    let mut m: Vec<f64> = (0..n * n).map(|_| rng.normal()).collect();
    for i in 0..n {
        for j in 0..i {
            let dot: f64 = (0..n).map(|k| m[i * n + k] * m[j * n + k]).sum();
            for k in 0..n {
                m[i * n + k] -= dot * m[j * n + k];
            }
        }
        let nrm = (0..n)
            .map(|k| m[i * n + k] * m[i * n + k])
            .sum::<f64>()
            .sqrt();
        for k in 0..n {
            m[i * n + k] /= nrm;
        }
    }
    m
}

impl<R: Mat> H2Q<R> {
    pub fn new(cfg: Cfg, seed: u64) -> Self {
        cfg.check();
        let ix = layout(&cfg);
        let mut p = vec![R::ZERO; ix.n];
        let mut rng = Rng::new(seed);
        let (h, f, s, rk) = (cfg.half(), cfg.factor, cfg.sub(), cfg.rank);
        let put = |p: &mut [R], off: usize, v: &[f64], sc: f64| {
            for (i, x) in v.iter().enumerate() {
                p[off + i] = R::from_f64(x * sc);
            }
        };
        for &b in &ix.banks {
            for r in 0..rk {
                let sc = ((r + 1) as f64).powf(-0.5);
                match cfg.structure {
                    Structure::Hamilton => {
                        for c in 0..4 {
                            let m = orthogonal(&mut rng, s);
                            put(&mut p, b + (r * 4 + c) * s * s, &m, sc);
                        }
                    }
                    _ => {
                        let m = orthogonal(&mut rng, 4 * s);
                        put(&mut p, b + r * 16 * s * s, &m, sc);
                    }
                }
            }
        }
        for x in &mut p[ix.tok..ix.tok + cfg.vocab * cfg.dim] {
            *x = R::from_f64(rng.normal());
        }
        if cfg.pos {
            for x in &mut p[ix.pos..ix.pos + cfg.seq * cfg.dim] {
                *x = R::from_f64(0.02 * rng.normal());
            }
        }
        let bound = 1.0 / (h as f64).sqrt();
        for li in &ix.layers {
            for o in [li.n1w, li.n2w] {
                p[o..o + h].fill(R::ONE);
            }
            for hk in cfg.hkls(li) {
                if cfg.structure == Structure::Dense {
                    for x in &mut p[hk.w..hk.w + h * h] {
                        *x = R::from_f64((2.0 * rng.f64() - 1.0) * bound);
                    }
                    for x in &mut p[hk.bias..hk.bias + h] {
                        *x = R::from_f64((2.0 * rng.f64() - 1.0) * bound);
                    }
                } else {
                    for r in 0..rk {
                        let m = orthogonal(&mut rng, f);
                        put(&mut p, hk.w + r * f * f, &m, ((r + 1) as f64).powf(-0.5));
                    }
                }
            }
            if let Some(sx) = &li.scan {
                let (gb, ob) = (
                    1.0 / (h as f64).sqrt(),
                    1.0 / ((10 * cfg.scan_quats) as f64).sqrt(),
                );
                for (off, len, bd) in [
                    (sx.gen_w, 3 * cfg.scan_quats * h, gb),
                    (sx.gen_b, 3 * cfg.scan_quats, gb),
                    (sx.out_w, h * 10 * cfg.scan_quats, ob),
                    (sx.out_b, h, ob),
                ] {
                    for x in &mut p[off..off + len] {
                        *x = R::from_f64((2.0 * rng.f64() - 1.0) * bd);
                    }
                }
            }
            if let Some(hx) = &li.hscan {
                let nu = cfg.house_units();
                let gl = if cfg.house_gate { nu } else { 0 };
                let (ib, ob) = (
                    1.0 / (h as f64).sqrt(),
                    1.0 / ((16 * cfg.scan_quats) as f64).sqrt(),
                );
                for (off, len, bd) in [
                    (hx.u_w, 4 * nu * h, ib),
                    (hx.u_b, 4 * nu, ib),
                    (hx.g_w, gl * h, ib),
                    (hx.g_b, gl, ib),
                    (hx.out_w, h * 16 * cfg.scan_quats, ob),
                    (hx.out_b, h, ob),
                ] {
                    for x in &mut p[off..off + len] {
                        *x = R::from_f64((2.0 * rng.f64() - 1.0) * bd);
                    }
                }
            }
        }
        let hb = 1.0 / (cfg.dim as f64).sqrt();
        for x in &mut p[ix.head_w..ix.head_w + cfg.vocab * cfg.dim] {
            *x = R::from_f64((2.0 * rng.f64() - 1.0) * hb);
        }
        for x in &mut p[ix.head_b..ix.head_b + cfg.vocab] {
            *x = R::from_f64((2.0 * rng.f64() - 1.0) * hb);
        }
        H2Q { cfg, p, ix }
    }

    pub fn from_params(cfg: Cfg, p: Vec<R>) -> Self {
        cfg.check();
        let ix = layout(&cfg);
        assert_eq!(p.len(), ix.n, "parameter vector has the wrong length");
        H2Q { cfg, p, ix }
    }

    pub fn n_params(&self) -> usize {
        self.ix.n
    }

    /// `(name, offset, length)` of every tensor, with the names of the PyTorch `state_dict` of `hyperworld/h2q.py`
    /// (which match `main.py`, except that the original also lists the shared bank under every layer).
    pub fn param_names(&self) -> Vec<(String, usize, usize)> {
        let (c, h) = (&self.cfg, self.cfg.half());
        let wl = if c.structure == Structure::Dense {
            h * h
        } else {
            c.rank * c.factor * c.factor
        };
        let mut v = Vec::new();
        for (i, &b) in self.ix.banks.iter().enumerate() {
            let name = if c.shared_bank {
                "structure_bank.factors_A".to_string()
            } else {
                format!("layers.{i}.bank.factors_A")
            };
            v.push((name, b, c.bank_len()));
        }
        v.push(("token_emb.weight".into(), self.ix.tok, c.vocab * c.dim));
        if c.pos {
            v.push(("pos_emb".into(), self.ix.pos, c.seq * c.dim));
        }
        let (wn, bn) = if c.structure == Structure::Dense {
            ("lin.weight", "lin.bias")
        } else {
            ("factors_B", "bias")
        };
        for (l, li) in self.ix.layers.iter().enumerate() {
            let p = format!("layers.{l}");
            v.push((format!("{p}.norm1.weight"), li.n1w, h));
            v.push((format!("{p}.norm1.bias"), li.n1b, h));
            let (kq, projs) = (
                c.scan_quats,
                [
                    ("attn.q_proj", &li.q),
                    ("attn.k_proj", &li.k),
                    ("attn.v_proj", &li.v),
                    ("attn.o_proj", &li.o),
                ],
            );
            for (nm, hk) in projs {
                if !c.has_attn() && nm != "attn.o_proj" {
                    continue;
                }
                v.push((format!("{p}.{nm}.{wn}"), hk.w, wl));
                v.push((format!("{p}.{nm}.{bn}"), hk.bias, h));
            }
            if let Some(sx) = &li.scan {
                let s = format!("{p}.attn.scan.mix");
                v.push((format!("{s}.gen.weight"), sx.gen_w, 3 * kq * h));
                v.push((format!("{s}.gen.bias"), sx.gen_b, 3 * kq));
                v.push((format!("{s}.out.weight"), sx.out_w, h * 10 * kq));
                v.push((format!("{s}.out.bias"), sx.out_b, h));
            }
            if let Some(hx) = &li.hscan {
                let s = format!("{p}.attn.hscan");
                let nu = c.house_units();
                v.push((format!("{s}.u.weight"), hx.u_w, 4 * nu * h));
                v.push((format!("{s}.u.bias"), hx.u_b, 4 * nu));
                if c.house_gate {
                    v.push((format!("{s}.gate.weight"), hx.g_w, nu * h));
                    v.push((format!("{s}.gate.bias"), hx.g_b, nu));
                }
                v.push((format!("{s}.out.weight"), hx.out_w, h * 16 * kq));
                v.push((format!("{s}.out.bias"), hx.out_b, h));
            }
            v.push((format!("{p}.norm2.weight"), li.n2w, h));
            v.push((format!("{p}.norm2.bias"), li.n2b, h));
            for (nm, hk) in [("ffn_1", &li.f1), ("ffn_2", &li.f2)] {
                v.push((format!("{p}.{nm}.{wn}"), hk.w, wl));
                v.push((format!("{p}.{nm}.{bn}"), hk.bias, h));
            }
        }
        v.push(("head.weight".into(), self.ix.head_w, c.vocab * c.dim));
        v.push(("head.bias".into(), self.ix.head_b, c.vocab));
        v
    }

    fn h_matrices(&self) -> Vec<Vec<R>> {
        let (s, rk) = (self.cfg.sub(), self.cfg.rank);
        self.ix
            .banks
            .iter()
            .map(|&b| {
                let a = &self.p[b..b + self.cfg.bank_len()];
                match self.cfg.structure {
                    Structure::Hamilton => hamilton_expand(a, rk, s),
                    _ => a.to_vec(),
                }
            })
            .collect()
    }

    fn weight_into(&self, hs: &[Vec<R>], bank: usize, hk: &HklIx, w: &mut [R]) {
        let (h, f, rk, s4) = (
            self.cfg.half(),
            self.cfg.factor,
            self.cfg.rank,
            4 * self.cfg.sub(),
        );
        if self.cfg.structure == Structure::Dense {
            w.copy_from_slice(&self.p[hk.w..hk.w + h * h]);
        } else {
            build_weight(&hs[bank], &self.p[hk.w..hk.w + rk * f * f], rk, s4, f, w);
        }
    }

    fn layer_weights(&self, hs: &[Vec<R>], l: usize) -> LayerW<R> {
        let h = self.cfg.half();
        let li = &self.ix.layers[l];
        let (mut wqkv, mut bqkv) = (Vec::new(), Vec::new());
        if self.cfg.has_attn() {
            wqkv = vec![R::ZERO; 3 * h * h];
            for (i, hk) in [&li.q, &li.k, &li.v].into_iter().enumerate() {
                self.weight_into(hs, li.bank, hk, &mut wqkv[i * h * h..(i + 1) * h * h]);
            }
            bqkv.reserve(3 * h);
            for hk in [&li.q, &li.k, &li.v] {
                bqkv.extend_from_slice(&self.p[hk.bias..hk.bias + h]);
            }
        }
        let one = |hk: &HklIx| {
            let mut w = vec![R::ZERO; h * h];
            self.weight_into(hs, li.bank, hk, &mut w);
            (w, self.p[hk.bias..hk.bias + h].to_vec())
        };
        let (wo, bo) = one(&li.o);
        let (w1, b1) = one(&li.f1);
        let (w2, b2) = one(&li.f2);
        LayerW {
            wqkv,
            bqkv,
            wo,
            bo,
            w1,
            b1,
            w2,
            b2,
        }
    }

    fn shape(&self, ws: &Ws<R>) -> AttnShape {
        AttnShape {
            b: ws.b,
            t: ws.t,
            heads: self.cfg.heads,
            half: self.cfg.half(),
            orig: self.cfg.layout == HeadLayout::Orig,
        }
    }

    /// `fo = out_proj(gate(attn(qkv_proj(LN1(x2)))) [+ scan(LN1(x2))])`, with every intermediate kept in `ws` for the backward.
    fn fwd_f(&self, lw: &LayerW<R>, l: usize, x2: &[R], ws: &mut Ws<R>) {
        let (h, n) = (self.cfg.half(), ws.n);
        let li = &self.ix.layers[l];
        let p = &self.p;
        ln_fwd(
            x2,
            &p[li.n1w..li.n1w + h],
            &p[li.n1b..li.n1b + h],
            &mut ws.a1,
            &mut ws.mu1,
            &mut ws.rs1,
            h,
        );
        if self.cfg.has_attn() {
            gemm(
                n,
                3 * h,
                h,
                View::rm(&ws.a1, h),
                View::rm(&lw.wqkv, h).t(),
                &mut ws.qkv,
                3 * h,
                false,
            );
            add_bias(&mut ws.qkv, &lw.bqkv);
            let shape = self.shape(ws);
            attn_fwd(&shape, &ws.qkv, &mut ws.probs, &mut ws.att);
            gate_fwd(self.cfg.gate, &ws.att, &mut ws.gt, h);
        }
        if let Some(sx) = &li.scan {
            let w = self.scan_w(sx);
            if self.cfg.has_attn() {
                scan_fwd(
                    &ws.a1,
                    &w,
                    ws.b,
                    ws.t,
                    h,
                    self.cfg.scan_quats,
                    &mut ws.sacts,
                    &mut ws.sy,
                );
                for (g, s) in ws.gt.iter_mut().zip(&ws.sy) {
                    *g += *s;
                }
            } else {
                scan_fwd(
                    &ws.a1,
                    &w,
                    ws.b,
                    ws.t,
                    h,
                    self.cfg.scan_quats,
                    &mut ws.sacts,
                    &mut ws.gt,
                );
            }
        }
        if let Some(hx) = &li.hscan {
            let w = self.hscan_w(hx);
            let d = self.hdims(ws);
            hscan_fwd(&ws.a1, &w, d, &mut ws.hacts, &mut ws.gt);
        }
        gemm(
            n,
            h,
            h,
            View::rm(&ws.gt, h),
            View::rm(&lw.wo, h).t(),
            &mut ws.fo,
            h,
            false,
        );
        add_bias(&mut ws.fo, &lw.bo);
    }

    fn hdims(&self, ws: &Ws<R>) -> HDims {
        HDims {
            b: ws.b,
            t: ws.t,
            h: self.cfg.half(),
            ch: self.cfg.scan_quats,
            k: self.cfg.house_k,
            gated: self.cfg.house_gate,
        }
    }

    fn hscan_w(&self, hx: &HScanIx) -> HScanW<'_, R> {
        let (h, nu, ch) = (self.cfg.half(), self.cfg.house_units(), self.cfg.scan_quats);
        let gl = if self.cfg.house_gate { nu } else { 0 };
        let p = &self.p;
        HScanW {
            u_w: &p[hx.u_w..hx.u_w + 4 * nu * h],
            u_b: &p[hx.u_b..hx.u_b + 4 * nu],
            g_w: &p[hx.g_w..hx.g_w + gl * h],
            g_b: &p[hx.g_b..hx.g_b + gl],
            out_w: &p[hx.out_w..hx.out_w + h * 16 * ch],
            out_b: &p[hx.out_b..hx.out_b + h],
        }
    }

    fn scan_w(&self, sx: &ScanIx) -> ScanW<'_, R> {
        let (h, kq) = (self.cfg.half(), self.cfg.scan_quats);
        let p = &self.p;
        ScanW {
            gen_w: &p[sx.gen_w..sx.gen_w + 3 * kq * h],
            gen_b: &p[sx.gen_b..sx.gen_b + 3 * kq],
            out_w: &p[sx.out_w..sx.out_w + h * 10 * kq],
            out_b: &p[sx.out_b..sx.out_b + h],
        }
    }

    /// `go = HKL2(GELU(HKL1(LN2(y1))))`.
    fn fwd_g(&self, lw: &LayerW<R>, l: usize, y1: &[R], ws: &mut Ws<R>) {
        let (h, n) = (self.cfg.half(), ws.n);
        let li = &self.ix.layers[l];
        let p = &self.p;
        ln_fwd(
            y1,
            &p[li.n2w..li.n2w + h],
            &p[li.n2b..li.n2b + h],
            &mut ws.a2,
            &mut ws.mu2,
            &mut ws.rs2,
            h,
        );
        gemm(
            n,
            h,
            h,
            View::rm(&ws.a2, h),
            View::rm(&lw.w1, h).t(),
            &mut ws.hp,
            h,
            false,
        );
        add_bias(&mut ws.hp, &lw.b1);
        gelu_fwd(&ws.hp, &mut ws.ha);
        gemm(
            n,
            h,
            h,
            View::rm(&ws.ha, h),
            View::rm(&lw.w2, h).t(),
            &mut ws.go,
            h,
            false,
        );
        add_bias(&mut ws.go, &lw.b2);
    }

    /// Token + position embedding split into the two streams.
    fn embed(&self, tokens: &[u8], b: usize, t: usize) -> (Vec<R>, Vec<R>) {
        let (d, h) = (self.cfg.dim, self.cfg.half());
        let n = b * t;
        let mut x1 = vec![R::ZERO; n * h];
        let mut x2 = vec![R::ZERO; n * h];
        x1.par_chunks_mut(h)
            .zip(x2.par_chunks_mut(h))
            .enumerate()
            .for_each(|(i, (a, c))| {
                let (tk, pos) = (tokens[i] as usize, i % t);
                let te = &self.p[self.ix.tok + tk * d..self.ix.tok + (tk + 1) * d];
                if self.cfg.pos {
                    let pe = &self.p[self.ix.pos + pos * d..self.ix.pos + (pos + 1) * d];
                    for j in 0..h {
                        a[j] = te[j] + pe[j];
                        c[j] = te[h + j] + pe[h + j];
                    }
                } else {
                    a.copy_from_slice(&te[..h]);
                    c.copy_from_slice(&te[h..]);
                }
            });
        (x1, x2)
    }

    fn logits_from(&self, y1: &[R], y2: &[R], n: usize) -> Vec<R> {
        let (d, h, v) = (self.cfg.dim, self.cfg.half(), self.cfg.vocab);
        let hw = &self.p[self.ix.head_w..self.ix.head_w + v * d];
        let mut lg = vec![R::ZERO; n * v];
        gemm(
            n,
            v,
            h,
            View::rm(y1, h),
            View {
                d: hw,
                rs: d,
                cs: 1,
            }
            .t(),
            &mut lg,
            v,
            false,
        );
        gemm(
            n,
            v,
            h,
            View::rm(y2, h),
            View {
                d: &hw[h..],
                rs: d,
                cs: 1,
            }
            .t(),
            &mut lg,
            v,
            true,
        );
        add_bias(&mut lg, &self.p[self.ix.head_b..self.ix.head_b + v]);
        lg
    }

    /// Forward pass; returns the logits `(b*t, vocab)`.
    pub fn logits(&self, tokens: &[u8], b: usize, t: usize) -> Vec<R> {
        assert!((t <= self.cfg.seq || !self.cfg.pos) && tokens.len() == b * t);
        let hs = self.h_matrices();
        let mut ws = Ws::<R>::new(&self.cfg, b, t);
        let (mut x1, mut x2) = self.embed(tokens, b, t);
        for l in 0..self.cfg.depth {
            let lw = self.layer_weights(&hs, l);
            self.fwd_f(&lw, l, &x2, &mut ws);
            let y1: Vec<R> = x1.iter().zip(&ws.fo).map(|(a, f)| *a + *f).collect();
            self.fwd_g(&lw, l, &y1, &mut ws);
            let y2: Vec<R> = x2.iter().zip(&ws.go).map(|(a, g)| *a + *g).collect();
            x1 = y1;
            x2 = y2;
        }
        self.logits_from(&x1, &x2, b * t)
    }

    /// Cross-entropy and orthogonality terms without gradients.
    pub fn loss(&self, tokens: &[u8], targets: &[u8], b: usize, t: usize) -> Stats {
        let lg = self.logits(tokens, b, t);
        let ce = cross_entropy(&lg, targets, self.cfg.vocab, None) / (b * t) as f64;
        let ortho = self.ortho(None, 0.0);
        Stats {
            ce,
            ortho,
            total: ce + self.cfg.axiom * ortho * 0.01,
        }
    }

    /// Sum of `|| B_r^T B_r - I ||_F` over all HKLs and ranks; optionally adds `scale * d/dB` of it to `grad`.
    fn ortho(&self, mut grad: Option<&mut [R]>, scale: f64) -> f64 {
        if self.cfg.structure == Structure::Dense {
            return 0.0;
        }
        let (f, rk) = (self.cfg.factor, self.cfg.rank);
        let sc = R::from_f64(scale);
        let mut total = 0.0;
        let mut m = vec![R::ZERO; f * f];
        for li in &self.ix.layers {
            for hk in self.cfg.hkls(li) {
                for r in 0..rk {
                    let off = hk.w + r * f * f;
                    let bm = &self.p[off..off + f * f];
                    for i in 0..f {
                        for j in 0..f {
                            let mut acc = if i == j { -R::ONE } else { R::ZERO };
                            for k in 0..f {
                                acc += bm[k * f + i] * bm[k * f + j];
                            }
                            m[i * f + j] = acc;
                        }
                    }
                    let nrm = m.iter().fold(R::ZERO, |a, &x| a + x * x).sqrt();
                    total += nrm.to_f64();
                    if nrm > R::ZERO {
                        if let Some(g) = grad.as_deref_mut() {
                            // d||M||/dB = 2 B M / ||M||
                            let c = sc * R::from_f64(2.0) / nrm;
                            for i in 0..f {
                                for j in 0..f {
                                    let mut acc = R::ZERO;
                                    for k in 0..f {
                                        acc += bm[i * f + k] * m[k * f + j];
                                    }
                                    g[off + i * f + j] += c * acc;
                                }
                            }
                        }
                    }
                }
            }
        }
        total
    }

    /// Loss and gradient of the *mean* loss.  `grad` is overwritten (it must have `n_params()` entries).
    pub fn loss_grad(
        &self,
        tokens: &[u8],
        targets: &[u8],
        b: usize,
        t: usize,
        mem: Memory,
        grad: &mut [R],
        ws: &mut Ws<R>,
    ) -> Stats {
        let cfg = &self.cfg;
        let (d, h, v, n, rk, f) = (cfg.dim, cfg.half(), cfg.vocab, b * t, cfg.rank, cfg.factor);
        let s4 = 4 * cfg.sub();
        assert!(
            (t <= cfg.seq || !cfg.pos)
                && tokens.len() == n
                && targets.len() == n
                && grad.len() == self.ix.n
        );
        assert!(
            ws.b == b && ws.t == t,
            "workspace was built for another batch shape"
        );
        grad.fill(R::ZERO);
        let hs = self.h_matrices();
        let mut dhs: Vec<Vec<R>> = hs.iter().map(|x| vec![R::ZERO; x.len()]).collect();

        // ---- forward
        let (x1_0, x2_0) = self.embed(tokens, b, t);
        let mut stored: Vec<(Vec<R>, Vec<R>)> = Vec::new();
        let (mut x1, mut x2) = (x1_0, x2_0);
        for l in 0..cfg.depth {
            let lw = self.layer_weights(&hs, l);
            if mem == Memory::Store {
                stored.push((x1.clone(), x2.clone()));
            }
            self.fwd_f(&lw, l, &x2, ws);
            let y1: Vec<R> = x1.iter().zip(&ws.fo).map(|(a, f)| *a + *f).collect();
            self.fwd_g(&lw, l, &y1, ws);
            let y2: Vec<R> = x2.iter().zip(&ws.go).map(|(a, g)| *a + *g).collect();
            x1 = y1;
            x2 = y2;
        }
        let lg = self.logits_from(&x1, &x2, n);
        let mut dl = vec![R::ZERO; n * v];
        let ce = cross_entropy(&lg, targets, v, Some(&mut dl)) / n as f64;
        drop(lg);
        // ---- head
        {
            let hw = &self.p[self.ix.head_w..self.ix.head_w + v * d];
            let ghw = &mut grad[self.ix.head_w..self.ix.head_w + v * d];
            gemm(
                v,
                h,
                n,
                View::rm(&dl, v).t(),
                View::rm(&x1, h),
                ghw,
                d,
                false,
            );
            gemm(
                v,
                h,
                n,
                View::rm(&dl, v).t(),
                View::rm(&x2, h),
                &mut ghw[h..],
                d,
                false,
            );
            col_sum_acc(&dl, v, &mut grad[self.ix.head_b..self.ix.head_b + v]);
            let mut gy1 = vec![R::ZERO; n * h];
            let mut gy2 = vec![R::ZERO; n * h];
            gemm(
                n,
                h,
                v,
                View::rm(&dl, v),
                View {
                    d: hw,
                    rs: d,
                    cs: 1,
                },
                &mut gy1,
                h,
                false,
            );
            gemm(
                n,
                h,
                v,
                View::rm(&dl, v),
                View {
                    d: &hw[h..],
                    rs: d,
                    cs: 1,
                },
                &mut gy2,
                h,
                false,
            );
            drop(dl);

            // ---- layers, last to first
            let (mut y1, mut y2) = (x1, x2);
            for l in (0..cfg.depth).rev() {
                let lw = self.layer_weights(&hs, l);
                let (x1l, x2l);
                if mem == Memory::Store {
                    let (a, c) = stored.pop().expect("stored input");
                    x1l = a;
                    x2l = c;
                    self.fwd_f(&lw, l, &x2l, ws);
                    for i in 0..n * h {
                        ws.y1[i] = x1l[i] + ws.fo[i];
                    }
                    let y1c = ws.y1.clone();
                    self.fwd_g(&lw, l, &y1c, ws);
                } else {
                    self.fwd_g(&lw, l, &y1, ws);
                    let x2r: Vec<R> = y2.iter().zip(&ws.go).map(|(a, g)| *a - *g).collect();
                    self.fwd_f(&lw, l, &x2r, ws);
                    x1l = y1.iter().zip(&ws.fo).map(|(a, f)| *a - *f).collect();
                    x2l = x2r;
                    ws.y1.copy_from_slice(&y1);
                }
                self.bwd_block(&lw, l, &x2l, &gy1, &gy2, ws, grad, &hs, &mut dhs);
                // gx1 = t3, gx2 = gy2 + dx2ln (already formed in ws.t2)
                gy1.copy_from_slice(&ws.t3);
                gy2.copy_from_slice(&ws.t2);
                y1 = x1l;
                y2 = x2l;
            }
            // ---- embedding
            let (gt_, gp_) = (self.ix.tok, self.ix.pos);
            for i in 0..n {
                let (tk, pos) = (tokens[i] as usize, i % t);
                for j in 0..h {
                    grad[gt_ + tk * d + j] += gy1[i * h + j];
                    grad[gt_ + tk * d + h + j] += gy2[i * h + j];
                    if cfg.pos {
                        grad[gp_ + pos * d + j] += gy1[i * h + j];
                        grad[gp_ + pos * d + h + j] += gy2[i * h + j];
                    }
                }
            }
        }
        // ---- bank gradients and the orthogonality term
        if cfg.structure != Structure::Dense {
            for (bi, &boff) in self.ix.banks.iter().enumerate() {
                let g = &mut grad[boff..boff + cfg.bank_len()];
                match cfg.structure {
                    Structure::Hamilton => hamilton_adjoint(&dhs[bi], rk, cfg.sub(), g),
                    _ => {
                        for (a, b2) in g.iter_mut().zip(&dhs[bi]) {
                            *a += *b2;
                        }
                    }
                }
            }
        }
        let _ = (s4, f);
        let ortho = self.ortho(Some(grad), cfg.axiom * 0.01);
        Stats {
            ce,
            ortho,
            total: ce + cfg.axiom * ortho * 0.01,
        }
    }

    /// Backward of one block after `fwd_f`/`fwd_g` filled `ws`.  Leaves `gx1` in `ws.t3` and `gx2` in `ws.t2`.
    #[allow(clippy::too_many_arguments)]
    fn bwd_block(
        &self,
        lw: &LayerW<R>,
        l: usize,
        x2: &[R],
        gy1: &[R],
        gy2: &[R],
        ws: &mut Ws<R>,
        grad: &mut [R],
        hs: &[Vec<R>],
        dhs: &mut [Vec<R>],
    ) {
        let (h, n) = (self.cfg.half(), ws.n);
        let li = &self.ix.layers[l];
        let p = &self.p;
        let shape = self.shape(ws);
        let (rk, f, s4) = (self.cfg.rank, self.cfg.factor, 4 * self.cfg.sub());
        let dense = self.cfg.structure == Structure::Dense;
        // G path: y2 = x2 + W2 GELU(W1 LN2(y1))
        gemm(
            h,
            h,
            n,
            View::rm(gy2, h).t(),
            View::rm(&ws.ha, h),
            &mut ws.dw2,
            h,
            false,
        );
        col_sum_acc(gy2, h, &mut grad[li.f2.bias..li.f2.bias + h]);
        gemm(
            n,
            h,
            h,
            View::rm(gy2, h),
            View::rm(&lw.w2, h),
            &mut ws.t1,
            h,
            false,
        );
        gelu_bwd(&ws.hp, &ws.t1, &mut ws.t2);
        gemm(
            h,
            h,
            n,
            View::rm(&ws.t2, h).t(),
            View::rm(&ws.a2, h),
            &mut ws.dw1,
            h,
            false,
        );
        col_sum_acc(&ws.t2, h, &mut grad[li.f1.bias..li.f1.bias + h]);
        gemm(
            n,
            h,
            h,
            View::rm(&ws.t2, h),
            View::rm(&lw.w1, h),
            &mut ws.t1,
            h,
            false,
        );
        {
            let (a, b2) = grad.split_at_mut(li.n2b);
            ln_bwd(
                &ws.y1,
                &p[li.n2w..li.n2w + h],
                &ws.mu2,
                &ws.rs2,
                &ws.t1,
                &mut ws.t3,
                &mut a[li.n2w..li.n2w + h],
                &mut b2[..h],
                h,
            );
        }
        for i in 0..n * h {
            ws.t3[i] += gy1[i];
        }
        // F path: y1 = x1 + Wo (gate(attn(Wqkv LN1(x2))) + scan(LN1(x2)))
        gemm(
            h,
            h,
            n,
            View::rm(&ws.t3, h).t(),
            View::rm(&ws.gt, h),
            &mut ws.dwo,
            h,
            false,
        );
        col_sum_acc(&ws.t3, h, &mut grad[li.o.bias..li.o.bias + h]);
        gemm(
            n,
            h,
            h,
            View::rm(&ws.t3, h),
            View::rm(&lw.wo, h),
            &mut ws.t1,
            h,
            false,
        );
        let has_attn = self.cfg.has_attn();
        if let Some(sx) = &li.scan {
            let kq = self.cfg.scan_quats;
            let sw = self.scan_w(sx);
            let (gw, rest) = grad[sx.gen_w..sx.out_b + h].split_at_mut(3 * kq * h);
            let (gb, rest) = rest.split_at_mut(3 * kq);
            let (ow, ob) = rest.split_at_mut(h * 10 * kq);
            let sg = ScanG {
                gen_w: gw,
                gen_b: gb,
                out_w: ow,
                out_b: ob,
            };
            scan_bwd(
                &ws.t1,
                &ws.a1,
                &sw,
                &ws.sacts,
                ws.b,
                ws.t,
                h,
                kq,
                sg,
                &mut ws.sdx,
            );
        }
        if let Some(hx) = &li.hscan {
            let (nu, kq) = (self.cfg.house_units(), self.cfg.scan_quats);
            let gl = if self.cfg.house_gate { nu } else { 0 };
            let sw = self.hscan_w(hx);
            let d = self.hdims(ws);
            let (uw, rest) = grad[hx.u_w..hx.out_b + h].split_at_mut(4 * nu * h);
            let (ub, rest) = rest.split_at_mut(4 * nu);
            let (gw, rest) = rest.split_at_mut(gl * h);
            let (gb, rest) = rest.split_at_mut(gl);
            let (ow, ob) = rest.split_at_mut(h * 16 * kq);
            let sg = HScanG {
                u_w: uw,
                u_b: ub,
                g_w: gw,
                g_b: gb,
                out_w: ow,
                out_b: ob,
            };
            hscan_bwd(&ws.t1, &ws.a1, &sw, &ws.hacts, d, sg, &mut ws.sdx);
        }
        if has_attn {
            gate_bwd(self.cfg.gate, &ws.att, &ws.t1, &mut ws.t2, h);
            attn_bwd(&shape, &ws.qkv, &ws.probs, &ws.t2, &mut ws.dqkv);
            gemm(
                3 * h,
                h,
                n,
                View::rm(&ws.dqkv, 3 * h).t(),
                View::rm(&ws.a1, h),
                &mut ws.dwqkv,
                h,
                false,
            );
            for (i, hk) in [&li.q, &li.k, &li.v].into_iter().enumerate() {
                let tmp = &mut grad[hk.bias..hk.bias + h];
                col_sum_slice(&ws.dqkv, 3 * h, i * h, h, tmp);
            }
            gemm(
                n,
                h,
                3 * h,
                View::rm(&ws.dqkv, 3 * h),
                View::rm(&lw.wqkv, h),
                &mut ws.t1,
                h,
                false,
            );
            if li.scan.is_some() {
                for (a, s) in ws.t1.iter_mut().zip(&ws.sdx) {
                    *a += *s;
                }
            }
        } else {
            std::mem::swap(&mut ws.t1, &mut ws.sdx);
        }
        {
            let (a, b2) = grad.split_at_mut(li.n1b);
            ln_bwd(
                x2,
                &p[li.n1w..li.n1w + h],
                &ws.mu1,
                &ws.rs1,
                &ws.t1,
                &mut ws.t2,
                &mut a[li.n1w..li.n1w + h],
                &mut b2[..h],
                h,
            );
        }
        for i in 0..n * h {
            ws.t2[i] += gy2[i];
        }
        // gradient of the materialised weights -> factors
        let mut items: Vec<(&HklIx, &[R])> = Vec::with_capacity(6);
        if has_attn {
            items.extend([
                (&li.q, &ws.dwqkv[..h * h]),
                (&li.k, &ws.dwqkv[h * h..2 * h * h]),
                (&li.v, &ws.dwqkv[2 * h * h..]),
            ]);
        }
        items.extend([
            (&li.o, &ws.dwo[..]),
            (&li.f1, &ws.dw1[..]),
            (&li.f2, &ws.dw2[..]),
        ]);
        for (hk, dw) in items {
            if dense {
                for (g, d) in grad[hk.w..hk.w + h * h].iter_mut().zip(dw) {
                    *g += *d;
                }
            } else {
                let db = &mut grad[hk.w..hk.w + rk * f * f];
                project_weight_grad(
                    dw,
                    &hs[li.bank],
                    &p[hk.w..hk.w + rk * f * f],
                    rk,
                    s4,
                    f,
                    &mut dhs[li.bank],
                    db,
                );
            }
        }
    }
}
