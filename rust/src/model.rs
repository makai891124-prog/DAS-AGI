//! `HwSeq`: the R+- -> H (or -> O) sequence model of `hyperworld/models.py::HyperWorldSeq` and
//! `hyperworld/octonion.py::OctoWorldSeq`, forward and backward, in one const-generic implementation.
//!
//! Model (per sample, tokens `v_0 .. v_{L-1}`, one-hot input):
//!
//! ```text
//! sig_t = sign(sign_w[:, v_t] + sign_b)          (+-1, straight-through gradient 1 - tanh^2)
//! s_t   = s_{t-1} * sig_t                          (parity of the sign channel, s_{-1} = 1)
//! g_t   = quat_b + quat_w[:, v_t*(1+ks)] + sum_j s_{t-1,j} quat_w[:, v_t*(1+ks)+1+j]
//! a_t   = exp(g_t)                                 (unit quaternion / octonion)
//! h_t   = a_t (h_{t-1}),  h_{-1} = 1               (right-nested: the exact octonion recurrence)
//! f_t   = quad(h_t) (x) [1, s_t]                   (sign-blind quadratic features, then the sign mask)
//! logit_t = head_w f_t + head_b ;  loss = CE(logit_{L-1}, label)
//! ```
//!
//! The parameter vector uses the layout of the torch module (`sign_gen.weight`, `sign_gen.bias`, `quat_gen.weight`,
//! `quat_gen.bias`, `head.weight`, `head.bias`, each row-major) so a flattened `state_dict` is a valid `p`.
//!
//! Because the input is one-hot the first linear layer is a column lookup, and because only position `L-1` enters the
//! loss the head runs once per sample.  [`Mode::Dense`] instead evaluates features and logits at every padded position
//! exactly like the torch graph does (and runs the corresponding head/feature backward with zero upstream
//! gradients), which isolates the algorithmic saving of the fused form from the language/runtime effect.

use crate::hc;
use crate::real::Real;
use crate::rng::Rng;
use crate::word::Batch;
use rayon::prelude::*;

const MAXQ: usize = 36;
const MAXG: usize = 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Fused: stop at the last token, one head evaluation per sample.
    Last,
    /// Torch dataflow: pad to `lmax`, features and logits at every position.
    Dense,
}

#[derive(Clone, Debug)]
pub struct Cfg {
    /// Input (vocabulary) size, i.e. `d_in`.
    pub v: usize,
    /// Number of classes.
    pub c: usize,
    /// Sign channels (0 = pure H, 1 = R+- under H).
    pub ks: usize,
    /// Hypercomplex channels.
    pub kq: usize,
    pub init_scale: f64,
}

#[derive(Clone, Copy, Debug)]
struct Layout {
    sw: usize,
    sb: usize,
    qw: usize,
    qb: usize,
    hw: usize,
    hb: usize,
    n: usize,
    /// `v * (1 + ks)`
    vin: usize,
    /// `1 + ks`
    w: usize,
    quad: usize,
    fdim: usize,
}

impl Layout {
    fn new(cfg: &Cfg, d: usize) -> Self {
        let w = 1 + cfg.ks;
        let vin = cfg.v * w;
        let quad = d * (d + 1) / 2;
        let fdim = cfg.kq * quad * w;
        let sw = 0;
        let sb = sw + cfg.ks * cfg.v;
        let qw = sb + cfg.ks;
        let qb = qw + cfg.kq * (d - 1) * vin;
        let hw = qb + cfg.kq * (d - 1);
        let hb = hw + cfg.c * fdim;
        Layout {
            sw,
            sb,
            qw,
            qb,
            hw,
            hb,
            n: hb + cfg.c,
            vin,
            w,
            quad,
            fdim,
        }
    }
}

#[derive(Clone)]
pub struct HwSeq<R: Real, const D: usize> {
    pub cfg: Cfg,
    pub p: Vec<R>,
    lay: Layout,
}

pub type HwQuat<R> = HwSeq<R, 4>;
pub type HwOcto<R> = HwSeq<R, 8>;

/// Gradient and statistics of one batch.
pub struct Step<R> {
    /// Sum of the per-sample losses (divide by the batch size for the mean).
    pub loss_sum: f64,
    pub correct: usize,
    /// Gradient of the *mean* loss.
    pub grad: Vec<R>,
}

struct Scratch<R: Real, const D: usize> {
    pre: Vec<R>,
    sig: Vec<R>,
    s: Vec<R>,
    g: Vec<R>,
    a: Vec<[R; D]>,
    h: Vec<[R; D]>,
    f: Vec<R>,
    logits: Vec<R>,
    prob: Vec<R>,
    dlog: Vec<R>,
    df: Vec<R>,
    ds: Vec<R>,
    dh: Vec<[R; D]>,
}

impl<R: Real, const D: usize> HwSeq<R, D> {
    pub fn new(cfg: Cfg, seed: u64) -> Self {
        assert!(
            D == 4 || D == 8,
            "HwSeq is defined for quaternions and octonions"
        );
        let lay = Layout::new(&cfg, D);
        let mut p = vec![R::ZERO; lay.n];
        let mut rng = Rng::new(seed);
        for x in &mut p[lay.sw..lay.sb] {
            *x = R::from_f64(1.5 * rng.normal());
        }
        for x in &mut p[lay.qw..lay.qb] {
            *x = R::from_f64(cfg.init_scale * rng.normal());
        }
        let bound = 1.0 / (lay.fdim as f64).sqrt();
        for x in &mut p[lay.hw..lay.n] {
            *x = R::from_f64((2.0 * rng.f64() - 1.0) * bound);
        }
        HwSeq { cfg, p, lay }
    }

    pub fn from_params(cfg: Cfg, p: Vec<R>) -> Self {
        let lay = Layout::new(&cfg, D);
        assert_eq!(p.len(), lay.n, "parameter vector has the wrong length");
        HwSeq { cfg, p, lay }
    }

    pub fn n_params(&self) -> usize {
        self.lay.n
    }

    pub fn feat_dim(&self) -> usize {
        self.lay.fdim
    }

    fn scratch(&self, t: usize, dense: bool) -> Scratch<R, D> {
        let (ks, kq, c, fd) = (self.cfg.ks, self.cfg.kq, self.cfg.c, self.lay.fdim);
        let rows = if dense { t } else { 1 };
        let z = [R::ZERO; D];
        Scratch {
            pre: vec![R::ZERO; t * ks],
            sig: vec![R::ONE; t * ks],
            s: vec![R::ONE; t * ks],
            g: vec![R::ZERO; t * kq * (D - 1)],
            a: vec![z; t * kq],
            h: vec![z; t * kq],
            f: vec![R::ZERO; rows * fd],
            logits: vec![R::ZERO; rows * c],
            prob: vec![R::ZERO; c],
            dlog: vec![R::ZERO; c],
            df: vec![R::ZERO; fd],
            ds: vec![R::ZERO; t * ks],
            dh: vec![z; kq],
        }
    }

    /// States of one sample.  Steps `t >= len` (padding) are identities; they are only run in dense mode.
    fn forward(&self, tok: &[u8], len: usize, t_pad: usize, dense: bool, sc: &mut Scratch<R, D>) {
        let (ks, kq) = (self.cfg.ks, self.cfg.kq);
        let (w, vin) = (self.lay.w, self.lay.vin);
        let dg = D - 1;
        let p = &self.p;
        let n = if dense { t_pad } else { len };
        for t in 0..n {
            if t < len {
                let v = tok[t] as usize;
                for j in 0..ks {
                    let pre = p[self.lay.sw + j * self.cfg.v + v] + p[self.lay.sb + j];
                    sc.pre[t * ks + j] = pre;
                    let sg = if pre >= R::ZERO { R::ONE } else { -R::ONE };
                    sc.sig[t * ks + j] = sg;
                    let prev = if t == 0 {
                        R::ONE
                    } else {
                        sc.s[(t - 1) * ks + j]
                    };
                    sc.s[t * ks + j] = prev * sg;
                }
                for c in 0..kq {
                    let gi = (t * kq + c) * dg;
                    for d in 0..dg {
                        let row = c * dg + d;
                        let base = self.lay.qw + row * vin + v * w;
                        let mut val = p[self.lay.qb + row] + p[base];
                        for j in 0..ks {
                            let sp = if t == 0 {
                                R::ONE
                            } else {
                                sc.s[(t - 1) * ks + j]
                            };
                            val += sp * p[base + 1 + j];
                        }
                        sc.g[gi + d] = val;
                    }
                    let a = hc::exp_pure::<R, D>(&sc.g[gi..gi + dg]);
                    let hp = if t == 0 {
                        hc::identity::<R, D>()
                    } else {
                        sc.h[(t - 1) * kq + c]
                    };
                    sc.a[t * kq + c] = a;
                    sc.h[t * kq + c] = hc::mul(&a, &hp);
                }
            } else {
                for j in 0..ks {
                    sc.pre[t * ks + j] = R::ZERO;
                    sc.sig[t * ks + j] = R::ONE;
                    sc.s[t * ks + j] = sc.s[(t - 1) * ks + j];
                }
                for c in 0..kq {
                    sc.a[t * kq + c] = hc::identity::<R, D>();
                    sc.h[t * kq + c] = sc.h[(t - 1) * kq + c];
                }
            }
        }
        if dense {
            for t in 0..n {
                self.features(sc, t, t);
                self.logits_at(sc, t);
            }
        } else {
            self.features(sc, len - 1, 0);
            self.logits_at(sc, 0);
        }
    }

    fn features(&self, sc: &mut Scratch<R, D>, t: usize, row: usize) {
        let (ks, kq) = (self.cfg.ks, self.cfg.kq);
        let (w, qn, fd) = (self.lay.w, self.lay.quad, self.lay.fdim);
        let mut quad = [R::ZERO; MAXQ];
        for c in 0..kq {
            hc::quad::<R, D>(&sc.h[t * kq + c], &mut quad[..qn]);
            for q in 0..qn {
                let base = row * fd + (c * qn + q) * w;
                sc.f[base] = quad[q];
                for j in 0..ks {
                    sc.f[base + 1 + j] = quad[q] * sc.s[t * ks + j];
                }
            }
        }
    }

    fn logits_at(&self, sc: &mut Scratch<R, D>, row: usize) {
        let (c, fd) = (self.cfg.c, self.lay.fdim);
        let f = &sc.f[row * fd..(row + 1) * fd];
        for k in 0..c {
            let wr = &self.p[self.lay.hw + k * fd..self.lay.hw + (k + 1) * fd];
            let mut acc = self.p[self.lay.hb + k];
            for i in 0..fd {
                acc += wr[i] * f[i];
            }
            sc.logits[row * c + k] = acc;
        }
    }

    /// Loss and gradient accumulation of one sample.  `scale` multiplies the upstream gradient (`1 / batch`).
    #[allow(clippy::too_many_arguments)]
    fn backward(
        &self,
        tok: &[u8],
        len: usize,
        t_pad: usize,
        label: usize,
        scale: R,
        dense: bool,
        sc: &mut Scratch<R, D>,
        grad: &mut [R],
    ) -> (f64, bool) {
        let (ks, kq, nc) = (self.cfg.ks, self.cfg.kq, self.cfg.c);
        let (w, vin, qn, fd) = (self.lay.w, self.lay.vin, self.lay.quad, self.lay.fdim);
        let dg = D - 1;
        let p = &self.p;
        let n = if dense { t_pad } else { len };
        let last = len - 1;
        self.forward(tok, len, t_pad, dense, sc);

        let lrow = if dense { last } else { 0 };
        let lg = &sc.logits[lrow * nc..(lrow + 1) * nc];
        let mut mx = lg[0];
        let mut arg = 0;
        for k in 1..nc {
            if lg[k] > mx {
                mx = lg[k];
                arg = k;
            }
        }
        let mut z = R::ZERO;
        for k in 0..nc {
            let e = (lg[k] - mx).exp();
            sc.prob[k] = e;
            z += e;
        }
        let loss = (mx + z.ln() - lg[label]).to_f64();
        for k in 0..nc {
            sc.prob[k] = sc.prob[k] / z;
        }

        sc.ds[..n * ks].fill(R::ZERO);
        sc.dh.fill([R::ZERO; D]);

        for t in (0..n).rev() {
            if dense || t == last {
                let row = if dense { t } else { 0 };
                if t == last {
                    for k in 0..nc {
                        let onehot = if k == label { R::ONE } else { R::ZERO };
                        sc.dlog[k] = (sc.prob[k] - onehot) * scale;
                    }
                } else {
                    sc.dlog.fill(R::ZERO);
                }
                sc.df.fill(R::ZERO);
                {
                    let f = &sc.f[row * fd..(row + 1) * fd];
                    for k in 0..nc {
                        let dl = sc.dlog[k];
                        grad[self.lay.hb + k] += dl;
                        let gw = &mut grad[self.lay.hw + k * fd..self.lay.hw + (k + 1) * fd];
                        let wr = &p[self.lay.hw + k * fd..self.lay.hw + (k + 1) * fd];
                        for i in 0..fd {
                            gw[i] += dl * f[i];
                            sc.df[i] += wr[i] * dl;
                        }
                    }
                }
                for c in 0..kq {
                    let mut dq = [R::ZERO; MAXQ];
                    for q in 0..qn {
                        let base = (c * qn + q) * w;
                        let mut acc = sc.df[base];
                        let quad_q = sc.f[row * fd + base];
                        for j in 0..ks {
                            acc += sc.df[base + 1 + j] * sc.s[t * ks + j];
                            sc.ds[t * ks + j] += sc.df[base + 1 + j] * quad_q;
                        }
                        dq[q] = acc;
                    }
                    let gh = hc::quad_bwd::<R, D>(&sc.h[t * kq + c], &dq[..qn]);
                    for d in 0..D {
                        sc.dh[c][d] += gh[d];
                    }
                }
            }
            if t < len {
                let v = tok[t] as usize;
                for c in 0..kq {
                    let hp = if t == 0 {
                        hc::identity::<R, D>()
                    } else {
                        sc.h[(t - 1) * kq + c]
                    };
                    let (da, dhp) = hc::mul_bwd(&sc.a[t * kq + c], &hp, &sc.dh[c]);
                    sc.dh[c] = dhp;
                    let gi = (t * kq + c) * dg;
                    let mut dgv = [R::ZERO; MAXG];
                    hc::exp_pure_bwd::<R, D>(&sc.g[gi..gi + dg], &da, &mut dgv[..dg]);
                    for d in 0..dg {
                        let row = c * dg + d;
                        let base = self.lay.qw + row * vin + v * w;
                        let x = dgv[d];
                        grad[self.lay.qb + row] += x;
                        grad[base] += x;
                        for j in 0..ks {
                            let sp = if t == 0 {
                                R::ONE
                            } else {
                                sc.s[(t - 1) * ks + j]
                            };
                            grad[base + 1 + j] += sp * x;
                            if t >= 1 {
                                sc.ds[(t - 1) * ks + j] += x * p[base + 1 + j];
                            }
                        }
                    }
                }
            }
        }

        if ks > 0 {
            // padding keeps s constant, so its gradient belongs to the last real step
            for t in len..n {
                for j in 0..ks {
                    let x = sc.ds[t * ks + j];
                    sc.ds[last * ks + j] += x;
                }
            }
            for j in 0..ks {
                let mut acc = R::ZERO;
                for i in (0..len).rev() {
                    acc += sc.s[i * ks + j] * sc.ds[i * ks + j];
                    let th = sc.pre[i * ks + j].tanh();
                    let dpre = sc.sig[i * ks + j] * acc * (R::ONE - th * th);
                    grad[self.lay.sw + j * self.cfg.v + tok[i] as usize] += dpre;
                    grad[self.lay.sb + j] += dpre;
                }
            }
        }
        (loss, arg == label)
    }

    fn chunks(&self, bs: usize) -> (usize, usize) {
        let nchunk = rayon::current_num_threads().min(bs).max(1);
        (nchunk, bs.div_ceil(nchunk))
    }

    /// Mean cross-entropy at the last token of every sample and its gradient.
    pub fn loss_grad(&self, b: &Batch, mode: Mode) -> Step<R> {
        let bs = b.len.len();
        let dense = mode == Mode::Dense;
        let scale = R::from_f64(1.0 / bs as f64);
        let (nchunk, per) = self.chunks(bs);
        let parts: Vec<Step<R>> = (0..nchunk)
            .into_par_iter()
            .map(|ci| {
                let (lo, hi) = ((ci * per).min(bs), ((ci + 1) * per).min(bs));
                let mut grad = vec![R::ZERO; self.lay.n];
                let mut sc = self.scratch(b.lmax, dense);
                let (mut loss_sum, mut correct) = (0.0, 0);
                for i in lo..hi {
                    let tok = &b.tok[i * b.lmax..(i + 1) * b.lmax];
                    let (l, ok) = self.backward(
                        tok, b.len[i], b.lmax, b.label[i], scale, dense, &mut sc, &mut grad,
                    );
                    loss_sum += l;
                    correct += ok as usize;
                }
                Step {
                    loss_sum,
                    correct,
                    grad,
                }
            })
            .collect();
        let mut it = parts.into_iter();
        let mut acc = it.next().expect("empty batch");
        for part in it {
            acc.loss_sum += part.loss_sum;
            acc.correct += part.correct;
            for (a, x) in acc.grad.iter_mut().zip(part.grad) {
                *a += x;
            }
        }
        acc
    }

    /// Predicted class at the last token of every sample.
    pub fn predict(&self, b: &Batch, mode: Mode) -> Vec<usize> {
        let bs = b.len.len();
        let dense = mode == Mode::Dense;
        let nc = self.cfg.c;
        let (nchunk, per) = self.chunks(bs);
        let parts: Vec<Vec<usize>> = (0..nchunk)
            .into_par_iter()
            .map(|ci| {
                let (lo, hi) = ((ci * per).min(bs), ((ci + 1) * per).min(bs));
                let mut sc = self.scratch(b.lmax, dense);
                (lo..hi)
                    .map(|i| {
                        let tok = &b.tok[i * b.lmax..(i + 1) * b.lmax];
                        self.forward(tok, b.len[i], b.lmax, dense, &mut sc);
                        let row = if dense { b.len[i] - 1 } else { 0 };
                        let lg = &sc.logits[row * nc..(row + 1) * nc];
                        let mut arg = 0;
                        for k in 1..nc {
                            if lg[k] > lg[arg] {
                                arg = k;
                            }
                        }
                        arg
                    })
                    .collect()
            })
            .collect();
        parts.into_iter().flatten().collect()
    }

    pub fn accuracy(&self, b: &Batch) -> f64 {
        let pred = self.predict(b, Mode::Last);
        pred.iter().zip(&b.label).filter(|(p, l)| p == l).count() as f64 / b.label.len() as f64
    }

    /// Logits at the last token of one sample (for parity checks against torch).
    pub fn logits(&self, tok: &[u8], len: usize) -> Vec<R> {
        let mut sc = self.scratch(tok.len(), false);
        self.forward(tok, len, tok.len(), false, &mut sc);
        sc.logits
    }
}
