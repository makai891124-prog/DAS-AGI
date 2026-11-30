//! Optimiser, schedule and the A5/S5 training protocol of `run_hyperworld_group.py`.
//!
//! AdamW (torch semantics: decoupled decay, bias-corrected moments, `eps` outside the square root), global gradient
//! norm clipping, linear warm-up + cosine decay, curriculum 3..5 -> 3..40 over 30 %..70 % of the steps, validation on
//! lengths 40..256 every 250 steps, restart when the validation accuracy is below 0.9 halfway, final test on 256..1000.

use crate::model::{Cfg, HwSeq, Mode};
use crate::real::Real;
use crate::rng::Rng;
use crate::word::{Batch, parse_task};
use serde::Serialize;
use std::time::Instant;

pub struct AdamW<R: Real> {
    m: Vec<R>,
    v: Vec<R>,
    t: i32,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
}

impl<R: Real> AdamW<R> {
    pub fn new(n: usize) -> Self {
        AdamW {
            m: vec![R::ZERO; n],
            v: vec![R::ZERO; n],
            t: 0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
        }
    }

    pub fn step(&mut self, p: &mut [R], g: &[R], lr: f64) {
        self.t += 1;
        let (b1, b2) = (R::from_f64(self.beta1), R::from_f64(self.beta2));
        let (ob1, ob2) = (R::ONE - b1, R::ONE - b2);
        let bc1 = 1.0 - self.beta1.powi(self.t);
        let bc2_sqrt = (1.0 - self.beta2.powi(self.t)).sqrt();
        let step = R::from_f64(lr / bc1);
        let inv_bc2 = R::from_f64(1.0 / bc2_sqrt);
        let eps = R::from_f64(self.eps);
        let decay = R::from_f64(1.0 - lr * self.weight_decay);
        for i in 0..p.len() {
            self.m[i] = b1 * self.m[i] + ob1 * g[i];
            self.v[i] = b2 * self.v[i] + ob2 * g[i] * g[i];
            let denom = self.v[i].sqrt() * inv_bc2 + eps;
            p[i] = p[i] * decay - step * self.m[i] / denom;
        }
    }
}

/// Scales `g` so that its global L2 norm is at most `max_norm` (torch `clip_grad_norm_`); returns the original norm.
pub fn clip_grad_norm<R: Real>(g: &mut [R], max_norm: f64) -> f64 {
    let mut s = 0.0f64;
    for x in g.iter() {
        let v = x.to_f64();
        s += v * v;
    }
    let norm = s.sqrt();
    let coef = (max_norm / (norm + 1e-6)).min(1.0);
    if coef < 1.0 {
        let c = R::from_f64(coef);
        for x in g.iter_mut() {
            *x *= c;
        }
    }
    norm
}

/// `LambdaLR` factor used by the Python protocol (warm-up `warm` steps, then cosine to zero).
pub fn lr_factor(step: usize, steps: usize) -> f64 {
    let warm = (steps / 10).max(1);
    if step < warm {
        (step + 1) as f64 / warm as f64
    } else {
        0.5 * (1.0
            + (std::f64::consts::PI * (step - warm) as f64 / (steps - warm).max(1) as f64).cos())
    }
}

/// One full training step (forward, backward, clip, AdamW).  Returns the mean loss.
pub fn train_step<R: Real, const D: usize>(
    model: &mut HwSeq<R, D>,
    opt: &mut AdamW<R>,
    b: &Batch,
    mode: Mode,
    lr: f64,
    clip: f64,
) -> f64 {
    let mut st = model.loss_grad(b, mode);
    clip_grad_norm(&mut st.grad, clip);
    opt.step(&mut model.p, &st.grad, lr);
    st.loss_sum / b.len.len() as f64
}

#[derive(Clone, Debug)]
pub struct GroupRun {
    pub task: String,
    /// Sign channels: 0 = H, 1 = R+H.
    pub ks: usize,
    pub kq: usize,
    pub seed: u64,
    pub steps: usize,
    pub batch: usize,
    pub lr: f64,
    pub max_attempts: usize,
    pub mode: Mode,
    /// Explicit generator element indices (same element order as `hyperworld/tasks.py`) instead of the crate's own draw.
    pub gens: Option<Vec<usize>>,
}

impl GroupRun {
    pub fn new(task: &str, ks: usize, seed: u64) -> Self {
        GroupRun {
            task: task.to_string(),
            ks,
            kq: 1,
            seed,
            steps: 4000,
            batch: 256,
            lr: 1e-2,
            max_attempts: 9,
            mode: Mode::Last,
            gens: None,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct RunResult {
    pub task: String,
    pub model: String,
    pub dim: usize,
    pub seed: u64,
    pub val_40_256: f64,
    pub test_256_1000: f64,
    pub attempts: usize,
    pub params: usize,
    pub lr: f64,
    pub steps_per_attempt: usize,
    pub steps_run: usize,
    pub train_tokens: u64,
    pub seconds: f64,
    pub train_seconds: f64,
    pub threads: usize,
}

pub fn model_name(ks: usize, dim: usize) -> String {
    let base = if dim == 8 { "O" } else { "H" };
    if ks > 0 {
        format!("R+{base}")
    } else {
        base.to_string()
    }
}

/// Runs the full protocol for one task/seed.  `R` is the training precision, `D` the algebra (4 or 8).
pub fn run_group<R: Real, const D: usize>(cfg: &GroupRun) -> RunResult {
    let mut wp = parse_task(&cfg.task);
    if let Some(g) = &cfg.gens {
        assert!(
            g.len() == wp.gens.len() && g.iter().all(|&i| i < wp.n()),
            "--gens needs {} element indices below {}",
            wp.gens.len(),
            wp.n()
        );
        wp.gens = g.clone();
    }
    let (v, c) = (wp.vocab(), wp.n());
    let val = wp.sample(512, 40, 256, &mut Rng::new(10_000 + cfg.seed));
    let test = wp.sample(512, 256, 1000, &mut Rng::new(20_000 + cfg.seed));
    let mcfg = Cfg {
        v,
        c,
        ks: cfg.ks,
        kq: cfg.kq,
        init_scale: 1.0,
    };

    let t0 = Instant::now();
    let mut train_secs = 0.0;
    let (mut steps_run, mut tokens) = (0usize, 0u64);
    let mut best_overall: (f64, Option<Vec<R>>) = (-1.0, None);
    let mut attempts = 0;
    for attempt in 0..cfg.max_attempts {
        attempts += 1;
        let aseed = cfg.seed * 100 + attempt as u64;
        let mut rng = Rng::new(aseed);
        let mut model = HwSeq::<R, D>::new(mcfg.clone(), aseed + 7_777);
        let mut opt = AdamW::<R>::new(model.n_params());
        let mut best: (f64, Vec<R>) = (-1.0, model.p.clone());
        for step in 0..cfg.steps {
            let frac = step as f64 / cfg.steps as f64;
            let lmax = if frac < 0.3 {
                5
            } else {
                (5.0 + 35.0 * ((frac - 0.3) / 0.4).min(1.0)) as usize
            };
            let batch = wp.sample(cfg.batch, 3, lmax, &mut rng);
            let ts = Instant::now();
            train_step(
                &mut model,
                &mut opt,
                &batch,
                cfg.mode,
                cfg.lr * lr_factor(step, cfg.steps),
                1.0,
            );
            train_secs += ts.elapsed().as_secs_f64();
            steps_run += 1;
            tokens += batch.len.iter().map(|&l| l as u64).sum::<u64>();
            if (step + 1) % 250 == 0 || step == cfg.steps - 1 {
                let acc = model.accuracy(&val);
                if acc > best.0 {
                    best = (acc, model.p.clone());
                }
                if acc >= 0.9995 {
                    break;
                }
                if step + 1 == cfg.steps / 2 && best.0 < 0.9 {
                    break;
                }
            }
        }
        if best.0 > best_overall.0 {
            best_overall = (best.0, Some(best.1));
        }
        if best_overall.0 >= 0.9 {
            break;
        }
    }
    let model = HwSeq::<R, D>::from_params(mcfg, best_overall.1.expect("at least one attempt"));
    RunResult {
        task: cfg.task.clone(),
        model: model_name(cfg.ks, D),
        dim: D,
        seed: cfg.seed,
        val_40_256: best_overall.0,
        test_256_1000: model.accuracy(&test),
        attempts,
        params: model.n_params(),
        lr: cfg.lr,
        steps_per_attempt: cfg.steps,
        steps_run,
        train_tokens: tokens,
        seconds: t0.elapsed().as_secs_f64(),
        train_seconds: train_secs,
        threads: rayon::current_num_threads(),
    }
}
