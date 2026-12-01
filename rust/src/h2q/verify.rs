//! Self-checks of the H2Q core, shared by `hw h2q-verify` and `cargo test`:
//!
//!  * h1  parameter count of the shipped configuration (1,127,968) and the parameter table
//!  * h2  analytic gradients against central finite differences in f64, for every structure / head layout / gate / bank variant
//!  * h3  the reversible backward pass (inputs reconstructed from outputs) against the stored-activation backward pass
//!  * h4  parity with the ORIGINAL `main.py` (float64 goldens from `tools/make_h2q_golden.py`): logits, CE, gradients
//!  * h5  causality, and the receptive field of the two head layouts (the original's reshape isolates `T/heads`-token blocks)
//!  * h6  determinism
//!  * h7  the cell network (quaternion / Householder scan mixers): gradients against finite differences, every mixer / position / structure
//!  * h8  the scan state stays on the unit sphere (to the EXP_EPS bound); a position-free model runs past its trained length
//!  * h9  parallel instances (a private pool each) end bit-identical to the same instance trained alone, curriculum included
//!  * h10 the Householder scan tracks all 120 elements of S5 exactly and its state stays orthogonal
//!
//! h4 also covers the cell network: goldens "c" to "f" come from `hyperworld/h2q.py` (`tools/make_h2q_cell_golden.py`).
//! Every check is `need!(cond, ..)`, written as `!(cond)` so that a NaN fails it.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use super::gemm::Mat;
use super::hscan::{HDims, HScanActs, HScanW, hscan_fwd};
use super::model::{Cfg, H2Q, HeadLayout, Memory, Mixer, Structure, Ws};
use super::ops::Gate;
use super::parallel::run_isolated;
use super::scanmix::{ScanActs, ScanW, scan_fwd};
use super::words::{WordOpts, WordTask, train_words};
use crate::rng::Rng;
use crate::verify::Check;
use serde_json::Value;
use std::collections::BTreeMap;
use std::time::Instant;

type Vals = BTreeMap<String, f64>;

macro_rules! need {
    ($c:expr, $($a:tt)*) => {
        // `!(a < b)` on purpose: a NaN must fail the check
        if !($c) {
            return Err(format!($($a)*));
        }
    };
}

pub fn tiny(structure: Structure, layout: HeadLayout, gate: Gate, shared: bool) -> Cfg {
    Cfg {
        vocab: 11,
        dim: 32,
        factor: 2,
        rank: 2,
        depth: 2,
        seq: 6,
        heads: 2,
        structure,
        layout,
        gate,
        shared_bank: shared,
        axiom: 0.1,
        mixer: Mixer::Attn,
        scan_quats: 3,
        pos: true,
        house_k: 3,
        house_gate: true,
    }
}

/// A tiny cell network: the quaternion scan replaces (`QScan`) or joins (`Both`) the attention.
pub fn tiny_cell(mixer: Mixer, pos: bool, structure: Structure) -> Cfg {
    Cfg {
        mixer,
        pos,
        ..tiny(structure, HeadLayout::Heads, Gate::Component, true)
    }
}

/// Weights moved away from the orthogonal point, where the orthogonality norm has a kink.
pub fn noisy(cfg: Cfg, seed: u64) -> H2Q<f64> {
    let mut m = H2Q::<f64>::new(cfg, seed);
    let mut rng = Rng::new(seed ^ 0x5eed);
    for x in &mut m.p {
        *x += 0.15 * rng.normal();
    }
    m
}

pub fn random_batch(vocab: usize, n: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
    let mut rng = Rng::new(seed);
    let tok = (0..n).map(|_| rng.below(vocab) as u8).collect();
    let tgt = (0..n).map(|_| rng.below(vocab) as u8).collect();
    (tok, tgt)
}

fn grad_of<R: Mat>(
    m: &H2Q<R>,
    tok: &[u8],
    tgt: &[u8],
    b: usize,
    t: usize,
    mem: Memory,
) -> (Vec<R>, f64) {
    let mut g = vec![R::ZERO; m.n_params()];
    let mut ws = Ws::<R>::new(&m.cfg, b, t);
    let st = m.loss_grad(tok, tgt, b, t, mem, &mut g, &mut ws);
    (g, st.total)
}

fn timed(
    out: &mut Vec<Check>,
    id: &str,
    name: &str,
    f: impl FnOnce() -> Result<(String, Vals), String>,
) {
    let t0 = Instant::now();
    let (pass, detail, values) = match f() {
        Ok((d, v)) => (true, d, v),
        Err(e) => (false, e, Vals::new()),
    };
    out.push(Check {
        experiment: id.to_string(),
        name: name.to_string(),
        pass,
        detail,
        values,
        seconds: t0.elapsed().as_secs_f64(),
    });
}

pub fn run_all(only: Option<&str>) -> Vec<Check> {
    let mut out = Vec::new();
    let want = |e: &str| only.is_none_or(|o| o == e);
    if want("h1") {
        timed(
            &mut out,
            "h1",
            "parameter count of the shipped configuration",
            h1,
        );
    }
    if want("h2") {
        timed(
            &mut out,
            "h2",
            "gradients vs central finite differences (f64, all variants)",
            h2,
        );
    }
    if want("h3") {
        timed(
            &mut out,
            "h3",
            "reversible backward == stored-activation backward",
            h3,
        );
    }
    if want("h4") {
        timed(
            &mut out,
            "h4",
            "parity with the original main.py (float64 goldens)",
            h4,
        );
    }
    if want("h5") {
        timed(
            &mut out,
            "h5",
            "causality and receptive field of the head layouts",
            h5,
        );
    }
    if want("h6") {
        timed(&mut out, "h6", "determinism", h6);
    }
    if want("h7") {
        timed(
            &mut out,
            "h7",
            "cell network (quaternion / Householder scan mixers): gradients vs finite differences",
            h7,
        );
    }
    if want("h8") {
        timed(
            &mut out,
            "h8",
            "scan state stays on the unit sphere; position-free long-sequence reach",
            h8,
        );
    }
    if want("h9") {
        timed(
            &mut out,
            "h9",
            "parallel instance training: instances are isolated and reproducible",
            h9,
        );
    }
    if want("h10") {
        timed(
            &mut out,
            "h10",
            "Householder scan: exact S5 state tracking, gate, orthogonality",
            h10,
        );
    }
    out
}

/// h10: the Householder scan carries a faithful 4-dimensional orthogonal representation of S5.
///
/// The weights are set by hand so that token `a` (a one-hot input) selects the reflection in the simple root `v_a` of A4
/// (unit vectors with `<v_a, v_a+1> = -1/2`, the rows of the Cholesky factor of the Cartan matrix): this reflection is
/// the transposition `(a a+1)`.  The state after a random word of 4096 generators must equal the independently computed
/// matrix product, equal permutations must give equal matrices, and the 120 elements of S5 must be pairwise apart (a
/// quaternion state cannot do this: S5 has no embedding in SO(3)).  A closed gate must switch the reflection off.
fn h10() -> Result<(String, Vals), String> {
    let gram = |i: usize, j: usize| match i.abs_diff(j) {
        0 => 1.0,
        1 => -0.5,
        _ => 0.0,
    };
    let mut v = [[0.0f64; 4]; 4];
    for i in 0..4 {
        for j in 0..=i {
            let mut s = gram(i, j);
            for k in 0..j {
                s -= v[i][k] * v[j][k];
            }
            v[i][j] = if i == j { s.sqrt() } else { s / v[j][j] };
        }
    }
    let (t, h) = (4096usize, 4usize);
    let mut rng = Rng::new(55);
    let word: Vec<usize> = (0..t).map(|_| rng.below(4)).collect();
    let mut x = vec![0.0f64; t * h];
    for (ti, &a) in word.iter().enumerate() {
        x[ti * h + a] = 1.0;
    }
    let mut u_w = vec![0.0f64; 4 * h];
    for m in 0..4 {
        for a in 0..4 {
            u_w[m * h + a] = v[a][m];
        }
    }
    let (u_b, out_w, out_b) = (vec![0.0f64; 4], vec![0.0f64; h * 16], vec![0.0f64; h]);
    let d = HDims {
        b: 1,
        t,
        h,
        ch: 1,
        k: 1,
        gated: false,
    };
    let w = HScanW {
        u_w: &u_w,
        u_b: &u_b,
        g_w: &[],
        g_b: &[],
        out_w: &out_w,
        out_b: &out_b,
    };
    let (mut acts, mut y) = (HScanActs::default(), vec![0.0f64; t * h]);
    hscan_fwd(&x, &w, d, &mut acts, &mut y);

    // independent reference: the same product in plain f64, plus the permutation it represents
    let mut p = [[0.0f64; 4]; 4];
    for (i, row) in p.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let mut perm = [0u8, 1, 2, 3, 4];
    let mut seen: Vec<([u8; 5], [f64; 16])> = Vec::new();
    let (mut err, mut consistency) = (0.0f64, 0.0f64);
    for (ti, &a) in word.iter().enumerate() {
        let mut np = p;
        for c in 0..4 {
            let dot: f64 = (0..4).map(|i| v[a][i] * p[i][c]).sum();
            for i in 0..4 {
                np[i][c] -= 2.0 * v[a][i] * dot;
            }
        }
        p = np;
        for e in perm.iter_mut() {
            if *e as usize == a {
                *e = a as u8 + 1;
            } else if *e as usize == a + 1 {
                *e = a as u8;
            }
        }
        let s = &acts.s[ti * 16..ti * 16 + 16];
        for i in 0..4 {
            for c in 0..4 {
                err = err.max((s[i * 4 + c] - p[i][c]).abs());
            }
        }
        match seen.iter().find(|(k, _)| *k == perm) {
            Some((_, m)) => {
                let dev = m
                    .iter()
                    .zip(s)
                    .fold(0.0f64, |acc, (a, b)| acc.max((a - b).abs()));
                consistency = consistency.max(dev);
            }
            None => seen.push((perm, s.try_into().unwrap())),
        }
    }
    need!(
        err < 1e-12,
        "state differs from the independent matrix product by {err:e}"
    );
    need!(
        consistency < 1e-9,
        "equal permutations gave different matrices ({consistency:e})"
    );
    need!(
        seen.len() == 120,
        "the random word visited {} of the 120 elements of S5",
        seen.len()
    );
    let mut sep = f64::INFINITY;
    for i in 0..seen.len() {
        for j in 0..i {
            let dist = seen[i]
                .1
                .iter()
                .zip(&seen[j].1)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            sep = sep.min(dist);
        }
    }
    // distinct elements differ by ||rho(g) - I||_F >= 2 (a transposition), so the representation is faithful
    need!(
        sep > 1.9,
        "two different permutations are only {sep:.3} apart"
    );

    // gate: a closed gate (sigmoid(-10) < 1/2) switches the reflection off, an open one equals the ungated scan
    let dg = HDims { gated: true, ..d };
    let g_w = vec![0.0f64; h];
    for (bias, open) in [(-10.0, false), (10.0, true)] {
        let g_b = [bias];
        let wg = HScanW {
            g_w: &g_w,
            g_b: &g_b,
            ..HScanW {
                u_w: &u_w,
                u_b: &u_b,
                g_w: &[],
                g_b: &[],
                out_w: &out_w,
                out_b: &out_b,
            }
        };
        let (mut a2, mut y2) = (HScanActs::default(), vec![0.0f64; t * h]);
        hscan_fwd(&x, &wg, dg, &mut a2, &mut y2);
        if open {
            need!(a2.s == acts.s, "an open gate changed the state");
        } else {
            let id = (0..t)
                .all(|ti| (0..16).all(|i| a2.s[ti * 16 + i] == if i % 5 == 0 { 1.0 } else { 0.0 }));
            need!(id, "a closed gate did not leave the state at the identity");
        }
    }

    // orthogonality of the state with random weights, both precisions
    let (b2, h2, ch, k, t2) = (2usize, 16usize, 4usize, 4usize, 4096usize);
    let nu = ch * k;
    let mut rng = Rng::new(56);
    let mut mk = |n: usize, s: f64| (0..n).map(|_| s * rng.normal()).collect::<Vec<f64>>();
    let (uw, ub, gw, gb, ow, ob) = (
        mk(4 * nu * h2, 0.5),
        mk(4 * nu, 0.5),
        mk(nu * h2, 0.5),
        mk(nu, 0.5),
        mk(h2 * 16 * ch, 0.1),
        mk(h2, 0.1),
    );
    let xs = mk(b2 * t2 * h2, 1.0);
    let dr = HDims {
        b: b2,
        t: t2,
        h: h2,
        ch,
        k,
        gated: true,
    };
    let w64 = HScanW {
        u_w: &uw,
        u_b: &ub,
        g_w: &gw,
        g_b: &gb,
        out_w: &ow,
        out_b: &ob,
    };
    let (mut a64, mut y64) = (HScanActs::default(), vec![0.0f64; b2 * t2 * h2]);
    hscan_fwd(&xs, &w64, dr, &mut a64, &mut y64);
    let dev = |s: &[f64]| {
        s.chunks_exact(16).fold(0.0f64, |acc, m| {
            let mut e = 0.0f64;
            for i in 0..4 {
                for j in 0..4 {
                    let g: f64 = (0..4).map(|c| m[i * 4 + c] * m[j * 4 + c]).sum();
                    e = e.max((g - f64::from(u8::from(i == j))).abs());
                }
            }
            acc.max(e)
        })
    };
    let orth64 = dev(&a64.s);
    need!(
        orth64 < 1e-12,
        "f64: |S S^T - I| reached {orth64:e} over {t2} steps"
    );
    let c32 = |s: &[f64]| s.iter().map(|&q| q as f32).collect::<Vec<f32>>();
    let (uw, ub, gw, gb, ow, ob, x32) = (
        c32(&uw),
        c32(&ub),
        c32(&gw),
        c32(&gb),
        c32(&ow),
        c32(&ob),
        c32(&xs),
    );
    let w32 = HScanW {
        u_w: &uw,
        u_b: &ub,
        g_w: &gw,
        g_b: &gb,
        out_w: &ow,
        out_b: &ob,
    };
    let (mut a32, mut y32) = (HScanActs::default(), vec![0.0f32; b2 * t2 * h2]);
    hscan_fwd(&x32, &w32, dr, &mut a32, &mut y32);
    let orth32 = dev(&a32.s.iter().map(|&q| f64::from(q)).collect::<Vec<f64>>());
    need!(
        orth32 < 1e-3,
        "f32: |S S^T - I| reached {orth32:e} over {t2} steps"
    );
    Ok((
        format!(
            "hand-set reflections track S5: 120 of 120 elements visited by a {t}-token word, state == independent product to {err:.1e}, distinct elements >= {sep:.2} apart (Frobenius); closed gate = identity, open gate = ungated; |S S^T - I| max {orth64:.1e} (f64), {orth32:.1e} (f32) over {t2} steps"
        ),
        Vals::from([
            ("state_error".into(), err),
            ("min_separation".into(), sep),
            ("orth_f64".into(), orth64),
            ("orth_f32".into(), orth32),
            ("elements".into(), seen.len() as f64),
        ]),
    ))
}

/// h9: an instance trained next to others (private pool each) ends bit-identical to the same instance trained alone.
fn h9() -> Result<(String, Vals), String> {
    let task = WordTask::new("A5");
    need!(task.classes == 60, "A5 has {} elements", task.classes);
    let cfg = tiny_cell(Mixer::QScan, false, Structure::Hamilton);
    let o = WordOpts {
        steps: 20,
        batch: 8,
        len: 16,
        stop_acc: 0.0,
        ..WordOpts::default()
    };
    let go = |seed: u64| train_words(&task, &cfg, &o, seed, &[32], 16);
    let (together, _) = run_isolated(3, 1, |i| go(i as u64));
    for (i, t) in together.iter().enumerate() {
        let alone = run_isolated(1, 1, |_| go(i as u64)).0.remove(0);
        need!(
            alone.fingerprint == t.fingerprint,
            "instance {i} differs between running alone and next to two others"
        );
        need!(
            alone.train_ce == t.train_ce,
            "instance {i}: final CE differs"
        );
    }
    need!(
        together[0].fingerprint != together[1].fingerprint
            && together[1].fingerprint != together[2].fingerprint,
        "different seeds gave identical parameters"
    );
    let two = run_isolated(1, 2, |_| go(0)).0.remove(0);
    let same_across_threads = two.fingerprint == together[0].fingerprint;
    // the Householder cell with the length curriculum (lengths 4 -> 8 -> 16 at steps 5 and 10) is isolated just the same
    let hcfg = Cfg {
        house_k: 3,
        ..tiny_cell(Mixer::HScan, false, Structure::Hamilton)
    };
    let hopts = WordOpts {
        steps: 20,
        batch: 8,
        len: 16,
        stop_acc: 0.999,
        check_every: 5,
        curriculum: 4,
        advance_acc: 0.0,
        ..WordOpts::default()
    };
    let hgo = |seed: u64| train_words(&task, &hcfg, &hopts, seed, &[32], 16);
    let (h_together, _) = run_isolated(2, 1, |i| hgo(i as u64));
    for (i, t) in h_together.iter().enumerate() {
        let alone = run_isolated(1, 1, |_| hgo(i as u64)).0.remove(0);
        need!(
            alone.fingerprint == t.fingerprint && alone.train_ce == t.train_ce,
            "Householder + curriculum instance {i} differs between running alone and next to another"
        );
    }
    need!(
        h_together[0].fingerprint != h_together[1].fingerprint,
        "different seeds gave identical Householder parameters"
    );
    // the curriculum advances without an early-stop test (stop_acc = 0): the same run that never advances ends elsewhere
    let advancing = WordOpts {
        stop_acc: 0.0,
        ..hopts.clone()
    };
    let stuck = WordOpts {
        advance_acc: 2.0,
        ..advancing.clone()
    };
    need!(
        train_words(&task, &hcfg, &advancing, 0, &[32], 16).fingerprint
            != train_words(&task, &hcfg, &stuck, 0, &[32], 16).fingerprint,
        "the length curriculum did not advance with the early-stop test switched off"
    );
    Ok((
        format!(
            "3 instances (quaternion scan) and 2 instances (Householder scan + length curriculum) in parallel == alone, bit for bit (params + CE); 1 vs 2 threads per instance: {}",
            if same_across_threads {
                "also bit-identical"
            } else {
                "differs in the last bits (not claimed)"
            }
        ),
        Vals::from([(
            "same_across_threads".into(),
            f64::from(u8::from(same_across_threads)),
        )]),
    ))
}

fn h1() -> Result<(String, Vals), String> {
    let m = H2Q::<f32>::new(Cfg::original(), 0);
    let n = m.n_params();
    need!(n == 1_127_968, "{n} parameters, the original has 1,127,968");
    let total: usize = m.param_names().iter().map(|x| x.2).sum();
    need!(total == n, "parameter table covers {total} of {n}");
    Ok((
        format!("{n} parameters in {} tensors", m.param_names().len()),
        Vals::from([("params".into(), n as f64)]),
    ))
}

fn fd_variant(cfg: &Cfg, seed: u64) -> Result<(f64, usize), String> {
    let (b, t) = (2, 6);
    let mut m = noisy(cfg.clone(), seed);
    if cfg.mixer == Mixer::HScan && cfg.house_gate {
        // saturate the reflection gates (alternating open/closed): the step function is then locally constant, so finite
        // differences are valid and the straight-through surrogate (sigma' ~ 1e-17) vanishes
        let sat: Vec<(usize, usize)> = m
            .param_names()
            .iter()
            .filter(|x| x.0.contains("hscan.gate.bias"))
            .map(|x| (x.1, x.2))
            .collect();
        for (off, len) in sat {
            for j in 0..len {
                m.p[off + j] = if j % 2 == 0 { 40.0 } else { -40.0 };
            }
        }
    }
    let (tok, tgt) = random_batch(cfg.vocab, b * t, seed + 1);
    let (g, total) = grad_of(&m, &tok, &tgt, b, t, Memory::Store);
    let st = m.loss(&tok, &tgt, b, t);
    need!(
        (st.total - total).abs() < 1e-12 * total.abs().max(1.0),
        "loss_grad and loss disagree: {total} vs {}",
        st.total
    );
    let mut rng = Rng::new(seed + 2);
    let eps = 1e-5;
    let (mut worst, mut count) = (0.0f64, 0usize);
    for (name, off, len) in m.param_names() {
        // the straight-through gate has a surrogate gradient (the forward is a step function): checked against the torch
        // golden (h4, cases e/f) instead
        if name.contains("hscan.gate") {
            continue;
        }
        for _ in 0..5.min(len) {
            let i = off + rng.below(len);
            let keep = m.p[i];
            m.p[i] = keep + eps;
            let lp = m.loss(&tok, &tgt, b, t).total;
            m.p[i] = keep - eps;
            let lm = m.loss(&tok, &tgt, b, t).total;
            m.p[i] = keep;
            let fd = (lp - lm) / (2.0 * eps);
            // the key bias has an exactly-zero gradient (softmax shift invariance); central differences carry ~1e-11 noise
            let tol = 1e-8 + 2e-5 * (fd.abs() + g[i].abs());
            let ratio = (fd - g[i]).abs() / tol;
            worst = worst.max(ratio);
            count += 1;
            need!(
                ratio < 1.0,
                "{cfg:?}\n{name}[{}]: analytic {} vs finite-difference {fd}",
                i - off,
                g[i]
            );
        }
    }
    Ok((worst, count))
}

fn h2() -> Result<(String, Vals), String> {
    let (mut k, mut worst, mut checked) = (0u64, 0.0f64, 0usize);
    for st in [Structure::Hamilton, Structure::Free, Structure::Dense] {
        for lay in [HeadLayout::Orig, HeadLayout::Heads] {
            for gate in [Gate::Adjacent, Gate::Component, Gate::None] {
                for shared in [true, false] {
                    if st == Structure::Dense && !shared {
                        continue;
                    }
                    k += 1;
                    let (w, c) = fd_variant(&tiny(st, lay, gate, shared), 100 + k)?;
                    worst = worst.max(w);
                    checked += c;
                }
            }
        }
    }
    Ok((
        format!(
            "{k} variants, {checked} parameters checked, worst |analytic - fd| / tolerance = {worst:.3}"
        ),
        Vals::from([
            ("variants".into(), k as f64),
            ("parameters_checked".into(), checked as f64),
            ("worst_ratio".into(), worst),
        ]),
    ))
}

/// h7: the same finite-difference check for the cell network (scan mixers, with and without positions).
fn h7() -> Result<(String, Vals), String> {
    let (mut k, mut worst, mut checked) = (0u64, 0.0f64, 0usize);
    for (mixer, gated) in [
        (Mixer::QScan, true),
        (Mixer::Both, true),
        (Mixer::HScan, true),
        (Mixer::HScan, false),
    ] {
        for pos in [true, false] {
            for st in [Structure::Hamilton, Structure::Dense] {
                k += 1;
                let cfg = Cfg {
                    house_gate: gated,
                    ..tiny_cell(mixer, pos, st)
                };
                let (w, c) = fd_variant(&cfg, 300 + k)?;
                worst = worst.max(w);
                checked += c;
            }
        }
    }
    Ok((
        format!(
            "{k} cell variants, {checked} parameters checked, worst |analytic - fd| / tolerance = {worst:.3}"
        ),
        Vals::from([
            ("variants".into(), k as f64),
            ("parameters_checked".into(), checked as f64),
            ("worst_ratio".into(), worst),
        ]),
    ))
}

/// h8: the quaternion state of the scan stays on the unit sphere over a long sequence, and a position-free scan model
/// runs on sequences much longer than `seq` with a receptive field covering the whole prefix.
fn h8() -> Result<(String, Vals), String> {
    let (h, kq, b, t) = (32usize, 4usize, 2usize, 4096usize);
    let mut rng = Rng::new(77);
    let mk =
        |n: usize, s: f64, rng: &mut Rng| (0..n).map(|_| s * rng.normal()).collect::<Vec<f64>>();
    let (gw, gb, ow, ob) = (
        mk(3 * kq * h, 0.3, &mut rng),
        mk(3 * kq, 0.3, &mut rng),
        mk(h * 10 * kq, 0.1, &mut rng),
        mk(h, 0.1, &mut rng),
    );
    let w = ScanW {
        gen_w: &gw,
        gen_b: &gb,
        out_w: &ow,
        out_b: &ob,
    };
    let x = mk(b * t * h, 1.0, &mut rng);
    let mut acts = ScanActs::default();
    let mut y = vec![0.0f64; b * t * h];
    scan_fwd(&x, &w, b, t, h, kq, &mut acts, &mut y);
    let drift64 = acts
        .q
        .chunks_exact(4)
        .map(|q| (q.iter().map(|v| v * v).sum::<f64>().sqrt() - 1.0).abs())
        .fold(0.0f64, f64::max);
    // exp_pure adds EXP_EPS under the square root (smooth gradient at 0): each |exp| is short by at most EXP_EPS/2
    let bound64 = t as f64 * crate::hc::EXP_EPS / 2.0 + 1e-13;
    need!(
        drift64 <= bound64,
        "f64: |q| drifted by {drift64:e} over {t} steps (analytic bound {bound64:e})"
    );
    let cast = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<f32>>();
    let (gw, gb, ow, ob, xf) = (cast(&gw), cast(&gb), cast(&ow), cast(&ob), cast(&x));
    let w32 = ScanW {
        gen_w: &gw,
        gen_b: &gb,
        out_w: &ow,
        out_b: &ob,
    };
    let mut acts32 = ScanActs::default();
    let mut y32 = vec![0.0f32; b * t * h];
    scan_fwd(&xf, &w32, b, t, h, kq, &mut acts32, &mut y32);
    let drift32 = acts32
        .q
        .chunks_exact(4)
        .map(|q| (q.iter().map(|v| v * v).sum::<f32>().sqrt() - 1.0).abs())
        .fold(0.0f32, f32::max);
    need!(
        drift32 < 1e-3,
        "f32: |q| drifted by {drift32:e} over {t} steps"
    );

    // position-free model on a sequence longer than the trained window, receptive field = whole prefix
    let cfg = tiny_cell(Mixer::QScan, false, Structure::Hamilton);
    let m = noisy(cfg.clone(), 9);
    let tt = 5 * cfg.seq;
    let (tok, _) = random_batch(cfg.vocab, tt, 10);
    let base = m.logits(&tok, 1, tt);
    need!(
        base.iter().all(|v| v.is_finite()),
        "non-finite logits on a sequence of {tt} tokens"
    );
    let v = cfg.vocab;
    let mut tk = tok.clone();
    tk[0] = (tk[0] + 1) % v as u8;
    let new = m.logits(&tk, 1, tt);
    let reach = (0..tt)
        .filter(|&i| base[i * v..(i + 1) * v] != new[i * v..(i + 1) * v])
        .count();
    need!(reach == tt, "token 0 reaches {reach} of {tt} positions");
    Ok((
        format!(
            "|q|-1 max {drift64:.1e} (f64, bound {bound64:.1e} from the EXP_EPS smoothing), {drift32:.1e} (f32) over {t} steps; position-free model runs at {tt} > seq={}, token 0 reaches all {tt} positions",
            cfg.seq
        ),
        Vals::from([
            ("drift_f64".into(), drift64),
            ("drift_f32".into(), drift32 as f64),
            ("steps".into(), t as f64),
        ]),
    ))
}

fn h3() -> Result<(String, Vals), String> {
    let mut worst_rel = 0.0f64;
    let mut cases: Vec<Cfg> = Vec::new();
    for st in [Structure::Hamilton, Structure::Free, Structure::Dense] {
        for lay in [HeadLayout::Orig, HeadLayout::Heads] {
            cases.push(tiny(st, lay, Gate::Adjacent, true));
        }
    }
    for mixer in [Mixer::QScan, Mixer::Both, Mixer::HScan] {
        cases.push(tiny_cell(mixer, false, Structure::Hamilton));
    }
    let n = cases.len();
    for cfg in cases {
        let (st, lay) = (cfg.structure, cfg.layout);
        let m = noisy(cfg.clone(), 7);
        let (tok, tgt) = random_batch(cfg.vocab, 12, 8);
        let (g1, l1) = grad_of(&m, &tok, &tgt, 2, 6, Memory::Store);
        let (g2, l2) = grad_of(&m, &tok, &tgt, 2, 6, Memory::Reversible);
        need!(
            l1 == l2,
            "{st:?}/{lay:?}/{:?}: loss differs ({l1} vs {l2})",
            cfg.mixer
        );
        let scale = g1.iter().fold(0.0f64, |a, x| a.max(x.abs()));
        let diff = g1
            .iter()
            .zip(&g2)
            .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
        need!(
            diff < 1e-9 * scale,
            "{st:?}/{lay:?}/{:?}: reversible backward drifted by {diff:e} (scale {scale:e})",
            cfg.mixer
        );
        worst_rel = worst_rel.max(diff / scale);
    }
    Ok((
        format!("{n} variants, worst max|dg| / max|g| = {worst_rel:.2e}"),
        Vals::from([("worst_rel".into(), worst_rel)]),
    ))
}

struct Golden {
    cfg: Cfg,
    tokens: Vec<u8>,
    targets: Vec<u8>,
    b: usize,
    params: Vec<f64>,
    logits: Vec<f64>,
    grad_ce: Vec<f64>,
    grad_total: Vec<f64>,
    ce: f64,
    ortho: f64,
    total: f64,
    names: Vec<(String, usize)>,
}

fn load_golden(json: &str, bin: &[u8]) -> Golden {
    let j: Value = serde_json::from_str(json).expect("golden header");
    let u = |k: &str| j[k].as_u64().expect("integer field") as usize;
    let f = |k: &str| j[k].as_f64().expect("float field");
    let all: Vec<f64> = bin
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let (np, nl) = (u("n_params"), u("n_logits"));
    assert_eq!(all.len(), 3 * np + nl, "golden payload size");
    let s = |k: &str, d: &'static str| j.get(k).and_then(|v| v.as_str()).unwrap_or(d).to_string();
    let cfg = Cfg {
        vocab: u("vocab"),
        dim: u("dim"),
        factor: u("factor"),
        rank: u("rank"),
        depth: u("depth"),
        seq: u("seq"),
        heads: u("heads"),
        structure: match s("structure", "hamilton").as_str() {
            "hamilton" => Structure::Hamilton,
            "free" => Structure::Free,
            "dense" => Structure::Dense,
            o => panic!("unknown structure {o}"),
        },
        layout: if s("layout", "orig") == "orig" {
            HeadLayout::Orig
        } else {
            HeadLayout::Heads
        },
        gate: match s("gate", "adjacent").as_str() {
            "adjacent" => Gate::Adjacent,
            "component" => Gate::Component,
            _ => Gate::None,
        },
        shared_bank: j
            .get("shared_bank")
            .and_then(|v| v.as_bool())
            .unwrap_or(true),
        axiom: f("axiom"),
        mixer: match s("mixer", "attn").as_str() {
            "attn" => Mixer::Attn,
            "qscan" => Mixer::QScan,
            "both" => Mixer::Both,
            "hscan" => Mixer::HScan,
            o => panic!("unknown mixer {o}"),
        },
        scan_quats: j.get("scan_quats").and_then(|v| v.as_u64()).unwrap_or(8) as usize,
        pos: j.get("pos").and_then(|v| v.as_bool()).unwrap_or(true),
        house_k: j.get("house_k").and_then(|v| v.as_u64()).unwrap_or(4) as usize,
        house_gate: j
            .get("house_gate")
            .and_then(|v| v.as_bool())
            .unwrap_or(true),
    };
    let bytes = |k: &str| {
        j[k].as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u8)
            .collect::<Vec<u8>>()
    };
    let names = j["names"]
        .as_array()
        .unwrap()
        .iter()
        .zip(j["lens"].as_array().unwrap())
        .map(|(n, l)| {
            (
                n.as_str().unwrap().to_string(),
                l.as_u64().unwrap() as usize,
            )
        })
        .collect();
    Golden {
        cfg,
        tokens: bytes("tokens"),
        targets: bytes("targets"),
        b: u("batch"),
        params: all[..np].to_vec(),
        logits: all[np..np + nl].to_vec(),
        grad_ce: all[np + nl..2 * np + nl].to_vec(),
        grad_total: all[2 * np + nl..].to_vec(),
        ce: f("ce"),
        ortho: f("ortho"),
        total: f("total"),
        names,
    }
}

fn norm(a: &[f64]) -> f64 {
    a.iter().map(|y| y * y).sum::<f64>().sqrt()
}

fn rel(a: &[f64], b: &[f64]) -> f64 {
    let num = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt();
    num / norm(b).max(1e-30)
}

/// Relative error of a tensor, with the reference norm floored at `floor` of the whole gradient: tensors whose gradient is
/// mathematically zero (the key biases: softmax is shift-invariant in the keys) only hold rounding noise on both sides.
fn rel_floored(a: &[f64], b: &[f64], total: f64, floor: f64) -> f64 {
    let num = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt();
    num / norm(b).max(floor * total).max(1e-30)
}

/// Largest relative error over the named tensors, with the name of the worst one.
fn worst_tensor(g: &Golden, got: &[f64], want: &[f64], floor: f64) -> (f64, String) {
    let (mut off, mut worst) = (0, (0.0f64, String::new()));
    let total = norm(want);
    for (n, l) in &g.names {
        let r = rel_floored(&got[off..off + l], &want[off..off + l], total, floor);
        if r > worst.0 {
            worst = (r, n.clone());
        }
        off += l;
    }
    worst
}

type Run = (Vec<f64>, Vec<f64>, f64, f64, f64);

fn run_golden<R: Mat>(g: &Golden, axiom: f64, mem: Memory) -> Result<Run, String> {
    let mut cfg = g.cfg.clone();
    cfg.axiom = axiom;
    let names = H2Q::<R>::new(cfg.clone(), 0).param_names();
    need!(
        names.len() == g.names.len(),
        "{} tensors, the original has {}",
        names.len(),
        g.names.len()
    );
    for ((n, _, l), (gn, gl)) in names.iter().zip(&g.names) {
        need!(
            n == gn && l == gl,
            "tensor layout differs from the original: {n}[{l}] vs {gn}[{gl}]"
        );
    }
    let m = H2Q::<R>::from_params(cfg, g.params.iter().map(|&x| R::from_f64(x)).collect());
    let t = g.targets.len() / g.b;
    let lg = m
        .logits(&g.tokens, g.b, t)
        .iter()
        .map(|x| x.to_f64())
        .collect();
    let mut grad = vec![R::ZERO; m.n_params()];
    let mut ws = Ws::<R>::new(&m.cfg, g.b, t);
    let st = m.loss_grad(&g.tokens, &g.targets, g.b, t, mem, &mut grad, &mut ws);
    Ok((
        lg,
        grad.iter().map(|x| x.to_f64()).collect(),
        st.ce,
        st.ortho,
        st.total,
    ))
}

fn golden_case(json: &str, bin: &[u8], vals: &mut Vals, tag: &str) -> Result<(), String> {
    let g = load_golden(json, bin);
    for mem in [Memory::Store, Memory::Reversible] {
        let (lg, gr, ce, _, _) = run_golden::<f64>(&g, 0.0, mem)?;
        let r = rel(&lg, &g.logits);
        need!(r < 1e-11, "{tag}/{mem:?}: f64 logits rel {r:e}");
        need!(
            (ce - g.ce).abs() < 1e-11 * g.ce.abs(),
            "{tag}/{mem:?}: ce {ce} vs {}",
            g.ce
        );
        let (w, name) = worst_tensor(&g, &gr, &g.grad_ce, 1e-6);
        need!(
            w < 1e-9,
            "{tag}/{mem:?}: f64 CE gradient of {name}: rel {w:e}"
        );
        vals.insert(format!("{tag}_{mem:?}_f64_logits_rel"), r);
        vals.insert(format!("{tag}_{mem:?}_f64_grad_ce_rel"), w);

        // with the orthogonality term (the original evaluates it in float32)
        let (_, gr, ce, ortho, total) = run_golden::<f64>(&g, g.cfg.axiom, mem)?;
        need!(
            (ce - g.ce).abs() < 1e-11 * g.ce.abs(),
            "{tag}/{mem:?}: ce with ortho"
        );
        need!(
            (ortho - g.ortho).abs() < 1e-5 * g.ortho,
            "{tag}/{mem:?}: ortho {ortho} vs {}",
            g.ortho
        );
        need!(
            (total - g.total).abs() < 1e-6 * g.total,
            "{tag}/{mem:?}: total {total} vs {}",
            g.total
        );
        let (w, name) = worst_tensor(&g, &gr, &g.grad_total, 1e-6);
        need!(
            w < 1e-5,
            "{tag}/{mem:?}: f64 total gradient of {name}: rel {w:e}"
        );
        vals.insert(
            format!("{tag}_{mem:?}_f64_ortho_rel"),
            (ortho - g.ortho).abs() / g.ortho,
        );
        vals.insert(format!("{tag}_{mem:?}_f64_grad_total_rel"), w);

        let (lg, gr, ce, _, _) = run_golden::<f32>(&g, 0.0, mem)?;
        let r = rel(&lg, &g.logits);
        need!(r < 2e-5, "{tag}/{mem:?}: f32 logits rel {r:e}");
        need!(
            (ce - g.ce).abs() < 1e-5 * g.ce.abs(),
            "{tag}/{mem:?}: f32 ce"
        );
        let (w, name) = worst_tensor(&g, &gr, &g.grad_ce, 1e-4);
        need!(
            w < 2e-3,
            "{tag}/{mem:?}: f32 CE gradient of {name}: rel {w:e}"
        );
        vals.insert(format!("{tag}_{mem:?}_f32_logits_rel"), r);
        vals.insert(format!("{tag}_{mem:?}_f32_grad_ce_rel"), w);
    }
    Ok(())
}

fn h4() -> Result<(String, Vals), String> {
    let mut v = Vals::new();
    golden_case(
        include_str!("../../tests/data/h2q_golden_a.json"),
        include_bytes!("../../tests/data/h2q_golden_a.bin"),
        &mut v,
        "a",
    )?;
    golden_case(
        include_str!("../../tests/data/h2q_golden_b.json"),
        include_bytes!("../../tests/data/h2q_golden_b.bin"),
        &mut v,
        "b",
    )?;
    // the cell network (scan mixers) against hyperworld/h2q.py in float64 (tools/make_h2q_cell_golden.py)
    golden_case(
        include_str!("../../tests/data/h2q_golden_c.json"),
        include_bytes!("../../tests/data/h2q_golden_c.bin"),
        &mut v,
        "c",
    )?;
    golden_case(
        include_str!("../../tests/data/h2q_golden_d.json"),
        include_bytes!("../../tests/data/h2q_golden_d.bin"),
        &mut v,
        "d",
    )?;
    // the Householder scan (straight-through gate, and without gate) against hyperworld.h2q.HouseMix in float64
    golden_case(
        include_str!("../../tests/data/h2q_golden_e.json"),
        include_bytes!("../../tests/data/h2q_golden_e.bin"),
        &mut v,
        "e",
    )?;
    golden_case(
        include_str!("../../tests/data/h2q_golden_f.json"),
        include_bytes!("../../tests/data/h2q_golden_f.bin"),
        &mut v,
        "f",
    )?;
    let f64_worst = v
        .iter()
        .filter(|(k, _)| k.contains("f64_grad_ce"))
        .fold(0.0f64, |a, (_, x)| a.max(*x));
    let f32_worst = v
        .iter()
        .filter(|(k, _)| k.contains("f32_grad_ce"))
        .fold(0.0f64, |a, (_, x)| a.max(*x));
    Ok((
        format!(
            "6 cases (a, b: original main.py; c, d: torch cell network with quaternion-scan mixers; e, f: Householder scan with and without gate) x 2 memory modes; worst CE-gradient rel error {f64_worst:.1e} (f64), {f32_worst:.1e} (f32)"
        ),
        v,
    ))
}

fn h5() -> Result<(String, Vals), String> {
    let (b, t) = (1, 6);
    for lay in [HeadLayout::Orig, HeadLayout::Heads] {
        let cfg = tiny(Structure::Hamilton, lay, Gate::Adjacent, true);
        let m = noisy(cfg.clone(), 3);
        let (tok, _) = random_batch(cfg.vocab, b * t, 4);
        let base = m.logits(&tok, b, t);
        let v = cfg.vocab;
        for j in 0..t {
            let mut tk = tok.clone();
            tk[j] = (tk[j] + 1) % v as u8;
            let new = m.logits(&tk, b, t);
            let changed = |i: usize| {
                base[i * v..(i + 1) * v]
                    .iter()
                    .zip(&new[i * v..(i + 1) * v])
                    .any(|(x, y)| x != y)
            };
            for i in 0..t {
                need!(
                    !(i < j && changed(i)),
                    "{lay:?}: position {i} changed when only token {j} did (not causal)"
                );
                // the original reshape isolates 3-token blocks of a 6-token window (T / heads)
                need!(
                    !(lay == HeadLayout::Orig && i >= j && i / 3 != j / 3 && changed(i)),
                    "Orig layout leaked across a block: {j} -> {i}"
                );
            }
            if lay == HeadLayout::Heads && j + 1 < t {
                need!(
                    changed(t - 1),
                    "Heads layout: token {j} does not reach the last position"
                );
            }
        }
    }
    Ok((
        "Orig: causal, positions only see their own T/heads block; Heads: causal, full receptive field".into(),
        Vals::new(),
    ))
}

fn h6() -> Result<(String, Vals), String> {
    let cfg = tiny(Structure::Hamilton, HeadLayout::Heads, Gate::Adjacent, true);
    let m = noisy(cfg.clone(), 5);
    let (tok, tgt) = random_batch(cfg.vocab, 12, 6);
    let a = grad_of(&m, &tok, &tgt, 2, 6, Memory::Store);
    let b = grad_of(&m, &tok, &tgt, 2, 6, Memory::Store);
    need!(
        a.0 == b.0 && a.1 == b.1,
        "two identical runs differ (non-deterministic reduction)"
    );
    Ok((
        "bit-identical loss and gradient across two runs".into(),
        Vals::new(),
    ))
}
