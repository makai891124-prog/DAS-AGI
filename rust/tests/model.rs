//! Model, optimiser and trainer tests: finite-difference gradients (f64), dense == fused, short training run.

use hyperworld::model::{Cfg, HwSeq, Mode};
use hyperworld::rng::Rng;
use hyperworld::train::{AdamW, GroupRun, clip_grad_norm, lr_factor, run_group, train_step};
use hyperworld::word::{Batch, parse_task};

fn batch(task: &str, bs: usize, lmin: usize, lmax: usize, seed: u64) -> (Batch, usize, usize) {
    let wp = parse_task(task);
    (
        wp.sample(bs, lmin, lmax, &mut Rng::new(seed)),
        wp.vocab(),
        wp.n(),
    )
}

fn mean_loss<const D: usize>(m: &HwSeq<f64, D>, b: &Batch, mode: Mode) -> f64 {
    let st = m.loss_grad(b, mode);
    st.loss_sum / b.len.len() as f64
}

fn grad_check<const D: usize>(ks: usize, kq: usize, mode: Mode) {
    let (b, v, c) = batch("S5_8", 6, 3, 9, 4 + ks as u64);
    let mut m = HwSeq::<f64, D>::new(
        Cfg {
            v,
            c: 12.min(c),
            ks,
            kq,
            init_scale: 0.8,
        },
        21,
    );
    // labels of S5_8 can exceed 12; clamp them so the head is small but the loss is still well defined
    let b = Batch {
        label: b.label.iter().map(|&l| l % 12).collect(),
        ..b
    };
    let st = m.loss_grad(&b, mode);
    let n = m.n_params();
    let mut rng = Rng::new(5);
    let mut worst = 0.0f64;
    // every parameter whose gradient is non-trivially exercised: a random subset plus all with large analytic gradient
    // the sign channel is piecewise constant, so its (straight-through) gradient has no finite-difference counterpart;
    // it is checked against torch's SignSTE in the Python cross-check instead
    let skip = ks * (v + 1);
    let mut idx: Vec<usize> = (skip..n).filter(|_| rng.f64() < 0.2).collect();
    idx.extend((skip..n).filter(|&i| st.grad[i].abs() > 1e-3));
    idx.sort_unstable();
    idx.dedup();
    for &i in &idx {
        let h = 1e-6;
        let old = m.p[i];
        m.p[i] = old + h;
        let lp = mean_loss(&m, &b, mode);
        m.p[i] = old - h;
        let lm = mean_loss(&m, &b, mode);
        m.p[i] = old;
        let fd = (lp - lm) / (2.0 * h);
        let err = (fd - st.grad[i]).abs() / (1.0 + fd.abs());
        worst = worst.max(err);
    }
    assert!(
        worst < 2e-6,
        "D={D} ks={ks} kq={kq} {mode:?}: worst relative gradient error {worst:e} over {} params",
        idx.len()
    );
}

#[test]
fn gradients_match_finite_differences_quaternion() {
    for ks in [0, 1, 2] {
        grad_check::<4>(ks, 1, Mode::Last);
    }
    grad_check::<4>(1, 3, Mode::Last);
}

#[test]
fn gradients_match_finite_differences_octonion() {
    grad_check::<8>(0, 2, Mode::Last);
    grad_check::<8>(1, 2, Mode::Last);
}

#[test]
fn dense_mode_has_identical_loss_and_gradient() {
    for (ks, kq) in [(0, 1), (1, 1), (1, 4)] {
        let (b, v, c) = batch("A5_2", 9, 2, 14, 8);
        let m = HwSeq::<f64, 4>::new(
            Cfg {
                v,
                c,
                ks,
                kq,
                init_scale: 1.0,
            },
            3,
        );
        let (a, d) = (m.loss_grad(&b, Mode::Last), m.loss_grad(&b, Mode::Dense));
        assert!((a.loss_sum - d.loss_sum).abs() < 1e-12);
        assert_eq!(a.correct, d.correct);
        let diff = a
            .grad
            .iter()
            .zip(&d.grad)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
        assert!(diff < 1e-12, "dense vs fused gradient differ by {diff:e}");
        assert_eq!(m.predict(&b, Mode::Last), m.predict(&b, Mode::Dense));
    }
}

#[test]
fn padding_does_not_change_the_prediction() {
    let (b, v, c) = batch("S5_8", 8, 5, 20, 2);
    let m = HwSeq::<f64, 4>::new(
        Cfg {
            v,
            c,
            ks: 1,
            kq: 1,
            init_scale: 1.0,
        },
        1,
    );
    let p0 = m.predict(&b, Mode::Last);
    // re-pad every sample to a longer row
    let lmax2 = b.lmax + 13;
    let mut tok = vec![0u8; b.len.len() * lmax2];
    for i in 0..b.len.len() {
        tok[i * lmax2..i * lmax2 + b.lmax].copy_from_slice(&b.tok[i * b.lmax..(i + 1) * b.lmax]);
    }
    let b2 = Batch {
        tok,
        label: b.label.clone(),
        len: b.len.clone(),
        lmax: lmax2,
    };
    assert_eq!(p0, m.predict(&b2, Mode::Last));
    assert_eq!(p0, m.predict(&b2, Mode::Dense));
}

#[test]
fn state_is_a_unit_group_element_so_features_are_bounded() {
    let (b, v, c) = batch("A5_2", 4, 100, 100, 1);
    let m = HwSeq::<f64, 8>::new(
        Cfg {
            v,
            c,
            ks: 1,
            kq: 1,
            init_scale: 2.0,
        },
        9,
    );
    let st = m.loss_grad(&b, Mode::Last);
    assert!(st.loss_sum.is_finite());
    assert!(st.grad.iter().all(|g| g.is_finite()));
}

#[test]
fn adamw_matches_the_bias_corrected_reference() {
    // lr=0.1, wd=0, p=[1, -2]; g1=[0.5, 0.25], g2=[-0.1, 0.4]; first step moves every coordinate by lr.
    let mut p = vec![1.0f64, -2.0];
    let mut opt = AdamW::<f64>::new(2);
    opt.step(&mut p, &[0.5, 0.25], 0.1);
    assert!(
        (p[0] - 0.9).abs() < 1e-7 && (p[1] - (-2.1)).abs() < 1e-7,
        "{p:?}"
    );
    opt.step(&mut p, &[-0.1, 0.4], 0.1);
    let m2 = 0.9 * 0.05 + 0.1 * -0.1;
    let v2 = 0.999 * 0.000_25 + 0.001 * 0.01;
    let step =
        0.1 / (1.0 - 0.81) * m2 / (f64::sqrt(v2) / (1.0f64 - 0.999f64.powi(2)).sqrt() + 1e-8);
    assert!((p[0] - (0.9 - step)).abs() < 1e-7, "{p:?}");
}

#[test]
fn clip_and_schedule() {
    let mut g = vec![3.0f64, 4.0];
    let n = clip_grad_norm(&mut g, 1.0);
    assert!((n - 5.0).abs() < 1e-12);
    assert!(((g[0] * g[0] + g[1] * g[1]).sqrt() - 1.0).abs() < 1e-5);
    let mut small = vec![0.3f64, 0.4];
    clip_grad_norm(&mut small, 1.0);
    assert_eq!(small, vec![0.3, 0.4]);
    assert!((lr_factor(0, 4000) - 1.0 / 400.0).abs() < 1e-15);
    assert!((lr_factor(399, 4000) - 1.0).abs() < 1e-15);
    assert!((lr_factor(400, 4000) - 1.0).abs() < 1e-15);
    assert!(lr_factor(3999, 4000) < 1e-5);
}

#[test]
fn a_few_steps_reduce_the_loss() {
    let wp = parse_task("A5_2");
    let mut m = HwSeq::<f32, 4>::new(
        Cfg {
            v: wp.vocab(),
            c: wp.n(),
            ks: 0,
            kq: 1,
            init_scale: 1.0,
        },
        2,
    );
    let mut opt = AdamW::<f32>::new(m.n_params());
    let mut rng = Rng::new(0);
    let fixed = wp.sample(256, 3, 5, &mut Rng::new(99));
    let before = m.loss_grad(&fixed, Mode::Last).loss_sum / 256.0;
    for _ in 0..120 {
        let b = wp.sample(256, 3, 5, &mut rng);
        train_step(&mut m, &mut opt, &b, Mode::Last, 1e-2, 1.0);
    }
    let after = m.loss_grad(&fixed, Mode::Last).loss_sum / 256.0;
    assert!(after < before - 0.5, "loss {before:.3} -> {after:.3}");
}

#[test]
fn a5_word_problem_is_learned_and_extrapolates() {
    // The protocol of run_hyperworld_group.py, shortened: the 672-parameter H model on A5 with two generators.
    // One seed is not a stable check: the thread count and the platform's libm change the last bits, training amplifies
    // them, and the length-256..1000 accuracy of a single seed ranged from 0.89 to 1.00 across machines (chance is 1/60).
    // So the test checks the distribution over five seeds.
    let mut test_acc = Vec::new();
    for seed in 0..5 {
        let mut run = GroupRun::new("A5_2", 0, seed);
        run.steps = 2500;
        let r = run_group::<f32, 4>(&run);
        assert_eq!(
            r.params, 672,
            "parameter count must equal the torch model's"
        );
        assert!(
            r.val_40_256 > 0.9,
            "seed {seed}: validation accuracy {} after {} attempts",
            r.val_40_256,
            r.attempts
        );
        test_acc.push(r.test_256_1000);
    }
    let extrapolating = test_acc.iter().filter(|&&a| a > 0.95).count();
    let mean = test_acc.iter().sum::<f64>() / test_acc.len() as f64;
    assert!(
        extrapolating >= 2 && mean > 0.9,
        "test accuracies {test_acc:?} (lengths 256..1000, trained on <= 40): {extrapolating} of 5 above 0.95, mean {mean:.3}"
    );
}

#[test]
fn pinned_generators_replace_the_crates_own_draw() {
    // The 8 generators of hyperworld.tasks.parse_task("S5_8"); the run must accept them and report the same model size.
    let mut run = GroupRun::new("S5_8", 1, 0);
    run.steps = 20;
    run.max_attempts = 1;
    let free = run_group::<f32, 4>(&run);
    run.gens = Some(vec![24, 33, 109, 55, 46, 11, 53, 79]);
    let pinned = run_group::<f32, 4>(&run);
    assert_eq!(free.params, 2587);
    assert_eq!(pinned.params, 2587);
    assert!(
        (0.0..=1.0).contains(&pinned.val_40_256) && pinned.test_256_1000 <= 1.0,
        "accuracies must be probabilities"
    );
}

#[test]
#[should_panic(expected = "--gens needs 8 element indices below 120")]
fn pinned_generators_are_validated() {
    let mut run = GroupRun::new("S5_8", 1, 0);
    run.steps = 5;
    run.max_attempts = 1;
    run.gens = Some(vec![1, 2, 3]);
    run_group::<f32, 4>(&run);
}
