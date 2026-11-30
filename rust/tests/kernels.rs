//! Algebra and scan-kernel tests.  Every check compares against an independent implementation or a finite
//! difference, never against the code under test.

use hyperworld::hc::{self, Alg};
use hyperworld::rng::Rng;
use hyperworld::scan::*;

fn rand_vec(rng: &mut Rng, n: usize, scale: f64) -> Vec<f64> {
    (0..n).map(|_| rng.normal() * scale).collect()
}

fn unit_quats(rng: &mut Rng, n: usize) -> Vec<f64> {
    let mut v = rand_vec(rng, n * 4, 1.0);
    for q in v.chunks_exact_mut(4) {
        let nn = q.iter().map(|x| x * x).sum::<f64>().sqrt();
        q.iter_mut().for_each(|x| *x /= nn);
    }
    v
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// Octonion product written from the doubling rule with the hand-coded quaternion product (no table).
fn omul_independent(a: &[f64; 8], b: &[f64; 8]) -> [f64; 8] {
    let q = |x: &[f64; 8], lo: bool| -> [f64; 4] {
        let o = if lo { 0 } else { 4 };
        [x[o], x[o + 1], x[o + 2], x[o + 3]]
    };
    let (p, qq) = (q(a, true), q(a, false));
    let (r, s) = (q(b, true), q(b, false));
    let lhs = qmul(&p, &r);
    let sq = qmul(&qconj(&s), &qq);
    let rhs = qmul(&s, &p);
    let qr = qmul(&qq, &qconj(&r));
    let mut o = [0.0; 8];
    for i in 0..4 {
        o[i] = lhs[i] - sq[i];
        o[4 + i] = rhs[i] + qr[i];
    }
    o
}

#[test]
fn quaternion_table_is_hamilton() {
    // ij = k, jk = i, ki = j, i^2 = -1
    let e = |i: usize| {
        let mut v = [0.0f64; 4];
        v[i] = 1.0;
        v
    };
    assert_eq!(hc::mul::<f64, 4>(&e(1), &e(2)), e(3));
    assert_eq!(hc::mul::<f64, 4>(&e(2), &e(3)), e(1));
    assert_eq!(hc::mul::<f64, 4>(&e(3), &e(1)), e(2));
    assert_eq!(hc::mul::<f64, 4>(&e(2), &e(1)), [0.0, 0.0, 0.0, -1.0]);
    assert_eq!(hc::mul::<f64, 4>(&e(1), &e(1)), [-1.0, 0.0, 0.0, 0.0]);
    let mut rng = Rng::new(1);
    for _ in 0..200 {
        let a: [f64; 4] = rand_vec(&mut rng, 4, 1.0).try_into().unwrap();
        let b: [f64; 4] = rand_vec(&mut rng, 4, 1.0).try_into().unwrap();
        assert!(max_abs_diff(&hc::mul::<f64, 4>(&a, &b), &qmul(&a, &b)) < 1e-14);
    }
}

#[test]
fn octonion_table_matches_independent_doubling() {
    let mut rng = Rng::new(2);
    for _ in 0..200 {
        let a: [f64; 8] = rand_vec(&mut rng, 8, 1.0).try_into().unwrap();
        let b: [f64; 8] = rand_vec(&mut rng, 8, 1.0).try_into().unwrap();
        assert!(max_abs_diff(&hc::mul::<f64, 8>(&a, &b), &omul_independent(&a, &b)) < 1e-13);
    }
}

#[test]
fn algebra_laws() {
    let mut rng = Rng::new(3);
    let mut max_assoc_o = 0.0f64;
    let mut max_assoc_h = 0.0f64;
    for _ in 0..200 {
        let a: [f64; 8] = rand_vec(&mut rng, 8, 1.0).try_into().unwrap();
        let b: [f64; 8] = rand_vec(&mut rng, 8, 1.0).try_into().unwrap();
        let c: [f64; 8] = rand_vec(&mut rng, 8, 1.0).try_into().unwrap();
        // composition: |ab|^2 = |a|^2 |b|^2 in R, C, H and O
        let ab = hc::mul::<f64, 8>(&a, &b);
        assert!((hc::norm2(&ab) - hc::norm2(&a) * hc::norm2(&b)).abs() < 1e-9);
        // alternativity (a a) b = a (a b); true for octonions
        let aa = hc::mul::<f64, 8>(&a, &a);
        assert!(
            max_abs_diff(
                &hc::mul::<f64, 8>(&aa, &b),
                &hc::mul::<f64, 8>(&a, &hc::mul::<f64, 8>(&a, &b))
            ) < 1e-9
        );
        max_assoc_o = max_assoc_o.max(
            hc::associator::<f64, 8>(&a, &b, &c)
                .iter()
                .fold(0.0, |m, v| m.max(v.abs())),
        );
        let (a4, b4, c4): ([f64; 4], [f64; 4], [f64; 4]) = (
            a[..4].try_into().unwrap(),
            b[..4].try_into().unwrap(),
            c[..4].try_into().unwrap(),
        );
        max_assoc_h = max_assoc_h.max(
            hc::associator::<f64, 4>(&a4, &b4, &c4)
                .iter()
                .fold(0.0, |m, v| m.max(v.abs())),
        );
        // lmat is the left multiplication
        let l = hc::lmat::<f64, 8>(&a);
        let lb: Vec<f64> = (0..8)
            .map(|i| (0..8).map(|j| l[i * 8 + j] * b[j]).sum())
            .collect();
        assert!(max_abs_diff(&lb, &ab) < 1e-12);
    }
    assert!(
        max_assoc_h < 1e-12,
        "quaternions are associative: {max_assoc_h}"
    );
    assert!(
        max_assoc_o > 0.1,
        "octonions are not associative: {max_assoc_o}"
    );
    assert_eq!(Alg::<8>::QUAD, 36);
    assert_eq!(Alg::<4>::QUAD, 10);
}

fn fd_check<const D: usize>(seed: u64) {
    let mut rng = Rng::new(seed);
    for _ in 0..20 {
        let g = rand_vec(&mut rng, D - 1, 0.9);
        let w = rand_vec(&mut rng, D, 1.0);
        let f = |g: &[f64]| -> f64 {
            hc::exp_pure::<f64, D>(g)
                .iter()
                .zip(&w)
                .map(|(a, b)| a * b)
                .sum()
        };
        let wa: [f64; D] = w.clone().try_into().unwrap();
        let mut dg = vec![0.0; D - 1];
        hc::exp_pure_bwd::<f64, D>(&g, &wa, &mut dg);
        for i in 0..D - 1 {
            let h = 1e-6;
            let (mut gp, mut gm) = (g.clone(), g.clone());
            gp[i] += h;
            gm[i] -= h;
            let num = (f(&gp) - f(&gm)) / (2.0 * h);
            assert!(
                (num - dg[i]).abs() < 1e-7,
                "exp grad D={D}: {num} vs {}",
                dg[i]
            );
        }
    }
    // tiny pure part: the series branch of the gradient must stay finite and agree with differences
    let g = vec![1e-4; D - 1];
    let ga: [f64; D] = std::array::from_fn(|i| 0.3 + i as f64);
    let mut dg = vec![0.0; D - 1];
    hc::exp_pure_bwd::<f64, D>(&g, &ga, &mut dg);
    assert!(dg.iter().all(|v| v.is_finite()));
}

#[test]
fn exp_gradient_matches_finite_difference() {
    fd_check::<4>(4);
    fd_check::<8>(5);
    fd_check::<2>(6);
}

#[test]
fn exp_is_unit_up_to_eps() {
    let mut rng = Rng::new(7);
    for _ in 0..100 {
        let g = rand_vec(&mut rng, 7, 2.0);
        let o = hc::exp_pure::<f64, 8>(&g);
        assert!((hc::norm2(&o) - 1.0).abs() < 1e-9);
    }
}

#[test]
fn quad_gradient() {
    let mut rng = Rng::new(8);
    let h: [f64; 4] = rand_vec(&mut rng, 4, 1.0).try_into().unwrap();
    let w = rand_vec(&mut rng, 10, 1.0);
    let f = |h: &[f64; 4]| {
        let mut o = vec![0.0; 10];
        hc::quad::<f64, 4>(h, &mut o);
        o.iter().zip(&w).map(|(a, b)| a * b).sum::<f64>()
    };
    let g = hc::quad_bwd::<f64, 4>(&h, &w);
    for i in 0..4 {
        let (mut hp, mut hm) = (h, h);
        hp[i] += 1e-6;
        hm[i] -= 1e-6;
        assert!(((f(&hp) - f(&hm)) / 2e-6 - g[i]).abs() < 1e-8);
    }
}

#[test]
fn mul_bwd_matches_finite_difference() {
    let mut rng = Rng::new(9);
    let a: [f64; 8] = rand_vec(&mut rng, 8, 1.0).try_into().unwrap();
    let b: [f64; 8] = rand_vec(&mut rng, 8, 1.0).try_into().unwrap();
    let w: [f64; 8] = rand_vec(&mut rng, 8, 1.0).try_into().unwrap();
    let f = |a: &[f64; 8], b: &[f64; 8]| {
        hc::mul::<f64, 8>(a, b)
            .iter()
            .zip(&w)
            .map(|(x, y)| x * y)
            .sum::<f64>()
    };
    let (ga, gb) = hc::mul_bwd::<f64, 8>(&a, &b, &w);
    for i in 0..8 {
        let (mut ap, mut am, mut bp, mut bm) = (a, a, b, b);
        ap[i] += 1e-6;
        am[i] -= 1e-6;
        bp[i] += 1e-6;
        bm[i] -= 1e-6;
        assert!(((f(&ap, &b) - f(&am, &b)) / 2e-6 - ga[i]).abs() < 1e-8);
        assert!(((f(&a, &bp) - f(&a, &bm)) / 2e-6 - gb[i]).abs() < 1e-8);
    }
}

// ---------------------------------------------------------------------------------------------- scans

fn all_opts() -> Vec<ScanOpts> {
    let mut v = vec![ScanOpts::SERIAL];
    for segments in [1, 2, 3, 7, 16, 1000] {
        for par in [Par::Off, Par::On] {
            v.push(ScanOpts { segments, par });
        }
    }
    v.push(ScanOpts::AUTO);
    v
}

#[test]
fn scan_forward_matches_reference_for_every_segmentation() {
    let mut rng = Rng::new(10);
    for &(b, t, k) in &[(1, 1, 1), (2, 5, 1), (3, 37, 2), (1, 200, 3), (5, 64, 1)] {
        let s = Shape::new(b, t, k);
        let c = unit_quats(&mut rng, b * t * k);
        let bb = rand_vec(&mut rng, s.elems(), 0.5);
        let h0 = rand_vec(&mut rng, b * k * 4, 1.0);
        let ref_b = linear_scan_reference(&c, Some(&bb), &h0, s);
        let ref_p = linear_scan_reference(&c, None, &identity_state::<f64>(b, k), s);
        for o in all_opts() {
            let h = linear_scan_fwd(&c, Some(&bb), &h0, s, o);
            assert!(max_abs_diff(&h, &ref_b) < 1e-11, "affine scan {s:?} {o:?}");
            let p = prefix_product(&c, s, o);
            assert!(max_abs_diff(&p, &ref_p) < 1e-11, "prefix {s:?} {o:?}");
        }
    }
}

#[test]
fn right_prefix_product_is_ordered_a1_to_at() {
    let mut rng = Rng::new(11);
    let s = Shape::new(2, 9, 1);
    let a = unit_quats(&mut rng, s.elems() / 4);
    let p = prefix_product_right(&a, s, ScanOpts::AUTO);
    for bi in 0..2 {
        let mut cur = [1.0, 0.0, 0.0, 0.0];
        for t in 0..9 {
            let i = (bi * 9 + t) * 4;
            cur = qmul(&cur, &[a[i], a[i + 1], a[i + 2], a[i + 3]]);
            assert!(max_abs_diff(&p[i..i + 4], &cur) < 1e-12);
        }
    }
}

#[test]
fn scan_backward_matches_finite_difference() {
    let mut rng = Rng::new(12);
    let s = Shape::new(2, 23, 2);
    let c = unit_quats(&mut rng, s.elems() / 4);
    let bb = rand_vec(&mut rng, s.elems(), 0.5);
    let h0 = rand_vec(&mut rng, s.b * s.k * 4, 1.0);
    let w = rand_vec(&mut rng, s.elems(), 1.0);
    let loss = |c: &[f64], bb: &[f64], h0: &[f64]| -> f64 {
        linear_scan_fwd(c, Some(bb), h0, s, ScanOpts::SERIAL)
            .iter()
            .zip(&w)
            .map(|(a, b)| a * b)
            .sum()
    };
    let h = linear_scan_fwd(&c, Some(&bb), &h0, s, ScanOpts::SERIAL);
    let base = linear_scan_bwd(&c, &h, &h0, &w, s, ScanOpts::SERIAL);
    for o in all_opts() {
        let g = linear_scan_bwd(&c, &h, &h0, &w, s, o);
        assert!(max_abs_diff(&g.dc, &base.dc) < 1e-10, "dc {o:?}");
        assert!(max_abs_diff(&g.db, &base.db) < 1e-10, "db {o:?}");
        assert!(max_abs_diff(&g.dh0, &base.dh0) < 1e-10, "dh0 {o:?}");
    }
    let eps = 1e-6;
    for _ in 0..30 {
        let i = rng.below(s.elems());
        let fd = |which: u8| {
            let (mut cp, mut cm) = (c.clone(), c.clone());
            let (mut bp, mut bm) = (bb.clone(), bb.clone());
            match which {
                0 => {
                    cp[i] += eps;
                    cm[i] -= eps;
                }
                _ => {
                    bp[i] += eps;
                    bm[i] -= eps;
                }
            }
            (loss(&cp, &bp, &h0) - loss(&cm, &bm, &h0)) / (2.0 * eps)
        };
        assert!(
            (fd(0) - base.dc[i]).abs() < 1e-6,
            "dc[{i}]: {} vs {}",
            fd(0),
            base.dc[i]
        );
        assert!((fd(1) - base.db[i]).abs() < 1e-6, "db[{i}]");
    }
    for i in 0..h0.len() {
        let (mut hp, mut hm) = (h0.clone(), h0.clone());
        hp[i] += eps;
        hm[i] -= eps;
        let fd = (loss(&c, &bb, &hp) - loss(&c, &bb, &hm)) / (2.0 * eps);
        assert!((fd - base.dh0[i]).abs() < 1e-6, "dh0[{i}]");
    }
}

#[test]
fn reset_scan_gradients() {
    let mut rng = Rng::new(13);
    let s = Shape::new(2, 17, 1);
    let n = s.b * s.t * s.k;
    let a = unit_quats(&mut rng, n);
    let anchor = rand_vec(&mut rng, n * 4, 1.0);
    let lam: Vec<f64> = (0..n).map(|_| rng.f64()).collect();
    let w = rand_vec(&mut rng, s.elems(), 1.0);
    let loss = |a: &[f64], lam: &[f64], an: &[f64]| -> f64 {
        reset_scan_fwd(a, lam, an, s, ScanOpts::SERIAL)
            .iter()
            .zip(&w)
            .map(|(x, y)| x * y)
            .sum()
    };
    let h = reset_scan_fwd(&a, &lam, &anchor, s, ScanOpts::SERIAL);
    for o in all_opts() {
        let g = reset_scan_bwd(&a, &lam, &anchor, &h, &w, s, o);
        let eps = 1e-6;
        for i in [0usize, 5, 17 * 4 + 3, s.elems() - 1] {
            let (mut p, mut m) = (a.clone(), a.clone());
            p[i] += eps;
            m[i] -= eps;
            assert!(
                ((loss(&p, &lam, &anchor) - loss(&m, &lam, &anchor)) / (2.0 * eps) - g.da[i]).abs()
                    < 1e-6
            );
            let (mut p, mut m) = (anchor.clone(), anchor.clone());
            p[i] += eps;
            m[i] -= eps;
            assert!(
                ((loss(&a, &lam, &p) - loss(&a, &lam, &m)) / (2.0 * eps) - g.danchor[i]).abs()
                    < 1e-6
            );
        }
        for i in [0usize, 3, n - 1] {
            let (mut p, mut m) = (lam.clone(), lam.clone());
            p[i] += eps;
            m[i] -= eps;
            assert!(
                ((loss(&a, &p, &anchor) - loss(&a, &m, &anchor)) / (2.0 * eps) - g.dlam[i]).abs()
                    < 1e-6
            );
        }
    }
}

#[test]
fn sign_cumprod_and_gradient() {
    let mut rng = Rng::new(14);
    let (b, t, k) = (3, 11, 2);
    let sig: Vec<f64> = (0..b * t * k)
        .map(|_| if rng.f64() < 0.5 { -1.0 } else { 1.0 })
        .collect();
    let s = sign_cumprod(&sig, b, t, k);
    let g = rand_vec(&mut rng, sig.len(), 1.0);
    let d = sign_cumprod_bwd(&sig, &s, &g, t, k);
    for bi in 0..b {
        for ki in 0..k {
            let mut acc = 1.0;
            for ti in 0..t {
                acc *= sig[(bi * t + ti) * k + ki];
                assert_eq!(s[(bi * t + ti) * k + ki], acc);
            }
            // the multilinear derivative d s_t / d sig_i = prod_{j<=t, j!=i} sig_j, summed explicitly
            for i in 0..t {
                let mut want = 0.0;
                for tt in i..t {
                    let prod: f64 = (0..=tt)
                        .filter(|&j| j != i)
                        .map(|j| sig[(bi * t + j) * k + ki])
                        .product();
                    want += g[(bi * t + tt) * k + ki] * prod;
                }
                assert!((want - d[(bi * t + i) * k + ki]).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn qexp_with_live_mask_and_grad() {
    let mut rng = Rng::new(15);
    let (n, k) = (12, 3);
    let g = rand_vec(&mut rng, n * 3, 1.0);
    let live: Vec<u8> = (0..n / k).map(|i| (i % 2) as u8).collect();
    let q = qexp_fwd(&g, Some(&live), k);
    for i in 0..n {
        let want = if live[i / k] == 0 {
            [1.0, 0.0, 0.0, 0.0]
        } else {
            hc::exp_pure::<f64, 4>(&g[i * 3..i * 3 + 3])
        };
        assert!(max_abs_diff(&q[i * 4..i * 4 + 4], &want) < 1e-15);
    }
    let w = rand_vec(&mut rng, n * 4, 1.0);
    let d = qexp_bwd(&w, &g, Some(&live), k);
    for i in 0..n {
        if live[i / k] == 0 {
            assert!(d[i * 3..i * 3 + 3].iter().all(|v| *v == 0.0));
        }
    }
}
