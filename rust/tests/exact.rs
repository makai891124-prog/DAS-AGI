//! The exact toolkit (finite SU(2) subgroups, tracking certificates, qubit dictionary) against the numbers
//! produced by the Python implementation (`reports/symmetry_in_time_20261201/results/sit_results.json`).

use hyperworld::group::*;
use hyperworld::qubit::*;
use hyperworld::rng::Rng;
use hyperworld::scan::{ScanOpts, qmul};
use hyperworld::word::*;

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

#[test]
fn e1_group_table_matches_python() {
    // (name, order, center, derived length, perfect, involutions, classes, min readout dist, min rotation deg)
    let want = [
        ("Q8", 8, 2, 2, false, 1, 4, std::f64::consts::SQRT_2, 180.0),
        ("2T", 24, 2, 3, false, 1, 12, 0.866025, 120.0),
        ("2O", 48, 2, 4, false, 1, 24, 0.790569, 90.0),
        ("2I", 120, 2, -1, true, 1, 60, 0.587785, 72.0),
        ("Dic6", 24, 2, 2, false, 1, 12, 0.559017, 60.0),
    ];
    for (name, order, center, dl, perfect, invol, classes, rd, ang) in want {
        let g = binary_group(name);
        assert_eq!(g.order(), order, "{name}");
        assert!(!g.is_abelian());
        assert_eq!(g.center_order(), center);
        assert_eq!(g.derived_series_lengths(), (dl, perfect), "{name}");
        assert_eq!(g.orders().iter().filter(|&&o| o == 2).count(), invol);
        let m = readout_margin(&g);
        assert_eq!(m.classes, classes);
        assert!(
            close(m.min_readout_dist, rd, 1e-6),
            "{name}: {}",
            m.min_readout_dist
        );
        assert!(close(m.min_rotation_angle_deg, ang, 1e-6));
    }
}

#[test]
fn group_axioms_hold_for_2i() {
    let g = binary_group("2I");
    let n = g.order();
    assert_eq!(n, 120);
    for a in 0..n {
        assert_eq!(g.m(a, g.inv[a]), g.one);
        assert_eq!(g.m(g.one, a), a);
        for b in (0..n).step_by(7) {
            for c in (0..n).step_by(11) {
                assert_eq!(g.m(g.m(a, b), c), g.m(a, g.m(b, c)));
            }
        }
    }
}

#[test]
fn a5_isomorphism_is_found_and_trivial_homomorphism_is_rejected() {
    let l = A5Lift::new();
    assert_eq!(l.iso.len(), 60);
    let classes: std::collections::HashSet<_> = l.iso.values().collect();
    assert_eq!(
        classes.len(),
        60,
        "image must be all of 2I/{{+-1}} (excludes the trivial homomorphism)"
    );
    // projective homomorphism: q(a) q(b) = +-q(ab)
    let mut viol = 0;
    for a in l.iso.keys() {
        for b in l.iso.keys() {
            let ia = l.g.index_of(&l.lift(a));
            let ib = l.g.index_of(&l.lift(b));
            viol += (l.quot.cid[l.g.m(ia, ib)] != l.iso[&pcompose(a, b)]) as usize;
        }
    }
    assert_eq!(viol, 0);
    let lifts: Vec<usize> = l.iso.keys().map(|p| l.g.index_of(&l.lift(p))).collect();
    assert_eq!(l.g.subgroup_closure(lifts).len(), 120);
}

#[test]
fn e2_a5_certificates_and_long_tracking() {
    let l = A5Lift::new();
    for &n in &[2usize, 4, 8, 16, 32] {
        let wp = word_problem("A5", n, 12345);
        let tok_q: Vec<usize> = wp
            .gens
            .iter()
            .map(|&g| l.g.index_of(&l.lift(&wp.elems[g])))
            .collect();
        let pi_class: Vec<usize> = wp.elems.iter().map(|e| l.iso[e]).collect();
        let c = bfs_certificate(
            &l.g,
            &tok_q,
            &wp.gens,
            &wp.mul,
            wp.n(),
            wp.identity,
            |q, p| l.quot.cid[q] == pi_class[p],
        );
        assert_eq!(
            (c.reachable_pairs, c.bad_pairs, c.pair_bound),
            (120, 0, 7200),
            "n={n}"
        );
        assert!(c.exact_all_lengths);
        if n == 2 {
            assert_eq!(
                c.max_bfs_depth, 10,
                "deterministic generators: same BFS depth as Python"
            );
        }
        for (len, acc) in track_a5(n, &[8, 64, 256, 1000, 4000], 100, n as u64, 0.0) {
            assert_eq!(acc, 1.0, "n={n} T={len}");
        }
    }
}

#[test]
fn e2_negative_control_noise_destroys_tracking() {
    // Python: per-step noise 0.02 gives 1.0 / 0.795 / 0.24 at T = 8 / 64 / 256
    let r = track_a5(2, &[8, 64, 256], 400, 5, 0.02);
    assert!(r[0].1 > 0.97);
    assert!(r[1].1 > 0.6 && r[1].1 < 0.95, "{:?}", r);
    assert!(r[2].1 < 0.5, "{:?}", r);
}

#[test]
fn e2_s5_two_layer_is_exact() {
    for &n in &[2usize, 8, 32] {
        let c = s5_certificate(n);
        assert_eq!(
            (c.reachable_triples, c.bad, c.group_order),
            (240, 0, 120),
            "n={n}"
        );
        let m = S5TwoLayer::new(n);
        let mut rng = Rng::new(n as u64);
        for t in [8usize, 64, 256, 1000, 4000] {
            let words: Vec<Vec<usize>> = (0..100)
                .map(|_| (0..t).map(|_| rng.below(n)).collect())
                .collect();
            assert_eq!(m.accuracy(&words), 1.0, "n={n} T={t}");
        }
    }
}

#[test]
fn s5_has_no_single_quaternion_channel() {
    let rows = s5_not_single_quaternion();
    assert_eq!(rows.len(), 6);
    assert!(rows.iter().all(|r| !r.s5_could_be_quotient));
    let two_i = rows.iter().find(|r| r.name == "2I").unwrap();
    assert!(two_i.perfect && two_i.derived_length == -1);
}

#[test]
fn e3_commutative_ceiling() {
    let c8 = commutative_ceiling("A5", 2, 8, 60000, 8);
    assert_eq!(c8.distinct_parikh_vectors, 9);
    assert!(close(c8.in_sample_bayes_upper_bound, 0.173, 0.02), "{c8:?}");
    let c = commutative_ceiling("S5", 2, 128, 60000, 128);
    assert!(c.held_out_accuracy < 0.05 && c.chance < 0.01, "{c:?}");
    // a commutative channel cannot learn the group: far below the exact tracking accuracy of 1.0
    assert!(c.in_sample_bayes_upper_bound < 0.06);
}

#[test]
fn e4_dictionary() {
    let mut rng = Rng::new(0);
    let q = haar_su2(1000, &mut rng);
    let mat_err = q[..200]
        .iter()
        .map(|x| {
            let (a, b) = (bloch_from_matrix(&su2(x)), bloch(x));
            (0..3).map(|i| (a[i] - b[i]).abs()).fold(0.0, f64::max)
        })
        .fold(0.0, f64::max);
    assert!(mat_err < 1e-12, "{mat_err}");
    let mut hom = 0.0f64;
    for (a, b) in q[..200].iter().zip(&q[200..400]) {
        let (l, r) = (su2(&qmul(a, b)), mat_mul(&su2(a), &su2(b)));
        for i in 0..2 {
            for j in 0..2 {
                hom = hom
                    .max((l[i][j].re - r[i][j].re).abs())
                    .max((l[i][j].im - r[i][j].im).abs());
            }
        }
    }
    assert!(hom < 1e-12, "{hom}");
    for x in &q {
        let n = [-x[0], -x[1], -x[2], -x[3]];
        assert_eq!(born_p0(x), born_p0(&n));
        assert!(close(born_p0(x), (1.0 + bloch(x)[2]) / 2.0, 1e-12));
    }
    let g = clifford_group();
    assert_eq!((g.order(), g.classes().1.len()), (48, 24));
    assert!(close(chord_radius(&g), 0.3826834323650896, 1e-12));
    assert!(close(
        chord_radius(&binary_group("2I")),
        0.30901699437494723,
        1e-12
    ));
}

#[test]
fn e5_horizon_bound_is_never_violated_and_worst_case_is_tight() {
    let g = clifford_group();
    let eps = 0.02;
    let r = chord_radius(&g);
    let bound_t = r / chord_per_gate(eps);
    assert!(close(bound_t, 38.26850268840418, 1e-9));
    let worst = horizon(
        &g,
        eps,
        400,
        8,
        Noise::Coherent([0.0, 0.0, 1.0]),
        1,
        Some("S"),
    );
    assert_eq!(worst.median_first_failure, 40.0, "Python: 40");
    assert!(
        worst.max_err_over_bound <= 1.0 + 1e-9,
        "triangle-inequality bound: {worst:?}"
    );
    assert!(
        worst.max_err_over_bound > 0.999,
        "worst case saturates the bound"
    );
    let iid = horizon(&g, eps, 6000, 8, Noise::Iid, 1, None);
    assert!(
        iid.min_first_failure as f64 >= bound_t.floor(),
        "no failure before T*: {iid:?}"
    );
    assert!(iid.max_err_over_bound <= 1.0 + 1e-9);
    assert!(
        iid.median_first_failure > 5.0 * bound_t,
        "random noise is diffusive, far beyond T*: {iid:?}"
    );
}

#[test]
fn e6_chunk_snapping() {
    let g = clifford_group();
    let eps = 0.02;
    for chunk in [8usize, 16, 32] {
        for worst in [false, true] {
            let r = chunk_snap(&g, eps, 1 << 14, 4, chunk, worst, 7);
            assert!(r.guaranteed_by_theory);
            assert_eq!(r.wrong_boundaries, 0, "chunk {chunk} worst={worst}");
        }
    }
    // coherent S^k noise is deterministic, so the Python counts (B = 8, T = 2^16) must be reproduced exactly
    let want = [
        (64usize, 6144usize),
        (128, 2048),
        (256, 1536),
        (512, 768),
        (1024, 384),
        (4096, 0),
    ];
    for (chunk, wrong) in want {
        let r = chunk_snap(&g, eps, 1 << 16, 8, chunk, true, 7);
        assert_eq!(r.wrong_boundaries, wrong, "chunk {chunk}");
        assert!(!r.guaranteed_by_theory);
    }
    let r = chunk_snap(&g, eps, 1 << 16, 8, 1024, false, 7);
    assert!(
        r.wrong_boundaries > 0,
        "iid noise: long chunks break (Python: 390 of 512)"
    );
}

#[test]
fn e7_randomized_benchmarking_matches_depolarising_theory() {
    let g = clifford_group();
    let eps = 0.05;
    let f = (1.0 + 2.0 * f64::cos(eps)) / 3.0;
    let p0 = rb_survival::<f32>(&g, eps, 2048, 512, 3, ScanOpts::AUTO);
    for m in [1usize, 2, 4, 8, 16, 32, 64, 128, 256, 512] {
        let z = 2.0 * p0[m - 1] - 1.0;
        assert!(
            (z - f.powi(m as i32 + 1)).abs() < 0.03,
            "m={m}: {z} vs {}",
            f.powi(m as i32 + 1)
        );
    }
    // f32 scan against the f64 scan on identical inputs
    let a = rb_survival::<f64>(&g, eps, 256, 256, 9, ScanOpts::SERIAL);
    let b = rb_survival::<f32>(&g, eps, 256, 256, 9, ScanOpts::AUTO);
    let dev = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max);
    assert!(dev < 1e-4, "{dev}");
}

#[test]
fn e8_clifford_t_net_sizes_match_python() {
    let (sizes, net) = eps_net(30, &["H", "T", "Tdg"], 2_500_000);
    assert_eq!(&sizes[2..10], &[10, 22, 45, 83, 150, 246, 378, 564]);
    assert_eq!(sizes[30], 884_684, "Python: 884684 elements at length 30");
    assert_eq!(net.len(), 884_684);
    let mut rng = Rng::new(11);
    let targets = haar_su2(400, &mut rng);
    let soa = NetSoA::<f64>::new(&net);
    let e = net_error(&soa, &targets);
    let mean = e.iter().sum::<f64>() / e.len() as f64;
    assert!(
        mean > 1.2 && mean < 1.75,
        "Python mean error at L=30: 1.467 deg, got {mean}"
    );
    let soa32 = NetSoA::<f32>::new(&net);
    let e32 = net_error(&soa32, &targets);
    let dev = e
        .iter()
        .zip(&e32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(
        dev < 0.05,
        "f32 and f64 nearest-element search agree: {dev} deg"
    );
}
