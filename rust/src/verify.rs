//! Self-verification suite behind `hw verify`.
//!
//! Every check re-derives one claim of the Python experiments (`run_symmetry_in_time.py`, e1-e8) with the exact finite
//! group machinery of this crate and reports pass/fail, the measured numbers and the wall time.  The numbers recorded in
//! `reports/symmetry_in_time_20261201/results/sit_results.json` are the reference; the checks that depend on random
//! sampling use the tolerances stated next to them, the deterministic ones (group tables, certificates, net sizes,
//! coherent-noise chunk counts) must match exactly.

use crate::group::*;
use crate::qubit::*;
use crate::rng::Rng;
use crate::scan::{ScanOpts, qmul};
use crate::word::*;
use serde::Serialize;
use std::collections::BTreeMap;
use std::time::Instant;

#[derive(Clone, Debug, Serialize)]
pub struct Check {
    pub experiment: String,
    pub name: String,
    pub pass: bool,
    pub detail: String,
    pub values: BTreeMap<String, f64>,
    pub seconds: f64,
}

type Outcome = (bool, String, BTreeMap<String, f64>);

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

fn vals<const N: usize>(kv: [(&str, f64); N]) -> BTreeMap<String, f64> {
    kv.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
}

fn run(out: &mut Vec<Check>, experiment: &str, name: &str, f: impl FnOnce() -> Outcome) {
    let t = Instant::now();
    let (pass, detail, values) = f();
    out.push(Check {
        experiment: experiment.to_string(),
        name: name.to_string(),
        pass,
        detail,
        values,
        seconds: t.elapsed().as_secs_f64(),
    });
}

/// Runs all checks; `only` restricts to one experiment tag (`"e1"`, ..., `"e8"`).
pub fn run_all(only: Option<&str>) -> Vec<Check> {
    let mut out = Vec::new();
    let want = |e: &str| only.is_none_or(|o| o == e);
    if want("e1") {
        e1(&mut out);
    }
    if want("e2") {
        e2(&mut out);
    }
    if want("e3") {
        e3(&mut out);
    }
    if want("e4") {
        e4(&mut out);
    }
    if want("e5") {
        e5(&mut out);
    }
    if want("e6") {
        e6(&mut out);
    }
    if want("e7") {
        e7(&mut out);
    }
    if want("e8") {
        e8(&mut out);
    }
    out
}

fn e1(out: &mut Vec<Check>) {
    // (name, order, center, derived length, perfect, involutions, classes, min readout dist, min rotation deg)
    let want = [
        ("Q8", 8, 2, 2, false, 1, 4, std::f64::consts::SQRT_2, 180.0),
        ("2T", 24, 2, 3, false, 1, 12, 0.866025, 120.0),
        ("2O", 48, 2, 4, false, 1, 24, 0.790569, 90.0),
        ("2I", 120, 2, -1, true, 1, 60, 0.587785, 72.0),
        ("Dic6", 24, 2, 2, false, 1, 12, 0.559017, 60.0),
    ];
    for (name, order, center, dl, perfect, invol, classes, rd, ang) in want {
        run(
            out,
            "e1",
            &format!("binary group {name}: order, centre, derived series, readout margin"),
            || {
                let g = binary_group(name);
                let m = readout_margin(&g);
                let involutions = g.orders().iter().filter(|&&o| o == 2).count();
                let ok = g.order() == order
                    && !g.is_abelian()
                    && g.center_order() == center
                    && g.derived_series_lengths() == (dl, perfect)
                    && involutions == invol
                    && m.classes == classes
                    && close(m.min_readout_dist, rd, 1e-6)
                    && close(m.min_rotation_angle_deg, ang, 1e-6);
                (
                    ok,
                    format!(
                        "order {} centre {} derived {:?} classes {} readout {:.6} rotation {:.1} deg",
                        g.order(),
                        g.center_order(),
                        g.derived_series_lengths(),
                        m.classes,
                        m.min_readout_dist,
                        m.min_rotation_angle_deg
                    ),
                    vals([
                        ("order", g.order() as f64),
                        ("classes", m.classes as f64),
                        ("min_readout_dist", m.min_readout_dist),
                    ]),
                )
            },
        );
    }
    run(
        out,
        "e1",
        "2I group axioms (inverse, identity, associativity on a lattice of triples)",
        || {
            let g = binary_group("2I");
            let n = g.order();
            let mut ok = n == 120;
            for a in 0..n {
                ok &= g.m(a, g.inv[a]) == g.one && g.m(g.one, a) == a;
                for b in (0..n).step_by(7) {
                    for c in (0..n).step_by(11) {
                        ok &= g.m(g.m(a, b), c) == g.m(a, g.m(b, c));
                    }
                }
            }
            (ok, format!("order {n}"), vals([("order", n as f64)]))
        },
    );
}

fn e2(out: &mut Vec<Check>) {
    run(
        out,
        "e2",
        "A5 -> 2I/{+-1}: isomorphism exists, is onto, is a projective homomorphism",
        || {
            let l = A5Lift::new();
            let classes: std::collections::HashSet<_> = l.iso.values().collect();
            let mut viol = 0usize;
            for a in l.iso.keys() {
                for b in l.iso.keys() {
                    let ia = l.g.index_of(&l.lift(a));
                    let ib = l.g.index_of(&l.lift(b));
                    viol += (l.quot.cid[l.g.m(ia, ib)] != l.iso[&pcompose(a, b)]) as usize;
                }
            }
            let lifts: Vec<usize> = l.iso.keys().map(|p| l.g.index_of(&l.lift(p))).collect();
            let closure = l.g.subgroup_closure(lifts).len();
            let ok = l.iso.len() == 60 && classes.len() == 60 && viol == 0 && closure == 120;
            (
                ok,
                format!(
                    "{} elements, {} classes, {viol} violations, lifts generate order {closure}",
                    l.iso.len(),
                    classes.len()
                ),
                vals([("violations", viol as f64)]),
            )
        },
    );

    let l = A5Lift::new();
    for &n in &[2usize, 4, 8, 16, 32] {
        run(
            out,
            "e2",
            &format!("A5 certificate + exact tracking to T=4000, n_gens={n}"),
            || {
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
                let acc = track_a5(n, &[8, 64, 256, 1000, 4000], 100, n as u64, 0.0);
                let depth_ok = n != 2 || c.max_bfs_depth == 10;
                let ok = (c.reachable_pairs, c.bad_pairs, c.pair_bound) == (120, 0, 7200)
                    && c.exact_all_lengths
                    && depth_ok
                    && acc.iter().all(|&(_, a)| a == 1.0);
                (
                    ok,
                    format!(
                        "reachable pairs {} bad {} bound {} bfs depth {}; accuracy at T=8..4000: {}",
                        c.reachable_pairs,
                        c.bad_pairs,
                        c.pair_bound,
                        c.max_bfs_depth,
                        acc.iter()
                            .map(|x| format!("{:.3}", x.1))
                            .collect::<Vec<_>>()
                            .join("/")
                    ),
                    vals([
                        ("reachable_pairs", c.reachable_pairs as f64),
                        ("bad_pairs", c.bad_pairs as f64),
                        ("acc_T4000", acc[4].1),
                    ]),
                )
            },
        );
    }
    run(
        out,
        "e2",
        "negative control: per-step noise 0.02 destroys tracking (T=8/64/256)",
        || {
            let r = track_a5(2, &[8, 64, 256], 400, 5, 0.02);
            let ok = r[0].1 > 0.97 && r[1].1 > 0.6 && r[1].1 < 0.95 && r[2].1 < 0.5;
            (
                ok,
                format!(
                    "accuracy {:.3}/{:.3}/{:.3} (Python: 1.0/0.795/0.24)",
                    r[0].1, r[1].1, r[2].1
                ),
                vals([
                    ("acc_T8", r[0].1),
                    ("acc_T64", r[1].1),
                    ("acc_T256", r[2].1),
                ]),
            )
        },
    );
    for &n in &[2usize, 8, 32] {
        run(
            out,
            "e2",
            &format!("S5 two-layer network: certificate and exact tracking, n_gens={n}"),
            || {
                let c = s5_certificate(n);
                let m = S5TwoLayer::new(n);
                let mut rng = Rng::new(n as u64);
                let mut worst = 1.0f64;
                for t in [8usize, 64, 256, 1000, 4000] {
                    let words: Vec<Vec<usize>> = (0..100)
                        .map(|_| (0..t).map(|_| rng.below(n)).collect())
                        .collect();
                    worst = worst.min(m.accuracy(&words));
                }
                let ok =
                    (c.reachable_triples, c.bad, c.group_order) == (240, 0, 120) && worst == 1.0;
                (
                    ok,
                    format!(
                        "triples {} bad {} order {} worst accuracy {worst:.3}",
                        c.reachable_triples, c.bad, c.group_order
                    ),
                    vals([("worst_accuracy", worst)]),
                )
            },
        );
    }
    run(
        out,
        "e2",
        "S5 is not a quotient of any binary polyhedral group (no single quaternion channel)",
        || {
            let rows = s5_not_single_quaternion();
            let two_i = rows.iter().find(|r| r.name == "2I");
            let ok = rows.len() == 6
                && rows.iter().all(|r| !r.s5_could_be_quotient)
                && two_i.is_some_and(|r| r.perfect && r.derived_length == -1);
            (
                ok,
                format!("{} groups checked, none has S5 as a quotient", rows.len()),
                vals([("groups", rows.len() as f64)]),
            )
        },
    );
}

fn e3(out: &mut Vec<Check>) {
    run(
        out,
        "e3",
        "commutative (Parikh) channel ceiling for A5 and S5",
        || {
            let c8 = commutative_ceiling("A5", 2, 8, 60000, 8);
            let c = commutative_ceiling("S5", 2, 128, 60000, 128);
            let ok = c8.distinct_parikh_vectors == 9
                && close(c8.in_sample_bayes_upper_bound, 0.173, 0.02)
                && c.held_out_accuracy < 0.05
                && c.chance < 0.01
                && c.in_sample_bayes_upper_bound < 0.06;
            (
                ok,
                format!(
                    "A5 T=8: {} Parikh vectors, Bayes bound {:.3}; S5 T=128: held-out {:.4} (chance {:.4})",
                    c8.distinct_parikh_vectors,
                    c8.in_sample_bayes_upper_bound,
                    c.held_out_accuracy,
                    c.chance
                ),
                vals([
                    ("a5_bayes_bound", c8.in_sample_bayes_upper_bound),
                    ("s5_held_out", c.held_out_accuracy),
                ]),
            )
        },
    );
}

fn e4(out: &mut Vec<Check>) {
    let mut rng = Rng::new(0);
    let q = haar_su2(1000, &mut rng);
    run(
        out,
        "e4",
        "unit quaternion = SU(2): Bloch vector agrees with the matrix picture",
        || {
            let err = q[..200]
                .iter()
                .map(|x| {
                    let (a, b) = (bloch_from_matrix(&su2(x)), bloch(x));
                    (0..3).map(|i| (a[i] - b[i]).abs()).fold(0.0, f64::max)
                })
                .fold(0.0, f64::max);
            (
                err < 1e-12,
                format!("max |Bloch(matrix) - Bloch(quaternion)| = {err:.2e}"),
                vals([("max_err", err)]),
            )
        },
    );
    run(
        out,
        "e4",
        "quaternion product = SU(2) matrix product",
        || {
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
            (
                hom < 1e-12,
                format!("max entry error {hom:.2e}"),
                vals([("max_err", hom)]),
            )
        },
    );
    run(
        out,
        "e4",
        "Born rule is sign-invariant and equals (1 + z)/2",
        || {
            let mut ok = true;
            let mut dev = 0.0f64;
            for x in &q {
                let n = [-x[0], -x[1], -x[2], -x[3]];
                ok &= born_p0(x) == born_p0(&n);
                dev = dev.max((born_p0(x) - (1.0 + bloch(x)[2]) / 2.0).abs());
            }
            (
                ok && dev < 1e-12,
                format!("max |P0 - (1+z)/2| = {dev:.2e}"),
                vals([("max_err", dev)]),
            )
        },
    );
    run(
        out,
        "e4",
        "single-qubit Clifford group is the binary octahedral image: order 48, 24 classes, chord radii",
        || {
            let g = clifford_group();
            let r48 = chord_radius(&g);
            let r120 = chord_radius(&binary_group("2I"));
            let ok = g.order() == 48
                && g.classes().1.len() == 24
                && close(r48, 0.3826834323650896, 1e-12)
                && close(r120, 0.30901699437494723, 1e-12);
            (
                ok,
                format!(
                    "order {} classes {} chord radius {r48:.10} (2I: {r120:.10})",
                    g.order(),
                    g.classes().1.len()
                ),
                vals([("chord_radius_clifford", r48), ("chord_radius_2i", r120)]),
            )
        },
    );
}

fn e5(out: &mut Vec<Check>) {
    let g = clifford_group();
    let eps = 0.02;
    let bound_t = chord_radius(&g) / chord_per_gate(eps);
    run(
        out,
        "e5",
        "horizon bound T* = r / chord(eps): worst-case coherent S^k noise saturates it",
        || {
            let worst = horizon(
                &g,
                eps,
                400,
                8,
                Noise::Coherent([0.0, 0.0, 1.0]),
                1,
                Some("S"),
            );
            let ok = close(bound_t, 38.26850268840418, 1e-9)
                && worst.median_first_failure == 40.0
                && worst.max_err_over_bound <= 1.0 + 1e-9
                && worst.max_err_over_bound > 0.999;
            (
                ok,
                format!(
                    "T* = {bound_t:.4}; first failure {} ; max error / bound {:.6}",
                    worst.median_first_failure, worst.max_err_over_bound
                ),
                vals([
                    ("bound_T", bound_t),
                    ("median_first_failure", worst.median_first_failure),
                    ("max_err_over_bound", worst.max_err_over_bound),
                ]),
            )
        },
    );
    run(
        out,
        "e5",
        "horizon bound is never violated by i.i.d. noise (and typical failure is diffusive, >> T*)",
        || {
            let iid = horizon(&g, eps, 6000, 8, Noise::Iid, 1, None);
            let ok = iid.min_first_failure as f64 >= bound_t.floor()
                && iid.max_err_over_bound <= 1.0 + 1e-9
                && iid.median_first_failure > 5.0 * bound_t;
            (
                ok,
                format!(
                    "min first failure {} (>= {}), median {} , max error / bound {:.4}",
                    iid.min_first_failure,
                    bound_t.floor(),
                    iid.median_first_failure,
                    iid.max_err_over_bound
                ),
                vals([
                    ("min_first_failure", iid.min_first_failure as f64),
                    ("median_first_failure", iid.median_first_failure),
                    ("max_err_over_bound", iid.max_err_over_bound),
                ]),
            )
        },
    );
}

fn e6(out: &mut Vec<Check>) {
    let g = clifford_group();
    let eps = 0.02;
    run(
        out,
        "e6",
        "chunk snapping is exact within the theory guarantee (chunk 8/16/32, i.i.d. and worst case)",
        || {
            let mut wrong = 0usize;
            let mut guaranteed = true;
            for chunk in [8usize, 16, 32] {
                for worst in [false, true] {
                    let r = chunk_snap(&g, eps, 1 << 14, 4, chunk, worst, 7);
                    guaranteed &= r.guaranteed_by_theory;
                    wrong += r.wrong_boundaries;
                }
            }
            (
                guaranteed && wrong == 0,
                format!("{wrong} wrong boundaries"),
                vals([("wrong_boundaries", wrong as f64)]),
            )
        },
    );
    run(
        out,
        "e6",
        "coherent-noise chunk counts beyond the guarantee equal the Python counts exactly (T = 2^16, B = 8)",
        || {
            let want = [
                (64usize, 6144usize),
                (128, 2048),
                (256, 1536),
                (512, 768),
                (1024, 384),
                (4096, 0),
            ];
            let mut ok = true;
            let mut got = Vec::new();
            for (chunk, wrong) in want {
                let r = chunk_snap(&g, eps, 1 << 16, 8, chunk, true, 7);
                ok &= r.wrong_boundaries == wrong && !r.guaranteed_by_theory;
                got.push(format!("{chunk}:{}", r.wrong_boundaries));
            }
            let iid = chunk_snap(&g, eps, 1 << 16, 8, 1024, false, 7);
            ok &= iid.wrong_boundaries > 0;
            (
                ok,
                format!(
                    "wrong boundaries per chunk {} ; i.i.d. chunk 1024: {}",
                    got.join(" "),
                    iid.wrong_boundaries
                ),
                vals([("iid_chunk1024_wrong", iid.wrong_boundaries as f64)]),
            )
        },
    );
}

fn e7(out: &mut Vec<Check>) {
    let g = clifford_group();
    let eps = 0.05;
    let f = (1.0 + 2.0 * f64::cos(eps)) / 3.0;
    run(
        out,
        "e7",
        "randomized benchmarking: 2P0 - 1 follows the depolarising decay f^(m+1) (float32 scan)",
        || {
            let p0 = rb_survival::<f32>(&g, eps, 2048, 512, 3, ScanOpts::AUTO);
            let mut worst = 0.0f64;
            for m in [1usize, 2, 4, 8, 16, 32, 64, 128, 256, 512] {
                let z = 2.0 * p0[m - 1] - 1.0;
                worst = worst.max((z - f.powi(m as i32 + 1)).abs());
            }
            (
                worst < 0.03,
                format!("f = {f:.6}; max |measured - theory| over m <= 512 = {worst:.4}"),
                vals([("f", f), ("max_dev", worst)]),
            )
        },
    );
    run(
        out,
        "e7",
        "float32 and float64 scans give the same survival curve",
        || {
            let a = rb_survival::<f64>(&g, eps, 256, 256, 9, ScanOpts::SERIAL);
            let b = rb_survival::<f32>(&g, eps, 256, 256, 9, ScanOpts::AUTO);
            let dev = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max);
            (
                dev < 1e-4,
                format!("max deviation {dev:.2e}"),
                vals([("max_dev", dev)]),
            )
        },
    );
}

fn e8(out: &mut Vec<Check>) {
    let mut cached = None;
    run(
        out,
        "e8",
        "Clifford+T epsilon-net sizes by word length (H, T, Tdg) equal the Python enumeration",
        || {
            let (sizes, net) = eps_net(30, &["H", "T", "Tdg"], 2_500_000);
            let ok = sizes[2..10] == [10, 22, 45, 83, 150, 246, 378, 564]
                && sizes[30] == 884_684
                && net.len() == 884_684;
            let detail = format!("sizes L=2..9 {:?}; L=30: {}", &sizes[2..10], sizes[30]);
            let l30 = sizes[30] as f64;
            cached = Some(net);
            (ok, detail, vals([("size_L30", l30)]))
        },
    );
    run(
        out,
        "e8",
        "nearest-element search over the L=30 net: mean error 1.2-1.75 deg, float32 equals float64",
        || {
            let Some(net) = cached.take() else {
                return (false, "net missing".into(), BTreeMap::new());
            };
            let mut rng = Rng::new(11);
            let targets = haar_su2(400, &mut rng);
            let e = net_error(&NetSoA::<f64>::new(&net), &targets);
            let e32 = net_error(&NetSoA::<f32>::new(&net), &targets);
            let mean = e.iter().sum::<f64>() / e.len() as f64;
            let dev = e
                .iter()
                .zip(&e32)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            (
                mean > 1.2 && mean < 1.75 && dev < 0.05,
                format!(
                    "mean error {mean:.3} deg (Python 1.467); f32/f64 max difference {dev:.4} deg"
                ),
                vals([("mean_error_deg", mean), ("f32_f64_dev_deg", dev)]),
            )
        },
    );
}
