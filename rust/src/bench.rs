//! Throughput benchmarks behind `hw bench`.  Everything is wall-clock, median over repeated runs, and measured on the
//! same shapes and the same training step (forward + loss + backward + gradient clipping + AdamW) as
//! `bench_hyperworld_cuda.py`, so the numbers can be put in one table with the PyTorch CPU / CUDA results.

use crate::model::{Cfg, HwSeq, Mode};
use crate::real::Real;
use crate::rng::Rng;
use crate::scan::*;
use crate::train::{AdamW, train_step};
use crate::word::parse_task;
use serde_json::{Value, json};
use std::time::Instant;

pub struct BenchOpts {
    pub quick: bool,
    /// Seconds of measurement per entry (at least 5 samples are always taken).
    pub budget: f64,
    pub sections: Vec<String>,
    pub scaling_threads: Vec<usize>,
}

impl Default for BenchOpts {
    fn default() -> Self {
        BenchOpts {
            quick: false,
            budget: 0.5,
            sections: Vec::new(),
            scaling_threads: vec![1, 2, 4, 8, 12, 16, 24],
        }
    }
}

impl BenchOpts {
    fn has(&self, s: &str) -> bool {
        self.sections.is_empty() || self.sections.iter().any(|x| x == s)
    }
}

pub struct Timing {
    pub median: f64,
    pub min: f64,
    pub p90: f64,
    pub n: usize,
}

impl Timing {
    pub fn json(&self) -> Value {
        json!({"median_ms": self.median * 1e3, "min_ms": self.min * 1e3, "p90_ms": self.p90 * 1e3, "n": self.n})
    }
}

/// One warm-up call, then calls until `budget` seconds have passed (but at least 5 and at most 10x the budget).
pub fn time_it(mut f: impl FnMut(), budget: f64) -> Timing {
    f();
    let mut ts: Vec<f64> = Vec::new();
    let start = Instant::now();
    loop {
        let t = Instant::now();
        f();
        ts.push(t.elapsed().as_secs_f64());
        let el = start.elapsed().as_secs_f64();
        if (ts.len() >= 5 && el >= budget)
            || el >= 10.0 * budget.max(0.1) && ts.len() >= 3
            || ts.len() >= 100_000
        {
            break;
        }
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = ts.len();
    Timing {
        median: ts[n / 2],
        min: ts[0],
        p90: ts[(n * 9 / 10).min(n - 1)],
        n,
    }
}

fn units<R: Real>(s: Shape, seed: u64) -> Vec<R> {
    let mut rng = Rng::new(seed);
    let g: Vec<R> = (0..s.b * s.t * s.k * 3)
        .map(|_| R::from_f64(rng.normal() * 1.3))
        .collect();
    qexp_fwd(&g, None, s.k)
}

fn with_threads<T: Send>(n: Option<usize>, f: impl FnOnce() -> T + Send) -> T {
    match n {
        None => f(),
        Some(n) => rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .expect("thread pool")
            .install(f),
    }
}

fn prim_row(
    op: &str,
    dtype: &str,
    variant: &str,
    s: Shape,
    fwd: &Timing,
    fwdbwd: &Timing,
) -> Value {
    let n = (s.b * s.t * s.k) as f64;
    json!({
        "op": op, "dtype": dtype, "variant": variant, "B": s.b, "T": s.t, "K": s.k, "lanes": s.lanes(),
        "fwd": fwd.json(), "fwdbwd": fwdbwd.json(),
        "fwd_mquat_per_s": n / fwd.median / 1e6, "fwdbwd_mquat_per_s": n / fwdbwd.median / 1e6,
    })
}

/// prefix_product, reset_scan and exp+quad on one shape, forward and forward+backward.
pub fn primitives<R: Real>(
    s: Shape,
    dtype: &str,
    budget: f64,
    variants: &[(&str, ScanOpts)],
) -> Vec<Value> {
    let a = units::<R>(s, 0);
    let anchor = units::<R>(s, 1);
    let mut rng = Rng::new(2);
    let lam: Vec<R> = (0..s.b * s.t * s.k)
        .map(|_| R::from_f64(1.0 / (1.0 + (-rng.normal()).exp())))
        .collect();
    let g3: Vec<R> = (0..s.b * s.t * s.k * 3)
        .map(|_| R::from_f64(rng.normal() * 1.3))
        .collect();
    let ident = identity_state::<R>(s.b, s.k);
    let ones = vec![R::ONE; a.len()];
    let mut rows = Vec::new();
    for &(vname, opts) in variants {
        let fwd = time_it(
            || drop(std::hint::black_box(prefix_product(&a, s, opts))),
            budget,
        );
        let both = time_it(
            || {
                let h = prefix_product(&a, s, opts);
                drop(std::hint::black_box(linear_scan_bwd(
                    &a, &h, &ident, &ones, s, opts,
                )));
            },
            budget,
        );
        rows.push(prim_row("prefix_product", dtype, vname, s, &fwd, &both));
        let fwd = time_it(
            || {
                drop(std::hint::black_box(reset_scan_fwd(
                    &a, &lam, &anchor, s, opts,
                )))
            },
            budget,
        );
        let both = time_it(
            || {
                let h = reset_scan_fwd(&a, &lam, &anchor, s, opts);
                drop(std::hint::black_box(reset_scan_bwd(
                    &a, &lam, &anchor, &h, &ones, s, opts,
                )));
            },
            budget,
        );
        rows.push(prim_row("reset_scan", dtype, vname, s, &fwd, &both));
    }
    let fwd = time_it(
        || drop(std::hint::black_box(quad_fwd(&qexp_fwd(&g3, None, s.k)))),
        budget,
    );
    let gf = vec![R::ONE; s.b * s.t * s.k * 10];
    let both = time_it(
        || {
            let q = qexp_fwd(&g3, None, s.k);
            let f = quad_fwd(&q);
            let dq = quad_bwd(&gf, &q);
            drop(std::hint::black_box((f, qexp_bwd(&dq, &g3, None, s.k))));
        },
        budget,
    );
    rows.push(prim_row("exp+quad", dtype, "auto", s, &fwd, &both));
    rows
}

/// Median time of one training step of `HwSeq<R, D>` on a full-length (no padding) batch of the S5_8 word problem.
pub fn model_time<R: Real, const D: usize>(
    ks: usize,
    kq: usize,
    b: usize,
    t: usize,
    mode: Mode,
    budget: f64,
) -> Timing {
    let wp = parse_task("S5_8");
    let batch = wp.sample(b, t, t, &mut Rng::new(123));
    let mut model = HwSeq::<R, D>::new(
        Cfg {
            v: wp.vocab(),
            c: wp.n(),
            ks,
            kq,
            init_scale: 1.0,
        },
        0,
    );
    let mut opt = AdamW::<R>::new(model.n_params());
    time_it(
        || _ = std::hint::black_box(train_step(&mut model, &mut opt, &batch, mode, 1e-2, 1.0)),
        budget,
    )
}

pub fn model_row(
    dim: usize,
    dtype: &str,
    ks: usize,
    kq: usize,
    b: usize,
    t: usize,
    mode: Mode,
    budget: f64,
) -> Value {
    let tm = match (dim, dtype) {
        (4, "f32") => model_time::<f32, 4>(ks, kq, b, t, mode, budget),
        (4, "f64") => model_time::<f64, 4>(ks, kq, b, t, mode, budget),
        (8, "f32") => model_time::<f32, 8>(ks, kq, b, t, mode, budget),
        (8, "f64") => model_time::<f64, 8>(ks, kq, b, t, mode, budget),
        _ => panic!("dim must be 4 or 8 and dtype f32 or f64"),
    };
    let name = format!(
        "{}[{},K={kq}] B={b} T={t}",
        if dim == 8 {
            "OctoWorldSeq"
        } else {
            "HyperWorldSeq"
        },
        if ks > 0 { "R+H" } else { "H" }
    );
    json!({
        "config": name, "dim": dim, "dtype": dtype, "mode": format!("{mode:?}").to_lowercase(), "ks": ks, "kq": kq, "B": b, "T": t,
        "step": tm.json(), "tokens_per_s": (b * t) as f64 / tm.median,
        "threads": rayon::current_num_threads(),
    })
}

pub fn environment() -> Value {
    json!({
        "crate": env!("CARGO_PKG_VERSION"),
        "logical_cpus": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        "rayon_threads": rayon::current_num_threads(),
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "target_features": {
            "sse2": cfg!(target_feature = "sse2"), "avx": cfg!(target_feature = "avx"), "avx2": cfg!(target_feature = "avx2"),
            "fma": cfg!(target_feature = "fma"), "avx512f": cfg!(target_feature = "avx512f"),
        },
        "debug_assertions": cfg!(debug_assertions),
    })
}

pub const PRIMITIVE_SHAPES: [(usize, usize, usize); 8] = [
    (256, 40, 1),
    (512, 1000, 1),
    (16, 256, 8),
    (32, 256, 8),
    (64, 256, 32),
    (64, 1000, 32),
    (4, 8192, 8),
    (1, 16384, 64),
];

/// (dim, ks, kq, B, T): the three quaternion configurations of the CUDA report plus two octonion ones.
pub const MODEL_CONFIGS: [(usize, usize, usize, usize, usize); 5] = [
    (4, 1, 1, 256, 40),
    (4, 1, 1, 256, 256),
    (4, 1, 32, 64, 256),
    (8, 1, 1, 256, 40),
    (8, 1, 4, 64, 256),
];

/// The full workload of `run_symmetry_in_time.py::e5_horizon` (4 error sizes x 3 noise models, 24 trials, horizon up
/// to 40 (r/c)^2 capped at 40000 steps).  `hw verify` runs a reduced version of it; this one is the like-for-like timing.
pub fn toolkit_e5() -> Value {
    let g = crate::qubit::clifford_group();
    let r = crate::qubit::chord_radius(&g);
    let t0 = Instant::now();
    let mut rows = Vec::new();
    for eps in [0.01, 0.02, 0.04, 0.08] {
        let c = crate::qubit::chord_per_gate(eps);
        let t_max = (40.0 * (r / c).powi(2)).min(40000.0) as usize;
        let mut row = json!({"eps_rad": eps, "bound_T_star": r / c, "T_max": t_max});
        for (name, noise, repeat) in [
            ("random_iid", crate::qubit::Noise::Iid, None),
            (
                "random_coherent_z",
                crate::qubit::Noise::Coherent([0.0, 0.0, 1.0]),
                None,
            ),
            (
                "worst_case_S_power_coherent",
                crate::qubit::Noise::Coherent([0.0, 0.0, 1.0]),
                Some("S"),
            ),
        ] {
            let h = crate::qubit::horizon(&g, eps, t_max, 24, noise, 1, repeat);
            row[name] = json!({
                "median_first_failure": h.median_first_failure,
                "min_first_failure": h.min_first_failure,
                "max_err_over_bound": h.max_err_over_bound,
                "fraction_never_failed": h.fraction_never_failed,
            });
        }
        rows.push(row);
    }
    json!({"experiment": "e5", "seconds": t0.elapsed().as_secs_f64(), "rows": rows})
}

pub fn run(o: &BenchOpts) -> Value {
    let mut out = json!({"env": environment()});
    let shapes: Vec<_> = if o.quick {
        PRIMITIVE_SHAPES[..3].to_vec()
    } else {
        PRIMITIVE_SHAPES.to_vec()
    };
    let configs: Vec<_> = if o.quick {
        MODEL_CONFIGS[..1].to_vec()
    } else {
        MODEL_CONFIGS.to_vec()
    };
    let both = [("serial", ScanOpts::SERIAL), ("auto", ScanOpts::AUTO)];

    if o.has("primitives") {
        let mut rows = Vec::new();
        for &(b, t, k) in &shapes {
            let s = Shape::new(b, t, k);
            rows.extend(primitives::<f32>(s, "f32", o.budget, &both));
            rows.extend(primitives::<f64>(s, "f64", o.budget, &both));
            eprintln!("primitives B={b} T={t} K={k} done");
        }
        out["primitives"] = Value::Array(rows);
    }
    if o.has("models") {
        let mut rows = Vec::new();
        for &(dim, ks, kq, b, t) in &configs {
            for dtype in ["f32", "f64"] {
                for mode in [Mode::Last, Mode::Dense] {
                    if o.quick && dtype == "f64" {
                        continue;
                    }
                    let r = model_row(dim, dtype, ks, kq, b, t, mode, o.budget);
                    eprintln!(
                        "{} {} {}: {:.0} tok/s",
                        r["config"],
                        dtype,
                        r["mode"],
                        r["tokens_per_s"].as_f64().unwrap_or(0.0)
                    );
                    rows.push(r);
                }
            }
        }
        out["models"] = Value::Array(rows);
    }
    if o.has("scaling") && !o.quick {
        let avail = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let mut rows = Vec::new();
        for &n in o.scaling_threads.iter().filter(|&&n| n <= avail) {
            let r = with_threads(Some(n), || {
                let mut v = Vec::new();
                for &(dim, ks, kq, b, t) in &MODEL_CONFIGS[1..3] {
                    v.push(model_row(dim, "f32", ks, kq, b, t, Mode::Last, o.budget));
                }
                for &(b, t, k) in &[(4usize, 8192usize, 8usize), (1, 16384, 64)] {
                    let rows = primitives::<f32>(
                        Shape::new(b, t, k),
                        "f32",
                        o.budget,
                        &[("auto", ScanOpts::AUTO)],
                    );
                    v.extend(rows.into_iter().filter(|r| r["op"] == "prefix_product"));
                }
                v
            });
            eprintln!("scaling threads={n} done");
            rows.push(json!({"threads": n, "rows": r}));
        }
        out["scaling"] = Value::Array(rows);
    }
    if o.has("toolkit") && !o.quick {
        out["toolkit_e5"] = toolkit_e5();
    }
    out
}
