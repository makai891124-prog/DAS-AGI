//! Parallel instance training: K independent networks, each on its own OS thread inside a private rayon pool.
//!
//! Instances share nothing (no pool, no allocator state, no RNG), so an instance's result is a function of its own
//! `(config, seed)` alone: it is bit-identical whether it trains alone or next to K-1 others (`h9` checks this). That is what
//! lets many small cell networks (seeds, restarts, populations) run side by side, trading intra-op parallelism (many threads
//! on one small GEMM, which scales badly) for instance parallelism (one thread per instance, which scales much better but not
//! linearly: measured 4-6x aggregate tokens/s for K=24 against one 24-thread instance on a small cell, ~12x on the word
//! problems, and only 1.95x for the full-size model; the cause of the last one (memory traffic, the hybrid 8 P-core + 8
//! E-core / 24-thread layout, GEMM tile size) was not isolated).

use super::bench::peak_rss_bytes;
use super::gemm::Mat;
use super::model::{Cfg, H2Q, Memory, Ws};
use crate::rng::Rng;
use crate::train::{AdamW, clip_grad_norm};
use serde_json::{Value, json};
use std::sync::Barrier;
use std::time::Instant;

/// Runs `f(0..k)` on `k` OS threads, instance `i` inside a private pool of `threads` workers.
/// Returns the results in instance order and the wall time from the common start (after all pools exist) to the last finish.
pub fn run_isolated<T: Send>(
    k: usize,
    threads: usize,
    f: impl Fn(usize) -> T + Sync,
) -> (Vec<T>, f64) {
    let barrier = Barrier::new(k);
    let f = &f;
    let timed: Vec<(T, Instant, Instant)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..k)
            .map(|i| {
                let barrier = &barrier;
                s.spawn(move || {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .expect("thread pool");
                    barrier.wait();
                    let start = Instant::now();
                    let r = pool.install(|| f(i));
                    (r, start, Instant::now())
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("instance thread panicked"))
            .collect()
    });
    let start = timed
        .iter()
        .map(|t| t.1)
        .min()
        .expect("at least one instance");
    let end = timed
        .iter()
        .map(|t| t.2)
        .max()
        .expect("at least one instance");
    (
        timed.into_iter().map(|t| t.0).collect(),
        end.duration_since(start).as_secs_f64(),
    )
}

/// Aggregate training throughput of `k` simultaneous LM instances (random byte batches; the cost of a step does not depend
/// on the data), `threads` workers each. Warm-up steps are untimed; the timed phase starts together on all instances.
pub fn lm_throughput<R: Mat>(
    cfg: &Cfg,
    batch: usize,
    k: usize,
    threads: usize,
    mem: Memory,
    warm: usize,
    steps: usize,
) -> Value {
    let phase = Barrier::new(k);
    let (secs, _) = run_isolated(k, threads, |i| {
        let mut m = H2Q::<R>::new(cfg.clone(), 100 + i as u64);
        let mut opt = AdamW::<R>::new(m.n_params());
        let mut grad = vec![R::ZERO; m.n_params()];
        let mut ws = Ws::<R>::new(cfg, batch, cfg.seq);
        let mut rng = Rng::fork(7, i as u64);
        let mut step = |m: &mut H2Q<R>| {
            let x: Vec<u8> = (0..batch * cfg.seq)
                .map(|_| rng.below(cfg.vocab) as u8)
                .collect();
            let y: Vec<u8> = (0..batch * cfg.seq)
                .map(|_| rng.below(cfg.vocab) as u8)
                .collect();
            m.loss_grad(&x, &y, batch, cfg.seq, mem, &mut grad, &mut ws);
            clip_grad_norm(&mut grad, 1.0);
            let mut p = std::mem::take(&mut m.p);
            opt.step(&mut p, &grad, 1e-4);
            m.p = p;
        };
        for _ in 0..warm {
            step(&mut m);
        }
        phase.wait();
        let t0 = Instant::now();
        for _ in 0..steps {
            step(&mut m);
        }
        t0.elapsed().as_secs_f64()
    });
    let wall = secs.iter().cloned().fold(0.0f64, f64::max);
    let tokens = (k * steps * batch * cfg.seq) as f64;
    let params = H2Q::<R>::new(cfg.clone(), 0).n_params();
    json!({
        "instances": k,
        "threads_per_instance": threads,
        "threads_total": k * threads,
        "params_per_instance": params,
        "batch": batch,
        "seq": cfg.seq,
        "steps": steps,
        "wall_s": wall,
        "ms_per_step_slowest_instance": wall / steps as f64 * 1e3,
        "tokens_per_s_aggregate": tokens / wall,
        "tokens_per_s_per_instance": tokens / wall / k as f64,
        "peak_rss_mb": peak_rss_bytes().map(|b| b as f64 / 1e6),
    })
}
