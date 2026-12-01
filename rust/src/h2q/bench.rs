//! Throughput and memory measurements of the H2Q core.

use super::gemm::Mat;
use super::model::{Cfg, H2Q, Memory, Ws};
use super::verify::random_batch;
use serde_json::{Value, json};
use std::time::Instant;

/// Peak resident set of this process in bytes (Windows: peak working set; Linux: `VmHWM`), if the platform reports it.
#[cfg(windows)]
pub fn peak_rss_bytes() -> Option<u64> {
    #[repr(C)]
    struct Counters {
        cb: u32,
        page_faults: u32,
        peak_working_set: usize,
        working_set: usize,
        peak_paged_pool: usize,
        paged_pool: usize,
        peak_non_paged_pool: usize,
        non_paged_pool: usize,
        pagefile: usize,
        peak_pagefile: usize,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(process: isize, counters: *mut Counters, cb: u32) -> i32;
    }
    // SAFETY: `Counters` mirrors PROCESS_MEMORY_COUNTERS and `cb` is its size; the pseudo-handle needs no closing.
    unsafe {
        let mut c: Counters = std::mem::zeroed();
        c.cb = std::mem::size_of::<Counters>() as u32;
        (K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) != 0)
            .then_some(c.peak_working_set as u64)
    }
}

#[cfg(target_os = "linux")]
pub fn peak_rss_bytes() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = s.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn peak_rss_bytes() -> Option<u64> {
    None
}

pub struct StepBench {
    pub ms_median: f64,
    pub ms_min: f64,
    pub tokens_per_s: f64,
    pub params: usize,
    pub workspace_bytes: usize,
    pub stored_activation_bytes: usize,
}

/// Times `steps` full forward+backward passes (after `warm` untimed ones) on random bytes.
pub fn step_bench<R: Mat>(
    cfg: &Cfg,
    batch: usize,
    seq: usize,
    mem: Memory,
    warm: usize,
    steps: usize,
) -> StepBench {
    let m = H2Q::<R>::new(cfg.clone(), 1);
    let (tok, tgt) = random_batch(cfg.vocab, batch * seq, 2);
    let mut grad = vec![R::ZERO; m.n_params()];
    let mut ws = Ws::<R>::new(cfg, batch, seq);
    let mut times = Vec::new();
    for i in 0..warm + steps {
        let t0 = Instant::now();
        m.loss_grad(&tok, &tgt, batch, seq, mem, &mut grad, &mut ws);
        if i >= warm {
            times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
    }
    times.sort_by(|a, b| a.total_cmp(b));
    let med = times[times.len() / 2];
    let elem = std::mem::size_of::<R>();
    let stored = match mem {
        Memory::Store => cfg.depth * 2 * batch * seq * cfg.half() * elem,
        Memory::Reversible => 0,
    };
    StepBench {
        ms_median: med,
        ms_min: times[0],
        tokens_per_s: (batch * seq) as f64 / (med / 1e3),
        params: m.n_params(),
        workspace_bytes: ws.bytes(),
        stored_activation_bytes: stored,
    }
}

pub fn step_bench_json<R: Mat>(
    cfg: &Cfg,
    batch: usize,
    seq: usize,
    mem: Memory,
    warm: usize,
    steps: usize,
) -> Value {
    let r = step_bench::<R>(cfg, batch, seq, mem, warm, steps);
    json!({
        "params": r.params,
        "batch": batch,
        "seq": seq,
        "memory_mode": format!("{mem:?}"),
        "ms_per_step_median": r.ms_median,
        "ms_per_step_min": r.ms_min,
        "tokens_per_s": r.tokens_per_s,
        "workspace_mb": r.workspace_bytes as f64 / 1e6,
        "stored_activations_mb": r.stored_activation_bytes as f64 / 1e6,
        "peak_rss_mb": peak_rss_bytes().map(|b| b as f64 / 1e6),
    })
}

/// Runs `f` on a private rayon pool with `threads` workers.
pub fn with_threads<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("thread pool")
        .install(f)
}
