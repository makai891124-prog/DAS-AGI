//! `hw`: command line front end of the HyperWorld Rust port (see `hw_usage.txt` for the commands).

use hyperworld::bench::{self, BenchOpts};
use hyperworld::h2q;
use hyperworld::h2q::model::{Cfg, H2Q, HeadLayout, Memory, Mixer, Structure};
use hyperworld::h2q::ops::Gate;
use hyperworld::h2q::parallel::{lm_throughput, run_isolated};
use hyperworld::h2q::words::{WordOpts, WordTask, train_words};
use hyperworld::model::Mode;
use hyperworld::train::{GroupRun, RunResult, run_group};
use hyperworld::verify;
use serde_json::{Value, json};
use std::process::ExitCode;
use std::time::Instant;

struct Args(Vec<String>);

impl Args {
    fn flag(&self, name: &str) -> bool {
        self.0.iter().any(|a| a == name)
    }

    fn value(&self, name: &str) -> Option<&str> {
        self.0
            .iter()
            .position(|a| a == name)
            .and_then(|i| self.0.get(i + 1))
            .map(String::as_str)
    }

    fn parse<T: std::str::FromStr>(&self, name: &str, default: T) -> T {
        match self.value(name) {
            None => default,
            Some(v) => v.parse().unwrap_or_else(|_| {
                eprintln!("invalid value {v:?} for {name}");
                std::process::exit(2)
            }),
        }
    }
}

fn usage() -> ExitCode {
    eprintln!("{}", include_str!("hw_usage.txt"));
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = raw.first().cloned() else {
        return usage();
    };
    let args = Args(raw[1..].to_vec());
    if let Some(n) = args
        .value("--threads")
        .and_then(|v| v.parse::<usize>().ok())
    {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global()
            .expect("thread pool");
    }
    match cmd.as_str() {
        "verify" => cmd_verify(&args),
        "bench" => cmd_bench(&args),
        "train" => cmd_train(&args),
        "h2q-verify" => cmd_h2q_verify(&args),
        "h2q-bench" => cmd_h2q_bench(&args),
        "h2q-train" => cmd_h2q_train(&args),
        "h2q-par-bench" => cmd_h2q_par_bench(&args),
        "h2q-words" => cmd_h2q_words(&args),
        "info" => {
            println!(
                "{}",
                serde_json::to_string_pretty(&bench::environment()).unwrap()
            );
            ExitCode::SUCCESS
        }
        _ => usage(),
    }
}

fn cmd_verify(args: &Args) -> ExitCode {
    let t0 = Instant::now();
    let checks = verify::run_all(args.value("--only"));
    let failed = checks.iter().filter(|c| !c.pass).count();
    if args.flag("--json") {
        let doc = json!({
            "env": bench::environment(),
            "total_seconds": t0.elapsed().as_secs_f64(),
            "passed": checks.len() - failed,
            "failed": failed,
            "checks": checks,
        });
        println!("{}", serde_json::to_string_pretty(&doc).unwrap());
    } else {
        for c in &checks {
            println!(
                "{} {:>3} {:7.3}s  {}\n          {}",
                if c.pass { "PASS" } else { "FAIL" },
                c.experiment,
                c.seconds,
                c.name,
                c.detail
            );
        }
        println!(
            "\n{} passed, {} failed, {:.2}s",
            checks.len() - failed,
            failed,
            t0.elapsed().as_secs_f64()
        );
    }
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn cmd_bench(args: &Args) -> ExitCode {
    let mut o = BenchOpts {
        quick: args.flag("--quick"),
        ..BenchOpts::default()
    };
    o.budget = args.parse("--budget", if o.quick { 0.15 } else { o.budget });
    if let Some(s) = args.value("--sections") {
        o.sections = s.split(',').map(str::to_string).collect();
    }
    let doc = bench::run(&o);
    let text = serde_json::to_string_pretty(&doc).unwrap();
    match args.value("--out") {
        Some(path) => std::fs::write(path, text).expect("write bench json"),
        None => println!("{text}"),
    }
    ExitCode::SUCCESS
}

fn run_one(dim: usize, dtype: &str, cfg: &GroupRun) -> RunResult {
    match (dim, dtype) {
        (4, "f32") => run_group::<f32, 4>(cfg),
        (4, "f64") => run_group::<f64, 4>(cfg),
        (8, "f32") => run_group::<f32, 8>(cfg),
        (8, "f64") => run_group::<f64, 8>(cfg),
        _ => {
            eprintln!("--dim must be 4 or 8 and --dtype f32 or f64");
            std::process::exit(2)
        }
    }
}

fn cmd_train(args: &Args) -> ExitCode {
    let task: String = args.parse("--task", "A5_2".to_string());
    let dim: usize = args.parse("--dim", 4);
    let dtype: String = args.parse("--dtype", "f32".to_string());
    let mode = match args.value("--mode").unwrap_or("last") {
        "dense" => Mode::Dense,
        _ => Mode::Last,
    };
    let (seeds, seed0): (u64, u64) = (args.parse("--seeds", 5), args.parse("--seed0", 0));
    let gens: Option<Vec<usize>> = args.value("--gens").map(|s| {
        s.split(',')
            .map(|x| {
                x.trim()
                    .parse()
                    .expect("--gens takes comma-separated integers")
            })
            .collect()
    });
    // like run_hyperworld_group.py: A5 needs no sign channel (kind "H"), S5 does (kind "R+H")
    let ks_default = if task.starts_with("A5") { 0 } else { 1 };
    let mut runs: Vec<Value> = Vec::new();
    let t0 = Instant::now();
    let (mut sum_test, mut sum_val) = (0.0, 0.0);
    for seed in seed0..seed0 + seeds {
        let mut cfg = GroupRun::new(&task, args.parse("--ks", ks_default), seed);
        cfg.kq = args.parse("--kq", 1);
        cfg.steps = args.parse("--steps", cfg.steps);
        cfg.batch = args.parse("--batch", cfg.batch);
        cfg.lr = args.parse("--lr", cfg.lr);
        cfg.max_attempts = args.parse("--attempts", cfg.max_attempts);
        cfg.mode = mode;
        cfg.gens = gens.clone();
        let r = run_one(dim, &dtype, &cfg);
        sum_test += r.test_256_1000;
        sum_val += r.val_40_256;
        eprintln!(
            "{} {} seed {}: val {:.4} test {:.4} attempts {} steps {} {:.2}s ({:.0} train tokens/s)",
            r.task,
            r.model,
            r.seed,
            r.val_40_256,
            r.test_256_1000,
            r.attempts,
            r.steps_run,
            r.seconds,
            r.train_tokens as f64 / r.train_seconds
        );
        runs.push(serde_json::to_value(&r).unwrap());
    }
    let n = seeds.max(1) as f64;
    let doc = json!({
        "task": task, "dim": dim, "dtype": dtype, "mode": format!("{mode:?}").to_lowercase(), "gens": gens,
        "env": bench::environment(), "total_seconds": t0.elapsed().as_secs_f64(),
        "mean_val": sum_val / n, "mean_test": sum_test / n, "runs": runs,
    });
    let text = serde_json::to_string_pretty(&doc).unwrap();
    if let Some(path) = args.value("--out") {
        std::fs::write(path, &text).expect("cannot write --out file");
    }
    println!("{text}");
    ExitCode::SUCCESS
}

fn h2q_cfg(args: &Args) -> Cfg {
    cfg_from(args, Cfg::original())
}

/// The H2Q flags applied on top of `c`.
fn cfg_from(args: &Args, mut c: Cfg) -> Cfg {
    c.vocab = args.parse("--vocab", c.vocab);
    c.dim = args.parse("--dim", c.dim);
    c.factor = args.parse("--factor", c.factor);
    c.rank = args.parse("--rank", c.rank);
    c.depth = args.parse("--depth", c.depth);
    c.seq = args.parse("--seq", c.seq);
    c.heads = args.parse("--heads", c.heads);
    c.axiom = args.parse("--axiom", c.axiom);
    c.structure = match args.value("--structure") {
        Some("free") => Structure::Free,
        Some("dense") => Structure::Dense,
        _ => Structure::Hamilton,
    };
    c.layout = match args.value("--layout") {
        Some("heads") => HeadLayout::Heads,
        _ => HeadLayout::Orig,
    };
    c.gate = match args.value("--gate") {
        Some("component") => Gate::Component,
        Some("none") => Gate::None,
        _ => Gate::Adjacent,
    };
    c.shared_bank = !args.flag("--per-layer-bank");
    c.mixer = match args.value("--mixer") {
        Some("qscan") => Mixer::QScan,
        Some("both") => Mixer::Both,
        Some("attn") => Mixer::Attn,
        Some("hscan") => Mixer::HScan,
        _ => c.mixer,
    };
    c.scan_quats = args.parse("--scan-quats", c.scan_quats);
    c.house_k = args.parse("--house-k", c.house_k);
    c.house_gate = c.house_gate && !args.flag("--no-house-gate");
    c.pos = (c.pos || args.flag("--pos")) && !args.flag("--no-pos");
    c
}

fn h2q_mem(args: &Args) -> Memory {
    match args.value("--mem") {
        Some("rev") | Some("reversible") => Memory::Reversible,
        _ => Memory::Store,
    }
}

fn write_or_print(args: &Args, doc: &Value) {
    let text = serde_json::to_string_pretty(doc).unwrap();
    if let Some(path) = args.value("--out") {
        std::fs::write(path, &text).expect("cannot write --out file");
    }
    println!("{text}");
}

fn cmd_h2q_verify(args: &Args) -> ExitCode {
    let t0 = Instant::now();
    let checks = h2q::verify::run_all(args.value("--only"));
    let failed = checks.iter().filter(|c| !c.pass).count();
    if args.flag("--json") {
        let doc = json!({
            "env": bench::environment(),
            "total_seconds": t0.elapsed().as_secs_f64(),
            "passed": checks.len() - failed,
            "failed": failed,
            "checks": checks,
        });
        println!("{}", serde_json::to_string_pretty(&doc).unwrap());
    } else {
        for c in &checks {
            println!(
                "{} {:>3} {:7.3}s  {}\n          {}",
                if c.pass { "PASS" } else { "FAIL" },
                c.experiment,
                c.seconds,
                c.name,
                c.detail
            );
        }
        println!(
            "\n{} passed, {} failed, {:.2}s",
            checks.len() - failed,
            failed,
            t0.elapsed().as_secs_f64()
        );
    }
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn cmd_h2q_bench(args: &Args) -> ExitCode {
    let cfg = h2q_cfg(args);
    let (batch, steps, warm) = (
        args.parse("--batch", 24usize),
        args.parse("--steps", 5usize),
        args.parse("--warm", 2usize),
    );
    let mem = h2q_mem(args);
    let f64mode = args.value("--dtype") == Some("f64");
    let one = |cfg: &Cfg| {
        if f64mode {
            h2q::bench::step_bench_json::<f64>(cfg, batch, cfg.seq, mem, warm, steps)
        } else {
            h2q::bench::step_bench_json::<f32>(cfg, batch, cfg.seq, mem, warm, steps)
        }
    };
    let rows: Vec<Value> = match args.value("--sweep-threads") {
        Some(list) => list
            .split(',')
            .map(|s| {
                let n: usize = s.trim().parse().expect("--sweep-threads takes integers");
                let mut r = h2q::bench::with_threads(n, || one(&cfg));
                r["threads"] = json!(n);
                eprintln!(
                    "threads {n:3}: {:.1} ms/step  {:.0} tok/s",
                    r["ms_per_step_median"], r["tokens_per_s"]
                );
                r
            })
            .collect(),
        None => vec![one(&cfg)],
    };
    let doc = json!({
        "config": format!("{cfg:?}"),
        "dtype": if f64mode { "f64" } else { "f32" },
        "env": bench::environment(),
        "rows": rows,
    });
    write_or_print(args, &doc);
    ExitCode::SUCCESS
}

fn cmd_h2q_train(args: &Args) -> ExitCode {
    let (Some(train_path), Some(valid_path)) = (args.value("--data"), args.value("--valid")) else {
        eprintln!("h2q-train needs --data TRAIN_FILE --valid VALID_FILE (raw bytes)");
        return ExitCode::from(2);
    };
    let train = std::fs::read(train_path).expect("cannot read --data");
    let valid = std::fs::read(valid_path).expect("cannot read --valid");
    let cfg = h2q_cfg(args);
    let d = h2q::train::TrainOpts::default();
    let o = h2q::train::TrainOpts {
        steps: args.parse("--steps", d.steps),
        batch: args.parse("--batch", d.batch),
        seq: cfg.seq,
        lr: args.parse("--lr", d.lr),
        wd: args.parse("--wd", d.wd),
        clip: args.parse("--clip", d.clip),
        warmup: args.parse("--warmup", d.warmup),
        eval_every: args.parse("--eval-every", 0),
        eval_batches: args.parse("--eval-batches", d.eval_batches),
        log_every: args.parse("--log-every", d.log_every),
        mem: h2q_mem(args),
    };
    let mut model = H2Q::<f32>::new(cfg.clone(), args.parse("--seed", 0u64));
    eprintln!("{} parameters, {o:?}", model.n_params());
    let t0 = Instant::now();
    let log = h2q::train::train(&mut model, &train, &valid, &o, |s| eprintln!("{s}"));
    let secs = t0.elapsed().as_secs_f64();
    let final_bpb = h2q::train::eval_bpb(&model, &valid, o.seq, 8, o.eval_batches);
    let doc = json!({
        "config": format!("{cfg:?}"),
        "opts": format!("{o:?}"),
        "params": log.params,
        "seconds": secs,
        "ms_per_step_median": log.median_ms(),
        "tokens_per_s": (o.batch * o.seq) as f64 / (log.median_ms() / 1e3),
        "val_bpb": final_bpb,
        "val_curve": log.val_bpb,
        "train_ce": log.train.iter().map(|(s, st)| json!([s, st.ce, st.ortho])).collect::<Vec<_>>(),
        "peak_rss_mb": h2q::bench::peak_rss_bytes().map(|b| b as f64 / 1e6),
        "env": bench::environment(),
    });
    write_or_print(args, &doc);
    ExitCode::SUCCESS
}

/// K simultaneous LM instances, `--threads-per` workers each: aggregate training tokens/s (run one K per process, so that
/// `peak_rss_mb` is the footprint of exactly that K).
fn cmd_h2q_par_bench(args: &Args) -> ExitCode {
    let cfg = h2q_cfg(args);
    let (k, tpi) = (
        args.parse("--instances", 1usize),
        args.parse("--threads-per", 1usize),
    );
    let (batch, warm, steps) = (
        args.parse("--batch", 24usize),
        args.parse("--warm", 2usize),
        args.parse("--steps", 6usize),
    );
    let mem = h2q_mem(args);
    let mut row = if args.value("--dtype") == Some("f64") {
        lm_throughput::<f64>(&cfg, batch, k, tpi, mem, warm, steps)
    } else {
        lm_throughput::<f32>(&cfg, batch, k, tpi, mem, warm, steps)
    };
    row["config"] = json!(format!("{cfg:?}"));
    row["env"] = bench::environment();
    write_or_print(args, &row);
    ExitCode::SUCCESS
}

/// Word problems (A5 / S5) with K parallel instances (different seeds), each in a private pool.
fn cmd_h2q_words(args: &Args) -> ExitCode {
    let task = WordTask::with_gens(
        args.value("--task").unwrap_or("A5"),
        args.parse("--gens", 2usize),
        args.parse("--gens-seed", 0u64),
    );
    let mut base = Cfg::original();
    (base.dim, base.factor, base.rank, base.depth, base.heads) = (128, 4, 4, 2, 4);
    (base.mixer, base.pos, base.scan_quats) = (Mixer::QScan, false, 8);
    let cfg = cfg_from(args, base);
    let (k, tpi, seed0) = (
        args.parse("--instances", 8usize),
        args.parse("--threads-per", 1usize),
        args.parse("--seed", 0u64),
    );
    let d = WordOpts::default();
    let o = WordOpts {
        steps: args.parse("--steps", d.steps),
        batch: args.parse("--batch", d.batch),
        len: args.parse("--len", d.len),
        lr: args.parse("--lr", d.lr),
        wd: args.parse("--wd", d.wd),
        clip: args.parse("--clip", d.clip),
        stop_acc: args.parse("--stop-acc", d.stop_acc),
        stop_len: args.parse("--stop-len", d.stop_len),
        check_every: args.parse("--check-every", d.check_every),
        curriculum: args.parse("--curriculum", d.curriculum),
        advance_acc: args.parse("--advance-acc", d.advance_acc),
    };
    let lens: Vec<usize> = args
        .value("--eval-lens")
        .unwrap_or("32,128,512")
        .split(',')
        .map(|s| s.trim().parse().expect("--eval-lens takes integers"))
        .collect();
    let eval_batch = args.parse("--eval-batch", 128usize);
    let t0 = Instant::now();
    let (res, wall) = run_isolated(k, tpi, |i| {
        train_words(&task, &cfg, &o, seed0 + i as u64, &lens, eval_batch)
    });
    // select on the second-longest evaluation length, report the longest (independent fresh words)
    let (sel, test) = (lens.len().saturating_sub(2), lens.len() - 1);
    let best = (0..k)
        .max_by(|&a, &b| res[a].acc[sel].1.total_cmp(&res[b].acc[sel].1))
        .expect("at least one instance");
    let tests: Vec<f64> = res.iter().map(|r| r.acc[test].1).collect();
    let solved = tests.iter().filter(|&&a| a >= 0.99).count();
    let doc = json!({
        "task": task.name, "config": format!("{cfg:?}"), "opts": format!("{o:?}"),
        "instances": k, "threads_per_instance": tpi, "eval_lens": lens,
        "wall_s": wall, "sum_instance_s": res.iter().map(|r| r.seconds).sum::<f64>(),
        "total_seconds": t0.elapsed().as_secs_f64(),
        "select_len": lens[sel], "test_len": lens[test],
        "selected_instance_seed": res[best].seed, "selected_test_acc": res[best].acc[test].1,
        "mean_test_acc": tests.iter().sum::<f64>() / k as f64,
        "min_test_acc": tests.iter().cloned().fold(f64::INFINITY, f64::min),
        "max_test_acc": tests.iter().cloned().fold(0.0, f64::max),
        "solved_ge_0.99": solved,
        "instances_detail": res.iter().map(|r| json!({
            "seed": r.seed, "params": r.params, "steps": r.steps, "seconds": r.seconds, "train_ce": r.train_ce,
            "acc": r.acc.iter().map(|(l, last, all)| json!({"len": l, "last": last, "all": all})).collect::<Vec<_>>(),
            "fingerprint": format!("{:016x}", r.fingerprint),
        })).collect::<Vec<_>>(),
        "peak_rss_mb": h2q::bench::peak_rss_bytes().map(|b| b as f64 / 1e6),
        "env": bench::environment(),
    });
    write_or_print(args, &doc);
    ExitCode::SUCCESS
}
