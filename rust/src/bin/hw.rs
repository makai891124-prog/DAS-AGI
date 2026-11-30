//! `hw`: command line front end of the HyperWorld Rust port (see `hw_usage.txt` for the commands).

use hyperworld::bench::{self, BenchOpts};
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
