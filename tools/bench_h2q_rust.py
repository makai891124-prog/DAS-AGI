"""Clean (one job at a time) throughput and memory measurements of the Rust H2Q cell network.

  python tools/bench_h2q_rust.py instances|full|seq|memory|all [--hw PATH_TO_hw] [--out DIR]

Every measurement is one `hw` process, so `peak_rss_mb` is the footprint of exactly that configuration.  Nothing else
should be running while this executes (the numbers are wall-clock).

  instances  K simultaneous training instances of a small cell (K x threads-per = 24 hardware threads)
  full       the same for the shipped 1.13 M-parameter configuration (dim 768, 12 layers)
  seq        one instance, 16384 tokens per step, sequence length 128 .. 32768, attention vs quaternion / Householder scan
  memory     one instance, depth 12 .. 96, stored activations vs reversible recomputation
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "reports", "h2q_cell_20261202", "results")
THREADS = 24

SMALL = ["--dim", "128", "--factor", "4", "--rank", "4", "--depth", "4", "--heads", "4", "--layout", "heads", "--no-pos"]


def find_hw(arg):
    for p in (arg, os.environ.get("HW_BIN"), os.path.join(ROOT, "rust", "target", "release", "hw.exe"), os.path.join(ROOT, "rust", "target", "release", "hw")):
        if p and os.path.exists(p):
            return p
    sys.exit("hw binary not found: build rust/ with `cargo build --release` or pass --hw")


def call(hw, args):
    p = subprocess.run([hw, *args], capture_output=True, text=True, encoding="utf-8")
    if p.returncode != 0:
        return {"error": (p.stderr or p.stdout)[-400:], "args": args}
    out = json.loads(p.stdout)
    if "rows" in out:  # h2q-bench: one row per configuration, we always ask for one
        out = {**out["rows"][0], "config": out["config"]}
    return out


def instances(hw, name, base, ks, batch, steps, warm, mixers=("attn", "qscan", "both", "hscan")):
    rows = []
    for mixer in mixers:
        for k in ks:
            r = call(hw, ["h2q-par-bench", *base, "--mixer", mixer, "--instances", str(k), "--threads-per", str(THREADS // k),
                          "--batch", str(batch), "--steps", str(steps), "--warm", str(warm)])
            r["mixer"] = mixer
            rows.append(r)
            print(name, mixer, "K", k, "x", THREADS // k, "->", round(r.get("tokens_per_s_aggregate", 0)), "tok/s", r.get("peak_rss_mb"), flush=True)
    return rows


def seq(hw):
    rows = []
    for mixer, lens in (("qscan", (128, 512, 2048, 8192, 32768)), ("hscan", (128, 512, 2048, 8192, 32768)), ("attn", (128, 512, 2048, 8192))):
        for t in lens:
            b = max(1, 16384 // t)
            r = call(hw, ["h2q-bench", *SMALL, "--mixer", mixer, "--seq", str(t), "--batch", str(b), "--steps", "3", "--warm", "1"])
            r.update(mixer=mixer, seq=t, batch=b)
            rows.append(r)
            print("seq", mixer, t, "B", b, "->", round(r.get("tokens_per_s", 0)), "tok/s", r.get("peak_rss_mb"), flush=True)
    return rows


def memory(hw):
    rows = []
    for depth in (12, 24, 48, 96):
        for mem in ("store", "rev"):
            r = call(hw, ["h2q-bench", "--depth", str(depth), "--mem", mem, "--batch", "8", "--steps", "2", "--warm", "1"])
            r.update(depth=depth, mem=mem)
            rows.append(r)
            print("memory depth", depth, mem, "->", r.get("peak_rss_mb"), "MB", round(r.get("tokens_per_s", 0)), "tok/s", flush=True)
    return rows


def main():
    argv = sys.argv[1:]
    what = argv[0] if argv else "all"
    hw = find_hw(argv[argv.index("--hw") + 1] if "--hw" in argv else None)
    out = argv[argv.index("--out") + 1] if "--out" in argv else RESULTS
    os.makedirs(out, exist_ok=True)
    jobs = {
        "instances": lambda: instances(hw, "small", SMALL, (1, 2, 4, 8, 12, 24), 16, 8, 2),
        "full": lambda: instances(hw, "full", [], (1, 2, 4, 8, 24), 24, 2, 1, mixers=("attn",)),
        "seq": lambda: seq(hw),
        "memory": lambda: memory(hw),
    }
    for name in (jobs if what == "all" else [what]):
        rows = jobs[name]()
        with open(os.path.join(out, f"rust_{name}.json"), "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
