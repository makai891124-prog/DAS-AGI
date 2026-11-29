"""Throughput benchmark for the DASMind native engine.

Measures (all greedy, argmax computed in C, no Python sampling overhead):
  * decode tok/s vs KV depth and thread count
  * prefill tok/s (batched SMMLA path)
  * batched multi-sequence decode (aggregate tok/s, continuous-batching upper bound)
  * cost of verifying k tokens in one call (what speculative decoding pays)
  * per-stage profile of single-token decode
Results are printed and optionally written as JSON.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dasmind.engine import Engine  # noqa: E402


def best_of(fn, reps: int) -> float:
    return min(fn() for _ in range(reps))


def decode_rate(eng: Engine, depth: int, n_tok: int, reps: int) -> float:
    def run():
        eng.prefill(0, [100 + (i % 1000) for i in range(depth)] or [100], want_logits=False)
        p = max(depth, 1)
        t = time.perf_counter()
        for i in range(n_tok):
            eng.decode([0], [200 + i], [p + i], [0], want_logits=False)
        return time.perf_counter() - t
    return n_tok / best_of(run, reps)


def prefill_rate(eng: Engine, n: int, chunk: int, reps: int) -> float:
    toks = [100 + (i * 7) % 5000 for i in range(n)]
    return n / best_of(lambda: _timed(lambda: eng.prefill(0, toks, chunk=chunk, want_logits=False)), reps)


def _timed(fn) -> float:
    t = time.perf_counter()
    fn()
    return time.perf_counter() - t


def batched_rate(eng: Engine, B: int, depth: int, steps: int, reps: int) -> float:
    eng.prefill(0, [100 + i for i in range(depth)], want_logits=False)
    for s in range(1, B):
        eng.kv_copy(0, s, depth)
    seqs = list(range(B))

    def run():
        t = time.perf_counter()
        for i in range(steps):
            eng.decode(seqs, [300 + i] * B, [depth + i] * B, seqs, want_logits=False)
        return time.perf_counter() - t
    return B * steps / best_of(run, reps)


def verify_cost(eng: Engine, k: int, depth: int, reps: int) -> float:
    eng.prefill(0, [100 + i for i in range(depth)], want_logits=False)
    toks = [400 + i for i in range(k)]
    pos = list(range(depth, depth + k))

    def run():
        t = time.perf_counter()
        for _ in range(8):
            eng.decode([0] * k, toks, pos, list(range(k)), want_logits=False)
        return (time.perf_counter() - t) / 8
    return best_of(run, reps) * 1e3


def machine() -> dict:
    def sysctl(k):
        try:
            return subprocess.check_output(["sysctl", "-n", k], text=True).strip()
        except Exception:
            return None
    return {
        "cpu": sysctl("machdep.cpu.brand_string"),
        "p_cores": sysctl("hw.perflevel0.physicalcpu"),
        "e_cores": sysctl("hw.perflevel1.physicalcpu"),
        "mem_bytes": sysctl("hw.memsize"),
        "os": platform.platform(),
        "python": platform.python_version(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--threads", default="4,6,8")
    ap.add_argument("--depths", default="0,1024")
    ap.add_argument("--batches", default="1,2,4,8,16")
    ap.add_argument("--verify-k", default="1,2,3,4,5,6,8")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out")
    args = ap.parse_args()

    threads = [int(x) for x in args.threads.split(",") if x]
    depths = [int(x) for x in args.depths.split(",") if x]
    batches = [int(x) for x in args.batches.split(",") if x]
    ks = [int(x) for x in args.verify_k.split(",") if x]
    ctx = max(depths + [512]) + args.tokens + 64
    eng = Engine(args.gguf, n_threads=0, n_seq=max(batches), ctx=ctx)
    res = {"machine": machine(), "model": Path(args.gguf).name,
           "args": {k: v for k, v in vars(args).items() if k not in ("gguf", "out")},
           "default_threads": eng.n_threads,
           "weight_bytes": eng.weight_bytes, "decode": [], "prefill": [], "batched": [], "verify_ms": [],
           "profile_ms_per_token": {}}
    print(f"model={res['model']} default_threads={eng.n_threads} weights={eng.weight_bytes / 1e6:.1f} MB", flush=True)

    for th in threads:
        eng.set_threads(th)
        for d in depths:
            r = decode_rate(eng, d, args.tokens, args.reps)
            res["decode"].append({"threads": th, "depth": d, "tok_s": r})
            print(f"decode threads={th} depth={d}: {r:.1f} tok/s", flush=True)
        for chunk in (256, 512):
            r = prefill_rate(eng, 512, chunk, args.reps)
            res["prefill"].append({"threads": th, "n": 512, "chunk": chunk, "tok_s": r})
            print(f"prefill threads={th} n=512 chunk={chunk}: {r:.1f} tok/s", flush=True)

    eng.set_threads(0)
    for B in batches:
        r = batched_rate(eng, B, 128, max(16, args.tokens // 2), args.reps)
        res["batched"].append({"batch": B, "depth": 128, "tok_s": r})
        print(f"batched B={B}: {r:.1f} tok/s aggregate", flush=True)
    for k in ks:
        ms = verify_cost(eng, k, 256, args.reps)
        res["verify_ms"].append({"k": k, "ms": ms})
        print(f"verify k={k}: {ms:.2f} ms/call", flush=True)

    eng.prefill(0, [100] * 32, want_logits=False)
    eng.profile(reset=True)
    n = 64
    for i in range(n):
        eng.decode([0], [200 + i], [32 + i], [0], want_logits=False)
    prof = {k: v / n for k, v in eng.profile(reset=True).items()}
    res["profile_ms_per_token"] = prof
    print("profile ms/token: " + " ".join(f"{k}={v:.3f}" for k, v in prof.items()), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
