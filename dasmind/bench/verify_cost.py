"""Cost of one forward over n new tokens of one sequence (the speculative "verify" call), by kernel stage.

For n = 1..8 new tokens after a 300-token context it reports the wall time and the per-stage profile
(qkv, attn, gate_up, swiglu_q, down, head, ...), plus GEMM-only timings from ``bench_matmul``.  The ratio
cost(n)/cost(1) bounds what speculative decoding can gain: with per-token acceptance a and d drafts the
expected speedup is (1 + a + ... + a^d) / (cost(d+1)/cost(1) + d * draft_cost).

``--lib`` loads a prebuilt kernel instead of the current source (e.g. an older build kept for comparison).

  python3 bench/verify_cost.py --model bonsai-1.7b --out verify_cost_1p7b.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dasmind.engine as engine_mod  # noqa: E402
from dasmind import models  # noqa: E402

NS = (1, 2, 3, 4, 5, 6, 8)
MATS = ["qkv", "o", "gate_up", "down", "lm_head"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=models.DEFAULT_MODEL)
    ap.add_argument("--ctx-tokens", type=int, default=300)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--lib", help="prebuilt libdasmind.dylib to load instead of building the current source")
    ap.add_argument("--no-gemm", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.lib:
        lib = Path(a.lib).resolve()
        engine_mod.build_kernel = lambda *x, **k: lib
    e = engine_mod.Engine(models.ensure(a.model)[0])
    rng = np.random.default_rng(0)
    P = a.ctx_tokens
    e.prefill(0, [int(x) for x in rng.integers(1000, 20000, P)], want_logits=False)
    res = {"model": a.model, "ctx_tokens": P, "lib": "prebuilt" if a.lib else "source", "forward": {}, "gemm_us": {}}
    for n in NS:
        toks = [int(x) for x in rng.integers(1000, 20000, n)]
        args = ([0] * n, toks, list(range(P, P + n)), list(range(n)))
        for _ in range(5):
            e.decode(*args, want_logits=False)
        best = None
        for _ in range(3):
            e.profile(reset=True)
            t0 = time.perf_counter()
            for _ in range(a.iters):
                e.decode(*args, want_logits=False)
            ms = (time.perf_counter() - t0) * 1e3 / a.iters
            prof = {k: round(v / a.iters, 3) for k, v in e.profile(reset=True).items()}
            if best is None or ms < best[0]:
                best = (ms, prof)
        res["forward"][n] = {"ms": round(best[0], 3), **best[1]}
        print(f"n={n}  {best[0]:7.2f} ms  cost(n)/cost(1)={best[0] / res['forward'][1]['ms']:.2f}  "
              f"attn={best[1].get('attn', 0):.2f} gate_up={best[1].get('gate_up', 0):.2f}", flush=True)
    if not a.no_gemm:
        for w, name in enumerate(MATS):
            e.bench_matmul(w, 1, 20)
            res["gemm_us"][name] = {n: round(min(e.bench_matmul(w, n, 30) for _ in range(3)), 1) for n in NS}
            print(name, res["gemm_us"][name], flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    e.close()


if __name__ == "__main__":
    main()
