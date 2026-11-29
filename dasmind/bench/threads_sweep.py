"""Forward-pass time vs. kernel thread count.

One engine per model; thread counts are interleaved (``dm_set_threads`` between
settings) over several rounds so background-load drift hits every setting alike.
Reports the median ms of one forward over ``n`` new tokens after a fixed context.

  python3 bench/threads_sweep.py --models bonsai-1.7b,bonsai-4b,bonsai-8b \\
      --threads 4,5,6,7,8,9 --out threads_sweep.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dasmind import models  # noqa: E402
from dasmind.engine import Engine  # noqa: E402


def sweep(model, threads, ns, depth, rounds, reps):
    g, _ = models.ensure(model)
    toks = [int(x) for x in np.random.default_rng(0).integers(1000, 30000, depth + max(ns))]
    e = Engine(g, n_threads=max(threads), n_seq=1, ctx=depth + max(ns) + 64)
    e.prefill(0, toks[:depth], want_logits=False)
    res = {}
    for _ in range(rounds):
        for nt in threads:
            e.set_threads(nt)
            for n in ns:
                ts = []
                for _ in range(reps if n < 64 else max(3, reps // 3)):
                    t = time.perf_counter()
                    e.decode([0] * n, toks[:n], list(range(depth, depth + n)), [n - 1])
                    ts.append(time.perf_counter() - t)
                res.setdefault(str(nt), {}).setdefault(str(n), []).append(float(np.median(ts)) * 1e3)
    return {nt: {n: round(float(np.median(v)), 2) for n, v in d.items()} for nt, d in res.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="bonsai-1.7b")
    ap.add_argument("--threads", default="4,5,6,7,8,9")
    ap.add_argument("--ns", default="1,2,4,8,16,64")
    ap.add_argument("--depth", type=int, default=300, help="context length before the timed forwards")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    threads = [int(x) for x in a.threads.split(",")]
    ns = [int(x) for x in a.ns.split(",")]
    out = {"note": f"median ms of one forward over n new tokens after a {a.depth}-token context; "
                   f"{a.rounds} interleaved rounds x {a.reps} reps", "forward_ms": {}}
    for m in a.models.split(","):
        out["forward_ms"][m] = sweep(m, threads, ns, a.depth, a.rounds, a.reps)
        for nt, d in out["forward_ms"][m].items():
            print(m, nt, d, flush=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
