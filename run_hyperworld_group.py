"""Benchmark 1: A5 / S5 word problems, length extrapolation (protocol of HyperSSM, Sec. S9).

Train on lengths 3-40 (curriculum 3-5 for 30% of steps, then a ramp), loss on the final token,
select the checkpoint on lengths 40-256, test on fresh lengths 256-1000.  Restarts: an attempt
whose best validation accuracy is below 0.9 halfway is restarted (HyperWorld models up to 8
times as in the paper; baselines up to 1 time for compute reasons -- reported per run).

    python run_hyperworld_group.py --workers 8
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "reports" / "hyperworld_20261127" / "results"

GRID = {
    "A5_2": ["H", "H-raw", "C64", "LSTM128"],
    "A5_32": ["H", "H-raw", "C64", "LSTM128"],
    "S5_8": ["R+H", "H", "C64", "LSTM128"],
    "S5_32": ["R+H", "H", "C64", "LSTM128"],
}
HYPER = {"H", "H-raw", "R+H"}


def run_one(task: str, kind: str, seed: int, steps: int) -> dict:
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(1)
    from hyperworld.models import build_group_model, count_params
    from hyperworld.tasks import parse_task

    wp = parse_task(task)
    V, C = wp.vocab, wp.n_classes
    vrng = np.random.default_rng(10000 + seed)
    val = wp.sample(512, 40, 256, vrng)
    test = wp.sample(512, 256, 1000, np.random.default_rng(20000 + seed))

    def evaluate(model, data):
        tok, y, L = data
        x = torch.tensor(tok)
        with torch.no_grad():
            out = model(F.one_hot(x, V).float(), x > 0)
            pred = out[torch.arange(len(L)), torch.tensor(L) - 1].argmax(-1)
        return float((pred.numpy() == y).mean())

    lr = 1e-2 if kind in HYPER else 1e-3
    max_attempts = 9 if kind in HYPER else 2
    t0 = time.time()
    best_overall = (-1.0, None)
    attempts = 0
    for attempt in range(max_attempts):
        attempts += 1
        torch.manual_seed(seed * 100 + attempt)
        rng = np.random.default_rng(seed * 100 + attempt)
        model = build_group_model(kind, V, C)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
        warm = steps // 10
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
        )
        best = (-1.0, None)
        for step in range(steps):
            frac = step / steps
            lmax = 5 if frac < 0.3 else int(5 + (40 - 5) * min(1.0, (frac - 0.3) / 0.4))
            tok, y, L = wp.sample(256, 3, lmax, rng)
            x = torch.tensor(tok)
            out = model(F.one_hot(x, V).float(), x > 0)
            logits = out[torch.arange(256), torch.tensor(L) - 1]
            loss = F.cross_entropy(logits, torch.tensor(y))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if (step + 1) % 250 == 0 or step == steps - 1:
                acc = evaluate(model, val)
                if acc > best[0]:
                    best = (acc, copy.deepcopy(model.state_dict()))
                if acc >= 0.9995:
                    break
                if step + 1 == steps // 2 and best[0] < 0.9:
                    break
        if best[0] > best_overall[0]:
            best_overall = best
        if best_overall[0] >= 0.9:
            break
    model = build_group_model(kind, V, C)
    model.load_state_dict(best_overall[1])
    return {
        "task": task,
        "model": kind,
        "seed": seed,
        "val_40_256": best_overall[0],
        "test_256_1000": evaluate(model, test),
        "attempts": attempts,
        "params": count_params(model),
        "lr": lr,
        "steps_per_attempt": steps,
        "seconds": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tasks", nargs="*", default=list(GRID))
    ap.add_argument("--models", nargs="*", default=None, help="restrict the grid to these model kinds")
    ap.add_argument("--tag", default="", help="suffix of the output file, e.g. _s5long")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"group_runs{args.tag}.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["task"], r["model"], r["seed"]))
    jobs = [(t, k, s) for t in args.tasks for k in GRID[t] for s in range(args.seeds)
            if (t, k, s) not in done and (args.models is None or k in args.models)]
    print(f"{len(jobs)} jobs", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(run_one, t, k, s, args.steps): (t, k, s) for t, k, s in jobs}
        for f in as_completed(futs):
            r = f.result()
            with path.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
