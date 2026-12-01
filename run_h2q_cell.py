"""H2Q cell as the unit of a propagation network: A5 / S5 word problems with length extrapolation.

Same protocol as ``run_hyperworld_group.py`` (HyperSSM, Sec. S9): train on lengths 3-40 (curriculum 3-5 for 30% of the
steps, then a ramp), loss on the final token, pick the checkpoint on lengths 40-256, test on fresh lengths 256-1000.
The network is a stack of H2Q cells (two-stream reversible block, Hamilton-Kronecker layers); only the token
propagation inside the cell changes:

    attn   the original attention (head layout fixed, no position embedding)
    qscan  the attention is replaced by an exact quaternion scan (unit-quaternion transitions, q q^T readout)
    both   attention and scan features are summed before the output HKL
    hscan  the attention is replaced by a Householder scan (orthogonal 4x4 state, products of reflections)
    qhscan quaternion scan and Householder scan features summed (no attention)

    python run_h2q_cell.py --tasks A5_2 S5_8 --kinds attn qscan both hscan --seeds 3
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

OUT = Path(__file__).resolve().parent / "reports" / "h2q_cell_20261202" / "results"

KINDS = {
    "attn": dict(mixer="attn", layout="heads"),
    "qscan": dict(mixer="qscan"),
    "both": dict(mixer="both", layout="heads"),
    "hscan": dict(mixer="hscan"),
    "qhscan": dict(mixer="qhscan"),
    # ablations of the Householder scan: no per-token reflection gate (determinant fixed to +1), fewer reflections
    "hscan_nogate": dict(mixer="hscan", house_gate="none"),
    "hscan_k2": dict(mixer="hscan", house_k=2),
    "hscan_k1": dict(mixer="hscan", house_k=1),
}


def build(kind: str, vocab: int, classes: int, dim: int, depth: int, factor: int, rank: int, heads: int, rounds: int,
          structure: str = "hamilton", pos: bool = False, scan_quats: int = 8):
    from hyperworld.h2q import H2QConfig, H2QLM

    cfg = H2QConfig(
        vocab=vocab, out_vocab=classes, dim=dim, factor=factor, rank=rank, depth=depth, heads=heads, dropout=0.0,
        pos=pos, seq_len=1024 if pos else 128, rounds=rounds, scan_backend="cuda" if _cuda_scan() else "torch",
        sdpa=True, structure=structure, scan_quats=scan_quats, **KINDS[kind],
    )
    return H2QLM(cfg)


def _cuda_scan() -> bool:
    try:
        from hyperworld import cuda as hwc

        return hwc.available()
    except Exception:
        return False


def run_one(task: str, kind: str, seed: int, steps: int, lr: float, dim: int, depth: int, factor: int, rank: int,
            heads: int, rounds: int, attempts: int, device: str, structure: str, pos: bool = False,
            scan_quats: int = 8) -> dict:
    import torch
    import torch.nn.functional as F

    from hyperworld.h2q import HKL
    from hyperworld.tasks import parse_task

    wp = parse_task(task)
    V, C = wp.vocab, wp.n_classes
    indist = wp.sample(512, 3, 40, np.random.default_rng(30000 + seed))
    val = wp.sample(512, 40, 256, np.random.default_rng(10000 + seed))
    test = wp.sample(512, 256, 1000, np.random.default_rng(20000 + seed))

    def evaluate(model, data):
        tok, y, L = data
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(L), 128):
                x = torch.tensor(tok[i : i + 128], device=device)
                logits = model(x)[0]
                idx = torch.tensor(L[i : i + 128], device=device) - 1
                out.append(logits[torch.arange(len(idx)), idx].argmax(-1).cpu().numpy())
        model.train()
        return float((np.concatenate(out) == y).mean())

    t0 = time.time()
    best_overall = (-1.0, None)
    used = 0
    n_params = 0
    for attempt in range(attempts):
        used += 1
        torch.manual_seed(seed * 100 + attempt)
        rng = np.random.default_rng(seed * 100 + attempt)
        model = build(kind, V, C, dim, depth, factor, rank, heads, rounds, structure, pos, scan_quats).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        hkls = [m for m in model.modules() if isinstance(m, HKL)]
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
            x = torch.tensor(tok, device=device)
            logits = model(x)[0][torch.arange(256), torch.tensor(L, device=device) - 1]
            ortho = sum(h.ortho_loss() for h in hkls)
            loss = F.cross_entropy(logits, torch.tensor(y, device=device)) + 1e-3 * ortho
            opt.zero_grad(set_to_none=True)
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
            best_overall = (best[0], best[1])
        if best_overall[0] >= 0.9:
            break
    model = build(kind, V, C, dim, depth, factor, rank, heads, rounds, structure, pos, scan_quats).to(device)
    model.load_state_dict(best_overall[1])
    return {
        "task": task, "model": f"H2Q-{kind}", "seed": seed, "indist_3_40": evaluate(model, indist),
        "val_40_256": best_overall[0],
        "test_256_1000": evaluate(model, test), "attempts": used, "params": n_params, "lr": lr,
        "steps_per_attempt": steps, "dim": dim, "depth": depth, "rounds": rounds, "structure": structure,
        "pos": pos, "scan_quats": scan_quats,
        "seconds": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=["A5_2", "S5_8"])
    ap.add_argument("--kinds", nargs="*", default=list(KINDS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--factor", type=int, default=4)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--structure", default="hamilton", choices=["hamilton", "free", "dense"])
    ap.add_argument("--pos", action="store_true", help="learned position embedding (1024 slots; positions > 40 are never trained)")
    ap.add_argument("--scan-quats", type=int, default=8)
    ap.add_argument("--attempts", type=int, default=4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"cell_runs{args.tag}.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["task"], r["model"], r["seed"]))
    jobs = [(t, k, s) for t in args.tasks for k in args.kinds for s in range(args.seeds) if (t, f"H2Q-{k}", s) not in done]
    print(f"{len(jobs)} jobs", flush=True)
    kw = dict(steps=args.steps, lr=args.lr, dim=args.dim, depth=args.depth, factor=args.factor, rank=args.rank,
              heads=args.heads, rounds=args.rounds, attempts=args.attempts, device=args.device,
              structure=args.structure, pos=args.pos, scan_quats=args.scan_quats)
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(run_one, t, k, s, **kw): (t, k, s) for t, k, s in jobs}
        for f in as_completed(futs):
            r = f.result()
            with path.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
