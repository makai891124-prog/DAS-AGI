"""Benchmark 3b: the A5 reset word stream with a benchmark-1-style optimisation budget.

Same model, data generator, LR schedule and evaluation sets as
``run_hyperworld_stream.run_code(variant, seed, steps, "perm")``, but with more steps and (by default)
a segment-length curriculum: 1-4 letters for the first 30% of the steps, then a linear ramp to 1-16
letters at 70%, mirroring the curriculum of benchmark 1.  Additionally records

  * ``curve``: test accuracy at L16 / L64 every 500 steps;
  * ``eta``: group-element consistency of each layer's quaternion state at the query byte '=',
        eta(L) = within-element variance / total variance of quad_features(q) over the eval set,
    where the element is the A5 product of the queried segment.  eta = 0 means the state is a
    function of the group element only (the recurrence factors through A5 at that length);
    eta ~ 1 means it carries no information about the element.  With n eval sequences and k distinct
    elements the no-information value is about (n - k) / (n - 1) ~= 0.77 here.  ``layerX_min_channel``
    is the minimum over the 8 quaternion channels (one channel could track the group on its own).

With ``--select`` the checkpoint is also selected as in benchmark 1: every 500 steps the model is
scored on a held-out validation set (eval-set index 1000 + seed, segment lengths 24 and 48, which
no test set uses); the best checkpoint is evaluated on the test sets and reported under ``sel``.
The validation pass does not touch the training RNGs, so the final checkpoint is unchanged.

    PYTHONPATH=. python3 run_hyperworld_perm_long.py --runs M5Lo:0 M5Lo:1 M5Lo:2 M5o:0 M2:0 --steps 6000
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

import hyperworld.stream as S
import run_hyperworld_stream as R

OUT = f"{R.OUT}/perm_long.jsonl"
HASH = ord("#")
VAL_INDEX, VAL_LENS = 1000, (24, 48)


def curriculum_hi(frac: float, start: int = 4, end: int = 16) -> int:
    return start if frac < 0.3 else int(start + (end - start) * min(1.0, (frac - 0.3) / 0.4))


def segment_elements(x: torch.Tensor, pos) -> tuple[list[int], list[int]]:
    """A5 element of the queried segment and the index of its '=' byte, per eval sequence."""
    wp = S._group_table("A5_2")
    els, qpos = [], []
    for j in range(x.shape[0]):
        q = pos[j][0] - 1
        start = int((x[j, :q] == HASH).nonzero().max())
        cur = wp.identity
        for b in x[j, start + 1 : q].tolist():
            cur = wp.mul[wp.gens[S.LETTERS.index(chr(b))], cur]
        els.append(int(cur)); qpos.append(q)
    return els, qpos


def consistency(f: np.ndarray, labels: list[int]) -> float:
    lab = np.asarray(labels)
    total = ((f - f.mean(0)) ** 2).sum()
    if total <= 1e-10 * len(f):  # a constant (dead) feature carries no information; don't report it as eta = 0
        return float("nan")
    within = sum(((f[lab == g] - f[lab == g].mean(0)) ** 2).sum() for g in np.unique(lab))
    return float(within / total)


@torch.no_grad()
def element_consistency(model, seed: int, lens) -> dict:
    feats, orig = [], S.quad_features

    def spy(q):
        feats.append(orig(q))
        return feats[-1]

    S.quad_features = spy
    out = {}
    try:
        for L in lens:
            x, pos, _ = R._code_eval_set(seed, L, prefix=True, bench="perm")
            els, qpos = segment_elements(x, pos)
            per_layer = {}
            for i in range(0, x.shape[0], 16):
                feats.clear()
                model(x[i : i + 16])
                for li, f in enumerate(feats):  # f: (B, T, channels, 10)
                    per_layer.setdefault(li, []).extend(f[j, qpos[i + j]].numpy() for j in range(f.shape[0]))
            out[f"L{L}"] = {}
            for li, v in per_layer.items():
                v = np.stack(v)
                out[f"L{L}"][f"layer{li}"] = consistency(v.reshape(len(v), -1), els)
                out[f"L{L}"][f"layer{li}_min_channel"] = float(np.nanmin([consistency(v[:, c], els) for c in range(v.shape[1])] + [np.inf]))
    finally:
        S.quad_features = orig
    return out


def eta_null(draws: int = 300, channels: int = 16) -> dict:
    """No-information reference for eta on the actual eval label sets: iid Gaussian 10-dim features."""
    rng = np.random.default_rng(0)
    out = {}
    for seed in (0, 1, 2):
        for L in (16, 128):
            x, pos, _ = R._code_eval_set(seed, L, prefix=True, bench="perm")
            els, _ = segment_elements(x, pos)
            one = [consistency(rng.standard_normal((len(els), 10)), els) for _ in range(draws)]
            mins = [min(consistency(rng.standard_normal((len(els), 10)), els) for _ in range(channels)) for _ in range(draws)]
            out[f"seed{seed}_L{L}"] = {"n": len(els), "k": len(set(els)), "single_mean": float(np.mean(one)),
                                       f"min{channels}_mean": float(np.mean(mins)),
                                       f"min{channels}_p1": float(np.percentile(mins, 1))}
    return out


def test_metrics(model, variant: str, seed: int, lens) -> dict:
    res = {f"L{L}": R.code_accuracy(model, seed, L, prefix=True, bench="perm") for L in lens}
    res[f"L{lens[0]}_noprefix"] = R.code_accuracy(model, seed, lens[0], prefix=False, bench="perm")
    if S.VARIANTS[variant]["mixer"] not in (None, "complex"):
        res["eta"] = element_consistency(model, seed, lens)
    return res


def run(variant: str, seed: int, steps: int, curriculum: bool = True, batch: int | None = None,
        lr0: float | None = None, select: bool = False) -> dict:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    maker, (lo, hi), lens, _, _ = R.TRACE["perm"]
    B, T = batch or R.TRACE_B["perm"], R.CODE_T
    lr0 = lr0 or R.CODE_LR
    rng = np.random.default_rng(777 + seed + 1000)
    model = S.ByteLM(variant)
    opt = R._opt(model, lr0)
    warm = steps // 15
    preq_acc, curve, t0 = [], [], time.time()
    best = (-1.0, 0, None)
    for i in range(steps):
        h = curriculum_hi(i / steps) if curriculum else hi
        data, mask = S.program_stream(rng, B * T + 1, lo, h, maker)
        arr = R._bytes_tensor(data[: B * T + 1])
        m = mask[1 : B * T + 1].view(B, T)
        lr = lr0 * (min(1.0, (i + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * i / steps))))
        x, y = arr[:-1].view(B, T), arr[1:].view(B, T)
        logits, _ = R._step(model, opt, x, y, lr)
        if m.any():
            preq_acc.append(float((logits.argmax(-1)[m] == y[m]).float().mean()))
        if (i + 1) % 500 == 0:
            model.eval()
            curve.append({"step": i + 1, "hi": h,
                          **{f"L{L}": R.code_accuracy(model, seed, L, bench="perm")["acc"] for L in (16, 64)}})
            if select:
                val = float(np.mean([R.code_accuracy(model, VAL_INDEX + seed, L, bench="perm")["acc"] for L in VAL_LENS]))
                curve[-1]["val"] = val
                if val > best[0]:
                    best = (val, i + 1, copy.deepcopy(model.state_dict()))
            model.train()
    sec = time.time() - t0
    model.eval()
    res = {"variant": variant, "seed": seed, "steps": steps, "curriculum": curriculum, "batch": B, "lr": lr0,
           "params": sum(p.numel() for p in model.parameters()),
           "preq_answer_acc_last25": float(np.mean(preq_acc[-steps // 4 :])), "seconds": round(sec, 1),
           "curve": curve, **test_metrics(model, variant, seed, lens)}
    if select:
        model.load_state_dict(best[2])
        res["sel"] = {"val": best[0], "step": best[1], **test_metrics(model, variant, seed, lens)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=[], help="variant:seed, e.g. M5Lo:0")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--no-curriculum", action="store_true")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--select", action="store_true", help="also report the validation-selected checkpoint")
    ap.add_argument("--null", action="store_true", help="write the eta no-information reference and exit")
    args = ap.parse_args()
    if args.null:
        json.dump(eta_null(), open(f"{R.OUT}/perm_eta_null.json", "w"), indent=1)
        return
    jobs = [(v, int(s)) for v, s in (r.split(":") for r in args.runs)]
    with ProcessPoolExecutor(len(jobs)) as ex:
        futs = {ex.submit(run, v, s, args.steps, not args.no_curriculum, args.batch, args.lr, args.select): (v, s)
                for v, s in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            with open(args.out, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(r["variant"], r["seed"], round(r["preq_answer_acc_last25"], 3),
                  {k: round(r[k]["acc"], 3) for k in r if k.startswith("L")}, r.get("eta"), r["seconds"], flush=True)
            if "sel" in r:
                print("  sel", r["sel"]["step"], round(r["sel"]["val"], 3),
                      {k: round(v["acc"], 3) for k, v in r["sel"].items() if k.startswith("L")}, flush=True)


if __name__ == "__main__":
    main()
