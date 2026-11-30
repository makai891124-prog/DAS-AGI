"""GPU experiments for the quaternion weight modes and the octonion substrate (see reports/cuda_hypercomplex_20261130).

    python run_hypercomplex_experiments.py analysis
    python run_hypercomplex_experiments.py group  --seeds 5
    python run_hypercomplex_experiments.py stream --seeds 5
    python run_hypercomplex_experiments.py summary

``group``   A5 / S5 word problems with the protocol of ``run_hyperworld_group.py`` (train lengths 3-40, select on
            40-256, test 256-1000) on the GPU, comparing the quaternion left-product state (``H``), the two-sided SO(4)
            state (``H-so4``) and the octonion substrate (``O``); ``R+`` prefixes add the +-1 sign channel.  At most
            ``--attempts`` restarts per run (the CPU protocol allowed 9).
``stream``  the byte-level perm stream of ``run_hyperworld_stream.py`` (variant M5, keep/reset gate) with the dense layers
            of the backbone swapped for QLinear / PHM / OLinear weights (``hyperworld.qweights``).
``analysis`` numerical properties: octonion associativity defect and the failure of a product scan, Lie-algebra dimensions,
            float32 drift, equivariance of the weight layers, and training-step cost of each substrate.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "reports" / "cuda_hypercomplex_20261130" / "results"
GROUP_GRID = {
    "A5_2": ["H", "H-so4", "O"],
    "S5_8": ["R+H", "R+H-so4", "R+O"],
}
STREAM_MODES = ["dense", "qlinear", "phm4", "olinear"]
BACKEND = "cuda"  # set by ``group --backend``; "torch" is the control that isolates the kernels from training noise


def _jsonl_done(path: Path, keys: tuple[str, ...]) -> set:
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done.add(tuple(r[k] for k in keys))
    return done


# ------------------------------------------------------------------ group tasks

def build_group(kind: str, V: int, C: int):
    from hyperworld.models import HyperWorldSeq
    from hyperworld.octonion import OctoWorldSeq

    ks = 1 if kind.startswith("R+") else 0
    base = kind.removeprefix("R+")
    if base == "H":
        return HyperWorldSeq(V, C, ks, 1, backend=BACKEND)
    if base == "H-so4":
        return HyperWorldSeq(V, C, ks, 1, backend=BACKEND, transition="two_sided")
    if base == "O":
        return OctoWorldSeq(V, C, ks, 1)
    raise ValueError(kind)


def run_group(task: str, kind: str, seed: int, steps: int, attempts: int) -> dict:
    import torch
    import torch.nn.functional as F

    from hyperworld.models import count_params
    from hyperworld.tasks import parse_task

    dev = "cuda"
    wp = parse_task(task)
    V, C = wp.vocab, wp.n_classes
    val = wp.sample(512, 40, 256, np.random.default_rng(10000 + seed))
    test = wp.sample(512, 256, 1000, np.random.default_rng(20000 + seed))

    @torch.no_grad()
    def evaluate(model, data):
        tok, y, L = data
        hits = 0
        for i in range(0, len(L), 128):
            x = torch.tensor(tok[i : i + 128], device=dev)
            out = model(F.one_hot(x, V).float(), x > 0)
            pred = out[torch.arange(x.shape[0], device=dev), torch.tensor(L[i : i + 128], device=dev) - 1].argmax(-1)
            hits += int((pred.cpu().numpy() == y[i : i + 128]).sum())
        return hits / len(L)

    lr, t0 = 1e-2, time.time()
    best_overall, used = (-1.0, None), 0
    for attempt in range(attempts):
        used += 1
        torch.manual_seed(seed * 100 + attempt)
        rng = np.random.default_rng(seed * 100 + attempt)
        model = build_group(kind, V, C).to(dev)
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
            x = torch.tensor(tok, device=dev)
            out = model(F.one_hot(x, V).float(), x > 0)
            logits = out[torch.arange(256, device=dev), torch.tensor(L, device=dev) - 1]
            loss = F.cross_entropy(logits, torch.tensor(y, device=dev))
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
            best_overall = best
        if best_overall[0] >= 0.9:
            break
    model = build_group(kind, V, C).to(dev)
    model.load_state_dict(best_overall[1])
    return {
        "task": task, "model": kind, "seed": seed,
        "val_40_256": best_overall[0], "test_256_1000": evaluate(model, test),
        "attempts": used, "params": count_params(model), "steps_per_attempt": steps,
        "seconds": round(time.time() - t0, 1),
    }


def cmd_group(a):
    global BACKEND
    BACKEND = a.backend
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / a.out
    done = _jsonl_done(path, ("task", "model", "seed"))
    for task, kinds in GROUP_GRID.items():
        if a.tasks and task not in a.tasks:
            continue
        for seed in range(a.seeds):
            for kind in kinds:
                if (a.kinds and kind not in a.kinds) or (task, kind, seed) in done:
                    continue
                r = run_group(task, kind, seed, a.steps, a.attempts)
                r["backend"] = BACKEND
                with path.open("a") as fh:
                    fh.write(json.dumps(r) + "\n")
                print(json.dumps(r), flush=True)


# ------------------------------------------------------------------ stream weight modes

def run_stream(mode: str, variant: str, seed: int, steps: int, bench: str) -> dict:
    import torch
    import torch.nn.functional as F

    import run_hyperworld_stream as rs
    from hyperworld.qweights import convert_linears
    from hyperworld.stream import ByteLM

    dev = "cuda"
    torch.manual_seed(seed)
    maker, (lo, hi), lens, _, _ = rs.TRACE[bench]
    B, T = rs.TRACE_B[bench], rs.CODE_T
    rng = np.random.default_rng(777 + seed + (0 if bench == "code" else 1000))
    data, mask = rs.program_stream(rng, steps * B * T + T + 1, lo, hi, maker)
    arr = rs._bytes_tensor(data).to(dev)
    mask = mask.to(dev)
    model = ByteLM(variant, backend="cuda")
    rep = convert_linears(model, mode)
    model = model.to(dev)
    opt = rs._opt(model, rs.CODE_LR)
    warm = steps // 15
    preq, preq_acc = [], []
    torch.cuda.synchronize()
    t0 = time.time()
    for i in range(steps):
        lr = rs.CODE_LR * (min(1.0, (i + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * i / steps))))
        off = i * B * T
        c = arr[off : off + B * T + 1]
        x, y = c[:-1].view(B, T), c[1:].view(B, T)
        m = mask[off + 1 : off + B * T + 1].view(B, T)
        for g in opt.param_groups:
            g["lr"] = lr
        logits, aux = model(x)
        ce = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        (ce + aux).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        preq.append(float(ce.detach()) / rs.LN2)
        if bool(m.any()):
            preq_acc.append(float((logits.detach().argmax(-1)[m] == y[m]).float().mean()))
    torch.cuda.synchronize()
    sec = time.time() - t0
    model.eval()
    q = steps // 4
    res = {
        "bench": bench, "variant": variant, "mode": mode, "seed": seed, "steps": steps,
        "params": sum(p.numel() for p in model.parameters()), "converted_layers": len(rep["converted"]),
        "preq_bpb_last25": float(np.mean(preq[-q:])), "preq_answer_acc_last25": float(np.mean(preq_acc[-q:])),
        "bytes_per_s": steps * B * T / sec, "seconds": round(sec, 1),
    }
    for L in lens:
        res[f"L{L}"] = _accuracy(model, rs, seed, L, bench, dev)
    return res


def _accuracy(model, rs, seed, L, bench, dev):
    import torch

    x, pos, ans = rs._code_eval_set(seed, L, prefix=True, bench=bench)
    hits, tot = 0, 0
    with torch.no_grad():
        for i in range(0, x.shape[0], 16):
            logits, _ = model(x[i : i + 16].to(dev))
            for j in range(logits.shape[0]):
                p = torch.tensor(pos[i + j], device=dev) - 1
                pred = logits[j, p].argmax(-1) - ord("0")
                ok = (pred.cpu() == torch.tensor(ans[i + j])).numpy()
                hits += int(ok.sum())
                tot += ok.size
    return {"acc": hits / tot}


def cmd_stream(a):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "stream_weight_runs.jsonl"
    done = _jsonl_done(path, ("bench", "variant", "mode", "seed"))
    for seed in range(a.seeds):
        for mode in STREAM_MODES:
            if ("perm", a.variant, mode, seed) in done:
                continue
            r = run_stream(mode, a.variant, seed, a.steps, "perm")
            with path.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(r["mode"], r["seed"], r["params"], round(r["preq_answer_acc_last25"], 3),
                  {k: round(v["acc"], 3) for k, v in r.items() if k.startswith("L")}, r["seconds"], flush=True)


# ------------------------------------------------------------------ analysis

def cmd_analysis(a):
    import torch

    from hyperworld import octonion as oc
    from hyperworld import qweights as qw
    from hyperworld.algebra import qexp
    from hyperworld.models import HyperWorldSeq

    OUT.mkdir(parents=True, exist_ok=True)
    D = torch.float64
    res: dict = {}

    g = torch.Generator().manual_seed(0)
    unit = lambda *s: torch.nn.functional.normalize(torch.randn(*s, generator=g, dtype=D), dim=-1)
    # 1. associativity defect of random unit octonions / quaternions
    x, y, z = unit(10000, 8), unit(10000, 8), unit(10000, 8)
    pad = torch.zeros(10000, 4, dtype=D)
    xq, yq, zq = (torch.cat((unit(10000, 4), pad), -1) for _ in range(3))
    res["associativity_defect_mean"] = {
        "octonion": float(oc.associativity_defect(x, y, z).mean()),
        "quaternion_embedded": float(oc.associativity_defect(xq, yq, zq).abs().max()),
    }
    # 2. a parallel *product* scan vs the true recurrence, by sequence length
    naive = {}
    for T in (2, 4, 8, 16, 32, 64, 128, 256):
        a = oc.oexp(torch.randn(64, T, 1, 7, generator=g, dtype=D))
        ref = oc.sequential_states(a)
        mat = oc.matrix_scan(a)
        aq = torch.cat((qexp(torch.randn(64, T, 1, 3, generator=g, dtype=D)), torch.zeros(64, T, 1, 4, dtype=D)), -1)
        refq = oc.sequential_states(aq)
        naive[T] = {
            "naive_product_scan_max_err": float((oc.naive_scan(a) - ref).abs().max()),
            "naive_product_scan_rel_err_last": float((oc.naive_scan(a)[:, -1] - ref[:, -1]).norm(dim=-1).mean()),
            "matrix_scan_max_err": float((mat - ref).abs().max()),
            "quaternion_control_naive_err": float((oc.naive_scan(aq) - refq).abs().max()),
        }
    res["scan_vs_recurrence_by_T"] = naive
    # 3. Lie algebra dimensions
    e = torch.eye(8, dtype=D)
    L = oc.lmat(e[1:])
    biv = torch.stack([L[i] @ L[j] - L[j] @ L[i] for i in range(7) for j in range(i + 1, 7)])
    Lq = torch.stack([qw.hamilton_matrix(e[i, :4].view(1, 1, 4)) for i in range(1, 4)])
    res["lie_algebra_dim"] = {
        "octonion_generators_L(e_i)": oc.lie_closure_dim(L),
        "octonion_even_part_[L_i,L_j]": oc.lie_closure_dim(biv),
        "quaternion_generators_L(i,j,k)": oc.lie_closure_dim(Lq),
        "two_sided_SO4": 6,
    }
    # 4. float32 drift of the octonion matrix scan against float64 (T = 1000)
    a64 = oc.oexp(torch.randn(8, 1000, 1, 7, generator=g, dtype=D))
    h64 = oc.matrix_scan(a64)
    h32 = oc.matrix_scan(a64.float())
    res["float32_drift_T1000"] = {
        "max_abs_err": float((h32.double() - h64).abs().max()),
        "max_norm_deviation": float((h32.norm(dim=-1) - 1).abs().max()),
    }
    # 5. weight layers
    layers = {"dense": torch.nn.Linear(64, 128, bias=False), "qlinear": qw.QLinear(64, 128, bias=False),
              "phm4": qw.PHMLinear(64, 128, bias=False), "olinear": qw.OLinear(64, 128, bias=False)}
    res["weight_layers_64x128"] = {
        k: {"params": sum(p.numel() for p in m.parameters()),
            "right_equivariance_error": (qw.right_equivariance_error(m) if k in ("qlinear", "olinear") else None)}
        for k, m in layers.items()
    }
    # 6. training-step cost of the substrates (fwd+bwd+AdamW, B=256)
    if torch.cuda.is_available():
        res["step_ms"] = _step_costs(HyperWorldSeq, oc.OctoWorldSeq)
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def _step_costs(HyperWorldSeq, OctoWorldSeq) -> dict:
    import torch
    import torch.nn.functional as F

    out = {}
    for T in (40, 256):
        V, C, B = 8, 120, 256
        tok = torch.randint(1, V, (B, T), device="cuda")
        u, mask = F.one_hot(tok, V).float(), torch.ones(B, T, dtype=torch.bool, device="cuda")
        y = torch.randint(0, C, (B,), device="cuda")
        makers = {
            "quaternion_torch": lambda: HyperWorldSeq(V, C, 1, 1),
            "quaternion_cuda": lambda: HyperWorldSeq(V, C, 1, 1, backend="cuda"),
            "so4_cuda": lambda: HyperWorldSeq(V, C, 1, 1, backend="cuda", transition="two_sided"),
            "octonion_matrix_scan": lambda: OctoWorldSeq(V, C, 1, 1),
        }
        for name, mk in makers.items():
            model = mk().cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

            def step():
                loss = F.cross_entropy(model(u, mask)[:, -1], y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

            for _ in range(5):
                step()
            ts = []
            for _ in range(30):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                step()
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1e3)
            out[f"{name}@T{T}"] = float(np.median(ts))
    return out


# ------------------------------------------------------------------ summary

def cmd_summary(a):
    from hyperworld.gate import bootstrap_ci, claim_gate

    out: dict = {"group": {}, "stream_weights": {}, "gates": {}}
    gp = OUT / "group_runs.jsonl"
    if gp.exists():
        rows = [json.loads(line) for line in gp.read_text().splitlines()]
        by: dict = {}
        for r in rows:
            by.setdefault((r["task"], r["model"]), []).append(r)
        for (task, model), rs_ in sorted(by.items()):
            rs_.sort(key=lambda r: r["seed"])
            out["group"].setdefault(task, {})[model] = {
                "n": len(rs_), "params": rs_[0]["params"],
                "val": [r["val_40_256"] for r in rs_], "test": [r["test_256_1000"] for r in rs_],
                "test_mean_ci": bootstrap_ci([r["test_256_1000"] for r in rs_]),
                "solved_seeds(test>=0.99)": int(sum(r["test_256_1000"] >= 0.99 for r in rs_)),
                "attempts": [r["attempts"] for r in rs_],
            }
        for task, kinds in GROUP_GRID.items():
            base = kinds[0]
            for other in kinds[1:]:
                rc = {r["seed"]: r for r in by.get((task, base), [])}
                rv = {r["seed"]: r for r in by.get((task, other), [])}
                seeds = sorted(set(rc) & set(rv))
                if len(seeds) >= 3:
                    out["gates"][f"{task}:{other}_vs_{base}:test"] = claim_gate(
                        [rc[s]["test_256_1000"] for s in seeds], [rv[s]["test_256_1000"] for s in seeds], lower_is_better=False)
    sp = OUT / "stream_weight_runs.jsonl"
    if sp.exists():
        rows = [json.loads(line) for line in sp.read_text().splitlines()]
        by = {}
        for r in rows:
            by.setdefault(r["mode"], []).append(r)
        for mode, rs_ in by.items():
            rs_.sort(key=lambda r: r["seed"])
            d = {"n": len(rs_), "params": rs_[0]["params"], "bytes_per_s": float(np.mean([r["bytes_per_s"] for r in rs_]))}
            for key in ("preq_bpb_last25", "preq_answer_acc_last25"):
                d[key] = bootstrap_ci([r[key] for r in rs_])
            for L in (16, 32, 64, 128):
                d[f"L{L}"] = bootstrap_ci([r[f"L{L}"]["acc"] for r in rs_])
            out["stream_weights"][mode] = d
        for other in STREAM_MODES[1:]:
            rc = {r["seed"]: r for r in by.get("dense", [])}
            rv = {r["seed"]: r for r in by.get(other, [])}
            seeds = sorted(set(rc) & set(rv))
            if len(seeds) >= 3:
                for key, lower in (("preq_answer_acc_last25", False), ("preq_bpb_last25", True)):
                    out["gates"][f"perm:{other}_vs_dense:{key}"] = claim_gate(
                        [rc[s][key] for s in seeds], [rv[s][key] for s in seeds], lower_is_better=lower)
    (OUT / "experiments_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("group")
    g.add_argument("--seeds", type=int, default=5)
    g.add_argument("--steps", type=int, default=4000)
    g.add_argument("--attempts", type=int, default=4)
    g.add_argument("--tasks", nargs="*", default=None)
    g.add_argument("--kinds", nargs="*", default=None, help="restrict to these model kinds, e.g. H")
    g.add_argument("--backend", default="cuda", choices=("cuda", "torch"))
    g.add_argument("--out", default="group_runs.jsonl")
    s = sub.add_parser("stream")
    s.add_argument("--seeds", type=int, default=5)
    s.add_argument("--steps", type=int, default=1500)
    s.add_argument("--variant", default="M5")
    sub.add_parser("analysis")
    sub.add_parser("summary")
    a = ap.parse_args()
    {"group": cmd_group, "stream": cmd_stream, "analysis": cmd_analysis, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
