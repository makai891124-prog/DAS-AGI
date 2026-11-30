"""Rust port vs PyTorch CPU / GPU / CUDA extension: measurement harness and report tables.

    python bench_rust_vs_python.py run    --parts primitives,models,octo,toolkit,e2e --out reports/rust_port_20261202/results
    python bench_rust_vs_python.py report --results reports/rust_port_20261202/results

``run`` measures the Python side with the *same* harness, shapes and training step as ``bench_hyperworld_cuda.py``
(median wall-clock of a full step: forward + loss + backward + clip 1.0 + AdamW) and writes ``bench_python.json``.  The Rust
side is produced by the ``hw`` binary (``hw bench``, ``hw train``, ``hw verify --json``); ``report`` merges everything into
``tables.md`` and the figures.  Run the two sides one after the other, never concurrently: both use all CPU threads.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


# ------------------------------------------------------------------------------------------------- measurement
def part_primitives(shapes, iters, cpu_iters):
    import torch
    import bench_hyperworld_cuda as bh
    from hyperworld.algebra import qexp, qmul
    from hyperworld.algebra import quad_features as quad_torch
    from hyperworld.scan import make_affine_quat_mul, prefix_scan

    rows = bh.bench_primitives(shapes, iters)  # GPU torch vs CUDA extension (float32)
    by_key = {(r["op"], r["B"], r["T"], r["K"]): r for r in rows}
    for (B, T, K) in shapes:
        g = torch.Generator().manual_seed(0)
        a = qexp(torch.randn(B, T, K, 3, generator=g, dtype=torch.float64) * 1.3).float().requires_grad_()
        lam = torch.sigmoid(torch.randn(B, T, K, 1)).requires_grad_()
        anchor = torch.nn.functional.normalize(torch.randn(B, T, K, 4), dim=-1).requires_grad_()
        ident = torch.zeros(B, 1, K, 4)
        ident[..., 0] = 1.0
        g3 = (torch.randn(B, T, K, 3) * 1.3).requires_grad_()

        def reset(a, lam, anchor):
            el = torch.cat((lam, a, (1 - lam) * anchor), -1)
            x0 = torch.cat((torch.zeros_like(lam[:, :1]), ident, ident), -1)
            return prefix_scan(torch.cat((x0, el), 1), make_affine_quat_mul(qmul))[:, 1:, ..., 5:9]

        cases = {
            "prefix_product": (lambda x: prefix_scan(x, qmul), (a,)),
            "reset_scan": (reset, (lam, a, anchor)),
            "exp+quad": (lambda x: quad_torch(qexp(x)), (g3,)),
        }
        # argument order of reset() is (a, lam, anchor)
        cases["reset_scan"] = (reset, (a, lam, anchor))
        for name, (f, args) in cases.items():
            with torch.no_grad():
                fwd = bh.timeit(lambda: f(*args), cpu_iters, 1, cuda=False)
            both = bh.timeit(bh._fwd_bwd(f, *args), cpu_iters, 1, cuda=False)
            by_key[(name, B, T, K)]["cpu_torch_fwd"] = fwd
            by_key[(name, B, T, K)]["cpu_torch_fwdbwd"] = both
            print(f"  cpu torch {name:15s} B={B:<4d} T={T:<5d} K={K:<3d} fwd {fwd['median_ms']:9.3f} ms  "
                  f"fwd+bwd {both['median_ms']:9.3f} ms", flush=True)
    return rows


def octo_task(B, T, ks, kq, vocab_task="S5_8"):
    import torch
    import torch.nn.functional as F
    from hyperworld.octonion import OctoWorldSeq
    from hyperworld.tasks import parse_task

    wp = parse_task(vocab_task)
    V, C = wp.vocab, wp.n_classes
    rng = np.random.default_rng(123)
    tok, y, L = wp.sample(B, T, T, rng)
    x = torch.tensor(tok)
    batch = (F.one_hot(x, V).float(), x > 0, torch.tensor(y), torch.tensor(L))

    def make(device):
        torch.manual_seed(0)
        model = OctoWorldSeq(V, C, sign_channels=ks, channels=kq).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
        b = tuple(t.to(device) for t in batch)

        def step():
            oh, mask, yy, LL = b
            out = model(oh, mask)
            loss = F.cross_entropy(out[torch.arange(oh.shape[0], device=oh.device), LL - 1], yy)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        return step

    return f"OctoWorldSeq[{'R+H' if ks else 'H'},K={kq}] B={B} T={T}", make


def part_octo(configs, iters, cpu_iters):
    import torch
    import bench_hyperworld_cuda as bh

    out = []
    for (B, T, ks, kq) in configs:
        name, make = octo_task(B, T, ks, kq)
        res = {"task": name, "tokens_per_step": B * T, "modes": {}}
        for label, dev, n, cuda in (("cpu_torch", "cpu", cpu_iters, False), ("gpu_torch", "cuda", iters, True)):
            step = make(dev)
            tm = bh.timeit(step, n, 2, cuda=cuda)
            tm["tokens_per_s"] = B * T / (tm["median_ms"] / 1000.0)
            res["modes"][label] = tm
            print(f"  {name:36s} {label:10s} {tm['median_ms']:9.2f} ms/step {tm['tokens_per_s']:12.0f} tok/s", flush=True)
        out.append(res)
    return out


def part_toolkit():
    import torch
    import run_symmetry_in_time as sit

    if torch.cuda.is_available():
        torch.zeros(1, device="cuda")  # CUDA context creation is not part of the experiments
    rows = {}
    for name in ("e1_groups", "e2_exact_tracking", "e3_ceiling", "e4_dictionary", "e5_horizon", "e6_snap", "e7_rb_gpu",
                 "e8_compile"):
        t0 = time.perf_counter()
        getattr(sit, name)()
        rows[name.split("_")[0]] = time.perf_counter() - t0
        print(f"  {name}: {rows[name.split('_')[0]]:.3f}s", flush=True)
    return rows


def part_e2e(seeds, steps, workers):
    from run_hyperworld_group import run_one

    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(run_one, "A5_2", "H", s, steps) for s in range(seeds)]
        runs = [f.result() for f in futs]
    wall = time.time() - t0
    for r in runs:
        print(f"  seed {r['seed']}: val {r['val_40_256']:.4f} test {r['test_256_1000']:.4f} attempts {r['attempts']} "
              f"{r['seconds']}s", flush=True)
    return {"runs": runs, "wall_seconds": wall, "workers": workers, "torch_threads_per_worker": 1}


def part_s5(seeds, steps, workers):
    from run_hyperworld_group import run_one

    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(run_one, "S5_8", "R+H", s, steps) for s in range(seeds)]
        runs = [f.result() for f in futs]
    for r in runs:
        print(f"  seed {r['seed']}: val {r['val_40_256']:.4f} test {r['test_256_1000']:.4f} attempts {r['attempts']} "
              f"{r['seconds']}s", flush=True)
    return {"runs": runs, "wall_seconds": time.time() - t0, "workers": workers, "torch_threads_per_worker": 1}


def environment():
    import torch

    env = {"torch": torch.__version__, "python": platform.python_version(), "platform": platform.platform(),
           "cpu": platform.processor(), "cpu_threads": torch.get_num_threads()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        env.update({"gpu": p.name, "cuda_runtime": torch.version.cuda})
    return env


def cmd_run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "bench_python.json"
    res = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    res["env"] = environment()
    parts = a.parts.split(",")
    shapes = [(256, 40, 1), (512, 1000, 1), (16, 256, 8), (32, 256, 8), (64, 256, 32), (64, 1000, 32), (4, 8192, 8),
              (1, 16384, 64)]
    if "primitives" in parts:
        print("== primitives")
        res["primitives"] = part_primitives(shapes, a.iters, a.cpu_iters)
    if "models" in parts:
        import bench_hyperworld_cuda as bh

        print("== training steps")
        tasks = [bh.group_task(256, 40, 1, 1), bh.group_task(256, 256, 1, 1), bh.group_task(64, 256, 32, 1)]
        res["models"] = [bh.bench_model(t, a.iters, a.cpu_iters, True) for t in tasks]
    if "octo" in parts:
        print("== octonion training steps")
        res["octo"] = part_octo([(256, 40, 1, 1), (64, 256, 1, 4)], a.iters, a.cpu_iters)
    if "toolkit" in parts:
        print("== toolkit (e1-e8)")
        res["toolkit"] = part_toolkit()
    if "e2e" in parts:
        print("== end-to-end A5 (original CPU protocol, torch threads = 1 per worker)")
        res["e2e"] = part_e2e(a.seeds, 4000, a.workers)
    if "s5" in parts:
        print("== S5_8 R+H, original CPU protocol (not in the default parts: slow)")
        res["s5"] = part_s5(a.s5_seeds, 4000, a.s5_workers)
    path.write_text(json.dumps(res, indent=1))
    print("wrote", path)


# ------------------------------------------------------------------------------------------------------ report
def load(path):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else None


def fmt(x, nd=0):
    return f"{x:,.{nd}f}"


def fisher_exact(a, b, c, d):
    """Two-sided Fisher exact p-value for the table [[a, b], [c, d]] (sum of all tables no more likely than the observed one)."""
    r1, r2, c1, n = a + b, c + d, a + c, a + b + c + d
    denom = math.comb(n, c1)
    prob = lambda x: math.comb(r1, x) * math.comb(r2, c1 - x) / denom
    p_obs = prob(a)
    return min(1.0, sum(prob(x) for x in range(max(0, c1 - r2), min(r1, c1) + 1) if prob(x) <= p_obs * (1 + 1e-9)))


def cmd_report(a):
    res = Path(a.results)
    py = load(res / "bench_python.json") or {}
    rs = load(res / "bench_rust_portable.json") or {}
    rn = load(res / "bench_rust_native.json")
    tr = load(res / "train_rust_a5_f32.json")
    ver = load(res / "verify_rust.json")
    md = []

    # ---- training step throughput
    md.append("### Training steps (forward + backward + clip + AdamW), tokens/s\n")
    md.append("| config | torch CPU (original) | torch GPU | torch GPU + graph | CUDA ext GPU | CUDA ext + graph | **Rust CPU, dense** | **Rust CPU, fused (last)** | Rust fused / CUDA+graph | Rust fused / torch CPU | Rust dense / torch CPU |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    rust_models = {(m["config"], m["dtype"], m["mode"]): m for m in rs.get("models", [])}
    for m in py.get("models", []):
        name = m["task"]
        mo = m["modes"]
        r_last = rust_models.get((name, "f32", "last"))
        r_dense = rust_models.get((name, "f32", "dense"))
        if not (r_last and r_dense):
            continue
        cpu = mo["cpu_torch"]["tokens_per_s"]
        g = mo["gpu_cuda+graph"]["tokens_per_s"]
        md.append(f"| {name} | {fmt(cpu)} | {fmt(mo['gpu_torch']['tokens_per_s'])} | {fmt(mo['gpu_torch+graph']['tokens_per_s'])} | "
                  f"{fmt(mo['gpu_cuda']['tokens_per_s'])} | {fmt(g)} | {fmt(r_dense['tokens_per_s'])} | {fmt(r_last['tokens_per_s'])} | "
                  f"{r_last['tokens_per_s'] / g:.2f} | {r_last['tokens_per_s'] / cpu:.0f} | {r_dense['tokens_per_s'] / cpu:.1f} |")
    md.append("")
    md.append("### Octonion training steps (no CUDA kernel exists), tokens/s\n")
    md.append("| config | torch CPU | torch GPU | Rust CPU dense | Rust CPU fused | Rust fused / torch CPU | Rust fused / torch GPU |")
    md.append("|---|---|---|---|---|---|---|")
    for m in py.get("octo", []):
        name = m["task"]
        r_last = rust_models.get((name, "f32", "last"))
        r_dense = rust_models.get((name, "f32", "dense"))
        if not (r_last and r_dense):
            continue
        c, g = m["modes"]["cpu_torch"]["tokens_per_s"], m["modes"]["gpu_torch"]["tokens_per_s"]
        md.append(f"| {name} | {fmt(c)} | {fmt(g)} | {fmt(r_dense['tokens_per_s'])} | {fmt(r_last['tokens_per_s'])} | "
                  f"{r_last['tokens_per_s'] / c:.0f} | {r_last['tokens_per_s'] / g:.1f} |")
    md.append("")

    # ---- ablations
    md.append("### Rust ablations (tokens/s)\n")
    md.append("| config | f32 fused | f64 fused | f32 dense | f64 dense | f32/f64 (fused) | fused/dense (f32) |")
    md.append("|---|---|---|---|---|---|---|")
    for cfg in sorted({m["config"] for m in rs.get("models", [])}):
        g = lambda d, mo: rust_models.get((cfg, d, mo), {}).get("tokens_per_s", float("nan"))
        md.append(f"| {cfg} | {fmt(g('f32','last'))} | {fmt(g('f64','last'))} | {fmt(g('f32','dense'))} | {fmt(g('f64','dense'))} | "
                  f"{g('f32','last') / g('f64','last'):.2f} | {g('f32','last') / g('f32','dense'):.1f} |")
    md.append("")
    if rn:
        nat = {(m["config"], m["dtype"], m["mode"]): m for m in rn.get("models", [])}
        md.append("Portable build (x86-64 baseline) vs `-C target-cpu=native` (tokens/s, f32 fused):\n")
        md.append("| config | portable | native | native / portable |")
        md.append("|---|---|---|---|")
        for (cfg, d, mo), m in sorted(rust_models.items()):
            if d == "f32" and mo == "last" and (cfg, d, mo) in nat:
                n = nat[(cfg, d, mo)]["tokens_per_s"]
                md.append(f"| {cfg} | {fmt(m['tokens_per_s'])} | {fmt(n)} | {n / m['tokens_per_s']:.2f} |")
        md.append("")

    # ---- thread scaling
    if rs.get("scaling"):
        md.append("### Thread scaling (Rust, f32; speed-up over 1 thread)\n")
        names = []
        for row in rs["scaling"][0]["rows"]:
            names.append(row.get("config") or f"{row['op']} B={row['B']} T={row['T']} K={row['K']} (fwd+bwd)")
        md.append("| threads | " + " | ".join(names) + " |")
        md.append("|---|" + "---|" * len(names))
        base = None
        for s in rs["scaling"]:
            vals = []
            for row in s["rows"]:
                vals.append(row["tokens_per_s"] if "tokens_per_s" in row else 1000.0 / row["fwdbwd"]["median_ms"])
            base = base or vals
            md.append(f"| {s['threads']} | " + " | ".join(f"{v / b:.2f}x" for v, b in zip(vals, base)) + " |")
        md.append("")

    # ---- primitives
    md.append("### Scan primitives (float32), million quaternion products / s (fwd+bwd)\n")
    md.append("| op | B | T | K | torch CPU | torch GPU | CUDA ext | Rust 1 thread | Rust auto | Rust auto / torch CPU | Rust auto / torch GPU | Rust auto / CUDA |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    rprim = {(r["op"], r["B"], r["T"], r["K"], r["dtype"], r["variant"]): r for r in rs.get("primitives", [])}
    for p in py.get("primitives", []):
        key = (p["op"], p["B"], p["T"], p["K"])
        n = p["B"] * p["T"] * p["K"]
        mq = lambda ms: n / (ms / 1000.0) / 1e6
        auto = rprim.get(key + ("f32", "auto"))
        ser = rprim.get(key + ("f32", "serial"))
        if not auto:
            continue
        t_cpu = mq(p["cpu_torch_fwdbwd"]["median_ms"])
        t_gpu = mq(p["torch_fwdbwd"]["median_ms"])
        c_gpu = mq(p["cuda_fwdbwd"]["median_ms"])
        ra = auto["fwdbwd_mquat_per_s"]
        rser = f"{ser['fwdbwd_mquat_per_s']:,.1f}" if ser else "-"
        md.append(f"| {p['op']} | {p['B']} | {p['T']} | {p['K']} | {t_cpu:,.1f} | {t_gpu:,.1f} | {c_gpu:,.1f} | {rser} | {ra:,.1f} | "
                  f"{ra / t_cpu:.1f} | {ra / t_gpu:.2f} | {ra / c_gpu:.2f} |")
    md.append("")

    # ---- toolkit
    te5 = load(res / "bench_rust_toolkit.json")
    if te5 and py.get("toolkit"):
        e5 = te5["toolkit_e5"]
        md.append("### Exact toolkit, like-for-like: e5 (error-horizon experiment, full workload)\n")
        md.append("Same grid as `run_symmetry_in_time.py::e5_horizon`: 4 error sizes x 3 noise models x 24 trials, horizon 40 (r/c)^2 capped at 40000 steps.\n")
        md.append("| | seconds | speed-up |")
        md.append("|---|---|---|")
        md.append(f"| Python (torch/numpy) | {py['toolkit']['e5']:.3f} | 1x |")
        md.append(f"| **Rust** (24 threads) | {e5['seconds']:.3f} | **{py['toolkit']['e5'] / e5['seconds']:.0f}x** |")
        md.append("")
        pyres = ROOT / "reports" / "symmetry_in_time_20261201" / "results" / "sit_results.json"
        if pyres.exists():
            pj = json.loads(pyres.read_text(encoding="utf-8-sig"))["e5_horizon"]["rows"]
            md.append("Measured horizons (median first failure, steps) - the worst-case rows are deterministic and agree exactly; i.i.d. rows differ by sampling noise (different RNG, 24 trials):\n")
            md.append("| eps (rad) | worst case, Python | worst case, Rust | iid, Python | iid, Rust |")
            md.append("|---|---|---|---|---|")
            for pr_, rr_ in zip(pj, e5["rows"]):
                md.append(f"| {rr_['eps_rad']} | {pr_['worst_case_S_power_coherent']['median_first_failure']:g} | "
                          f"{rr_['worst_case_S_power_coherent']['median_first_failure']:g} | "
                          f"{pr_['random_iid']['median_first_failure']:g} | {rr_['random_iid']['median_first_failure']:g} |")
            md.append("")
    if ver and py.get("toolkit"):
        tp = sum(py["toolkit"].values())
        trs = sum(c["seconds"] for c in ver["checks"])
        md.append("### `hw verify` (30 self-checks, e1-e8) vs the Python experiment scripts\n")
        md.append("**Not like-for-like**: `hw verify` is a reduced self-check suite (e.g. e5 is one error size, e7 runs a CPU roll-back test), "
                  "so only the e5 row above is a fair speed comparison.\n")
        md.append("| | seconds |")
        md.append("|---|---|")
        md.append(f"| Python experiments e1-e8 (full workloads) | {tp:.2f} |")
        md.append(f"| `hw verify`, all 30 checks | {trs:.2f} |")
        md.append("")

    # ---- S5 cross-check
    s5py = (py.get("s5") or {}).get("runs")
    s5rs = {k: load(res / f"{f}.json") for k, f in (("pygens", "train_rust_s5_pygens_f32_n20"), ("own", "train_rust_s5_f32_n20"))}
    if s5py and any(s5rs.values()):
        md.append("### S5_8 (R+H, 2,587 parameters, 4000 steps x up to 9 attempts): does Rust learn the same task as often as Python?\n")
        md.append("| implementation | task generators | seeds | seeds solved (val >= 0.9) | test >= 0.99 | attempts | solved per attempt |")
        md.append("|---|---|---|---|---|---|---|")

        def row(label, gens, runs):
            solved = sum(r["val_40_256"] >= 0.9 for r in runs)
            att = sum(r["attempts"] for r in runs)
            md.append(f"| {label} | {gens} | {len(runs)} | {solved}/{len(runs)} | {sum(r['test_256_1000'] >= 0.99 for r in runs)}/{len(runs)} | "
                      f"{att} | {solved}/{att} = {solved / att:.1%} |")
            return solved, len(runs)

        a = row("Python original protocol (CPU)", "Python (numpy draw)", s5py)
        b = row("Rust f32", "identical to Python (`--gens`)", s5rs["pygens"]["runs"]) if s5rs["pygens"] else None
        if s5rs["own"]:
            row("Rust f32", "2 standard + 6 drawn by the Rust RNG", s5rs["own"]["runs"])
        md.append("")
        if b:
            md.append(f"Two-sided Fisher exact test on seeds solved, Python {a[0]}/{a[1]} vs Rust {b[0]}/{b[1]} (same generators): p = {fisher_exact(a[0], a[1] - a[0], b[0], b[1] - b[0]):.2f}.\n")

    # ---- end to end
    if tr and py.get("e2e"):
        md.append("### End-to-end A5_2 training (5 seeds, 4000 steps per attempt, up to 9 attempts, 672-parameter model)\n")
        pr = py["e2e"]["runs"]
        md.append("| implementation | wall s (5 seeds) | s per attempt (wall; = CPU-s for 1-thread rows) | attempts per seed | mean test acc (256-1000) | seeds >= 0.99 |")
        md.append("|---|---|---|---|---|---|")
        py_cpu = sum(r["seconds"] for r in pr) / sum(r["attempts"] for r in pr)
        md.append(f"| Python original, CPU, {py['e2e']['workers']} processes x 1 thread | {py['e2e']['wall_seconds']:.1f} | {py_cpu:.1f} | "
                  f"{[r['attempts'] for r in pr]} | {np.mean([r['test_256_1000'] for r in pr]):.3f} | {sum(r['test_256_1000'] >= 0.99 for r in pr)}/{len(pr)} |")
        for label, fname in (("Rust f32, all threads", "train_rust_a5_f32"), ("Rust f32, 1 thread", "train_rust_a5_f32_1thread"),
                             ("Rust f32, all threads, dense dataflow", "train_rust_a5_f32_dense"),
                             ("Rust f64, all threads", "train_rust_a5_f64")):
            t = load(res / f"{fname}.json")
            if not t:
                continue
            rr = t["runs"]
            per_attempt = sum(r["seconds"] for r in rr) / sum(r["attempts"] for r in rr)
            md.append(f"| {label} ({rr[0]['threads']} threads) | {t['total_seconds']:.2f} | {per_attempt:.2f} | {[r['attempts'] for r in rr]} | "
                      f"{t['mean_test']:.3f} | {sum(r['test_256_1000'] >= 0.99 for r in rr)}/{len(rr)} |")
        md.append("")
        n20 = load(res / "train_rust_a5_f32_n20.json")
        octo = load(res / "train_rust_a5_octo_f32.json")
        if n20 or octo:
            md.append("Rust statistics over more seeds (only possible because it is fast):\n")
            md.append("| model | seeds | wall s | mean test | seeds >= 0.99 | seeds = 1.000 |")
            md.append("|---|---|---|---|---|---|")
            for label, t in (("A5 H (672 params), f32", n20), ("A5 octonion O (2248 params), f32, 5 seeds", octo)):
                if t:
                    accs = [r["test_256_1000"] for r in t["runs"]]
                    md.append(f"| {label} | {len(accs)} | {t['total_seconds']:.1f} | {np.mean(accs):.3f} | "
                              f"{sum(a >= 0.99 for a in accs)}/{len(accs)} | {sum(a >= 0.9999 for a in accs)}/{len(accs)} |")
            md.append("")
    (res / "tables.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    figures(res, py, rs, rn)


def figures(res, py, rs, rn):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = res.parent / "figures"
    fig_dir.mkdir(exist_ok=True)
    rust_models = {(m["config"], m["dtype"], m["mode"]): m for m in rs.get("models", [])}
    labels, series = [], {"torch CPU": [], "torch GPU+graph": [], "CUDA ext+graph": [], "Rust CPU dense": [], "Rust CPU fused": []}
    for m in py.get("models", []):
        r_last = rust_models.get((m["task"], "f32", "last"))
        r_dense = rust_models.get((m["task"], "f32", "dense"))
        if not r_last:
            continue
        labels.append(m["task"].replace("HyperWorldSeq", "HWS").replace(" ", "\n", 1))
        mo = m["modes"]
        series["torch CPU"].append(mo["cpu_torch"]["tokens_per_s"])
        series["torch GPU+graph"].append(mo["gpu_torch+graph"]["tokens_per_s"])
        series["CUDA ext+graph"].append(mo["gpu_cuda+graph"]["tokens_per_s"])
        series["Rust CPU dense"].append(r_dense["tokens_per_s"])
        series["Rust CPU fused"].append(r_last["tokens_per_s"])
    if labels:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        w = 0.16
        for i, (k, v) in enumerate(series.items()):
            ax.bar(np.arange(len(labels)) + (i - 2) * w, v, w, label=k)
        ax.set_yscale("log")
        ax.set_xticks(range(len(labels)), labels)
        ax.set_ylabel("training tokens / s (log)")
        ax.legend(fontsize=8)
        ax.set_title("Training-step throughput: PyTorch CPU / GPU / CUDA extension vs Rust CPU")
        fig.tight_layout()
        fig.savefig(fig_dir / "rust_training_throughput.png", dpi=140)
        plt.close(fig)
    if rs.get("scaling"):
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        th = [s["threads"] for s in rs["scaling"]]
        n_rows = len(rs["scaling"][0]["rows"])
        for j in range(n_rows):
            row0 = rs["scaling"][0]["rows"][j]
            vals = [(s["rows"][j].get("tokens_per_s") or 1000.0 / s["rows"][j]["fwdbwd"]["median_ms"]) for s in rs["scaling"]]
            name = row0.get("config") or f"{row0['op']} B={row0['B']} T={row0['T']} K={row0['K']}"
            ax.plot(th, [v / vals[0] for v in vals], marker="o", label=name)
        ax.plot(th, th, "k--", lw=0.8, label="ideal")
        ax.set_xlabel("rayon threads")
        ax.set_ylabel("speed-up vs 1 thread")
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(fig_dir / "rust_thread_scaling.png", dpi=140)
        plt.close(fig)
    prim = py.get("primitives", [])
    rprim = {(r["op"], r["B"], r["T"], r["K"], r["dtype"], r["variant"]): r for r in rs.get("primitives", [])}
    if prim and rprim:
        fig, ax = plt.subplots(figsize=(10, 4.2))
        shapes = [(p["B"], p["T"], p["K"]) for p in prim if p["op"] == "prefix_product"]
        x = np.arange(len(shapes))
        for i, (label, fn) in enumerate((
                ("torch CPU", lambda p, n: n / p["cpu_torch_fwdbwd"]["median_ms"] / 1e3),
                ("torch GPU", lambda p, n: n / p["torch_fwdbwd"]["median_ms"] / 1e3),
                ("CUDA ext", lambda p, n: n / p["cuda_fwdbwd"]["median_ms"] / 1e3))):
            ax.bar(x + (i - 1.5) * 0.2, [fn(p, p["B"] * p["T"] * p["K"]) for p in prim if p["op"] == "prefix_product"], 0.2, label=label)
        ax.bar(x + 1.5 * 0.2, [rprim[("prefix_product",) + s + ("f32", "auto")]["fwdbwd_mquat_per_s"] for s in shapes], 0.2, label="Rust CPU")
        ax.set_yscale("log")
        ax.set_xticks(x, [f"B={b}\nT={t}\nK={k}" for b, t, k in shapes], fontsize=7)
        ax.set_ylabel("M quaternion products / s, fwd+bwd (log)")
        ax.set_title("prefix_product (float32)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "rust_primitives.png", dpi=140)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", default=str(ROOT / "reports" / "rust_port_20261202" / "results"))
    r.add_argument("--parts", default="primitives,models,octo,toolkit,e2e")
    r.add_argument("--iters", type=int, default=40)
    r.add_argument("--cpu-iters", type=int, default=8)
    r.add_argument("--seeds", type=int, default=5)
    r.add_argument("--workers", type=int, default=5)
    r.add_argument("--s5-seeds", type=int, default=20)
    r.add_argument("--s5-workers", type=int, default=8)
    p = sub.add_parser("report")
    p.add_argument("--results", default=str(ROOT / "reports" / "rust_port_20261202" / "results"))
    a = ap.parse_args()
    (cmd_run if a.cmd == "run" else cmd_report)(a)


if __name__ == "__main__":
    main()
