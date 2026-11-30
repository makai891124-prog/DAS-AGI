"""Throughput benchmark: PyTorch baseline vs fused CUDA kernels for the HyperWorld quaternion scans.

Three levels, all timed with a per-iteration device sync (wall latency, so launch-bound regimes are
measured honestly):

1. primitives  - quaternion prefix product / reset scan / exp + quadratic features, forward and
                 forward+backward, float32 error against a float64 sequential reference;
2. models      - full training steps (forward, backward, clip, AdamW) of HyperWorldSeq (the A5/S5
                 word-problem model) and ByteLM M3/M5 on CPU, GPU+PyTorch, GPU+CUDA extension, and each
                 GPU variant under a CUDA graph;
3. gate        - the repository's own ``kernel_gate`` (loss, tokens/s, p99, memory) for every
                 GPU+PyTorch -> GPU+CUDA candidate.

    python bench_hyperworld_cuda.py                 # full run, writes the JSON below
    python bench_hyperworld_cuda.py --quick         # smoke test
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hyperworld import cuda as hwc
from hyperworld.algebra import qexp, qmul
from hyperworld.algebra import quad_features as quad_torch
from hyperworld.gate import kernel_gate
from hyperworld.models import HyperWorldSeq
from hyperworld.scan import make_affine_quat_mul, prefix_scan
from hyperworld.stream import ByteLM, make_program, program_stream
from hyperworld.tasks import parse_task

OUT = Path(__file__).resolve().parent / "reports" / "cuda_hypercomplex_20261130" / "results" / "bench_cuda.json"
DEV = "cuda"
LN2 = math.log(2.0)


def timeit(fn, iters: int, warmup: int, cuda: bool = True) -> dict:
    for _ in range(warmup):
        fn()
    if cuda:
        torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return {"median_ms": statistics.median(ts), "p99_ms": float(np.quantile(ts, 0.99)), "mean_ms": statistics.fmean(ts),
            "n": iters}


# ------------------------------------------------------------------------------ 1. primitives

def _units(B, T, K, dtype, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return qexp(torch.randn(B, T, K, 3, generator=g, device=DEV, dtype=torch.float64) * 1.3).to(dtype)


def _fwd_bwd(f, *xs):
    def run():
        out = f(*xs)
        out.backward(torch.ones_like(out))
    return run


def bench_primitives(shapes, iters):
    rows = []
    for (B, T, K) in shapes:
        a64 = _units(B, T, K, torch.float64)
        a = a64.float().requires_grad_()
        lam = torch.sigmoid(torch.randn(B, T, K, 1, device=DEV)).requires_grad_()
        anchor = F.normalize(torch.randn(B, T, K, 4, device=DEV), dim=-1).requires_grad_()
        ident = torch.zeros(B, 1, K, 4, device=DEV)
        ident[..., 0] = 1.0
        g3 = (torch.randn(B, T, K, 3, device=DEV) * 1.3).requires_grad_()

        def torch_reset(a, lam, anchor):
            el = torch.cat((lam, a, (1 - lam) * anchor), -1)
            x0 = torch.cat((torch.zeros_like(lam[:, :1]), ident, ident), -1)
            return prefix_scan(torch.cat((x0, el), 1), make_affine_quat_mul(qmul))[:, 1:, ..., 5:9]

        def torch_exp_quad(g):
            return quad_torch(qexp(g))

        def cuda_exp_quad(g):
            return hwc.quad_features(hwc.qexp(g))

        ref = hwc.prefix_product(a64, 1)  # float64 sequential kernel (validated against the Python loop in tests)
        cases = {
            "prefix_product": (lambda x: prefix_scan(x, qmul), lambda x: hwc.prefix_product(x),
                               lambda x: hwc.prefix_product(x, 1), (a,)),
            "reset_scan": (torch_reset, lambda *x: hwc.reset_scan(*x), lambda *x: hwc.reset_scan(*x, 1),
                           (a, lam, anchor)),
            "exp+quad": (torch_exp_quad, cuda_exp_quad, cuda_exp_quad, (g3,)),
        }
        for name, (f_t, f_c, f_1, args) in cases.items():
            row = {"op": name, "B": B, "T": T, "K": K, "lanes": B * K}
            for mode, f in (("torch", f_t), ("cuda", f_c), ("cuda_S1", f_1)):
                if name == "exp+quad" and mode == "cuda_S1":
                    continue
                with torch.no_grad():
                    row[f"{mode}_fwd"] = timeit(lambda: f(*args), iters, 5)
                row[f"{mode}_fwdbwd"] = timeit(_fwd_bwd(f, *args), iters, 5)
            if name == "prefix_product":
                with torch.no_grad():
                    row["err_torch_fp32"] = float((f_t(a) - ref).abs().max())
                    row["err_cuda_fp32"] = float((f_c(a) - ref).abs().max())
            row["speedup_fwd"] = row["torch_fwd"]["median_ms"] / row["cuda_fwd"]["median_ms"]
            row["speedup_fwdbwd"] = row["torch_fwdbwd"]["median_ms"] / row["cuda_fwdbwd"]["median_ms"]
            rows.append(row)
            print(f"  {name:15s} B={B:<4d} T={T:<5d} K={K:<3d}  fwd {row['torch_fwd']['median_ms']:8.3f} -> "
                  f"{row['cuda_fwd']['median_ms']:7.3f} ms ({row['speedup_fwd']:6.1f}x)   fwd+bwd "
                  f"{row['torch_fwdbwd']['median_ms']:8.3f} -> {row['cuda_fwdbwd']['median_ms']:7.3f} ms "
                  f"({row['speedup_fwdbwd']:6.1f}x)", flush=True)
    return rows


# ------------------------------------------------------------------------------ 2. models

def group_task(B, T, quat, ks, vocab_task="S5_8"):
    wp = parse_task(vocab_task)
    V, C = wp.vocab, wp.n_classes

    def make_model(backend):
        return HyperWorldSeq(V, C, sign_channels=ks, quat_channels=quat, backend=backend)

    def batches(n, seed):
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(n):
            tok, y, L = wp.sample(B, T, T, rng)
            x = torch.tensor(tok)
            out.append((F.one_hot(x, V).float(), x > 0, torch.tensor(y), torch.tensor(L)))
        return out

    def loss(model, batch):
        oh, mask, y, L = batch
        out = model(oh, mask)
        return F.cross_entropy(out[torch.arange(oh.shape[0], device=oh.device), L - 1], y)

    return dict(name=f"HyperWorldSeq[{'R+H' if ks else 'H'},K={quat}] B={B} T={T}", make_model=make_model,
                batches=batches, loss=loss, tokens=B * T, unit="nats", lr=1e-2)


def byte_task(variant, B, T, dim=64, layers=2):
    def make_model(backend):
        return ByteLM(variant, dim=dim, layers=layers, backend=backend)

    def batches(n, seed):
        rng = np.random.default_rng(seed)
        data, _ = program_stream(rng, n * B * T + T + 1, 2, 12, make_program)
        arr = torch.frombuffer(bytearray(data), dtype=torch.uint8).long()
        return [(arr[i * B * T: i * B * T + B * T].view(B, T), arr[i * B * T + 1: i * B * T + B * T + 1].view(B, T))
                for i in range(n)]

    def loss(model, batch):
        x, y = batch
        logits, aux = model(x)
        return F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) / LN2 + aux

    return dict(name=f"ByteLM {variant} B={B} T={T}", make_model=make_model, batches=batches, loss=loss,
                tokens=B * T, unit="bits/byte", lr=3e-3)


def _to(batch, dev):
    return tuple(t.to(dev) for t in batch)


def make_trainer(task, backend, device, state=None, graph=False):
    """Returns (step, model, opt); ``step(batch)`` runs one full training step and returns the loss tensor."""
    torch.manual_seed(0)
    model = task["make_model"](backend).to(device)
    if state is not None:
        model.load_state_dict(state)
    kw = dict(lr=task["lr"], weight_decay=0.0)
    if graph:
        kw["capturable"] = True
    opt = torch.optim.AdamW(model.parameters(), **kw)

    def step(batch):
        loss = task["loss"](model, batch)
        opt.zero_grad(set_to_none=not graph)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return loss.detach()

    return step, model, opt


def make_graphed(task, backend, state, batch):
    """Whole-step CUDA graph over a static batch; ``replay()`` runs one training step."""
    step, model, opt = make_trainer(task, backend, DEV, state, graph=True)
    static = _to(batch, DEV)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            step(static)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = step(static)
    return graph, out, model


def parity_run(task, backend, state, n_steps=25, seed=1):
    """Loss trajectory on identical batches from identical weights."""
    step, model, _ = make_trainer(task, backend, DEV, state)
    losses = [float(step(_to(b, DEV))) for b in task["batches"](n_steps, seed)]
    return losses


def bench_model(task, iters, cpu_iters, do_cpu=True):
    batch = task["batches"](1, 123)[0]
    torch.manual_seed(0)
    state = task["make_model"]("torch").state_dict()
    res = {"task": task["name"], "tokens_per_step": task["tokens"], "unit": task["unit"], "modes": {}}

    def finish(label, tm, mem=0.0):
        tm["tokens_per_s"] = task["tokens"] / (tm["median_ms"] / 1000.0)
        tm["mem_mb"] = mem
        res["modes"][label] = tm
        print(f"  {task['name']:42s} {label:14s} {tm['median_ms']:9.2f} ms/step  {tm['tokens_per_s']:12.0f} tok/s  "
              f"p99 {tm['p99_ms']:8.2f} ms  {mem:7.0f} MB", flush=True)

    if do_cpu:
        step, _, _ = make_trainer(task, "torch", "cpu", state)
        finish("cpu_torch", timeit(lambda: step(batch), cpu_iters, 1, cuda=False))
    for backend in ("torch", "cuda"):
        step, _, _ = make_trainer(task, backend, DEV, state)
        b = _to(batch, DEV)
        torch.cuda.reset_peak_memory_stats()
        tm = timeit(lambda: step(b), iters, 5)
        finish(f"gpu_{backend}", tm, torch.cuda.max_memory_allocated() / 2**20)
        graph, _, _ = make_graphed(task, backend, state, batch)
        torch.cuda.reset_peak_memory_stats()
        tm = timeit(graph.replay, iters, 5)
        finish(f"gpu_{backend}+graph", tm, torch.cuda.max_memory_allocated() / 2**20)
        del graph
        torch.cuda.empty_cache()
    # loss parity (identical weights and batches) feeds the kernel gate
    traj = {be: parity_run(task, be, state) for be in ("torch", "cuda")}
    res["parity"] = {
        "loss_torch_last5": float(np.mean(traj["torch"][-5:])), "loss_cuda_last5": float(np.mean(traj["cuda"][-5:])),
        "max_abs_loss_diff": float(np.max(np.abs(np.array(traj["torch"]) - np.array(traj["cuda"])))),
        "first_loss_diff": abs(traj["torch"][0] - traj["cuda"][0]),
    }
    for cand, base in (("gpu_cuda", "gpu_torch"), ("gpu_cuda+graph", "gpu_torch+graph"), ("gpu_cuda+graph", "gpu_torch")):
        mk = lambda m, loss: {"loss": loss, "tps": res["modes"][m]["tokens_per_s"], "p99_ms": res["modes"][m]["p99_ms"],
                              "mem_mb": res["modes"][m]["mem_mb"]}
        gate = kernel_gate(mk(base, res["parity"]["loss_torch_last5"]), mk(cand, res["parity"]["loss_cuda_last5"]))
        res.setdefault("gates", {})[f"{base} -> {cand}"] = gate
        print(f"    kernel_gate {base} -> {cand}: {gate['verdict']}  tps x{gate['checks']['tps_ratio']:.2f}  "
              f"d_loss {gate['checks']['loss_delta']:.4f}  d_mem {gate['checks']['extra_mem_mb']:.1f} MB", flush=True)
    return res


def environment():
    p = torch.cuda.get_device_properties(0)
    return {"gpu": p.name, "compute_capability": f"{p.major}.{p.minor}", "gpu_memory_gb": round(p.total_memory / 2**30, 1),
            "torch": torch.__version__, "cuda_runtime": torch.version.cuda, "python": platform.python_version(),
            "platform": platform.platform(), "cpu": platform.processor(), "cpu_threads": torch.get_num_threads(),
            "note": "GPU shared with the desktop session; medians of per-iteration synchronized wall-clock times"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--cpu-iters", type=int, default=8)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--skip-cpu", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.iters, a.cpu_iters = 8, 2
    assert hwc.available(), hwc.build_error()
    result = {"env": environment()}
    print(json.dumps(result["env"], indent=1))

    shapes = [(256, 40, 1), (512, 1000, 1), (16, 256, 8), (32, 256, 8), (64, 256, 32), (64, 1000, 32), (4, 8192, 8),
              (1, 16384, 64)]
    if a.quick:
        shapes = shapes[:3]
    print("== primitives (float32)")
    result["primitives"] = bench_primitives(shapes, a.iters)

    tasks = [
        group_task(256, 40, 1, 1),        # run_hyperworld_group.py training protocol (S5_8, R+H)
        group_task(256, 256, 1, 1),
        group_task(64, 256, 32, 1),       # wider mixer: 32 quaternion channels
        byte_task("M3", 16, 256),         # run_hyperworld_stream.py protocol (text batch)
        byte_task("M5", 16, 256),
        byte_task("M3", 32, 256),         # code protocol
        byte_task("M5", 32, 256),
        byte_task("M5", 64, 1024),        # larger / longer
    ]
    if a.quick:
        tasks = tasks[:1] + tasks[3:4]
    print("== training steps")
    result["models"] = [bench_model(t, a.iters, a.cpu_iters, not a.skip_cpu) for t in tasks]

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
