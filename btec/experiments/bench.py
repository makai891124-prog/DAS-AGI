"""End-to-end throughput / latency benchmark: BTEC native runtime vs PyTorch FP32/FP16 baselines.

    python experiments/bench.py dna  --btec runs/dna_f2.btec --torch convmirror_dna_b,gbcnn_onehot
    python experiments/bench.py jets --btec runs/jet_a.btec  --torch mlp_therm_2000x2000x2000x2000,hls4ml_mlp_float

BTEC rows/s come from build/btec_run on the packed test slab (mmap, includes bit unpacking and
argmax).  PyTorch rows/s are best-of-3 over CPU FP32 and MPS FP32/FP16 at several batch sizes, both
host-resident and device-resident inputs (the latter excludes host->device copies and favours
PyTorch); feature tensors are prepared up front, so PyTorch is never charged for encoding.
Writes results/bench_TASK.json.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from packer import datasets  # noqa: E402
from synth import baselines as B  # noqa: E402

RUN = ROOT / "build" / "btec_run"


def torch_model(task, name):
    """Rebuild a saved baseline and its test-split feature tensor."""
    if task == "dna":
        cells, y, _, _ = datasets.encode("dna2b512", "test")
        if name == "gbcnn_onehot":
            return B.GBCNN(), B.dna_onehot(cells), y
        if name == "convmirror_dna_b":
            return B.ConvMirror(2, 32, 8, 16, 8, [2048, 1024], 2), B.bit_planes(cells), y
        if name == "convmirror_dna_a":
            return B.ConvMirror(2, 24, 8, 16, 16, [1024, 1024], 2), B.bit_planes(cells), y
        if name == "mlp_bits":
            return B.MLP(512, [1024, 512], 2), B.bits_flat(cells, 512), y
    else:
        if name == "hls4ml_mlp_float":
            x, y = datasets.jet_split("test")
            return B.MLP(16, [64, 32, 32], 5), torch.as_tensor(np.asarray(x, np.float32)), y
        if name.startswith("mlp_therm_"):
            cells, y, _, _ = datasets.encode("jet16x16t256", "test")
            fc = [int(w) for w in name[len("mlp_therm_"):].split("x")]
            return B.MLP(256, fc, 5), B.bits_flat(cells, 256), y
    raise ValueError(f"unknown baseline {name!r} for {task}")


def bench_torch(task, name, cpu_rows, mps_rows):
    model, x, y = torch_model(task, name)
    model.load_state_dict(torch.load(ROOT / "runs" / f"base_{name}.pt", map_location="cpu"))
    model.eval()
    acc = float((B.predict(model, x, torch.device("cpu")) == np.asarray(y)).mean())
    rows = []
    cpu, single = B.throughput(model, x, configs=[("cpu", torch.float32, 256), ("cpu", torch.float32, 4096)],
                               min_rows=cpu_rows)
    rows += [dict(r, threads=torch.get_num_threads()) for r in cpu]
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    one, _ = B.throughput(model, x, configs=[("cpu", torch.float32, 4096)], min_rows=cpu_rows // 4, single_reps=10)
    torch.set_num_threads(n)
    rows += [dict(r, threads=1) for r in one]
    if torch.backends.mps.is_available():
        cfgs = [("mps", dt, b) for dt in (torch.float32, torch.float16) for b in (4096, 65536)]
        mps, _ = B.throughput(model, x, configs=cfgs, min_rows=mps_rows, single_reps=10)
        rows += mps
    params = sum(p.numel() for p in model.parameters())
    return {"name": name, "params": params, "fp32_bytes": 4 * params, "test_acc_fp32": acc, "throughput": rows,
            "single_cpu_fp32_batch1": single}


def bench_btec(model, slab, min_rows, latency_calls):
    def call(*extra):
        out = subprocess.run([str(RUN), str(model), str(slab), *extra], capture_output=True, text=True, check=True)
        return [json.loads(line) for line in out.stdout.splitlines() if line.strip()]

    allb = call("--backend", "all", "--min-rows", str(min_rows), "--latency-calls", str(latency_calls))
    one = call("--backend", "batch", "--threads", "1", "--min-rows", str(min_rows))
    head = allb[0]
    lat = {r["latency"]: r["ps_per_call"] / 1000.0 for r in allb if "latency" in r}
    back = {r["backend"]: r for r in allb if "backend" in r}
    back["batch-1thread"] = next(r for r in one if "backend" in r)
    return {"model": str(Path(model).relative_to(ROOT)), "file_bytes": head["file_bytes"],
            "single_ops": head["single_ops"], "net_ops": head["net_ops"], "rows": head["rows"],
            "latency_ns": lat,
            "backends": {k: {"rows_per_s": v["rows_per_s"], "accuracy": v["accuracy_ppm"] / 1e6,
                             "matches_first": v["matches_first"], "threads": v["threads"]} for k, v in back.items()}}


def load():
    return os.getloadavg()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["dna", "jets"])
    ap.add_argument("--btec", required=True)
    ap.add_argument("--slab", default=None)
    ap.add_argument("--torch", required=True, help="comma separated baseline names (runs/base_NAME.pt)")
    ap.add_argument("--min-rows", type=int, default=2_000_000)
    ap.add_argument("--latency-calls", type=int, default=2_000_000)
    ap.add_argument("--cpu-rows", type=int, default=200_000)
    ap.add_argument("--mps-rows", type=int, default=1_000_000)
    args = ap.parse_args()
    slab = Path(args.slab) if args.slab else ROOT / "data" / "slabs" / f"{'dna' if args.task == 'dna' else 'jet'}_test.bits"
    rec = {"task": args.task, "machine": {
        "model": subprocess.run(["sysctl", "-n", "hw.model"], capture_output=True, text=True).stdout.strip(),
        "cpu": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
        "macos": platform.mac_ver()[0], "torch": torch.__version__, "python": platform.python_version()},
        "load_before": load(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    rec["btec"] = bench_btec(ROOT / args.btec, slab, args.min_rows, args.latency_calls)
    rec["torch"] = [bench_torch(args.task, n, args.cpu_rows, args.mps_rows) for n in args.torch.split(",")]
    rec["load_after"] = load()

    best_btec = max(rec["btec"]["backends"].items(), key=lambda kv: kv[1]["rows_per_s"])
    summary = {"btec_best_backend": best_btec[0], "btec_best_rows_per_s": best_btec[1]["rows_per_s"],
               "btec_batch_1thread_rows_per_s": rec["btec"]["backends"]["batch-1thread"]["rows_per_s"],
               "btec_latency_ns": rec["btec"]["latency_ns"], "btec_bytes": rec["btec"]["file_bytes"], "vs": {}}
    for t in rec["torch"]:
        best = max(t["throughput"], key=lambda r: r["samples_per_s"])
        host = max((r for r in t["throughput"] if not r["resident"]), key=lambda r: r["samples_per_s"])
        one = max((r for r in t["throughput"] if r.get("threads") == 1), key=lambda r: r["samples_per_s"])
        summary["vs"][t["name"]] = {
            "torch_best": best, "torch_best_host_input": host,
            "speedup_vs_best": best_btec[1]["rows_per_s"] / best["samples_per_s"],
            "speedup_vs_best_host_input": best_btec[1]["rows_per_s"] / host["samples_per_s"],
            "speedup_single_core": summary["btec_batch_1thread_rows_per_s"] / one["samples_per_s"],
            "latency_speedup_vs_cpu_fp32_batch1": t["single_cpu_fp32_batch1"]["p50_ns"]
            / rec["btec"]["latency_ns"]["stream_rows"],
            "size_ratio_fp32_over_btec": t["fp32_bytes"] / rec["btec"]["file_bytes"]}
    rec["summary"] = summary
    out = ROOT / "results" / f"bench_{args.task}.json"
    out.write_text(json.dumps(rec, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
