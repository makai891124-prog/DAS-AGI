"""Figures for reports/cuda_hypercomplex_20261130 (reads results/*.json[l], writes figures/*.png)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent / "reports" / "cuda_hypercomplex_20261130"
RES, FIG = ROOT / "results", ROOT / "figures"


def _lines(name):
    p = RES / name
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def fig_primitives():
    d = json.loads((RES / "bench_cuda.json").read_text())["primitives"]
    ops = ["prefix_product", "reset_scan", "exp+quad"]
    cfgs = []
    for r in d:
        c = f"B{r['B']} T{r['T']} K{r['K']}"
        if c not in cfgs:
            cfgs.append(c)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, key, title in zip(axes, ("speedup_fwd", "speedup_fwdbwd"), ("forward", "forward + backward")):
        w = 0.27
        for i, op in enumerate(ops):
            vals = [next(r[key] for r in d if r["op"] == op and f"B{r['B']} T{r['T']} K{r['K']}" == c) for c in cfgs]
            ax.bar(np.arange(len(cfgs)) + (i - 1) * w, vals, w, label=op)
        ax.axhline(1, color="k", lw=0.8)
        ax.set_yscale("log")
        ax.set_xticks(np.arange(len(cfgs)))
        ax.set_xticklabels(cfgs, rotation=60, ha="right", fontsize=7)
        ax.set_title(f"fused CUDA kernel vs torch ({title}, fp32)")
    axes[0].set_ylabel("speed-up (x)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIG / "cuda_primitives.png", dpi=140)
    plt.close(fig)


def fig_training():
    ms = json.loads((RES / "bench_cuda.json").read_text())["models"]
    modes = ["cpu_torch", "gpu_torch", "gpu_torch+graph", "gpu_cuda", "gpu_cuda+graph"]
    fig, ax = plt.subplots(figsize=(13, 4.5))
    w = 0.16
    for i, m in enumerate(modes):
        vals = [x["modes"][m]["tokens_per_s"] for x in ms]
        ax.bar(np.arange(len(ms)) + (i - 2) * w, vals, w, label=m)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(ms)))
    ax.set_xticklabels([x["task"].replace(" ", "\n", 1) for x in ms], fontsize=7)
    ax.set_ylabel("training tokens / s (fwd+bwd+AdamW)")
    ax.legend(ncol=5, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "cuda_training_throughput.png", dpi=140)
    plt.close(fig)


def fig_octonion():
    p = RES / "analysis.json"
    if not p.exists():
        return
    a = json.loads(p.read_text())
    by = a["scan_vs_recurrence_by_T"]
    T = [int(t) for t in by]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].semilogy(T, [max(by[str(t)]["naive_product_scan_max_err"], 1e-17) for t in T], "o-", label="octonion product scan (Hillis-Steele)")
    ax[0].semilogy(T, [by[str(t)]["matrix_scan_max_err"] for t in T], "s-", label="octonion L-matrix scan")
    ax[0].semilogy(T, [max(by[str(t)]["quaternion_control_naive_err"], 1e-17) for t in T], "^--", label="quaternion product scan (control)")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xlabel("sequence length T")
    ax[0].set_ylabel("max abs error vs sequential recurrence (fp64)")
    ax[0].legend(fontsize=7)
    ax[0].set_title("parallel scans of a non-associative algebra")
    st = a.get("step_ms", {})
    names = ["quaternion_torch", "quaternion_cuda", "so4_cuda", "octonion_matrix_scan"]
    for j, tt in enumerate((40, 256)):
        ax[1].bar(np.arange(4) + (j - 0.5) * 0.38, [st.get(f"{n}@T{tt}", 0) for n in names], 0.38, label=f"T={tt}")
    ax[1].set_xticks(range(4))
    ax[1].set_xticklabels(["quat\ntorch", "quat\nCUDA", "SO(4)\nCUDA", "octonion\nmatrix scan"], fontsize=8)
    ax[1].set_ylabel("train step (ms), B=256")
    ax[1].legend()
    ax[1].set_title("cost of the substrates")
    fig.tight_layout()
    fig.savefig(FIG / "octonion_scan.png", dpi=140)
    plt.close(fig)


def fig_group():
    rows = _lines("group_runs.jsonl")
    if not rows:
        return
    tasks = sorted({r["task"] for r in rows})
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.5 * len(tasks), 4), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        kinds = []
        for r in rows:
            if r["task"] == task and r["model"] not in kinds:
                kinds.append(r["model"])
        for i, k in enumerate(kinds):
            ys = [r["test_256_1000"] for r in rows if r["task"] == task and r["model"] == k]
            ax.scatter(np.full(len(ys), i) + np.linspace(-0.12, 0.12, len(ys)), ys, s=28)
            ax.hlines(np.mean(ys), i - 0.25, i + 0.25, color="k")
        ax.set_xticks(range(len(kinds)))
        ax.set_xticklabels(kinds)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("test accuracy, lengths 256-1000")
        ax.set_title(f"{task} (train lengths 3-40; one dot per seed)")
    fig.tight_layout()
    fig.savefig(FIG / "group_tasks.png", dpi=140)
    plt.close(fig)


def fig_stream():
    rows = _lines("stream_weight_runs.jsonl")
    if not rows:
        return
    modes = []
    for r in rows:
        if r["mode"] not in modes:
            modes.append(r["mode"])
    lens = [16, 32, 64, 128]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for i, m in enumerate(modes):
        rs = [r for r in rows if r["mode"] == m]
        mean = [np.mean([r[f"L{L}"]["acc"] for r in rs]) for L in lens]
        sd = [np.std([r[f"L{L}"]["acc"] for r in rs]) for L in lens]
        ax[0].errorbar(np.arange(len(lens)) + (i - 1.5) * 0.08, mean, sd, marker="o", capsize=3, label=f"{m} ({rs[0]['params']:,} params)")
    ax[0].axhline(0.2, color="gray", ls=":", label="chance (~0.2)")
    ax[0].set_xticks(range(len(lens)))
    ax[0].set_xticklabels([f"L={L}" for L in lens])
    ax[0].set_ylabel("answer accuracy (A5 perm stream)")
    ax[0].legend(fontsize=7)
    ax[1].bar(range(len(modes)), [np.mean([r["bytes_per_s"] for r in rows if r["mode"] == m]) for m in modes])
    ax[1].set_xticks(range(len(modes)))
    ax[1].set_xticklabels(modes)
    ax[1].set_ylabel("training bytes / s (GPU, CUDA scan)")
    fig.tight_layout()
    fig.savefig(FIG / "weight_modes_stream.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (fig_primitives, fig_training, fig_octonion, fig_group, fig_stream):
        f()
        print("ok", f.__name__)
