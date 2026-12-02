"""Generate reproducible figures and Markdown tables for reports/unified_scale_20261202/REPORT.md.

Reads ONLY raw JSON/JSONL outputs in reports/unified_scale_20261202/results/ so every plotted
point and printed table cell is 100% auditable.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "reports" / "unified_scale_20261202"
RES_DIR = REPORT_DIR / "results"
FIG_DIR = REPORT_DIR / "figures"


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _style():
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "legend.framealpha": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_lm_scaling(colab_rows: List[Dict[str, Any]], local_xl_rows: List[Dict[str, Any]]) -> None:
    if not colab_rows and not local_xl_rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))

    # Left: Validation BPB vs Parameters (log-x) separated cleanly by family/regime
    ax = axes[0]
    families = [
        ("H2Q-Hamilton (heads, Colab T4 10.2M tok)", lambda r: r["host"] == "colab_t4" and r["config"].get("structure") == "hamilton" and r["config"].get("layout") == "heads" and r["config"].get("mixer") == "attn", "o-", "#d95f02"),
        ("H2Q-Hamilton (orig 16-tok block, T4 10.2M)", lambda r: r["host"] == "colab_t4" and r["config"].get("structure") == "hamilton" and r["config"].get("layout") == "orig", "s", "#e6ab02"),
        ("Dense Attention (Colab T4 10.2M tok)", lambda r: r["host"] == "colab_t4" and r["config"].get("structure") == "dense" and r["config"].get("mixer") == "attn", "^-", "#1b9e77"),
        ("XL H2Q-Hamilton / Free (4070TiS 32.8M tok)", lambda r: r["host"] != "colab_t4" and r["config"].get("structure") in ("hamilton", "free"), "o-", "#e7298a"),
        ("XL Dense Attention (4070TiS 32.8M tok)", lambda r: r["host"] != "colab_t4" and r["config"].get("structure") == "dense" and r["config"].get("mixer") == "attn", "^-", "#0072b2"),
        ("XL Dense Hybrid Attn+qscan (4070TiS 32.8M)", lambda r: r["host"] != "colab_t4" and r["config"].get("mixer") == "both", "D", "#7570b3"),
    ]
    pretty = {
        "S_h2q_hamilton_heads": "S H2Q (r=8)",
        "S_h2q_hamilton_orig": "S H2Q orig",
        "S_dense_matched": "S Dense (1.1M)",
        "M_h2q_hamilton_wide": "M H2Q wide",
        "M_h2q_highrank32": "M H2Q (r=32)",
        "M_dense_matched_3.7m": "M Dense (3.9M)",
        "XL_h2q_hamilton_d2048_L24_r32": "XL H2Q-Hamilton (6.5M)",
        "XL_h2q_free_d2048_L24_r32": "XL H2Q-Free (6.6M)",
        "XL_dense_matched_13m": "XL Dense (13.0M)",
        "XL_dense_d1024_L24_38m": "XL Dense (38.7M)",
        "XL_dense_both_hybrid_15m": "XL Hybrid (14.2M)",
    }
    offsets = {
        "S_h2q_hamilton_heads": (6, 5),
        "M_h2q_hamilton_wide": (6, 5),
        "M_h2q_highrank32": (6, -12),
        "XL_h2q_hamilton_d2048_L24_r32": (6, 4),
        "XL_h2q_free_d2048_L24_r32": (6, -11),
        "XL_dense_matched_13m": (-58, -14),
        "XL_dense_d1024_L24_38m": (-75, 7),
        "XL_dense_both_hybrid_15m": (7, 4),
    }
    all_rows = colab_rows + local_xl_rows
    for label, pred, fmt, color in families:
        pts = sorted([r for r in all_rows if pred(r)], key=lambda x: x["params"])
        if not pts:
            continue
        xs = [r["params"] / 1e6 for r in pts]
        ys = [r["test_bpb"] for r in pts]
        ax.plot(xs, ys, fmt, color=color, linewidth=1.9, markersize=6.8, label=label)
        for r in pts:
            lbl = pretty.get(r["name"], r["name"])
            ox, oy = offsets.get(r["name"], (6, 4))
            ax.annotate(lbl, (r["params"] / 1e6, r["test_bpb"]), textcoords="offset points", xytext=(ox, oy), fontsize=7.4, color=color)
    ax.set_xscale("log")
    ax.set_xlim(0.85, 55)
    ax.set_ylim(1.70, 3.62)
    ax.set_xlabel("Model Parameters (Millions, log scale)")
    ax.set_ylabel("Held-Out WikiText-103 Test BPB (lower is better)")
    ax.set_title("A. WikiText-103 Byte-LM Scaling: Gap Widens With Scale")
    ax.legend(fontsize=7.3, loc="lower left")

    # Right: Learning curves (val BPB vs tokens seen) zoomed to [1.75, 4.35]
    ax2 = axes[1]
    curve_picks = [
        ("S_h2q_hamilton_heads", "#d95f02", "--", "S H2Q-Hamilton (1.1M, T4)"),
        ("S_dense_matched", "#1b9e77", "--", "S Dense (1.1M, T4)"),
        ("M_dense_matched_3.7m", "#006d2c", "-", "M Dense (3.9M, T4)"),
        ("XL_h2q_hamilton_d2048_L24_r32", "#e7298a", "-", "XL H2Q-Hamilton (6.5M, 4070TiS)"),
        ("XL_h2q_free_d2048_L24_r32", "#a6761d", "-.", "XL H2Q-Free (6.6M, 4070TiS)"),
        ("XL_dense_both_hybrid_15m", "#7570b3", ":", "XL Dense+qscan Hybrid (14.2M)"),
        ("XL_dense_matched_13m", "#0072b2", "--", "XL Dense Attn (13.0M)"),
        ("XL_dense_d1024_L24_38m", "#08306b", "-", "XL Dense Attn (38.7M)"),
    ]
    by_name = {r["name"]: r for r in all_rows}
    for name, color, ls, lbl in curve_picks:
        r = by_name.get(name)
        if not r or not r.get("val_curve"):
            continue
        xs = [pt["tokens_seen"] / 1e6 for pt in r["val_curve"]]
        ys = [pt["val_bpb"] for pt in r["val_curve"]]
        ax2.plot(xs, ys, linestyle=ls, marker="o", markersize=4.0, linewidth=1.8, color=color, label=lbl)
    ax2.set_ylim(1.75, 4.35)
    ax2.set_xlabel("Fresh WikiText-103 Bytes Seen (Millions)")
    ax2.set_ylabel("Validation BPB (lower is better)")
    ax2.set_title("B. Learning Curves Across Token Scale (1M -> 32.8M)")
    ax2.annotate("XL H2Q-Ham starts at 7.04\n(step 400 warmup)", xy=(6.5, 4.25), xytext=(8.5, 4.02), fontsize=7.2, color="#e7298a", arrowprops=dict(arrowstyle="->", color="#e7298a", lw=0.9))
    ax2.legend(fontsize=7.2, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_lm_scaling_ladder.png")
    plt.close(fig)


def plot_context_and_mixers(
    ctx_rows: List[Dict[str, Any]],
    mixer_rows: List[Dict[str, Any]],
) -> None:
    if not ctx_rows and not mixer_rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # Left: Context length T=128 vs T=512
    ax = axes[0]
    tags = ["h2q_orig", "h2q_heads", "dense_heads", "dense_both"]
    labels = ["H2Q Orig\n(16-tok block)", "H2Q Heads\n(full ctx)", "Dense Heads\n(full ctx)", "Dense Hybrid\n(Attn+qscan)"]
    by_name = {r["name"]: r for r in ctx_rows}
    v128 = [by_name.get(f"ctx_T128_{t}", {}).get("test_bpb", float("nan")) for t in tags]
    v512 = [by_name.get(f"ctx_T512_{t}", {}).get("test_bpb", float("nan")) for t in tags]
    x = np.arange(len(tags))
    w = 0.36
    b1 = ax.bar(x - w / 2, v128, w, label="T = 128 (B=32)", color="#66c2a5", edgecolor="#222")
    b2 = ax.bar(x + w / 2, v512, w, label="T = 512 (B=8)", color="#fc8d62", edgecolor="#222")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if math.isfinite(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.04, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Held-Out Test BPB (lower is better)")
    ax.set_ylim(0, max([v for v in v128 + v512 if math.isfinite(v)] or [4.0]) + 0.55)
    ax.set_title("A. Context Scaling (T=128 vs T=512, Iso-Token 10.24M)")
    ax.legend(fontsize=8)

    # Right: Decoupled mixer comparison at fixed Dense dim=768, depth=12 (RTX 4070 Ti SUPER, 10.24M tok, bf16)
    ax2 = axes[1]
    all_mix = {r["name"]: r for r in ctx_rows + mixer_rows}
    mixer_specs = [
        ("ctx_T128_dense_heads", "Dense Attn\n(11.15M)"),
        ("ctx_T128_dense_both", "Dense Hybrid\nAttn+qscan"),
        ("M_dense_qscan", "Dense qscan\n(pure scan)"),
        ("M_dense_hscan", "Dense hscan\n(Householder)"),
    ]
    vals = [all_mix.get(k, {}).get("val_bpb", float("nan")) for k, _ in mixer_specs]
    tests = [all_mix.get(k, {}).get("test_bpb", float("nan")) for k, _ in mixer_specs]
    x2 = np.arange(len(mixer_specs))
    colors = ["#1b9e77", "#7570b3", "#d95f02", "#e7298a"]
    bars = ax2.bar(x2, tests, 0.52, color=colors, edgecolor="#222")
    for idx, bar in enumerate(bars):
        h = bar.get_height()
        if math.isfinite(h):
            vval = vals[idx]
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.04, f"test {h:.2f}\nval {vval:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in mixer_specs], fontsize=8.5)
    ax2.set_ylabel("WikiText-103 BPB (lower is better)")
    ax2.set_ylim(0, max([v for v in tests if math.isfinite(v)] or [4.0]) + 0.65)
    ax2.set_title("B. Decoupled Token Mixers (Dense dim=768, 4070 Ti SUPER)")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_context_and_mixers.png")
    plt.close(fig)


def plot_state_tracking(state_rows: List[Dict[str, Any]]) -> None:
    if not state_rows:
        return
    # Aggregate by config name
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for r in state_rows:
        grouped.setdefault(r["name"], []).append(r)

    order = [
        "S5_8_hscan_prefix_ctrl",
        "S5_32_hscan_base_last",
        "S5_32_hscan_wide_last",
        "S5_32_hscan_base_prefix",
        "S5_32_hscan_wide_prefix",
        "S5_32_hscan_large_prefix",
        "A5_2_attn_dense_1.6m_prefix",
        "A5_2_attn_dense_8.5m_prefix",
        "A5_2_attn_dense_8.5m_pos_prefix",
        "S5_8_attn_dense_8.5m_prefix",
    ]
    present = [n for n in order if n in grouped] + [n for n in grouped if n not in order]
    pretty_st = {
        "S5_8_hscan_prefix_ctrl": "S5_8 hscan\nprefix (55k)",
        "S5_32_hscan_base_last": "S5_32 hscan\nbase last (59k)",
        "S5_32_hscan_wide_last": "S5_32 hscan\nwide last (536k)",
        "S5_32_hscan_base_prefix": "S5_32 hscan\nbase prefix (59k)",
        "S5_32_hscan_wide_prefix": "S5_32 hscan\nwide prefix (536k)",
        "S5_32_hscan_large_prefix": "S5_32 hscan\nlarge prefix (1.17M)",
        "A5_2_attn_dense_1.6m_prefix": "A5_2 Attn\n6L prefix (614k)",
        "A5_2_attn_dense_8.5m_prefix": "A5_2 Attn\n8L nopos (3.20M)",
        "A5_2_attn_dense_8.5m_pos_prefix": "A5_2 Attn\n8L +pos (3.72M)",
        "S5_8_attn_dense_8.5m_prefix": "S5_8 Attn\n8L nopos (3.23M)",
    }
    labels = [pretty_st.get(n, n) for n in present]
    in_means = [float(np.mean([x["indist_3_40"] for x in grouped[n]])) for n in present]
    val_means = [float(np.mean([x["val_40_256"] for x in grouped[n]])) for n in present]
    test_means = [float(np.mean([x["test_256_1000"] for x in grouped[n]])) for n in present]

    fig, ax = plt.subplots(figsize=(12.4, 4.9))
    x = np.arange(len(present))
    w = 0.27
    b1 = ax.bar(x - w, in_means, w, label="In-distribution (L=3..40)", color="#a6cee3", edgecolor="#222")
    b2 = ax.bar(x, val_means, w, label="Val Extrapolation (L=40..256)", color="#1f78b4", edgecolor="#222")
    b3 = ax.bar(x + w, test_means, w, label="Held-out Test (L=256..1000)", color="#e31a1c", edgecolor="#222")
    for bar, v in zip(b1, in_means):
        if v >= 0.15:
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6)
    for bar, v in zip(b2, val_means):
        if v >= 0.07:
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.4, color="#1f78b4")
    for bar, v in zip(b3, test_means):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.4, color="#b2182b")
    ax.axhline(1 / 120, color="#555", linestyle=":", linewidth=1.0, label="S5 chance (0.0083)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=16, ha="right", fontsize=8.0)
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("Word-Problem Accuracy")
    ax.set_title("Non-Abelian State-Tracking Scaling: S5_32 (Capacity vs Prefix Supervision) & Pure Attention TC^0 Barrier")
    ax.legend(fontsize=8.2, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_state_tracking_scaling.png")
    plt.close(fig)


def plot_spectral_scaling(spec: Dict[str, Any]) -> None:
    if not spec:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))

    # Left: Synthetic scaling across n=8..20 at m=192
    ax = axes[0]
    syn = [r for r in spec.get("synthetic_scaling", []) if r["m_train"] == 192]
    ns = sorted({r["n"] for r in syn})
    for kind, color, marker, label in (
        ("parity3", "#1b9e77", "o", "parity3 (OMP d<=3)"),
        ("majority_k5", "#7570b3", "s", "majority_k5 (OMP d<=3)"),
        ("carry_half", "#d95f02", "^", "carry_half (OMP d<=3)"),
        ("dense_hash", "#e7298a", "x", "dense_hash (OMP d<=3, counterexample)"),
    ):
        ys = [next((r["omp_d3_acc"] for r in syn if r["kind"] == kind and r["n"] == n), np.nan) for n in ns]
        ax.plot(ns, ys, marker=marker, color=color, linewidth=1.9, markersize=6, label=label)
    # Also plot 1-NN on parity3 to show curse of dimensionality
    knn_p3 = [next((r["knn_acc"] for r in syn if r["kind"] == "parity3" and r["n"] == n), np.nan) for n in ns]
    ax.plot(ns, knn_p3, marker="d", color="#1b9e77", linestyle="--", linewidth=1.4, label="parity3 (1-NN baseline)")
    ax.axhline(0.5, color="#666", linestyle=":", linewidth=1.0)
    ax.set_xticks(ns)
    ax.set_ylim(0.42, 1.05)
    ax.set_xlabel("Input Bit Dimension n (Domain size = 2^n)")
    ax.set_ylabel("Held-out Accuracy (m=192 train)")
    ax.set_title("A. Walsh-Fourier OMP Scaling Across Dimension (Colab T4)")
    ax.legend(fontsize=7.6, loc="lower left")

    # Right: Real WikiText-103 next-byte bit prediction (m=4096)
    ax2 = axes[1]
    real = [r for r in spec.get("real_text_bits", []) if r["m_train"] == 4096]
    if real:
        tlabels = [r["task"].replace("wt103_nextbyte_", "") for r in real]
        x = np.arange(len(real))
        w = 0.21
        ax2.bar(x - 1.5 * w, [r["majority_baseline"] for r in real], w, label="Majority", color="#bdbdbd", edgecolor="#222")
        ax2.bar(x - 0.5 * w, [r["linear_acc"] for r in real], w, label="1st-order Linear", color="#6baed6", edgecolor="#222")
        ax2.bar(x + 0.5 * w, [r["knn_acc"] for r in real], w, label="1-NN Hamming", color="#fdbe85", edgecolor="#222")
        b_omp = ax2.bar(x + 1.5 * w, [r["omp_d3_acc"] for r in real], w, label="DAS OMP (d<=3, 16 terms)", color="#1b9e77", edgecolor="#222")
        for bar in b_omp:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6)
        ax2.set_xticks(x)
        ax2.set_xticklabels(tlabels, fontsize=9)
        ax2.set_ylim(0.45, 1.05)
        ax2.set_ylabel("Held-out Test Accuracy (n_test=4096)")
        ax2.set_title("B. Real WikiText-103 Next-Byte Bit Prediction (m=4096)")
        ax2.legend(fontsize=7.8, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_spectral_scaling.png")
    plt.close(fig)


def write_tables(
    colab_rows: List[Dict[str, Any]],
    local_xl_rows: List[Dict[str, Any]],
    ctx_rows: List[Dict[str, Any]],
    mixer_rows: List[Dict[str, Any]],
    state_rows: List[Dict[str, Any]],
    spec: Dict[str, Any],
) -> None:
    lines: List[str] = ["# Auto-Generated Tables (`reports/unified_scale_20261202/results/tables.md`)\n"]

    if colab_rows:
        lines.append("## 1. Google Colab Tesla T4 — WikiText-103 Byte-LM Scaling (10.24M fresh tokens, fp16)\n")
        lines.append("| Config | Tier | Params | Layout / Mixer | Val BPB | Test BPB | Peak VRAM (GB) | tok/s | Wall (s) |")
        lines.append("|---|---|---:|---|---:|---:|---:|---:|---:|")
        for r in colab_rows:
            c = r["config"]
            lm = f"{c.get('structure')}/{c.get('layout')}/{c.get('mixer')}"
            lines.append(
                f"| `{r['name']}` | {r['tier']} | {r['params']:,} | {lm} | {r['val_bpb']:.4f} | {r['test_bpb']:.4f} | "
                f"{r['peak_vram_gb']:.2f} | {r['tokens_per_s']:,.0f} | {r['wall_seconds']:.1f} |"
            )
        lines.append("")

    if local_xl_rows:
        lines.append("## 2. Local RTX 4070 Ti SUPER — XL WikiText-103 Byte-LM Scaling (32.77M fresh tokens, T=256, bf16)\n")
        lines.append("| Config | Params | Structure / Mixer | Val BPB | Test BPB | Peak VRAM (GB) | tok/s | Wall (s) |")
        lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
        for r in local_xl_rows:
            c = r["config"]
            lm = f"{c.get('structure')}/{c.get('mixer')}"
            lines.append(
                f"| `{r['name']}` | {r['params']:,} | {lm} | {r['val_bpb']:.4f} | {r['test_bpb']:.4f} | "
                f"{r['peak_vram_gb']:.2f} | {r['tokens_per_s']:,.0f} | {r['wall_seconds']:.1f} |"
            )
        lines.append("")

    if ctx_rows or mixer_rows:
        lines.append("## 3. Local RTX 4070 Ti SUPER — Context Scaling (T=128 vs T=512) & Decoupled Dense Mixers (10.24M tokens, bf16)\n")
        lines.append("| Config | Seq T | Params | Structure / Layout / Mixer | Val BPB | Test BPB | VRAM (GB) | tok/s |")
        lines.append("|---|---:|---:|---|---:|---:|---:|---:|")
        for r in ctx_rows + mixer_rows:
            c = r["config"]
            lm = f"{c.get('structure')}/{c.get('layout')}/{c.get('mixer')}"
            lines.append(
                f"| `{r['name']}` | {c['seq']} | {r['params']:,} | {lm} | {r['val_bpb']:.4f} | {r['test_bpb']:.4f} | "
                f"{r['peak_vram_gb']:.2f} | {r['tokens_per_s']:,.0f} |"
            )
        lines.append("")

    if state_rows:
        lines.append("## 4. Non-Abelian State-Tracking Scaling (In-Dist 3..40, Val 40..256, Test 256..1000)\n")
        lines.append("| Config | Task | Mixer | Supervision | Params | Seed | In-Dist (3..40) | Val (40..256) | Test (256..1000) | Wall (s) |")
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|")
        for r in state_rows:
            c = r["config"]
            lines.append(
                f"| `{r['name']}` | {r['task']} | {c['mixer']} | {c['supervision']} | {r['params']:,} | {r['seed']} | "
                f"{r['indist_3_40']:.4f} | {r['val_40_256']:.4f} | {r['test_256_1000']:.4f} | {r['wall_seconds']:.1f} |"
            )
        lines.append("")

    if spec and spec.get("real_text_bits"):
        lines.append("## 5. Colab T4 — Real WikiText-103 Next-Byte Bit Prediction (n=16 input bits, n_test=4096)\n")
        lines.append("| Task | m_train | Majority | 1st-Order Linear | 1-NN Hamming | DAS OMP (d<=3, 16 terms) | OMP − Linear |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for r in spec["real_text_bits"]:
            delta = r["omp_d3_acc"] - r["linear_acc"]
            lines.append(
                f"| `{r['task']}` | {r['m_train']} | {r['majority_baseline']:.4f} | {r['linear_acc']:.4f} | "
                f"{r['knn_acc']:.4f} | **{r['omp_d3_acc']:.4f}** | {delta:+.4f} |"
            )
        lines.append("")

    (RES_DIR / "tables.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _style()
    colab_rows = _load_jsonl(RES_DIR / "lm_scale_colab_t4.jsonl")
    local_xl_rows = _load_jsonl(RES_DIR / "lm_scale_local_4070tis.jsonl")
    ctx_rows = _load_jsonl(RES_DIR / "lm_context_local_4070tis.jsonl")
    mixer_rows = _load_jsonl(RES_DIR / "lm_scale_local_4070tis_mixers.jsonl")
    state_rows = _load_jsonl(RES_DIR / "state_scale_local_4070tis.jsonl")
    spec_path = RES_DIR / "spectral_scale_colab_t4.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.exists() else {}

    plot_lm_scaling(colab_rows, local_xl_rows)
    plot_context_and_mixers(ctx_rows, mixer_rows)
    plot_state_tracking(state_rows)
    plot_spectral_scaling(spec)
    write_tables(colab_rows, local_xl_rows, ctx_rows, mixer_rows, state_rows, spec)
    print(f"Generated figures in {FIG_DIR} and tables in {RES_DIR / 'tables.md'}")


if __name__ == "__main__":
    main()
