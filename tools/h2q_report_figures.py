"""Figures of the H2Q cell report, drawn from reports/h2q_cell_20261202/results/*.json.

  python tools/h2q_report_figures.py     # writes reports/h2q_cell_20261202/figures/*.png
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "reports", "h2q_cell_20261202", "results")
FIG = os.path.join(ROOT, "reports", "h2q_cell_20261202", "figures")
os.makedirs(FIG, exist_ok=True)


def load(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=130)
    plt.close(fig)


def stages():
    names = [("baseline_orig.json", "main.py\n(original)"), ("torch_orig_asshipped.json", "same model,\nour harness"),
             ("torch_port_einsum.json", "+ einsum\nHKL"), ("torch_dense_batched.json", "+ W once,\nbatched"), ("torch_dense_batched_fused.json", "+ fused\nAdamW")]
    vals = [load(f)["tokens_per_s"] for f, _ in names]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars = ax.bar([n for _, n in names], vals, color=["#999", "#999", "#4c78a8", "#4c78a8", "#2a9d8f"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("tokens/s (GPU, same model, same BPB)")
    ax.set_title("H2Q-Transformer: torch fast path, stage by stage")
    save(fig, "torch_stages.png")


def instances():
    rows = load("rust_instances.json")
    by = {}
    for r in rows:
        by.setdefault(r["config"].split("mixer: ")[1].split(",")[0], {})[r["instances"]] = r["tokens_per_s_aggregate"]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for m, d in by.items():
        ks = sorted(d)
        ax.plot(ks, [d[k] / 1e3 for k in ks], "o-", label=m)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 12, 24], ["1", "2", "4", "8", "12", "24"])
    ax.set_xlabel("parallel instances K (K x 24/K threads)")
    ax.set_ylabel("aggregate tokens/s (thousands)")
    ax.set_title("Rust CPU, small cell: one instance per core beats one big pool")
    ax.legend()
    save(fig, "rust_instances.png")


def seq():
    rows = load("rust_seq.json")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for m in ("qscan", "hscan", "attn"):
        pts = sorted((r["seq"], r["tokens_per_s"]) for r in rows if r["mixer"] == m)
        ax.plot([p[0] for p in pts], [p[1] / 1e3 for p in pts], "o-", label={"qscan": "quaternion scan", "hscan": "Householder scan", "attn": "attention (naive, O(T^2))"}[m])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("sequence length T (16,384 tokens per step)")
    ax.set_ylabel("tokens/s (thousands)")
    ax.set_title("Rust CPU: scan mixers are flat in T, attention is not")
    ax.legend()
    save(fig, "rust_seq.png")


def scale():
    rows = [r for r in load("torch_scale.json") if r.get("depth") == 12]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    for s, c in (("hamilton", "#2a9d8f"), ("dense", "#e76f51")):
        pts = sorted((r["dim"], r["peak_vram_gb"], r["params"]) for r in rows if r["structure"] == s)
        a.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=c, label=f"{s}")
    a.axhline(16, ls="--", color="k", lw=0.8)
    a.text(780, 14.9, "16 GB", fontsize=8)
    a.set_xlabel("model width (dim), 12 layers")
    a.set_ylabel("peak VRAM GB (B=24, T=128)")
    a.set_title("structured (hamilton) vs dense layers")
    a.legend()
    deep = [r for r in load("torch_scale.json") if r.get("depth", 12) != 12]
    for ck, c, lab in ((False, "#e76f51", "stored activations"), (True, "#2a9d8f", "checkpointing")):
        pts = sorted((r["depth"], r["peak_vram_gb"]) for r in deep if bool(r.get("checkpoint")) == ck)
        b.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=c, label=lab)
    b.axhline(16, ls="--", color="k", lw=0.8)
    b.set_xscale("log", base=2)
    b.set_xlabel("depth (dim 768, hamilton)")
    b.set_ylabel("peak VRAM GB")
    b.set_title("depth: at 384 layers only checkpointing is usable")
    b.legend()
    save(fig, "torch_scale.png")


if __name__ == "__main__":
    for f in (stages, instances, seq, scale):
        f()
    print("figures in", FIG)
