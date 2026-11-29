"""Draw the figures of the DASMind report from data/*.json and metrics.json.

Usage: python3 make_figures.py   (writes figures/*.pdf next to this file)
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "figures")
INK, TEAL, WARN, GOOD, GREY, AMBER = "#164D58", "#3E8E8A", "#9A3B1B", "#2E7D32", "#9E9E9E", "#B07A00"

for name in ("Arial Unicode MS", "Hiragino Sans GB", "PingFang SC", "Noto Sans CJK SC",
             "Source Han Sans SC", "SimHei"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = [name, "DejaVu Sans"]
        break
plt.rcParams.update({"axes.unicode_minus": False, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})


def load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return json.load(fh)


def jsonl(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.startswith("{")]


with open(os.path.join(HERE, "metrics.json"), encoding="utf-8") as fh:
    M = json.load(fh)


def save(fig, name, layout=True):
    if layout:
        fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), metadata={"CreationDate": None})
    plt.close(fig)


def llama_best(rows, threads, n_prompt, n_gen, depth):
    for r in rows:
        if (r["n_threads"], r["n_prompt"], r["n_gen"], r.get("n_depth", 0)) == (threads, n_prompt, n_gen, depth):
            return max(r["samples_ts"])
    raise KeyError((threads, n_prompt, n_gen, depth))


def ours(e, kind, threads, depth=0):
    if kind == "decode":
        return next(r["tok_s"] for r in e["decode"] if r["threads"] == threads and r["depth"] == depth)
    return max(r["tok_s"] for r in e["prefill"] if r["threads"] == threads)


def torch_best(dev, dtype):
    vals = [r for f in ("torch_1p7b.json", "torch_1p7b_run2.json") for r in load(f)["results"]
            if r["device"] == dev and r["dtype"] == dtype]
    return max(r["tg_tok_s"] for r in vals), max(r["pp_tok_s"] for r in vals)


def fig_throughput():
    e = load("engine_1p7b.json")
    lc, lm = load("llama_cpu_1.7B.json"), load("llama_metal_1.7B.json")
    mps, bf16 = torch_best("mps", "float16"), torch_best("cpu", "bfloat16")
    systems = ["DASMind CPU 6 线程", "llama.cpp CPU 6 线程", "llama.cpp Metal GPU", "PyTorch MPS fp16", "PyTorch CPU bf16"]
    colors = [INK, TEAL, AMBER, GREY, "#C8C8C8"]
    d0 = [ours(e, "decode", 6), llama_best(lc, 6, 0, 128, 0), llama_best(lm, 4, 0, 128, 0), mps[0], bf16[0]]
    d1k = [ours(e, "decode", 6, 1024), llama_best(lc, 6, 0, 128, 1024), llama_best(lm, 4, 0, 128, 1024), None, None]
    pp = [ours(e, "prefill", 6), llama_best(lc, 6, 512, 0, 0), llama_best(lm, 4, 512, 0, 0), mps[1], bf16[1]]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
    for ax, vals, title in zip(axes, (d0, d1k, pp), ("解码，空上下文", "解码，1024 token 上下文", "预填充 512 token")):
        xs = [i for i, v in enumerate(vals) if v is not None]
        ax.bar(xs, [vals[i] for i in xs], color=[colors[i] for i in xs], width=0.7)
        for i in xs:
            ax.text(i, vals[i], f"{vals[i]:.0f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks([])
        ax.set_xlim(-0.6, len(systems) - 0.4)
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("token/s（越高越好）")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    fig.legend(handles, systems, ncol=5, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "throughput.pdf", layout=False)


def fig_batched():
    e1, e4, e8 = load("engine_1p7b.json"), load("engine_4b.json"), load("engine_8b.json")
    cpu, gpu = jsonl("llama_batched_1.7B_ngl0.jsonl"), jsonl("llama_batched_1.7B_ngl99.jsonl")
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    ax.plot([r["batch"] for r in e1["batched"]], [r["tok_s"] for r in e1["batched"]], "o-", color=INK,
            label="DASMind 1.7B（CPU 6 线程）")
    ax.plot([r["pl"] for r in cpu], [r["speed_tg"] for r in cpu], "s--", color=TEAL, label="llama.cpp 1.7B CPU 6 线程")
    ax.plot([r["pl"] for r in gpu], [r["speed_tg"] for r in gpu], "^:", color=AMBER, label="llama.cpp 1.7B Metal")
    ax.plot([r["batch"] for r in e4["batched"]], [r["tok_s"] for r in e4["batched"]], "o-", color=INK, alpha=0.45,
            label="DASMind 4B（CPU 6 线程）")
    ax.plot([r["batch"] for r in e8["batched"]], [r["tok_s"] for r in e8["batched"]], "D-", color=INK, alpha=0.25,
            label="DASMind 8B（CPU 6 线程）")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    ax.set_xlabel("并发流数")
    ax.set_ylabel("合计解码 token/s")
    ax.legend(fontsize=7, frameon=False)
    save(fig, "batched.pdf")


def fig_spec():
    rows = load("spec_1p7b.json")["rows"]
    names = {"open_zh": "开放问答(中)", "open_en": "开放问答(英)", "repeat": "原样重复", "count": "数数",
             "code_edit": "改写代码", "summarise": "摘要", "translate": "翻译"}
    rows = sorted(rows, key=lambda r: r["speedup"])
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    y = range(len(rows))
    ax.barh(y, [r["speedup"] for r in rows], color=[GOOD if r["speedup"] > 1.02 else GREY for r in rows], height=0.6)
    for i, r in enumerate(rows):
        ax.text(r["speedup"] + 0.01, i, f'{r["speedup"]:.2f}×  接受 {r["accepted"]}/{r["drafted"]}', va="center",
                fontsize=7.5)
    ax.axvline(1.0, color=WARN, lw=0.8)
    ax.set_yticks(list(y), [names[r["task"]] for r in rows])
    ax.set_xlim(0.8, 1.9)
    ax.set_xlabel("投机解码相对普通解码的加速比（输出逐 token 相同）")
    save(fig, "spec.pdf")


def fig_memory():
    v2 = load("memory.json")["rows"]
    v1 = M["memory_v1"]["rows"]
    x = [max(r["distractors"], 100) for r in v2]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    a.plot(x, [r["lexical_recall@1"] for r in v2], "o-", color=INK, label="词面查询 @1（FTS5+IDF）")
    a.plot(x, [r["lexical_recall@4"] for r in v2], "o--", color=INK, alpha=0.5, label="词面查询 @4（FTS5+IDF）")
    a.plot(x, [r["lexical_recall@1"] for r in v1], "s:", color=AMBER, label="词面查询 @1（初版，仅汉明）")
    a.plot(x, [r["paraphrase_recall@4"] for r in v2], "^-", color=WARN, label="换说法查询 @4")
    a.set_xscale("log")
    a.set_xticks(x, ["0", "1k", "10k", "50k"])
    a.set_ylim(0, 1.05)
    a.set_xlabel("干扰记忆条数")
    a.set_ylabel("召回率（40 条事实）")
    a.legend(fontsize=6.5, frameon=False, loc="center left")
    b.plot(x, [r["neon_lexical_p50_ms"] for r in v2], "o-", color=INK, label="NEON 内核")
    b.plot(x, [r["numpy_lexical_p50_ms"] for r in v2], "s--", color=GREY, label="NumPy")
    b.set_xscale("log")
    b.set_xticks(x, ["0", "1k", "10k", "50k"])
    b.set_xlabel("干扰记忆条数")
    b.set_ylabel("一次检索中位耗时 (ms)")
    b.legend(fontsize=7, frameon=False)
    save(fig, "memory.pdf")


def fig_profile():
    stages = [("qkv", "QKV 投影"), ("o", "输出投影"), ("gate_up", "gate/up 投影"), ("down", "down 投影"),
              ("head", "词表头"), ("swiglu_q", "SwiGLU+量化"), ("attn", "注意力"), ("rope_kv", "RoPE/KV 写入"),
              ("norm_q", "归一化+量化"), ("embed", "嵌入")]
    cols = [INK, TEAL, "#2B6F77", "#5FA8A3", AMBER, "#D9B44A", WARN, "#C9785C", GREY, "#DDDDDD"]
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    models = (("engine_8b.json", "8B"), ("engine_4b.json", "4B"), ("engine_1p7b.json", "1.7B"))
    for row, (f, label) in enumerate(models):
        p = load(f)["profile_ms_per_token"]
        left = 0.0
        for (k, name), c in zip(stages, cols):
            ax.barh(row, p[k], left=left, color=c, height=0.55, label=name if row == 0 else None)
            if p[k] > 1.1:
                ax.text(left + p[k] / 2, row, f"{p[k]:.2f}", ha="center", va="center", fontsize=6.5, color="white")
            left += p[k]
        ax.text(left + 0.1, row, f"{left:.2f} ms/token", va="center", fontsize=7.5)
    ax.set_yticks(range(len(models)), [m[1] for m in models])
    ax.set_xlim(0, 31)
    ax.set_xlabel("单流解码每 token 各阶段耗时 (ms，6 线程)")
    ax.legend(fontsize=6.5, frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "profile.pdf")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_throughput()
    fig_batched()
    fig_spec()
    fig_memory()
    fig_profile()
    print("figures written to", OUT)
