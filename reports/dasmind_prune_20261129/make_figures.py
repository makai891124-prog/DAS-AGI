"""Figures of the pruning report from data/*.json.

Usage: python3 make_figures.py   (writes figures/*.pdf next to this file; missing inputs are skipped)
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "figures")
INK, TEAL, WARN, GOOD, GREY, AMBER, PURPLE = "#164D58", "#3E8E8A", "#9A3B1B", "#2E7D32", "#9E9E9E", "#B07A00", "#6A4C93"

for name in ("Arial Unicode MS", "Hiragino Sans GB", "PingFang SC", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = [name, "DejaVu Sans"]
        break
plt.rcParams.update({"axes.unicode_minus": False, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})

# GGUF metadata of the three Ternary-Bonsai models (head_dim 128, 151 669-token vocabulary)
SHAPES = {"bonsai-1.7b": dict(L=28, D=2048, F=6144, Hq=16, Hkv=8),
          "bonsai-4b": dict(L=36, D=2560, F=9728, Hq=32, Hkv=8),
          "bonsai-8b": dict(L=36, D=4096, F=12288, Hq=32, Hkv=8)}
VOCAB, HD = 151669, 128
LABEL = {"bonsai-1.7b": "1.7B", "bonsai-4b": "4B", "bonsai-8b": "8B"}


def load(name):
    p = os.path.join(DATA, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def save(fig, name):
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), metadata={"CreationDate": None})
    plt.close(fig)


def weight_frac(model, plan, density=None):
    """Fraction of the dense per-token linear-weight reads (all layers + LM head) that a plan still reads."""
    s = SHAPES[model]
    D, F, L = s["D"], s["F"], s["L"]
    attn = D * HD * (s["Hq"] + 2 * s["Hkv"]) + s["Hq"] * HD * D
    total = L * (attn + 3 * D * F) + VOCAB * D
    read = VOCAB * D if not plan.get("vocab") else (plan["vocab"] + 26) * D
    rho = 1.0 - plan.get("ffn_drop", 0.0) if density is None else density
    mode = plan.get("ffn_mode", "dense")
    for l in range(L):
        if l not in plan.get("skip_attn", []):
            read += attn
        if l in plan.get("skip_ffn", []):
            continue
        if mode == "dense" or plan.get("ffn_drop", 0) == 0:
            read += 3 * D * F
        elif mode in ("up", "gate"):
            read += D * F * (1 + 2 * rho)
        elif mode == "h":
            read += D * F * (2 + rho)
        else:
            read += 3 * D * F * rho
    return read / total


def tag_of(model):
    return LABEL[model].lower().replace(".", "p")


def spec_db(model):
    """Speculative-decoding results: the current kernel (v1) if measured, else the first measurement (v0)."""
    return load(f"spec_{tag_of(model)}_v1.json") or load(f"spec_{tag_of(model)}.json")


def eval_rows(model, suite="quick"):
    db = load(f"eval_{LABEL[model].lower().replace('.', 'p')}_{suite}.json")
    return (db or {}).get("runs", {})


def speed_rows(model):
    db = load(f"speed_{LABEL[model].lower().replace('.', 'p')}.json")
    return (db or {}).get("runs", {})


def family(spec):
    if spec == "dense":
        return "dense"
    if spec.startswith("combo"):
        return "combo"
    p = spec.split(":")
    if p[0] == "depth":
        return p[1] + (":nobias" if "nobias" in p else "")
    if p[0] == "greedy":
        return "greedy"
    if p[0] == "ffn":
        return p[1] + (":plain" if "plain" in p else "") + (":nobias" if "nobias" in p else "")
    return p[0]


STYLE = {"attn": (INK, "o", "注意力子层 (attn-drop)"), "sublayer": (TEAL, "s", "任意子层 (BI)"),
         "shortgpt": (WARN, "^", "整层 ShortGPT (BI)"), "gromov": (AMBER, "v", "连续块 (角距离)"),
         "greedy": (GOOD, "D", "贪心子层 (校准 NLL)"), "attn:nobias": (GREY, "x", "注意力子层·无偏置补偿"),
         "up": (INK, "o", "up 预测器 (加权)"), "up:plain": (GREY, "x", "up 预测器 (不加权)"),
         "gate": (WARN, "^", "gate 预测器 (CATS 式)"), "h": (TEAL, "s", "中间激活 h (TEAL/WINA 式)"),
         "static": (AMBER, "v", "静态神经元 (FLAP 式)"), "static:nobias": (GREY, "+", "静态·无偏置补偿"),
         "combo": (PURPLE, "*", "组合")}


def plain_log_ticks(ax):
    """Decimal tick labels on a log y axis; minor ticks are labelled only when the range is under one decade."""
    lo, hi = ax.get_ylim()
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:.2f}") if hi / lo < 10 else NullFormatter())


DEPTH_FAMS = ("attn", "attn:nobias", "shortgpt", "gromov", "sublayer", "greedy")


def fig_quality_vs_weights(model="bonsai-1.7b"):
    """Top row: depth pruning; bottom row: FFN sparsity and combinations. Left: score delta, right: PPL ratio."""
    runs = eval_rows(model)
    if "dense" not in runs or len(runs) < 2:
        return
    base = runs["dense"]["eval"]
    groups = {}
    for spec, r in runs.items():
        if spec == "dense":
            continue
        dens = (r.get("observed_density") or {}).get("mean")
        x = 1 - weight_frac(model, r["plan"], dens)
        groups.setdefault(family(spec), []).append((x, r["eval"]["score"] - base["score"],
                                                    r["eval"]["ppl"]["ppl"] / base["ppl"]["ppl"], spec))
    rows = [[f for f in groups if f in DEPTH_FAMS], [f for f in groups if f not in DEPTH_FAMS]]
    rows = [r for r in rows if r]
    fig, axs = plt.subplots(len(rows), 2, figsize=(7.4, 2.9 * len(rows)), squeeze=False)
    for row, fams in zip(axs, rows):
        for fam in fams:
            c, m, lab = STYLE.get(fam, (GREY, ".", fam))
            pts = sorted(groups[fam])
            xs = [100 * p[0] for p in pts]
            for ax, k in ((row[0], 1), (row[1], 2)):
                ys = [100 * p[k] if k == 1 else p[k] for p in pts]
                ax.plot(xs, ys, marker=m, color=c, lw=1, ms=4, label=lab, ls="-" if fam != "combo" else "none")
                if fam == "combo":
                    for p, y in zip(pts, ys):
                        ax.annotate(p[3].split(":", 1)[1], (100 * p[0], y), fontsize=5.5, xytext=(3, -7),
                                    textcoords="offset points", color=c)
        row[0].axhline(0, color="k", lw=0.6)
        row[0].set_ylabel("综合分变化 (百分点)")
        row[1].set_yscale("log")
        row[1].axhline(1, color="k", lw=0.6)
        row[1].set_ylabel("WikiText-2 困惑度 / 稠密")
        plain_log_ticks(row[1])
        row[1].legend(fontsize=6.5, frameon=False, loc="upper left")
    for ax in axs[-1]:
        ax.set_xlabel("每 token 少读的线性层权重 (%, 含词表头)")
    save(fig, f"quality_vs_weights_{LABEL[model]}.pdf")


def fig_speed_quality():
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    colors = {"bonsai-1.7b": TEAL, "bonsai-4b": AMBER, "bonsai-8b": WARN}
    npts = 0
    for model in SHAPES:
        ev, sp = eval_rows(model), speed_rows(model)
        if "dense" not in ev:
            continue
        pts = []
        for spec, r in ev.items():
            s = sp.get(spec, {}).get("speed")
            if not s:
                continue
            pts.append((s["tok_s"], r["eval"]["score"], spec))
        npts += len(pts)
        for x, y, spec in pts:
            dense = spec == "dense"
            ax.scatter(x, y, s=46 if dense else 16, color=colors[model], marker="*" if dense else "o",
                       edgecolor="k" if dense else "none", zorder=3 if dense else 2, alpha=1 if dense else 0.75)
        sdb = spec_db(model)
        if sdb and "dense" in ev:
            best = max((v[k]["speedup"], f"{src}:{name}:{k}") for src in ("self", "cross")
                       for name, v in sdb.get(src, {}).items() for k in v if k.startswith("k"))
            tok_s = 1e3 / sdb["dense"]["ms_per_token"] * best[0]
            ax.scatter(tok_s, ev["dense"]["eval"]["score"], s=60, marker="P", color=colors[model], edgecolor="k",
                       zorder=4)
            ax.annotate(f"{LABEL[model]} 投机解码 (无损)", (tok_s, ev["dense"]["eval"]["score"]), fontsize=6.5,
                        xytext=(4, 4), textcoords="offset points")
        ax.scatter([], [], color=colors[model], label=f"Bonsai-{LABEL[model]}")
    if not npts:
        plt.close(fig)
        return
    ax.set_xscale("log")
    ax.set_xlabel("单流解码速度 (token/s, 对数轴)")
    ax.set_ylabel("综合分 (quick 套件)")
    ax.legend(fontsize=7, frameon=False)
    ax.text(0.99, 0.02, "★ 稠密   ● 剪枝配置   ✚ 跨模型投机解码", transform=ax.transAxes, ha="right", fontsize=7,
            color="#555")
    save(fig, "speed_vs_quality.pdf")


def fig_ffn_speed(model="bonsai-1.7b"):
    ev, sp = eval_rows(model), speed_rows(model)
    if not sp:
        return
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9))
    groups = {}
    for spec, r in sp.items():
        f = family(spec)
        if not spec.startswith("ffn:") or "nobias" in spec:
            continue
        s = r["speed"]
        dens = s.get("decode_density", 1 - r["plan"]["ffn_drop"])
        groups.setdefault(f, []).append((r["plan"]["ffn_drop"], s["speedup"], 1 - weight_frac(model, r["plan"], dens),
                                         ev.get(spec, {}).get("eval", {}).get("score")))
    for fam, pts in groups.items():
        c, m, lab = STYLE.get(fam, (GREY, ".", fam))
        pts.sort()
        axs[0].plot([p[0] for p in pts], [p[1] for p in pts], marker=m, color=c, lw=1, ms=4, label=lab)
        axs[1].plot([100 * p[2] for p in pts], [p[1] for p in pts], marker=m, color=c, lw=1, ms=4)
    for ax in axs:
        ax.axhline(1, color="k", lw=0.6)
        ax.set_ylabel("解码加速比 (相对稠密)")
    axs[0].set_xlabel("FFN 激活丢弃比例 (校准目标)")
    axs[1].set_xlabel("每 token 少读的线性层权重 (%)")
    axs[0].legend(fontsize=6.5, frameon=False)
    save(fig, f"ffn_speed_{LABEL[model]}.pdf")


def fig_spec():
    """Left: verify cost cost(n)/cost(1) of kernel v0 (dashed) and v1 (solid).  Right: best lossless speedup per
    draft source, v1 bars with the v0 measurement as a hollow marker."""
    colors = {"bonsai-1.7b": TEAL, "bonsai-4b": AMBER, "bonsai-8b": WARN}
    dbs = {m: spec_db(m) for m in SHAPES}
    dbs = {m: d for m, d in dbs.items() if d}
    if not dbs:
        return
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0))
    for m in SHAPES:
        for ver, ls in (("v0", "--"), ("v1", "-")):
            vc = load(f"verify_cost_{tag_of(m)}_{ver}.json")
            if vc:
                f = vc["forward"]
                ns = sorted(int(n) for n in f)
                axs[0].plot(ns, [f[str(n)]["ms"] / f["1"]["ms"] for n in ns], ls=ls, marker="o", ms=2.5,
                            color=colors[m], lw=1,
                            label=f"{LABEL[m]} {ver} (n=1: {f['1']['ms']:.1f} ms)")
        if not load(f"verify_cost_{tag_of(m)}_v1.json") and m in dbs and "verify_curve" in dbs[m]:
            c = dbs[m]["verify_curve"]
            axs[0].plot([o["n"] for o in c], [o["rel"] for o in c], marker="o", ms=3, color=colors[m],
                        label=f"{LABEL[m]} (n=1: {c[0]['ms']:.1f} ms)")
    axs[0].plot([1, 8], [1, 8], color=GREY, lw=0.6, ls=":")
    axs[0].set_xlabel("一次前向的新 token 数 n")
    axs[0].set_ylabel("耗时 / 单 token 解码")
    axs[0].legend(fontsize=5.5, frameon=False)
    labels, vals, olds, cols = [], [], [], []
    for m, d in dbs.items():
        old = load(f"spec_{tag_of(m)}.json") if load(f"spec_{tag_of(m)}_v1.json") else None
        for src in ("self", "cross"):
            for name, v in d.get(src, {}).items():
                ks = [k for k in v if k.startswith("k")]
                if not ks:
                    continue
                k = max(ks, key=lambda k: v[k]["speedup"])
                tag = "自投机" if src == "self" else f"{LABEL.get(d['meta'].get('draft'), '?')} 草稿"
                labels.append(f"{LABEL[m]} {tag} [{name}] {k}")
                vals.append(v[k]["speedup"])
                ov = ((old or {}).get(src, {}).get(name, {}).get(k) or {}).get("speedup")
                olds.append(ov)
                cols.append(colors[m])
    y = list(range(len(vals)))
    axs[1].barh(y, vals, color=cols)
    oy = [i for i, o in zip(y, olds) if o is not None]
    if oy:
        axs[1].scatter([o for o in olds if o is not None], oy, facecolor="white", edgecolor="k", s=12, zorder=3,
                       label="内核 v0")
        axs[1].legend(fontsize=6, frameon=False, loc="lower right")
    axs[1].set_yticks(y)
    axs[1].set_yticklabels(labels, fontsize=5.5)
    axs[1].axvline(1, color="k", lw=0.6)
    axs[1].set_xlabel("无损加速比 (输出与稠密贪心逐 token 相同)")
    save(fig, "speculative.pdf")


STAGES = [("qkv", "QKV", INK), ("attn", "注意力", WARN), ("o", "O 投影", PURPLE), ("gate_up", "gate+up", TEAL),
          ("down", "down", GOOD), ("head", "LM 头", AMBER), ("other", "其余", GREY)]


def fig_verify_stages(model="bonsai-1.7b", ns=(1, 2, 4, 8)):
    """Where the time of one forward over n new tokens goes, kernel v0 vs v1 (after a 300-token context)."""
    dbs = {v: load(f"verify_cost_{tag_of(model)}_{v}.json") for v in ("v0", "v1")}
    if not all(dbs.values()):
        return
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    xs, xl = [], []
    for i, n in enumerate(ns):
        for j, v in enumerate(("v0", "v1")):
            f = dbs[v]["forward"][str(n)]
            x = i * 2.6 + j
            xs.append(x)
            xl.append(f"n={n}\n{v}")
            bottom = 0.0
            for key, name, c in STAGES:
                val = f["ms"] - sum(f.get(k, 0) for k, _, _ in STAGES[:-1]) if key == "other" else f.get(key, 0)
                ax.bar(x, val, bottom=bottom, color=c, width=0.85, label=name if (i, j) == (0, 0) else None,
                       alpha=0.65 if v == "v0" else 1)
                bottom += val
            ax.text(x, bottom, f"{f['ms']:.1f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(xs)
    ax.set_xticklabels(xl, fontsize=6.5)
    ax.set_ylabel(f"{LABEL[model]} 一次前向耗时 (ms)")
    ax.legend(fontsize=6.5, frameon=False, ncol=4, loc="upper left")
    save(fig, f"verify_stages_{LABEL[model]}.pdf")


def fig_vocab():
    d = load("vocab_1p7b.json")
    if not d:
        return
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.8))
    cols = {"rank": INK, "freq": WARN, "mix": GOOD}
    texts = {"dense_greedy_en": ("-", "模型自身输出·英文"), "dense_greedy_zh": ("--", "模型自身输出·中文"),
             "ceval_val": (":", "C-Eval 题面")}
    for m in cols:
        for t, (ls, tl) in texts.items():
            pts = sorted((int(k.split(":")[1]), v[t]) for k, v in d["coverage"].items() if k.startswith(m + ":"))
            if pts:
                axs[0].plot([p[0] / 1024 for p in pts], [100 * p[1] for p in pts], ls=ls, marker="o", ms=3,
                            color=cols[m], label=f"{m} · {tl}")
    axs[0].set_xlabel("保留词表大小 (K)")
    axs[0].set_ylabel("token 覆盖率 (%)")
    axs[0].legend(fontsize=5.5, frameon=False)
    sp = d["speed"]
    xs = sorted(int(k) for k in sp if k != "full")
    axs[1].plot([x / 1024 for x in xs], [sp["full"] / sp[str(x)] for x in xs], marker="o", color=INK)
    axs[1].axhline(1, color="k", lw=0.6)
    axs[1].set_xlabel("保留词表大小 (K)")
    axs[1].set_ylabel("解码加速比 (1.7B)")
    save(fig, "vocab.pdf")


if __name__ == "__main__":
    for m in SHAPES:
        fig_quality_vs_weights(m)
    fig_ffn_speed()
    fig_speed_quality()
    fig_spec()
    fig_verify_stages()
    fig_vocab()
    print("figures written to", OUT)
