"""Draw the figures of the 2026-11-28 status report from metrics.json.

Usage: python3 make_figures.py   (writes figures/*.pdf next to this file)
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
INK, TEAL, WARN, GOOD, GREY = "#164D58", "#3E8E8A", "#9A3B1B", "#2E7D32", "#9E9E9E"

for name in ("Arial Unicode MS", "Hiragino Sans GB", "PingFang SC", "Noto Sans CJK SC",
             "Source Han Sans SC", "SimHei"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = [name, "DejaVu Sans"]
        break
plt.rcParams.update({"axes.unicode_minus": False, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})

with open(os.path.join(HERE, "metrics.json"), encoding="utf-8") as fh:
    M = json.load(fh)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), metadata={"CreationDate": None})
    plt.close(fig)


def fig_rerun():
    rows = M["fresh_rerun"][::-1]
    colors = {"strong": INK, "medium": TEAL, "weak": WARN}
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    y = range(len(rows))
    rate = [100 * r["pass"] / r["total"] for r in rows]
    ax.barh(y, rate, color=[colors[r["strength"]] for r in rows], height=0.62)
    for i, r in enumerate(rows):
        ax.text(min(rate[i], 100) + 0.6, i, f'{r["pass"]:,}/{r["total"]:,}',
                va="center", fontsize=8)
    ax.set_yticks(list(y), [r["label"] for r in rows])
    ax.set_xlim(90, 104)
    ax.set_xlabel("通过率 (%)，横轴从 90% 起")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    ax.legend(handles, ["强：单元测试/证明/精确计数", "中：内部套件", "弱：宽松阈值或手工单例"],
              loc="upper center", bbox_to_anchor=(0.35, -0.16), ncol=3, fontsize=7,
              frameon=False)
    save(fig, "fig_rerun.pdf")


def fig_speed():
    items = sorted(M["speed_ratios"]["items"], key=lambda d: d["ratio"])
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    y = range(len(items))
    ax.barh(y, [d["ratio"] for d in items],
            color=[GOOD if d["ratio"] >= 1 else WARN for d in items], height=0.62)
    ax.set_xscale("log")
    ax.axvline(1, color="black", lw=0.8)
    for i, d in enumerate(items):
        r = d["ratio"]
        ax.text(r * 1.12, i, f"{r:.2f}×" if r < 10 else f"{r:.1f}×",
                va="center", ha="left", fontsize=7.5)
    ax.set_yticks(list(y), [d["label"] for d in items])
    ax.set_xlim(0.2, 1500)
    ax.set_xlabel("基线耗时 / 新实现耗时（对数轴；<1 表示变慢）")
    save(fig, "fig_speed.pdf")


def fig_btec():
    b = M["btec"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.7),
                                 gridspec_kw={"width_ratios": [1, 1.25]})
    tasks = [("dna", "基因组启动子"), ("jets", "LHC 喷注 5 类")]
    w = 0.26
    for k, (key, name) in enumerate(tasks):
        d = b[key]
        vals = [d["btec"], d["same_scale_fp32"], d["reference"]]
        for j, (v, c) in enumerate(zip(vals, [INK, GREY, TEAL])):
            a1.bar(k + (j - 1) * w, v, w, color=c)
            a1.text(k + (j - 1) * w, v + 0.3, f"{v:.2f}", ha="center", fontsize=6.5)
    a1.set_xticks([0, 1], [t[1] for t in tasks])
    a1.set_ylim(70, 88)
    a1.set_ylabel("测试准确率 (%)")
    a1.legend(["BTEC 位电路", "同规模 FP32", "参考模型"], fontsize=7, frameon=False,
              loc="upper right")
    code = {"pass": 3, "borderline": 2, "partial": 1, "fail": 0}
    grid = [[code[s] for s in b["gates"][t]] for t, _ in tasks]
    cmap = matplotlib.colors.ListedColormap([WARN, "#E0A800", "#E0A800", GOOD])
    a2.imshow(grid, cmap=cmap, vmin=0, vmax=3, aspect="auto")
    word = {3: "通过", 2: "边界", 1: "部分", 0: "未过"}
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            a2.text(j, i, word[v], ha="center", va="center", color="white", fontsize=8)
    a2.set_xticks(range(len(b["gates"]["names"])), b["gates"]["names"],
                  rotation=35, ha="right", fontsize=7.5)
    a2.set_yticks([0, 1], ["基因组", "喷注"])
    for s in a2.spines.values():
        s.set_visible(False)
    a2.set_title("AGENTS.md 第 4 节门禁", fontsize=9)
    save(fig, "fig_btec.pdf")


def fig_research():
    r = M["research_models"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.7))
    h2q = {k: v for k, v in r["h2q_world_angle_error_deg"].items() if k != "source"}
    names = list(h2q)
    vals = [h2q[n] for n in names]
    colors = [GREY, TEAL, WARN, INK]
    a1.bar(range(len(names)), vals, color=colors)
    for i, v in enumerate(vals):
        a1.text(i, v + 1, f"{v:.1f}°", ha="center", fontsize=7.5)
    a1.set_xticks(range(len(names)), names, rotation=20, ha="right", fontsize=7.5)
    a1.set_ylabel("32 步平均角误差 (°)")
    a1.set_title("H2Q 世界模型（160 条测试轨迹）", fontsize=9)
    g = {k: v for k, v in r["group_extrapolation_A5_2"].items() if k != "source"}
    for i, (n, seeds) in enumerate(g.items()):
        a2.bar(i, sum(seeds) / len(seeds), color=INK if i == 0 else GREY, width=0.6)
        a2.scatter([i] * len(seeds), seeds, color="black", s=9, zorder=3)
    a2.set_xticks(range(len(g)), list(g), rotation=20, ha="right", fontsize=7.5)
    a2.set_ylim(0, 1.08)
    a2.set_ylabel("长度外推测试准确率")
    a2.set_title("A5 群字问题：训练短、测长 256–1000", fontsize=9)
    save(fig, "fig_research.pdf")


def fig_history():
    h = M["history_aggregates"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.5))
    hrs = h["run_hours"]
    a1.bar(range(1, len(hrs) + 1), hrs, color=[INK if x >= 24 else TEAL for x in hrs])
    a1.axhline(24, color=WARN, lw=0.9, ls="--")
    a1.text(0.6, 25.5, "24 h", color=WARN, fontsize=7.5)
    a1.set_xlabel("统一进化引擎运行（按时间顺序）")
    a1.set_ylabel("运行时长 (h)")
    a1.set_xticks(range(1, len(hrs) + 1))
    hist = sorted(((int(k), v) for k, v in h["capability_pass_histogram"].items()))
    a2.bar([str(k) for k, _ in hist], [v for _, v in hist],
           color=[GOOD if k == 111 else GREY for k, _ in hist])
    a2.set_yscale("log")
    for i, (_, v) in enumerate(hist):
        a2.text(i, v * 1.15, f"{v:,}", ha="center", fontsize=7)
    a2.set_xlabel("单次能力检查通过项数（满分 111）")
    a2.set_ylabel("记录条数（对数轴）")
    save(fig, "fig_history.pdf")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (fig_rerun, fig_speed, fig_btec, fig_research, fig_history):
        f()
    print("wrote", sorted(os.listdir(OUT)))
