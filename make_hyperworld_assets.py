"""Build LaTeX tables and figures for reports/hyperworld_20261127 from the benchmark result files.

    python make_hyperworld_assets.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from hyperworld.gate import bootstrap_ci, claim_gate  # noqa: E402

REP = Path(__file__).resolve().parent / "reports" / "hyperworld_20261127"
RES = REP / "results"
GEN = REP / "generated"


def jl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path)] if path.exists() else []


def write(name: str, text: str) -> None:
    (GEN / name).write_text(text)
    print("wrote", name)


def pm(ci, fmt="{:.2f}"):
    m, lo, hi = ci
    return f"{fmt.format(m)} \\scriptsize[{fmt.format(lo)}, {fmt.format(hi)}]"


# ---------------------------------------------------------------- benchmark 1


def group_assets() -> dict:
    rows = jl(RES / "group_runs.jsonl")
    long_rows = jl(RES / "group_runs_s5long.jsonl")
    if not rows:
        return {}
    order = ["A5_2", "A5_32", "S5_8", "S5_32"]
    models = ["H", "H-raw", "R+H", "C64", "LSTM128"]
    by = defaultdict(list)
    for r in rows:
        by[(r["task"], r["model"], "4k")].append(r)
    for r in long_rows:
        by[(r["task"], r["model"], "20k")].append(r)
    lines = []
    for task in order:
        for model in models:
            for proto in ("4k", "20k"):
                rs = sorted(by.get((task, model, proto), []), key=lambda r: r["seed"])
                if not rs:
                    continue
                acc = [r["test_256_1000"] for r in rs]
                att = ",".join(str(r["attempts"]) for r in rs)
                solved = sum(a >= 0.99 for a in acc)
                name = model.replace("C64", "Complex-64").replace("LSTM128", "LSTM-128")
                steps = "20000" if proto == "20k" else "4000"
                lines.append(
                    f"{task.replace('_', '\\_')} & {name} & {rs[0]['params']:,} & {steps} & "
                    + " / ".join(f"{a:.3f}" for a in acc)
                    + f" & {solved}/{len(rs)} & {att} \\\\"
                )
        lines.append("\\midrule")
    lines = lines[:-1]
    write(
        "tab_group.tex",
        "\\begin{tabular}{llrrlcl}\n\\toprule\n任务 & 模型 & 参数 & 步数/次 & 测试准确率 (种子 0/1/2) & 解出 & 尝试次数 \\\\\n\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )
    # figure: per task, best-of-seeds and mean accuracy
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    labels, means, mins, maxs, colors, seed_keys = [], [], [], [], [], []
    palette = {"H": "#1f77b4", "H-raw": "#9ecae1", "R+H": "#d62728", "C64": "#2ca02c", "LSTM128": "#7f7f7f"}
    for task in order:
        for model in models:
            for proto in ("4k", "20k"):
                rs = by.get((task, model, proto), [])
                if not rs:
                    continue
                acc = np.array([r["test_256_1000"] for r in rs])
                labels.append(f"{task}\n{model}{'*' if proto == '20k' else ''}")
                means.append(acc.mean()); mins.append(acc.min()); maxs.append(acc.max())
                colors.append(palette[model])
                seed_keys.append(((task, model), proto))
    x = np.arange(len(labels))
    ax.bar(x, means, color=colors, alpha=0.55)
    for i, (task_model, proto) in enumerate(seed_keys):
        accs = [r["test_256_1000"] for r in by[(*task_model, proto)]]
        ax.scatter(np.full(len(accs), i) + np.linspace(-0.2, 0.2, len(accs)), accs, s=7, color="k", zorder=3)
    ax.set_xticks(x, labels, fontsize=5.5)
    ax.set_ylabel("test acc, length 256-1000")
    ax.set_ylim(0, 1.05)
    ax.set_title("Benchmark 1: length extrapolation (bars: mean of 3 seeds, dots: individual seeds; * = 20k steps/attempt)", fontsize=7)
    fig.tight_layout()
    fig.savefig(GEN / "fig_group.pdf")
    plt.close(fig)
    return {"rows": len(rows), "long_rows": len(long_rows)}


# ---------------------------------------------------------------- benchmark 2


def se3_assets() -> dict:
    path = RES / "se3_results.json"
    if not path.exists():
        return {}
    S = json.loads(path.read_text())
    H = ["h3", "h10", "h20", "h30"]
    lines = []
    for kind, d in S["analytic"].items():
        t, w = d["test"], d["test_world_changed"]
        lines.append(
            f"{kind} & -- & 0 & " + " & ".join(f"{t[h]['pos_cm']:.1f} / {t[h]['rot_deg']:.1f}" for h in H)
            + f" & {w['h30']['pos_cm']:.1f} / {w['h30']['rot_deg']:.1f} \\\\"
        )
    lines.append("\\midrule")
    learned = defaultdict(list)
    for r in S["learned"]:
        learned[(r["model"], r["frac"])].append(r)
    for frac in (1.0, 0.1):
        for kind in ("dq", "additive", "world"):
            rs = learned.get((kind, frac), [])
            if not rs:
                continue
            cells = []
            for h in H:
                p = np.mean([r["test"][h]["pos_cm"] for r in rs])
                a = np.mean([r["test"][h]["rot_deg"] for r in rs])
                cells.append(f"{p:.1f} / {a:.1f}")
            pw = np.mean([r["test_world_changed"]["h30"]["pos_cm"] for r in rs])
            aw = np.mean([r["test_world_changed"]["h30"]["rot_deg"] for r in rs])
            lines.append(f"{kind} & {frac:g} & {rs[0]['params']:,} & " + " & ".join(cells) + f" & {pw:.1f} / {aw:.1f} \\\\")
        lines.append("\\midrule")
    lines = lines[:-1]
    write(
        "tab_se3.tex",
        "\\begin{tabular}{lrr" + "c" * 5 + "}\n\\toprule\n模型 & 数据 & 参数 & "
        + " & ".join(f"{h} ({int(h[1:]) / S['fs_hz']:.2f}s)" for h in H)
        + " & h30 世界系变换后 \\\\\n\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )
    # seed-level claim gates at h30 and h10
    gate_lines = []
    gates = {}
    for frac in (1.0, 0.1):
        for a, b in (("dq", "additive"), ("dq", "world")):
            ra = {r["seed"]: r for r in learned.get((a, frac), [])}
            rb = {r["seed"]: r for r in learned.get((b, frac), [])}
            seeds = sorted(set(ra) & set(rb))
            if not seeds:
                continue
            for h in ("h10", "h30"):
                for metric, unit in (("pos_cm", "cm"), ("rot_deg", "°")):
                    for split in ("test", "test_world_changed"):
                        g = claim_gate([rb[s][split][h][metric] for s in seeds], [ra[s][split][h][metric] for s in seeds])
                        gates[f"{a}_vs_{b}:{frac}:{split}:{h}:{metric}"] = g
                        # dq and additive are both world-invariant, so their world-changed rows duplicate the original ones
                        if split == "test" or b == "world":
                            gate_lines.append(
                                f"{a} vs {b} & {frac:g} & {h} & {'原坐标' if split == 'test' else '换世界系'} & {metric.replace('_', ' ')} & "
                                f"{g['improvement_mean']:+.2f} & [{g['ci95'][0]:+.2f}, {g['ci95'][1]:+.2f}] & \\code{{{g['verdict']}}} \\\\"
                            )
    write(
        "tab_se3_gate.tex",
        "\\begin{tabular}{lclllrll}\n\\toprule\n对比 & 数据 & 视界 & 测试 & 指标 & 改进 & 95\\% CI & 判定 \\\\\n\\midrule\n"
        + "\n".join(gate_lines)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )
    # kernel numerics
    kl = []
    for r in S["kernel_numerics"]:
        kl.append(
            f"{r['trial']} & {r['steps']:,} ({r['duration_s']:.0f}s) & \\code{{{r['variant']}}} & "
            f"{r['max_pos_err_mm']:.2e} & {r['max_rot_err_deg']:.2e} & {r['steps_per_s']:,} \\\\"
        )
    write(
        "tab_se3_kernel.tex",
        "\\begin{tabular}{lllrrr}\n\\toprule\nBROAD 试次 & 步数 (时长) & 实现 & 最大位置误差 (mm) & 最大角误差 (°) & 步/秒 \\\\\n\\midrule\n"
        + "\n".join(kl)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )
    kg = S["kernel_gate"]
    ml = []
    for name, m in kg["measurements"].items():
        ml.append(f"\\code{{{name}}} & {m['loss']:.5f} & {m['tps']:,.0f} & {m['p99_ms']:.2f} \\\\")
    dl = []
    for name, d in kg["decisions"].items():
        c = d["checks"]
        dl.append(
            f"\\code{{{name}}} & {c['loss_delta']:.2e} & {c['tps_ratio']:.2f} & {c['p99_regress']:+.2f} & "
            f"\\code{{{d['verdict']}}} \\\\"
        )
    write(
        "tab_kernel_gate.tex",
        "\\begin{tabular}{lrrr}\n\\toprule\n后端 & 测试损失 & 窗口/秒 & p99 (ms) \\\\\n\\midrule\n" + "\n".join(ml)
        + "\n\\bottomrule\n\\end{tabular}\\par\\medskip\n"
        "\\begin{tabular}{lrrrl}\n\\toprule\n候选 vs 基线 & $|\\Delta\\text{loss}|$ & TPS 比 & p99 回退 & 判定 \\\\\n\\midrule\n"
        + "\n".join(dl)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )
    # figure: error vs horizon
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    hs = np.array([int(h[1:]) for h in H]) / S["fs_hz"]
    styles = {"hold": ("#7f7f7f", "--"), "cv": ("#bcbd22", "--"), "screw": ("#8c564b", "--")}
    for kind, d in S["analytic"].items():
        c, ls = styles[kind]
        axes[0].plot(hs, [d["test"][h]["pos_cm"] for h in H], ls, color=c, label=kind)
        axes[1].plot(hs, [d["test"][h]["rot_deg"] for h in H], ls, color=c, label=kind)
    lc = {"dq": "#d62728", "additive": "#1f77b4", "world": "#2ca02c"}
    for kind in ("dq", "additive", "world"):
        rs = learned.get((kind, 1.0), [])
        if not rs:
            continue
        for k, key in enumerate(("pos_cm", "rot_deg")):
            axes[k].plot(hs, [np.mean([r["test"][h][key] for r in rs]) for h in H], "-o", ms=3, color=lc[kind], label=kind)
            axes[k].plot(hs, [np.mean([r["test_world_changed"][h][key] for r in rs]) for h in H], ":", color=lc[kind],
                         label=f"{kind} (world-changed)" if kind == "world" else None)
    axes[0].set_ylabel("position error (cm)"); axes[1].set_ylabel("rotation error (deg)")
    for a in axes:
        a.set_xlabel("horizon (s)")
        a.set_yscale("log")
    axes[1].legend(fontsize=6, ncol=2)
    fig.suptitle("Benchmark 2: BROAD 6-DoF forecasting (test trials, 3 seeds, full data)", fontsize=8)
    fig.tight_layout()
    fig.savefig(GEN / "fig_se3.pdf")
    plt.close(fig)
    return {"gates": gates}


# ---------------------------------------------------------------- benchmark 3


def code_initial_value_acc(seed: int, key: str) -> float:
    """Accuracy of answering every ``assert v==`` with v's initial value, on the exact eval set."""
    from run_hyperworld_stream import _code_eval_set

    L, prefix = int(key[1:].split("_")[0]), not key.endswith("_noprefix")
    x, pos, ans = _code_eval_set(seed, L, prefix=prefix, bench="code")
    hits = [("abcde".index(chr(int(x[i, p - 3]))) == a) for i in range(x.shape[0]) for p, a in zip(pos[i], ans[i])]
    return float(np.mean(hits))


def stream_assets() -> dict:
    rows = jl(RES / "stream_runs.jsonl")
    if not rows:
        return {}
    from run_hyperworld_stream import summarize

    S = summarize(rows)
    variants = list(S["variants"])
    if S["text"]:
        lines = []
        for v in variants:
            d = S["text"].get(v)
            if not d:
                continue
            lines.append(
                f"{v} & {d['params']:,} & {pm(d['preq_bpb_all'], '{:.3f}')} & {pm(d['preq_bpb_last25'], '{:.3f}')} & "
                f"{pm(d['held_bpb_T256'], '{:.3f}')} & {pm(d['held_bpb_T1024'], '{:.3f}')} & {d['bytes_per_s']:,.0f} \\\\"
            )
        write(
            "tab_stream_text.tex",
            "\\begin{tabular}{lrllllr}\n\\toprule\n变体 & 参数 & 预序 bpb (全程) & 预序 bpb (后 25\\%) & 留出 bpb T=256 & 留出 bpb T=1024 & 字节/秒 \\\\\n\\midrule\n"
            + "\n".join(lines)
            + "\n\\bottomrule\n\\end{tabular}\n",
        )
    for bench in ("code", "perm"):
        if not S[bench]:
            continue
        keys = [k for k in next(iter(S[bench].values())) if k.endswith(".acc")]
        lines = []
        for v in variants:
            d = S[bench].get(v)
            if not d:
                continue
            lines.append(
                f"{v} & {pm(d['preq_answer_acc_last25'])} & " + " & ".join(pm(d[k]) for k in keys) + " \\\\"
            )
        if bench == "code":  # reference: "the asserted variable still holds its initial value"
            seeds = sorted({r["seed"] for r in rows if r["bench"] == "code"})
            h = {k: bootstrap_ci([code_initial_value_acc(sd, k[:-4]) for sd in seeds]) for k in keys}
            lines.append("\\midrule\n初值启发式 & -- & " + " & ".join(pm(h[k]) for k in keys) + " \\\\")
            S["code_initial_value_heuristic"] = h
        head = " & ".join(k.replace(".acc", "").replace("_noprefix", " 无前缀").replace("L", "L=") for k in keys)
        write(
            f"tab_stream_{bench}.tex",
            "\\begin{tabular}{l" + "l" * (1 + len(keys)) + "}\n\\toprule\n变体 & 预序答案准确率 & " + head + " \\\\\n\\midrule\n"
            + "\n".join(lines)
            + "\n\\bottomrule\n\\end{tabular}\n",
        )
    # selected claim gates
    pick = []
    for key, g in S["gates"].items():
        bench, pair, metric = key.split(":", 2)
        if (bench == "text" and metric in ("preq_bpb_last25", "held_bpb_T1024")) or (
            bench in ("code", "perm") and metric in ("preq_answer_acc_last25",) + tuple(f"L{L}.acc" for L in (64, 128))
        ):
            lo, hi = g["ci95"]
            pick.append(
                f"{bench} & {pair.replace('_vs_', ' vs ')} & \\code{{{metric}}} & {g['improvement_mean']:+.3f} & "
                f"[{lo:+.3f}, {hi:+.3f}] & \\code{{{g['verdict']}}} \\\\"
            )
    write(
        "tab_stream_gates.tex",
        "\\begin{longtable}{lllrll}\n\\caption{字节流基准的预先指定配对比较（$n=3$ 个种子）。}\\label{tab:sgates}\\\\\n\\toprule\n基准 & 对比 & 指标 & 改进 & 95\\% CI & 判定 \\\\\n\\midrule\n\\endfirsthead\n\\toprule\n基准 & 对比 & 指标 & 改进 & 95\\% CI & 判定 \\\\\n\\midrule\n\\endhead\n"
        + "\n".join(pick)
        + "\n\\bottomrule\n\\end{longtable}\n",
    )
    # figure: prequential curves
    benches = [b for b in ("text", "perm", "code") if any(r["bench"] == b for r in rows)]
    fig, axes = plt.subplots(1, len(benches), figsize=(2.6 * len(benches), 2.5))
    axes = np.atleast_1d(axes)
    cmap = {"M0": "#7f7f7f", "M1": "#bcbd22", "M2": "#2ca02c", "M3": "#1f77b4", "M4": "#9467bd", "M5": "#d62728", "M5h": "#8c564b", "M5o": "#e377c2", "M5L": "#17becf", "M5Lo": "#000000", "M6": "#ff7f0e"}
    for ax, b in zip(axes, benches):
        for v in variants:
            cs = [r["preq_curve"] for r in rows if r["bench"] == b and r["variant"] == v]
            if not cs:
                continue
            n = min(len(c) for c in cs)
            c = np.mean([c[:n] for c in cs], 0)
            ax.plot(np.arange(n) * 50, c, color=cmap[v], label=v, lw=1)
        ax.set_xlabel("step")
        ax.set_ylabel("prequential bits/byte" if b == "text" else "prequential answer acc")
        ax.set_title({"text": "FineWeb-Edu bytes", "perm": "reset word stream (A5)", "code": "Python swap trace"}[b], fontsize=8)
    axes[-1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(GEN / "fig_stream.pdf")
    plt.close(fig)
    (RES / "stream_summary.json").write_text(json.dumps(S, indent=1))
    return {"n_rows": len(rows)}


def diag_assets() -> dict:
    path = RES / "perm_reset_diag.json"
    if not path.exists():
        return {}
    D = json.loads(path.read_text())
    lines = []
    for v in ("M5", "M5h"):
        if v not in D:
            continue
        for li, layer in enumerate(("layer0", "layer1")):
            d = D[v]["layers"][layer]
            pair = lambda k, f="{:.2f}": f"{f.format(d['L16'][k])} / {f.format(d['L128'][k])}"
            acc = f"{D[v]['acc']['L16']:.2f} / {D[v]['acc']['L128']:.2f}" if li == 0 else ""
            lines.append(
                f"{v if li == 0 else ''} & {li + 1} & {d['L16']['keep_hash']:.2f} & {pair('keep_letter')} & "
                f"{pair('retention', '{:.3f}')} & {pair('qnorm_query')} & {acc} \\\\"
            )
    write(
        "tab_perm_diag.tex",
        "\\begin{tabular}{llrllll}\n\\toprule\n变体 & 层 & $\\bar\\lambda$(\\#) & $\\bar\\lambda$(字母) & 段内保留 $\\prod\\lambda$ & $\\|q\\|$(查询) & 准确率 \\\\\n"
        "& & & L16 / L128 & L16 / L128 & L16 / L128 & L16 / L128 \\\\\n\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )
    return {"variants": list(D)}


def perm_long_assets() -> dict:
    """Benchmark 3b: A5 reset word stream with 6000 steps + segment-length curriculum."""
    path = RES / "perm_long.jsonl"
    if not path.exists():
        return {}
    order = ["M2", "M5", "M5L", "M5o", "M5Lo", "M5L-pure", "M5Lo-pure"]
    cfg = lambda r: (r.get("batch", 16), r.get("lr", 3e-3))
    raw = jl(path) + (jl(RES / "perm_long_opt.jsonl") if (RES / "perm_long_opt.jsonl").exists() else [])
    raw = [r for r in raw if cfg(r)[0] == 16]  # batch-64 runs have their own table (perm_opt_assets)
    rows = sorted({(r["variant"], cfg(r), r["seed"]): r for r in raw}.values(),
                  key=lambda r: (order.index(r["variant"]), cfg(r), r["seed"]))
    # per-channel eta was added later; older rows take it from the deterministic rerun if the accuracies agree exactly
    rerun = {(r["variant"], r["seed"]): r for r in jl(RES / "perm_long_eta.jsonl")} if (RES / "perm_long_eta.jsonl").exists() else {}

    def eta_min(r, L):
        q = r
        if r.get("eta") and "layer0_min_channel" not in r["eta"][f"L{L}"]:
            q = rerun.get((r["variant"], r["seed"]))
            if q is None or any(q[f"L{k}"]["acc"] != r[f"L{k}"]["acc"] for k in (16, 32, 64, 128)):
                return None
        if not q.get("eta"):
            return None
        e = q["eta"][f"L{L}"]
        return min(v for k, v in e.items() if k.endswith("_min_channel"))

    def group(r):
        b, lr = cfg(r)
        return r["variant"] if (b, lr) == (16, 3e-3) else f"{r['variant']} (B{b}, lr {lr:g})"

    lines, out = [], []
    for r in rows:
        eta = r.get("eta")
        e = (lambda L: f"{eta[f'L{L}']['layer0']:.3f}") if eta else (lambda L: "--")
        m = {L: eta_min(r, L) for L in (16, 128)}
        b, lr = cfg(r)
        lines.append(
            f"\\code{{{r['variant']}}} & {b} / {lr:g} & {r['seed']} & {r['preq_answer_acc_last25']:.3f} & "
            + " & ".join(f"{r[f'L{L}']['acc']:.3f}" for L in (16, 32, 64, 128))
            + f" & {r['L16_noprefix']['acc']:.3f} & {e(16)} & {e(128)} & "
            + " & ".join("--" if m[L] is None else f"{m[L]:.3f}" for L in (16, 128))
            + " \\\\"
        )
        out.append({"group": group(r), "seed": r["seed"], "L16": r["L16"]["acc"], "L128": r["L128"]["acc"], "eta_min": m})
    write(
        "tab_perm_long.tex",
        "\\begin{tabular}{llrrrrrrrrrrr}\n\\toprule\n& & & & \\multicolumn{4}{c}{测试准确率（带前缀段）} & & \\multicolumn{2}{c}{$\\eta$（第 1 层，8 通道合并）} & \\multicolumn{2}{c}{$\\eta_{\\min}$（单通道最小）} \\\\\n"
        "\\cmidrule(lr){5-8}\\cmidrule(lr){10-11}\\cmidrule(lr){12-13}\n变体 & 批量 / 学习率 & 种子 & 预序 & L16 & L32 & L64 & L128 & L16 无前缀 & L16 & L128 & L16 & L128 \\\\\n\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )
    groups = list(dict.fromkeys(group(r) for r in rows))
    colors = plt.get_cmap("tab10").colors
    cmap = {g: colors[k % 10] for k, g in enumerate(groups)}
    styles = {0: "-", 1: "--", 2: ":"}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=True)
    for r in rows:
        steps = [c["step"] for c in r["curve"]]
        for ax, L in zip(axes, (16, 64)):
            ax.plot(steps, [c[f"L{L}"] for c in r["curve"]], color=cmap[group(r)], lw=1,
                    ls=styles.get(r["seed"], "-."), label=group(r) if r["seed"] == min(q["seed"] for q in rows if group(q) == group(r)) else None)
    for ax, L in zip(axes, (16, 64)):
        ax.axhline(0.2, color="0.6", lw=0.6, ls=":")
        ax.set_xlabel("step")
        ax.set_title(f"test accuracy, L={L} letters", fontsize=8)
    axes[0].set_ylabel("answer accuracy")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=6, loc="center left", bbox_to_anchor=(0.76, 0.5), frameon=False,
               title="seed 0 solid, 1 dashed, 2 dotted", title_fontsize=6)
    fig.tight_layout(rect=(0, 0, 0.76, 1))
    fig.savefig(GEN / "fig_perm_long.pdf")
    plt.close(fig)
    return {"runs": out}


def _eta_min(eta: dict | None, L: int):
    if not eta or "layer0_min_channel" not in eta[f"L{L}"]:
        return None
    return min(v for k, v in eta[f"L{L}"].items() if k.endswith("_min_channel"))


def perm_opt_assets() -> dict:
    """Benchmark 3b optimisation probe: batch 64, LR 1e-2; final and validation-selected checkpoints."""
    raw = [r for r in jl(RES / "perm_long_opt.jsonl") if r.get("batch") == 64] + jl(RES / "perm_long_sel.jsonl")
    if not raw:
        return {}
    order = ["M5Lo-pure", "M5L-pure", "M5Lo"]
    rows = sorted({(r["variant"], r["seed"]): r for r in raw}.values(),  # later (selection) rows win
                  key=lambda r: (order.index(r["variant"]), r["seed"]))
    f3 = lambda x: "--" if x is None else f"{x:.3f}"
    lines, out = [], []
    for r in rows:
        s = r.get("sel")
        lines.append(
            f"\\code{{{r['variant']}}} & {r['seed']} & {r['preq_answer_acc_last25']:.3f} & "
            + " & ".join(f"{r[f'L{L}']['acc']:.3f}" for L in (16, 32, 64, 128))
            + f" & {f3(_eta_min(r.get('eta'), 128))} & "
            + (f"{s['step']} & {s['val']:.3f} & " + " & ".join(f"{s[f'L{L}']['acc']:.3f}" for L in (16, 32, 64, 128))
               + f" & {f3(_eta_min(s.get('eta'), 128))}" if s else " & ".join(["--"] * 7))
            + " \\\\"
        )
        out.append({"variant": r["variant"], "seed": r["seed"], "final_L128": r["L128"]["acc"],
                    "sel_L128": s["L128"]["acc"] if s else None, "sel_step": s["step"] if s else None})
    write(
        "tab_perm_opt.tex",
        "\\begin{tabular}{lrrrrrrrrrrrrrr}\n\\toprule\n& & & \\multicolumn{5}{c}{最终检查点} & \\multicolumn{7}{c}{按验证集选择的检查点} \\\\\n"
        "\\cmidrule(lr){4-8}\\cmidrule(lr){9-15}\n变体 & 种子 & 预序 & L16 & L32 & L64 & L128 & $\\eta_{\\min}$ L128 & 步 & 验证 & L16 & L32 & L64 & L128 & $\\eta_{\\min}$ L128 \\\\\n\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )
    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(1, len(order), figsize=(7.4, 2.4), sharey=True)
    for ax, v in zip(axes, order):
        for r in (q for q in rows if q["variant"] == v):
            c = colors[r["seed"] % 10]
            steps = [p["step"] for p in r["curve"]]
            ax.plot(steps, [p["L64"] for p in r["curve"]], color=c, lw=1, label=f"seed {r['seed']}")
            if r.get("sel"):
                k = steps.index(r["sel"]["step"])
                ax.plot([steps[k]], [r["curve"][k]["L64"]], "o", color=c, ms=3)
        ax.axhline(0.2, color="0.6", lw=0.6, ls=":")
        ax.set_title(v, fontsize=8)
        ax.set_xlabel("step")
    axes[0].set_ylabel("test accuracy, L=64")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=6, loc="center left", bbox_to_anchor=(0.86, 0.5), frameon=False,
               title="dot: selected", title_fontsize=6)
    fig.tight_layout(rect=(0, 0, 0.86, 1))
    fig.savefig(GEN / "fig_perm_opt.pdf")
    plt.close(fig)
    return {"runs": out}


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    out = {"group": group_assets(), "se3": se3_assets(), "stream": stream_assets(), "diag": diag_assets(),
           "perm_long": perm_long_assets(), "perm_opt": perm_opt_assets()}
    (GEN / "assets_manifest.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
