"""LaTeX tables of the pruning report from data/*.json (writes tables/*.tex; missing inputs give empty tables).

Usage: python3 make_tables.py
"""
import json
import math
import os

from make_figures import HD, LABEL, SHAPES, VOCAB, family, load, spec_db, weight_frac

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tables")
TASKS = ["arc_easy", "arc_challenge", "hellaswag", "piqa", "winogrande"]
MAIN = {"arc_easy": "acc", "arc_challenge": "acc_norm", "hellaswag": "acc_norm", "piqa": "acc_norm",
        "winogrande": "acc", "ceval": "acc", "gsm8k": "acc"}
TASK_ZH = {"arc_easy": "ARC-e", "arc_challenge": "ARC-c", "hellaswag": "HS", "piqa": "PIQA", "winogrande": "Wino"}


def tag(model):
    return LABEL[model].lower().replace(".", "p")


def write(name, body):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as fh:
        fh.write(body)


def tt(spec):
    return r"\allowbreak".join(r"\code{" + part + "}" for part in spec.replace("+", "+\n").split("\n"))


def score_delta(ev):
    """(delta, se) of the headline score against the dense run, from paired per-task deltas."""
    v = ev.get("vs_ref", {})
    ts = [t for t in ev["tasks"] if t in v]
    if not ts:
        return None, None
    d = sum(v[t]["delta"] for t in ts) / len(ts)
    se = math.sqrt(sum(v[t]["se"] ** 2 for t in ts)) / len(ts)
    return d, se


def pp(x, signed=True):
    return "$" + ("{:+.1f}" if signed else "{:.1f}").format(100 * x) + "$"


def config_rows(model, specs_filter, speed):
    ev = (load(f"eval_{tag(model)}_quick.json") or {}).get("runs", {})
    sp = (load(f"speed_{tag(model)}.json") or {}).get("runs", {})
    if "dense" not in ev:
        return [], None
    base = ev["dense"]["eval"]
    rows = []
    for spec, r in ev.items():
        if not specs_filter(spec):
            continue
        e = r["eval"]
        plan = r["plan"]
        dens = (r.get("observed_density") or {}).get("mean")
        less = 1 - weight_frac(model, plan, dens)
        d, se = score_delta(e) if spec != "dense" else (0.0, 0.0)
        s = sp.get(spec, {}).get("speed") if speed else None
        rows.append(dict(spec=spec, plan=plan, dens=dens, less=less, score=e["score"], d=d, se=se,
                         ppl=e.get("ppl", {}).get("ppl"), ppl_ratio=(e.get("ppl", {}).get("ppl") or 0) / base["ppl"]["ppl"],
                         fid=e.get("vs_ref", {}).get("top1_fidelity", 1.0), speed=s, tasks=e["tasks"]))
    return rows, base


def fmt_row(r, with_density=False):
    nsub = f"{len(r['plan']['skip_attn'])}/{len(r['plan']['skip_ffn'])}"
    dens = f"{100 * r['dens']:.0f}\\%" if r["dens"] is not None else "--"
    spd = f"{r['speed']['speedup']:.2f}$\\times$" if r["speed"] else "--"
    d = "--" if r["spec"] == "dense" else f"{pp(r['d'])}$\\pm${100 * r['se']:.1f}"
    cells = [tt(r["spec"]), dens if with_density else nsub, f"{100 * r['less']:.1f}\\%", f"{100 * r['score']:.1f}", d,
             f"{r['ppl']:.2f}", f"{r['ppl_ratio']:.2f}", f"{100 * r['fid']:.1f}\\%", spd]
    return " & ".join(cells) + r" \\"


def table_configs(model, name, filt, caption, label, with_density=False):
    rows, base = config_rows(model, filt, speed=True)
    if not rows:
        write(name, "% no data\n")
        return
    order = {"dense": -1}
    rows.sort(key=lambda r: (order.get(r["spec"], 0), family(r["spec"]), r["less"]))
    col2 = "实测保留" if with_density else "删注意力/FFN"
    head = (r"\begin{longtable}{L{0.22\linewidth}rrrrrrrr}" "\n" rf"\caption{{{caption}}}\label{{{label}}}\\" "\n"
            r"\toprule" "\n"
            rf"配置 & {col2} & 少读权重 & 综合分 & $\Delta$(pp) & PPL & PPL 比 & top-1 一致 & 解码加速 \\" "\n"
            r"\midrule\endfirsthead" "\n" r"\toprule" "\n"
            rf"配置 & {col2} & 少读权重 & 综合分 & $\Delta$(pp) & PPL & PPL 比 & top-1 一致 & 解码加速 \\" "\n"
            r"\midrule\endhead" "\n")
    body, fam = [], None
    for r in rows:
        f = family(r["spec"])
        if fam is not None and f != fam:
            body.append(r"\midrule")
        fam = f
        body.append(fmt_row(r, with_density))
    write(name, "{\\small\\setlength{\\tabcolsep}{3pt}\n" + head + "\n".join(body) + "\n\\bottomrule\n\\end{longtable}}\n")


def table_tasks(model, name, specs):
    ev = (load(f"eval_{tag(model)}_quick.json") or {}).get("runs", {})
    specs = [s for s in specs if s in ev]
    if not specs:
        write(name, "% no data\n")
        return
    lines = [r"\begin{center}\small\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{l" + "r" * (len(TASKS) + 1) + "}", r"\toprule",
             "配置 & " + " & ".join(TASK_ZH[t] for t in TASKS) + r" & 综合分 \\", r"\midrule"]
    for s in specs:
        e = ev[s]["eval"]
        cells = []
        for t in TASKS:
            v = e["tasks"][t][MAIN[t]]
            dv = e.get("vs_ref", {}).get(t)
            cells.append(f"{100 * v:.1f}" + (f" ({pp(dv['delta'])})" if dv else ""))
        lines.append(tt(s) + " & " + " & ".join(cells) + f" & {100 * e['score']:.1f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    write(name, "\n".join(lines) + "\n")


def table_scale(name):
    lines = [r"\begin{center}\small\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"模型 & 配置 & 少读权重 & 综合分 & $\Delta$(pp) & PPL 比 & top-1 一致 & token/s \\", r"\midrule"]
    any_row = False
    big = set()
    for model in SHAPES:
        if model != "bonsai-1.7b":
            big |= set((load(f"eval_{tag(model)}_quick.json") or {}).get("runs", {}))
    for model in SHAPES:
        rows, base = config_rows(model, (lambda s: s in big) if model == "bonsai-1.7b" and big else (lambda s: True),
                                 speed=True)
        if not rows:
            continue
        if any_row:
            lines.append(r"\midrule")
        rows.sort(key=lambda r: (r["spec"] != "dense", r["less"]))
        for r in rows:
            any_row = True
            d = "--" if r["spec"] == "dense" else f"{pp(r['d'])}$\\pm${100 * r['se']:.1f}"
            tps = f"{r['speed']['tok_s']:.1f}" if r["speed"] else "--"
            lines.append(f"{LABEL[model]} & {tt(r['spec'])} & {100 * r['less']:.1f}\\% & {100 * r['score']:.1f} & {d} & "
                         f"{r['ppl_ratio']:.2f} & {100 * r['fid']:.1f}\\% & {tps}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    write(name, "\n".join(lines) + "\n" if any_row else "% no data\n")


def table_reason(name):
    lines = [r"\begin{center}\small", r"\begin{tabular}{llrrrr}", r"\toprule",
             r"模型 & 配置 & C-Eval acc & $\Delta$(pp) & GSM8K acc & $\Delta$(pp) \\", r"\midrule"]
    any_row = False
    for model in SHAPES:
        db = load(f"eval_{tag(model)}_reason.json")
        if not db:
            continue
        for spec, r in db["runs"].items():
            e = r["eval"]
            v = e.get("vs_ref", {})
            ce = e["tasks"].get("ceval", {}).get("acc")
            gs = e["tasks"].get("gsm8k", {}).get("acc")

            def dd(t):
                return f"{pp(v[t]['delta'])}$\\pm${100 * v[t]['se']:.1f}" if t in v else "--"

            any_row = True
            lines.append(f"{LABEL[model]} & {tt(spec)} & {100 * ce:.1f} & {dd('ceval')} & {100 * gs:.1f} & {dd('gsm8k')}"
                         + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    write(name, "\n".join(lines) + "\n" if any_row else "% no data\n")


def table_spec(name):
    lines = [r"{\small\setlength{\tabcolsep}{3.5pt}",
             r"\begin{longtable}{lL{0.27\linewidth}rrrrrrr}",
             r"\caption{投机解码（贪心，8 个提示各 128 token；全部与稠密贪心逐 token 相同）。内核 v1 实测，"
             r"最后一列为同一配置在内核 v0 上的加速比。}\label{tab:spec}\\",
             r"\toprule",
             r"目标 & 草稿 & $k$ & 接受率 & token/轮 & 草稿 ms/轮 & 验证 ms/轮 & 加速 & v0 \\",
             r"\midrule\endfirsthead",
             r"\toprule 目标 & 草稿 & $k$ & 接受率 & token/轮 & 草稿 ms/轮 & 验证 ms/轮 & 加速 & v0 \\ \midrule\endhead"]
    any_row = False
    for model in SHAPES:
        d = spec_db(model)
        if not d:
            continue
        old = load(f"spec_{tag(model)}.json") if load(f"spec_{tag(model)}_v1.json") else None
        if any_row:
            lines.append(r"\midrule")
        od = f"{old['dense']['ms_per_token']:.2f} ms" if old else "--"
        lines.append(f"{LABEL[model]} & 稠密基线 & -- & -- & 1.00 & -- & {d['dense']['ms_per_token']:.2f} & 1.00$\\times$"
                     f" & {od}" + r" \\")
        for src in ("self", "cross"):
            for spec, row in d.get(src, {}).items():
                who = "自身 " if src == "self" else f"{LABEL.get(d['meta'].get('draft'), '?')} "
                for k in sorted(x for x in row if x.startswith("k")):
                    o = row[k]
                    any_row = True
                    sp = f"{o['speedup']:.2f}$\\times$"
                    if o["speedup"] >= 1.05:
                        sp = r"\textbf{" + sp + "}"
                    flag = "" if o.get("lossless", True) else r"\,\textcolor{warn}{!}"
                    ov = ((old or {}).get(src, {}).get(spec, {}).get(k) or {}).get("speedup")
                    lines.append(f"{LABEL[model]} & {who}{tt(spec)} & {k[1:]} & {o['acceptance']:.2f} & "
                                 f"{o['tokens_per_call']:.2f} & {o['draft_ms_per_call']:.1f} & {o['verify_ms_per_call']:.1f} & "
                                 f"{sp}{flag} & " + (f"{ov:.2f}" if ov else "--") + r" \\")
    lines += [r"\bottomrule", r"\end{longtable}}"]
    write(name, "\n".join(lines) + "\n" if any_row else "% no data\n")


def count_lossless():
    """(lossless, total) speculative runs over all spec_*.json files (v0 and v1)."""
    ok = tot = 0
    for model in SHAPES:
        for f in (f"spec_{tag(model)}.json", f"spec_{tag(model)}_v1.json", f"spec_{tag(model)}_v1_t8.json"):
            d = load(f) or {}
            for src in ("self", "cross"):
                for row in d.get(src, {}).values():
                    for k, o in row.items():
                        if k.startswith("k"):
                            tot += 1
                            ok += bool(o.get("lossless", False))
    return ok, tot


def table_draft(name):
    """App-path speculation (DASMind scheduler): plain vs prompt lookup vs a 1.7B draft model, per task."""
    temps = [0.0, 0.5]
    lines = [r"{\small\setlength{\tabcolsep}{3.5pt}",
             r"\begin{longtable}{ll" + "rrrr" * len(temps) + "}",
             r"\caption{应用路径的投机解码（DASMind 调度器，每任务 192 token；$T{=}0$ 取 3 次最好，$T{=}0.5$ 取 3 个种子的中位数；"
             r"“查表”为提示查找草稿，“草稿”为 1.7B 草稿模型，括号内为草稿接受率）。}\label{tab:draft}\\",
             r"\toprule",
             r" & & \multicolumn{4}{c}{$T{=}0$（贪心）} & \multicolumn{4}{c}{$T{=}0.5$（采样）} \\",
             r"模型 & 任务 & 基线 tok/s & 查表 & 草稿 & 相同 & 基线 tok/s & 查表 & 草稿 & \\",
             r"\midrule\endfirsthead",
             r"\toprule 模型 & 任务 & 基线 tok/s & 查表 & 草稿 & 相同 & 基线 tok/s & 查表 & 草稿 & \\ \midrule\endhead"]
    any_row = False
    geo = lambda xs: math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")  # noqa: E731
    for model in SHAPES:
        d = load(f"draft_{tag(model)}_v1.json") or load(f"draft_{tag(model)}.json")
        old = load(f"draft_{tag(model)}.json") if load(f"draft_{tag(model)}_v1.json") else None
        if not d:
            continue
        if any_row:
            lines.append(r"\midrule")
        by = {(r["task"], r["temp"]): r for r in d["rows"]}
        tasks = list(dict.fromkeys(r["task"] for r in d["rows"]))
        gm = {t: {m: [] for m in ("lookup", "draft")} for t in temps}
        for task in tasks:
            cells = []
            for t in temps:
                r = by.get((task, t))
                if r is None:
                    cells += ["--"] * 4
                    continue
                for m in ("lookup", "draft"):
                    gm[t][m].append(r[f"{m}_speedup"])
                sp = lambda m: (r"\textbf{%.2f$\times$}" if r[f"{m}_speedup"] >= 1.05 else r"%.2f$\times$") % r[f"{m}_speedup"]  # noqa: E731,B023
                cells += [f"{r['plain_tok_s']:.1f}", sp("lookup"), sp("draft") + f" ({r['draft_acceptance']:.2f})",
                          (r"\ok" if r.get("identical") else r"\no") if t == 0 else ""]
            any_row = True
            lines.append(f"{LABEL[model]} & {task.replace('_', r'\_')} & " + " & ".join(cells) + r" \\")
        cells = []
        for t in temps:
            cells += ["", f"{geo(gm[t]['lookup']):.2f}$\\times$", f"{geo(gm[t]['draft']):.2f}$\\times$", ""]
        lines.append(f"{LABEL[model]} & 几何平均 & " + " & ".join(cells) + r" \\")
        if old:
            cells = []
            for t in temps:
                rs = [r for r in old["rows"] if r["temp"] == t]
                cells += ["", f"{geo([r['lookup_speedup'] for r in rs]):.2f}$\\times$",
                          f"{geo([r['draft_speedup'] for r in rs]):.2f}$\\times$", ""]
            lines.append(f"{LABEL[model]} & \\textcolor{{gray}}{{v0 几何平均}} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{longtable}}"]
    write(name, "\n".join(lines) + "\n" if any_row else "% no data\n")


def table_verify(name):
    """Cost of one forward over n new tokens (300-token context), kernel v0 vs v1, and relative to n=1."""
    lines = [r"\begin{center}\small", r"\begin{tabular}{ll" + "r" * 7 + "}", r"\toprule"]
    any_row = False
    for model in SHAPES:
        dbs = {v: load(f"verify_cost_{tag(model)}_{v}.json") for v in ("v0", "v1")}
        if not dbs["v1"]:
            continue
        ns = sorted(int(n) for n in dbs["v1"]["forward"])
        if not any_row:
            lines.append(r"模型 & 行 & " + " & ".join(f"$n{{=}}{n}$" for n in ns) + r" \\")
        lines.append(r"\midrule")
        any_row = True
        for v in ("v0", "v1"):
            if not dbs[v]:
                continue
            f = dbs[v]["forward"]
            lines.append(f"{LABEL[model]} & {v} ms & " + " & ".join(f"{f[str(n)]['ms']:.1f}" for n in ns) + r" \\")
        for v in ("v0", "v1"):
            if not dbs[v]:
                continue
            f = dbs[v]["forward"]
            cells = [f"{f[str(n)]['ms'] / f['1']['ms']:.2f}" for n in ns]
            if v == "v1":
                cells = [r"\textbf{" + c + "}" for c in cells]
            lines.append(f"{LABEL[model]} & {v} 相对 $n{{=}}1$ & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    write(name, "\n".join(lines) + "\n" if any_row else "% no data\n")


REALISE_1P7B = ["depth:attn:8", "depth:attn:16", "depth:shortgpt:4", "depth:shortgpt:8", "depth:gromov:8", "greedy:4",
                "greedy:8", "ffn:up:0.5", "ffn:up:0.7", "ffn:up:0.9", "ffn:gate:0.5", "ffn:gate:0.7", "ffn:h:0.5",
                "ffn:h:0.7", "ffn:static:0.5", "combo:greedy:4+up:0.5", "combo:greedy:8+up:0.7", "vocab:32768:mix"]


def table_realise(name):
    """Measured decode speedup against the weight-read bound 1 / (fraction of weights still read)."""
    lines = [r"{\small\setlength{\tabcolsep}{4pt}",
             r"\begin{longtable}{llrrrrr}",
             r"\caption{单流解码：少读权重给出的理论加速（$1/$仍读取的权重比例）与实测加速（6 线程，128 token，"
             r"与紧邻的稠密基线配对；内核 v0）。“兑现”为 (实测$-1$)/(理论$-1$)；$\Delta$ 为 quick 综合分变化。}\label{tab:realise}\\",
             r"\toprule",
             r"模型 & 配置 & 少读权重 & 理论 & 实测 & 兑现 & quick $\Delta$ \\",
             r"\midrule\endfirsthead",
             r"\toprule 模型 & 配置 & 少读权重 & 理论 & 实测 & 兑现 & quick $\Delta$ \\ \midrule\endhead"]
    any_row = False
    for model in SHAPES:
        sp = (load(f"speed_{tag(model)}.json") or {}).get("runs", {})
        ev = (load(f"eval_{tag(model)}_quick.json") or {}).get("runs", {})
        if "dense" not in sp:
            continue
        if any_row:
            lines.append(r"\midrule")
        lines.append(f"{LABEL[model]} & 稠密 & -- & -- & {sp['dense']['speed']['tok_s']:.1f} tok/s & -- & -- " + r"\\")
        specs = REALISE_1P7B if model == "bonsai-1.7b" else [k for k in sp if k != "dense"]
        for spec in specs:
            r = sp.get(spec)
            if not r:
                continue
            s_ = r["speed"]
            wf = weight_frac(model, r["plan"], s_.get("decode_density"))
            th = 1 / wf
            re = (s_["speedup"] - 1) / (th - 1) if th > 1.005 else float("nan")
            d, _ = score_delta(ev[spec]["eval"]) if spec in ev else (None, None)
            any_row = True
            lines.append(f"{LABEL[model]} & {tt(spec)} & {100 * (1 - wf):.1f}\\% & {th:.2f}$\\times$ & "
                         f"{s_['speedup']:.2f}$\\times$ & " + ("--" if re != re else f"{100 * re:.0f}\\%")
                         + " & " + ("--" if d is None else pp(d)) + r" \\")
    lines += [r"\bottomrule", r"\end{longtable}}"]
    write(name, "\n".join(lines) + "\n" if any_row else "% no data\n")


def mat_shape(model, mat):
    s = SHAPES[model]
    D, F = s["D"], s["F"]
    return {"qkv": ((s["Hq"] + 2 * s["Hkv"]) * HD, D), "o": (D, s["Hq"] * HD), "gate_up": (2 * F, D),
            "down": (D, F), "lm_head": (VOCAB, D)}[mat]


def peak_gmac(n_cores=4):
    """Int8 MAC peak of the P-cores from the measured single-core SMMLA throughput and clock."""
    m = load("m4_int8_throughput.json")
    if not m:
        return None
    return n_cores * m["instr"]["SMMLA"]["int8_mac_per_cycle"] * m["clock_ghz_est"]


def table_gemm(name):
    """Ternary GEMV/GEMM microbenchmarks (kernel v1): weight bandwidth at n=1, int8 MAC rate at n>1."""
    pk = peak_gmac()
    lines = [r"\begin{center}\small", r"\begin{tabular}{ll" + "r" * 7 + "}", r"\toprule",
             r"模型 & 矩阵 (行$\times$列) & $n{=}1$ GB/s & $n{=}2$ & $n{=}3$ & $n{=}4$ & $n{=}6$ & $n{=}8$ & $n{=}8$ 峰值占比 \\",
             r"\midrule"]
    any_row = False
    for model in SHAPES:
        d = load(f"verify_cost_{tag(model)}_v1.json")
        if not d:
            continue
        if any_row:
            lines.append(r"\midrule")
        for mat, us in d["gemm_us"].items():
            r, c = mat_shape(model, mat)
            gbs = r * c * 34 / 128 / us[str(1)] / 1e3
            rate = lambda n: r * c * n / us[str(n)] / 1e3  # noqa: E731,B023
            any_row = True
            lines.append(f"{LABEL[model]} & {mat.replace('_', '-')} ({r}$\\times${c}) & {gbs:.0f} & "
                         + " & ".join(f"{rate(n):.0f}" for n in (2, 3, 4, 6, 8))
                         + (f" & {100 * rate(8) / pk:.0f}\\%" if pk else " & --") + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    write(name, "\n".join(lines) + "\n" if any_row else "% no data\n")


def table_m4(name):
    """Measured int8 MAC throughput of the M4 NEON pipes (one P-core) and of the SME unit."""
    m = load("m4_int8_throughput.json")
    if not m:
        write(name, "% no data\n")
        return
    lines = [r"\begin{center}\small", r"\begin{tabular}{lL{0.42\linewidth}rr}", r"\toprule",
             r"指令 & 含义 & 每周期条数 & int8 MAC/周期 \\", r"\midrule"]
    what = {"SDOT": "4 路 int8 点积 $\\times$4（有符号）", "USDOT": "同上，无符号$\\times$有符号（掩码码字技巧所用）",
            "SMMLA": "$2{\\times}8$ 与 $8{\\times}2$ 的 int8 矩阵乘累加（v1 的 4 对 tile 所用）",
            "USMMLA": "同上，无符号$\\times$有符号（1/2 对 tile 所用）", "ADD.4S": "int32 向量加（参照）",
            "SMMLA_lat": "单条依赖链的 SMMLA（反映延迟而非吞吐）"}
    for k, o in m["instr"].items():
        lines.append(f"\\code{{{k.replace('_', '-')}}} & {what.get(k, '')} & {o['per_cycle']:.2f} & "
                     f"{o['int8_mac_per_cycle']:.1f}" + r" \\")
    sme = m.get("sme")
    if sme:
        lines.append(r"\midrule")
        lines.append(r"\multicolumn{4}{l}{SME/SME2（流模式，SVL=" + f"{8 * sme['svl_bytes']}" +
                     r" bit；P 簇共享的矩阵单元；1/2/4 线程合计）} \\")
        swhat = {"SMOPA_za32_s8": "int8 外积累加到 4 个 ZA32 瓦片", "SME2_SDOT_vg1x4": "SME2 多向量点积（GEMV 形状）",
                 "SSVE_AND_ADD": "流模式 SVE 整数 add+and（参照：流模式下普通向量指令的速率）"}
        for k, o in sme.items():
            if not isinstance(o, dict):
                continue
            per = " / ".join(f"{o[f'threads_{t}']['per_cycle']:.2f}" for t in (1, 2, 4) if f"threads_{t}" in o)
            mac = " / ".join(f"{o[f'threads_{t}']['int8_mac_per_cycle']:.0f}" for t in (1, 2, 4)
                             if f"threads_{t}" in o) if o["int8_mac_per_instr"] else "--"
            lines.append(f"\\code{{{k.replace('_', '-')}}} & {swhat.get(k, '')} & {per} & {mac}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    write(name, "\n".join(lines) + "\n")


def table_sme(name):
    """Ternary GEMM on the SME unit (bench/sme_ternary_gemm.cpp) against the NEON kernel on the same matrices."""
    d = load("sme_ternary_gemm.json")
    if not d:
        write(name, "% no data\n")
        return
    modes = (("no_readout", "LUTI2 解码 + 外积，不乘逐块尺度（结果不正确，只作上限）"),
             ("full_serial", "每 128 个输入读出瓦片并乘尺度（串行）"),
             ("full", "同上，两组瓦片交替（双缓冲）"))
    lines = [r"\begin{center}\small", r"\begin{tabular}{L{0.42\linewidth}rrrrr}", r"\toprule",
             r"SME 实现 & \multicolumn{3}{c}{GMAC/s（16 token）} & \multicolumn{2}{c}{NEON/SME 耗时比} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-6} & 1 线程 & 2 线程 & 4 线程 & $n{=}16$ & $n{=}8$ \\"]
    for sh in d["shapes"]:
        neon = sh["neon_kernel_v1"]
        n16, n8 = neon["16"]["us"], neon["8"]["us"]
        label = f"{sh['name'].replace('_', '-')}（{sh['M']}$\\times${sh['K']}）"
        lines += [r"\midrule", f"\\multicolumn{{6}}{{l}}{{\\textit{{{label}}}}}" + r" \\"]
        for key, what in modes:
            o = sh["sme"][key]
            best = min(o[f"threads_{t}"]["us"] for t in (1, 2, 4))
            rates = " & ".join(f"{o[f'threads_{t}']['gmac_s_16tok']:.0f}" for t in (1, 2, 4))
            ratio = f"{n16 / best:.2f} & {n8 / best:.2f}" if key != "no_readout" else "-- & --"
            lines.append(f"{what} & {rates} & {ratio}" + r" \\")
        lines.append(f"对照：NEON 内核 v1，6 线程（GMAC/s：$n{{=}}8$ 为 {neon['8']['gmac_s']:.0f}，"
                     f"$n{{=}}16$ 为 {neon['16']['gmac_s']:.0f}） & & & & 1.00 & 1.00" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    write(name, "\n".join(lines) + "\n")


def table_threads(name):
    """Forward time vs thread count (kernel v1), and 8 vs 6 threads."""
    d = load("threads_sweep.json")
    if not d:
        write(name, "% no data\n")
        return
    ns = ["1", "2", "4", "8", "16", "64"]
    lines = [r"\begin{center}\small", r"\begin{tabular}{ll" + "r" * len(ns) + "}", r"\toprule",
             r"模型 & 线程 & " + " & ".join(f"$n{{=}}{n}$" for n in ns) + r" \\", r"\midrule"]
    for i, (model, rows) in enumerate(d["forward_ms"].items()):
        if i:
            lines.append(r"\midrule")
        best = {n: min(r[n] for r in rows.values()) for n in ns}
        for nt, r in rows.items():
            cells = [(r"\textbf{%.1f}" if r[n] == best[n] else "%.1f") % r[n] for n in ns]
            lines.append(f"{LABEL[model] if nt == next(iter(rows)) else ''} & {nt} & " + " & ".join(cells) + r" \\")
        lines.append(r" & \textit{8 对 6} & " + " & ".join(f"${100 * (rows['8'][n] / rows['6'][n] - 1):+.0f}$\\%"
                                                         for n in ns) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    write(name, "\n".join(lines) + "\n")


if __name__ == "__main__":
    m = "bonsai-1.7b"
    table_configs(m, "depth_1p7b.tex", lambda s: s == "dense" or s.startswith(("depth", "greedy")),
                  "1.7B 深度剪枝（quick 套件；$\\Delta$ 为与稠密的配对差值 $\\pm$ 标准误，单位百分点）。", "tab:depth")
    table_configs(m, "ffn_1p7b.tex", lambda s: s == "dense" or s.startswith(("ffn", "combo")),
                  "1.7B FFN 稀疏与组合（“实测保留”为评测中实际计算的神经元比例）。", "tab:ffn", with_density=True)
    table_tasks(m, "tasks_1p7b.tex", ["dense", "depth:attn:4", "greedy:4", "depth:shortgpt:2", "ffn:up:0.5",
                                      "ffn:h:0.5", "ffn:static:0.25", "combo:attn:8+up:0.5"])
    table_scale("scale.tex")
    table_reason("reason.tex")
    table_spec("spec.tex")
    table_realise("realise.tex")
    table_verify("verify.tex")
    table_gemm("gemm.tex")
    table_m4("m4.tex")
    table_sme("sme.tex")
    table_threads("threads.tex")
    table_draft("draft.tex")
    ok, tot = count_lossless()
    print(f"lossless speculative runs: {ok}/{tot}")
    print("tables written to", OUT)
