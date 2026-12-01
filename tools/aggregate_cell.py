"""Aggregate run_h2q_cell.py results (jsonl) into mean +- sd tables per (sweep, task, model).

  python tools/aggregate_cell.py reports/h2q_cell_20261202/results/cell_runs_*.jsonl

Every jsonl file is one sweep (the file stem after `cell_runs` is its label); rows of
different sweeps are never merged because their configurations differ.
"""
import glob
import json
import os
import statistics as st
import sys
from collections import defaultdict


def label(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem[len("cell_runs"):].lstrip("_") or stem


def cfg(r):
    return (
        f"d{r['dim']}/L{r['depth']}/{r['structure']}"
        f"{'/pos' if r.get('pos') else ''}"
        f"{'/r' + str(r['rounds']) if r.get('rounds', 1) != 1 else ''}"
        f"{'/q' + str(r['scan_quats']) if r['model'] != 'H2Q-attn' and r.get('scan_quats', 8) != 8 else ''}"
        f"/lr{r['lr']:g}"
    )


def main(paths):
    rows = defaultdict(list)
    paths = sorted(q for p in paths for q in (glob.glob(p) or [p]))
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    rows[(label(p), r["task"], r["model"])].append(r)
    print("| sweep | task | model | config | n | params | in-dist 3-40 | val 40-256 | test 256-1000 | test per seed |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for (sweep, task, model), rs in sorted(rows.items()):
        def ms(k):
            v = [r[k] for r in rs]
            return f"{st.mean(v):.3f} ± {st.pstdev(v):.3f}" if len(v) > 1 else f"{v[0]:.3f}"
        per = ", ".join(f"{r['test_256_1000']:.2f}" for r in sorted(rs, key=lambda r: r["seed"]))
        print(
            f"| {sweep} | {task} | {model} | {cfg(rs[0])} | {len(rs)} | {rs[0]['params']:,} | "
            f"{ms('indist_3_40')} | {ms('val_40_256')} | {ms('test_256_1000')} | {per} |"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
