"""Byte-LM ablation grid on WikiText-2 (torch, GPU), 3 seeds per configuration.

  python tools/run_h2q_ablation.py run        # runs missing (config, seed) pairs, resumable
  python tools/run_h2q_ablation.py table      # mean +- sd of the validation BPB per configuration

Every run is `run_h2q_train.py` with 2000 steps, batch 24, sequence 128, fp16, fused AdamW, 40 validation batches
(8 x 128 bytes each).  BPB is the pure cross-entropy (the orthogonality term is not part of it).
"""
import glob
import json
import os
import statistics as st
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "h2q_cell_20261202", "results", "ablation")
STEPS = 2000
SEEDS = (0, 1, 2)
FAST = ["--linear", "dense", "--fused-opt", "--steps", str(STEPS)]

# name -> extra arguments.  The shipped model is `orig_layout`; every other row changes one thing relative to `heads_layout`
# unless the note says otherwise.
GRID = {
    "orig_layout": ["--layout", "orig"],
    "heads_layout": ["--layout", "heads"],
    "heads_free": ["--layout", "heads", "--structure", "free"],
    "heads_rank4": ["--layout", "heads", "--rank", "4"],
    "heads_rank16": ["--layout", "heads", "--rank", "16"],
    "heads_gate_none": ["--layout", "heads", "--gate", "none"],
    "heads_gate_component": ["--layout", "heads", "--gate", "component"],
    "heads_per_layer_bank": ["--layout", "heads", "--no-shared-bank"],
    # dense linear layers: the same architecture without the structure (11 M params) and a parameter-matched one (1.07 M)
    "dense_dim768": ["--layout", "heads", "--structure", "dense"],
    "dense_dim224_matched": ["--layout", "heads", "--structure", "dense", "--dim", "224", "--factor", "4", "--heads", "4"],
    # the quaternion scan as token mixer
    "heads_both": ["--layout", "heads", "--mixer", "both", "--scan-backend", "cuda"],
    "heads_qscan": ["--layout", "heads", "--mixer", "qscan", "--scan-backend", "cuda"],
    "heads_both_nopos": ["--layout", "heads", "--mixer", "both", "--scan-backend", "cuda", "--no-pos"],
    # the Householder-product scan as token mixer (position-free: the scan carries order)
    "heads_hscan_nopos": ["--layout", "heads", "--mixer", "hscan", "--no-pos"],
    "heads_hscan_nogate_nopos": ["--layout", "heads", "--mixer", "hscan", "--house-gate", "none", "--no-pos"],
}


def run():
    os.makedirs(OUT, exist_ok=True)
    for name, extra in GRID.items():
        for seed in SEEDS:
            out = os.path.join(OUT, f"{name}_s{seed}.json")
            if os.path.exists(out):
                continue
            cmd = [sys.executable, os.path.join(ROOT, "run_h2q_train.py"), *FAST, *extra, "--seed", str(seed), "--tag", name, "--out", out]
            print(">>", name, seed, flush=True)
            subprocess.run(cmd, cwd=ROOT, check=False, env={**os.environ, "PYTHONPATH": ROOT, "PYTHONUTF8": "1"})
    print("ALLDONE", flush=True)


def table():
    print("| config | params | val BPB (mean ± sd) | per seed | ms/step | peak VRAM GB |")
    print("|---|---|---|---|---|---|")
    for name in GRID:
        rs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT, f"{name}_s*.json")))]
        if not rs:
            continue
        b = [r["val_bpb"] for r in rs]
        sd = f" ± {st.pstdev(b):.3f}" if len(b) > 1 else ""
        print(
            f"| {name} | {rs[0]['params']:,} | {st.mean(b):.3f}{sd} | {', '.join(f'{v:.3f}' for v in b)} | "
            f"{st.mean(r['ms_per_step'] for r in rs):.1f} | {max(r['peak_vram_gb'] for r in rs):.2f} |"
        )


if __name__ == "__main__":
    {"run": run, "table": table}[sys.argv[1] if len(sys.argv) > 1 else "table"]()
