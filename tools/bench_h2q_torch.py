"""Clean torch/GPU measurements of the H2Q model (run while nothing else uses the GPU).

  python tools/bench_h2q_torch.py mixers   # throughput of the token mixers (attention / quaternion scan / both / Householder scan)
  python tools/bench_h2q_torch.py scale    # how large a model one 16 GB GPU can train: structured layers vs plain dense layers

Each measurement is one `run_h2q_train.py` process (fp16 autocast, fused AdamW, batch 24 x 128 bytes unless stated);
a process that fails (out of memory) is recorded as such.  ms/step is the mean over the steps after the first quarter
(at most 20) of the run: 200 steps for `mixers`; 40 steps (20 for dim >= 4608, 12 for depth >= 192) for `scale`, so
the `scale` timings are good to roughly +-5-10 %, the memory numbers are exact.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "reports", "h2q_cell_20261202", "results")
BASE = ["--linear", "dense", "--fused-opt", "--layout", "heads", "--eval-batches", "2"]


def train(extra, steps, tag):
    out = os.path.join(RESULTS, "_tmp_bench.json")
    if os.path.exists(out):
        os.remove(out)
    cmd = [sys.executable, os.path.join(ROOT, "run_h2q_train.py"), *BASE, "--steps", str(steps), "--tag", tag, "--out", out, *extra]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       env={**os.environ, "PYTHONPATH": ROOT, "PYTHONUTF8": "1"})
    if p.returncode != 0 or not os.path.exists(out):
        err = (p.stderr or "").strip().splitlines()
        return {"tag": tag, "failed": True, "error": err[-1][:200] if err else "?"}
    r = json.load(open(out))
    os.remove(out)
    r.pop("args", None)
    return r


def mixers():
    grid = {
        "attn_heads": [],
        "qscan_cuda": ["--mixer", "qscan", "--scan-backend", "cuda"],
        "both_cuda": ["--mixer", "both", "--scan-backend", "cuda"],
        "qscan_torch": ["--mixer", "qscan", "--scan-backend", "torch"],
        "both_torch": ["--mixer", "both", "--scan-backend", "torch"],
        "hscan_torch": ["--mixer", "hscan", "--no-pos"],
    }
    rows = []
    for name, extra in grid.items():
        for seq, batch in ((128, 24), (1024, 8)):
            r = train([*extra, "--seq", str(seq), "--batch", str(batch)], 200, f"{name}_T{seq}")
            r.update(mixer=name, seq=seq, batch=batch)
            rows.append(r)
            print(name, seq, r.get("tokens_per_s"), r.get("peak_vram_gb"), r.get("error", ""), flush=True)
    return rows


def scale():
    rows = []
    for dim in (768, 1536, 3072, 4608, 6144):
        for structure in ("hamilton", "dense"):
            r = train(["--dim", str(dim), "--structure", structure], 40 if dim <= 3072 else 20, f"{structure}_dim{dim}_L12")
            r.update(structure=structure, dim=dim, depth=12)
            rows.append(r)
            print(structure, "dim", dim, r.get("params"), r.get("peak_vram_gb"), r.get("ms_per_step"), r.get("error", ""), flush=True)
    for depth in (24, 48, 96, 192, 384):
        for ckpt in (False, True):
            r = train(["--depth", str(depth), *(["--checkpoint"] if ckpt else [])], 40 if depth <= 96 else 12, f"hamilton_dim768_L{depth}")
            r.update(structure="hamilton", dim=768, depth=depth, checkpoint=ckpt)
            rows.append(r)
            print("hamilton depth", depth, "ckpt", ckpt, r.get("params"), r.get("peak_vram_gb"), r.get("ms_per_step"), r.get("error", ""), flush=True)
    return rows


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "mixers"
    rows = {"mixers": mixers, "scale": scale}[what]()
    with open(os.path.join(RESULTS, f"torch_{what}.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
