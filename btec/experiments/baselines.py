"""FP32 reference baselines for the BTEC benchmarks (training-time only; PyTorch MPS/CPU).

    python experiments/baselines.py dna                       # -> results/dna_baselines.json
    python experiments/baselines.py jets --fc 2000,2000,2000,2000  # -> results/jet_baselines.json

DNA: GBCNN (the Genomic Benchmarks reference CNN on one-hot bases), ConvMirror (same conv fields,
pooling and hidden widths as the DiffLogic model, on the same 2 bit planes) and an MLP on the raw
512 cell bits.  Jets: the hls4ml 16-64-32-32-5 MLP on standardised float features, and an MLP with
the DiffLogic hidden widths on the same 256 thermometer bits the logic circuit sees.
Selection uses the validation split; test is evaluated once.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from packer import datasets  # noqa: E402
from synth import baselines as B  # noqa: E402
from synth.train import device  # noqa: E402


def macro_f1(y, p, k):
    out = []
    for c in range(k):
        tp = ((p == c) & (y == c)).sum()
        fp = ((p == c) & (y != c)).sum()
        fn = ((p != c) & (y == c)).sum()
        out.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(out))


def run(name, make, feats, splits, k, *, epochs, batch, lr, dev):
    (xtr, ytr), (xva, yva), (xte, yte) = ((feats(c), y) for c, y in splits)
    t0 = time.time()
    model, hist = B.fit(make(), xtr, ytr, xva, yva, epochs=epochs, batch=batch, lr=lr, dev=dev, log=lambda r: None)
    p = B.predict(model, xte, dev)
    n = sum(x.numel() for x in model.parameters())
    rec = {"val_best": max(r["val_acc"] for r in hist), "test_acc": float((p == np.asarray(yte)).mean()),
           "test_macro_f1": macro_f1(np.asarray(yte), p, k), "params": n, "fp32_bytes": 4 * n,
           "epochs": epochs, "batch": batch, "lr": lr, "seconds": round(time.time() - t0, 1)}
    torch.save(model.state_dict(), ROOT / "runs" / f"base_{name}.pt")
    print(json.dumps({name: rec}), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["dna", "jets"])
    ap.add_argument("--fc", default="2000,2000,2000,2000", help="jets DiffLogic hidden widths to mirror")
    ap.add_argument("--epochs", type=int, default=0)
    args = ap.parse_args()
    dev = device()
    (ROOT / "runs").mkdir(exist_ok=True)
    out = ROOT / "results" / f"{'dna' if args.task == 'dna' else 'jet'}_baselines.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    if args.task == "dna":
        enc = [datasets.encode("dna2b512", s) for s in ("train", "val", "test")]
        splits = [(e[0], e[1]) for e in enc]
        ep = args.epochs or 30
        specs = [
            ("gbcnn_onehot", lambda: B.GBCNN(), B.dna_onehot),
            ("convmirror_dna_b", lambda: B.ConvMirror(2, 32, 8, 16, 8, [2048, 1024], 2), B.bit_planes),
            ("convmirror_dna_a", lambda: B.ConvMirror(2, 24, 8, 16, 16, [1024, 1024], 2), B.bit_planes),
            ("mlp_bits", lambda: B.MLP(512, [1024, 512], 2), lambda c: B.bits_flat(c, 512)),
        ]
        for name, make, feats in specs:
            torch.manual_seed(0)
            res[name] = run(name, make, feats, splits, 2, epochs=ep, batch=256, lr=1e-3, dev=dev)
    else:
        ep = args.epochs or 20
        raw = [datasets.jet_split(s) for s in ("train", "val", "test")]
        mean, std = raw[0][0].mean(0), raw[0][0].std(0) + 1e-12
        f32 = lambda x: torch.as_tensor(np.asarray(x, np.float32))  # noqa: E731
        torch.manual_seed(0)
        res["hls4ml_mlp_float"] = run("hls4ml_mlp_float", lambda: B.MLP(16, [64, 32, 32], 5, (mean, std)), f32,
                                      [(x, y) for x, y in raw], 5, epochs=ep, batch=1024, lr=1e-3, dev=dev)
        enc = [datasets.encode("jet16x16t256", s) for s in ("train", "val", "test")]
        fc = [int(w) for w in args.fc.split(",")]
        name = "mlp_therm_" + "x".join(map(str, fc))
        torch.manual_seed(0)
        res[name] = run(name, lambda: B.MLP(256, fc, 5), lambda c: B.bits_flat(c, 256),
                        [(e[0], e[1]) for e in enc], 5, epochs=ep, batch=1024, lr=1e-3, dev=dev)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
