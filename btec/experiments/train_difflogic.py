"""Train DiffLogic configs, hard-collapse to .btec and score them with the exact reference evaluator.

    python experiments/train_difflogic.py dna2b512 '[{"name":"dna_b","epochs":100,"cfg":{...}}]'

Writes runs/NAME.btec, runs/NAME.pt and results/difflogic_NAME.json (validation-selected epoch;
test numbers are computed once, after selection).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from packer import datasets  # noqa: E402
from synth import btecfmt  # noqa: E402
from synth.train import train  # noqa: E402

BITS = {"dna2b512": 512, "jet16x16t256": 256}


def macro_f1(y, p, k):
    return float(np.mean([2 * ((p == c) & (y == c)).sum() / max(1, 2 * ((p == c) & (y == c)).sum()
                          + ((p == c) & (y != c)).sum() + ((p != c) & (y == c)).sum()) for c in range(k)]))


def main(schema, specs):
    tr, va, te = (datasets.encode(schema, s) for s in ("train", "val", "test"))
    for spec in specs:
        name, cfg, epochs = spec["name"], spec["cfg"], int(spec["epochs"])
        log_path = ROOT / "results" / f"difflogic_{name}.log"
        log_path.parent.mkdir(exist_ok=True)
        t0 = time.time()
        with open(log_path, "w") as log:
            model, hist = train(cfg, tr[0], tr[1], va[0], va[1], epochs=epochs, batch=int(spec.get("batch", 256)),
                                lr=float(spec.get("lr", 0.01)), seed=int(spec.get("seed", 0)),
                                log=lambda m: (log.write(m + "\n"), log.flush()))
        prog = model.to_program(schema, BITS[schema])
        size = prog.save(ROOT / "runs" / f"{name}.btec")
        torch.save({"cfg": cfg, "state": model.state_dict(), "history": hist, "spec": spec},
                   ROOT / "runs" / f"{name}.pt")
        best = max(hist, key=lambda r: r["val_hard_acc"])
        pv, pt = btecfmt.predict(prog, va[0]), btecfmt.predict(prog, te[0])
        rec = {"name": name, "schema": schema, "spec": spec, "best_epoch": best["epoch"],
               "val_acc": float((pv == va[1]).mean()), "test_acc": float((pt == te[1]).mean()),
               "test_macro_f1": macro_f1(te[1], pt, te[2]), "btec_bytes": size, "frames": prog.n_frames,
               "vec_frames": len(prog.vec), "pool_frames": len(prog.pool), "scal_frames": len(prog.scal),
               "gates": model.gate_histogram(), "train_seconds": round(time.time() - t0, 1),
               "history": hist}
        (ROOT / "results" / f"difflogic_{name}.json").write_text(json.dumps(rec, indent=1))
        print(json.dumps({k: v for k, v in rec.items() if k not in ("history", "spec")}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], json.loads(sys.argv[2]))
