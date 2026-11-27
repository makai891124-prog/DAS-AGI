"""Hard-circuit accuracy on every split (native batch backend), to separate under- from over-fitting.

    python experiments/split_accuracy.py models/dna_f2.btec:dna runs/dna_g.btec:dna models/jet_a.btec:jet
    # -> results/split_accuracy.json
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    out = {}
    for arg in sys.argv[1:]:
        model, prefix = arg.rsplit(":", 1)
        rec = {}
        for split in ("train", "val", "test"):
            run = subprocess.run([str(ROOT / "build" / "btec_run"), str(ROOT / model),
                                  str(ROOT / "data" / "slabs" / f"{prefix}_{split}.bits"), "--backend", "batch",
                                  "--latency-calls", "1"], capture_output=True, text=True, check=True)
            lines = [json.loads(x) for x in run.stdout.splitlines()]
            res = next(d for d in lines if d.get("backend") == "batch")
            rows = next(d["rows"] for d in lines if "rows" in d and "model" in d)
            rec[split] = {"accuracy": res["correct"] / rows, "correct": res["correct"], "rows": rows}
        out[model] = rec
        print(model, {s: round(v["accuracy"] * 100, 2) for s, v in rec.items()})
    (ROOT / "results" / "split_accuracy.json").write_text(json.dumps(out, indent=1))
