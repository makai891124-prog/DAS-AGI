"""Repeat the single-sample latency measurement to show run-to-run spread.

    python experiments/latency_repeats.py runs/jet_a.btec:data/slabs/jet_test.bits runs/dna_f2.btec:data/slabs/dna_test.bits

Each repeat is a separate build/btec_run process (backend ``single``, 2M timed calls). ``stream_rows``
walks the test rows; ``hot_same_row`` re-runs one row. Writes results/latency_repeats.json.
"""
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "build" / "btec_run"


def once(model, slab, calls):
    out = subprocess.run([str(RUN), str(ROOT / model), str(ROOT / slab), "--backend", "single", "--min-rows", "200000",
                          "--latency-calls", str(calls)], capture_output=True, text=True, check=True).stdout
    rows = [json.loads(line) for line in out.splitlines() if line.strip()]
    return {r["latency"]: r["ps_per_call"] / 1000.0 for r in rows if "latency" in r}


if __name__ == "__main__":
    repeats, calls = 7, 2_000_000
    res = {"repeats": repeats, "calls": calls, "load_before": os.getloadavg(), "models": {}}
    for pair in sys.argv[1:]:
        model, slab = pair.split(":")
        runs = []
        for _ in range(repeats):
            runs.append(once(model, slab, calls))
            time.sleep(2)
        rec = {"slab": slab, "runs_ns": runs}
        for key in ("stream_rows", "hot_same_row"):
            v = [r[key] for r in runs]
            rec[key] = {"median": statistics.median(v), "min": min(v), "max": max(v),
                        "under_2us": sum(x < 2000 for x in v)}
        res["models"][model] = rec
        print(model, json.dumps({k: rec[k] for k in ("stream_rows", "hot_same_row")}), flush=True)
    res["load_after"] = os.getloadavg()
    (ROOT / "results" / "latency_repeats.json").write_text(json.dumps(res, indent=1))
