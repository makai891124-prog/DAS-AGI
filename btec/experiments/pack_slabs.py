"""Write the packed .bits slabs used by build/btec_run and experiments/bench.py.

    python experiments/pack_slabs.py dna jets          # -> data/slabs/{dna,jet}_{train,val,test}.bits

Datasets are downloaded on first use and checked against pinned SHA-256 digests (src/packer/datasets.py).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from packer import datasets  # noqa: E402

TASKS = {"dna": ("human_nontata_promoters", "dna2b512"), "jets": ("hls4ml_lhc_jets_hlf", "jet16x16t256")}

if __name__ == "__main__":
    tasks = sys.argv[1:] or list(TASKS)
    out_dir = ROOT / "data" / "slabs"
    out_dir.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        dataset, schema = TASKS[task]
        for split in ("train", "val", "test"):
            path = out_dir / f"{task.rstrip('s')}_{split}.bits"
            info = datasets.pack(dataset, schema, split=split, path=path)
            print(json.dumps({"file": str(path.relative_to(ROOT)), "rows": info["rows"],
                              "payload_sha256": info["payload_sha256"]}))
