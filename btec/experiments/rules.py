"""Decompile a .btec model into DNF/CNF rules (ranked on val, confirmed on test) via the MCP tool's code path.

    python experiments/rules.py dna  runs/dna_f2.btec        # -> results/rules_dna.json
    python experiments/rules.py jets runs/jet_a.btec         # -> results/rules_jets.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mcp_server import decompile_symbolic_rules  # noqa: E402

if __name__ == "__main__":
    task, model = sys.argv[1], sys.argv[2]
    top_k = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    prefix = "dna" if task == "dna" else "jet"
    slabs = ROOT / "data" / "slabs"
    res = decompile_symbolic_rules(str(ROOT / model), top_k=top_k, val_shm_slot=str(slabs / f"{prefix}_val.bits"),
                                   test_shm_slot=str(slabs / f"{prefix}_test.bits"))
    res["model"] = str(Path(model))
    (ROOT / "results" / f"rules_{task}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({"n_high_confidence": res["n_high_confidence"], "rules": [
        {"class": r["class"], "readable": r.get("readable", r["dnf"])[:160], "test": r.get("test")}
        for r in res["rules"]]}, indent=1, ensure_ascii=False))
