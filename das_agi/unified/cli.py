"""Layer 1: Unified Interface CLI for the DAS-AGI seven-layer research system."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import ConstrainedResearchLoop, EvaluationEngine, TaskSpec, build_default_runtime


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="das_agi.unified", description="DAS-AGI Seven-Layer Unified Research Runtime CLI")
    ap.add_argument("--store-dir", default="", help="Evidence and knowledge store directory (default: das_agi_logs/unified_store)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("inventory", help="List registered DASModule adapters and detected execution backends")

    p_vc = sub.add_parser("vertical-chain", help="Run First Vertical Integration Chain (Spectral + HyperWorld comparative order & spectral suite)")
    p_vc.add_argument("--seeds", type=int, default=3)
    p_vc.add_argument("--out", default="")

    p_bm = sub.add_parser("benchmark", help="Run registered benchmarks through EvaluationEngine")
    p_bm.add_argument("--ids", nargs="*", default=None, help="Benchmark IDs (default: all)")
    p_bm.add_argument("--seeds", type=int, default=3)
    p_bm.add_argument("--out", default="")

    sub.add_parser("verify-backends", help="Verify semantic equivalence across available quaternion-scan backends")
    sub.add_parser("verify-lean", help="Run Lean 4 formal verification channel (lake build + Axiom audit)")

    p_loop = sub.add_parser("research-loop", help="Run P4 constrained autonomous research loop (with counterexample revision & pending approval gate)")
    p_loop.add_argument("--no-lean", action="store_true")
    p_loop.add_argument("--out", default="")

    p_kb = sub.add_parser("knowledge-list", help="Inspect controlled knowledge base proposals and approved entries")
    p_kb.add_argument("--status", default=None)

    p_app = sub.add_parser("knowledge-approve", help="Explicitly approve a PENDING_APPROVAL knowledge entry as a human reviewer")
    p_app.add_argument("entry_id")
    p_app.add_argument("--reviewer", required=True)
    p_app.add_argument("--note", default="")

    args = ap.parse_args(argv)
    sdir = Path(args.store_dir) if args.store_dir else None
    orch = build_default_runtime(store_dir=sdir)

    if args.cmd == "inventory":
        payload = {
            "modules": orch.registry.list_modules(),
            "backends": orch.backends.summary(),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "verify-backends":
        parity = orch.backends.verify_quaternion_scan_parity()
        print(json.dumps(parity, ensure_ascii=False, indent=2))
        return 0 if parity.get("all_passed") else 1

    if args.cmd == "verify-lean":
        task = TaskSpec(
            task_id="cli_lean_verify",
            objective="Verify hyperworld_lean Lean 4 proofs build cleanly with zero sorry and standard axioms only.",
            task_type="formal_verification",
            input_schema={"project_dir": "hyperworld_lean", "check_axioms": True},
            success_criteria={"require_build_ok": True, "require_zero_sorry": True, "min_theorem_count": 40},
            budget={"max_seconds": 120.0},
            train_split="none_exact",
            validation_split="none_exact",
            test_split="lean4_kernel",
        )
        rec, res, ev = orch.run_task(task)
        print(json.dumps({"record": rec.to_dict(), "evaluation": ev}, ensure_ascii=False, indent=2))
        return 0 if rec.verification_status == "formal_verified" else 1

    if args.cmd == "vertical-chain":
        # Head-to-head comparative order tracking (HyperWorld vs Spectral XOR) + Spectral sparse vs dense
        order_task = TaskSpec(
            task_id="vertical_chain_q8_compare",
            objective="Head-to-head comparison of HyperWorld Clifford vs Spectral XOR on exhaustive Q8 words up to L=12.",
            task_type="order_tracking",
            input_schema={"mode": "q8_order_audit", "lengths": [2, 4, 8, 12]},
            success_criteria={"min_accuracy": 0.99},
            budget={"max_seconds": 30.0},
            train_split="none_exact",
            validation_split="none_exact",
            test_split="exhaustive_2pow12",
            random_seed=0,
        )
        comparative = orch.run_comparative(order_task, modules=["hyperworld_engine", "spectral_engine"])
        ev_engine = EvaluationEngine(orch)
        suite = ev_engine.run_suite(
            benchmark_ids=["exp1_q8_order_audit", "exp1_group_certificates", "exp2_spectral_parity3", "exp2_spectral_dense_counterexample"],
            seeds=list(range(args.seeds)),
        )
        payload = {"comparative_order_tracking": comparative, "evaluation_suite": suite}
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(suite["markdown_summary"])
        return 0

    if args.cmd == "benchmark":
        ev_engine = EvaluationEngine(orch)
        suite = ev_engine.run_suite(benchmark_ids=args.ids, seeds=list(range(args.seeds)))
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(suite, ensure_ascii=False, indent=2), encoding="utf-8")
        print(suite["markdown_summary"])
        return 0

    if args.cmd == "research-loop":
        loop = ConstrainedResearchLoop(orch)
        out = loop.investigate_order_representation_hypothesis(run_lean_check=not args.no_lean)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if (out["h1_falsified"] and out["h2_passed"]) else 1

    if args.cmd == "knowledge-list":
        print(json.dumps(orch.knowledge_base.list_entries(status=args.status), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "knowledge-approve":
        updated = orch.knowledge_base.approve(args.entry_id, reviewer=args.reviewer, note=args.note)
        print(json.dumps(updated, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
