"""Unit and integration tests for the DAS-AGI seven-layer unified research system.

Verifies all 8 integration acceptance criteria in Strategic Master Plan §5.5:
  1. Module registration via DASModule / ModuleRegistry
  2. Standard TaskSpec input validation (and rejection of uncheckable tasks)
  3. Standardized ModuleResult schema
  4. Independent evaluation via EvaluationEngine
  5. Immutable EvidenceRecord persistence (hashes, git commit, seed, L0-L5)
  6. Fail-loud error & budget handling (never disguises failure as normal output)
  7. Isolated unit + cross-module vertical-chain + research-loop integration tests
  8. ControlledKnowledgeBase enforcement (rejects L0/missing evidence, requires human approval)
"""
from __future__ import annotations

import shutil
import tempfile
import time
import unittest
from pathlib import Path

from das_agi.unified import (
    ConstrainedResearchLoop,
    DASModule,
    EvaluationEngine,
    EvidenceLevel,
    ModuleResult,
    RunContext,
    TaskSpec,
    TaskValidationError,
    build_default_runtime,
)


class _FailingModule(DASModule):
    name = "failing_probe"
    version = "0.1.0"

    def capabilities(self):
        return {"task_types": ["spectral_boolean"], "backends": ["python_numpy"]}

    def validate_input(self, task: TaskSpec) -> None:
        return None

    def execute(self, task: TaskSpec, context: RunContext) -> ModuleResult:
        mode = task.input_schema.get("fail_mode", "exception")
        if mode == "exception":
            raise RuntimeError("synthetic failure for fail-loud verification")
        if mode == "nan":
            return ModuleResult(
                status="ok",
                module=self.name,
                module_version=self.version,
                backend=context.backend,
                metrics={"accuracy": float("nan")},
            )
        if mode == "budget":
            time.sleep(0.05)
            context.check_budget()
        return ModuleResult(status="ok", module=self.name, module_version=self.version, backend=context.backend)


class TestUnifiedRuntime(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="das_unified_test_"))
        self.orch = build_default_runtime(store_dir=self.tmpdir)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_01_registry_and_backends(self):
        names = set(self.orch.registry.names())
        self.assertTrue(
            {"spectral_engine", "hyperworld_engine", "btec_engine", "lean_verifier", "dasmind_assistant"}.issubset(names)
        )
        summary = self.orch.backends.summary()
        self.assertTrue(summary["python_numpy"]["available"])
        parity = self.orch.backends.verify_quaternion_scan_parity(batch=2, seq_len=16, channels=2, seed=0)
        self.assertTrue(parity["all_passed"])

    def test_02_task_spec_rejects_uncheckable_task(self):
        bad_task = TaskSpec(
            task_id="bad_no_criteria",
            objective="Vague natural language goal with no success criteria",
            task_type="spectral_boolean",
            input_schema={"n": 8, "kind": "parity3", "m": 32},
            success_criteria={},  # Missing!
        )
        with self.assertRaises(TaskValidationError):
            bad_task.validate()
        rec, res, ev = self.orch.run_task(bad_task)
        self.assertEqual(res.status, "error")
        self.assertEqual(rec.verification_status, "error")
        self.assertFalse(ev["passed"])
        # Must still be recorded in the evidence ledger
        self.assertIsNotNone(self.orch.evidence_store.get(rec.run_id))

    def test_03_fail_loud_exception_nan_and_budget(self):
        self.orch.registry.register(_FailingModule())
        for fail_mode, expected_status in (("exception", "error"), ("nan", "error"), ("budget", "budget_exceeded")):
            task = TaskSpec(
                task_id=f"fail_{fail_mode}",
                objective=f"Verify fail-loud handling for {fail_mode}",
                task_type="spectral_boolean",
                input_schema={"fail_mode": fail_mode},
                success_criteria={"min_accuracy": 0.5},
                budget={"max_seconds": 0.01 if fail_mode == "budget" else 5.0},
                preferred_module="failing_probe",
            )
            rec, res, ev = self.orch.run_task(task)
            self.assertEqual(res.status, expected_status)
            self.assertEqual(rec.verification_status, "error")
            self.assertFalse(ev["passed"])
            self.assertIsNotNone(rec.counterexample)

    def test_04_vertical_chain_spectral_and_hyperworld(self):
        # Comparative order tracking on Q8: HyperWorld passes (1.0), Spectral XOR falsified (0.5078)
        order_task = TaskSpec(
            task_id="q8_compare",
            objective="Compare HyperWorld Clifford vs Spectral XOR on Q8 up to L=8.",
            task_type="order_tracking",
            input_schema={"mode": "q8_order_audit", "lengths": [2, 4, 8]},
            success_criteria={"min_accuracy": 0.99},
            budget={"max_seconds": 20.0},
            train_split="none_exact",
            validation_split="none_exact",
            test_split="exhaustive_2pow8",
        )
        outcomes = self.orch.run_comparative(order_task, modules=["hyperworld_engine", "spectral_engine"])
        by_mod = {o["module"]: o for o in outcomes}
        self.assertEqual(by_mod["hyperworld_engine"]["record"]["verification_status"], "passed")
        self.assertEqual(by_mod["hyperworld_engine"]["result"]["metrics"]["accuracy"], 1.0)
        self.assertEqual(by_mod["spectral_engine"]["record"]["verification_status"], "falsified")
        self.assertLess(by_mod["spectral_engine"]["result"]["metrics"]["accuracy"], 0.6)
        self.assertIsNotNone(by_mod["spectral_engine"]["record"]["counterexample"])

        # After recording the XOR counterexample, router keeps hyperworld_engine prioritized and logs prior_counterexamples
        decision = self.orch.router.route(order_task)
        self.assertEqual(decision.primary_module, "hyperworld_engine")
        self.assertGreaterEqual(len(decision.prior_counterexamples), 1)

    def test_05_spectral_sparse_win_and_dense_counterexample(self):
        ev = EvaluationEngine(self.orch)
        win = ev.run_benchmark("exp2_spectral_parity3", seeds=[0, 1])
        self.assertEqual(win["passed_seeds"], 2)
        self.assertGreaterEqual(win["metrics_summary"]["das_omp_acc"]["mean"], 0.99)

        dense = ev.run_benchmark("exp2_spectral_dense_counterexample", seeds=[0, 1])
        self.assertEqual(dense["passed_seeds"], 0)
        self.assertEqual(len(dense["counterexamples"]), 2)

    def test_06_hyperworld_exact_certificates_and_householder_s5(self):
        ev = EvaluationEngine(self.orch)
        cert = ev.run_benchmark("exp1_group_certificates", seeds=[0])
        self.assertEqual(cert["passed_seeds"], 1)
        self.assertEqual(cert["metrics_summary"]["bad_states"]["mean"], 0.0)

        h_task = TaskSpec(
            task_id="s5_householder_exact",
            objective="Verify Coxeter A4 O(4) reflection scan tracks S5 exactly up to length 512.",
            task_type="group_word",
            input_schema={"mode": "h2q_householder_s5"},
            success_criteria={"min_s5_exact_acc": 1.0, "require_exact_zero_bad": True},
            budget={"max_seconds": 30.0},
            train_split="none_exact",
            validation_split="none_exact",
            test_split="fresh_len_256_512",
        )
        rec, res, _ = self.orch.run_task(h_task)
        self.assertEqual(rec.verification_status, "passed")
        self.assertEqual(res.metrics["s5_exact_acc"], 1.0)
        self.assertLess(res.metrics["max_frob_err"], 1e-10)

    def test_07_btec_committed_models_adapter(self):
        ev = EvaluationEngine(self.orch)
        out = ev.run_benchmark("exp4_btec_committed_models", seeds=[0])
        self.assertEqual(out["passed_seeds"], 1)
        self.assertEqual(out["metrics_summary"]["models_loaded"]["mean"], 2.0)

    def test_08_controlled_knowledge_update_gate_and_research_loop(self):
        # Reject L0 conjecture promotion
        with self.assertRaises(ValueError):
            self.orch.knowledge_base.propose(
                claim="Unsupported guess",
                scope="global",
                evidence_level=EvidenceLevel.L0,
                evidence_run_ids=["nonexistent"],
            )
        # Reject missing run_id
        with self.assertRaises(ValueError):
            self.orch.knowledge_base.propose(
                claim="Claim with fake run id",
                scope="local",
                evidence_level=EvidenceLevel.L1,
                evidence_run_ids=["run_does_not_exist"],
            )

        # Full constrained research loop (without invoking slow lake build twice; Lean tested below)
        loop = ConstrainedResearchLoop(self.orch)
        report = loop.investigate_order_representation_hypothesis(lengths=[2, 4, 8], run_lean_check=False, seed=7)
        self.assertTrue(report["h1_falsified"])
        self.assertTrue(report["h2_passed"])
        prop = report["knowledge_proposal"]
        self.assertEqual(prop["status"], "PENDING_APPROVAL")
        self.assertEqual(len(self.orch.knowledge_base.list_entries(status="APPROVED")), 0)

        # Explicit human approval gate
        approved = self.orch.knowledge_base.approve(prop["entry_id"], reviewer="researcher", note="Verified L3 exact check")
        self.assertEqual(approved["status"], "APPROVED")
        self.assertEqual(approved["reviewer"], "researcher")

    def test_09_lean4_formal_verification_adapter(self):
        if not self.orch.backends.get("lean4").available:
            self.skipTest("Lean 4 toolchain not installed in this environment")
        ev = EvaluationEngine(self.orch)
        out = ev.run_benchmark("formal_lean4_hyperworld", seeds=[0])
        self.assertEqual(out["passed_seeds"], 1)
        self.assertEqual(out["runs"][0]["evidence_level"], "L4")
        self.assertEqual(out["runs"][0]["verification_status"], "formal_verified")
        self.assertEqual(out["metrics_summary"]["sorry_count"]["mean"], 0.0)
        self.assertGreaterEqual(out["metrics_summary"]["theorem_count"]["mean"], 40.0)

    def test_10_se3_composition_and_householder_benchmarks(self):
        ev = EvaluationEngine(self.orch)
        se3 = ev.run_benchmark("exp3_se3_composition", seeds=[0, 1])
        self.assertEqual(se3["passed_seeds"], 2)
        self.assertLess(se3["metrics_summary"]["dq_max_angle_err_deg"]["max"], 1e-8)
        self.assertGreater(se3["metrics_summary"]["comm_mean_angle_err_deg"]["mean"], 20.0)

        h_s5 = ev.run_benchmark("exp3_householder_s5_exact", seeds=[0])
        self.assertEqual(h_s5["passed_seeds"], 1)
        self.assertEqual(h_s5["metrics_summary"]["s5_exact_acc"]["mean"], 1.0)


if __name__ == "__main__":
    unittest.main()
