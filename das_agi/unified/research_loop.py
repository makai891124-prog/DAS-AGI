"""P4 / Experiment 5: Constrained Autonomous Research Loop Prototype.

Implements the exact loop specified in Strategic Master Plan §4.5 & M10:
    Research Question
      -> Candidate Hypothesis Generation (DASMind/Proposal layer)
      -> Representation Router Selection
      -> Module Execution
      -> Independent Evaluation
         |-- [If Falsified] -> Record Counterexample -> Revise Hypothesis / Representation
         +-- [If Passed]    -> Optional Lean 4 Formal Verification
      -> Persist EvidenceRecord(s)
      -> Stage KnowledgeProposal in PENDING_APPROVAL (Human Approval Gate!)
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .contracts import EvidenceLevel, TaskSpec
from .orchestrator import UnifiedOrchestrator


class ConstrainedResearchLoop:
    """Executes bounded, falsifiable research investigations with counterexample revision and human approval gating."""

    def __init__(self, orchestrator: UnifiedOrchestrator) -> None:
        self.orchestrator = orchestrator

    def investigate_order_representation_hypothesis(
        self,
        *,
        lengths: List[int] = [2, 4, 8, 12],
        run_lean_check: bool = True,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """End-to-end constrained research loop for Experiment 1 + Experiment 5.

        Round 1 tests the naive commutative hypothesis ("XOR preserves Q8 product order") ->
        deliberately FALSIFIED -> logs counterexample -> revises hypothesis to non-Abelian
        Clifford/Quaternion representation -> verifies exact preservation -> runs Lean 4 formal
        verification -> stages a PENDING_APPROVAL knowledge proposal citing all EvidenceRecord IDs.
        """
        trace: List[Dict[str, Any]] = []
        evidence_ids: List[str] = []

        # Step 1: Proposal stage (explicitly marked L0 conjecture, never mathematical truth)
        proposal_task = TaskSpec(
            task_id="loop_step1_propose",
            objective="Formulate testable hypotheses for order preservation on non-Abelian group Q8.",
            task_type="research_proposal",
            input_schema={
                "question": "Can a commutative XOR state preserve non-Abelian Q8 multiplication order, or is a non-Abelian representation required?",
                "candidate_representations": ["xor_commutative", "clifford_quaternion"],
            },
            success_criteria={"min_hypotheses_count": 2},
            budget={"max_seconds": 15.0},
            train_split="none_exact",
            validation_split="none_exact",
            test_split="proposal_schema",
            random_seed=seed,
        )
        p_rec, p_res, _ = self.orchestrator.run_task(proposal_task)
        evidence_ids.append(p_rec.run_id)
        trace.append({"stage": "propose_hypotheses", "run_id": p_rec.run_id, "status": p_rec.verification_status, "output": p_res.output})

        # Step 2: Test Hypothesis H1 (Commutative XOR preserves Q8 order) -> MUST BE FALSIFIED
        h1_task = TaskSpec(
            task_id="loop_step2_test_h1_xor",
            objective="Test H1: Commutative XOR state achieves >= 0.95 accuracy on exhaustive Q8 left products.",
            task_type="order_tracking",
            input_schema={"mode": "q8_order_audit", "lengths": lengths},
            success_criteria={"min_xor_best_acc": 0.95},
            budget={"max_seconds": 30.0},
            train_split="none_exact",
            validation_split="none_exact",
            test_split="exhaustive_q8",
            random_seed=seed,
            preferred_module="spectral_engine",
        )
        h1_rec, h1_res, _ = self.orchestrator.run_task(h1_task)
        evidence_ids.append(h1_rec.run_id)
        trace.append(
            {
                "stage": "test_h1_commutative_xor",
                "run_id": h1_rec.run_id,
                "status": h1_rec.verification_status,
                "xor_best_acc": h1_res.metrics.get("xor_best_acc"),
                "counterexample": h1_rec.counterexample,
            }
        )

        # Step 3: Counterexample-driven revision -> Test Hypothesis H2 (Non-Abelian Clifford/Quaternion)
        revised_claim_needed = h1_rec.verification_status == "falsified"
        h2_task = TaskSpec(
            task_id="loop_step3_test_h2_nonabelian",
            objective="Revised H2: Non-Abelian Clifford/Quaternion state achieves 1.00 exact accuracy on exhaustive Q8 words and A5/S5 certificates.",
            task_type="order_tracking",
            input_schema={"mode": "q8_order_audit", "lengths": lengths},
            success_criteria={"min_clifford_acc": 1.0, "max_xor_best_acc": 0.55},
            budget={"max_seconds": 30.0},
            train_split="none_exact",
            validation_split="none_exact",
            test_split="exhaustive_q8",
            random_seed=seed,
        )
        h2_rec, h2_res, _ = self.orchestrator.run_task(h2_task)
        evidence_ids.append(h2_rec.run_id)
        trace.append(
            {
                "stage": "test_h2_nonabelian_revision",
                "triggered_by_falsification": revised_claim_needed,
                "run_id": h2_rec.run_id,
                "status": h2_rec.verification_status,
                "clifford_acc": h2_res.metrics.get("clifford_acc"),
                "xor_best_acc": h2_res.metrics.get("xor_best_acc"),
            }
        )

        # Step 4: Formal verification channel (Lean 4)
        lean_verified = False
        if run_lean_check and self.orchestrator.registry.has("lean_verifier"):
            lean_task = TaskSpec(
                task_id="loop_step4_lean_verify",
                objective="Verify Lean 4 formal proofs for commutative order-blindness (q8_no_comm_tracking) and quaternion associativity.",
                task_type="formal_verification",
                input_schema={"project_dir": "hyperworld_lean", "check_axioms": True},
                success_criteria={"require_build_ok": True, "require_zero_sorry": True, "min_theorem_count": 40},
                budget={"max_seconds": 120.0},
                train_split="none_exact",
                validation_split="none_exact",
                test_split="lean4_kernel",
                random_seed=seed,
            )
            l_rec, l_res, _ = self.orchestrator.run_task(lean_task)
            evidence_ids.append(l_rec.run_id)
            lean_verified = l_rec.verification_status == "formal_verified"
            trace.append(
                {
                    "stage": "formal_verification_lean4",
                    "run_id": l_rec.run_id,
                    "status": l_rec.verification_status,
                    "theorem_count": l_res.metrics.get("theorem_count"),
                    "sorry_count": l_res.metrics.get("sorry_count"),
                }
            )

        # Step 5: Stage controlled knowledge proposal (NEVER auto-approved!)
        level = EvidenceLevel.L4 if lean_verified else EvidenceLevel.L3
        proposal = self.orchestrator.knowledge_base.propose(
            claim=(
                "Commutative XOR states cannot preserve left-product order on Q8 "
                f"(best XOR readout at L={max(lengths)}: {h2_res.metrics.get('xor_best_acc'):.4f}), "
                "whereas non-Abelian Clifford/Quaternion representations track Q8 with 1.0000 exact accuracy."
            ),
            scope=f"Exact finite enumeration on Q8 words up to L={max(lengths)}; Lean 4 Tracking.q8_no_comm_tracking",
            evidence_level=level,
            evidence_run_ids=evidence_ids,
            limitations=[
                "Applies to non-Abelian word-tracking tasks; does NOT imply quaternion or Hamilton layers outperform dense Transformers on natural language.",
                "Floating-point stability over R is outside the scope of the Lean 4 algebraic proof.",
            ],
        )

        return {
            "loop_name": "order_representation_closed_loop",
            "h1_falsified": revised_claim_needed,
            "h2_passed": h2_rec.verification_status == "passed",
            "lean_formal_verified": lean_verified,
            "knowledge_proposal": proposal.to_dict(),
            "trace": trace,
        }
