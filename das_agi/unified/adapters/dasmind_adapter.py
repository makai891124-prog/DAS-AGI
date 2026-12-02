"""M8 Adapter: DASMind / Research Proposal Assistant (strictly proposal-only, NEVER math judge)."""
from __future__ import annotations

import time
from typing import Any, Dict, List

from ..contracts import EvidenceLevel, ModuleResult, RunContext, TaskSpec, TaskValidationError
from ..registry import DASModule


class DASMindProposalAdapter(DASModule):
    """Structures research questions into testable hypotheses and TaskSpec candidates.

    Strictly obeys Strategic Master Plan §2.2 Layer 1 & §9 Risk 2:
      - Language / cognitive models propose hypotheses and organize workflows only.
      - Output is tagged EvidenceLevel.L0 (conjecture) and NEVER certifies mathematical truth.
      - Operates 100% offline deterministically by default (optional LLM providers remain opt-in).
    """

    name = "dasmind_assistant"
    version = "0.1.0"
    default_evidence_level = EvidenceLevel.L0

    def capabilities(self) -> Dict[str, Any]:
        return {
            "task_types": ["research_proposal"],
            "representations": ["structured_hypothesis_plan", "dasmind_provider_interface"],
            "backends": ["python_numpy"],
            "never_math_judge": True,
            "limitations": [
                "Produces L0 conjectures and experiment plans only; requires Execution + EvaluationEngine + Lean verification for L1-L4.",
                "Local ternary DASMind C++ kernel requires Apple Silicon / ARM64 I8MM; this adapter provides a platform-independent offline planner.",
            ],
        }

    def validate_input(self, task: TaskSpec) -> None:
        if task.task_type != "research_proposal":
            raise TaskValidationError(f"DASMindProposalAdapter does not support task_type={task.task_type!r}")
        if not task.input_schema.get("question"):
            raise TaskValidationError("input_schema.question must be a non-empty string")

    def execute(self, task: TaskSpec, context: RunContext) -> ModuleResult:
        t0 = time.perf_counter()
        question = str(task.input_schema["question"])
        candidates = list(task.input_schema.get("candidate_representations", ["xor_commutative", "clifford_quaternion"]))

        hypotheses: List[Dict[str, Any]] = []
        for idx, rep in enumerate(candidates, start=1):
            hypotheses.append(
                {
                    "hypothesis_id": f"H{idx}",
                    "representation": rep,
                    "statement": f"Representation '{rep}' is sufficient to solve: {question}",
                    "falsification_condition": "Rejected if held-out or exhaustive accuracy fails TaskSpec.success_criteria.",
                    "initial_credibility": EvidenceLevel.L0.value,
                }
            )

        return ModuleResult(
            status="ok",
            module=self.name,
            module_version=self.version,
            backend=context.backend,
            output={
                "question": question,
                "hypotheses": hypotheses,
                "math_judge_disclaimer": "Proposal only (L0). Mathematical validity must be decided by Execution + Evaluator / Lean 4.",
            },
            metrics={
                "hypotheses_count": len(hypotheses),
                "is_proposal_only": 1,
            },
            elapsed_seconds=round(time.perf_counter() - t0, 4),
        )

    def evidence_level_for(self, task: TaskSpec, result: ModuleResult) -> EvidenceLevel:
        # Always L0 — an LLM or assistant proposal is NEVER elevated above conjecture on its own.
        return EvidenceLevel.L0
