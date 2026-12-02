"""Layer 4: Representation Router — selects modules by task traits as falsifiable hypotheses."""
from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional

from .contracts import TaskSpec
from .registry import ModuleRegistry
from .store import EvidenceStore


@dataclasses.dataclass
class RoutingDecision:
    primary_module: str
    candidate_modules: List[str]
    rationale: str
    falsifiable_hypothesis: str
    prior_counterexamples: List[Dict[str, Any]] = dataclasses.field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


# Strategic Master Plan §2.2 Layer 4 default representation mapping
DEFAULT_ROUTING_TABLE: Dict[str, Dict[str, Any]] = {
    "spectral_boolean": {
        "modules": ["spectral_engine"],
        "hypothesis": "If the target Boolean function is low-order sparse under Walsh-Fourier characters, OMP/MDL recovers it from far fewer samples than 1-NN or linear baselines; falsified on dense spectra.",
    },
    "order_tracking": {
        "modules": ["hyperworld_engine", "spectral_engine"],
        "hypothesis": "Non-Abelian state representations (Clifford/Quaternion/Householder) preserve operation order on non-commutative words where commutative XOR representations lose information.",
    },
    "group_word": {
        "modules": ["hyperworld_engine"],
        "hypothesis": "A faithful non-Abelian group representation (2I/{+-1} for A5; two-layer sign+2I or O(4) Householder reflections for S5) tracks word products across arbitrary lengths; falsified if the representation group cannot cover the target group.",
    },
    "bitstream_circuit": {
        "modules": ["btec_engine"],
        "hypothesis": "Hard-collapsed bit-stream logic circuits offer float-free execution and inspectable rules, potentially trading accuracy against FP32 neural baselines.",
    },
    "formal_verification": {
        "modules": ["lean_verifier"],
        "hypothesis": "Algebraic identities and finite-state tracking invariants stated in hyperworld_lean compile with zero sorry and standard axioms only.",
    },
    "research_proposal": {
        "modules": ["dasmind_assistant"],
        "hypothesis": "Language/cognitive proposal layer organizes hypotheses and TaskSpecs but never certifies mathematical correctness.",
    },
}


class RepresentationRouter:
    """Routes TaskSpec to candidate modules and adapts based on historical counterexamples."""

    def __init__(self, registry: ModuleRegistry, evidence_store: Optional[EvidenceStore] = None) -> None:
        self.registry = registry
        self.evidence_store = evidence_store

    def route(self, task: TaskSpec) -> RoutingDecision:
        if task.preferred_module:
            if not self.registry.has(task.preferred_module):
                raise KeyError(f"Preferred module '{task.preferred_module}' is not registered")
            return RoutingDecision(
                primary_module=task.preferred_module,
                candidate_modules=[task.preferred_module],
                rationale=f"Explicit user/task override preferred_module={task.preferred_module!r}",
                falsifiable_hypothesis="User-specified module hypothesis subject to independent evaluation.",
            )

        entry = DEFAULT_ROUTING_TABLE.get(task.task_type)
        candidates: List[str] = []
        hypothesis = "Default capability-matched routing hypothesis."
        if entry:
            candidates = [m for m in entry["modules"] if self.registry.has(m)]
            hypothesis = entry["hypothesis"]

        # Supplement with any additional capability-matching registered modules
        for mod in self.registry.matching_task_type(task.task_type):
            if mod.name not in candidates:
                candidates.append(mod.name)

        if not candidates:
            raise ValueError(f"No registered module can handle task_type={task.task_type!r}")

        # Inspect historical counterexamples: if a candidate was repeatedly falsified on this exact
        # dataset_hash, deprioritize it and document why!
        prior_ce: List[Dict[str, Any]] = []
        rationale_parts = [f"Matched task_type={task.task_type!r} -> candidates={candidates}"]
        if self.evidence_store is not None:
            dhash = task.dataset_hash()
            falsified_modules = set()
            for rec in self.evidence_store.query(dataset_hash=dhash):
                if rec.get("verification_status") in ("falsified", "failed") and rec.get("counterexample"):
                    falsified_modules.add(rec["module"])
                    prior_ce.append(
                        {
                            "run_id": rec["run_id"],
                            "module": rec["module"],
                            "counterexample": rec["counterexample"],
                        }
                    )
            if falsified_modules and len(candidates) > 1:
                reordered = [m for m in candidates if m not in falsified_modules] + [
                    m for m in candidates if m in falsified_modules
                ]
                if reordered != candidates:
                    rationale_parts.append(
                        f"Re-ordered candidates due to prior counterexamples on {sorted(falsified_modules)}"
                    )
                    candidates = reordered

        return RoutingDecision(
            primary_module=candidates[0],
            candidate_modules=candidates,
            rationale="; ".join(rationale_parts),
            falsifiable_hypothesis=hypothesis,
            prior_counterexamples=prior_ce,
        )
