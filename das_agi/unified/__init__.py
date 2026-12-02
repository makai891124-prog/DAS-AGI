"""DAS-AGI Seven-Layer Unified Research Runtime (`das_agi.unified`)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .adapters import (
    BTECEngineAdapter,
    DASMindProposalAdapter,
    HyperWorldEngineAdapter,
    LeanVerificationAdapter,
    SpectralEngineAdapter,
)
from .backends import BackendRegistry
from .contracts import (
    BudgetExceededError,
    EvidenceLevel,
    EvidenceRecord,
    KnowledgeProposal,
    ModuleExecutionError,
    ModuleResult,
    RunContext,
    TaskSpec,
    TaskValidationError,
)
from .evaluator import BaselineRegistry, BenchmarkEntry, BenchmarkRegistry, EvaluationEngine, build_default_benchmarks
from .orchestrator import UnifiedOrchestrator
from .registry import DASModule, ModuleRegistry
from .research_loop import ConstrainedResearchLoop
from .router import RepresentationRouter, RoutingDecision
from .store import ControlledKnowledgeBase, EvidenceStore


def build_default_runtime(
    store_dir: Optional[Path] = None,
    repo_root: Optional[Path] = None,
) -> UnifiedOrchestrator:
    """Instantiate the complete 7-layer DAS-AGI runtime with all five subsystem adapters registered."""
    root = Path(repo_root or Path(__file__).resolve().parents[2])
    sdir = Path(store_dir or (root / "das_agi_logs" / "unified_store"))
    sdir.mkdir(parents=True, exist_ok=True)

    registry = ModuleRegistry()
    registry.register(SpectralEngineAdapter())
    registry.register(HyperWorldEngineAdapter())
    registry.register(BTECEngineAdapter())
    registry.register(LeanVerificationAdapter())
    registry.register(DASMindProposalAdapter())

    evidence_store = EvidenceStore(sdir / "evidence_ledger.jsonl")
    kb = ControlledKnowledgeBase(sdir / "knowledge_base.json", evidence_store)
    backends = BackendRegistry(root)
    return UnifiedOrchestrator(
        registry=registry,
        evidence_store=evidence_store,
        knowledge_base=kb,
        backends=backends,
        repo_root=root,
        artifact_root=sdir / "artifacts",
    )


__all__ = [
    "build_default_runtime",
    "DASModule",
    "ModuleRegistry",
    "TaskSpec",
    "RunContext",
    "ModuleResult",
    "EvidenceRecord",
    "EvidenceLevel",
    "KnowledgeProposal",
    "TaskValidationError",
    "BudgetExceededError",
    "ModuleExecutionError",
    "BackendRegistry",
    "RepresentationRouter",
    "RoutingDecision",
    "EvidenceStore",
    "ControlledKnowledgeBase",
    "UnifiedOrchestrator",
    "BenchmarkEntry",
    "BenchmarkRegistry",
    "BaselineRegistry",
    "EvaluationEngine",
    "build_default_benchmarks",
    "ConstrainedResearchLoop",
]
