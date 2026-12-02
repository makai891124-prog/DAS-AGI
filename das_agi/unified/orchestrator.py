"""Layer 3: Unified Orchestrator — coordinates TaskSpec -> Router -> DASModule -> Evaluation -> EvidenceStore."""
from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .backends import BackendRegistry
from .contracts import (
    BudgetExceededError,
    EvidenceLevel,
    EvidenceRecord,
    ModuleExecutionError,
    ModuleResult,
    RunContext,
    TaskSpec,
    TaskValidationError,
    capture_environment,
    current_git_commit,
    ensure_finite_metrics,
)
from .registry import ModuleRegistry
from .router import RepresentationRouter, RoutingDecision
from .store import ControlledKnowledgeBase, EvidenceStore


class UnifiedOrchestrator:
    """Central coordinator of the seven-layer DAS-AGI research architecture.

    Guarantees:
      1. Every TaskSpec is validated before dispatch (no uncheckable free-text tasks).
      2. Routing decisions record explicit falsifiable hypotheses.
      3. Budget and runtime failures are caught loudly and logged as failed EvidenceRecords
         (never disguised as normal results).
      4. Every run emits an immutable EvidenceRecord with git commit, hashes, seed, metrics,
         verification status, and credibility level (L0-L5).
    """

    def __init__(
        self,
        registry: ModuleRegistry,
        evidence_store: EvidenceStore,
        knowledge_base: Optional[ControlledKnowledgeBase] = None,
        backends: Optional[BackendRegistry] = None,
        repo_root: Optional[Path] = None,
        artifact_root: Optional[Path] = None,
    ) -> None:
        self.repo_root = Path(repo_root or Path(__file__).resolve().parents[2])
        self.registry = registry
        self.evidence_store = evidence_store
        self.knowledge_base = knowledge_base or ControlledKnowledgeBase(
            evidence_store.path.with_name("knowledge_base.json"), evidence_store
        )
        self.backends = backends or BackendRegistry(self.repo_root)
        self.router = RepresentationRouter(self.registry, self.evidence_store)
        self.artifact_root = Path(artifact_root or (evidence_store.path.parent / "artifacts"))
        self.artifact_root.mkdir(parents=True, exist_ok=True)
        self._git_commit = current_git_commit(self.repo_root)
        self._env = capture_environment()

    def run_task(self, task: TaskSpec, *, module_override: Optional[str] = None) -> Tuple[EvidenceRecord, ModuleResult, Dict[str, Any]]:
        """Validate, route, execute, evaluate, and persist a single TaskSpec."""
        run_id = EvidenceRecord.new_run_id(prefix=task.task_id[:24] if task.task_id else "run")
        ts_utc = datetime.now(timezone.utc).isoformat()
        t0 = time.perf_counter()

        # 1. Task validation (fail loud + record evidence)
        try:
            task.validate()
        except TaskValidationError as e:
            err_res = ModuleResult(
                status="error",
                module=module_override or (task.preferred_module or "unrouted"),
                module_version="0.0.0",
                backend="none",
                error=f"TaskValidationError: {e}",
                elapsed_seconds=round(time.perf_counter() - t0, 4),
            )
            rec = self._persist_record(
                run_id=run_id,
                ts_utc=ts_utc,
                task=task,
                result=err_res,
                eval_out={"passed": False, "reason": str(e)},
                verification_status="error",
                evidence_level=EvidenceLevel.L0,
                routing_rationale="Task failed schema validation before routing",
                counterexample={"type": "invalid_task", "detail": str(e)},
            )
            return rec, err_res, {"passed": False, "reason": str(e)}

        # 2. Routing
        if module_override:
            decision = RoutingDecision(
                primary_module=module_override,
                candidate_modules=[module_override],
                rationale=f"Explicit orchestrator override module={module_override!r}",
                falsifiable_hypothesis="Comparative/explicit execution under unified orchestrator.",
            )
        else:
            decision = self.router.route(task)

        module = self.registry.get(decision.primary_module)
        caps = module.capabilities()
        backend = self.backends.select(caps.get("backends", ["python_numpy"]), preferred=task.preferred_backend)

        run_art_dir = self.artifact_root / run_id
        context = RunContext(
            run_id=run_id,
            started_at=t0,
            budget=dict(task.budget),
            backend=backend,
            artifact_dir=run_art_dir,
            repo_root=self.repo_root,
            random_seed=task.random_seed,
        )

        # 3. Module input validation & execution (fail loud on exceptions / budget / NaN)
        try:
            module.validate_input(task)
            context.check_budget()
            result = module.execute(task, context)
            context.check_budget()
            if result.status == "ok":
                ensure_finite_metrics(result.metrics)
        except BudgetExceededError as e:
            result = ModuleResult(
                status="budget_exceeded",
                module=module.name,
                module_version=module.version,
                backend=backend,
                error=str(e),
                elapsed_seconds=round(time.perf_counter() - t0, 4),
            )
        except Exception as e:
            result = ModuleResult(
                status="error",
                module=module.name,
                module_version=module.version,
                backend=backend,
                error=f"{type(e).__name__}: {e}",
                elapsed_seconds=round(time.perf_counter() - t0, 4),
            )

        if result.elapsed_seconds == 0.0:
            result.elapsed_seconds = round(time.perf_counter() - t0, 4)

        # 4. Independent evaluation against TaskSpec.success_criteria
        eval_out = module.evaluate(result, task)
        ev_level = module.evidence_level_for(task, result)

        counterexample: Optional[Dict[str, Any]] = None
        if result.status != "ok":
            verification_status = "error"
            ev_level = EvidenceLevel.L0
            counterexample = {"type": result.status, "error": result.error}
        elif eval_out.get("passed"):
            verification_status = "formal_verified" if ev_level == EvidenceLevel.L4 else "passed"
        else:
            verification_status = "falsified"
            failed_checks = {k: v for k, v in eval_out.get("checks", {}).items() if not v.get("passed")}
            counterexample = {
                "type": "criteria_not_met",
                "hypothesis": decision.falsifiable_hypothesis,
                "failed_checks": failed_checks,
                "metrics": result.metrics,
            }

        rec = self._persist_record(
            run_id=run_id,
            ts_utc=ts_utc,
            task=task,
            result=result,
            eval_out=eval_out,
            verification_status=verification_status,
            evidence_level=ev_level,
            routing_rationale=decision.rationale,
            counterexample=counterexample,
        )
        return rec, result, eval_out

    def run_comparative(self, task: TaskSpec, modules: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Run multiple candidate modules on the exact same TaskSpec (equal task, split, and budget)."""
        if modules is None:
            decision = self.router.route(task)
            modules = decision.candidate_modules
        outcomes = []
        for mod_name in modules:
            rec, res, ev = self.run_task(task, module_override=mod_name)
            outcomes.append({"module": mod_name, "record": rec.to_dict(), "result": res.to_dict(), "evaluation": ev})
        return outcomes

    def _persist_record(
        self,
        *,
        run_id: str,
        ts_utc: str,
        task: TaskSpec,
        result: ModuleResult,
        eval_out: Dict[str, Any],
        verification_status: str,
        evidence_level: EvidenceLevel,
        routing_rationale: str,
        counterexample: Optional[Dict[str, Any]],
    ) -> EvidenceRecord:
        rec = EvidenceRecord(
            run_id=run_id,
            timestamp_utc=ts_utc,
            task_id=task.task_id,
            module=result.module,
            module_version=result.module_version,
            backend=result.backend,
            git_commit=self._git_commit,
            config_hash=task.config_hash(),
            dataset_hash=task.dataset_hash(),
            random_seed=task.random_seed,
            environment=self._env,
            result=result.output,
            metrics={**result.metrics, "_criteria_passed": bool(eval_out.get("passed"))},
            verification_status=verification_status,
            evidence_level=evidence_level.value,
            routing_rationale=routing_rationale,
            counterexample=counterexample,
            artifacts=list(result.artifacts),
            error=result.error,
        )
        self.evidence_store.append(rec)
        return rec
