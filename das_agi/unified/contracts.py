"""Core schemas and contracts for the DAS-AGI seven-layer unified research system.

Implements Layer 2 (TaskSpec) and Layer 7 (EvidenceRecord, EvidenceLevel L0-L5,
Controlled Knowledge Proposals) strictly following INTEGRATION_CONTRACT.md.
"""
from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class TaskValidationError(ValueError):
    """Raised when a TaskSpec lacks computable acceptance criteria or valid parameters."""


class BudgetExceededError(RuntimeError):
    """Raised when module execution exceeds the declared TaskSpec resource budget."""


class ModuleExecutionError(RuntimeError):
    """Raised when a registered DASModule fails during execution."""


class EvidenceLevel(str, enum.Enum):
    """Internal DAS credibility levels (Strategic Master Plan §5.1)."""

    L0 = "L0"  # Conjecture only (not eligible for verified knowledge promotion)
    L1 = "L1"  # Experimental support (reproducible held-out run, not proved)
    L2 = "L2"  # Literature support (external citation; never substitutes for proof)
    L3 = "L3"  # Rigorous proof or exact finite enumeration (scoped to exact domain)
    L4 = "L4"  # Machine-checked formal verification (Lean 4 kernel, 0 sorry)
    L5 = "L5"  # Independent reproduction and external peer review


VALID_TASK_TYPES = frozenset(
    {
        "spectral_boolean",
        "order_tracking",
        "group_word",
        "bitstream_circuit",
        "formal_verification",
        "research_proposal",
    }
)


def canonical_hash(payload: Any) -> str:
    """Return a deterministic SHA-256 hex digest (first 16 hex chars) for any JSON-serializable object."""
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def current_git_commit(repo_root: Optional[Path] = None) -> str:
    """Capture current git commit hash (+ '-dirty' if working tree has uncommitted changes)."""
    root = str(repo_root or Path(__file__).resolve().parents[2])
    try:
        sha = subprocess.check_output(
            ["git", "-c", "safe.directory=*", "-C", root, "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-c", "safe.directory=*", "-C", root, "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return "unknown"


def capture_environment() -> Dict[str, Any]:
    """Capture minimal, privacy-safe runtime environment metadata (no secrets or user paths)."""
    env: Dict[str, Any] = {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
    }
    try:
        import numpy as np

        env["numpy"] = np.__version__
    except Exception:
        env["numpy"] = None
    try:
        import torch

        env["torch"] = torch.__version__
        env["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        env["torch"] = None
        env["cuda_available"] = False
    return env


def ensure_finite_metrics(metrics: Dict[str, Any]) -> None:
    """Fail loudly if any reported numeric metric is NaN or Inf."""
    for key, value in metrics.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ModuleExecutionError(f"Non-finite metric detected: {key}={value!r}")


@dataclasses.dataclass
class TaskSpec:
    """Layer 2 unified task specification with mandatory computable success criteria."""

    task_id: str
    objective: str
    task_type: str
    input_schema: Dict[str, Any]
    constraints: Dict[str, Any] = dataclasses.field(default_factory=dict)
    success_criteria: Dict[str, Any] = dataclasses.field(default_factory=dict)
    budget: Dict[str, Any] = dataclasses.field(
        default_factory=lambda: {"max_seconds": 60.0, "max_memory_mb": 4096.0, "max_steps": 10000}
    )
    train_split: str = "train"
    validation_split: str = "val"
    test_split: str = "test"
    random_seed: int = 42
    preferred_module: Optional[str] = None
    preferred_backend: Optional[str] = None

    def validate(self) -> None:
        if not self.task_id or not isinstance(self.task_id, str):
            raise TaskValidationError("task_id must be a non-empty string")
        if not self.objective or not isinstance(self.objective, str):
            raise TaskValidationError("objective must be a non-empty string")
        if self.task_type not in VALID_TASK_TYPES:
            raise TaskValidationError(
                f"Unsupported task_type={self.task_type!r}; expected one of {sorted(VALID_TASK_TYPES)}"
            )
        if not isinstance(self.input_schema, dict) or not self.input_schema:
            raise TaskValidationError("input_schema must be a non-empty dict")
        if not isinstance(self.success_criteria, dict) or not self.success_criteria:
            raise TaskValidationError(
                "success_criteria must be a non-empty dict with computable acceptance predicates"
            )
        max_sec = float(self.budget.get("max_seconds", 0.0))
        if max_sec <= 0.0:
            raise TaskValidationError("budget.max_seconds must be > 0")
        if not self.test_split:
            raise TaskValidationError("test_split must be explicitly declared (use 'none_exact' for exact algebra)")

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def config_hash(self) -> str:
        return canonical_hash(self.to_dict())

    def dataset_hash(self) -> str:
        return canonical_hash(
            {
                "task_type": self.task_type,
                "input_schema": self.input_schema,
                "train_split": self.train_split,
                "validation_split": self.validation_split,
                "test_split": self.test_split,
            }
        )


@dataclasses.dataclass
class RunContext:
    """Execution context handed to a DASModule, including budget tracking and artifact directory."""

    run_id: str
    started_at: float
    budget: Dict[str, Any]
    backend: str
    artifact_dir: Path
    repo_root: Path
    random_seed: int = 42

    def elapsed_seconds(self) -> float:
        return time.perf_counter() - self.started_at

    def check_budget(self) -> None:
        limit = float(self.budget.get("max_seconds", 60.0))
        elapsed = self.elapsed_seconds()
        if elapsed > limit:
            raise BudgetExceededError(f"Execution exceeded budget max_seconds={limit:.2f}s (elapsed={elapsed:.2f}s)")


@dataclasses.dataclass
class ModuleResult:
    """Standardized output schema returned by every registered DASModule."""

    status: str  # "ok" | "error" | "budget_exceeded"
    module: str
    module_version: str
    backend: str
    output: Dict[str, Any] = dataclasses.field(default_factory=dict)
    metrics: Dict[str, Any] = dataclasses.field(default_factory=dict)
    artifacts: List[str] = dataclasses.field(default_factory=list)
    error: Optional[str] = None
    elapsed_seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class EvidenceRecord:
    """Layer 7 immutable evidence ledger entry (Strategic Master Plan §2.2 & §5.3)."""

    run_id: str
    timestamp_utc: str
    task_id: str
    module: str
    module_version: str
    backend: str
    git_commit: str
    config_hash: str
    dataset_hash: str
    random_seed: int
    environment: Dict[str, Any]
    result: Dict[str, Any]
    metrics: Dict[str, Any]
    verification_status: str  # "passed" | "failed" | "falsified" | "formal_verified" | "error"
    evidence_level: str  # EvidenceLevel value: L0..L5
    routing_rationale: str = ""
    counterexample: Optional[Dict[str, Any]] = None
    artifacts: List[str] = dataclasses.field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @staticmethod
    def new_run_id(prefix: str = "run") -> str:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return f"{prefix}_{ts}_{uuid.uuid4().hex[:8]}"


@dataclasses.dataclass
class KnowledgeProposal:
    """Controlled knowledge update entry requiring evidence links and explicit human approval."""

    entry_id: str
    created_utc: str
    claim: str
    scope: str
    evidence_level: str
    evidence_run_ids: List[str]
    status: str = "PENDING_APPROVAL"  # "PENDING_APPROVAL" | "APPROVED" | "REJECTED" | "FALSIFIED"
    reviewer: Optional[str] = None
    reviewed_utc: Optional[str] = None
    review_note: Optional[str] = None
    limitations: List[str] = dataclasses.field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def evaluate_criteria(metrics: Dict[str, Any], criteria: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate computable success_criteria predicates against module metrics.

    Supported predicate keys:
      - min_<metric>: metric >= threshold
      - max_<metric>: metric <= threshold
      - eq_<metric>:  metric == threshold
      - require_exact_zero_bad: metrics.get("bad_states", 1) == 0
      - require_zero_sorry: metrics.get("sorry_count", 1) == 0
      - require_build_ok: bool(metrics.get("build_ok")) is True
    """
    checks: Dict[str, Dict[str, Any]] = {}
    all_passed = True
    for rule, expected in criteria.items():
        if rule.startswith("min_"):
            mkey = rule[4:]
            actual = metrics.get(mkey)
            ok = actual is not None and float(actual) >= float(expected)
        elif rule.startswith("max_"):
            mkey = rule[4:]
            actual = metrics.get(mkey)
            ok = actual is not None and float(actual) <= float(expected)
        elif rule.startswith("eq_"):
            mkey = rule[3:]
            actual = metrics.get(mkey)
            ok = actual == expected
        elif rule == "require_exact_zero_bad":
            actual = metrics.get("bad_states")
            ok = (actual == 0) if expected else True
        elif rule == "require_zero_sorry":
            actual = metrics.get("sorry_count")
            ok = (actual == 0) if expected else True
        elif rule == "require_build_ok":
            actual = metrics.get("build_ok")
            ok = (bool(actual) is True) if expected else True
        else:
            actual = metrics.get(rule)
            ok = actual == expected
        checks[rule] = {"expected": expected, "actual": actual, "passed": bool(ok)}
        if not ok:
            all_passed = False
    return {"passed": all_passed, "checks": checks}
