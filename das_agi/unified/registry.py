"""Layer 3: DASModule registration interface and ModuleRegistry."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from .contracts import EvidenceLevel, ModuleResult, RunContext, TaskSpec, evaluate_criteria


class DASModule(ABC):
    """Unified registration contract for every DAS-AGI research subsystem.

    Existing modules connect through thin Adapters implementing this interface
    without rewriting internal numerical or symbolic implementations.
    """

    name: str = "unnamed"
    version: str = "0.1.0"
    default_evidence_level: EvidenceLevel = EvidenceLevel.L1

    @abstractmethod
    def capabilities(self) -> Dict[str, Any]:
        """Return declared task types, representations, supported backends, and explicit limitations."""

    @abstractmethod
    def validate_input(self, task: TaskSpec) -> None:
        """Validate task parameters against this module's preconditions; raise TaskValidationError on mismatch."""

    @abstractmethod
    def execute(self, task: TaskSpec, context: RunContext) -> ModuleResult:
        """Execute task under context budget and return a standardized ModuleResult."""

    def evaluate(self, result: ModuleResult, task: TaskSpec) -> Dict[str, Any]:
        """Default criteria check against task.success_criteria; adapters may enrich with baselines."""
        if result.status != "ok":
            return {"passed": False, "checks": {}, "reason": result.error or result.status}
        return evaluate_criteria(result.metrics, task.success_criteria)

    def evidence_level_for(self, task: TaskSpec, result: ModuleResult) -> EvidenceLevel:
        """Allow adapters to return L3/L4 for exact enumeration or Lean-checked runs."""
        return self.default_evidence_level


class ModuleRegistry:
    """Registry storing all active DASModule adapters."""

    def __init__(self) -> None:
        self._modules: Dict[str, DASModule] = {}

    def register(self, module: DASModule, overwrite: bool = False) -> None:
        if not overwrite and module.name in self._modules:
            raise ValueError(f"Module '{module.name}' is already registered")
        self._modules[module.name] = module

    def get(self, name: str) -> DASModule:
        if name not in self._modules:
            raise KeyError(f"Unknown module '{name}'. Registered: {sorted(self._modules)}")
        return self._modules[name]

    def has(self, name: str) -> bool:
        return name in self._modules

    def list_modules(self) -> List[Dict[str, Any]]:
        return [
            {"name": m.name, "version": m.version, "capabilities": m.capabilities()}
            for m in self._modules.values()
        ]

    def matching_task_type(self, task_type: str) -> List[DASModule]:
        out: List[DASModule] = []
        for m in self._modules.values():
            caps = m.capabilities()
            if task_type in caps.get("task_types", []):
                out.append(m)
        return out

    def names(self) -> List[str]:
        return sorted(self._modules.keys())
