# DAS-AGI Cross-Module Integration Contract (`INTEGRATION_CONTRACT.md`)

**Version:** 0.1
**Implementation:** `das_agi/unified/contracts.py`, `registry.py`, `orchestrator.py`, `evaluator.py`, `store.py`
**Acceptance Standard:** Strategic Master Plan §2.2, §5.1–5.5, P1–P2.

---

## 1. Core Data Schemas

### 1.1 `TaskSpec` (Layer 2 — Task & Goal Manager)

Every task dispatched through the unified runtime MUST specify a machine-checkable `objective`, explicit `success_criteria`, data split definitions, and resource `budget`. Free-form natural language descriptions without computable acceptance criteria are rejected by `TaskSpec.validate()`.

```python
TaskSpec = {
    "task_id": str,               # Unique task identifier (e.g., "exp1_q8_order_L12")
    "objective": str,             # Clear scientific/computational objective
    "task_type": str,             # "spectral_boolean" | "order_tracking" | "group_word" |
                                  # "bitstream_circuit" | "formal_verification" | "research_proposal"
    "input_schema": dict,         # Typed input parameters (e.g., {"group": "Q8", "lengths": [2,4,8,12]})
    "constraints": dict,          # Operational constraints (e.g., {"offline_only": True, "no_unsafe_exec": True})
    "success_criteria": dict,     # Computable threshold predicates (e.g., {"min_accuracy": 0.99, "max_error": 1e-6})
    "budget": dict,               # {"max_seconds": float, "max_memory_mb": float, "max_steps": int}
    "train_split": str,           # Explicit split label or "none_exact" for exact algebraic tasks
    "validation_split": str,      # Explicit validation split or "none_exact"
    "test_split": str,            # Explicit held-out test split (never used for hyperparameter tuning)
    "random_seed": int,           # Deterministic seed for reproducible execution
    "preferred_module": str|None, # Optional explicit override; otherwise chosen by RepresentationRouter
    "preferred_backend": str|None # Optional backend hint ("python", "torch_cpu", "torch_cuda", "rust", "lean4")
}
```

### 1.2 `DASModule` Registration Interface (Layer 3 — Unified Orchestrator)

Existing research modules connect via thin Adapters implementing `DASModule` rather than rewriting internal algorithms:

```python
class DASModule(ABC):
    name: str
    version: str

    def capabilities(self) -> dict:
        """Declare supported task_types, representations, backends, and limitations."""

    def validate_input(self, task: TaskSpec) -> None:
        """Raise TaskValidationError if task parameters or splits violate module preconditions."""

    def execute(self, task: TaskSpec, context: RunContext) -> ModuleResult:
        """Execute task within context.budget. Must never mask failures as normal output."""

    def evaluate(self, result: ModuleResult, task: TaskSpec) -> dict:
        """Compute canonical task metrics and compare against task.success_criteria."""
```

### 1.3 `ModuleResult` & Fail-Loud Error Contract

```python
ModuleResult = {
    "status": "ok" | "error" | "budget_exceeded",
    "module": str,
    "module_version": str,
    "backend": str,
    "output": dict,               # Structured task output
    "metrics": dict,              # Numeric metrics (accuracy, bpb, latency_ms, etc.)
    "artifacts": list[str],       # Generated file paths
    "error": str | None,          # Non-null whenever status != "ok"
    "elapsed_seconds": float,
}
```

**Fail-Loud Invariant:** If a module raises an exception, fails input validation, exceeds its time/step budget, or produces non-finite metrics (`NaN`/`Inf`), `UnifiedOrchestrator` MUST mark `status != "ok"` and `verification_status = "failed"` and still persist an `EvidenceRecord` so failures are never silently dropped or disguised as successes.

### 1.4 `EvidenceRecord` (Layer 7 — Evidence & Knowledge Store)

Every orchestrator run appends one immutable JSON object to the evidence ledger (`evidence_store.jsonl`):

```python
EvidenceRecord = {
    "run_id": str,                # Globally unique run ID (UTC timestamp + short UUID)
    "timestamp_utc": str,         # ISO-8601 UTC timestamp
    "task_id": str,
    "module": str,
    "module_version": str,
    "backend": str,
    "git_commit": str,            # Current HEAD commit hash (+ "-dirty" if uncommitted changes exist)
    "config_hash": str,           # SHA-256 of canonical TaskSpec JSON
    "dataset_hash": str,          # SHA-256 of dataset split or deterministic generator specification
    "random_seed": int,
    "environment": dict,          # Python, OS, CPU/GPU, torch/numpy/lean/rust availability
    "result": dict,               # Serialized ModuleResult.output
    "metrics": dict,              # Verified numeric metrics
    "verification_status": str,   # "passed" | "failed" | "falsified" | "formal_verified" | "error"
    "evidence_level": str,        # "L0" | "L1" | "L2" | "L3" | "L4" | "L5"
    "routing_rationale": str,     # Why RepresentationRouter selected this module
    "counterexample": dict | None,# Populated when a hypothesis or success criterion is falsified
    "artifacts": list[str],
}
```

---

## 2. Credibility Grading Standard (L0–L5)

Per Strategic Master Plan §5.1:

| Level | State | Required Proof / Artifact | Allowed for Knowledge Promotion? |
|---|---|---|---|
| **L0** | Conjecture | Natural-language or symbolic claim only | **No** (rejected by `ControlledKnowledgeBase`) |
| **L1** | Experimental Support | Reproducible held-out run(s) with `EvidenceRecord` (multi-seed preferred) | Yes, with explicit scope & human approval |
| **L2** | Literature Support | Verified external peer-reviewed citation + scope tag | Yes, as external assumption (never substitutes for proof) |
| **L3** | Rigorous Proof / Exact Finite Enumeration | Complete mathematical proof or exhaustive finite certificate (explicitly scoped to finite domain) | Yes, with human approval |
| **L4** | Formal Verification | Machine-checked by Lean 4 kernel (`lake build`, 0 `sorry`, standard axioms only) | Yes, with human approval |
| **L5** | Independent Review | Independently reproduced and externally reviewed | Yes, with reviewer metadata |

**Hard Rules:**
1. Literature citations (`L2`) NEVER substitute for proof (`L3`/`L4`).
2. Finite enumeration (`L3` on finite sets) NEVER automatically upgrades to an infinite-domain theorem.
3. Experimental accuracy (`L1`) NEVER upgrades to mathematical truth (`L3`/`L4`), and formal proofs (`L4`) NEVER imply practical real-world benchmark advantage (`L1`).

---

## 3. Controlled Knowledge Update Protocol

1. Any agent or research loop may call `knowledge_store.propose(...)` ONLY by referencing one or more persisted `evidence_run_ids` in `EvidenceStore`.
2. `propose()` verifies that every referenced `run_id` exists in the ledger and that `evidence_level != "L0"`.
3. Newly proposed entries enter state `PENDING_APPROVAL` and are **not** active knowledge.
4. Only an explicit human approval call (`knowledge_store.approve(entry_id, reviewer="...")`) transitions an entry to `APPROVED`. Rejected or falsified proposals are retained permanently with `status="REJECTED"` or `status="FALSIFIED"` so the router avoids repeating disproved assumptions.

---

## 4. Module Integration Acceptance Checklist (§5.5)

A module is considered **integrated** only when all 8 checks pass in automated testing (`tests/test_unified_runtime.py`):

1. Registers cleanly in `ModuleRegistry` via `DASModule` interface.
2. Validates and accepts standard `TaskSpec` inputs (and rejects malformed inputs).
3. Returns schema-valid `ModuleResult`.
4. Can be independently evaluated by `EvaluationEngine` against baselines/criteria.
5. Emits a complete `EvidenceRecord` into `EvidenceStore`.
6. Fails loudly on invalid inputs, runtime errors, or budget violations.
7. Passes dedicated unit tests and cross-module integration tests.
8. Preserves 100% pass rate on all pre-existing repository tests and Lean 4 builds.
