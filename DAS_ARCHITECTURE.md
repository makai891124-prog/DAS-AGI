# DAS-AGI Seven-Layer Unified Architecture (`DAS_ARCHITECTURE.md`)

**Version:** 1.0 (P0–P4 Implementation Baseline)
**Date:** 2026-12-02
**Branch:** `feature/das-unified-scale-study`
**Reference Plan:** *DAS-AGI Personal Researcher Strategic & Implementation Master Plan v1.0 (2026-12 — 2027-11)*

---

## 1. Strategic Core Loop & Architectural Positioning

The primary engineering objective of DAS-AGI is **not** to declare general intelligence by accumulating disconnected scripts, but to integrate discrete structure learning, Walsh–Fourier spectral recovery, non-Abelian ordered state models (HyperWorld / H2Q / Householder scans), bit-stream logic circuits (BTEC), local LLM orchestration (DASMind / LocalAGI), and Lean 4 formal verification into **one verifiable, reproducible, evidence-ledgered research system**:

```
Task Definition (TaskSpec)
        │
        ▼
Representation Selection (RepresentationRouter — falsifiable hypothesis)
        │
        ▼
Module Execution (Registered DASModule Adapters + ExecutionBackend)
        │
        ▼
Independent Evaluation (EvaluationEngine: baselines, ablations, held-out splits)
        │
        ▼
Formal / Experimental Verification (Tests / Benchmarks / Lean 4 Kernel)
        │
        ▼
Immutable Evidence Ledger (EvidenceRecord, credibility levels L0–L5)
        │
        ▼
Controlled Knowledge Update (Human-Approval Gate; counterexamples preserved)
```

### Explicit Non-Goals (Scope Guardrails)
This architecture does **not** claim to achieve AGI/SI, prove that DAS is necessary for general intelligence, prove that natural tasks universally exhibit sparse low-order spectra, prove that quaternion/Clifford/HKL layers outperform Transformers in general, or permit unsupervised self-modification of core code or knowledge.

---

## 2. Seven-Layer Target & Implemented Architecture

```
+===========================================================================+
| Layer 1: Unified Interface                                                |
|   CLI (`python -m das_agi.unified` / `run_das_unified.py`)                |
|   Programmatic Python API (`das_agi.unified`)                             |
|   DASMind / LocalAGI Human-in-the-Loop Proposal Interface                 |
+=====================================+=====================================+
                                      |
                                      v
+===========================================================================+
| Layer 2: Task & Goal Manager (`das_agi/unified/contracts.py`)             |
|   Strict `TaskSpec`: task_id, objective, task_type, input_schema,         |
|   constraints, computable success_criteria, budget, train/val/test splits |
+=====================================+=====================================+
                                      |
                                      v
+===========================================================================+
| Layer 3: Unified Orchestrator (`das_agi/unified/orchestrator.py`)         |
|   Module Registry (`DASModule` ABC + `ModuleRegistry`)                    |
|   Budget Enforcement, Fail-Loud Error Propagation, Trace Capture          |
+=====================================+=====================================+
                                      |
                                      v
+===========================================================================+
| Layer 4: Representation Router (`das_agi/unified/router.py`)              |
|   Maps task traits -> candidate representations / modules                 |
|   Treats every routing choice as a FALSIFIABLE HYPOTHESIS (supports       |
|   head-to-head comparative routing and counterexample-driven updates)     |
+=============+=======================+=====================+===============+
              |                       |                     |
              v                       v                     v
+---------------------+   +-----------------------+   +---------------------+
| Spectral Engine     |   | HyperWorld Engine     |   | BTEC Engine         |
| (Adapter)           |   | (Adapter)             |   | (Adapter)           |
| XOR / Walsh-Fourier |   | Q8/A5/S5/SE(3)        |   | Bit-stream DiffLogic|
| OMP / MDL           |   | Quaternion/Householder|   | .btec ref & rules   |
+---------------------+   +-----------------------+   +---------------------+
              |                       |                     |
              |           +-----------------------+         |
              |           | DASMind / Research    |         |
              |           | Proposal Adapter      |         |
              |           | (Hypothesis/Planning; |         |
              |           | NEVER math judge)     |         |
              +-----------+-----------+-----------+---------+
                                      |
                                      v
+===========================================================================+
| Layer 5: Execution Backend (`das_agi/unified/backends.py`)                |
|   Python/NumPy | PyTorch CPU | PyTorch CUDA | Native CUDA Ext | Rust `hw` |
|   Lean 4 Toolchain (`lake build`) | Parity & Cross-Backend Equivalence    |
+=====================================+=====================================+
                                      |
                                      v
+===========================================================================+
| Layer 6: Evaluation & Verification (`das_agi/unified/evaluator.py`,       |
|                                     `adapters/lean_adapter.py`)           |
|   Channel A (Experimental): BenchmarkRegistry, BaselineRegistry,          |
|     held-out splits, multi-seed stats, ablations, failure capture         |
|   Channel B (Formal): Lean 4 `lake build`, Axiom audit, zero-`sorry`      |
|     check, exact finite-enumeration certificates                          |
+=====================================+=====================================+
                                      |
                                      v
+===========================================================================+
| Layer 7: Evidence & Knowledge Store (`das_agi/unified/store.py`)          |
|   Append-only `EvidenceRecord` JSONL Ledger (git commit, config hash,     |
|   dataset hash, seed, environment, metrics, L0–L5 credibility tag)        |
|   Controlled Knowledge Base (Mandatory evidence links + Human Approval)   |
+===========================================================================+
```

---

## 3. Mapping Existing Subsystems into the Seven Layers

| Existing Subsystem | Path | Layer | Adapter / Integration Point |
|---|---|---|---|
| Spectral Walsh–Fourier OMP/MDL | `das_agi/spectral.py`, `das_agi/spectral_natural.py` | Execution Engine | `das_agi.unified.adapters.spectral_adapter.SpectralEngineAdapter` |
| Order Audit (Clifford vs XOR) | `das_agi/order_audit.py`, `das_agi/clifford.py`, `das_agi/core.py` | Execution Engine | `das_agi.unified.adapters.hyperworld_adapter.HyperWorldEngineAdapter` |
| HyperWorld / H2Q / Group Tracking | `hyperworld/{algebra,scan,models,octonion,qweights,stream,qtrack,qubit,h2q}.py` | Execution Engine | `das_agi.unified.adapters.hyperworld_adapter.HyperWorldEngineAdapter` |
| HyperWorld CUDA & Rust Kernels | `hyperworld/cuda/`, `hyperworld/rust.py`, `rust/` | Layer 5 Backend | `das_agi.unified.backends.BackendRegistry` |
| BTEC Bit-Stream Logic Circuits | `btec/src/synth/{btecfmt,decompile,difflogic}.py`, `btec/models/*.btec` | Execution Engine | `das_agi.unified.adapters.btec_adapter.BTECEngineAdapter` |
| Lean 4 Formal Proofs | `hyperworld_lean/HyperWorld/{Basic,Affine,Tracking,Axioms}.lean` | Layer 6 Formal | `das_agi.unified.adapters.lean_adapter.LeanVerificationAdapter` |
| LocalAGI / DASMind / LLM Bridge | `das_agi/local_agi.py`, `dasmind/`, `das_agi/llm_bridge.py` | Layer 1 & Proposal | `das_agi.unified.adapters.dasmind_adapter.DASMindProposalAdapter` |
| Autonomous Research Loop | `das_agi/unified/research_loop.py` | Cross-Layer P4 | Constrained Hypothesis -> Execute -> Evaluate -> Counterexample -> Lean -> Approval |

---

## 4. First Vertical Integration Chain

Per §11 of the Strategic Master Plan, the primary vertical integration chain pairs **Spectral Engine** (`XOR / Walsh–Fourier / OMP`) with **HyperWorld Engine** (`Clifford / Quaternion / Householder / Exact Group Tracking`) under a single `UnifiedOrchestrator` and `EvaluationEngine`:

1. **Order Information Benchmark (Experiment 1):** Compares commutative XOR readout vs non-Abelian Clifford/Quaternion/Householder representations on identical $Q_8$, $A_5$, and $S_5$ word-tracking tasks under identical budgets, proving exactly when order-blind representations lose information.
2. **Sparse vs Dense Spectral Benchmark (Experiment 2):** Compares Walsh–Fourier OMP against 1-NN, 1st-order linear, and hash-ridge baselines on low-order parity functions, arithmetic carry functions, random dense Boolean counterexamples, and real WikiText-103 byte-bit prediction.
3. **Constrained Autonomous Research Loop (Experiment 5):** Accepts a structured research hypothesis, routes across candidate engines, independently evaluates against baselines, records counterexamples on falsification, attaches Lean 4 formal certificates where applicable, writes immutable `EvidenceRecord` entries, and holds proposed knowledge updates in `PENDING_APPROVAL` until a human approves or rejects them.

---

## 5. Safety, Governance, and Reproducibility Boundaries

- **Non-Sandbox Warning:** `das_agi/code_sandbox.py` executes Python via `exec()` in-process and is **not** a security sandbox. The unified runtime **never** invokes arbitrary code execution on untrusted inputs and explicitly disables autonomous self-modification of repository files.
- **No Unapproved Knowledge Writes:** Every knowledge entry in `ControlledKnowledgeBase` requires (a) at least one persisted `EvidenceRecord` `run_id`, (b) a verified credibility level (`L1–L5`; `L0` conjectures are rejected from promotion to verified knowledge), and (c) an explicit `approve(entry_id, reviewer=...)` call.
- **No Private Data / Credentials:** All unified artifacts store only structured hashes, public benchmark metrics, and code commit hashes—never personal logs, API keys, OAuth tokens, or private datasets.
- **Hardware Separation:** Performance numbers (ms/step, tok/s, VRAM) are tagged with exact `device`, `host`, and software versions; results from different machines (Apple M4, Windows RTX 4070 Ti SUPER, Google Colab Tesla T4) are never blended into a single timing table.
