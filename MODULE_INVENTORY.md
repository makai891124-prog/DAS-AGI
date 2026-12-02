# DAS-AGI Module Inventory & Baseline Audit (`MODULE_INVENTORY.md`)

**Date:** 2026-12-02
**Baseline Commit:** `f73f79b` (`feature/h2q-cell`, `v0.5.0-h2q-cell`), extended on `feature/das-unified-scale-study`
**Audit Hardware:** Windows x86-64, Intel Core i7-14650HX (24 threads), NVIDIA RTX 4070 Ti SUPER (16 GB), Python 3.10.11, PyTorch 2.5.1+cu121, Lean 4.36.0, Rust `rustc` / `cargo`.

---

## 1. Baseline Verification Snapshot (Re-Run on 2026-12-02)

| Verification Target | Command | Baseline Result | Notes & Defects Found |
|---|---|---|---|
| Python Unit Test Suite | `python -m unittest discover -s tests` | **104/104 baseline -> 114/114 PASS** | Full coverage of order audit, rotation memory, HyperWorld, CUDA ext, hypercomplex, Symmetry-in-Time, Rust parity, H2Q ref + 10 new unified-runtime tests (`tests/test_unified_runtime.py`) |
| Offline Order Audit | `python -m das_agi.order_audit` | **PASS** (exact) | Length 12: Clifford 4096/4096 vs best XOR 2080/4096 |
| Offline LocalAGI Suite | `python -m das_agi.local_validate` | **31/32 FAIL -> Fixed to 32/32 PASS** | **Defect D1 (caught in P0 audit):** `das_agi/code_sandbox.py` line 11 unconditionally imported Unix-only `resource`, causing sandbox skill test to fail on Windows. Fixed with optional `try/except ImportError`. |
| Lean 4 Formal Build | `cd hyperworld_lean && lake build` | **PASS** (10 jobs, 0 errors) | Core Lean 4.36.0, no Mathlib, 0 `sorry`, 0 `native_decide` |
| Lean 4 Axiom Audit | `lake env lean HyperWorld/Axioms.lean` | **PASS** (53 theorems) | All 53 audited theorems depend only on `{propext, Classical.choice, Quot.sound}` or zero axioms |
| Rust Exact Toolkit Verify | `rust/target/release/hw.exe verify` | **30/30 PASS** (0.37 s) | Exact finite-group, A5/S5, qubit dictionary, noise horizon, chunk snapping, RB, Clifford+T checks |
| Rust H2Q Cell Verify | `rust/target/release/hw.exe h2q-verify` | **Stale binary (6/10) -> Rebuilt to 10/10** | **Defect D2 (caught in P0 audit):** Pre-existing `hw.exe` predated `h7-h10` additions in `rust/src/h2q/verify.rs`. Rebuilt via `cargo build --release`; all 10 checks (`h1-h10`) pass in 4.92 s. |

---

## 2. Subsystem Maturity Classification

| Subsystem | Location | Maturity | Unified Adapter Status | Public Evidence Report |
|---|---|---|---|---|
| **Unified Runtime (NEW)** | `das_agi/unified/` | **Completed (v0.1)** | Core 7-layer runtime | `reports/unified_scale_20261202/REPORT.md` |
| **Order Audit & Clifford Core** | `das_agi/{core,clifford,order_audit}.py` | **Completed (verified)** | Integrated via `HyperWorldEngineAdapter` | `reports/math_audit_20261127/das_math_audit.pdf` |
| **Spectral Engine (OMP/MDL)** | `das_agi/{spectral,spectral_natural}.py` | **Completed (verified)** | Integrated via `SpectralEngineAdapter` | `reports/math_audit_20261127/`, `reports/unified_scale_20261202/` |
| **HyperWorld PyTorch Core** | `hyperworld/{algebra,gate,scan,models,se3_data,tasks,stream}.py` | **Completed (verified)** | Integrated via `HyperWorldEngineAdapter` | `reports/hyperworld_20261127/hyperworld.pdf` |
| **HyperWorld CUDA & Octonion** | `hyperworld/{cuda/,qweights.py,octonion.py}` | **Completed (verified)** | Backend in `BackendRegistry` | `reports/cuda_hypercomplex_20261130/REPORT.md` |
| **Symmetry-in-Time Toolkit** | `hyperworld/{qtrack,qubit}.py` | **Completed (verified)** | Integrated via `HyperWorldEngineAdapter` | `reports/symmetry_in_time_20261201/ANALYSIS.md` |
| **H2Q Cell Network (PyTorch + Rust)** | `hyperworld/h2q.py`, `rust/src/h2q/` | **Completed (verified)** | Integrated via `HyperWorldEngineAdapter` & Scale Suite | `reports/h2q_cell_20261202/REPORT.md`, `reports/unified_scale_20261202/REPORT.md` |
| **Rust HyperWorld Port** | `rust/`, `hyperworld/rust.py` | **Completed (verified)** | Backend in `BackendRegistry` | `reports/rust_port_20261202/REPORT.md` |
| **Lean 4 Formal Proofs** | `hyperworld_lean/HyperWorld/*.lean` | **Completed (verified)** | Integrated via `LeanVerificationAdapter` | `hyperworld_lean/README.md`, `reports/symmetry_in_time_20261201/` |
| **BTEC v2 Bit-Stream Logic** | `btec/` (`models/dna_f2.btec`, `jet_a.btec`) | **Completed (partial gate pass)** | Integrated via `BTECEngineAdapter` (NumPy ref + decompiler; C++ M4 runtime is macOS/ARM64-only) | `btec/BENCHMARK_REPORT.md` |
| **Native BTEC v1 & M4 Kernels** | `native/`, `native_aot/` | **Platform-specific (M4/macOS)** | Documented backend (`native_cpu` / `metal`) | `native/evaluation.md`, `native/m4/README.md`, `native_aot/RESULTS.md` |
| **DASMind Local Ternary LLM** | `dasmind/` | **Platform-specific (ARM64 I8MM)** | Interface wrapped via `DASMindProposalAdapter` | `reports/dasmind_20261128/`, `reports/dasmind_prune_20261129/` |
| **LocalAGI Cognitive Loop** | `das_agi/local_agi.py`, `local_validate.py` | **Completed (bounded offline)** | Proposal/memory helper via `DASMindProposalAdapter` | `LOCAL_AGI.md`, `reports/summary_20261128/` |
| **Legacy Autonomous Evolution** | `das_agi/{agi,autonomous,auto_evolve_core,auto_researcher,self_evolve,self_improvement,unified_evolution,organic_scheduler,paper_writer,...}.py` | **Experimental / Legacy** | **Frozen (not auto-executed)**; replaced for formal research by `das_agi.unified.research_loop` | `reports/summary_20261128/das_agi_status.pdf` |

---

## 3. Detailed Module Breakdown

### 3.1 `das_agi/` (46 original files + new `unified/` package)
- **Mathematical Core (Verified):** `core.py` (DirectionalGroup $\mathbb{Z}_2^n$), `clifford.py` (Clifford algebra $Cl(n)$), `order_audit.py` ($Q_8$ exhaustive audit), `spectral.py` (Walsh–Fourier OMP/MDL + baselines), `spectral_natural.py` (natural task spectral probe), `rotation_memory.py`, `h2q_local_world.py`.
- **Unified 7-Layer System (New):** `unified/{contracts,registry,backends,router,store,evaluator,orchestrator,research_loop,cli}.py` and `unified/adapters/{spectral,hyperworld,btec,lean,dasmind}_adapter.py`.
- **Bounded Offline Cognitive Prototype:** `local_agi.py` (107 KB monolithic cognitive prototype), `local_validate.py`, `local_assistant.py`.
- **Experimental / Legacy (Candidates for Deprecation or Sandbox Isolation):** `agi.py`, `analyst.py`, `assistant.py`, `auto_evolve_core.py`, `auto_researcher.py`, `autonomous.py`, `capability_system.py`, `code_sandbox.py` (**not a security sandbox**), `demo.py`, `dual_reflection.py`, `embedding.py`, `evolution_pressure.py`, `health.py`, `hmi.py`, `human_evolution.py`, `knot_growth.py`, `llm_bridge.py`, `local_llm.py`, `m4_accelerate.py`, `memory.py`, `metric_perturbation.py`, `negation_knot.py`, `organic_scheduler.py`, `os_layer.py`, `paper_writer.py`, `parallel_reason.py`, `real_corpus.py`, `reasoning.py`, `self_evolve.py`, `self_improvement.py`, `static_time.py`, `unified_evolution.py`, `unified_math_physics.py`, `validate.py`, `_h2q_sources/`.

### 3.2 `hyperworld/` (14 Python modules + CUDA extension)
- `algebra.py`, `gate.py`, `scan.py`, `models.py`, `tasks.py`, `se3_data.py`, `stream.py`: Quaternion & dual-quaternion associative scans, reset gates, group word tasks ($A_5$/$S_5$), SE(3) trajectories, streaming byte LM.
- `cuda/{__init__.py,hw_ext.cpp,hw_kernels.cu,hw_kernels.h}`: Fused CUDA extension (`backend="cuda"`).
- `qweights.py`, `octonion.py`: Hypercomplex weight layers (`QLinear`, `PHMLinear`, `OLinear`) and 8×8 left-multiplication octonion substrate ($SO(8)$).
- `qtrack.py`, `qubit.py`: Exact finite subgroups of $SU(2)$ ($Q_8, 2T, 2O, 2I, \mathrm{Dic}_6$), BFS tracking certificates, commutative Parikh ceiling, single-qubit Bloch/Clifford+T noise-horizon toolkit.
- `rust.py`: `ctypes` bridge to compiled Rust `hyperworld` library.
- `h2q.py`: Parameter-compatible H2Q-Transformer core (`HKL`, reversible two-stream `Block`, `QAttn`, `ScanMix`, `HouseMix`, `H2QLM`).

### 3.3 Duplicate Implementations Identified (P0 Deduplication Audit)

| Functional Domain | Duplicate Implementations | Recommended Source of Truth |
|---|---|---|
| **$Q_8$ Order Tracking** | `das_agi/order_audit.py` (NumPy Clifford), `native/program.py` (BTEC v1 LUTs), `hyperworld/qtrack.py` (unit quaternions), `hyperworld_lean/HyperWorld/Tracking.lean` (Lean 4) | Keep `order_audit.py` as zero-dep quickstart, `qtrack.py` as general exact toolkit, `Tracking.lean` as formal proof; unify invocation via `HyperWorldEngineAdapter` |
| **Quaternion Associative Scan** | `hyperworld/scan.py` (PyTorch), `hyperworld/cuda/hw_kernels.cu` (CUDA C++), `rust/src/scan.rs` (Rust CPU) | Logical module = `HyperWorld`; treat all three strictly as `ExecutionBackend` implementations tested for numerical parity (`tests/test_hyperworld_cuda.py`, `tests/test_rust_port.py`) |
| **H2Q Core Architecture** | External `H2Q-Transformer/main.py`, `hyperworld/h2q.py` (PyTorch), `rust/src/h2q/` (Rust CPU) | `hyperworld/h2q.py` (GPU/PyTorch) and `rust/src/h2q/` (CPU exact/parallel) parity-locked via f64 goldens (`h4` ≤ 2.5e-11) |
| **Sparse Spectral OMP** | `das_agi/spectral.py` (`SpectralLearner`), `tools/run_scale_study.py` (`_fast_omp_eval` vectorized for $n \ge 16$) | Promote vectorized path into `SpectralEngineAdapter` for high-$n$ scaling while retaining exact API compatibility with `SpectralLearner` |
| **Autonomous Research / Evolution Loops** | `run_24h.py`, `run_autonomous_24h.py`, `run_autonomous_agi.py`, `run_unified_agi.py`, `das_agi/auto_researcher.py` | **Freeze legacy loops**; standardize on `das_agi/unified/research_loop.py` (`run_das_unified.py`) with mandatory `EvidenceRecord` and human approval gates |

---

## 4. Top-Level Entry-Point Catalog (29 Scripts)

| Category | Entry Scripts | Status |
|---|---|---|
| **Unified System (Primary)** | `run_das_unified.py` (NEW), `tools/run_scale_study.py` (NEW) | Active, tested, evidence-ledgered |
| **Core Offline Audits** | `python -m das_agi.order_audit`, `python -m das_agi.local_validate`, `run_spectral_experiments.py` | Active, 100% offline reproducible |
| **HyperWorld & H2Q Benchmarks** | `run_hyperworld_{group,perm_long,reset_diag,se3,stream}.py`, `run_hypercomplex_experiments.py`, `run_symmetry_in_time.py`, `run_h2q_{baseline,probe_receptive,train,cell,world}.py`, `bench_hyperworld_cuda.py`, `bench_rust_vs_python.py`, `plot_hypercomplex_report.py`, `make_hyperworld_assets.py` | Active, reproducible (GPU/dataset requirements documented per script) |
| **External-Data Dependent** | `run_broad_rotation.py`, `run_hyperssm_transfer.py`, `run_rotation_evaluation.py` | Optional; require separately downloaded BROAD HDF5 / upstream checkout |
| **Legacy / Interactive Prototypes** | `run_24h.py`, `run_autonomous_24h.py`, `run_autonomous_agi.py`, `run_das_assistant.py`, `run_hmi.py`, `run_local_agi.py`, `run_static_agi.py`, `run_unified_agi.py` | Legacy; retained for reference, superseded by `run_das_unified.py` for structured research |

---

## 5. Known Risks & Baseline Risk Register

| ID | Risk | Severity | Mitigation Status |
|---|---|---|---|
| R1 | Module proliferation & integration drag (46 files in `das_agi/` + 6 separate sub-trees) | High | Adapter-based 7-layer unification in `das_agi/unified/`; legacy loops frozen |
| R2 | `das_agi/code_sandbox.py` is not a security sandbox (`exec()` in-process) | Critical | Explicitly excluded from `das_agi/unified/`; documented in `README.md` and `DAS_ARCHITECTURE.md` |
| R3 | Cross-platform portability gaps (`resource` import on Windows; M4/NEON-only C++ in `btec`/`dasmind`/`native`) | Medium | Fixed `code_sandbox.py` Windows crash; `BTECEngineAdapter` uses cross-platform NumPy `.btec` reference runtime when native binary is unavailable |
| R4 | Over-interpretation of small-scale or single-seed results (e.g., earlier `S5_8` 0/5 artifact; `orig_layout` WikiText-2 artifact) | High | Enforced multi-seed / held-out splits / counterexample logging in `EvaluationEngine` + L0–L5 credibility grading |
| R5 | Stale compiled artifacts (`rust/target/release/hw.exe`, cached CUDA `.pyd`) | Medium | Backend verification command `verify-backends` checks version/parity directly |
| R6 | Hardware fragmentation across 3 incompatible native targets (Apple M4 NEON/SME2/Metal, NVIDIA CUDA, x86-64/ARM Rust) | Medium | Keep pure Python/NumPy or PyTorch CPU fallbacks in every Adapter; run cross-platform CI matrix (Ubuntu + Windows) and separate timing tables by exact host/device |
