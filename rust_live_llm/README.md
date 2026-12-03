# `hyperworld-live-llm` (Rust + CUDA, v0.9.0)

Pure-Rust local 7B real-time weight-rewriting LLM server combining:
- **Direct Quantized GGUF Inference (`Qwen2.5-7B-Instruct` Q4_K_M, 7.6B params)** via `candle-core` CUDA `sm_89` (or CPU fallback)
- **Expanded Dynamic Attention**: StreamingLLM Attention Sinks (`S`) + dynamically resizable Sliding Window (`W`) + Non-Abelian Quaternion HyperSSM Eviction Memory (`SU(2)^32` with Lean-verified zero-point conformal reset)
- **Real-Time In-Place Weight Rewriting (`arXiv:2604.06169` In-Place TTT)**: sparse active-vocabulary context-dependent rank-32 adapter `ΔW = B @ A` updating live 7B logits in ~105 ms with zero mutation of frozen base weights, instant Snapshot & Rollback, and persistent disk checkpoints
- **24-Hour Autonomous Self-Update Daemon**: continuous background surprise-prioritized feedback consolidation under a Lean-verified monotone regression gate (`autonomous_24h_monotone_safety`)
- **OpenAI-Compatible API + Embedded Full-Control Web UI**: `http://127.0.0.1:8788/`

## Build & Run (Windows + CUDA 12.1 + VS 2022 BuildTools)

```cmd
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set "CUDA_COMPUTE_CAP=89"
set "NVCC_APPEND_FLAGS=-allow-unsupported-compiler -Xcompiler /D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"
cd rust_live_llm
cargo test --release
cargo build --release

REM Start local full-control Web UI + OpenAI SSE API + 24h daemon:
target\release\hyperworld-live-llm.exe --bind 127.0.0.1:8788 --gguf <path/to/qwen2.5-7b.gguf> --tokenizer <path/to/tokenizer.json>
```

For CPU-only builds (no CUDA toolkit required):
```sh
cargo build --release --no-default-features
target/release/hyperworld-live-llm --cpu --bind 127.0.0.1:8788 --gguf <gguf> --tokenizer <tokenizer.json>
```

Full benchmark & Lean 4 verification report: [../reports/rust_live_llm_20261204/RUST_LIVE_LLM_REPORT.md](../reports/rust_live_llm_20261204/RUST_LIVE_LLM_REPORT.md).
