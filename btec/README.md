# BTEC: bit-cell logic circuits on Apple M4

BTEC trains differentiable logic-gate networks (DiffLogic) on bit-encoded scientific data. It then collapses each network into a fixed-frame `.btec` microcode file and runs it with a float-free C++20/NEON runtime and a Metal backend. It follows the agent brief in [AGENTS.md](./AGENTS.md). Measured results, including the acceptance gates that **failed**, are in [BENCHMARK_REPORT.md](./BENCHMARK_REPORT.md).

中文：BTEC 把基因组与粒子物理数据按确定性规则编码为定长位胞，用可微逻辑门网络训练，再以 argmax 硬坍缩导出为 64-bit 定长帧的 `.btec` 微码，由不含浮点指令的 C++20/NEON 运行时与 Metal 位着色器执行。四项验收门禁的实测结果（包括未通过的门禁）见 [BENCHMARK_REPORT.md](./BENCHMARK_REPORT.md)。

## Results

Measured on one Apple M4 Mac mini; full details are in [BENCHMARK_REPORT.md](./BENCHMARK_REPORT.md). The brief requires all four gates at once, and **BTEC does not meet that bar**.

| Gate (AGENTS.md §4) | DNA promoters (`dna_f2`) | LHC jets, 5 classes (`jet_a`) |
|---|---|---|
| 1. No `fadd/fmul/fmla/fcvt` in the runtime kernels | **pass**: 0 FP-class instructions in the whole `kernels.o` | **pass** (same object) |
| 2. Within 1.5 points of a same-scale FP32 model | **fail**: 80.55% vs 82.90% (−2.35) | **pass**: 74.23% vs 75.15% (−0.92); the 4.4k-parameter hls4ml MLP gets 76.53% |
| 3a. Single-core latency < 2 µs | **pass**: 1.31 µs | **borderline**: 1.99 µs median of 7, 2.02 µs in the main run |
| 3b. ≥ 25× PyTorch throughput | **pass**: 94.6× (same-scale CNN), 32.8× (GBCNN) | 792.6× (same-scale MLP), but **3.8×** vs the hls4ml MLP |
| 3c. Model < 2 MB | **pass**: 34,368 B | **pass**: 64,064 B |
| 4. ≥ 3 high-confidence rules | **pass**: 10 (9 distinct) | **pass**: 10 (9 distinct) |

The circuits are efficient and inspectable, but they are not more accurate. Every DNA circuit we trained stops at about 82.5% on its own training split, so the DNA gap comes from underfitting, not overfitting.

## Layout

| Path | Contents |
|---|---|
| [src/packer/](./src/packer/) | Deterministic encoders and dataset fetchers with pinned SHA-256 digests. DNA is 2 bits per base (A=00, C=01, G=10, T=11) in a 512-bit cell; jets use a 16-level thermometer per feature in a 256-bit cell. WM-811K and HCRL CAN encoders are included, but those datasets are not downloaded. Packed slabs go into POSIX shared memory or page-aligned `.bits` files. |
| [src/synth/](./src/synth/) | DiffLogic relaxation (16 two-input gates) with an optional conv tree and OR-pool front end, plus a trainer and FP32 baselines. Also contains the `.btec` v2 format with a pure-NumPy reference evaluator, and the Quine–McCluskey DNF/CNF decompiler. |
| [src/runtime/](./src/runtime/) | C++20 runtime: single-sample NEON path, 64-row bit-sliced batch path, threads and Metal. Also contains [audit.py](./src/runtime/audit.py), which disassembles the compiled object and counts FP instructions. |
| [src/mcp_server.py](./src/mcp_server.py) | Stdio MCP server with no third-party dependency, exposing the four tools from the brief. |
| [experiments/](./experiments/) | Scripts that produced every number in the report. |
| [results/](./results/) | JSON outputs from those scripts. |
| [tests/](./tests/) | Unit tests: encoders, format, hard collapse, runtime/reference agreement, FP audit, decompiler and MCP handshake. |

## Quick start

You need macOS on Apple silicon, Xcode command-line tools and Python 3.12. The runtime builds with `-mcpu=apple-m4`; on M1–M3, use `make CPU=native`.

```sh
cd btec
python3 -m pip install numpy pandas pyarrow torch   # torch is needed only for training and baselines
make                                                # build/btec_run and build/libbtec2.dylib
python3 src/runtime/audit.py                        # gate 1: FP instructions in the compiled kernels
python3 -m unittest discover -s tests               # 17 tests, about 2 s
```

Download, verify and pack the datasets. This writes `data/slabs/*.bits`; the datasets are not redistributed in this repository.

```sh
python3 experiments/pack_slabs.py dna jets
```

The DNA data comes from Hugging Face (`HF_ENDPOINT`, then `huggingface.co`, then `hf-mirror.com`). The jets data is the OpenML 42468 Parquet copy of the hls4ml LHC jet dataset; Zenodo 3602260 was not reachable from the build machine. Every file is checked against a pinned SHA-256 digest.

Train, collapse to `.btec`, score, benchmark and decompile:

```sh
python3 experiments/train_difflogic.py dna2b512 '[{"name":"dna_f2","epochs":80,"cfg":{"planes":2,
  "conv":[{"kernels":32,"depth":3,"field":8}],"pool":{"window":16,"stride":8},"fc":[2048,1024],
  "classes":2,"residual_z":2.0,"cosine":true,"ema":0.999,"aug_shift":2}}]'
python3 experiments/baselines.py dna
build/btec_run runs/dna_f2.btec data/slabs/dna_test.bits --backend all
python3 experiments/bench.py dna --btec runs/dna_f2.btec --torch convmirror_dna_b,gbcnn_onehot
python3 experiments/rules.py dna runs/dna_f2.btec
```

The committed models in [models/](./models/) can be run directly, without training: `build/btec_run models/dna_f2.btec data/slabs/dna_test.bits`.

## MCP server

```json
{"mcpServers": {"btec": {"command": "python3", "args": ["/absolute/path/to/btec/src/mcp_server.py"]}}}
```

| Tool | What it does |
|---|---|
| `btec_pack_bitstream(dataset, schema, shm_slot)` | Encodes a pinned dataset split into a shared-memory slot, optionally also writing a `.bits` file. |
| `btec_synthesize_circuit(shm_slot, layers, gates_per_layer, epochs)` | Trains DiffLogic, selects on validation and hard-collapses the result to `runs/NAME.btec`. |
| `btec_execute_benchmark(btec_path, test_shm_slot, backend)` | Runs the native runtime (`single`, `single-mt`, `batch`, `metal` or `all`) and reports accuracy, latency and rows/s. |
| `btec_decompile_symbolic_rules(btec_path, top_k)` | Produces minimised DNF/CNF rules, rendered as IUPAC DNA motifs or physics thresholds, with support, confidence, lift and Fisher p. |

The server negotiates MCP protocol versions 2025-06-18, 2025-03-26 and 2024-11-05. [experiments/mcp_client_check.py](./experiments/mcp_client_check.py) drives all four tools through the official `mcp` Python SDK client; its transcript is [results/mcp_client_check.json](./results/mcp_client_check.json).

## Scope

The runtime's inner loops are free of floating-point instructions; the audit checks the whole compiled kernel object, not just one function. This makes no claim about the training side, which uses PyTorch FP32 on MPS. The loader uses `std::unordered_map`, whose load-factor arithmetic compiles to FP instructions that run only while a model is loading. Accuracy, latency and throughput were measured on one Apple M4 Mac mini; other machines will differ.
