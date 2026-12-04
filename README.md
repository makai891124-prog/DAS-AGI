# DAS-AGI

DAS-AGI is a research project on a concrete question: when does keeping the order of operations help a learning system? It contains a local cognitive loop, sparse spectral learners, and quaternion-based sequence and world-model experiments. The name describes a research goal, not a claim that the software achieves general intelligence.

中文：这是方向构造公理系统（DAS）的研究代码。从下面的离线实验可以直接看出：交换两个群元素后，异或状态可能不变，四元数乘积却可以区分它们。这个例子比较的是预设表示，不是训练出来的能力。

## Start offline

Use Python 3.12 from the repository root. The following experiment needs only NumPy, no credentials, model downloads, data files, or network access after installation.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy
python -m das_agi.order_audit
python -m das_agi.local_validate
```

In the audit's JSON output, compare `clifford_correct` and `xor_best_correct` at length 2: the ordered representation distinguishes all four words, while the best XOR readout distinguishes three. The second command exercises the local cognitive loop, learning, persistence and offline behavior. These are bounded checks, not a general intelligence benchmark.

| Start here | What you can build on |
|---|---|
| [Local design](./LOCAL_AGI.md) and [implementation](./das_agi/local_agi.py) | Change a reasoning rule or memory policy and compare it with the local validation suite. |
| [Spectral experiments](./run_spectral_experiments.py) | Compare a sparse learner with baselines on held-out inputs, including a dense counterexample. |
| [HyperWorld](./hyperworld/) and [tests](./tests/) | Experiment with quaternion scans, resets, permutation tasks, and SE(3) composition. On an NVIDIA GPU, pass `backend="cuda"` for fused kernels ([details](./hyperworld/cuda/__init__.py), [report](./reports/cuda_hypercomplex_20261130/REPORT.md)). |
| [Rust port](./rust/README.md) (branch `feature/rust-port`) | CPU port of the HyperWorld kernels, the exact group/qubit toolkit and an A5/S5 trainer: `cd rust && cargo build --release && target/release/hw verify` ([report](./reports/rust_port_20261202/REPORT.md)). |
| [H2Q cell network](./reports/h2q_cell_20261202/REPORT.md) (branch `feature/h2q-cell`) | The H2Q-Transformer core ported to Rust and used as the cell of a scan-propagating network, with parallel instance training: `cd rust && cargo build --release && target/release/hw h2q-verify`. |
| [Seven-Layer Unified Runtime](./DAS_ARCHITECTURE.md) & [Scale Study](./reports/unified_scale_20261202/REPORT.md) (branch `feature/das-unified-scale-study`) | Unified `TaskSpec` / `DASModule` / `RepresentationRouter` / `EvaluationEngine` / `EvidenceStore` / Lean 4 & human-gated knowledge update (`python run_das_unified.py benchmark`), plus Google Colab T4 + RTX 4070 Ti SUPER WikiText-103 & state-tracking scaling study. |
| [Quantum-Classical Cellular Macro-System & Unified v0.8.0](./hyperworld/qsystem/) ([v0.7.0 Report](./reports/quantum_macro_system_20261204/CREDIBILITY_REPORT.md), [v0.8.0 6-Gate Ablation Report](./reports/unified_v08_20261204/CREDIBILITY_AND_ABLATION_REPORT.md), branch `feature/quantum-macro-system`) | Eight-substrate algebraic router (`SU(2)` CUDA, exact $\mathbb{Z}[\omega, 1/\sqrt{2}]$ encoded Clifford+T, `SO(8)`, 1,024-qubit vectorized `SO(2n)` Majorana quench + Polar Zero-Point Reset, 1,024-qubit float-free $\mathbb{F}_2$ Clifford, 127-qubit Heavy-Hex Sparse Pauli Propagation, adaptive-rank MPS, GPU statevector), 512-cell local perception macro-system, 4-way `NeuroAlgebraicHybridLLM` ablation (`0.01327` vs `0.43994` MAE at `L=160`), DeepMind-inspired `FanFactoryFactorer` (`16/16` Cogentic-certified 40-bit semiprimes, `183.7×` bit-sliced `GF(2)` speedup, `4/4` Regev LLL period recovery), and 113 audited Lean 4.36.0 theorems. |
| [HyperWorld 5-Layer Grounded Hybrid AGI (`v1.7.0`)](./rust_live_llm/README.md) ([v1.7.0 Final Theory, GCP Credit & Engineering Report](./reports/final_agi_system_v17_20261204/FINAL_AGI_SYSTEM_THEORY_AND_ENGINEERING_REPORT.md), [v1.5/v1.6 Gemini Hybrid Report](./reports/gemini_hybrid_v15_20261204/HYBRID_GEMINI_V15_REPORT.md), [v1.4.0 Zero-Gap Audit Report](./reports/audited_v14_20261204/ZERO_GAP_V14_REPORT.md), [HF 28-Layer QLoRA Repo](https://huggingface.co/makai891124/HyperWorld-Qwen2.5-7B-QLoRA-v1.3), [HF Multi-Sage Council Repo](https://huggingface.co/makai891124/HyperWorld-MultiSage-Council-v1.2), branch `feature/quantum-macro-system`) | Complete 5-Layer Verifiable Hybrid AGI stack: **Layer 5** GCP GenAI App Builder bridge (`hyperworld/gcp_genai_app_builder_bridge.py` — `CheckGrounding`, `Semantic Ranking`, `201`-doc Discovery Engine NDJSON datastore & budget guard for `HK$7,774.15` trial credit) + **Layer 4** Dynamic Frontier Gemini Oracle (`gemini-3.8-flash` & `gemini-4-hydrogen`, real `modelVersion` receipts) + **Layer 3** Time-Sliced 3×7B Local Multi-Sage Council (`5.7s–7.7s` swap, `~5.2 GB` VRAM) + **Layer 2** Lean 4.36.0 Trusted Kernel (**148+ audited theorems, 28/28 jobs, 0 warnings, 0 `sorry`**) + **Layer 1** Real 28-Layer CUDA QLoRA (`val_loss -79.1%`, `40.37M` LoRA params, PEFT `.safetensors`) & conformal fast-weights (`norm <= 10.0`). |
| Platform-specific Apple Silicon M4 subprojects (`btec/`, `dasmind/`, `native/`, `native_aot/`) | **macOS / Apple Silicon (ARM64 + I8MM + SME2 + Metal) native modules** (`btec/src/packer/shm.py` includes Windows `4096` page fallback for inspection, while C++20 NEON/I8MM/Metal kernels require Apple Silicon). |
| [Lean proofs](./hyperworld_lean/README.md) | Check which identities hold in exact algebra; these are not floating-point error bounds. |
| [Unified runner](./run_unified_agi.py) | Inspect the experimental scheduler for learning, code evaluation, diagnostics and paper generation. |

For the full Python unit suite:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

With the specified Lean toolchain installed, run `cd hyperworld_lean && lake build`. The Python tests and Lean proofs do not need the original research workspace. The optional BROAD and FineWeb-Edu experiments require separately obtained data; see [third-party notices](./THIRD_PARTY.md).

## Privacy and scope

This repository contains source, tests, design notes, a dataset file manifest and two small trained BTEC logic circuits (`btec/models/*.btec`, under 64 KB each, trained only on the public datasets named in [third-party notices](./THIRD_PARTY.md)). It also contains the [research reports](./reports/README.md) with their LaTeX sources, figures and experiment result files. It does not contain personal profiles, prior conversations, agent state or run logs, other model weights, raw datasets, collected papers, or workstation automation; the status report gives only aggregate counts from the private run history. The DASMind language models are downloaded by its installer from their publishers and checked against SHA-256 hashes; they are not stored here. Historical corpus-dependent checks and replay commands require inputs that are **not** distributed here.

The offline quick start does not use a cloud model. The optional DeepSeek integration takes `DEEPSEEK_API_KEY` from the process environment; when enabled, prompts and retrieved context may go to the provider. Run file-access and code-evolution experiments only with trusted inputs in a disposable environment without private files or credentials. The Python code evaluator is **not** a security sandbox.

## License and contributions

The project code and documentation are available under the [MIT License](./LICENSE). You can study, modify, redistribute and use them commercially, including in AI-assisted research and training; keep the required notices. External data and dependencies retain their own terms.

Contributions are welcome from people using any tools. For a new mechanism, include a small reproducible test and a case where you expect it not to help. Please do not attach private traces, credentials or datasets to issues or pull requests.

## Native execution (optional)

The [binary transition engine](./native/README.md) runs bounded Q8 and compiled Boolean pattern inference without Python at runtime. It includes a [verified Apple M4 build](./native/prebuilt/macos-m4/), a CPU library for batched inference and a Metal backend. The [evaluation report / 中文评估](./native/evaluation.md) publishes the baselines, raw timings and cases where native execution is slower. For existing Python application modules, see the separate [project AOT build profile](./native_aot/). The original quick start remains the default.

The optional [M4 specialization and recognition study / 中文实验报告](./native/m4/README.md) adds exact 4096-bit recall with NEON, SME2 BMOPA and persistent Metal, and a four-feature SME2 LUTI4 rule compiler. A held-out digits task separates speed from accuracy; the [raw samples](./native/measurements/m4-recall.json) include the million-record scan that did **not** meet a 1 ms target.

## BTEC bit-stream logic circuits (optional)

[BTEC](./btec/README.md) implements the [agent specification](./btec/AGENTS.md) for training differentiable logic-gate networks on bit-encoded scientific data. Trained networks are collapsed into fixed 64-bit-frame `.btec` files and run by a C++20/NEON runtime with no floating-point instructions in its compiled kernels, plus a Metal backend. A dependency-free MCP server exposes four tools. It is tested on genomic promoters and LHC jets. The [benchmark report / 中文报告](./btec/BENCHMARK_REPORT.md) shows that the specification's acceptance criteria are **not** all met. The circuits pass the no-FP audit and yield checkable rules, but the DNA circuit is 2.35 points below a same-scale FP32 CNN, and the jet circuit is only 3.8× faster than a tiny hls4ml float MLP.

## DASMind local chat app with long-term memory (optional)

[DASMind](./dasmind/README.md) is an installable local chat app. It runs PrismML's ternary Ternary-Bonsai models (Qwen3 architecture, Apache-2.0) on its own C++ NEON/I8MM kernel and keeps a SQLite long-term memory searched by binary hypervectors and FTS5. It has a web UI, a CLI and a macOS app, and works offline after the model download. On an Apple M4, the 1.7B model decodes 130.9 tok/s: 13 % faster than llama.cpp on CPU, 9 % faster than its Metal backend, and 8.4× PyTorch MPS. The lead shrinks with model size: the 8B model decodes 38.5 tok/s, 4 % behind llama.cpp on CPU. Sixteen concurrent streams reach 294 tok/s. Prefill is 2.7× slower than llama.cpp Metal. Memory recall is high for same-wording questions but low for paraphrases. The weights are unchanged, so these are speed gains, not capability gains. See the [Chinese report](./reports/dasmind_20261128/dasmind_report.pdf).

```sh
cd dasmind && ./install.sh        # downloads bonsai-1.7b (463 MB); add --mirror in mainland China
dasmind serve --open              # http://127.0.0.1:8765
```

A follow-up [pruning and M4 acceleration report](./reports/dasmind_prune_20261129/dasmind_prune_report.pdf) implements seven classes of recent training-free pruning (layer and sublayer removal, FFN activation sparsity, static width pruning, vocabulary trimming) plus self- and cross-model speculative decoding, and measures them on the 1.7B, 4B and 8B models. The mildest pruning, FFN activation sparsity, loses at most 2.7 points on any suite (within noise) but speeds up decode by only 5–8 %. Depth pruning costs up to 15.7 points on GSM8K. Pruning cannot raise capability. The lossless gains are a faster kernel (v1), an 8-thread default on M4 (decode 6–9 % faster), prompt lookup (1.5–1.8× on repetitive tasks) and a 1.7B draft for the 8B model (1.08–1.10×). The report also measures the M4's SME unit, which is faster than NEON only for batches of 16 or more tokens.

中文：DASMind 是可一键安装的本地对话应用，自研三值推理内核运行 Ternary-Bonsai 模型，带跨会话长期记忆、网页界面、命令行和 macOS 应用。测量、对比与局限见[中文评估报告](./reports/dasmind_20261128/dasmind_report.pdf)。剪枝、激活稀疏、投机解码与 M4（含 SME）加速实验见[剪枝与加速报告](./reports/dasmind_prune_20261129/dasmind_prune_report.pdf)：剪枝只能用能力换速度，可接受的剪枝最多快约 20%；无损收益来自内核 v1、8 线程默认值、提示查找和 8B 的跨模型投机。

## Reports / 研究报告

The [Chinese status report (PDF)](./reports/summary_20261128/das_agi_status.pdf) compares every subsystem with the original goals and the three goal briefs. All checks were re-run on 2026-11-28. Tests, proofs and audits reproduce, and the speedups are real but task-specific. No general gain in AI capability was measured. The report also lists defects found during the re-run. The [reports index](./reports/README.md) also links the two DASMind reports and four earlier reports: math audit, HyperSSM transfer, H2Q world model and HyperWorld.

中文：[项目功能与指标实现情况综合报告](./reports/summary_20261128/das_agi_status.pdf)逐项对照原始目标与三份目标书，并区分重跑结果、既有报告和私有历史统计。

## CUDA, quaternion weights and octonions / CUDA、四元数权重与八元数 (v0.2.0)

[This report](./reports/cuda_hypercomplex_20261130/REPORT.md) (English and Chinese) was measured on a Windows PC with an RTX 4070 Ti SUPER, not on the M4 Mac mini of the other reports. It adds three things to [HyperWorld](./hyperworld/):

- **A fused CUDA extension** ([hyperworld/cuda/](./hyperworld/cuda/), `backend="cuda"`, JIT-built on first use; the PyTorch path stays the default). Training steps run 1.9–6.1× faster than the PyTorch ops on the same GPU (3.1–5.8× when both use CUDA graphs) with loss differences of at most 0.0011. That is real, but the fair comparison is against PyTorch on the GPU; the 35–108× against the original CPU path also includes moving to the GPU.
- **Quaternion and octonion weight layers** (`QLinear`, `PHMLinear`, `OLinear`) and a two-sided SO(4) state. The weight layers cut parameters by 43–51 % in a byte-level model and lost a small but statistically detectable amount of accuracy; none of them gained a capability, and they were 11–19 % slower. SO(4) did not help either.
- **An octonion substrate** ([hyperworld/octonion.py](./hyperworld/octonion.py)). Octonions are not associative, so the quaternion product scan is wrong for them (measured error up to 1.74); the substrate scans 8×8 left-multiplication matrices instead, whose transition group is SO(8) (Lie algebra dimension 28, measured). It matched the quaternion model on the A5 word problem, did not solve S5 in the 5-seed runs (a later 20-seed run showed that even the quaternion model solves S5_8 in only 15–30 % of seeds, so that 0/5 is inconclusive; see the [erratum](./reports/cuda_hypercomplex_20261130/REPORT.md)), and is 2.6–9.4× slower per step because it has no CUDA kernel yet.

The experiments use 5 seeds on small models. Read the limitations in section 8 of the report before reusing any number.

中文：[报告](./reports/cuda_hypercomplex_20261130/REPORT.md)（中英双语）在 Windows + RTX 4070 Ti SUPER 上测得，不是其他报告所用的 M4 Mac mini。新增内容：(1) 融合 CUDA 扩展（`backend="cuda"`，首次使用时即时编译，默认仍为 PyTorch 路径），训练步比同一 GPU 上的 PyTorch 快 1.9–6.1 倍（都用 CUDA graph 时 3.1–5.8 倍），损失差 ≤ 0.0011；相对原 CPU 路径的 35–108 倍还包含了“搬到 GPU”的收益；(2) 四元数 / PHM / 八元数权重层与双侧 SO(4) 状态：参数减少 43%–51%，精度略降且统计上可检出，**没有新能力**，还慢 11%–19%；(3) 八元数底座：八元数不满足结合律，乘积扫描不成立，改用 8×8 左乘矩阵扫描（转移群 SO(8)，李代数维数 28）；在 A5 上与四元数持平，5 个种子的 S5 实验未解出（之后 20 个种子的复跑表明四元数模型自己也只有 15%–30% 的种子能解出 S5_8，所以这个 0/5 属于未定结果，见报告开头的勘误），因没有 CUDA 内核每步慢 2.6–9.4 倍。实验仅 5 个种子、模型很小，引用数字前请先读报告第 8 节的局限。

## Symmetry in Time: quaternion tracking, qubits and Lean / 时间中的对称性 (v0.3.0)

[This report](./reports/symmetry_in_time_20261201/ANALYSIS.md) (English and Chinese) analyses arXiv:2611.17162, "Symmetry in Time: A Representation Theory of Linear Recurrent Memory", against [hyperworld/stream.py](./hyperworld/stream.py) and a qubit dictionary. **It does not prove the Riemann Hypothesis and does not solve the paper's open problems** (decay and noise theory, the depth bound for continuum-valued lower layers, training the smallest memory). Each claim carries an evidence tag: Lean-checked, exact finite enumeration, measured, or only claimed by the paper.

- **Exact group toolkit** ([hyperworld/qtrack.py](./hyperworld/qtrack.py)): a single quaternion channel tracks A5 (120 reachable pairs, 0 bad) at every tested length; with a sign layer below it, S5 (240 triples, 0 bad). S5 is not a quotient of any finite SU(2) subgroup (this uses the classification of those subgroups as an outside fact). A commutative state cannot do better than about 2 % accuracy on A5 at length 64.
- **Qubit dictionary and noise horizon** ([hyperworld/qubit.py](./hyperworld/qubit.py)): a unit quaternion is a single-qubit gate; Clifford = binary octahedral group. The paper's telescoping bound gives a snapping horizon `T* = r/chord`; measured worst-case first failure is at most about 5 % above it. One quaternion channel is one qubit; multi-qubit algorithms are out of scope.
- **Lean 4** ([hyperworld_lean/HyperWorld/Tracking.lean](./hyperworld_lean/HyperWorld/Tracking.lean), core Lean, no Mathlib, no `sorry`, no `native_decide`): order-blindness of commutative channels, Q8/V4 tracking, soundness of the BFS certificate, and the noise bound in squared form over `Rat`. Not formalised: anything over ℝ, floats, the 2I/A5/S5 tables, learning, the depth bound.

Reproduce: `python run_symmetry_in_time.py` (add `--plots-only` to redraw figures), `python -m unittest discover -s tests`, `cd hyperworld_lean && lake build`.

中文：[报告](./reports/symmetry_in_time_20261201/ANALYSIS.md)（中英双语）分析 arXiv:2611.17162《Symmetry in Time》，并对照 `stream.py` 与量子比特字典。**本工作没有证明黎曼猜想，也没有解决论文留下的开放问题**（衰减与噪声理论、连续值下层的深度界、最小记忆的训练）。每条结论都标明证据等级：Lean 已验证、有限枚举精确、实测、仅论文声称。单个四元数通道可在所有测试长度上精确追踪 A5（120 个可达对，0 个错误），下方加符号层后追踪 S5（240 个三元组，0 个错误）；噪声视界 `T* = r/chord` 与最坏情形实测吻合（最多高出约 5%）；一个四元数通道只对应一个量子比特，多比特算法不在范围内。Lean 只证明了有限或有理数陈述（交换通道对顺序不敏感、Q8/V4 追踪、BFS 证书的可靠性、平方形式的噪声界），实数、浮点、2I/A5/S5 的表、学习与深度界均未形式化。

## Rust port / Rust 重构 (v0.4.0, branch `feature/rust-port`)

[This report](./reports/rust_port_20261202/REPORT.md) (English and Chinese, same Windows PC as the CUDA report) measures a Rust re-implementation in [rust/](./rust/): quaternion/octonion scans with hand-written backward passes, the exact finite-group / qubit toolkit of the Symmetry-in-Time analysis, and a CPU trainer for the A5 / S5 word problems. It lives on a branch and is not merged into `main`. The ByteLM, DASMind, BTEC and Lean parts are not ported.

- **Throughput (measured).** Training steps run 40–108× faster than the original PyTorch CPU path, but only 1.9–11.3× when Rust uses the same dataflow as PyTorch (`dense`); the rest comes from computing the readout and loss only at the last token, which gives identical loss and gradients and which PyTorch and the CUDA extension do not do. Against the CUDA extension with CUDA graphs, fused Rust is 1.96× / 1.09× faster at K=1 and 0.37× (slower) at K=32; on long scan primitives the CUDA extension is up to 25× faster. The octonion path (no CUDA kernel) is 57–84× the PyTorch CPU path. End-to-end A5 training takes about 19× less wall time (1.05 s vs 19.7 s for 5 seeds); the like-for-like e5 error-horizon experiment of the toolkit is 399× faster.
- **Correctness.** 37 Rust tests, `hw verify` (30 exact checks), 12 Python-vs-Rust parity tests (float64 loss equal to PyTorch's to 11 decimals, gradients to 1e-10 relative); full Python suite 87 tests.
- **No new capability.** A cross-check on S5_8 (20 seeds) found that the original Python protocol solves it in 3/20 seeds and Rust in 6/20 (p = 0.45), which corrects the earlier "S5 unsolved (0/5)" statement to a small-sample artefact.

Reproduce: `cd rust && cargo test --release && target/release/hw verify`; benchmarks: `python bench_rust_vs_python.py run` then `report`.

中文：[报告](./reports/rust_port_20261202/REPORT.md)（中英双语，与 CUDA 报告同一台 Windows 电脑）测量了 [rust/](./rust/) 中的 Rust 重写：带手写反向的四元数/八元数扫描、Symmetry in Time 分析用到的精确有限群/量子比特工具箱、以及 A5 / S5 词问题的 CPU 训练器。它在分支上，没有合并到 `main`；ByteLM、DASMind、BTEC 与 Lean 部分未移植。训练步比原 PyTorch CPU 路径快 40–108 倍，但与 PyTorch 数据流相同的 `dense` 版只有 1.9–11.3 倍，其余来自“只在最后一个 token 做读出与损失”这一算法捷径（损失与梯度完全一致，PyTorch 和 CUDA 扩展都没有走这条捷径）。对带 CUDA graph 的 CUDA 扩展，融合版 Rust 在 K=1 时快 1.96/1.09 倍，K=32 时慢（0.37 倍）；长序列扫描原语上 CUDA 扩展最多快 25 倍。八元数路径（无 CUDA 内核）是 PyTorch CPU 的 57–84 倍。A5 端到端训练墙钟快约 19 倍（5 个种子 1.05 s 对 19.7 s），工具箱中口径一致的 e5 误差视界实验快 399 倍。正确性：37 个 Rust 测试、`hw verify` 30 项、12 个 Python↔Rust 对照测试，Python 全套 87 个。**没有新能力**：S5_8 的 20 种子对照中，原 Python 协议解出 3/20、Rust 解出 6/20（p=0.45），这把此前“S5 未解（0/5）”更正为小样本假象。

## H2Q cell network / H2Q 细胞网络 (v0.5.0, branch `feature/h2q-cell`)

[This report](./reports/h2q_cell_20261202/REPORT.md) (English and Chinese, same Windows PC) analyses the author's [H2Q-Transformer](https://github.com/makai891124-prog/H2Q-Transformer), ports its core to Rust ([rust/src/h2q/](./rust/src/h2q/)), uses the two-stream reversible H2Q block as the single cell of a propagation network whose token mixer can be attention, an exact quaternion scan or a new Householder scan, and trains many isolated instances in parallel. It lives on a branch and is not merged into `main`.

- **Correctness.** The Rust port matches the **unmodified** original `main.py` in float64 (worst CE-gradient relative error 2.5e-11); `hw h2q-verify` runs 10 checks (finite differences, reversible = stored backward to 1.5e-14, parallel instances bit-identical to a single run, exact S5 tracking by the Householder scan); 47 Rust tests in all, 104 Python tests.
- **Throughput.** A reformulation of the original model that keeps its function (one einsum, weights materialised once per step, fused AdamW) trains **11.95× faster** on the GPU (89,628 vs 7,499 tok/s) at equal validation BPB; that is a software gain, not a better architecture. The Rust CPU path runs at about 3.5–4.0 k tok/s, **about 25× slower than that GPU path**. Isolated instances scale 4–6× (small cell) and 11.7–12.7× (word problems) from 1 to 24 instances, but only 1.95× at full model size.
- **Capability.** With attention as the mixer every variant stays at chance on the A5/S5 word problems; a quaternion scan learns A5, and a Householder scan solves S5 with 8 generators (0.799 ± 0.306 over 8 seeds; one run fails). S5 with 32 generators stays unsolved. **There is no language-modelling gain**: the scan mixers lose 0.38–0.57 BPB, and the Hamilton structure is a memory saving, not a quality gain (a parameter-matched dense network is better: 2.590 vs 2.914 BPB).
- **Scale (memory and speed of untrained networks).** One 16 GB GPU holds a width-6144 network in 5.4 GB (dense: 13.4 GB) and a 384-layer network with activation checkpointing in 6.3 GB; on the CPU, reversible activations cut peak memory 3.17× at depth 96.
- **Not claimed.** Nothing about the Riemann Hypothesis; no trained-at-scale quality result.

Reproduce: `cd rust && cargo test --release && target/release/hw h2q-verify`; the full command list is in the report and in [rust/README.md](./rust/README.md).

中文：[报告](./reports/h2q_cell_20261202/REPORT.md)（中英双语，同一台 Windows 电脑）分析了作者的 [H2Q-Transformer](https://github.com/makai891124-prog/H2Q-Transformer)，用 Rust 重构其核心（[rust/src/h2q/](./rust/src/h2q/)），以“双流可逆 H2Q 块”作为传播网络的单一细胞，其 token 混合器可选注意力、精确四元数扫描或新的 Householder 扫描，并并行训练多个相互隔离的实例。它在分支上，没有合并到 `main`。正确性：Rust 与**未修改**的原版 `main.py` 在 float64 下逐位对拍（梯度相对误差最大 2.5e-11）；`hw h2q-verify` 共 10 项（有限差分、可逆反向与存储反向一致到 1.5e-14、并行实例与单独运行逐位一致、Householder 扫描精确追踪 S5）；Rust 测试共 47 个，Python 测试 104 个。吞吐：保持函数不变的软件重写使原模型在 GPU 上快 **11.95 倍**（89,628 对 7,499 tok/s）、验证 BPB 相同，这是软件收益而非更好的架构；Rust CPU 约 3.5–4.0 k tok/s，**比该 GPU 路径慢约 25 倍**；实例并行从 1 到 24 个：小细胞 4–6 倍，词问题 11.7–12.7 倍，完整模型仅 1.95 倍。能力：注意力在 A5/S5 词问题上始终在随机水平；四元数扫描学会 A5；Householder 扫描在 8 个生成元的 S5 上得到 0.799 ± 0.306（8 个种子，一次失败）；32 个生成元的 S5 未解。**语言建模没有增益**：扫描混合器损失 0.38–0.57 BPB，哈密顿结构只省内存、不提升质量（等参数的稠密网络更好：2.590 对 2.914 BPB）。规模（只测未训练网络的显存与速度）：单张 16 GB 显卡上宽度 6144 的网络占 5.4 GB（稠密 13.4 GB），384 层用激活检查点占 6.3 GB；CPU 上可逆激活在深度 96 时内存降 3.17 倍。不声称：与黎曼猜想有关的任何内容、规模下的训练质量。


## Seven-Layer Unified Architecture & Scale Attribution Study / 七层统一架构与规模归因研究 (v0.6.0, branch `feature/das-unified-scale-study`)

[This report](./reports/unified_scale_20261202/REPORT.md) tests whether the capability limits found at small scale are caused by insufficient scale (using **Google Colab Tesla T4** and a local **RTX 4070 Ti SUPER** on the full 538 MB WikiText-103 corpus, $n \le 20$ Walsh–Fourier scaling, and $A_5/S_5$ state-tracking ladders), and delivers the P0–P4 seven-layer unified research system specified by the Strategic Master Plan ([`DAS_ARCHITECTURE.md`](./DAS_ARCHITECTURE.md), [`MODULE_INVENTORY.md`](./MODULE_INVENTORY.md), [`INTEGRATION_CONTRACT.md`](./INTEGRATION_CONTRACT.md), [`das_agi/unified/`](./das_agi/unified/), [`run_das_unified.py`](./run_das_unified.py)).

- **Scale attribution (measured on Colab T4 + RTX 4070 Ti SUPER):** On WikiText-103 (10.24M–32.77M fresh bytes, up to 38.66M params), the BPB deficit of Hamilton–Kronecker layers **widens with scale** (`+0.79` at 1.1M → `+1.26` to `+1.36` BPB at XL scale: 3.210 vs 1.949 / 1.851 test BPB; ~19% Hamilton symmetry, ~81% shared Kronecker bank). Decoupled dense-weight pure scans plateau at 3.58–3.59 BPB (`+1.46` BPB behind `Dense+Attn`), and un-gated `Dense+Both` degrades sharply at `T=512` (3.506 vs 2.441). On non-Abelian state tracking, scaling `S5_32` `hscan` with prefix supervision lifts in-distribution accuracy from 0.012 to **0.904** and mid-range `L=40..256` to **0.162**, while long-horizon `L=256..1000` remains at 0.016 due to reflection-error accumulation; pure dense Attention scaled up to 3.20M–3.72M params stays at pure chance on `L=256..1000` extrapolation (`TC^0` barrier). On real WikiText-103 next-byte bit prediction ($n=16$ bits), Walsh–Fourier OMP beats 1st-order linear by `+0.6` to `+6.5` points (`bit0` 0.650, `bit6` 0.823) but saturates at 62–82%.
- **Unified research system (tested):** Registers Spectral, HyperWorld ($Q_8/A_5/S_5/SE(3)$/Householder), BTEC, Lean 4 (`53` standard-axiom theorems, `0 sorry`), and DASMind proposal adapters behind `TaskSpec`, falsifiable `RepresentationRouter`, cross-backend parity (`numpy_f64` vs `torch_cpu_f64` `1.22e-15`, `hyperworld_cuda_f64` `8.88e-16`, `rust_f64` `0.0`), `EvaluationEngine`, immutable `EvidenceStore`, and human-gated `ControlledKnowledgeBase`. **114/114 Python tests**, **32/32 `local_validate`**, **30/30 `hw verify`**, **10/10 `hw h2q-verify`**, and **Lean 4 `lake build`** all pass.

中文：[综合分析报告](./reports/unified_scale_20261202/REPORT.md)在 **Google Colab Tesla T4** 与本地 **RTX 4070 Ti SUPER** 上使用完整 538 MB WikiText-103 语料、高维布尔/真实文本谱学习与 $A_5/S_5$ 状态跟踪阶梯验证“能力不足是否源于规模不足”，并按《战略与实施总纲 v1.0》落地 P0–P4 七层统一研究系统（[`DAS_ARCHITECTURE.md`](./DAS_ARCHITECTURE.md)、[`MODULE_INVENTORY.md`](./MODULE_INVENTORY.md)、[`INTEGRATION_CONTRACT.md`](./INTEGRATION_CONTRACT.md)、[`das_agi/unified/`](./das_agi/unified/)、[`run_das_unified.py`](./run_das_unified.py)）。结论明确分化：HKL 与纯/无门控扫描混合器的语言建模短板**并非规模不足**（随规模放大 HKL 相对 Dense 的差距从 +0.79 扩至 +1.36 BPB，去 HKL 混杂纯扫描停滞在 3.58 BPB）；纯稠密注意力扩至 3.20M–3.72M 参数后长程状态外推仍归零（$TC^0$ 壁垒）；`S5_32` 在逐前缀监督+扩至 1.17M 后分布内飙升至 0.904、中程外推达 0.162，但长程因近似反射漂移仍待离散吸附；真实 WikiText-103 字节位预测中 OMP 优于线性 +0.6~+6.5 点但在 62%–82% 饱和。统一系统全套验证通过：Python 114/114、`local_validate` 32/32、Rust `hw verify` 30/30 + `h2q-verify` 10/10、Lean 4 构建 53 定理零 `sorry`。
