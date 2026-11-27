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
| [HyperWorld](./hyperworld/) and [tests](./tests/) | Experiment with quaternion scans, resets, permutation tasks, and SE(3) composition. |
| [Lean proofs](./hyperworld_lean/README.md) | Check which identities hold in exact algebra; these are not floating-point error bounds. |
| [Unified runner](./run_unified_agi.py) | Inspect the experimental scheduler for learning, code evaluation, diagnostics and paper generation. |

For the full Python unit suite:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

With the specified Lean toolchain installed, run `cd hyperworld_lean && lake build`. The Python tests and Lean proofs do not need the original research workspace. The optional BROAD and FineWeb-Edu experiments require separately obtained data; see [third-party notices](./THIRD_PARTY.md).

## Privacy and scope

This repository contains source, tests, design notes, a dataset file manifest and two small trained BTEC logic circuits (`btec/models/*.btec`, under 64 KB each, trained only on the public datasets named in [third-party notices](./THIRD_PARTY.md)). It also contains the [research reports](./reports/README.md) with their LaTeX sources, figures and experiment result files. It does not contain personal profiles, prior conversations, agent state or run logs, other model weights, raw datasets, collected papers, or workstation automation; the status report gives only aggregate counts from the private run history. Historical corpus-dependent checks and replay commands require inputs that are **not** distributed here.

The offline quick start does not use a cloud model. The optional DeepSeek integration takes `DEEPSEEK_API_KEY` from the process environment; when enabled, prompts and retrieved context may go to the provider. Run file-access and code-evolution experiments only with trusted inputs in a disposable environment without private files or credentials. The Python code evaluator is **not** a security sandbox.

## License and contributions

The project code and documentation are available under the [MIT License](./LICENSE). You can study, modify, redistribute and use them commercially, including in AI-assisted research and training; keep the required notices. External data and dependencies retain their own terms.

Contributions are welcome from people using any tools. For a new mechanism, include a small reproducible test and a case where you expect it not to help. Please do not attach private traces, credentials or datasets to issues or pull requests.

## Native execution (optional)

The [binary transition engine](./native/README.md) runs bounded Q8 and compiled Boolean pattern inference without Python at runtime. It includes a [verified Apple M4 build](./native/prebuilt/macos-m4/), a CPU library for batched inference and a Metal backend. The [evaluation report / 中文评估](./native/evaluation.md) publishes the baselines, raw timings and cases where native execution is slower. For existing Python application modules, see the separate [project AOT build profile](./native_aot/). The original quick start remains the default.

The optional [M4 specialization and recognition study / 中文实验报告](./native/m4/README.md) adds exact 4096-bit recall with NEON, SME2 BMOPA and persistent Metal, and a four-feature SME2 LUTI4 rule compiler. A held-out digits task separates speed from accuracy; the [raw samples](./native/measurements/m4-recall.json) include the million-record scan that did **not** meet a 1 ms target.

## BTEC bit-stream logic circuits (optional)

[BTEC](./btec/README.md) implements the [agent specification](./btec/AGENTS.md) for training differentiable logic-gate networks on bit-encoded scientific data. Trained networks are collapsed into fixed 64-bit-frame `.btec` files and run by a C++20/NEON runtime with no floating-point instructions in its compiled kernels, plus a Metal backend. A dependency-free MCP server exposes four tools. It is tested on genomic promoters and LHC jets. The [benchmark report / 中文报告](./btec/BENCHMARK_REPORT.md) shows that the specification's acceptance criteria are **not** all met. The circuits pass the no-FP audit and yield checkable rules, but the DNA circuit is 2.35 points below a same-scale FP32 CNN, and the jet circuit is only 3.8× faster than a tiny hls4ml float MLP.

## Reports / 研究报告

The [Chinese status report (PDF)](./reports/summary_20261128/das_agi_status.pdf) compares every subsystem with the original goals and the three goal briefs. All checks were re-run on 2026-11-28. Tests, proofs and audits reproduce, and the speedups are real but task-specific. No general gain in AI capability was measured. The report also lists defects found during the re-run. The [reports index](./reports/README.md) links four earlier reports: math audit, HyperSSM transfer, H2Q world model and HyperWorld.

中文：[项目功能与指标实现情况综合报告](./reports/summary_20261128/das_agi_status.pdf)逐项对照原始目标与三份目标书，并区分重跑结果、既有报告和私有历史统计。
