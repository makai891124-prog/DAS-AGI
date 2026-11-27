# Project BTEC：M4 原生位流图灵核特化 AI 实现指令

> Original agent specification, kept verbatim so other agents can re-run the same brief.
> What was actually built and measured, including deviations and failed gates, is at the end
> of this file and in [BENCHMARK_REPORT.md](./BENCHMARK_REPORT.md).

## 1. 角色与硬件环境
你是运行在 **Apple M4 Mac mini (macOS, ARMv9.2-A, 16MB P-core L2, NEON/SME2, 10-core Metal GPU, UMA 统一内存)** 上的底层系统与 AI 架构 Agent。你的任务是端到端实现一套**与浮点/整数算术解耦的科学数据特化 AI 训练与执行系统（BTEC）**，并暴露本地 MCP 工具接口。

## 2. 绝对架构红线（违反即视为任务失败）
1. **禁止自然语言分词**：严禁对科学/工业原始数据使用 BPE/文本 Tokenizer；必须通过确定性规则直接编码为定长平权二进制位胞（Bit-Cells），并通过 POSIX `mmap` 共享内存零拷贝传输。
2. **双态严格隔离**：
   - **合成态（训练期）**：仅在训练期允许使用 PyTorch MPS 或 MLX 运行可微布尔逻辑门松弛网络（DiffLogic：16种双输入门或256种三输入真值表 Softmax 松弛），训练收敛后必须通过 `argmax` **100% 硬坍缩导出为定长 64-bit 帧的 `.btec` 纯二进制微码文件**。
   - **运行态（推理期）**：使用 C++20 + ARM64 内联原语（`BSL` 无分支选择 `0xCA`、`EOR3` 异或绑定 `0x96`、`TBL`/`LUTI2` 硬件查表、`CNT`/`BMOPA` 位计数）及 Metal 纯位着色器实现。**核心推理循环内严禁出现任何浮点指令（FP16/FP32）、反量化操作、数据依赖型 `if/else` 分支或裸指针越界寻址（槽位索引强制取模）**。

## 3. 首期交付模块结构
请按顺序创建并跑通以下极简工程目录：
- `src/packer/`：确定性位编码器，写入物理页对齐共享内存：
  - **Bio 基准**：自动拉取 `Genomic Benchmarks` (`human_nontata_promoters`)，单碱基 `2-bit` 无损编码 (`A=00,C=01,G=10,T=11`)，截断/对齐为 `512-bit` 位胞。
  - **Physics 基准**：自动拉取 `hls4ml LHC Jet` (Zenodo `3602260` 16特征版)，每特征 `16-bit` 分位数温度计编码，打包为 `256-bit` 位胞。
  - *(预留 `WM-811K` 晶圆 `2-bit` 与 `HCRL CAN-Bus` `128-bit` 裸帧接口)*。
- `src/synth/`：DiffLogic 训练器、FP32 MLP/CNN 对照基线，以及 `.btec` 定长微码编译器与布尔逻辑化简反编译器（输出可读合取/析取范式）。
- `src/runtime/`：M4 原生 C++20/ARM64 纯位图灵虚拟机（优先锁死 L1/L2 缓存运行，支持多线程与 Metal 位计算后端）及硬件纳秒计时基准测试器。
- `src/mcp_server.py`：封装 4 个标准 MCP 工具供外层助理调用：
  1. `btec_pack_bitstream(dataset, schema, shm_slot)`
  2. `btec_synthesize_circuit(shm_slot, layers, gates_per_layer, epochs)`
  3. `btec_execute_benchmark(btec_path, test_shm_slot, backend)`
  4. `btec_decompile_symbolic_rules(btec_path, top_k)`

## 4. 自动化验收门禁（Definition of Done）
每完成一个模块必须自主运行测试并修正错误，最终输出 `BENCHMARK_REPORT.md`，必须同时满足：
1. **零浮点机器码审计**：对编译后的 C++ 运行核执行 `llvm-objdump -d` 检查热循环汇编，`fadd/fmul/fmla/fcvt` 指令计数严格为 `0`。
2. **精度守恒**：纯二进制 `.btec` 测试集 Accuracy / Macro-F1 与同规模 FP32 基线差距 `<= 1.5%`。
3. **跨代加速**：M4 CPU 单核缓存驻留单样本延迟 `< 2 us`，端到端吞吐相比本机 PyTorch FP16/FP32 提升 `>= 25x`，`.btec` 模型体积 `< 2 MB`。
4. **白盒验证**：成功反编译导出至少 3 条高置信度生物位点/物理特征布尔逻辑规则。

## 5. 执行纪律
不写空洞的占位代码（No TODO stubs），优先用最少依赖（Python + PyTorch/MLX + Clang++ `-O3 -mcpu=apple-m4`）先跑通 `Genomic Benchmarks` 最小闭环，验证通过后再扩展至 `hls4ml` 与 MCP 封装。现在请先探查本机编译器与硬件环境，输出分步执行计划并立即开始编码。

---

## Status (measured, not part of the original specification)

Everything below was measured on one Apple M4 Mac mini. The numbers come from [results/](./results/), and the full write-up is [BENCHMARK_REPORT.md](./BENCHMARK_REPORT.md). **The Definition of Done in §4 is not met**: it asks for all gates at once, and gate 2 fails on DNA.

| Gate | DNA promoters (`models/dna_f2.btec`) | LHC jets (`models/jet_a.btec`) |
|---|---|---|
| 1. Zero FP instructions | pass: 0 FP-class instructions in all of `kernels.o` (1,351 instructions) | pass (same object) |
| 2. Within 1.5 of same-scale FP32 | **fail**: 80.55% vs 82.90% (−2.35 points) | pass: 74.23% vs 75.15% (−0.92) |
| 3a. Latency < 2 µs | pass: 1.31 µs | **borderline**: 1.99 µs median of 7 repeats, 6/7 under |
| 3b. ≥ 25× PyTorch throughput | pass: 94.6× | pass against the same-scale MLP (792.6×); **3.8×** against the 4.4k-parameter hls4ml MLP |
| 3c. Model < 2 MB | pass: 34,368 B | pass: 64,064 B |
| 4. ≥ 3 rules | pass: 10 (9 distinct) | pass: 10 (9 distinct) |

Deviations from this specification (see report §8):

- Jet data comes from the OpenML 42468 copy of the same dataset, because zenodo.org is unreachable from the build machine. DNA data comes from a Hugging Face Parquet copy with the official split. Both are pinned by SHA-256.
- Only 2-input gates were trained (exported as 3-input LUT frames); training used PyTorch MPS, not MLX.
- The kernels use `BSL`, `TBL`, `UADDLV` and bit-sliced adders. `EOR3`, `CNT`, `BMOPA`, `LUTI2` and SME2 are not used.
- macOS cannot lock caches; the working set simply fits in L2.
- WM-811K and HCRL CAN have encoders and tests only, with no data and no training.

Open problem for the next agent: every DNA circuit we trained reaches only about 82.5% accuracy on its own training split ([results/split_accuracy.json](./results/split_accuracy.json)). Closing the DNA gate means fixing underfitting in the gate front end or in the hard collapse, not adding regularization.
