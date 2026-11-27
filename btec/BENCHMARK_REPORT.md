# BTEC 基准报告：位流逻辑电路在 Apple M4 上能否通过四项门禁？

**2026-11-28 · Apple M4 Mac mini（Mac16,10），4 个性能核 + 6 个能效核，16 GiB 统一内存；macOS 27.2.1，Apple clang 21，Python 3.12.2，PyTorch 2.9.1（MPS）。**

**结论：未达到 [AGENTS.md](./AGENTS.md) 第 4 节"必须同时满足"的验收定义。** 门禁 1（零浮点机器码）和门禁 4（白盒规则）在两个任务上都通过。基因组任务的门禁 3 通过，但门禁 2 未通过：`.btec` 电路比同规模 FP32 模型低 2.35 个百分点，限值为 1.5。粒子喷注任务的门禁 2 对同规模 FP32 模型通过（差 0.92 个百分点）。它的门禁 3 只部分通过：单样本延迟落在 2 µs 边界上；面对只有 4,389 个参数的 hls4ml 浮点 MLP，吞吐只快 3.81 倍（要求 25 倍），且电路更大、准确率更低。

> **English summary.** BTEC trains DiffLogic gate networks on bit-encoded genomic and jet-physics data. It hard-collapses them into 64-bit-frame `.btec` files and runs them with an FP-free C++20/NEON runtime and a Metal backend on an Apple M4.
>
> - **Gate 1 (no FP instructions in the compiled kernels) and gate 4 (≥3 high-confidence rules) pass on both tasks.**
> - **DNA:** gate 2 **fails**; the circuit is 2.35 pp below a same-scale FP32 CNN (limit 1.5). Gate 3 **passes**: 1.31 µs, 94.6× PyTorch's best throughput, 34 KB.
> - **Jets:** gate 2 passes against a same-scale FP32 MLP (−0.92 pp). Gate 3 is **partial**: latency is 1.99–2.02 µs against a 2 µs limit. Against the tiny hls4ml float MLP, throughput is only 3.8×, and BTEC is both larger and 2.3 pp less accurate.
>
> All numbers come from the scripts in [experiments/](./experiments/) and the JSON files in [results/](./results/).

## 1. 门禁总览

| 门禁（AGENTS.md §4） | 基因组 `dna_f2`（human_nontata_promoters） | 粒子喷注 `jet_a`（hls4ml LHC jets，5 类） |
|---|---|---|
| 1. 运行核 `fadd/fmul/fmla/fcvt` = 0 | **通过**：同一个 `kernels.o`，所有函数的任意浮点指令都为 0 | **通过**（与左栏同一个目标文件） |
| 2. 与同规模 FP32 差距 ≤ 1.5% | **未通过**：80.55% 对 82.90%，差 2.35 个百分点；Macro-F1 差 2.43 | **通过**：74.23% 对 75.15%，差 0.92；F1 差 0.88。另比 hls4ml 浮点 MLP 低 2.30 |
| 3a. 单核单样本延迟 < 2 µs | **通过**：1.31 µs；7 次重复中位数 1.33 µs，7/7 低于 2 µs | **边界**：基准运行 2.016 µs；重复中位数 1.989 µs，6/7 低于 2 µs |
| 3b. 吞吐 ≥ PyTorch 的 25 倍 | **通过**：同规模模型 94.6 倍，GBCNN 32.8 倍 | 同规模模型 792.6 倍；**hls4ml MLP 只有 3.81 倍** |
| 3c. `.btec` < 2 MB | **通过**：34,368 B | **通过**：64,064 B |
| 4. ≥ 3 条高置信度规则 | **通过**：10/10，测试集上互不相同的触发集合 9 个 | **通过**：10/10，互不相同的触发集合 9 个 |

"差距 ≤ 1.5%"按绝对百分点或相对百分比解读，结论都不变：基因组的相对差距为 2.83%，喷注为 1.22%。

## 2. 系统做了什么

1. **确定性位编码（[src/packer/](./src/packer/)），不用分词器。**
   - DNA 每个碱基 2 位（A=00，C=01，G=10，T=11）。251 bp 序列补零到 512 位的位胞；测试集中有 1 个非 ACGT 符号，写作 `00` 并计数。
   - 喷注每个特征用 16 级温度计码，阈值是训练集的分位数，16 个特征共 256 位。
   - WM-811K 晶圆（每格 2 位）和 HCRL CAN 帧（128 位）只有编码器和单元测试，没有下载数据，也没有训练。
   - 位胞写入头部 16 KiB、按页对齐的 POSIX 共享内存槽或 `.bits` 文件，C++ 运行时用 `mmap` 读取。
   - [pack_slabs.py](./experiments/pack_slabs.py) 重复打包后，载荷的 SHA-256 不变。
2. **训练态（[src/synth/](./src/synth/)）。**
   - DiffLogic 在 16 种双输入门上做 softmax 松弛，在 PyTorch MPS 上训练（Petersen 等，2022）。
   - 基因组模型的前端是卷积门树：32 个核，深 3 层，感受野 8 个碱基。之后是按 16 碱基窗口、步长 8 的 OR 池化，接全连接门层 [2048, 1024]，最后是按类分组的计票。
   - 用验证集选出最好的轮次，`argmax` 硬坍缩后写成 `.btec` v2。每帧 64 位：`op[63:62] | LUT8[61:54] | A | B | C`。双输入门存为第三输入别名化的三输入 LUT。
3. **运行态（[src/runtime/](./src/runtime/)）。**
   - **单样本路径**：任意三输入 LUT 用 7 条 `BSL` 组成的 Shannon 选择树求值，交错的 DNA 位平面用 `TBL` 拆分，计票用 `UADDLV` 字节和。
   - **批量路径**：64 行转置成位切片，每个门一次处理 64 行；计票编译成位切片加法器。
   - 还有多线程和 Metal 后端。所有槽索引都与"2 的幂容量 − 1"取与。
   - 测试检查 Python 参照求值器与 C++ 后端逐行一致，包括随机程序。
4. **MCP（[src/mcp_server.py](./src/mcp_server.py)）。** 无第三方依赖的 stdio 服务器，提供 AGENTS.md 要求的 4 个工具。官方 `mcp` 2.3.0 Python 客户端协商到协议 2025-06-18，4 个工具调用的 `isError` 都为 false，未知工具被拒绝，共享内存槽已释放。记录见 [results/mcp_client_check.json](./results/mcp_client_check.json)。

## 3. 门禁 1：零浮点机器码

[audit.py](./src/runtime/audit.py) 用 `xcrun llvm-objdump -d` 反汇编 `build/kernels.o`，按基础助记符分类：`fadd.4s` 记作 `fadd`。它统计四类指定指令，以及包括 `fmov`、`scvtf`、`fcmp` 在内的所有浮点类指令。Metal 着色器源码还要另外扫描 `float`/`half` 等标记。结果见 [results/audit.json](./results/audit.json)：

| 热函数 | 指令数 | 浮点类指令 | BSL/BIT/BIF | TBL | 条件分支 |
|---|---:|---:|---:|---:|---:|
| `single_scores` | 502 | 0 | 14 | 20 | 28 |
| `single_predict` | 38 | 0 | 0 | 0 | 3 |
| `net_block` | 467 | 0 | 14 | 0 | 22 |
| `net_block_counts` | 92 | 0 | 0 | 0 | 10 |
| `transpose64` | 220 | 0 | 0 | 0 | 5 |

- **范围是整个目标文件，不只是热循环。** `kernels.o` 有 9 个函数、1,351 条指令，浮点类指令为 0；Metal 着色器没有浮点标记；`gate1_pass: true`。
- **审计脚本只计数，不证明分支与数据无关。** 读汇编确认，这些条件分支只依赖循环计数、行数和模型计划，不依赖样本位。
- **审计过程中发现并修复了两个问题。**
  1. `vaddlvq_u8` 内建函数被编译成 `uaddlv h0` 加 `fmov w, s0`，`fmov` 是一次浮点寄存器搬运。现改为内联汇编 `uaddlv` 加 `umov`。
  2. Apple 的 `llvm-objdump` 会打印 `fadd.4s` 这类后缀，原来的正则表达式漏掉了带后缀的向量浮点指令。现在按基础助记符分类。回归测试 `test_audit_detects_vector_fp` 编译一个 `vaddq_f32`，要求审计能报出它。
- **浮点不出现在推理核里，但不是整个程序都没有浮点。**
  - `loader.o` 里有 28 条浮点类指令，分布在 4 个函数中，全部来自 `std::unordered_map` 的负载因子计算，只在加载模型时运行。
  - `main.o` 里有 2 条 `fmov`，属于基准程序。
  - 训练使用 PyTorch FP32。
- **指令书列出的原语没有全部用上。**
  - `BSL` 和 `TBL` 用了。
  - `EOR3` 和 `CNT` 没有生成：XOR 类门走通用 LUT 选择树，计票用 `UADDLV` 或位切片加法器。
  - `LUTI2`、`BMOPA` 和 SME2 没有使用。BTEC 的门是逐个不同的 LUT，用统一的选择树就可以无分支求值，不必按门类型分派。

## 4. 门禁 2：精度

模型和轮次都只按验证集选择，测试集只评估一次。基因组测试集 n = 9,034，验证集是训练集中按种子划出的 10%（n = 2,709）。喷注按种子把 830,000 行分为 70/10/20，测试集 n = 166,000。

**基因组：human_nontata_promoters**

| 模型 | 测试准确率 | 测试 Macro-F1 | 参数 / 帧 | 体积 |
|---|---:|---:|---:|---:|
| **`dna_f2` `.btec`（最终）** | **80.55%** | **80.45%** | 4,288 帧 | 34,368 B |
| `convmirror_dna_b` FP32（同规模：相同感受野、池化、隐藏宽度，输入是同样 2 个位平面） | 82.90% | 82.89% | 4,134,434 | 16.5 MB |
| `gbcnn_onehot` FP32（Genomic Benchmarks 参考 CNN 结构，one-hot 输入） | 85.20% | 85.18% | 54,614 | 218 KB |
| `convmirror_dna_a` FP32 | 82.47% | 82.46% | 1,446,298 | 5.8 MB |
| `mlp_bits` FP32（512 位直接输入 MLP） | 78.70% | 78.53% | 1,051,138 | 4.2 MB |

- 要通过门禁 2，`.btec` 至少需要 81.40%。
- 2.35 个百分点约为单模型测试标准误（0.42 个百分点）的 5.6 倍，不是抽样噪声。
- Genomic Benchmarks 论文表 2 报告的 CNN 为 84.6%（PyTorch）和 86.5%（TensorFlow），本文复现的 85.20% 与之一致。

**电路没有过拟合，而是欠拟合**（[results/split_accuracy.json](./results/split_accuracy.json)）。用原生批量后端在三个划分上评估同一硬电路：

| 电路 | 训练 | 验证 | 测试 |
|---|---:|---:|---:|
| `dna_f2` | 82.38% | 81.76% | 80.55% |
| `dna_g`（门数 3.4 倍） | 82.49% | 81.73% | 80.89% |
| `dna_b` / `dna_f1` / `dna_f3` / `dna_f4` | 82.51 / 82.46 / 81.62 / 80.84% | 81.21 / 81.21 / 81.40 / 80.55% | 80.36 / 80.33 / 80.58 / 79.85% |
| `jet_a` | 74.50% | 74.47% | 74.23% |

- 所有 DNA 电路在自己的训练集上都止于 82.5% 左右；全连接层加宽到 [8192, 4096]、核数翻倍也没有改变这一点。
- 因此差距不来自过拟合，也不来自全连接宽度。较可能的瓶颈是固定 3 层门树加 OR 池化的前端，或硬坍缩本身。本次没有区分这两者。
- 早期会话记录写过"训练准确率约 0.915、过拟合"。这个说法对最终电路不成立，已据此更正。

**喷注：hls4ml LHC jets，16 个高层特征**

| 模型 | 测试准确率 | 测试 Macro-F1 | 参数 / 帧 | 体积 |
|---|---:|---:|---:|---:|
| **`jet_a` `.btec`（最终）** | **74.23%** | **74.53%** | 8,000 帧 | 64,064 B |
| `mlp_therm_2000x2000x2000x2000` FP32（同规模，同样 256 个温度计位） | 75.15% | 75.41% | 12,530,005 | 50.1 MB |
| `hls4ml_mlp_float` FP32（16-64-32-32-5，标准化浮点特征） | 76.53% | 76.75% | 4,389 | 17.6 KB |

文献上下文取自 DWN 论文（Bacellar 等，ICML 2024）表 1 的 JSC 准确率：

- hls4ml：76.2%
- LogicNets：71.8%
- PolyLUT / NeuraLUT：约 72% / 75%
- DWN：71.1–76.3%

这些工作的数据划分与本文不同，不能逐项直接比较。同规模 MLP 吃同样的温度计位只到 75.15%，说明 16 级量化本身也有代价。不过它和 hls4ml MLP 的结构不同，这一推断不是受控对照。

## 5. 门禁 3：延迟、吞吐、体积

**延迟的测量方式**
- 使用 `build/btec_run`，单线程，QoS 设为 `USER_INTERACTIVE`（macOS 不能把线程绑定到核心）。
- 计时器是 `clock_gettime_nsec_np(CLOCK_UPTIME_RAW)`。先预热 2,000 次。
- 每次调用完成一整个样本：读入打包好的位胞，跑完整个电路，计票，取 argmax。
- `stream_rows` 依次轮换测试集各行，`hot_same_row` 反复用同一行。
- 测试数据都能留在 16 MB 的 P 簇 L2 里：DNA 9,034 × 64 B = 578 KB，喷注 166,000 × 32 B = 5.3 MB。
- 重复测量见 [latency_repeats.py](./experiments/latency_repeats.py)：每个模型 7 轮，每轮 200 万次调用。

| 电路 | 单路径运算数 | 基准运行 stream / hot | 7 次重复的 stream 中位数（最小–最大） | < 2 µs |
|---|---:|---:|---:|---:|
| `dna_f2` | 98 + 745 + 1,154 | 1,315.0 / 1,310.3 ns | 1,333.7 ns（1,315.7–1,519.7） | 7/7 |
| `jet_a` | 4,059 个标量门 | 2,016.1 / 2,026.9 ns | 1,988.8 ns（1,971.0–2,061.9）；hot 1,974.9（1,960.9–1,982.7） | 6/7；hot 7/7 |
| `dna_g`（容量探针） | — | — | 3,968.4 ns（3,950.6–4,034.7） | 0/7 |

- 喷注电路约 0.49 ns 求一个门，延迟正好落在 2 µs 边界：余量不到 1%，记录在案的基准运行是 2.016 µs。因此判为"未稳定满足"。
- DNA 延迟呈双峰，在 1.31 µs 和 1.52 µs 两处聚集，可能与后台负载或核心调度有关，没有进一步隔离。

**吞吐和体积**
- 测量脚本：[bench.py](./experiments/bench.py)；结果：[results/bench_dna.json](./results/bench_dna.json) 和 [results/bench_jets.json](./results/bench_jets.json)。
- BTEC 的行/秒包含 `mmap` 读入位胞、位转置和 argmax。
- PyTorch 预先准备好特征张量，不计编码时间，取 3 次中的最好值，覆盖：
  - CPU FP32：4 线程，以及 1 线程；
  - MPS FP32 和 FP16；
  - 批大小 256、4096 和 65536；
  - 主机常驻输入和设备常驻输入。
- 设备常驻输入不计主机到设备的复制，对 PyTorch 有利。
- 所有 BTEC 后端的预测逐行一致：两个任务的 `matches_first` 都为真，即每个后端的整列预测与第一个后端相同。MCP 检查中，结果也与 Python 参照求值器一致。

| 行/秒 | DNA | 喷注 |
|---|---:|---:|
| BTEC `single`（1 线程，逐样本） | 0.76 M | 0.51 M |
| BTEC `single-mt` | 4.03 M | 2.95 M |
| **BTEC `batch`（全部 10 核，位切片）** | **26.49 M** | **97.30 M** |
| BTEC `batch`，1 线程 | 4.51 M | 18.13 M |
| BTEC Metal | 6.54 M | 28.09 M |

| 对照（PyTorch 最快配置） | PyTorch 行/秒 | BTEC 倍数：最快 / 主机输入 / 单核 | 延迟倍数（相对 CPU FP32 批 1 的 p50） | FP32 体积 / `.btec` |
|---|---:|---:|---:|---:|
| `convmirror_dna_b`，MPS FP16 批 4096 | 279,946 | **94.6×** / 97.3× / 553× | 154.9×（203.6 µs） | 481× |
| `gbcnn_onehot`，MPS FP16 批 65536 | 807,474 | **32.8×** / 35.8× / 471× | 117.9×（155.1 µs） | 6.36× |
| `mlp_therm_2000×4`，MPS FP16 批 4096 | 122,761 | **792.6×** / 814.4× / 281× | 361.7×（729.3 µs） | 782× |
| `hls4ml_mlp_float`，MPS FP16 批 65536 | 25,545,901 | **3.81×** / 4.53× / **0.95×** | 8.47×（17.1 µs） | **0.27×** |

- **Metal 在两个任务上都比 CPU 批量路径慢**：DNA 是后者的 25%，喷注是 29%。本次没有剖析 Metal 的瓶颈。
- **巨大的倍数来自对照模型本身很大。** 对照是 4 百万到 1 千万参数的同规模浮点模型时，BTEC 快两三个数量级。对照换成 4,389 参数的 hls4ml MLP 后：
  - 多核只快 3.8 倍；
  - 单核还略慢；
  - `.btec` 反而大 3.65 倍；
  - 准确率低 2.3 个百分点。

  这一点不应被"792 倍"掩盖。

## 6. 门禁 4：白盒规则

- 运行 [rules.py](./experiments/rules.py)，它走的是 MCP 工具 `btec_decompile_symbolic_rules` 的同一条代码路径。
- **每条规则是部署电路里的一个计票门**：它触发就给某一类加一票。用 Quine–McCluskey 把它在叶子上的真值表化成精确的最小 DNF/CNF，`dnf`/`cnf` 字段保留精确逻辑。
- 可读形式会去掉在合法编码下不可能触发的项：自相矛盾的温度计区间，以及常真核的否定。单元测试 `test_thermometer_rule_drops_impossible_term` 覆盖这一化简。
- 规则在验证集上排序，在测试集上判定置信度。**判据事先固定：** 支持度 ≥ 1%，提升度 ≥ 1.25，Fisher 精确检验 p < 1e-6。
- 结果见 [results/rules_dna.json](./results/rules_dna.json) 和 [results/rules_jets.json](./results/rules_jets.json)。两个任务都是前 10 条全部达标；每个任务各有一对规则在测试集上触发完全相同的行，因此互不相同的规则各为 9 条。

**DNA 规则（测试集）**
- 记号说明：
  - `motif{+o:模式} in bases [a,b)` 表示学到的卷积门核在锚点 a–b 之间任一处触发；
  - 模式用 IUPAC 码，从锚点偏移 o 开始：M = A/C，K = G/T，Y = C/T，R = A/G，N = 任意。
  - 序列长 251 bp，窗口以碱基位置计。

| 类别 | 可读规则 | 触发 / 命中 | 置信度 | 提升度 | Fisher p |
|---|---|---:|---:|---:|---:|
| promoter | `motif{+0:MGNNNNNK} in bases [56,72) AND NOT motif{+0:TK} in bases [104,120)` | 1,218 / 965 | 0.792 | 1.456 | 1.9e-83 |
| negative | `NOT motif{+0:YNNNNNCG\|+5:KCG\|+0:YNNNNNTT\|+5:KTT} in bases [184,200) AND motif{+0:AYY} in bases [152,168)` | 1,631 / 1,076 | 0.660 | 1.447 | 7.6e-75 |
| negative | `NOT motif{+2:CNNNNG} in bases [208,224) AND motif{+0:YANRNNNR\|+0:YANNKNNR} in bases [72,88)` | 1,400 / 942 | 0.673 | 1.476 | 8.2e-71 |

几条"非启动子"规则都以某些含 CG 的模式**不出现**为条件，这与启动子区域 CpG 富集的已知现象方向一致。但同一个核也匹配含 TT 的模式，所以这只是待检验的假设，本文不作为生物学发现。

**喷注规则（测试集，基础率约 20%/类）**

| 类别 | 可读规则 | 触发 | 置信度 | 提升度 |
|---|---|---:|---:|---:|
| Z | `c1_b2_mmdt <= 0.008488 AND mass_mmdt > 89.78` | 20,638 | 0.879 | 4.39 |
| W | `c1_b1_mmdt <= 0.04618 AND c1_b2_mmdt > 0.004778 AND mass_mmdt <= 83.99 AND multiplicity <= 53` | 22,959 | 0.863 | 4.27 |
| top | `c1_b2_mmdt > 0.02312 AND m2_b2_mmdt > 0.03098` | 17,115 | 0.882 | 4.34 |
| top | `c1_b1_mmdt > 0.0813 AND c1_b2_mmdt > 2.584e-05 AND d2_b1_mmdt <= 1.498 AND m2_b2_mmdt > 0.05257` | 10,532 | 0.903 | 4.45 |

- 喷注规则的 Fisher p 在双精度下下溢为 0。
- 物理上可以对照：
  - Z 规则的修剪喷注质量阈值 89.78 GeV 接近 Z 玻色子质量 91.2 GeV；
  - W 规则的上限 83.99 GeV 接近 W 质量 80.4 GeV；
  - top 规则依赖对多叉结构敏感的能量关联函数比值（C1、M2）。
- 阈值是训练集分位数，不是拟合出来的质量。这些对应关系只说明电路在用合理的物理量，不能当成新的物理结论。

## 7. 这能带来 AI 能力的提升吗？

不能说能力提升。BTEC 带来的是**同等任务上的效率和可审查性**：

- **效率**：对大模型有两三个数量级的吞吐优势，体积小 481–782 倍，单样本延迟在 2 µs 左右。
- **可审查性**：每个计票门都能化成可检验的布尔式。
- **代价是准确率**：DNA 比同规模 CNN 低 2.35 个百分点，比 54k 参数的参考 CNN 低 4.65 个百分点。
- **优势会缩小**：对手换成精心设计的小型浮点模型时，效率优势缩到个位数倍甚至消失。

本实验没有测试泛化、推理、迁移或开放任务，任何"更智能"的说法都没有证据支持。

## 8. 与 AGENTS.md 的偏差

| 指令要求 | 实际做法 | 原因 |
|---|---|---|
| 从 Zenodo 3602260 拉取喷注数据 | 使用 OpenML 42468 的同一数据集 Parquet 副本（16 个高层特征，830,000 行），并固定 SHA-256 | 本机访问不到 zenodo.org |
| DNA 用 Genomic Benchmarks 下载器 | 使用 Hugging Face 上的 Parquet 副本，固定 SHA-256，保留官方训练/测试划分 | 下载更稳定 |
| 16 种双输入门或 256 种三输入真值表 | 16 种双输入门，导出为第三输入别名化的三输入 LUT 帧 | 两者都在指令允许范围内 |
| MLX 或 PyTorch MPS | PyTorch MPS | 指令允许 |
| `EOR3`、`CNT`/`BMOPA`、`LUTI2` | 只用 `BSL` 和 `TBL`，计票用 `UADDLV` 或位切片加法器 | 见第 3 节 |
| 锁死 L1/L2 缓存 | 没有显式锁定（macOS 不提供此接口）；工作集小于 L2，并设置交互 QoS | 平台限制 |
| WM-811K、HCRL CAN 接口 | 编码器加单元测试，没有数据，没有训练 | 指令只要求预留 |

## 9. 没有奏效的尝试

- **Gumbel 噪声 1.0 加 4 碱基平移增强（sweep 2）。** `dna_e1` 测试 74.4%，`dna_e2` 66.0%，中途停止，模型已删除。
- **Gumbel 0.3（`dna_f4`）。** 测试 79.85%，比不加噪声更差。"Mind the Gap"（Yousefi 等，2025）报告 Gumbel 噪声加直通估计能缩小离散化差距；本文只加了噪声，没有实现其完整方法。
- **余弦学习率、权重 EMA、2 碱基平移、换种子（sweep 3）。** 测试结果都在 79.85–80.58% 之间。验证集标准误约 0.74 个百分点，这些配置之间的差异大多在噪声以内。按验证集选出 `dna_f2`（验证 81.76%）；`dna_f3` 的测试略高（80.58%），但验证较低，没有选它。
- **加大容量（`dna_g`）。** 64 个核、全连接 [8192, 4096]、14,720 帧：测试 80.89%，验证 81.73%，不比 `dna_f2` 好。延迟 3.97 µs，同时违反门禁 3。
- **Metal 后端。** 两个任务都慢于 CPU 位切片批量路径。

## 10. 复现

```sh
cd btec
make && python3 src/runtime/audit.py > results/audit.json   # 门禁 1
python3 -m unittest discover -s tests                    # 17 个测试
python3 experiments/pack_slabs.py dna jets               # 下载、校验 SHA-256、打包
python3 experiments/train_difflogic.py dna2b512 "$(python3 -c 'import json;print(json.dumps([json.load(open("results/difflogic_dna_f2.json"))["spec"]]))')"
python3 experiments/train_difflogic.py jet16x16t256 "$(python3 -c 'import json;print(json.dumps([json.load(open("results/difflogic_jet_a.json"))["spec"]]))')"
python3 experiments/baselines.py dna
python3 experiments/baselines.py jets --fc 2000,2000,2000,2000
python3 experiments/bench.py dna  --btec runs/dna_f2.btec --torch convmirror_dna_b,gbcnn_onehot
python3 experiments/bench.py jets --btec runs/jet_a.btec  --torch mlp_therm_2000x2000x2000x2000,hls4ml_mlp_float
python3 experiments/latency_repeats.py runs/dna_f2.btec:data/slabs/dna_test.bits runs/jet_a.btec:data/slabs/jet_test.bits
python3 experiments/split_accuracy.py models/dna_f2.btec:dna models/jet_a.btec:jet
python3 experiments/rules.py dna runs/dna_f2.btec && python3 experiments/rules.py jets runs/jet_a.btec
```

- 训练好的电路已提交在 [models/](./models/)，SHA-256 与 `runs/` 中的文件相同，可以跳过训练直接运行。
- 重新训练受 MPS 非确定性影响，结果可能有小幅差异。
- 训练耗时：`dna_f2` 878 s，`jet_a` 2,098 s。

## 11. 局限

- **只有一台机器、一次会话。** 测量时后台有桌面程序（编辑器、代理工具），1 分钟负载约 2.2–4.0。延迟的双峰和喷注延迟的边界结果，都可能随负载变化。
- **对照只有 PyTorch eager。** Core ML、Accelerate 或手写 NEON 的浮点实现可能更快，尤其是 hls4ml 这种小 MLP。
- **CPU 线程数不同。** BTEC 批量路径用全部 10 核，PyTorch CPU 用 4 线程；单核倍数单独列出。
- **数据划分。** 验证集划分和喷注 70/10/20 划分由本文按种子生成，与文献不同。
- **规则只描述单个计票门。** 它们不等于整个分类器的决策。
- **硬坍缩已核实一致，DNA 欠拟合原因未定位。** 坍缩前后的一致性已由参照求值器和 C++ 后端逐行核对，但前端结构和硬坍缩各自对 DNA 欠拟合贡献多少，尚未分离。

## 参考文献

- F. Petersen, C. Borgelt, H. Kuehne, O. Deussen. Deep Differentiable Logic Gate Networks. NeurIPS 2022. arXiv:2210.08277.
- F. Petersen, H. Kuehne, C. Borgelt, J. Welzel 等. Convolutional Differentiable Logic Gate Networks. NeurIPS 2024. arXiv:2411.04732.
- S. Yousefi, A. Plesner, T. Aczel, R. Wattenhofer. Mind the Gap: Removing the Discretization Gap in Differentiable Logic Gate Networks. arXiv:2506.07500, 2025.
- A. T. L. Bacellar, Z. Susskind, M. Breternitz, E. John 等. Differentiable Weightless Neural Networks. ICML 2024. arXiv:2410.11112.
- Y. Umuroglu, Y. Akhauri, N. J. Fraser, M. Blott. LogicNets: Co-Designed Neural Networks and Circuits for Extreme-Throughput Applications. FPL 2020. arXiv:2004.03021.
- K. Grešová, V. Martinek, D. Čechák, P. Šimeček, P. Alexiou. Genomic benchmarks: a collection of datasets for genomic sequence classification. BMC Genomic Data 24:25, 2023. doi:10.1186/s12863-023-01123-8.
- J. Duarte 等. Fast inference of deep neural networks in FPGAs for particle physics. JINST 13 P07027, 2018.
- M. Pierini, J. M. Duarte, N. Tran, M. Freytsis. HLS4ML LHC Jet dataset (150 particles). Zenodo 3602260, 2020. CC BY 4.0.
