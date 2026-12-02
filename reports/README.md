# Reports / 研究报告

These reports were written in Chinese, except the CUDA/hypercomplex, Symmetry-in-Time, Rust-port and H2Q-cell reports, which are bilingual. All measurements were taken on one Apple M4 Mac mini (16 GiB, macOS), except `cuda_hypercomplex_20261130`, `symmetry_in_time_20261201`, `rust_port_20261202` and `h2q_cell_20261202`, which were measured on a Windows PC with an NVIDIA RTX 4070 Ti SUPER (16 GB). Numbers from the two machines are not comparable. Each PDF is a snapshot. Its `.tex` source and result files are kept next to it. The reports list failed and untested targets next to the passing ones; read those sections before reusing a number.

以下报告除 CUDA/超复数、Symmetry-in-Time、Rust 重构与 H2Q 细胞报告（中英双语）外均为中文，数字都来自同一台 Apple M4 Mac mini（16 GiB，macOS）；`cuda_hypercomplex_20261130`、`symmetry_in_time_20261201`、`rust_port_20261202` 与 `h2q_cell_20261202` 则来自一台 Windows + NVIDIA RTX 4070 Ti SUPER（16 GB）的电脑，两台机器的数字不可直接比较。每份 PDF 是当时的快照，旁边附有 `.tex` 源文件和结果文件。各报告都同时写明通过、未达成和未测试的目标；引用数字前请先读对应章节。

| Report / 报告 | Scope / 内容 | Main result / 主要结论 |
|---|---|---|
| [unified_scale_20261202](./unified_scale_20261202/REPORT.md) | Scale-bottleneck attribution on Google Colab Tesla T4 + local RTX 4070 Ti SUPER (538 MB WikiText-103, spectral $n \le 20$, $A_5/S_5$ state-tracking) & P0–P4 seven-layer unified architecture realization (branch `feature/das-unified-scale-study`, Markdown, 中文 + EN) / Google Colab T4 与本地 4070 Ti SUPER 规模归因实验 + 战略总纲 P0–P4 七层统一架构构造报告 | **Scale vs architecture verdict:** HKL byte-LM deficit **widens** with scale (`+0.79` at 1.1M → `+1.26/+1.36` BPB at XL 32.8M tok; ~19% Hamilton, ~81% shared Kronecker bank); decoupled dense pure scans plateau at 3.58–3.59 BPB (`+1.46` worse than `Dense+Attn`), un-gated `both` collapses at `T=512` (3.51 vs 2.44). `S5_32` `hscan` + prefix supervision scales in-dist `0.012 → 0.904` and val `0.162`, while long-horizon (`256..1000`) decays to 0.016 from reflection drift; dense Attention up to 3.72M stays at chance on extrapolation (`TC^0`). Real WT-103 next-byte bit OMP beats linear by +0.6–6.5 pts but saturates at 62–82%. **Unified system:** 7-layer runtime (`das_agi/unified/`), 5 adapters, 4-backend parity (`≤1.2e-15` f64), 114/114 Python tests, 32/32 `local_validate`, 30/30 + 10/10 Rust verify, Lean 4 53 theorems / 0 `sorry`, human-gated knowledge updates. / HKL 与纯/无门控扫描语言建模短板随规模扩大而非缩小；纯注意力 3.72M 长程状态外推仍归零（$TC^0$）；`S5_32` 前缀监督+扩至 1.17M 分布内达 0.904、中程 0.162，长程受反射漂移限制；真实文本位预测 OMP 局部占优但非全局稀疏。七层统一系统与 P0–P4 全部落地通过全套测试与 Lean 4 验证。 |
| [h2q_cell_20261202](./h2q_cell_20261202/REPORT.md) | The core of the author's H2Q-Transformer ported to Rust and used as the single cell of a scan-propagating network, with parallel instance training and a scale study (branch `feature/h2q-cell`, Markdown, EN + 中文) / 把 H2Q-Transformer 的核心用 Rust 重构，作为扫描传播网络的单一细胞，并行实例训练与规模测量 | Rust port matches the unmodified original to 2.5e-11 (f64 goldens; `h2q-verify` h1–h10). A software reformulation trains the original model 11.95× faster on the GPU (89,628 vs 7,499 tok/s) at equal BPB; Rust CPU is ~25× slower than that GPU path. The original attention has a layout defect (16-token receptive field) that happens to help byte-LM. **No language-model gain** (scan mixers lose 0.38–0.57 BPB; the structured layer is not better than a parameter-matched dense one). **New state tracking:** a Householder-scan cell solves S5_8 (0.799 ± 0.306 over 8 seeds; attention stays at chance). 24 isolated instances run 11.7–12.7× faster than sequential on word problems (bit-identical to a single run), 4–6× on a small cell, 1.95× at full size. Scale: width 6144 in 5.4 GB (dense 13.4 GB), 384 layers with checkpointing, reversible CPU activations 3.17× smaller at depth 96. Untrained-scale measurements only; nothing about Riemann. / Rust 与原版逐位对拍（f64，2.5e-11）；软件重写使原模型在 GPU 上快 11.95 倍且 BPB 相同；Rust CPU 比该 GPU 路径慢约 25 倍；**语言模型没有增益**；**新的状态跟踪能力**：Householder 扫描细胞在 8 个种子上解 S5_8（0.799 ± 0.306，注意力在随机水平）；24 个实例并行：词问题快 11.7–12.7 倍（与单独运行逐位一致）、小细胞 4–6 倍、完整模型 1.95 倍；规模：宽度 6144 仅 5.4 GB，384 层用检查点，CPU 可逆激活在深度 96 时内存降 3.17 倍；规模结果只测显存与速度，未做训练质量；与黎曼猜想无关。 |
| [rust_port_20261202](./rust_port_20261202/REPORT.md) | Rust re-implementation of the HyperWorld kernels, the exact group/qubit toolkit and an A5/S5 trainer (branch `feature/rust-port`), measured against PyTorch CPU/GPU and the CUDA extension on the same Windows PC (Markdown, EN + 中文) / HyperWorld 内核、精确群/量子比特工具箱与 A5/S5 训练器的 Rust 重构，对照 PyTorch CPU/GPU 与 CUDA 扩展 | Training steps 40–108× the original CPU path, of which only 1.9–11.3× is the language (the rest is computing the readout only at the last token); vs the CUDA extension + graph 1.96×/1.09× faster at K=1 and 0.37× at K=32, up to 25× slower on long scans; octonions 57–84× the PyTorch CPU path; end-to-end A5 ≈ 19× less wall time; exact e5 experiment 399×; 37 Rust + 12 parity tests pass. No new capability; the S5 cross-check (3/20 vs 6/20 seeds, p = 0.45) corrects the CUDA report's "S5 unsolved (0/5)" to a small-sample artefact. / 训练步比原 CPU 路径快 40–108 倍，其中语言本身只有 1.9–11.3 倍；对 CUDA 扩展+graph，K=1 快 1.96/1.09 倍、K=32 慢（0.37 倍）、长扫描最多慢 25 倍；八元数是 PyTorch CPU 的 57–84 倍；A5 端到端快约 19 倍；精确 e5 实验快 399 倍。无新能力；S5 对照（3/20 对 6/20，p=0.45）把 CUDA 报告的“S5 未解（0/5）”更正为小样本假象。 |
| [symmetry_in_time_20261201](./symmetry_in_time_20261201/ANALYSIS.md) | Analysis of arXiv:2611.17162 "Symmetry in Time" with quaternion tracking, a qubit dictionary, noise horizon, and Lean 4 proofs of the finite statements (Markdown, EN + 中文) / 对论文的分析：四元数追踪、量子比特对照、噪声视界、有限陈述的 Lean 4 证明 | The paper's finite claims check out: one quaternion channel tracks A5 (120 reachable pairs) and, with a sign layer below, S5 (240 triples), at all lengths, and S5 cannot be a quotient of any finite SU(2) subgroup. The telescoping noise bound holds in squared form (Lean) and is tight in the worst case (first failure 79/40/20/10 vs bound 76.5/38.3/19.1/9.6). Not solved: the paper's open problems, and nothing here concerns the Riemann Hypothesis. / 论文的有限结论成立；平方形式的噪声界已用 Lean 证明，最坏情形下是紧的；论文的开放问题未解决，与黎曼猜想无关。 |
| [cuda_hypercomplex_20261130](./cuda_hypercomplex_20261130/REPORT.md) | HyperWorld fused CUDA kernels, quaternion/PHM/octonion weight layers, two-sided SO(4) and an octonion substrate, on an RTX 4070 Ti SUPER (Markdown, EN + 中文) / 融合 CUDA 内核、四元数与八元数权重层、双侧 SO(4)、八元数底座 | Training steps 1.9–6.1× faster than PyTorch on the same GPU (3.1–5.8× with CUDA graphs), loss difference ≤ 0.0011; 35–108× over the original CPU path. Hypercomplex weights save 43–51 % of parameters at a small, detectable accuracy loss and no new capability; SO(4) and octonion substrates match the quaternion model on A5 and did not solve S5 in 5 seeds (inconclusive; see the erratum in the report); the octonion product scan is invalid (non-associative) and needs an 8×8 matrix scan. / 训练步快 1.9–6.1 倍（graph 下 3.1–5.8 倍）；超复数权重省 43%–51% 参数但略有精度损失、无新能力；SO(4) 与八元数在 A5 上持平，S5 的 5 个种子未解出（未定，见报告勘误）；八元数乘积扫描因非结合性不成立。 |
| [dasmind_prune_20261129](./dasmind_prune_20261129/dasmind_prune_report.pdf) | DASMind pruning, activation sparsity, speculative decoding and M4 (NEON/SME) acceleration on Ternary-Bonsai 1.7B/4B/8B / 剪枝、激活稀疏、投机解码与 M4 加速实验 | FFN activation sparsity (`ffn:up:0.5`) changes quick/GSM8K scores by −2.7 to +1.7 points but decode is only 1.05–1.08× faster; depth pruning costs up to 15.7 GSM8K points on 1.7B. Lossless: kernel v1 (multi-token forwards 7–14 % faster), 8-thread default (decode 6–9 %), prompt lookup 1.5–1.8× on repetitive tasks, 8B with a 1.7B draft 1.08–1.10×; 63/63 speculative runs identical to greedy. SME ternary GEMM beats NEON only at ≥16 tokens. / FFN 激活稀疏最多损失 2.7 个百分点但只快 5%–8%；深度剪枝使 1.7B 的 GSM8K 最多降 15.7 个百分点；剪枝不能提升能力；无损加速来自内核 v1、8 线程默认值、提示查找与 8B 跨模型投机；SME 只在 16 token 以上快于 NEON。 |
| [dasmind_20261128](./dasmind_20261128/dasmind_report.pdf) | DASMind: local ternary LLM kernel, throughput, long-term memory and the installable chat app / 本地三值大模型内核、吞吐加速与长期记忆应用 | 1.7B decode 130.9 tok/s, 13 % above llama.cpp CPU and 9 % above its Metal backend; 16 streams 294 tok/s. The 8B model is 4 % behind llama.cpp CPU. Prefill is 2.7× slower than Metal. Memory recall@4 is 100 % for same-wording queries with 50k distractors but 7.5 % for paraphrases. Speed only; no capability gain measured. / 1.7B 解码比 llama.cpp CPU 快 13%、比 Metal 快 9%；8B 比 llama.cpp CPU 慢 4%；预填充比 Metal 慢 2.7 倍；原词记忆召回高、换说法召回低；只提速，未测能力提升。 |
| [summary_20261128](./summary_20261128/das_agi_status.pdf) | Status of every subsystem against the original goals and the three goal briefs; all checks re-run on 2026-11-28 / 全项目功能与指标实现情况综合报告 | Tests, proofs and audits reproduce; speed gains are real but task-specific; no measured general AI capability gain. Lists five defects found during the re-run. / 测试、证明与审计均可复现；加速真实但依赖任务；没有测得通用 AI 能力提升；列出重跑中新发现的五处缺陷。 |
| [math_audit_20261127](./math_audit_20261127/das_math_audit.pdf) | Order memory and spectral learning / 顺序记忆与谱学习数学审计 | Length-12 words: Clifford readout 4096/4096, best XOR 2080/4096. |
| [hyperssm_transfer_20261127](./hyperssm_transfer_20261127/hyperssm_das.pdf) | HyperSSM transfer, $A_5$ extrapolation, BROAD orientation / HyperSSM 迁移与 BROAD 姿态 | 4,608 predictions identical to upstream; $A_5$ mean 92.12 % over 3 seeds; BROAD 2 s median error 1.19°/1.59°. |
| [h2q_world_20261127](./h2q_world_20261127/h2q_world.pdf) | Quaternion world model, 160 test trajectories / 四元数世界模型 | 32-step angle error 65.26° → 54.44° with residual memory, but an untrained cosine nearest neighbour reaches 32.25°. |
| [hyperworld_20261127](./hyperworld_20261127/hyperworld.pdf) | Quaternion kernel, group tasks, SE(3), streaming byte model, Lean / 四元数内核、群任务、SE(3)、流式字节模型 | 672-parameter model solves $A_5$ length extrapolation on 3/3 seeds where 25k–76k-parameter baselines reach only 1–7 %; the streaming byte model target is not met. |

Related reports in the source tree / 源码目录中的相关报告: [native/evaluation.md](../native/evaluation.md), [native/m4/README.md](../native/m4/README.md), [native_aot/RESULTS.md](../native_aot/RESULTS.md), [btec/BENCHMARK_REPORT.md](../btec/BENCHMARK_REPORT.md).

## Not included / 未包含的文件

The following inputs to replay commands in the PDFs are **not** distributed. Re-run the training entry points to regenerate them, or obtain the data from the source named in [THIRD_PARTY.md](../THIRD_PARTY.md).

- `h2q_world_20261127/s*.npz`: frozen predictor weights for `run_h2q_world.py --replay`. Run `python3 run_h2q_world.py <new_dir>` to retrain.
- `hyperssm_transfer_20261127/bundle/`: locally trained parameters, samples and logs. Regenerate with `python3 run_hyperssm_transfer.py --upstream <pinned HyperSSM checkout> --out <new_dir>`.
- `hyperssm_transfer_20261127/broad_inputs/`: two BROAD HDF5 files (CC BY 4.0).
- `hyperworld_20261127/results/se3_dq_seed0.pt`: a local SE(3) checkpoint.

The private run history, paper corpus, logs and state used for the history figures in the summary report are not included either. The report gives only aggregate counts from them. Local paths in `hyperworld_20261127/results/se3_log.txt` are replaced with `./` and `<python>/`.

PDF 中部分重放命令所需的冻结权重、本地训练产物和第三方 BROAD 数据未随仓库发布，可按上述方法重新生成或自行获取。综合报告中的历史统计只给出私有运行记录的聚合计数，原始日志、语料与状态不公开。

## Rebuild the summary report / 重建综合报告

From the repository root, with matplotlib, [tectonic](https://tectonic-typesetting.github.io/) and a CJK font installed:

```sh
cd reports/summary_20261128
python3 make_figures.py
tectonic -X compile das_agi_status.tex
```

All plotted numbers come from [metrics.json](./summary_20261128/metrics.json), which records the command or source report for each value. The report marks each claim with an evidence level: A means re-run on 2026-11-28, B means taken from an earlier report, and C means an aggregate of private history that cannot be re-checked from this repository.

## Rebuild the DASMind report / 重建 DASMind 报告

```sh
cd reports/dasmind_20261128
python3 make_figures.py
tectonic -X compile dasmind_report.tex
```

The figures are drawn from the raw benchmark files in [data/](./dasmind_20261128/data/) and from [metrics.json](./dasmind_20261128/metrics.json). The latter holds only the values that have no raw file: the first memory design, the PyTorch fp32 diagnosis, installer timings and vendor claims. Model paths in the llama.cpp JSON files are shortened to `~/`. Section 10 of the report lists the commands that regenerate each data file.

## Rebuild the pruning report / 重建剪枝报告

```sh
cd reports/dasmind_prune_20261129
python3 make_figures.py && python3 make_tables.py
tectonic -X compile dasmind_prune_report.tex
```

All tables and figures are generated from the result files in [data/](./dasmind_prune_20261129/data/). The reproduction section of the report lists the benchmark commands that produce each file; evaluation datasets, model weights and calibration caches stay in `~/.dasmind` and are not distributed.
