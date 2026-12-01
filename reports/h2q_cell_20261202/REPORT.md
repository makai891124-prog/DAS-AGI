# The H2Q core as the cell of a propagation network: Rust port, parallel instances, scale — what is real and what is not
# 以 H2Q 核心作为传播网络的单一细胞：Rust 重构、并行实例训练、规模——哪些是真的，哪些不是

Date / 日期: 2026-12-02 · Branch / 分支: `feature/h2q-cell` · Release / 版本: `v0.5.0-h2q-cell` · License: MIT
Source analysed / 分析对象: <https://github.com/makai891124-prog/H2Q-Transformer> (`main.py`, MIT)

All numbers were measured on **one Windows machine: Intel Core i7-14650HX (8 P + 8 E cores, 24 hardware threads), 31.6 GB RAM, NVIDIA GeForce RTX 4070 Ti SUPER (16 GB)**, the machine of the two previous reports ([cuda_hypercomplex_20261130](../cuda_hypercomplex_20261130/REPORT.md), [rust_port_20261202](../rust_port_20261202/REPORT.md)). Tables are copied from [results/tables.md](./results/tables.md), which `tools/h2q_report_tables.py` generates from the raw JSON in [results/](./results/); figures are in [figures/](./figures/).

下列数字均在**同一台 Windows 机器**上测得（i7-14650HX，8 性能核 + 8 能效核，24 线程；RTX 4070 Ti SUPER 16 GB），与前两份报告同机。表格取自 [results/tables.md](./results/tables.md)（由 `tools/h2q_report_tables.py` 从 [results/](./results/) 的原始 JSON 生成），图在 [figures/](./figures/)。

Evidence tags / 证据标记: **[meas]** measured on this machine · **[test]** checked by an automated test or `hw h2q-verify` · **[exact]** exact computation · **[infer]** an inference, not measured.

---

## 0. Summary / 摘要

| Question / 问题 | Answer / 结论 |
|---|---|
| What is the H2Q core, and is it worth anything? | A Hamilton–Kronecker layer (HKL) `W = Σ_r H_r ⊗ B_r` inside a two-stream reversible block. It cuts the **parameters** of a layer ~9.9× (1.13 M vs 11.15 M at dim 768) but **not the FLOPs** (the product is as large as a dense matrix). At equal parameter count a plain dense network is better (val BPB 2.590 vs 2.914) [meas]. The value is **memory** at large width and depth, not accuracy. / HKL 把一层的**参数量**压缩约 9.9 倍，但**不减少计算量**；等参数量时普通稠密网络更好（2.590 对 2.914 BPB）。价值在大宽度/大深度下的**显存**，不在精度。 |
| Did reading the original find defects? | Yes. `QuaternionAttention` reshapes `(B,T,H,·)` to `(B,H,T,·)` **without a transpose**, so every "head" is a block of T/H = 16 consecutive tokens (tokens only see their own block; proved by perturbation probes and `h5`). It is still causal, but its receptive field is 16 tokens, not 128. The "fixed" layout is **worse** at byte-LM (3.184 vs 2.914 BPB) [meas]. / 有：注意力头划分缺少转置，每个"头"只是 16 个连续 token 的块，仍因果但感受野只有 16；"修正"后的布局在字节语言模型上反而更差。 |
| Throughput of the original code | A reformulation that keeps the model function identical (one einsum, materialise W once per step, batched matmuls, fused AdamW) trains at **89,628 tok/s vs 7,499 tok/s for the unmodified `main.py` (11.95×)** and 13.6× the same model in our harness, at equal validation BPB (3.634–3.650 over four equal-model runs) [meas]. / 保持模型函数不变的重写：89,628 对 7,499 tok/s（11.95 倍），验证 BPB 相同。 |
| Rust core | An exact Rust port of the original (f64 goldens made by the **unmodified** `main.py`: worst CE-gradient relative error **2.5e-11** [test]), with a reversible-activation mode, scan mixers and a parallel-instance trainer. On CPU it runs at ~3.5–4.0 k tok/s, **about 25× slower than the GPU path** and ~0.47× the unmodified `main.py` on the GPU [meas]. It is not a speed-up over the GPU; it is exact, memory-light and runs without a GPU. / 精确的 Rust 移植（f64 对拍原版 `main.py`，梯度相对误差 2.5e-11）；CPU 约 3.5–4.0 k tok/s，比 GPU 路径慢约 25 倍，不是加速，而是精确、省内存、无需 GPU。 |
| Cell → propagation network: new capability? | **Yes, for state tracking, and only there.** With attention as the token mixer, every variant stays at chance on the A5 / S5 word problems (5 attention variants, up to 677 k parameters, test accuracy 0.007–0.018 vs chance 0.008 on S5 / 0.017 on A5). Replacing the mixer by a quaternion scan lets the cell learn A5 and extrapolate to length 1000 in most runs (A5_2 `qscan`: 0.92, 0.98, 0.28; A5_32 `both`: 0.976 ± 0.002); a **Householder scan** (products of gated reflections, new to this code base; the idea follows DeltaProduct, arXiv:2502.10297) solves **S5_8 with 0.799 ± 0.306 over 8 seeds** (7 of 8 runs ≥ 0.79, one failure at 0.01) [meas]. S5_32 stays unsolved (0.010), A5_32 with hscan is mixed (0.463), and the combined `qhscan` is unstable [meas]. / 有，但只在状态跟踪上：注意力在 A5/S5 上始终在随机水平；四元数扫描能解 A5；**Householder 扫描**在 8 个种子上解 S5_8（0.799 ± 0.306，一次失败）；S5_32 未解，A5_32 不稳定。 |
| Does it help language modelling? | **No.** Every scan mixer costs 0.38–0.57 BPB (3.566–3.754 vs 3.184 for attention in the same layout) [meas]. / 没有：每种扫描混合器都损失 0.38–0.57 BPB。 |
| Parallel instance training | One thread per instance beats one large thread pool: **4.0–6.0×** aggregate tokens/s for 24 instances vs 1 instance on a small cell, **only 1.95×** at full model size [meas]. On the word problems with equal work per instance, 24 instances run **11.7× (qscan) and 12.7× (hscan)** faster than 24 runs in sequence, with **bit-identical** parameters to the instance running alone (fingerprints equal; `h9`) [meas][test]. Selection on independent validation words picks, out of 24 seeds of which 7 solve S5 (8 generators), one network with 1.000 accuracy on fresh words in 48 s wall; seed 0 alone fails [meas]. / 一实例一线程胜过一个大线程池：小细胞 4.0–6.0 倍，完整模型仅 1.95 倍；词问题 11.7–12.7 倍，并与单独运行逐位一致；用独立验证集从 24 个种子（其中 7 个能解 S5）中挑出一个 1.000 精度的网络（48 s），而种子 0 单独运行失败。 |
| Local scale | One 16 GB GPU: a **width-6144** network with **4.9 M** parameters trains at 5.4 GB vs 13.4 GB for the dense network of the same width (684 M parameters, 139× more) [meas]. **384 layers** (20.8 M parameters) run with checkpointing at 6.3 GB / 2.0 s per step; without it the same model reaches 16.4 GB and thrashes (11.1 s per step) [meas]. On CPU, reversible activations cut peak memory **3.17×** at depth 96 for 0.2–7 % time [meas]; scan mixers keep **flat throughput from T = 128 to T = 32768** (T = 32768 is even ~19 % higher for qscan), where the (naive, O(T²)) Rust attention is 45× slower at T = 8192 [meas]. Speed at large width gains only 1.09× [meas]. / 本地规模：单张 16 GB 显卡上宽度 6144 的网络仅 490 万参数、5.4 GB（同宽稠密 6.84 亿参数、13.4 GB）；384 层用检查点 6.3 GB；CPU 上可逆激活在深度 96 时内存降 3.17 倍、时间代价 0.2–7%；扫描混合器 T 从 128 到 32768 吞吐持平，而朴素 Rust 注意力在 T=8192 时慢 45 倍。大宽度下速度只快 1.09 倍。 |
| Not claimed | No RH or other unproved mathematics; no language-model gain; no GPU-vs-CPU speed claim for Rust; no quality-at-scale result (the width and depth sweeps measure memory and speed, not trained quality). / 不声称：任何未证明的数学命题；语言模型增益；Rust 相对 GPU 的速度优势；规模下的训练质量。 |

The honest one-line summary: **the H2Q core is a memory-efficient, exactly reproducible, reversible cell; used as the unit of a scan-propagating network it gives real new state-tracking ability (S5_8) that attention does not, parallel instance training makes that ability cheap to find, and none of this improves language modelling.**

一句话：**H2Q 核心是一个省显存、可精确复现、可逆的细胞；以它为单元并用扫描传播，得到注意力没有的状态跟踪能力（S5_8），并行实例训练使这种能力便宜地被找到；但语言建模没有任何提升。**

---

## 1. Environment and method / 环境与方法

| Item | Value |
|---|---|
| CPU | Intel Core i7-14650HX, 24 hardware threads (`hw info`) |
| GPU | RTX 4070 Ti SUPER 16 GB (shared with the desktop session), torch 2.5.1+cu121, Python 3.10 |
| Rust | rustc 1.100.1, edition 2024, `opt-level=3`, fat LTO; deps `rayon`, `matrixmultiply`, `libm`, `serde(_json)`; portable x86-64 build |
| Data | WikiText-2 raw bytes (vocab 256) for language modelling; A5 / S5 word problems for state tracking |

**Rules of measurement / 测量规则.** (1) Timing runs were done **one job at a time on an idle machine**; the language-model ablation (45 runs) ran concurrently with other jobs, so its ms/step column is contaminated and **not used** — speed comes only from the clean `torch_*.json` and `rust_*.json`. Accuracy and BPB do not depend on timing. (2) The word-problem accuracies use 128 fresh words per length (a "solved" instance has ≥ 127/128 correct at length 512); an earlier pass with 16 words was discarded because its resolution (1/16) is too coarse for a 0.99 threshold. (3) Single-seed training outcomes are never asserted as hard test thresholds; tests check exactness (goldens, finite differences, determinism), not accuracy. (4) `ms/step` of the torch **scale** sweep is a mean over 20–40 steps (12 for depth ≥ 192): good to about ±5–10 %; its memory columns are exact.

---

## 2. The H2Q-Transformer core, read closely / 对 H2Q 核心的细读

Original configuration: dim 768 split into two streams of 384, factor 32, rank 8, depth 12, sequence 128, batch 24, 8 heads, byte vocabulary 256, AdamW lr 6e-4, loss = CE + 0.01·axiom_lambda·(orthogonality penalty on the `B_r` factors); all BPB here are **pure cross-entropy** on held-out bytes, without the penalty.

| Part | What it is | Verified fact |
|---|---|---|
| **HKL** | `y = (Σ_r H_r ⊗ B_r) x + b` on one stream. `H_r` is the real 4s×4s left-multiplication matrix of an s×s quaternion matrix (a bank **shared by all layers**), `B_r` is an orthogonally initialised 32×32 per-layer factor. This is exactly a parameterised hypercomplex multiplication (PHM) layer (Zhang et al., arXiv:2102.08597) with Hamilton-structured `A_i`. | 1,127,968 parameters vs 11,154,688 for dense layers of the same shape (9.9×) [test h1][meas]. The product is a full D×D matrix, so FLOPs ≈ dense [infer, supported by §10.1: structured and dense are within 1.09× in speed at dim 6144]. |
| **Two-stream block** | `y1 = x1 + F(x2)`, `y2 = x2 + G(y1)` | Exactly invertible: inputs are recomputed from outputs, so activations need not be stored. The reversible backward equals the stored backward to **1.5e-14** (`h3`) [test]. |
| **Quaternion attention** | q/k/v from HKL, adjacent-4-tuple unit normalisation (the "gate"), causal softmax | **Layout defect**: `reshape(B,H,T,-1)` of a `(B,T,H,·)` tensor, no transpose. Receptive field per head = a block of T/H = 16 tokens; channels play the role of tokens inside the head. Causal in real time. Probed on the original code (`run_h2q_probe_receptive.py`) and proved in `h5` [meas][test]. |
| Token mixing | **only** that attention | Everything else is position-wise, so the only way tokens interact is the 16-token block attention above. |

The "gate" variants, free (unstructured) H, per-layer banks, and the rank were ablated in §9.

---

## 3. What was built / 构建内容

| Component | Where | Content |
|---|---|---|
| Torch reference + fast reformulation | [hyperworld/h2q.py](../../hyperworld/h2q.py) | parameter-compatible with the original `state_dict` (`load_original_state`); switchable `linear` (einsum/dense), `structure` (hamilton/free/dense), `layout` (orig/heads), `gate`, shared bank; mixers `attn`, `qscan` (exact quaternion scan, CUDA kernel from the earlier release), `both`, `hscan` (Householder scan), `qhscan`; memory-saving checkpointing |
| Rust cell | [rust/src/h2q/](../../rust/src/h2q/) | `gemm` (matrixmultiply micro-kernels tiled over rayon), `ops` (LayerNorm, GELU, quaternion gate, attention, CE and their adjoints), `model` (`H2Q<f32/f64>`, hand-written backward, stored/reversible modes), `scanmix` (quaternion scan), `hscan` (Householder scan), `train` (byte LM), `words` (A5/S5 trainer with curriculum), `parallel` (isolated instances, private rayon pool each), `bench`, `verify` |
| CLI | `hw h2q-verify`, `h2q-bench`, `h2q-par-bench`, `h2q-train`, `h2q-words` | see [rust/README.md](../../rust/README.md) |
| Goldens | [rust/tests/data/](../../rust/tests/data/) h2q_golden_a..f | a, b: the **original** `main.py` in f64; c–f: the torch cell network (quaternion / Householder scan, with and without gate) |
| Torch cell experiments | [run_h2q_cell.py](../../run_h2q_cell.py), [run_h2q_train.py](../../run_h2q_train.py), [tools/](../../tools/) | A5/S5 length-extrapolation protocol of the earlier release; byte-LM harness; benchmarks; aggregators |

**The cell, and the propagation network built from it.** One *cell* is one H2Q two-stream reversible block whose token mixer is selectable. The *network* is a stack of cells; information propagates **along depth** through the coupled streams and **along time** through the mixer's state (attention: a 16-token block; `qscan`: the running product of unit quaternions `p_t = a_t…a_1`, state on S³; `hscan`: a product of K = 4 gated Householder reflections of R⁴ per channel, state in O(4)). The scans are associative, so they are exact for any length and cost O(T).

---

## 4. Correctness / 正确性 [test]

`hw h2q-verify` (10 checks, 3.5 s) and `cargo test --release` (13 + 10 + 13 + 11 tests) pass on Ubuntu and Windows CI.

| Check | What it establishes | Result |
|---|---|---|
| h1 | parameter table | 1,127,968 parameters in 197 tensors |
| h2 | analytic gradients vs central finite differences (f64), 30 variants | 5,580 parameters, worst error 0.045 of tolerance |
| h3 | reversible backward == stored backward | 9 variants, max relative 1.5e-14 |
| h4 | **parity with the original `main.py`** (f64 goldens produced by the unmodified code) | worst CE-gradient relative error **2.5e-11** (f64), 9.0e-5 (f32); 6 cases × 2 memory modes |
| h5 | causality and receptive field of both head layouts | original layout: positions see only their T/H block; fixed layout: causal, full receptive field |
| h6 | determinism | bit-identical loss and gradient over two runs |
| h7 | quaternion / Householder cell variants vs finite differences | 16 variants, 2,800 parameters, worst 0.036 of tolerance |
| h8 | scan state stays on the unit sphere; position-free reach | `‖q‖−1` ≤ 5.7e-10 (f64) / 8.8e-6 (f32) over 4,096 steps; a position-free model runs at length 30 > seq 6 |
| h9 | **parallel instances are isolated** | 3 quaternion-scan instances and 2 Householder+curriculum instances in parallel == alone, bit for bit; also bit-identical across 1 vs 2 threads per instance; the length curriculum advances with the early-stop test off |
| h10 | exact S5 tracking by the Householder scan | hand-set reflections visit **120 of 120** elements on a 4,096-token word; state equals the independent product to 1.6e-13; closed gate = identity |

Python: 104 tests (17 for the H2Q module, including that checkpointing changes memory but **not the loss or gradients**, for dense, both, qscan and hscan).

---

## 5. Throughput of the original model on the GPU / 原模型在 GPU 上的吞吐 [meas]

![stages](./figures/torch_stages.png)

| configuration (1,127,968 parameters) | ms/step | tokens/s | peak VRAM GB | val BPB (400 steps) |
|---|---|---|---|---|
| `main.py` unmodified (original code, original attention layout) | 409.7 | 7,499 | 0.46 | - |
| same model in our harness (the original `main.py` classes imported unchanged) | 467.0 | 6,578 | 0.46 | 3.634 |
| `hyperworld.h2q`, original dataflow (two einsums per HKL), Hamilton matrix by one gather, SDPA attention | 130.6 | 23,518 | 2.20 | 3.650 |
| + materialise W once per step, batched dense matmuls | 56.5 | 54,385 | 0.68 | 3.647 |
| + fused AdamW (= the `fast` path, original layout) | 34.3 | 89,628 | 0.68 | 3.650 |
| same, fixed (`heads`) attention layout | 34.3 | 89,578 | 0.66 | 3.872 |

**What the 12× is, honestly.** It is a software gain (the original rebuilds `H_r` from 16 slices and 4 concatenations in every HKL call, evaluates each layer as two einsums with an (R,N,S,f) intermediate, writes attention with an explicit softmax and uses the default AdamW), at **unchanged model function and BPB**. It is not an architectural speed-up: attributing 89,628 tok/s to the FLOPs of an 11.15 M-parameter dense network gives ≈ 6 TFLOP/s on this GPU (6·N·tok/s) [infer]. The fixed attention layout is as fast but worse at byte-LM (3.872 vs 3.650 at 400 steps; 3.184 vs 2.914 at 2000 steps, §9).

The Rust CPU port on the same configuration: **3,532 tok/s** over 400 steps (val BPB 3.653 vs 3.634–3.650 for torch; the Rust path has no dropout, the torch runs use the original's 0.1, so the BPB values are close but not the same protocol) with 328 MB peak RSS [meas]; `h2q-bench` gives 3,980–4,000 tok/s for the step alone. That is ≈ 25× below the GPU path [meas] and ≈ 236–266 GFLOP/s (6·N·tok/s at 3,532–3,982 tok/s) [infer]. `RUSTFLAGS="-C target-cpu=native"` gave **no gain** (4,006 / 3,982 → 3,784 / 3,607 tok/s; interim measurement, not archived in `results/`) — consistent with `matrixmultiply` selecting its AVX/FMA kernel at run time [infer].

### Token mixers on the GPU (torch, fp16, fused AdamW, 200 steps)

| mixer | T=128 B=24 tok/s | VRAM GB | params M | T=1024 B=8 tok/s | VRAM GB | params M |
|---|---|---|---|---|---|---|
| attn_heads (SDPA) | 103,873 | 0.66 | 1.13 | 203,113 | 1.48 | 1.82 |
| qscan_cuda | 82,599 | 0.51 | 1.30 | 226,942 | 1.14 | 1.99 |
| both_cuda | 59,944 | 0.74 | 1.61 | 163,960 | 1.69 | 2.30 |
| qscan_torch | 34,014 | 0.66 | 1.30 | 73,213 | 1.67 | 1.99 |
| both_torch | 29,298 | 0.87 | 1.61 | 62,246 | 2.22 | 2.30 |
| hscan_torch | 37,070 | 0.93 | 2.05 | 44,095 | 2.46 | 2.05 |

The CUDA quaternion scan is 0.80× the fused-attention path at T = 128 and **1.12× at T = 1024** (with less memory); the Householder scan has no CUDA kernel yet (torch implementation; 2.2× slower than the CUDA quaternion scan at T = 128 and 5.1× at T = 1024) — a stated limit, not a result.

---

## 6. The Rust cell on CPU: parallel instances, sequence length, memory / Rust 细胞在 CPU 上

### 6.1 Parallel instances / 并行实例 [meas]

K independent training instances, each on its **own** thread pool of 24/K threads (`h2q-par-bench`). Small cell: dim 128, depth 4.

![instances](./figures/rust_instances.png)

| mixer | K=1 x 24 thr | K=2 x 12 thr | K=4 x 6 thr | K=8 x 3 thr | K=12 x 2 thr | K=24 x 1 thr | K=24 / K=1 | RSS MB (K=1 → 24) |
|---|---|---|---|---|---|---|---|---|
| attn | 57,839 | 126,462 | 170,310 | 208,785 | 218,674 | 231,857 | 4.0× | 39 → 559 |
| qscan | 66,079 | 142,631 | 217,723 | 292,278 | 318,060 | 381,794 | 5.8× | 30 → 453 |
| both | 41,720 | 83,601 | 132,346 | 152,895 | 173,359 | 199,581 | 4.8× | 43 → 638 |
| hscan | 44,806 | 108,863 | 165,381 | 213,932 | 239,672 | 268,730 | 6.0× | 32 → 501 |

Full model (dim 768, depth 12, attention, B=24, T=128):

| instances x threads | aggregate tok/s | per-instance tok/s | ms/step (slowest) | peak RSS GB |
|---|---|---|---|---|
| 1 x 24 | 3,705 | 3,705 | 829 | 0.29 |
| 2 x 12 | 4,788 | 2,394 | 1283 | 0.53 |
| 4 x 6 | 5,823 | 1,456 | 2110 | 1.03 |
| 8 x 3 | 6,242 | 780 | 3937 | 2.02 |
| 24 x 1 | 7,215 | 301 | 10218 | 5.88 |

**Reading.** Small matrices do not feed 24 threads, so instance parallelism pays (4–6×); at full size one big pool is already reasonably efficient and 24 instances yield only 1.95× at 20× the memory. The scaling is **sub-linear everywhere**; the cause at full size was not isolated.

### 6.2 Sequence length / 序列长度 [meas]

16,384 tokens per step, small cell, one instance, 24 threads:

![seq](./figures/rust_seq.png)

| mixer | T=128 | T=512 | T=2048 | T=8192 | T=32768 |
|---|---|---|---|---|---|
| qscan | 116,170 (148 MB) | 114,992 (147 MB) | 114,492 (148 MB) | 115,543 (148 MB) | 137,658 (285 MB) |
| hscan | 90,524 (157 MB) | 91,313 (157 MB) | 91,678 (156 MB) | 90,658 (157 MB) | 99,124 (304 MB) |
| attn | 108,856 (200 MB) | 75,791 (300 MB) | 15,482 (1102 MB) | 2,544 (4464 MB) | not run |

Scan mixers are flat in T (O(T) time, O(1) state), so memory per step does not grow until the batch drops to one sequence. The comparison is against the **naive O(T²) Rust attention** (45× at T = 8192 for qscan, 36× for hscan); a tiled / flash-style attention would narrow it and was not written.

### 6.3 Memory: stored vs reversible activations / 可逆激活 [meas]

Dim 768, B = 8, T = 128:

| depth | params M | store MB | reversible MB | saved | store tok/s | reversible tok/s | time cost |
|---|---|---|---|---|---|---|---|
| 12 | 1.13 | 136 | 101 | 1.35× | 2,516 | 2,604 | −3.4% |
| 24 | 1.76 | 180 | 106 | 1.70× | 1,352 | 1,337 | +1.1% |
| 48 | 3.04 | 266 | 115 | 2.32× | 589 | 551 | +6.8% |
| 96 | 5.58 | 436 | 137 | 3.17× | 286 | 285 | +0.2% |

Memory of the reversible mode is nearly flat in depth (101 → 137 MB over 8× depth), at a time cost within run-to-run noise to 7 %. The reconstruction is exact to 1.5e-14 (h3).

---

## 7. Cell network capability: A5 and S5 word problems / 细胞网络能力 [meas]

Protocol (torch, [run_h2q_cell.py](../../run_h2q_cell.py)): train on lengths 3–40, loss on the last token, pick the checkpoint on lengths 40–256, **test on fresh lengths 256–1000**; up to 4 restarts per seed. `A5_n` / `S5_n`: the group with n generating elements. Chance is 1/120 = 0.008 for S5 and 1/60 = 0.017 for A5.

| task | attn | qscan | both | hscan | qhscan |
|---|---|---|---|---|---|
| A5_2 | 0.007 ± 0.005 | 0.726 ± 0.320 | 0.659 ± 0.323 | **0.954 ± 0.050** | 0.936 ± 0.006 |
| A5_32 | 0.014 ± 0.001 | 0.665 ± 0.410 | **0.976 ± 0.002** | 0.463 ± 0.350 | — |
| S5_8 | 0.010 ± 0.002 | 0.032 ± 0.017 | 0.028 ± 0.019 | **0.799 ± 0.306 (n = 8)** | 0.528 ± 0.331 |
| S5_32 | 0.008 ± 0.006 | 0.020 ± 0.010 | 0.011 ± 0.005 | 0.010 ± 0.005 | — |

n = 3 seeds unless stated. Per run: A5_2 hscan 0.99, 0.99, 0.88; **S5_8 hscan 0.79, 0.98, 0.96, 0.98, 0.01, 0.95, 0.89, 0.83**; S5_8 qhscan 0.29, 0.30, 1.00; A5_32 hscan 0.49, 0.88, 0.02. The full per-sweep table is in [results/tables.md](./results/tables.md).

**Householder ablation (S5_8, 3 seeds unless stated):** K = 1: 0.014 · K = 2: 0.040 (in-distribution 0.79, no extrapolation) · K = 4 without the gate: 0.006 · **K = 4 with the gate: 0.799 (8 seeds)**. A5_2 without the gate: 1.00, 0.88, 0.19 (mean 0.691) vs 0.954 with it.

**Why this is the pattern (theory + check)** — [exact][infer]:

* **A5 vs S5 under quaternions.** A5 is the icosahedral rotation group, a subgroup of SO(3); a unit-quaternion state can represent it faithfully, and the scan learns it. S5 has no faithful embedding in SO(3) (the finite subgroups are cyclic, dihedral, A4, S4, A5), so a quaternion rotation state alone cannot track S5; the exact construction of the earlier release ([symmetry_in_time_20261201](../symmetry_in_time_20261201/ANALYSIS.md)) needs a sign layer below the quaternion channel. The quaternion-scan cells did **not** discover that composition within this budget — measured: `qscan` stays at 0.03 on S5_8, also with depth 4, 2 rounds, or 32 quaternions [meas]. That is a statement about what training found, not an impossibility proof for deeper or differently wired networks.
* **Householder scan.** S5 is the Coxeter group A4 acting on R⁴ by reflections (transpositions are reflections), and an element with c cycles has reflection length 5 − c ≤ 4. K = 4 gated reflections per token can therefore realise **any** S5 element (K < 4 cannot: a 5-cycle needs 4). Without the gate every token applies exactly four reflections, the determinant is +1 and odd permutations are unreachable — the measured K = 4 no-gate failure (0.006). K = 2 learns an in-distribution shortcut (0.79) that does not extrapolate. `h10` checks the construction exactly: hand-set reflections track S5 on a 4,096-token word to 1.6e-13.
* **Attention.** The 16-token-block attention cannot carry a state across blocks, and the fixed (full-context) layout with no position information also stays at chance. This is a statement about **this protocol and budget** (≤ 677 k parameters, 4,000 steps per attempt, no position tricks), not a theorem that attention cannot do it (fixed-depth transformers and SSMs lie in TC⁰ and, under the usual conjecture TC⁰ ≠ NC¹, cannot compose permutations exactly at unbounded length — Merrill et al., arXiv:2404.08819 — but a larger or differently trained transformer is not excluded by this table).

**Limits**: S5_8 hscan fails in 1 of 8 runs; S5_32 (32 generators) is unsolved; A5_32 hscan is mixed; `qhscan` is unstable (0.29, 0.30, 1.00). "Solved" here means test accuracy ≥ 0.79 averaged over fresh lengths 256–1000, not formal verification.

---

## 8. Parallel instance training in Rust / Rust 并行实例训练 [meas]

The Rust word trainer (`h2q-words`) uses **dense per-prefix supervision** (a label at every position), length 32 or a doubling curriculum, single attempt per instance. This is **not the same protocol** as §7 (last-token loss, ≤ 4 restarts); the numbers are not comparable across the two sections.

A5, K instances (one thread each), 600 steps, 128 test words per length (3 test lengths 32/128/512):

| run | K | stop_acc / stop_len | steps min / median / max | solved at T=512 | mean acc @512 | selected acc @512 | wall s | sum of instance s |
|---|---|---|---|---|---|---|---|---|
| qscan, K=1 (seed 0) | 1 | 0 / 0 | 600 | 1/1 | 1.000 | 1.000 | 9.1 | 8.6 |
| qscan | 24 | 0 / 0 | 600 | **22/24** | 0.956 | 1.000 | 17.7 | 388 |
| hscan, K=1 (seed 0) | 1 | 0 / 0 | 600 | 1/1 | 1.000 | 1.000 | 12.9 | 12.4 |
| hscan | 24 | 0 / 0 | 600 | 21/24 | 0.957 | 1.000 | 23.5 | 516 |
| qscan, early stop at the training length (32) | 24 | 0.999 / 0 | 100 / 100 / 300 | **3/24** | 0.581 | 0.766 | 8.2 | 93 |
| qscan, early stop tested at length 128 | 24 | 0.999 / 128 | 100 / 200 / 600 | 17/24 | 0.914 | 1.000 | 15.5 | 180 |

S5, 8 generators, Householder scan, length curriculum 4 → 32, 6,000 steps:

| run | K | stop_acc / stop_len | steps min / median / max | solved at T=512 | mean acc @512 | selected acc @512 | wall s | sum of instance s |
|---|---|---|---|---|---|---|---|---|
| seed 0 alone | 1 | 0.999 / 0 | 6000 | **0/1** | 0.008 | 0.008 | 29.1 | 28.5 |
| 24 instances | 24 | 0.999 / 0 | 1100 / 6000 / 6000 | **7/24** | 0.398 | **1.000** | 48.3 | 778 |
| 24 instances, stop tested at length 128 | 24 | 0.999 / 128 | 1100 / 6000 / 6000 | 8/24 | 0.439 | 1.000 | 54.7 | 804 |

**What this shows.**

1. **Speed-up from running instances side by side** (equal work, 600 fixed steps): A5 qscan 24 × 8.6 s / 17.7 s = **11.7×**, hscan 24 × 12.4 / 23.5 = **12.7×**. Each instance is 1.7–1.9× slower than alone (contention; 8 P + 8 E cores), so 24 threads do not give 24×. S5: seed 0 takes 47.9 s inside the 24-instance run vs 28.5 s alone (1.68×).
2. **Bit-identical results.** Seed 0's parameter fingerprint is equal alone and inside the 24-instance run for all three configurations (`90d45e68685743a7`, `0a60e30ee2eb4020`, `ad613d0bb382405f`), as `h9` requires [test][meas]. Parallel training changes the wall time, not the result.
3. **Capability by selection.** Seed 0 alone does not solve S5_8 (0.008), the 24-instance run does it with 7 seeds, and the instance selected on **independent validation words (length 128)** reaches **1.000 on fresh length-512 words** — in 48.3 s wall vs ≈ 24 × 29 s ≈ 11–12 min if the 24 runs were sequential [infer; upper estimate, instances that stop early would take less]. This is a population method, not a better single network: the median instance is at chance.
4. **The early-stop trap (found while measuring).** Stopping when the accuracy at the *training* length reaches 0.999 stops A5 instances at step 100–300, long before they extrapolate; only 3 of 24 solve length 512, against 22 of 24 when all 600 steps are run. The first probes used this default and wrongly suggested that A5 was hard. The tool now has `--stop-len` (test the stop at a longer length) and the length curriculum advances even with `--stop-acc 0` (previously the two were coupled). Testing the stop at length 128 gives 17/24 in 15.5 s; fixed steps (22/24 in 17.7 s) is the better trade for A5. I do not recommend `--stop-acc` at the training length for extrapolation tasks.
5. **Memory.** The 24-instance runs peak at 0.8–3.2 GB RSS (dominated by the evaluation memory of 128 words at length 512 and, for `--stop-len`, 128-word stop tests; see `--eval-batch`).

---

## 9. Language modelling: an honest ablation / 语言建模的诚实消融 [meas]

WikiText-2 bytes, 2,000 steps, batch 24 × 128, fp16, fused AdamW, 3 seeds, val BPB (pure cross-entropy, 40 validation batches). Rows change one thing relative to `heads_layout` unless noted.

| config | params | val BPB (mean ± sd) |
|---|---|---|
| orig_layout (as shipped) | 1,127,968 | **2.914 ± 0.012** |
| heads_layout (fixed attention) | 1,127,968 | 3.184 ± 0.030 |
| heads_free (unstructured H) | 1,128,832 | 3.110 ± 0.007 |
| heads_rank4 | 832,912 | 3.317 ± 0.041 |
| heads_rank16 | 1,718,080 | 3.071 ± 0.025 |
| heads_gate_none | 1,127,968 | 3.228 ± 0.064 |
| heads_gate_component | 1,127,968 | 3.160 ± 0.028 |
| heads_per_layer_bank | 1,131,136 | 3.303 ± 0.038 |
| dense_dim768 (plain linear layers) | 11,154,688 | **2.307 ± 0.005** |
| dense_dim224_matched (≈ same parameters) | 1,060,224 | 2.590 ± 0.009 |
| heads_both (attention + quaternion scan) | 1,612,096 | 3.624 ± 0.064 |
| heads_qscan | 1,303,360 | 3.629 ± 0.010 |
| heads_both_nopos | 1,513,792 | 3.566 ± 0.011 |
| heads_hscan_nopos | 2,054,560 | 3.580 ± 0.004 |
| heads_hscan_nogate_nopos | 1,906,720 | 3.754 ± 0.006 |

**Conclusions the table supports:** (a) the shipped block-local layout is *better* than the "fixed" full-context layout at this budget (2.914 vs 3.184); the defect acts as a useful locality bias on bytes. (b) The Hamilton structure is **not** better than an unconstrained H (3.184 vs 3.110) nor than a parameter-matched dense network (2.590 vs 2.914). (c) Scan mixers lose 0.38–0.57 BPB against attention in the same layout, and the Householder scan is not better at language than the quaternion variants (3.580 vs 3.566–3.629; the position-free and positional rows differ in more than the mixer, so this is a rough comparison). (d) More rank helps (4 → 8 → 16: 3.317 → 3.184 → 3.071). The compression of HKL is therefore a **memory trade**, not a quality gain.

---

## 10. How big can the project be on this machine? / 本地可承载规模 [meas]

### 10.1 GPU width (12 layers, B = 24, T = 128)

![scale](./figures/torch_scale.png)

| dim | params M (hamilton) | params M (dense) | VRAM GB (hamilton) | VRAM GB (dense) | ms/step (hamilton) | ms/step (dense) | tok/s (hamilton) | tok/s (dense) |
|---|---|---|---|---|---|---|---|---|
| 768 | 1.13 | 11.2 | 0.66 | 0.81 | 33.3 | 35.9 | 92,155 | 85,612 |
| 1536 | 1.67 | 43.5 | 1.21 | 1.83 | 33.7 | 44.3 | 91,262 | 69,418 |
| 3072 | 2.75 | 172.0 | 2.46 | 4.54 | 89.2 | 102.3 | 34,427 | 30,040 |
| 4608 | 3.83 | 385.4 | 3.90 | 8.50 | 171.9 | 197.8 | 17,871 | 15,529 |
| 6144 | 4.91 | 683.8 | 5.42 | 13.42 | 284.6 | 309.4 | 10,794 | 9,930 |

The dense width-6144 network (13.4 GB) nearly fills the card; the structured network at the same width uses 5.4 GB (2.5×) and is 1.09× faster. These are **memory and speed measurements of untrained networks**: no model of this size was trained to convergence here, so nothing is claimed about the quality of a 4.9 M-parameter network at width 6144.

### 10.2 GPU depth (dim 768, hamilton) with activation checkpointing

| depth | params M | VRAM GB | ms/step | VRAM GB (checkpoint) | ms/step (checkpoint) | memory saved | time cost |
|---|---|---|---|---|---|---|---|
| 24 | 1.76 | 1.16 | 58 | 0.55 | 122 | 2.09× | 2.10× |
| 48 | 3.04 | 2.18 | 105 | 0.94 | 245 | 2.31× | 2.34× |
| 96 | 5.58 | 4.20 | 213 | 1.71 | 492 | 2.46× | 2.31× |
| 192 | 10.67 | 8.26 | 430 | 3.24 | 1041 | 2.55× | 2.42× |
| 384 | 20.84 | 16.36 | 11136 | 6.31 | 2010 | 2.59× | n/a (the no-checkpoint run is at the 16 GB limit and thrashes) |

Checkpointing is a 2.1–2.4× time-for-2.1–2.6× memory trade, and it is what makes 384 layers usable. (The CPU reversible mode of §6.3 costs 0–7 % time, but it is a different implementation on different hardware, so the two numbers are not comparable; why torch checkpointing costs 2.1–2.4× rather than an ideal ≈ 1.3× recompute was not investigated.)

### 10.3 CPU

Rust, no GPU: the shipped configuration trains at ≈ 3.5–4.0 k tok/s in 300–330 MB; 96 layers fit in 137 MB (reversible); a scan-mixer cell trains at constant ≈ 115 k tok/s (qscan) / 91 k tok/s (hscan) for T from 128 to 8,192 and at T = 32,768 in 285–304 MB; 24 parallel instances of a small cell fit in 0.45–0.64 GB.

---

## 11. Problems met, and the research used to solve them / 遇到的问题与所用研究

| Problem found by measurement | Resolution | Source of the idea |
|---|---|---|
| Attention only sees a 16-token block (layout defect) | kept the original layout for exact parity, added `heads` layout, proved both in `h5` | probing / perturbation test |
| H2Q cannot track states across blocks | replaced the mixer by exact scans (quaternion; Householder) | state tracking in linear RNNs needs non-diagonal, sign-changing transitions (Grazzi et al., arXiv:2411.12537; DeltaProduct, Siems et al., arXiv:2502.10297: products of Householder transformations); fixed-depth attention / SSMs sit in TC⁰ (Merrill et al., arXiv:2404.08819) |
| A single quaternion (SO(3)) state cannot represent S5, and the `qscan` cells did not find the sign-layer composition | Householder state in O(4) with gated reflections; reflection-length argument; `h10` | Coxeter group A4 = S5 in R⁴ |
| Activations dominate memory with depth | reversible recomputation exploiting the two-stream coupling (Rust); checkpointing (torch) | RevNet, Gomez et al. 2017; sublinear memory, Chen et al. 2016 |
| HKL builds W from 16 slices + 4 concatenations in every call, two einsums per layer | materialise once per step; one gather + sign for the Hamilton matrix; batched matmuls; fused AdamW | profiling |
| Many small instances scale badly inside one thread pool | one private pool per instance; instance-level parallelism; selection on validation words | profiling (§6.1) |
| Checkpointing crashed in the fast path ("Recomputed values … different metadata") | the materialised weights are passed to `checkpoint` as explicit arguments and re-installed inside the recomputed function; new test fails on the old code | debugging |
| Early stop at the training length made A5 look unsolvable (3/24) | `--stop-len`, curriculum decoupled from `stop_acc`, documented in the tool | measurement |
| `target-cpu=native` expected to help GEMM | measured: no gain | measurement |

Hypercomplex parameter sharing in this block is the PHM family (arXiv:2102.08597); the contribution here is measuring it honestly (§2, §9, §10), not inventing it. The Householder-scan cell and the Rust instance trainer are the new code.

---

## 12. Limits and erratum / 局限与勘误

1. **No language-model gain** (§9) and no trained quality-at-scale result (§10).
2. **Rust CPU is ~25× slower than the GPU path** and its attention is naive O(T²); the 45× / 36× gaps (§6.2) are against that implementation.
3. **Rust word protocol ≠ torch cell protocol** (dense supervision, single attempt vs last-token loss, ≤ 4 restarts): the Rust S5 solve rate (7/24 ≈ 29 %) is lower than the torch 7/8 runs; the two are not comparable.
4. **S5_8 with hscan is not "solved perfectly"**: 0.799 ± 0.306, one of eight runs fails; S5_32 unsolved; `qhscan` unstable.
5. **Attention failing** is a property of this protocol and budget only.
6. **Parallel efficiency is sub-linear** (≈ 12× of 24 on word problems, 1.95× at full model size); the cause at full size is not isolated (memory traffic, 8 P + 8 E cores, tile sizes are all candidates).
7. **Scale timings** (§10) are means over 12–40 steps (±5–10 %); the memory columns are exact. The `ms/step` column of the LM ablation is contaminated and is not used.
8. **The Householder scan has no CUDA kernel** and is sequential in T in Rust (parallel over batch and channels); a chunked associative scan is not implemented. The Rust cell has **no dropout** (the original trains with 0.1; the parity goldens use 0).
9. **Erratum within this work.** Earlier interim statements are replaced: S5_8 hscan "0.910 over 3 seeds" → **0.799 ± 0.306 over 8 seeds**; "Rust A5 qscan solves 3/24" → an early-stop artefact (22/24 with fixed steps); a first torch checkpointing fix that disabled the fast path (5–10× slower) was replaced by the explicit-weights fix; the dim-768 dense timing of a 12-step scale run (48 ms) was a warm-up artefact (35.9 ms with 40 steps).
10. Nothing here proves or relates to the Riemann hypothesis; the Lean 4 material of the earlier release is unchanged.

---

## 13. Reproduction / 复现

```powershell
# Rust (from d:\manhua\DAS-AGI\rust)
cargo build --release
cargo test --release
./target/release/hw verify            # 30 exact checks of the earlier release
./target/release/hw h2q-verify        # h1-h10 (goldens, finite differences, reversible, parallel isolation, S5 tracking)

# Rust measurements (one job at a time; writes reports/h2q_cell_20261202/results/rust_*.json)
python tools/bench_h2q_rust.py all --hw rust/target/release/hw.exe

# parallel word-problem instances (§8; run from d:\manhua\DAS-AGI\rust)
./target/release/hw h2q-words --task A5 --mixer qscan --instances 24 --steps 600 --stop-acc 0 --eval-lens 32,128,512 --eval-batch 128 --out words_A5_qscan_k24.json
./target/release/hw h2q-words --task S5 --gens 8 --mixer hscan --instances 24 --steps 6000 --curriculum 4 --eval-lens 32,128,512 --eval-batch 128 --out words_S5g8_hscan_k24.json

# torch / GPU (§5, §10)
python run_h2q_baseline.py --orig <path to H2Q-Transformer> --steps 400 --out reports/h2q_cell_20261202/results/baseline_orig.json
python tools/bench_h2q_torch.py mixers
python tools/bench_h2q_torch.py scale

# cell tasks (§7) and LM ablation (§9)
python run_h2q_cell.py --tasks A5_2 S5_8 --kinds attn qscan both hscan --seeds 3
python tools/run_h2q_ablation.py run && python tools/run_h2q_ablation.py table

# tables and figures of this report
python tools/h2q_report_tables.py
python tools/h2q_report_figures.py

# goldens (needs the original repository and torch)
python tools/make_h2q_golden.py --orig <path to H2Q-Transformer>
python tools/make_h2q_cell_golden.py
python -m unittest discover -s tests   # 104 tests
```

## 14. Files / 文件

| Path | Content |
|---|---|
| [hyperworld/h2q.py](../../hyperworld/h2q.py) | torch reference, fast path, mixers (attn, qscan, both, hscan, qhscan), checkpointing |
| [rust/src/h2q/](../../rust/src/h2q/) | Rust cell: gemm, ops, model, scanmix, hscan, train, words, parallel, bench, verify |
| [rust/tests/h2q.rs](../../rust/tests/h2q.rs), [rust/tests/data/](../../rust/tests/data/) | cargo front end of `h2q-verify`; goldens a–f |
| [tests/test_h2q_ref.py](../../tests/test_h2q_ref.py) | 17 Python tests |
| [run_h2q_cell.py](../../run_h2q_cell.py), [run_h2q_train.py](../../run_h2q_train.py), [run_h2q_baseline.py](../../run_h2q_baseline.py), [run_h2q_probe_receptive.py](../../run_h2q_probe_receptive.py) | experiments and probes |
| [tools/](../../tools/) | benchmarks, aggregators, goldens, table and figure generators |
| [results/](./results/) | raw JSON / JSONL of every number in this report, and `tables.md` |
| [figures/](./figures/) | the four figures |
