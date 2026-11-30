# CUDA acceleration, quaternion weight modes and an octonion substrate for HyperWorld
# HyperWorld 的 CUDA 加速、四元数权重模式与八元数底座

Date / 日期: 2026-11-30 · Release / 版本: `v0.2.0-cuda-hypercomplex` · License: MIT

All numbers below were measured on **one Windows machine with an NVIDIA GeForce RTX 4070 Ti SUPER**, not on the Apple M4 Mac mini used by the other reports in this folder. Raw results are in [results/](./results/), the figures are in [figures/](./figures/), and the commands that regenerate them are in section 10.

下列数字均在 **一台 Windows + NVIDIA GeForce RTX 4070 Ti SUPER** 上测得，不是本目录其他报告使用的 Apple M4 Mac mini。原始结果在 [results/](./results/)，图在 [figures/](./figures/)，重现命令见第 10 节。

> **Erratum (2026-12-02) / 勘误.** This report states that S5 "stays unsolved by every substrate (0/5)". A 20-seed re-run of the original protocol (R+H on S5_8, 4000 steps × up to 9 attempts) solves **3/20** seeds (13, 15, 19), and the Rust port solves 6/20 (Fisher p = 0.45 between the two); see [section 8 of the Rust-port report](../rust_port_20261202/REPORT.md). With a per-seed solve rate of 15 % the chance of seeing 0/5 is 44 %, so the 0/5 results below (R+H, SO(4), R+O) are small-sample outcomes and **do not show that S5 is unlearnable or that the substrates differ on it**; they are inconclusive. The A5 results and all throughput numbers are unaffected.
> 本报告称"S5 对所有底座均未解（0/5）"。用原协议对 S5_8（R+H，4000 步 × 最多 9 次重启）做 20 个种子的复跑，解出 **3/20**（种子 13、15、19），Rust 版解出 6/20（两者 Fisher p=0.45），见 [Rust 报告第 8 节](../rust_port_20261202/REPORT.md)。单种子解出率 15% 时，5 个种子全失败的概率为 44%，所以下文 S5 的 0/5（R+H、SO(4)、R+O）只是小样本结果，**不能说明 S5 学不会，也不能说明各底座在 S5 上有差别**，应视为未定。A5 结果与所有吞吐数字不受影响。

---

## 0. Summary / 摘要

| Question | Answer (measured) | 结论 |
|---|---|---|
| Can a CUDA port raise training throughput? | **Yes.** Fused scan/exp/feature kernels give 1.9–6.1× more training tokens/s than the PyTorch ops on the same GPU in eager mode and 3.1–5.8× when both sides use CUDA graphs, and 35–108× more than the original CPU path (which mixes in the GPU and graph effects). Loss parity vs PyTorch: max \|Δloss\| ≤ 0.0011 (nats or bits/byte). | **能。** 同一块 GPU 上训练吞吐比 PyTorch 算子高 1.9–6.1 倍（eager），两侧都用 CUDA graph 时高 3.1–5.8 倍；比原 CPU 路径高 35–108 倍（含 GPU 与 graph 的贡献）；与 PyTorch 的损失差 ≤ 0.0011。 |
| Does rebuilding the weights from quaternions give a new capability? | **No.** Quaternion / PHM / octonion-block weight layers save 43–51 % of the parameters of ByteLM M5 and lose a small but statistically detectable amount (answer accuracy −0.005 to −0.007, bits/byte −0.002 to −0.004, paired n = 5, 95 % CI excludes 0). No mode extrapolates beyond length 16. They were also 11–19 % slower in this naive implementation. | **没有新能力。** 四元数 / PHM / 八元数块权重省 43%–51% 参数，但精度略降且统计上可检出；没有一种能外推到长度 16 以外；朴素实现还慢 11%–19%。 |
| Does an octonion substrate help? | **Not on the tasks tried.** Octonions are not associative, so the product scan used by the quaternion model is *wrong* for them (error up to 1.74); the correct substrate is a scan over 8×8 matrices. On A5 (length 256–1000) the octonion model reaches 0.988 test accuracy (3/5 seeds ≥ 0.99), the same as the quaternion model (0.991, 4/5). On S5 every model stays at chance (0/5; small sample, see the erratum above). It costs 2.6–9.4× more per step than CUDA quaternions because it has no CUDA kernel yet. | **目前任务上没有收益。** 八元数不满足结合律，四元数模型的乘积扫描对它是错的（误差最高 1.74），正确做法是 8×8 矩阵扫描。A5 上与四元数持平，S5 上全部为随机水平；因尚无 CUDA 内核，每步比 CUDA 四元数慢 2.6–9.4 倍。 |
| Does a two-sided SO(4) transition help? | **No** (A5: 0.979 vs 0.991, claim gate INCONCLUSIVE; S5 0/5). | **没有**（A5 持平略低；S5 0/5）。 |

The one clear win is engineering (throughput). The hypercomplex weight and substrate changes are parameter-efficiency trade-offs and research probes, and the data do not support calling them capability improvements.

唯一明确的收益是工程层面的吞吐。超复数权重与底座改造只是参数效率上的取舍和研究探针，数据不支持称其为能力提升。

---

## 1. Environment / 环境

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 Ti SUPER, compute capability 8.9, 16 GB, **shared with the desktop session** |
| CPU | Intel64 Family 6 Model 183 (16 threads) |
| OS / Python | Windows 10.0.26300, Python 3.10.11 |
| PyTorch / CUDA | 2.5.1+cu121 / CUDA 12.1 |
| Compiler | MSVC (Visual Studio 2022 Build Tools) + nvcc, JIT build through `torch.utils.cpp_extension` |
| Not available | `torch.compile` / Triton (not supported on Windows), FineWeb text data |

Timings are medians of per-iteration synchronised wall-clock times (`bench_cuda.json`). Because the GPU also drives the desktop, run-to-run noise of a few percent is expected. Accuracy experiments use n = 5 seeds, so their confidence intervals are wide.

Training-step benchmarks for the original code were run on the CPU of this machine, not on the M4, so the "vs CPU" ratios here are **not** comparable with the M4 numbers in the other reports.

---

## 2. The CUDA extension / CUDA 扩展

Code: [hyperworld/cuda/](../../hyperworld/cuda/) (`hw_kernels.cu`, `hw_kernels.h`, `hw_ext.cpp`, `__init__.py`). It is built on first use for the local GPU's compute capability; on Windows the loader imports the MSVC environment from `vcvars64.bat` when `cl` is not on `PATH`. The build directory `hyperworld/cuda/_build/` is git-ignored. If the build fails, `hyperworld.cuda.available()` is `False` and the `backend="torch"` default keeps working.

**Kernels** (forward and backward, float32 and float64): `linear_scan` (the recurrence h_t = c_t · h_{t−1} + b_t over quaternions), `prefix_product`, `reset_scan`, `scalar_affine_scan`, `sign_cumprod`, `qexp` (exponential of a pure quaternion with the liveness mask) and `quad_features` (the 16 quadratic readout features).

**Scan design.** The pair (c, b) is associative: (c₂, b₂) ∘ (c₁, b₁) = (c₂c₁, c₂b₁ + b₂). A long sequence is cut into S chunks per lane: (1) every chunk reduces to one pair, (2) one thread per lane chains the chunk pairs into carry-in states, (3) every chunk re-runs its recurrence from its carry-in and writes the states. The adjoint G_t = ∂L/∂h_t + conj(c_{t+1}) G_{t+1} is the same recurrence in reverse time, so the same three phases serve the backward pass. This replaces the PyTorch path's Hillis–Steele doubling scan ([scan.py](../../hyperworld/scan.py): ⌈log₂ T⌉ rounds of one batched product each, so O(log T) kernel launches and O(T log T) work) with O(T) work and a fixed, small number of launches.

**Models.** `HyperWorldSeq`, `QuatMixer`, `Layer`, `ByteLM` and the streaming model accept `backend="torch" | "cuda"` ([models.py](../../hyperworld/models.py), [stream.py](../../hyperworld/stream.py)). The default stays `"torch"`, so existing behaviour and the original 23 tests are unchanged.

**CUDA graphs.** A whole training step (forward, backward, clipping, AdamW) can be captured in a CUDA graph. Capture fails if any `.to(device)`, `new_tensor` or `torch.tensor(...)` runs in the forward/backward path, so device constants are cached during warm-up (`_const` in [algebra.py](../../hyperworld/algebra.py)).

**Tests.** `tests/test_hyperworld_cuda.py` (14 tests) checks the scan kernels against a sequential float64 reference for every chunking and both multiplication orders, their gradients against PyTorch autograd, float32 drift on a long sequence, `qexp` and `quad_features` (values and gradients), output and parameter-gradient equivalence of `backend="cuda"` vs `"torch"` for `HyperWorldSeq` (reset on/off, 0–2 sign channels, two readouts) and for the `ByteLM` variants M3, M4, M5, M5h, M5o, M5L and M6, and that a CUDA-graph-captured forward and backward replays to the eager loss and gradients. Full suite: 57 tests OK (23 original + 14 CUDA + 20 hypercomplex).

中文：`hyperworld/cuda/` 提供融合内核（扫描、前缀乘积、带重置扫描、标量仿射扫描、符号累乘、四元数指数、二次特征）及其反向；长序列分块并行，反向是同一递推的反向时间版本。模型通过 `backend="cuda"` 切换，默认仍为 `"torch"`，原有 23 个测试不变。整步训练可被 CUDA graph 捕获（设备常量须在预热时缓存）。14 个新测试（含 CUDA graph 捕获对照）对照 PyTorch 参考实现。

---

## 3. Throughput / 吞吐

### 3.1 Primitives (fp32)

![primitives](./figures/cuda_primitives.png)

| op | forward | forward + backward |
|---|---|---|
| prefix_product | 30–65× | 13.7–72× |
| reset_scan | 27–104× | 16–106× |
| exp + quad | 1.2–4.9× | 4.2–10.2× |

The full table (eight shapes from B=256,T=40,K=1 to B=1,T=16384,K=64) is in [bench_cuda.json](./results/bench_cuda.json); `python reports/cuda_hypercomplex_20261130/make_tables.py` prints it as Markdown. The forward-only gain of `exp+quad` is small (1.2–1.7×) on the shapes with the most elements (B·T·K ≥ 262k). These are elementwise kernels that PyTorch already runs in few launches, so there is little to fuse in the forward pass; the backward gain (4–10×) comes from replacing many small autograd kernels. (This explanation was not profiled.)

### 3.2 Training steps (forward + backward + clip + AdamW, tokens/s)

![training throughput](./figures/cuda_training_throughput.png)

| config | CPU torch (original) | GPU torch | GPU torch + graph | GPU CUDA | GPU CUDA + graph | CUDA / torch | CUDA+graph / torch+graph | CUDA+graph / CPU |
|---|---|---|---|---|---|---|---|---|
| HyperWorldSeq[R+H,K=1] B=256 T=40 | 643,774 | 947,880 | 6,990,954 | 4,045,991 | 32,415,319 | 4.3 | 4.6 | 50 |
| HyperWorldSeq[R+H,K=1] B=256 T=256 | 992,729 | 5,035,750 | 26,250,626 | 25,611,505 | 93,143,831 | 5.1 | 3.5 | 94 |
| HyperWorldSeq[R+H,K=32] B=64 T=256 | 96,350 | 1,085,828 | 1,793,119 | 6,617,392 | 10,378,159 | 6.1 | 5.8 | 108 |
| ByteLM M3 B=16 T=256 | 55,421 | 277,403 | 674,128 | 534,133 | 2,095,034 | 1.9 | 3.1 | 38 |
| ByteLM M5 B=16 T=256 | 27,907 | 113,774 | 404,174 | 337,685 | 1,596,601 | 3.0 | 4.0 | 57 |
| ByteLM M3 B=32 T=256 | 80,441 | 546,146 | 786,256 | 1,087,619 | 2,840,204 | 2.0 | 3.6 | 35 |
| ByteLM M5 B=32 T=256 | 37,597 | 223,551 | 484,373 | 685,265 | 2,227,237 | 3.1 | 4.6 | 59 |
| ByteLM M5 B=64 T=1024 | 35,933 | 342,933 | 356,651 | 1,215,449 | 1,244,348 | 3.5 | 3.5 | 35 |

Reading the table honestly:

- **The fair baseline is "GPU torch + graph", not "CPU torch".** Simply moving the original code to the GPU is worth 1.5–11× (e.g. 1.0 M → 5.0 M tokens/s at T=256), and capturing a CUDA graph around PyTorch adds another 1.0–7.4× (largest in launch-bound shapes). The kernels' own contribution is the *CUDA / torch* and *CUDA+graph / torch+graph* columns: **1.9–6.1× eager, 3.1–5.8× with graphs on both sides** (at the large ByteLM M5 B=64 T=1024 shape a graph adds almost nothing to either backend, 3.5× either way, presumably because that step is no longer launch-bound).
- The 35–108× against the CPU is real for this machine's CPU and this code path, but it mixes three effects (GPU, graph, kernels) and should not be quoted as the kernels' gain.
- Absolute tokens/s for `HyperWorldSeq` T=256 (93 M tokens/s) are for a 672-parameter model whose step is dominated by the scan; they say nothing about large-model throughput.
- Memory: the repository's `kernel_gate` reports extra memory. For graph modes it is measured in a graph-private pool and is not comparable with eager mode; the −4245 MB at B=64, T=1024 compares against eager PyTorch's peak allocation (presumably the stored intermediate scan levels), so it is not a like-for-like figure. Between the two graph modes the difference is +16 MB in every row.
- **Kernel gate (the repository's own `kernel_gate`, loss-delta threshold 0.05): SWITCH for all 24 comparisons**, with the largest loss delta 0.0011 (ByteLM M3 B=32) and 9.5e-08 for the smallest.

### 3.3 End-to-end A5 training

`run_hypercomplex_experiments.py group` trains the 672-parameter `A5_2` model with the repository's protocol (4000 steps per attempt, up to 9 restarts, early stop at validation ≥ 0.9995) with the CUDA backend; `group_control_torch.jsonl` repeats it with `backend="torch"` on the same GPU. Both are eager, include evaluation, and needed the same number of attempts per seed ([1, 3, 1, 1, 2]):

| seed | CUDA s | torch s | torch / CUDA |
|---|---|---|---|
| 0 | 9.9 | 15.8 | 1.6 |
| 1 | 16.9 | 36.2 | 2.1 |
| 2 | 7.4 | 12.0 | 1.6 |
| 3 | 4.7 | 10.1 | 2.1 |
| 4 | 9.6 | 21.9 | 2.3 |
| total | 48.5 | 96.0 | 2.0 |

End-to-end the speed-up is about 2×, smaller than the step-level 4–5×, because of evaluation, batch generation and Python overhead in a run that lasts seconds.

中文：基本算子加速 13–106 倍（反向）；整步训练在同一 GPU 上比 PyTorch 快 1.9–6.1 倍（都用 CUDA graph 时 3.1–5.8 倍），比原 CPU 路径快 35–108 倍。**公平基线是“GPU + graph 的 PyTorch”，而不是 CPU**：仅把代码搬到 GPU 就有 1–12 倍，再加 CUDA graph 又有最多 7 倍，所以 35–108 倍混合了三种因素。内核门（`kernel_gate`）24 项比较全部为 SWITCH，最大损失差 0.0011。端到端 A5 训练约快 2 倍（48.5 s 对 96.0 s）。显存数字在 graph 模式下口径不同，−4245 MB 是 eager PyTorch 峰值的假象。

---

## 4. Quaternion weight modes / 四元数权重模式

Code: [hyperworld/qweights.py](../../hyperworld/qweights.py). `convert_linears(model, mode)` replaces every eligible `nn.Linear` (both dimensions divisible by the block size; the names `head`, `gen`, `sign_gen`, `keep`, `anchor` are skipped) in place.

| mode | layer | weight | weights for 64→128 (no bias) |
|---|---|---|---|
| `dense` | `nn.Linear` | unconstrained | 8192 |
| `qlinear` | `QLinear` | a 16×32 matrix of quaternions; the dense weight is the real 4×4-block (Hamilton) expansion; polar initialisation after Parcollet et al. | 2048 (−75 %) |
| `phm4` | `PHMLinear` | parameterised hypercomplex multiplication, W = Σ_k S_k ⊗ A_k with n = 4 (Zhang et al., arXiv 2102.08597; the code's index order is a fixed permutation of the paper's A ⊗ S layout): S_k are the in/4 × out/4 weights, A_k a learnable 4×4×4 algebra tensor (64 parameters) initialised to the Hamilton product. Same function class as `QLinear`, plus a trainable algebra | 2112 (−74 %) |
| `olinear` | `OLinear` | a 8×16 matrix of octonions, expanded to 8×8 left-multiplication blocks | 1024 (−87.5 %) |

Equivariance, measured (`analysis.json`): `QLinear` commutes with right multiplication by a unit quaternion applied to every group of four coordinates (relative test error 2.2e-7), so it respects a right-quaternion symmetry of the features. `OLinear` does **not** (error 0.88) because octonion multiplication is not associative. So `QLinear` keeps that algebraic symmetry, and `OLinear` is only a structured form of parameter sharing.

### 4.1 Result on the streaming model

ByteLM M5 on a permutation (A5) program stream, CUDA scan backend, 1500 steps, B=16, T=256, 5 seeds, answer accuracy measured prequentially on the last 25 % of the stream and by sequence length. Chance is about 0.2.

![weight modes](./figures/weight_modes_stream.png)

| mode | params | preq answer acc (last 25 %) | L16 | L32 | L64 | L128 | train bytes/s |
|---|---|---|---|---|---|---|---|
| dense | 112,646 | 0.964 [0.962, 0.965] | 0.943 [0.925, 0.959] | 0.190 [0.168, 0.208] | 0.189 [0.168, 0.209] | 0.185 [0.164, 0.209] | 311,806 |
| qlinear | 63,494 (−44 %) | 0.958 [0.953, 0.962] | 0.898 [0.855, 0.933] | 0.206 [0.190, 0.226] | 0.225 [0.197, 0.262] | 0.188 [0.176, 0.202] | 253,580 |
| phm4 | 64,518 (−43 %) | 0.959 [0.954, 0.963] | 0.893 [0.852, 0.919] | 0.205 [0.180, 0.232] | 0.212 [0.195, 0.230] | 0.195 [0.165, 0.223] | 252,177 |
| olinear | 55,302 (−51 %) | 0.957 [0.950, 0.961] | 0.865 [0.820, 0.902] | 0.193 [0.171, 0.210] | 0.219 [0.180, 0.258] | 0.197 [0.179, 0.215] | 277,615 |

Paired claim gates (each mode vs dense, same seeds, bootstrap 95 % CI of the difference, n = 5):

| comparison | metric | mean difference | 95 % CI | verdict |
|---|---|---|---|---|
| qlinear − dense | answer acc | −0.0057 | [−0.0107, −0.0013] | REJECT_WORSE |
| qlinear − dense | bits/byte | −0.0027 | [−0.0046, −0.0015] | REJECT_WORSE |
| phm4 − dense | answer acc | −0.0052 | [−0.0108, −0.0002] | REJECT_WORSE |
| phm4 − dense | bits/byte | −0.0022 | [−0.0043, −0.0003] | REJECT_WORSE |
| olinear − dense | answer acc | −0.0071 | [−0.0135, −0.0028] | REJECT_WORSE |
| olinear − dense | bits/byte | −0.0036 | [−0.0060, −0.0020] | REJECT_WORSE |

(The "improvement" sign convention is that a negative number means worse than dense.)

What this says: the hybrid layers keep 99.3–99.5 % of the dense model's answer accuracy with 43–51 % fewer parameters. They did not make the model solve anything it could not solve before: every mode is at chance for L ≥ 32, exactly like dense. The training throughput is 11–19 % **lower** (253k–278k vs 312k bytes/s), presumably because this implementation rebuilds the dense block weight from the hypercomplex parameters on every step (`dense_weight()`) and then runs the same dense GEMM (not profiled); a fused quaternion GEMM (the approach of arXiv 2611.33983) would be needed to turn the parameter saving into a speed saving, and was not written.

中文：`QLinear / PHM / OLinear` 把权重改成 4 或 8 维超复数块，参数减少 43%–51%（单层 64→128 分别为 −75%、−74%、−87.5%）。在 A5 流式字节任务上，三种模式与稠密模型相比答案准确率下降 0.005–0.007、bits/byte 下降 0.002–0.004，配对 95% 置信区间不含 0（REJECT_WORSE，n=5）；任何模式在长度 ≥ 32 时都是随机水平，**没有新能力**。训练反而慢 11%–19%（每步要重建稠密块权重，未做性能剖析）。`QLinear` 保持对右乘四元数的等变性（误差 2.2e-7），`OLinear` 因非结合性不具备（误差 0.88）。

---

## 5. Two-sided SO(4) transition / 双侧 SO(4) 转移

The quaternion model's state is a unit quaternion rotated from the left, h_t = a_t h_{t−1}, so the transitions generate only S³ = SU(2) (dimension 3). `transition="two_sided"` ([models.py](../../hyperworld/models.py)) applies x_t = p_t x_{t−1} conj(q_t) with two independent unit quaternions per step. It tracks the two left products P_t and Q_t with the same scans, and the readout is the 16 products P_i Q_j. The generated group is SO(4) (Lie algebra dimension 6, measured), which contains the 4-dimensional irreducible representation of A5 (determinant 1). S5's 4-dimensional irrep has determinant equal to the permutation's sign, so a separate sign channel is still required there (the `R+` prefix in the table).

| task | model | params | seeds solved (test ≥ 0.99) | test mean [95 % CI] |
|---|---|---|---|---|
| A5_2 | H (CUDA) | 672 | 4/5 | 0.991 [0.976, 1.000] |
| A5_2 | H-so4 | 1044 | 3/5 | 0.979 [0.955, 1.000] |
| S5_8 | R+H | 2587 | 0/5 | 0.010 [0.007, 0.013] |
| S5_8 | R+H-so4 | 4084 | 0/5 | 0.010 [0.007, 0.013] |

The claim gate for SO(4) vs H is **INCONCLUSIVE** on both tasks (A5: −0.012 [−0.029, +0.003]; S5: 0.000 [−0.004, +0.004]). SO(4) needs 1.6× the parameters, needed many more restarts on two seeds (attempts [1, 9, 2, 8, 1] vs [1, 3, 1, 1, 2] for H), and takes 3.2–3.3 ms per step vs 2.9 ms. It is a larger model class that gave no measured gain.

中文：双侧转移使生成群从 S³ 扩大到 SO(4)（李代数维数实测为 6）。A5 上 0.979 对 0.991，S5 上与四元数同为随机水平，声明门为 INCONCLUSIVE；没有可测收益。

---

## 6. Octonion substrate / 八元数底座

Code: [hyperworld/octonion.py](../../hyperworld/octonion.py) (`omul`, `omul_cd`, `oexp`, `lmat`, `matrix_scan`, `naive_scan`, `OctoWorldSeq`, `lie_closure_dim`).

### 6.1 Why "replace qmul by omul" does not work

The quaternion model computes the state as a prefix **product** with an associative parallel scan. The octonions are alternative but **not associative**; the product of a chain depends on the bracketing, so a scan that multiplies partial results in tree order does not equal the sequential recurrence h_t = a_t h_{t−1}. Measured with float64 and random unit octonions (`analysis.json`):

![octonion scan](./figures/octonion_scan.png)

| T | naive octonion product scan (Hillis–Steele, `omul`) | 8×8 matrix scan (L(a_t) products) | quaternion product scan (control) |
|---|---|---|---|
| 2 | 0 (exact) | 1.1e-16 | 0 |
| 4 | 1.06 | 4.4e-16 | 3.3e-16 |
| 16 | 1.51 | 7.5e-16 | 7.8e-16 |
| 256 | 1.74 | 3.6e-15 | 3.7e-15 |

(Max absolute error against the sequential recurrence, float64, random unit elements. An error of this size means the scan returns a different state, not a rounding error: the state has norm 1.) The mean associativity defect |(ab)c − a(bc)| for random unit octonions is 1.09; for quaternions embedded in the first four slots it is 5e-16.

What does work is the **left-multiplication matrix** L(a) ∈ SO(8) of a unit octonion: h_t = L(a_t) h_{t−1}. Matrices are associative, so a parallel scan over 8×8 matrices equals the sequential recurrence up to rounding, at 8× the arithmetic per combine. For a = exp(g) with g a pure octonion, L(a) = exp(L(g)) (alternativity gives L(g)² = −|g|²), so every transition remains an exact Lie exponential. Restricted to quaternion-valued a (first four slots), the recurrence reduces to the quaternion one. In float32 the matrix scan drifts by 2.4e-6 (max absolute) and 2.1e-6 in the norm at T = 1000.

### 6.2 What the octonion substrate adds algebraically

| generated Lie algebra | dimension (measured by commutator closure) |
|---|---|
| quaternion L(i), L(j), L(k) on R⁴ | 3 (su(2)) |
| two-sided SO(4) | 6 |
| octonion L(e₁) … L(e₇) on R⁸ | **28 = so(8)** |
| commutators [L_i, L_j] alone | 21 = spin(7) |

So the octonion substrate's transition group is SO(8) with the orbit of e₀ being S⁷, against S³ for the quaternion state. That is the "new feature": a much larger transition group, in which 8-dimensional real representations of larger finite groups can in principle be embedded. By the quotient criterion of Shikder et al. (arXiv 2611.17162), a finite group is tracked at every length iff it is a quotient of the group generated by the transition matrices; for S5 the 4-dimensional standard representation has determinant equal to the sign, so ρ ⊕ ρ lies in SO(8) and S5 is representable in principle.

### 6.3 Experiments

| task | model | params | seeds solved (test ≥ 0.99) | test mean [95 % CI] | per-seed test |
|---|---|---|---|---|---|
| A5_2 | H | 672 | 4/5 | 0.991 [0.976, 1.000] | .963 .992 1 1 1 |
| A5_2 | O | 2248 | 3/5 | 0.988 [0.973, 0.999] | 1 .961 1 .980 .996 |
| S5_8 | R+H | 2587 | 0/5 | 0.010 [0.007, 0.013] | chance |
| S5_8 | R+O | 8903 | 0/5 | 0.011 [0.009, 0.014] | chance |

![group tasks](./figures/group_tasks.png)

- On A5 the octonion model matches the quaternion model within noise (claim gate INCONCLUSIVE: −0.004 [−0.021, +0.018]) with 3.3× the parameters.
- On S5_8 it does **not** learn the group, although the group is representable in principle (the repository already has an exact hand-built R+H solution, see its hyperworld report). Test accuracy is at chance (1/120 ≈ 0.008), like the quaternion model and SO(4). This matches the original repository's 4000-step S5_8 result (0/3 seeds for R+H); that report found 1/3 seeds at 20,000 steps per attempt, a longer protocol that was **not** rerun here. Representability is not learnability: with 9 restarts × 4000 steps these 5 seeds did not find the embedding. (Erratum: with 20 seeds the quaternion R+H model does solve S5_8 in about 15–30 % of seeds, so this 0/5 does not show that the optimiser cannot find it; the octonion model was not re-run on 20 seeds.)
- Cost per training step at B = 256 (`analysis.json`):

| model | T = 40 | T = 256 |
|---|---|---|
| quaternion, PyTorch | 12.9 ms | 16.4 ms |
| quaternion, CUDA | 2.87 ms | 2.88 ms |
| SO(4), CUDA | 3.23 ms | 3.26 ms |
| octonion matrix scan (PyTorch, no CUDA kernel) | 7.5 ms | 27.1 ms |

The octonion model is 2.6× (T=40) to 9.4× (T=256) slower per step than the CUDA quaternion model; against the PyTorch quaternion model it is 0.58× (faster, T=40) to 1.65× (slower, T=256) the time. A CUDA kernel for the 8×8 matrix scan has not been written; it is the obvious next step.

中文：把四元数乘积换成八元数乘积是**错的**：八元数不满足结合律，Hillis–Steele 乘积扫描从 T=4 起就与顺序递推不一致（最大误差 1.06，T=256 时 1.74）。正确做法是扫描左乘矩阵 L(a)∈SO(8)，实测与顺序递推一致（~1e-15）。李代数维数实测：四元数 3，双侧 SO(4) 为 6，八元数 L(e_i) 生成 so(8)（28），交换子给出 spin(7)（21）。理论上 S5（det=符号的 4 维表示，ρ⊕ρ∈SO(8)）可被表示，但训练 0/5 未学到；A5 上八元数与四元数持平（0.988 对 0.991）。八元数每步慢 2.6–9.4 倍（尚无 CUDA 内核）。

---

## 7. A control for the group results / 群任务对照

The original repository reports 100 % validation and test on 3/3 seeds for the quaternion A5 model on a CPU. On the GPU here the CUDA model solves 4/5 seeds and one seed stops at 0.963. To rule out a CUDA bug, the same protocol and seeds were run with the PyTorch backend on the same GPU (`group_control_torch.jsonl`):

| seed | CUDA test | torch (GPU) test |
|---|---|---|
| 0 | 0.963 | 0.889 |
| 1 | 0.992 | 0.994 |
| 2 | 1.000 | 1.000 |
| 3 | 1.000 | 1.000 |
| 4 | 1.000 | 0.998 |
| mean | 0.991 | 0.976 |

The PyTorch backend on the GPU is not better than CUDA, so the gap to the CPU report is training and numerics variance (different floating-point trajectories on GPU, early stopping at validation ≥ 0.9995 which does not guarantee extrapolation to length 1000), not a defect in the kernels. With n = 5 the two backends cannot be distinguished.

---

## 8. Negative results and limitations / 负面结果与局限

1. **No capability gain from any hypercomplex change** (weights, SO(4), octonions): section 4 shows a small, statistically detectable *loss*; sections 5–6 are INCONCLUSIVE.
2. **S5 stays unsolved** by every substrate in these 5-seed runs (0/5), as in the original repository's 3-seed run. *Erratum:* this is a small-sample result; see the note at the top.
3. **No extrapolation** past L16 on the streaming A5 task for any weight mode.
4. **Weight modes are slower** here (11–19 % fewer bytes/s), most likely because they are not fused.
5. **No octonion CUDA kernel**; the octonion numbers use the PyTorch matrix scan.
6. **Small samples**: n = 5 seeds per cell, one machine, one GPU shared with the desktop; the CIs are wide, and "INCONCLUSIVE" means the data cannot separate the models, not that they are equal.
7. **Scale**: all models have 0.7k–113k parameters; nothing here says what happens at LLM scale. The FineWeb text benchmark of the original reports could not be run (data not available locally).
8. **Platform**: Windows + one consumer GPU; no `torch.compile` or Triton comparison was possible, so a `torch.compile`-fused PyTorch baseline on Linux could narrow the kernel gain.
9. **Memory comparison** in graph modes is not like-for-like (section 3.2).

---

## 9. Literature / 文献

Checked by opening the page (arXiv ID, title as found):

- Zhang et al., *Beyond Fully-Connected Layers with Quaternions: Parameterization of Hypercomplex Multiplications with 1/n Parameters*, arXiv 2102.08597 — the PHM layer used in `phm4`.
- Shikder, Dey, Minac, Muller, *Symmetry in Time: A Representation Theory of Linear Recurrent Memory*, arXiv 2611.17162 — group tracking at every length iff the group is a quotient of the group generated by the transitions; the source of the "transition-generated group" framing in section 6.2.
- Barmase, *Quaternion-Tucker ZigZag Networks*, arXiv 2611.33983 — quaternion Hamilton GEMMs for 4× FFN compression; the fused GEMM that this report did not implement.
- Yamauchi, Nitta, Tamori, *Quaternion Self-Attention with Shared Scores*, arXiv 2605.24920 — quaternion attention, related to the mixer used here only as background.
- Smith, *Octonionic Rational Wave Numbers: Non-Associative Sequence Algebras, Moufang loops, G2*, arXiv 2610.28921 — a **number-theory** paper, not machine learning. Cited only for the algebraic background (alternative algebra, Artin's theorem, Moufang loops).
- Parcollet et al. — polar quaternion initialisation, used as the default in `QLinear`/`OLinear` (cited from memory of the quaternion-network literature, not re-opened for this report).

Found in a search but **could not be opened** (bot check on the host); not relied on: *Non-Abelian State Tracking with Quaternionic SSMs* (OpenReview Tf0qu9sPJG); O-SSM (Agourakis).

---

## 10. Reproduce / 复现

From the repository root, on a machine with an NVIDIA GPU, PyTorch with CUDA, ninja and a C++ compiler (MSVC on Windows):

```sh
python -m unittest discover -s tests                 # 57 tests; builds the CUDA extension on first use
python bench_hyperworld_cuda.py                      # writes results/bench_cuda.json
python run_hypercomplex_experiments.py analysis      # associativity, scan error, Lie dimensions, step cost
python run_hypercomplex_experiments.py group --seeds 5 --attempts 9
python run_hypercomplex_experiments.py group --seeds 5 --attempts 9 --tasks A5_2 --kinds H --backend torch --out group_control_torch.jsonl
python run_hypercomplex_experiments.py stream --seeds 5 --steps 1500
python run_hypercomplex_experiments.py summary       # experiments_summary.json (CIs, claim gates)
python plot_hypercomplex_report.py                   # figures/*.png
python reports/cuda_hypercomplex_20261130/make_tables.py   # the Markdown tables in this report
```

Use the CUDA backend in your own code:

```python
from hyperworld.models import HyperWorldSeq, ByteLM
from hyperworld.octonion import OctoWorldSeq
from hyperworld.qweights import convert_linears

model = HyperWorldSeq(V, C, 1, 1, backend="cuda")                    # fused scan kernels
model = HyperWorldSeq(V, C, 1, 1, backend="cuda", transition="two_sided")   # SO(4) state
lm = ByteLM("M5", backend="cuda"); convert_linears(lm, "qlinear")     # or "phm4", "olinear"
```

## 11. Files / 文件

| Path | Content |
|---|---|
| `hyperworld/cuda/` | CUDA kernels, bindings, JIT loader, autograd wrappers |
| `hyperworld/octonion.py`, `hyperworld/qweights.py` | octonion algebra and substrate; hypercomplex weight layers |
| `hyperworld/models.py`, `stream.py`, `algebra.py` | `backend` and `transition` options, device-constant cache |
| `tests/test_hyperworld_cuda.py`, `tests/test_hypercomplex.py` | 14 + 20 new tests |
| `bench_hyperworld_cuda.py`, `run_hypercomplex_experiments.py`, `plot_hypercomplex_report.py` | benchmark, experiments, figures |
| `reports/cuda_hypercomplex_20261130/results/` | `bench_cuda.json`, `analysis.json`, `group_runs.jsonl`, `group_control_torch.jsonl`, `stream_weight_runs.jsonl`, `experiments_summary.json` |
