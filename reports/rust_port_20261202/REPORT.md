# A Rust port of the HyperWorld kernels: what it speeds up, what it does not
# HyperWorld 内核的 Rust 重构：加速了什么，没加速什么

Date / 日期: 2026-12-02 · Branch / 分支: `feature/rust-port` · Release / 版本: `v0.4.0-rust` · License: MIT

All numbers were measured on **one Windows machine: Intel Core i7-14650HX (24 hardware threads) and an NVIDIA GeForce RTX 4070 Ti SUPER**, the same machine as [`cuda_hypercomplex_20261130`](../cuda_hypercomplex_20261130/REPORT.md). The tables below are copied from [results/tables.md](./results/tables.md), which `bench_rust_vs_python.py report` generates from the raw JSON files in [results/](./results/). Figures are in [figures/](./figures/); commands to regenerate everything are in section 10.

下列数字均在**同一台 Windows 机器**（Intel i7-14650HX，24 个硬件线程；NVIDIA RTX 4070 Ti SUPER）上测得，与 CUDA 报告同机。表格取自 [results/tables.md](./results/tables.md)，由 `bench_rust_vs_python.py report` 从 [results/](./results/) 的原始 JSON 生成；图在 [figures/](./figures/)；重现命令见第 10 节。

Evidence tags / 证据标记: **[meas]** measured on this machine · **[test]** checked by an automated test · **[exact]** exact enumeration · **[infer]** an inference, not measured.

---

## 0. Summary / 摘要

| Question | Answer | 结论 |
|---|---|---|
| Does a Rust CPU implementation raise training throughput over the original (PyTorch CPU) path? | **Yes [meas].** Fused Rust: 93× / 108× / 40× tokens/s on the three HyperWorldSeq shapes. Only part of that is the language: Rust code with the *same dataflow as PyTorch* (`dense`) is 11.3× / 8.1× / 1.9×; the rest is an algorithmic shortcut (readout and loss only at the last token, identical loss and gradient) that neither PyTorch nor the CUDA extension take. | **能 [meas]。** 融合版 Rust 在三个形状上分别是原 CPU 路径的 93/108/40 倍；其中只有一部分来自语言本身——与 PyTorch 数据流相同的 `dense` 版是 11.3/8.1/1.9 倍，其余来自"只在最后一个 token 做读出与损失"的算法捷径（损失与梯度完全一致），PyTorch 和 CUDA 扩展都没有走这条捷径。 |
| Does it beat the CUDA extension on the GPU? | **Sometimes.** Fused Rust vs CUDA extension + CUDA graph: 1.96× faster at K=1, B=256, T=40; 1.09× at K=1, B=256, T=256; **0.37× (slower)** at K=32, B=64, T=256. The `dense` Rust path is slower than GPU + graph in all three shapes (0.84× / 0.30× / 0.10×). On scan primitives alone, the CUDA extension is 1.4–25× faster on 21 of 24 shapes. | **有时能。** 融合 Rust 对 CUDA 扩展+graph：K=1 小形状快 1.96 倍，K=1 长序列快 1.09 倍，K=32 **反而慢**（0.37 倍）；`dense` 版在三个形状上都慢于 GPU+graph；仅看扫描原语时，24 个形状里有 21 个 CUDA 扩展更快（1.4–25 倍）。 |
| Octonion substrate (no CUDA kernel exists) | **Rust is the fast octonion path [meas].** Fused Rust is 57× / 84× the PyTorch CPU path and 16.9× / 19.7× the PyTorch GPU path. | **八元数（尚无 CUDA 内核）**：Rust 融合版是 PyTorch CPU 的 57/84 倍、PyTorch GPU 的 16.9/19.7 倍。 |
| End-to-end A5 training (what a user waits for) | **≈ 19× less wall time, ≈ 18× per core [meas]**: 1.05 s vs 19.7 s for 5 seeds; 0.15 s vs 9.4 s per restart attempt. Accuracy is comparable (mean test 0.984 vs 0.979, 5 seeds; not a significant difference). | **A5 端到端训练**：墙钟约 19 倍、单核约 18 倍（5 个种子 1.05 s 对 19.7 s）；精度相当（0.984 对 0.979，n=5，差异不显著）。 |
| Exact toolkit (Symmetry in Time) | **399× on the like-for-like e5 workload [meas]**: 0.031 s vs 12.459 s. `hw verify` (30 checks) runs in 0.36 s, but it is a reduced suite and is **not** a like-for-like comparison with the 26.41 s Python experiments. | **精确工具箱**：同一工作量的 e5 实验快 399 倍（0.031 s 对 12.459 s）；`hw verify` 30 项 0.36 s，但那是缩减版，**不能**与 Python 的 26.41 s 直接比。 |
| Is it correct? | 37 Rust tests, 30 `hw verify` checks, 12 Python-vs-Rust parity tests (full Python suite 87 tests) all pass [test]. In float64 the Rust loss equals PyTorch's to 11 decimals and the gradient to 1e-10 relative. | 37 个 Rust 测试、30 项 `hw verify`、12 个 Python↔Rust 对照测试全部通过（Python 全套 87 个）；float64 下损失与 PyTorch 相同到 11 位小数，梯度相对误差 ≤ 1e-10。 |
| Does it give a new capability? | **No.** The S5 cross-check (section 8) shows R+H *can* solve S5_8 in about 15–30 % of seeds, in Python as well as Rust (3/20 vs 6/20, Fisher p = 0.45). That corrects the earlier "S5 is unsolved (0/5)" statements, which were a small-sample artefact; it is not a Rust-specific gain. | **没有新能力。** S5 对照（第 8 节）显示 R+H 在 Python 与 Rust 中都能在约 15%–30% 的种子上解出 S5_8（3/20 对 6/20，p=0.45），这更正了此前"S5 未解（0/5）"的说法——那是小样本假象，不是 Rust 带来的新能力。 |

The honest one-line summary: **Rust is a large CPU speed-up (and the fastest octonion path), competitive with a CUDA-graph GPU path at small shapes, and not a replacement for CUDA at large shapes.** It adds no modelling capability.

一句话：**Rust 是很大的 CPU 加速（也是最快的八元数路径），在小形状上能与 CUDA graph 的 GPU 路径竞争，在大形状上不能替代 CUDA；它不带来任何建模能力。**

---

## 1. Environment and method / 环境与方法

| Item | Value |
|---|---|
| CPU | Intel Core i7-14650HX, 24 hardware threads (`hw info`: `logical_cpus` 24, `rayon_threads` 24) |
| GPU | NVIDIA GeForce RTX 4070 Ti SUPER, 16 GB, **shared with the desktop session** |
| OS | Windows 10.0.26300 |
| Python side | Python 3.10.11, PyTorch 2.5.1+cu121, **16 torch CPU threads** |
| Rust side | rustc 1.100.1 (MSVC), edition 2024, `opt-level=3`, `lto="fat"`, `codegen-units=1`; deps `rayon`, `serde`, `serde_json`; **24 rayon threads** |
| Default build | portable x86-64 baseline (no `target-cpu=native`); the native build is reported separately |

**What is timed.** The training-step benchmark is the one of `bench_hyperworld_cuda.py`: the median wall-clock time of a full step (forward, loss, backward, gradient clipping at 1.0, AdamW), on the same shapes and with the same model definition. Python is measured by `bench_rust_vs_python.py run` with the same harness; Rust by `hw bench`. Tokens/s = B·T / step time.

**Caveats that matter for reading the ratios / 解读比值时必须注意:**

1. **Thread counts differ**: PyTorch CPU used 16 threads, Rust 24. The 1-thread Rust rows and the per-core e2e number remove that difference.
2. **Different random streams**: Rust uses xoshiro256++, not numpy/torch RNG. Throughput does not depend on it, but training runs are comparable in distribution only, not bit for bit.
3. **GPU noise**: the GPU also drives the desktop; a few percent of run-to-run noise is expected on GPU rows.
4. **All CPU benchmarks were run one after the other**, never concurrently. The Python S5 *wall-clock* seconds of section 8 were measured while cargo builds ran in the background; they are **not cited** anywhere in this report. Only the solved/unsolved counts from that run are used.
5. The torch CPU path is the *original* project code, not an optimised torch baseline; there is no `torch.compile` on Windows.

---

## 2. What was ported / 移植内容

Code: [rust/](../../rust/) (see [rust/README.md](../../rust/README.md)), the C-ABI bridge [hyperworld/rust.py](../../hyperworld/rust.py), tests [tests/test_rust_port.py](../../tests/test_rust_port.py), harness [bench_rust_vs_python.py](../../bench_rust_vs_python.py), CI [.github/workflows/rust.yml](../../.github/workflows/rust.yml). The work lives on the branch `feature/rust-port` and is **not merged into `main`**.

| Rust module | Python counterpart | Content |
|---|---|---|
| `hc` | `hyperworld/algebra.py`, `octonion.py` | quaternion / octonion product from one const-evaluated Cayley–Dickson table, `exp` of a pure part, 16 quadratic features, and their adjoints |
| `scan` | `hyperworld/scan.py`, `cuda/hw_kernels.cu` | associative scans h_t = c_t h_{t−1} + b_t, prefix products, reset scan, sign cumprod; segmented (reduce, chain carries, apply), serial or parallel; forward and backward |
| `model` | `models.py::HyperWorldSeq`, `octonion.py::OctoWorldSeq` | one const-generic `HwSeq<R, D>` (D = 4 or 8, `f32`/`f64`) with a hand-written backward; parameter layout equals the torch `state_dict` |
| `train` | `run_hyperworld_group.py::run_one` | AdamW (torch semantics), global-norm clipping, warm-up + cosine, curriculum, restarts, early stop |
| `group`, `word`, `qubit` | `qtrack.py`, `tasks.py`, `qubit.py` | exact finite subgroups of SU(2), A5/S5 word problems and the S5 two-layer construction, qubit dictionary, noise horizon, Clifford+T net, randomized benchmarking |
| `verify`, `bench` | `run_symmetry_in_time.py`, `bench_hyperworld_cuda.py` | the 30 exact checks behind `hw verify`; the throughput harness behind `hw bench` |
| `capi` | — | C ABI (`hw_*`) for `ctypes`, used by `hyperworld/rust.py` |

**Fused vs dense (the most important design point).** The model only uses the logits at the last token of each sequence. `Mode::Dense` computes the readout and loss at every padded position, exactly like the PyTorch graph does. `Mode::Last` (fused) computes them once per sample. Both give **identical loss and gradients** (tested to 1e-12, `dense_mode_has_identical_loss_and_gradient`). Every throughput number below is therefore given for both, so that the language/runtime effect (dense vs PyTorch) and the algorithmic effect (fused vs dense, 8.3–21×) are not mixed up. Because one-hot inputs make the first linear layer a column lookup, no matrix multiply is needed either.

**Scan layout** is `[B][T][K][4]`, the same as the CUDA extension. Long sequences are cut into segments: every segment reduces to one (c, b) pair in parallel, the pairs are chained sequentially, and every segment re-runs its recurrence from its carry-in in parallel. Below `PAR_MIN_PRODUCTS = 2^15` products the scan runs serially.

**Not ported / 未移植:** ByteLM, DASMind, BTEC, the Lean files and experiment e9 stay in Python / Lean. `HwSeq` has no `readout='raw'/'both'`, `reset` or `two_sided`. The CUDA extension is untouched and still the default GPU path.

---

## 3. Correctness evidence / 正确性证据

| Check | Result |
|---|---|
| `cargo test --release` | **37 passed** (kernels 13, exact 13, model 11) [test] |
| `cargo clippy --all-targets -- -D warnings`, `cargo fmt --check` | clean [test] |
| `hw verify` | **30 passed, 0 failed, 0.36 s** [exact] |
| Python parity suite `tests/test_rust_port.py` | **12 tests** pass; they load the Rust library through `ctypes` and compare with PyTorch / the Python toolkit [test] |
| Full Python suite (`python -m unittest discover -s tests`) | **87 tests OK** (75 earlier + 12 new) [test] |

Tolerances of the parity tests: scan forward vs the torch scan 1e-12, linear-scan backward vs autograd 1e-10, `qexp`/`quad` values 1e-13/1e-14 and gradients 1e-11/1e-12; model loss equal to 11 decimals and gradient within 1e-10 relative to the torch module in float64 (quaternion and octonion, with and without sign channels); float32 loss within 1e-4 of float64; AdamW + clipping vs `torch.optim.AdamW` within 1e-7; parallel vs serial scan 1e-11. Rust-only tests check the hypercomplex tables against independently written code, all backward passes against central finite differences, group axioms for 2I, the A5 isomorphism, S5 not being a quotient of any single quaternion channel, the e5 telescoping bound (never violated, worst case tight) and the e7 randomized-benchmarking decay.

中文：37 个 Rust 测试、clippy/fmt 干净、`hw verify` 30/30、12 个 Python↔Rust 对照测试（经 `ctypes` 调用 Rust 库并与 PyTorch 对比）、Python 全套 87 个测试均通过。float64 下损失与 PyTorch 相同到 11 位小数，梯度相对误差 ≤ 1e-10；float32 损失与 float64 差 ≤ 1e-4。

---

## 4. Training-step throughput / 训练步吞吐 [meas]

Forward + loss + backward + clip + AdamW, tokens per second.

![Training-step throughput](./figures/rust_training_throughput.png)

| config | torch CPU (original) | torch GPU | torch GPU + graph | CUDA ext GPU | CUDA ext + graph | **Rust CPU, dense** | **Rust CPU, fused** | fused / CUDA+graph | fused / torch CPU | dense / torch CPU |
|---|---|---|---|---|---|---|---|---|---|---|
| HyperWorldSeq[R+H,K=1] B=256 T=40 | 643,301 | 962,646 | 8,638,070 | 2,771,800 | 30,723,074 | 7,266,019 | 60,129,184 | 1.96 | 93 | 11.3 |
| HyperWorldSeq[R+H,K=1] B=256 T=256 | 941,603 | 4,990,576 | 25,819,872 | 22,946,377 | 93,190,188 | 7,654,197 | 101,795,589 | 1.09 | 108 | 8.1 |
| HyperWorldSeq[R+H,K=32] B=64 T=256 | 96,146 | 1,055,497 | 1,821,011 | 6,728,542 | 10,376,188 | 181,420 | 3,807,488 | 0.37 | 40 | 1.9 |

How to read it:

- **Rust (fused) vs the original CPU path: 40–108×.** About 8–21× of that is the fused shortcut (next table); the remaining 1.9–11.3× is what a compiled, allocation-free, hand-differentiated implementation gains over PyTorch's CPU graph with the *same* dataflow.
- **Rust (fused) vs PyTorch on the GPU in eager mode: 62× / 20× / 3.6×** (60.1 M / 0.96 M, 101.8 M / 4.99 M, 3.81 M / 1.06 M tokens/s).
- **Rust vs the best GPU path (CUDA extension + CUDA graph): 1.96× / 1.09× / 0.37×.** The win at K=1 is real but comes from the fused shortcut: the same-dataflow Rust (`dense`) is 0.84× / 0.30× / 0.10× of that GPU path. At K=32 (many channels, plenty of parallelism) the GPU path wins even against fused Rust.
- The CUDA extension's own earlier headline (1.9–6.1× over PyTorch GPU, 35–108× over the CPU path) is unchanged; this report adds the CPU comparison point.

### Octonion substrate (no CUDA kernel exists), tokens/s

| config | torch CPU | torch GPU | Rust CPU dense | Rust CPU fused | fused / torch CPU | fused / torch GPU |
|---|---|---|---|---|---|---|
| OctoWorldSeq[R+H,K=1] B=256 T=40 | 479,594 | 1,625,010 | 2,232,980 | 27,416,332 | 57 | 16.9 |
| OctoWorldSeq[R+H,K=4] B=64 T=256 | 154,522 | 653,803 | 604,910 | 12,910,954 | 84 | 19.7 |

The CUDA report found that octonions cost 2.6–9.4× more per step than CUDA quaternions *because no CUDA kernel exists*. The Rust octonion path removes most of that gap on the CPU. The octonion model uses the matrix scan over L(a) ∈ SO(8), because the plain product scan is invalid for non-associative octonions (tested in `kernels.rs`: `octonion_table_matches_independent_doubling`, `right_prefix_product_is_ordered_a1_to_at`).

### Ablations (Rust, tokens/s)

| config | f32 fused | f64 fused | f32 dense | f64 dense | f32/f64 (fused) | fused/dense (f32) |
|---|---|---|---|---|---|---|
| HyperWorldSeq[R+H,K=1] B=256 T=256 | 101,795,589 | 100,917,770 | 7,654,197 | 6,073,491 | 1.01 | 13.3 |
| HyperWorldSeq[R+H,K=1] B=256 T=40 | 60,129,184 | 42,773,601 | 7,266,019 | 5,585,556 | 1.41 | 8.3 |
| HyperWorldSeq[R+H,K=32] B=64 T=256 | 3,807,488 | 2,847,460 | 181,420 | 204,142 | 1.34 | 21.0 |
| OctoWorldSeq[R+H,K=1] B=256 T=40 | 27,416,332 | 21,903,743 | 2,232,980 | 1,774,851 | 1.25 | 12.3 |
| OctoWorldSeq[R+H,K=4] B=64 T=256 | 12,910,954 | 10,438,328 | 604,910 | 452,917 | 1.24 | 21.3 |

Portable build vs `-C target-cpu=native` (f32 fused): the ratio native/portable is 1.09, 1.07, 0.89, 0.96, 0.92 on the five configs. **Native gives no consistent gain** (the portable build has no AVX/FMA target features, `hw info`; I did not investigate why native does not help), so the default build is the portable one.

### Thread scaling, speed-up over 1 thread

![Thread scaling](./figures/rust_thread_scaling.png)

| threads | HyperWorldSeq[R+H,K=1] B=256 T=256 | HyperWorldSeq[R+H,K=32] B=64 T=256 | prefix_product B=4 T=8192 K=8 (fwd+bwd) | prefix_product B=1 T=16384 K=64 (fwd+bwd) |
|---|---|---|---|---|
| 1 | 1.00x | 1.00x | 1.00x | 1.00x |
| 2 | 1.90x | 1.95x | 1.24x | 1.30x |
| 4 | 3.66x | 3.66x | 1.87x | 2.01x |
| 8 | 7.16x | 6.08x | 1.99x | 2.70x |
| 12 | 5.76x | 5.77x | 1.80x | 2.71x |
| 16 | 7.51x | 7.07x | 1.65x | 2.61x |
| 24 | 9.49x | 8.37x | 1.48x | 2.59x |

Whole-model steps scale to ≈ 9.5× (K=1) and ≈ 8.4× (K=32) at 24 threads (the batch is split across threads). The i7-14650HX has 8 performance cores with hyper-threading plus 8 efficiency cores, so sub-linear scaling is expected **[infer]**. **The long-scan primitives scale poorly (1.5–2.7×)**: I did not profile why; the sequential carry chain and memory traffic are the likely causes **[infer]**. This is why the primitives lose to CUDA on long sequences (next section).

---

## 5. Scan primitives / 扫描原语 [meas]

Million quaternion products per second, forward + backward, float32. A selection of the 24 shapes; the full table is in [results/tables.md](./results/tables.md).

![Scan primitives](./figures/rust_primitives.png)

| op | B | T | K | torch CPU | torch GPU | CUDA ext | Rust 1 thread | Rust auto | Rust auto / torch CPU | Rust auto / CUDA |
|---|---|---|---|---|---|---|---|---|---|---|
| prefix_product | 256 | 40 | 1 | 1.4 | 1.6 | 21.7 | 54.1 | 61.7 | 43.1 | 2.84 |
| reset_scan | 256 | 40 | 1 | 0.2 | 0.9 | 15.6 | 33.5 | 33.3 | 145.9 | 2.13 |
| exp+quad | 256 | 40 | 1 | 3.6 | 13.9 | 68.6 | - | 35.9 | 10.0 | 0.52 |
| prefix_product | 16 | 256 | 8 | 2.4 | 3.7 | 50.5 | 72.7 | 188.6 | 79.0 | 3.74 |
| prefix_product | 512 | 1000 | 1 | 4.7 | 46.7 | 1,010.9 | 42.1 | 132.5 | 28.2 | 0.13 |
| exp+quad | 512 | 1000 | 1 | 15.3 | 206.2 | 2,028.9 | - | 91.2 | 5.9 | 0.04 |
| prefix_product | 64 | 1000 | 32 | 3.1 | 31.5 | 2,174.0 | 55.3 | 174.8 | 56.1 | 0.08 |
| reset_scan | 64 | 1000 | 32 | 0.6 | 9.1 | 959.0 | 23.4 | 36.9 | 61.5 | 0.04 |
| prefix_product | 1 | 16384 | 64 | 3.0 | 37.3 | 1,123.6 | 53.3 | 142.9 | 47.9 | 0.13 |

Over all 24 rows: Rust is **4.6–145.9×** the PyTorch CPU path (it replaces the Hillis–Steele doubling scan by an O(T) scan), but it beats the CUDA extension in only **3 of 24** rows, all small (B·T·K small enough that a GPU launch dominates): 2.84×, 2.13× and 3.74×. In the other 21 rows the CUDA extension is faster, by up to 25× (Rust/CUDA down to 0.04). A CPU does not replace a GPU for long scans; where the Rust port helps is the CPU-only user and the small-step regime. The `exp+quad` kernel has no single-thread entry (`-`) because it always runs through rayon.

---

## 6. Exact toolkit / 精确工具箱 [meas, exact]

### 6.1 Like-for-like: e5, the error-horizon experiment

`bench::toolkit_e5` runs the full workload of `run_symmetry_in_time.py::e5_horizon`: 4 error sizes × 3 noise models × 24 trials, horizon 40·(r/c)² capped at 40,000 steps.

| | seconds | speed-up |
|---|---|---|
| Python (torch/numpy) | 12.459 | 1× |
| **Rust** (24 threads) | 0.031 | **399×** |

Measured horizons (median first failure, steps). The worst-case rows are deterministic and **agree exactly** (79 / 40 / 20 / 10, tight against the Lean-proved bound 76.5 / 38.3 / 19.1 / 9.6); the i.i.d. rows differ by sampling noise (24 trials, different RNG), so only their order of magnitude should be compared:

| eps (rad) | worst case, Python | worst case, Rust | iid, Python | iid, Rust |
|---|---|---|---|---|
| 0.01 | 79 | 79 | 5613 | 6819 |
| 0.02 | 40 | 40 | 1707.5 | 1488.5 |
| 0.04 | 20 | 20 | 429.5 | 537 |
| 0.08 | 10 | 10 | 164 | 119.5 |

### 6.2 Not like-for-like: `hw verify` vs the Python experiment scripts

`hw verify` is a reduced self-check suite (e.g. e5 uses one error size, e7 runs a CPU roll-back test), so its 0.36 s must not be divided into the Python 26.41 s (e1 0.061, e2 1.622, e3 1.544, e4 0.052, e5 12.459, e6 2.636, e7 5.073 on the GPU, e8 2.967). Only the e5 row above is a fair speed comparison.

---

## 7. End-to-end A5 training / 端到端训练 [meas]

The protocol of `run_hyperworld_group.py::run_one`: batch 256, 4000 steps per attempt, up to 9 attempts, curriculum 5 → 40, lr 1e-2 (10 % warm-up then cosine), clip 1.0, restart if validation < 0.9 at the halfway step, stop at validation ≥ 0.9; 672-parameter R+H model on A5 with two generators; test on lengths 256–1000.

| implementation | wall s (5 seeds) | s per attempt (wall; = CPU-s for 1-thread rows) | attempts per seed | mean test acc (256–1000) | seeds ≥ 0.99 |
|---|---|---|---|---|---|
| Python original, CPU, 5 processes × 1 thread | 19.7 | 9.4 | [1, 1, 1, 1, 2] | 0.979 | 2/5 |
| Rust f32, all threads (24) | 1.05 | 0.15 | [1, 2, 2, 1, 1] | 0.984 | 3/5 |
| Rust f32, 1 thread | 3.71 | 0.53 | [1, 2, 2, 1, 1] | 0.976 | 3/5 |
| Rust f32, all threads, dense dataflow | 2.15 | 0.31 | [1, 2, 2, 1, 1] | 0.984 | 3/5 |
| Rust f64, all threads | 1.05 | 0.15 | [1, 2, 2, 1, 1] | 0.967 | 2/5 |

- **≈ 19× less wall time (19.7 s / 1.05 s) and ≈ 18× per core (9.4 s / 0.53 s per attempt).** Attempt counts differ because the RNG differs, so compare *per attempt*, not total seconds.
- The accuracy gap (0.979 vs 0.984, 2/5 vs 3/5 seeds ≥ 0.99, n = 5) is not significant.
- The fused shortcut accounts for about a factor 2 here (2.15 s dense vs 1.05 s fused); the training step is not the only cost at this tiny model size.
- The earlier CUDA report's end-to-end A5 run took 48.5 s (CUDA) and 96.0 s (PyTorch GPU), slower than this CPU baseline: a 672-parameter model at B = 256 is too small to keep a GPU busy. (Different run and attempt counts, so only the order of magnitude is meaningful.)
- Because it is fast, Rust can afford more seeds: **20 seeds in 3.4 s, mean test 0.977, 14/20 seeds ≥ 0.99 and 11/20 exactly 1.000.** An octonion O model (2,248 parameters) over 5 seeds: 1.4 s, mean test 0.975, 4/5 ≥ 0.99, similar to the quaternion model (consistent with the CUDA report: no advantage on A5).

---

## 8. S5 cross-check and an erratum / S5 对照与勘误 [meas]

While checking that Rust trains the same task as Python I ran the S5_8 task (R+H, 2,587 parameters, 4000 steps × up to 9 attempts, 20 seeds).

| implementation | task generators | seeds | solved (val ≥ 0.9) | test ≥ 0.99 | attempts | solved per attempt |
|---|---|---|---|---|---|---|
| Python original protocol (CPU) | Python (numpy draw) | 20 | 3/20 (seeds 13, 15, 19) | 3/20 | 160 | 1.9 % |
| Rust f32 | identical to Python (`--gens`) | 20 | 6/20 | 6/20 | 145 | 4.1 % |
| Rust f32 | 2 standard + 6 drawn by the Rust RNG | 20 | 6/20 | 4/20 | 151 | 4.0 % |

Two-sided Fisher exact test on seeds solved, Python 3/20 vs Rust 6/20 with the same generators: **p = 0.45**, so there is no evidence that either implementation learns S5 more often.

**Finding 1: a generator mismatch.** For tasks with more than two generators the Rust crate originally drew the extra generators with its own RNG, so `S5_8` in Rust was not Python's `S5_8` (the first two generators are the standard ones; the other six differed). I added `GroupRun::gens` / `hw train --gens i0,i1,…` and pinned Python's generators `24,33,109,55,46,11,53,79`; the second row above uses them. A5_2 (two generators) was never affected. A test (`pinned_generators_*`) covers the override and its validation.

**Finding 2 (erratum to the CUDA report).** The CUDA report ([REPORT.md](../cuda_hypercomplex_20261130/REPORT.md), sections 0, 5–8) says S5 "stays unsolved by every substrate (0/5)" and "the optimiser did not find the embedding". With 20 seeds the original Python protocol solves 3/20 (15 %), Rust 6/20 (30 %). If the per-seed solve rate is 15 %, the probability of seeing 0/5 is 0.85⁵ = 44 %; at 30 % it is 17 %. The earlier **0/5 was a small-sample artefact**, not evidence that R+H cannot learn S5. (The first 13 seeds, 0–12, all fail under this protocol, so a 5-seed run starting at seed 0 sees nothing.) The claims about SO(4) and the octonion substrate on S5 (0/5, chance level) were likewise too weak to separate them from the quaternion model; they are **inconclusive**, not negative, until they are run on ≥ 20 seeds. Nothing in this report says S5 is "learned more reliably in Rust": the difference is not significant.

This is also not a new capability: the same R+H model solves S5_8 in the original repository (1/3 seeds at 20,000 steps in its hyperworld report). What Rust adds is the ability to run 20 seeds in minutes instead of hours.

---

## 9. Limits, and what was not done / 局限与未做事项

- **Not a GPU replacement.** At K=32 and for long scans the CUDA extension is faster than the best Rust path (0.37× and 0.04–0.14×).
- **The fused shortcut could be ported to PyTorch/CUDA**: computing the readout and loss only at the last token would give those paths a similar saving. The headline 40–108× is therefore partly a statement about the original code's dataflow, not only about Rust vs Python; the dense rows (1.9–11.3×) are the language-only number.
- **Poor thread scaling of long scans** (1.5–2.7× at 24 threads) is an open performance problem.
- **Possible future gains, not measured:** caching `sin`/`cos`/`sqrt` between the forward and backward `exp` (the backward recomputes them; estimated 10–15 %, **[infer]**), explicit SIMD, a Rust octonion CUDA kernel.
- The 16 vs 24 thread difference, the different RNG, and GPU sharing are described in section 1.
- `hw verify` is a reduced suite; Lean files are not ported and nothing here relates to the Riemann Hypothesis.
- Only one machine (Windows, i7-14650HX) was measured. The CI workflow builds, lints, tests and runs `hw verify` on Ubuntu and Windows (green on commit `ed7a733`); performance numbers exist for Windows only.
- **CI found one fragile test.** The first CI run failed on both OSes because the A5 training test asserted a single seed (length-256..1000 accuracy 0.889 on Linux, 0.947 on Windows vs a 0.95 bar, while the local run passed). The code was unchanged; thread count and the platform libm change the last bits and training amplifies them (the same protocol gave 0.91–1.00 over 36 local runs at 1, 2 and 24 threads). The test now checks five seeds (validation > 0.9 each, ≥ 2 above 0.95, mean > 0.9). Exact-result tests are not affected, and the same applies to any single-seed number in this report: it is reproducible on one machine and one thread count only. / CI 暴露了一个脆弱测试：A5 训练测试原先只断言单个种子（Linux 0.889、Windows 0.947，低于 0.95 门槛，本机却通过）。代码未变；线程数与平台 libm 改变末位比特，训练过程放大差异（同一协议在本机 1/2/24 线程 36 次运行中为 0.91–1.00）。现改为五个种子的分布检查（每个验证 > 0.9、至少 2 个 > 0.95、均值 > 0.9）。精确结果测试不受影响；本报告中的单种子数字同理，仅在同一机器和线程数下可复现。

---

## 10. Reproduction / 重现

```powershell
# Rust: build, test, self-check (cargo >= 1.85)
cd rust
cargo build --release
cargo test --release
cargo clippy --all-targets -- -D warnings; cargo fmt --check
target\release\hw.exe verify
target\release\hw.exe bench --budget 0.5 --out ..\reports\rust_port_20261202\results\bench_rust_portable.json
target\release\hw.exe bench --sections toolkit --out ..\reports\rust_port_20261202\results\bench_rust_toolkit.json
target\release\hw.exe train --task A5_2 --seeds 5 --out a5.json
target\release\hw.exe train --task S5_8 --seeds 20 --gens 24,33,109,55,46,11,53,79 --out s5.json

# Python side and tables (run the two sides one after the other, never concurrently)
cd ..
python bench_rust_vs_python.py run --parts primitives,models,octo,toolkit,e2e,s5
python bench_rust_vs_python.py report
python -m unittest discover -s tests
```

`RAYON_NUM_THREADS=N` selects the Rust thread count; `RUSTFLAGS="-C target-cpu=native"` builds the native variant (`bench_rust_native.json`).

## 11. Files / 文件

- [rust/](../../rust/): the crate (`src/`, `tests/`, `README.md`, `Cargo.toml`, `Cargo.lock`).
- [hyperworld/rust.py](../../hyperworld/rust.py), [tests/test_rust_port.py](../../tests/test_rust_port.py), [bench_rust_vs_python.py](../../bench_rust_vs_python.py).
- [results/](./results/): `bench_python.json`, `bench_rust_portable.json`, `bench_rust_native.json`, `bench_rust_toolkit.json`, `verify_rust.json`, `train_rust_*.json`, `tables.md`.
- [figures/](./figures/): `rust_training_throughput.png`, `rust_thread_scaling.png`, `rust_primitives.png`.
