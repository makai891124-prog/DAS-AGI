# hyperworld (Rust) — a Rust port of the DAS-AGI HyperWorld kernels
# hyperworld（Rust）— DAS-AGI HyperWorld 内核的 Rust 重构

Branch `feature/rust-port`, release `v0.4.0-rust`; H2Q cell network (module `h2q`, `hw h2q-*`): branch `feature/h2q-cell`, release `v0.5.0-h2q-cell`. MIT. Full measurements and caveats:
[`reports/rust_port_20261202/REPORT.md`](../reports/rust_port_20261202/REPORT.md),
[`reports/h2q_cell_20261202/REPORT.md`](../reports/h2q_cell_20261202/REPORT.md).

This crate re-implements, in dependency-light Rust (`rayon`, `serde`, `serde_json`, `matrixmultiply`, `libm`), the numerical core of the Python package
[`hyperworld/`](../hyperworld/): the quaternion / octonion scans and their backward passes, the exact finite-group and
quaternion-tracking tools of the "Symmetry in Time" analysis, and a complete CPU trainer for the A5 / S5 word problems
(forward, hand-written backward, clipping, AdamW). Since `v0.5.0` it also contains the core of
[H2Q-Transformer](https://github.com/makai891124-prog/H2Q-Transformer) (`h2q`): Hamilton-Kronecker layers, the two-stream reversible block
used as the cell of a scan-propagating network (attention, quaternion scan or Householder scan mixer), a byte-LM trainer, an A5 / S5 word trainer and a
parallel-instance trainer. It is **not** a replacement of the whole Python repository (see "Not ported").

本 crate 用 Rust（依赖 `rayon`、`serde`、`serde_json`、`matrixmultiply`、`libm`）重写了 Python 包 `hyperworld/` 的数值核心：四元数/八元数扫描及其反向、
"Symmetry in Time" 分析用到的精确有限群与四元数追踪工具、以及 A5 / S5 词问题的完整 CPU 训练器（前向、手写反向、梯度裁剪、AdamW）。
自 `v0.5.0` 起还包含 [H2Q-Transformer](https://github.com/makai891124-prog/H2Q-Transformer) 的核心（`h2q`）：哈密顿-克罗内克层、
作为扫描传播网络单一细胞的双流可逆块（混合器可选注意力、四元数扫描或 Householder 扫描）、字节语言模型训练器、A5 / S5 词问题训练器与并行实例训练器。
它**不是**整个 Python 仓库的替代品（见"未移植部分"）。

## Build and run / 构建与运行

```bash
cd rust
cargo build --release            # target/release/hw(.exe) and hyperworld.dll / libhyperworld.so
cargo test --release             # 47 integration tests: kernels 13, exact 13, model 11, h2q 10
cargo clippy --all-targets -- -D warnings && cargo fmt --check   # what CI runs
target/release/hw verify         # exact checks (30), exits non-zero on any failure
target/release/hw h2q-verify     # H2Q cell checks h1-h10 (goldens of the unmodified original, finite differences, reversible, parallel isolation, S5 tracking)
target/release/hw bench --budget 0.5 --out bench.json
target/release/hw train --task A5_2 --seeds 5          # A5 word problem, protocol of run_hyperworld_group.py
target/release/hw train --task A5_2 --dim 8 --seeds 5  # octonion substrate (matrix scan over L(a) in SO(8))
target/release/hw train --task S5_8 --seeds 20 --gens 24,33,109,55,46,11,53,79 --out s5.json   # Python's S5_8 generators
target/release/hw info
```

H2Q cell commands (`hw help` lists every flag):

```bash
target/release/hw h2q-bench --steps 5 --mem rev                                      # step time / memory of the shipped configuration
target/release/hw h2q-par-bench --instances 24 --threads-per 1 --dim 128 --depth 4 --mixer qscan   # K isolated instances
target/release/hw h2q-train --data <H2Q-Transformer>/data_wikitext/wiki.train.raw --valid <H2Q-Transformer>/data_wikitext/wiki.valid.raw --steps 400
target/release/hw h2q-words --task A5 --mixer qscan --instances 24 --steps 600 --stop-acc 0 --out a5.json
target/release/hw h2q-words --task S5 --gens 8 --mixer hscan --instances 24 --steps 6000 --curriculum 4 --out s5.json   # Householder scan: --house-k K, --no-house-gate
```

Requires Rust >= 1.85 (edition 2024). No GPU, no Python needed. `RAYON_NUM_THREADS` selects the thread count.
`RUSTFLAGS="-C target-cpu=native"` is optional; it gave no consistent gain in our measurements.

## Layout / 结构

| module | content |
|---|---|
| `real` | `Real` trait over `f32` / `f64` |
| `rng` | xoshiro256++ with `fork(seed, stream)` for reproducible parallel streams |
| `hc` | quaternion / octonion algebra generic over `D` (4 or 8): product, conjugate, `exp` of a pure part, 16 quadratic features, and their adjoints |
| `scan` | associative scans `h_t = c_t h_{t-1} + b_t` and prefix products, segmented (reduce, chain carries, apply), serial or parallel, forward and backward |
| `group` | finite subgroups of SU(2) as unit quaternions (Q8, 2T, 2O, 2I, dicyclic, Clifford): orders, centres, derived series, readout margins and the exact tracking certificates of `hyperworld/qtrack.py` |
| `word` | group word problems on A5 / S5 (permutation tables, `parse_task`), the A5 -> 2I/{±1} lift and the exact two-layer S5 construction |
| `qubit` | quaternion qubit dictionary, noise models, error horizon, chunked scan with group snap, Clifford+T eps-net, randomized benchmarking |
| `model` | `HwSeq<R, D>`: sign channels + quaternion (D=4) or octonion (D=8) channels, quadratic readout; fused (`Mode::Last`) and dense (`Mode::Dense`) dataflow |
| `train` | AdamW, global-norm clipping, `run_group` (the training protocol: curriculum, restarts, early stop) |
| `verify` | the 30 exact checks behind `hw verify` |
| `bench` | the throughput harness behind `hw bench` |
| `capi` | C ABI (`hw_*`) used by [`hyperworld/rust.py`](../hyperworld/rust.py) via `ctypes` |
| `h2q` | the H2Q-Transformer core and its cell network: `gemm` (matrixmultiply tiles over rayon), `ops` (LayerNorm, GELU, quaternion gate, causal attention, CE, adjoints), `model` (`H2Q<f32/f64>`, hand-written backward, stored / reversible activations), `scanmix` (quaternion scan mixer), `hscan` (Householder scan mixer), `train` (byte LM), `words` (A5 / S5 trainer with length curriculum), `parallel` (isolated instances, one private rayon pool each), `bench`, `verify` (checks h1-h10 behind `hw h2q-verify`) |

Library use:

```rust
use hyperworld::{hc, scan, model};
```

Python use (needs the library built):

```python
from hyperworld import rust
if rust.available():
    h = rust.prefix_product(a)   # a: (B, T, K, 4) float32/float64 numpy array, same layout as the torch package
```

## Fused vs dense / 融合与稠密

`Mode::Dense` computes the readout and the loss at every token, like the PyTorch model does. `Mode::Last` computes the
readout only at the last token of each sequence, which gives **identical loss and gradients** (tested to 1e-12) because
the loss only uses that position; it is an algorithmic shortcut that PyTorch and the CUDA path do not take. Throughput
numbers in the report are therefore always given for both.

## Not ported / 未移植

ByteLM, DASMind, BTEC, the Lean files and experiment e9 stay in Python / Lean. `HwSeq` does not implement
`readout='raw'/'both'`, `reset` and `two_sided`. Random streams differ from numpy / torch (xoshiro vs PCG64 / Philox), so
training runs are comparable in distribution, not bit for bit. For word problems with more than two generators the extra
generators are drawn with this crate's RNG, so they differ from numpy's; pass `--gens` to reproduce Python's task exactly.
The H2Q cell (`h2q`) has no dropout (the original trains with 0.1), no CUDA / GPU path (the GPU measurements are torch, in `hyperworld/h2q.py`),
no tiled attention (the attention is the naive O(T²) one, so scan mixers win at long T by construction) and a Householder scan that is sequential in time;
its word trainer uses dense per-prefix supervision, which is not the protocol of `run_h2q_cell.py`.
ByteLM、DASMind、BTEC、Lean 文件和实验 e9 仍留在 Python / Lean 中；`HwSeq` 不含 `readout='raw'/'both'`、`reset`、`two_sided`。
随机数流与 numpy / torch 不同，因此训练结果只在分布上可比，不是逐位一致。对 n > 2 的词问题，额外生成元由本 crate 的 RNG 抽取，
与 numpy 不同；需要与 Python 完全相同的任务时用 `--gens` 指定元素下标。
H2Q 细胞（`h2q`）没有 dropout（原版训练用 0.1）、没有 GPU 路径（GPU 数字来自 `hyperworld/h2q.py` 的 torch 实现）、注意力是朴素 O(T²)（因此长序列下扫描混合器的优势部分来自这一点）、Householder 扫描在时间上是顺序的；其词问题训练器使用逐前缀密集监督，与 `run_h2q_cell.py` 的协议不同。
