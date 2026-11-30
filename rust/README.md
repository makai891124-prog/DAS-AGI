# hyperworld (Rust) — a Rust port of the DAS-AGI HyperWorld kernels
# hyperworld（Rust）— DAS-AGI HyperWorld 内核的 Rust 重构

Branch `feature/rust-port`, release `v0.4.0-rust`, MIT. Full measurements and caveats:
[`reports/rust_port_20261202/REPORT.md`](../reports/rust_port_20261202/REPORT.md).

This crate re-implements, in dependency-light Rust (`rayon`, `serde`, `serde_json`), the numerical core of the Python package
[`hyperworld/`](../hyperworld/): the quaternion / octonion scans and their backward passes, the exact finite-group and
quaternion-tracking tools of the "Symmetry in Time" analysis, and a complete CPU trainer for the A5 / S5 word problems
(forward, hand-written backward, clipping, AdamW). It is **not** a replacement of the whole Python repository (see
"Not ported").

本 crate 用 Rust（仅依赖 `rayon`、`serde`、`serde_json`）重写了 Python 包 `hyperworld/` 的数值核心：四元数/八元数扫描及其反向、
"Symmetry in Time" 分析用到的精确有限群与四元数追踪工具、以及 A5 / S5 词问题的完整 CPU 训练器（前向、手写反向、梯度裁剪、AdamW）。
它**不是**整个 Python 仓库的替代品（见"未移植部分"）。

## Build and run / 构建与运行

```bash
cd rust
cargo build --release            # target/release/hw(.exe) and hyperworld.dll / libhyperworld.so
cargo test --release             # 37 integration tests: kernels 13, exact 13, model 11
cargo clippy --all-targets -- -D warnings && cargo fmt --check   # what CI runs
target/release/hw verify         # exact checks (30), exits non-zero on any failure
target/release/hw bench --budget 0.5 --out bench.json
target/release/hw train --task A5_2 --seeds 5          # A5 word problem, protocol of run_hyperworld_group.py
target/release/hw train --task A5_2 --dim 8 --seeds 5  # octonion substrate (matrix scan over L(a) in SO(8))
target/release/hw train --task S5_8 --seeds 20 --gens 24,33,109,55,46,11,53,79 --out s5.json   # Python's S5_8 generators
target/release/hw info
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
ByteLM、DASMind、BTEC、Lean 文件和实验 e9 仍留在 Python / Lean 中；`HwSeq` 不含 `readout='raw'/'both'`、`reset`、`two_sided`。
随机数流与 numpy / torch 不同，因此训练结果只在分布上可比，不是逐位一致。对 n > 2 的词问题，额外生成元由本 crate 的 RNG 抽取，
与 numpy 不同；需要与 Python 完全相同的任务时用 `--gens` 指定元素下标。
