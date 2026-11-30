### Training steps (forward + backward + clip + AdamW), tokens/s

| config | torch CPU (original) | torch GPU | torch GPU + graph | CUDA ext GPU | CUDA ext + graph | **Rust CPU, dense** | **Rust CPU, fused (last)** | Rust fused / CUDA+graph | Rust fused / torch CPU | Rust dense / torch CPU |
|---|---|---|---|---|---|---|---|---|---|---|
| HyperWorldSeq[R+H,K=1] B=256 T=40 | 643,301 | 962,646 | 8,638,070 | 2,771,800 | 30,723,074 | 7,266,019 | 60,129,184 | 1.96 | 93 | 11.3 |
| HyperWorldSeq[R+H,K=1] B=256 T=256 | 941,603 | 4,990,576 | 25,819,872 | 22,946,377 | 93,190,188 | 7,654,197 | 101,795,589 | 1.09 | 108 | 8.1 |
| HyperWorldSeq[R+H,K=32] B=64 T=256 | 96,146 | 1,055,497 | 1,821,011 | 6,728,542 | 10,376,188 | 181,420 | 3,807,488 | 0.37 | 40 | 1.9 |

### Octonion training steps (no CUDA kernel exists), tokens/s

| config | torch CPU | torch GPU | Rust CPU dense | Rust CPU fused | Rust fused / torch CPU | Rust fused / torch GPU |
|---|---|---|---|---|---|---|
| OctoWorldSeq[R+H,K=1] B=256 T=40 | 479,594 | 1,625,010 | 2,232,980 | 27,416,332 | 57 | 16.9 |
| OctoWorldSeq[R+H,K=4] B=64 T=256 | 154,522 | 653,803 | 604,910 | 12,910,954 | 84 | 19.7 |

### Rust ablations (tokens/s)

| config | f32 fused | f64 fused | f32 dense | f64 dense | f32/f64 (fused) | fused/dense (f32) |
|---|---|---|---|---|---|---|
| HyperWorldSeq[R+H,K=1] B=256 T=256 | 101,795,589 | 100,917,770 | 7,654,197 | 6,073,491 | 1.01 | 13.3 |
| HyperWorldSeq[R+H,K=1] B=256 T=40 | 60,129,184 | 42,773,601 | 7,266,019 | 5,585,556 | 1.41 | 8.3 |
| HyperWorldSeq[R+H,K=32] B=64 T=256 | 3,807,488 | 2,847,460 | 181,420 | 204,142 | 1.34 | 21.0 |
| OctoWorldSeq[R+H,K=1] B=256 T=40 | 27,416,332 | 21,903,743 | 2,232,980 | 1,774,851 | 1.25 | 12.3 |
| OctoWorldSeq[R+H,K=4] B=64 T=256 | 12,910,954 | 10,438,328 | 604,910 | 452,917 | 1.24 | 21.3 |

Portable build (x86-64 baseline) vs `-C target-cpu=native` (tokens/s, f32 fused):

| config | portable | native | native / portable |
|---|---|---|---|
| HyperWorldSeq[R+H,K=1] B=256 T=256 | 101,795,589 | 110,946,335 | 1.09 |
| HyperWorldSeq[R+H,K=1] B=256 T=40 | 60,129,184 | 64,483,627 | 1.07 |
| HyperWorldSeq[R+H,K=32] B=64 T=256 | 3,807,488 | 3,405,175 | 0.89 |
| OctoWorldSeq[R+H,K=1] B=256 T=40 | 27,416,332 | 26,398,556 | 0.96 |
| OctoWorldSeq[R+H,K=4] B=64 T=256 | 12,910,954 | 11,904,381 | 0.92 |

### Thread scaling (Rust, f32; speed-up over 1 thread)

| threads | HyperWorldSeq[R+H,K=1] B=256 T=256 | HyperWorldSeq[R+H,K=32] B=64 T=256 | prefix_product B=4 T=8192 K=8 (fwd+bwd) | prefix_product B=1 T=16384 K=64 (fwd+bwd) |
|---|---|---|---|---|
| 1 | 1.00x | 1.00x | 1.00x | 1.00x |
| 2 | 1.90x | 1.95x | 1.24x | 1.30x |
| 4 | 3.66x | 3.66x | 1.87x | 2.01x |
| 8 | 7.16x | 6.08x | 1.99x | 2.70x |
| 12 | 5.76x | 5.77x | 1.80x | 2.71x |
| 16 | 7.51x | 7.07x | 1.65x | 2.61x |
| 24 | 9.49x | 8.37x | 1.48x | 2.59x |

### Scan primitives (float32), million quaternion products / s (fwd+bwd)

| op | B | T | K | torch CPU | torch GPU | CUDA ext | Rust 1 thread | Rust auto | Rust auto / torch CPU | Rust auto / torch GPU | Rust auto / CUDA |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prefix_product | 256 | 40 | 1 | 1.4 | 1.6 | 21.7 | 54.1 | 61.7 | 43.1 | 39.72 | 2.84 |
| reset_scan | 256 | 40 | 1 | 0.2 | 0.9 | 15.6 | 33.5 | 33.3 | 145.9 | 36.78 | 2.13 |
| exp+quad | 256 | 40 | 1 | 3.6 | 13.9 | 68.6 | - | 35.9 | 10.0 | 2.57 | 0.52 |
| prefix_product | 512 | 1000 | 1 | 4.7 | 46.7 | 1,010.9 | 42.1 | 132.5 | 28.2 | 2.84 | 0.13 |
| reset_scan | 512 | 1000 | 1 | 0.6 | 19.2 | 594.1 | 20.1 | 34.4 | 53.2 | 1.79 | 0.06 |
| exp+quad | 512 | 1000 | 1 | 15.3 | 206.2 | 2,028.9 | - | 91.2 | 5.9 | 0.44 | 0.04 |
| prefix_product | 16 | 256 | 8 | 2.4 | 3.7 | 50.5 | 72.7 | 188.6 | 79.0 | 51.10 | 3.74 |
| reset_scan | 16 | 256 | 8 | 0.2 | 1.9 | 42.2 | 32.1 | 29.5 | 120.6 | 15.16 | 0.70 |
| exp+quad | 16 | 256 | 8 | 7.1 | 39.3 | 169.9 | - | 47.0 | 6.6 | 1.20 | 0.28 |
| prefix_product | 32 | 256 | 8 | 1.7 | 7.4 | 104.7 | 67.3 | 75.8 | 43.8 | 10.30 | 0.72 |
| reset_scan | 32 | 256 | 8 | 0.3 | 4.1 | 95.5 | 26.9 | 27.4 | 81.2 | 6.75 | 0.29 |
| exp+quad | 32 | 256 | 8 | 9.0 | 81.2 | 440.6 | - | 47.8 | 5.3 | 0.59 | 0.11 |
| prefix_product | 64 | 256 | 32 | 5.6 | 59.8 | 1,002.0 | 58.9 | 142.5 | 25.2 | 2.38 | 0.14 |
| reset_scan | 64 | 256 | 32 | 0.8 | 22.2 | 677.0 | 24.4 | 34.7 | 42.0 | 1.56 | 0.05 |
| exp+quad | 64 | 256 | 32 | 15.3 | 218.0 | 2,048.4 | - | 89.7 | 5.9 | 0.41 | 0.04 |
| prefix_product | 64 | 1000 | 32 | 3.1 | 31.5 | 2,174.0 | 55.3 | 174.8 | 56.1 | 5.54 | 0.08 |
| reset_scan | 64 | 1000 | 32 | 0.6 | 9.1 | 959.0 | 23.4 | 36.9 | 61.5 | 4.05 | 0.04 |
| exp+quad | 64 | 1000 | 32 | 16.3 | 175.2 | 1,624.8 | - | 109.5 | 6.7 | 0.62 | 0.07 |
| prefix_product | 4 | 8192 | 8 | 2.8 | 12.3 | 253.0 | 65.7 | 100.2 | 35.9 | 8.13 | 0.40 |
| reset_scan | 4 | 8192 | 8 | 0.5 | 7.4 | 319.2 | 25.8 | 27.9 | 60.1 | 3.78 | 0.09 |
| exp+quad | 4 | 8192 | 8 | 14.2 | 171.2 | 1,391.1 | - | 65.9 | 4.6 | 0.38 | 0.05 |
| prefix_product | 1 | 16384 | 64 | 3.0 | 37.3 | 1,123.6 | 53.3 | 142.9 | 47.9 | 3.84 | 0.13 |
| reset_scan | 1 | 16384 | 64 | 0.4 | 7.2 | 698.0 | 24.5 | 32.7 | 74.4 | 4.51 | 0.05 |
| exp+quad | 1 | 16384 | 64 | 16.2 | 184.7 | 1,866.5 | - | 100.7 | 6.2 | 0.55 | 0.05 |

### Exact toolkit, like-for-like: e5 (error-horizon experiment, full workload)

Same grid as `run_symmetry_in_time.py::e5_horizon`: 4 error sizes x 3 noise models x 24 trials, horizon 40 (r/c)^2 capped at 40000 steps.

| | seconds | speed-up |
|---|---|---|
| Python (torch/numpy) | 12.459 | 1x |
| **Rust** (24 threads) | 0.031 | **399x** |

Measured horizons (median first failure, steps) - the worst-case rows are deterministic and agree exactly; i.i.d. rows differ by sampling noise (different RNG, 24 trials):

| eps (rad) | worst case, Python | worst case, Rust | iid, Python | iid, Rust |
|---|---|---|---|---|
| 0.01 | 79 | 79 | 5613 | 6819 |
| 0.02 | 40 | 40 | 1707.5 | 1488.5 |
| 0.04 | 20 | 20 | 429.5 | 537 |
| 0.08 | 10 | 10 | 164 | 119.5 |

### `hw verify` (30 self-checks, e1-e8) vs the Python experiment scripts

**Not like-for-like**: `hw verify` is a reduced self-check suite (e.g. e5 is one error size, e7 runs a CPU roll-back test), so only the e5 row above is a fair speed comparison.

| | seconds |
|---|---|
| Python experiments e1-e8 (full workloads) | 26.41 |
| `hw verify`, all 30 checks | 0.36 |

### S5_8 (R+H, 2,587 parameters, 4000 steps x up to 9 attempts): does Rust learn the same task as often as Python?

| implementation | task generators | seeds | seeds solved (val >= 0.9) | test >= 0.99 | attempts | solved per attempt |
|---|---|---|---|---|---|---|
| Python original protocol (CPU) | Python (numpy draw) | 20 | 3/20 | 3/20 | 160 | 3/160 = 1.9% |
| Rust f32 | identical to Python (`--gens`) | 20 | 6/20 | 6/20 | 145 | 6/145 = 4.1% |
| Rust f32 | 2 standard + 6 drawn by the Rust RNG | 20 | 6/20 | 4/20 | 151 | 6/151 = 4.0% |

Two-sided Fisher exact test on seeds solved, Python 3/20 vs Rust 6/20 (same generators): p = 0.45.

### End-to-end A5_2 training (5 seeds, 4000 steps per attempt, up to 9 attempts, 672-parameter model)

| implementation | wall s (5 seeds) | s per attempt (wall; = CPU-s for 1-thread rows) | attempts per seed | mean test acc (256-1000) | seeds >= 0.99 |
|---|---|---|---|---|---|
| Python original, CPU, 5 processes x 1 thread | 19.7 | 9.4 | [1, 1, 1, 1, 2] | 0.979 | 2/5 |
| Rust f32, all threads (24 threads) | 1.05 | 0.15 | [1, 2, 2, 1, 1] | 0.984 | 3/5 |
| Rust f32, 1 thread (1 threads) | 3.71 | 0.53 | [1, 2, 2, 1, 1] | 0.976 | 3/5 |
| Rust f32, all threads, dense dataflow (24 threads) | 2.15 | 0.31 | [1, 2, 2, 1, 1] | 0.984 | 3/5 |
| Rust f64, all threads (24 threads) | 1.05 | 0.15 | [1, 2, 2, 1, 1] | 0.967 | 2/5 |

Rust statistics over more seeds (only possible because it is fast):

| model | seeds | wall s | mean test | seeds >= 0.99 | seeds = 1.000 |
|---|---|---|---|---|---|
| A5 H (672 params), f32 | 20 | 3.4 | 0.977 | 14/20 | 11/20 |
| A5 octonion O (2248 params), f32, 5 seeds | 5 | 1.4 | 0.975 | 4/5 | 4/5 |
