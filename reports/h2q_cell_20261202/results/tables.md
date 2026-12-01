### Original vs torch fast port (GPU, fp16, B=24, T=128, 12 layers)

| configuration (1,127,968 parameters) | ms/step | tokens/s | peak VRAM GB | val BPB (400 steps) |
|---|---|---|---|---|
| `main.py` unmodified (original code, original attention layout) | 409.7 | 7,499 | 0.46 | - |
| same model in our harness (the original `main.py` classes imported unchanged) | 467.0 | 6,578 | 0.46 | 3.634 |
| `hyperworld.h2q`, original dataflow (two einsums per HKL), Hamilton matrix by one gather, SDPA attention | 130.6 | 23,518 | 2.20 | 3.650 |
| + materialise W once per step, batched dense matmuls | 56.5 | 54,385 | 0.68 | 3.647 |
| + fused AdamW  (= the `fast` path, original layout) | 34.3 | 89,628 | 0.68 | 3.650 |
| same, fixed (`heads`) attention layout | 34.3 | 89,578 | 0.66 | 3.872 |

### Rust CPU on the original configuration

Rust CPU, original configuration, 400 steps: 3,532 tokens/s (median step 870 ms), val BPB 3.653, peak RSS 328 MB, 371 s

### Token mixers on the GPU (torch, 200 steps)

| mixer | T=128 B=24 tok/s | VRAM GB | params M | T=1024 B=8 tok/s | VRAM GB | params M |
|---|---|---|---|---|---|---|
| attn_heads | 103,873 | 0.66 | 1.13 | 203,113 | 1.48 | 1.82 |
| qscan_cuda | 82,599 | 0.51 | 1.30 | 226,942 | 1.14 | 1.99 |
| both_cuda | 59,944 | 0.74 | 1.61 | 163,960 | 1.69 | 2.30 |
| qscan_torch | 34,014 | 0.66 | 1.30 | 73,213 | 1.67 | 1.99 |
| both_torch | 29,298 | 0.87 | 1.61 | 62,246 | 2.22 | 2.30 |
| hscan_torch | 37,070 | 0.93 | 2.05 | 44,095 | 2.46 | 2.05 |

### Model scale on one 16 GB GPU, 12 layers (torch)

| dim | params M (hamilton) | params M (dense) | VRAM GB (hamilton) | VRAM GB (dense) | ms/step (hamilton) | ms/step (dense) | tok/s (hamilton) | tok/s (dense) |
|---|---|---|---|---|---|---|---|---|
| 768 | 1.13 | 11.2 | 0.66 | 0.81 | 33.3 | 35.9 | 92,155 | 85,612 |
| 1536 | 1.67 | 43.5 | 1.21 | 1.83 | 33.7 | 44.3 | 91,262 | 69,418 |
| 3072 | 2.75 | 172.0 | 2.46 | 4.54 | 89.2 | 102.3 | 34,427 | 30,040 |
| 4608 | 3.83 | 385.4 | 3.90 | 8.50 | 171.9 | 197.8 | 17,871 | 15,529 |
| 6144 | 4.91 | 683.8 | 5.42 | 13.42 | 284.6 | 309.4 | 10,794 | 9,930 |

### Depth at dim 768, hamilton (torch), with and without activation checkpointing

| depth | params M | VRAM GB | ms/step | VRAM GB (checkpoint) | ms/step (checkpoint) | memory saved | time cost |
|---|---|---|---|---|---|---|---|
| 24 | 1.76 | 1.16 | 58 | 0.55 | 122 | 2.09x | 2.10x |
| 48 | 3.04 | 2.18 | 105 | 0.94 | 245 | 2.31x | 2.34x |
| 96 | 5.58 | 4.20 | 213 | 1.71 | 492 | 2.46x | 2.31x |
| 192 | 10.67 | 8.26 | 430 | 3.24 | 1041 | 2.55x | 2.42x |
| 384 | 20.84 | 16.36 | 11136 | 6.31 | 2010 | 2.59x | n/a (no-checkpoint run thrashes at the 16 GB limit) |

### Rust parallel instances, small cell (dim 128, depth 4): aggregate tokens/s, K instances x (24/K) threads

| mixer | K=1 x 24 thr | K=2 x 12 thr | K=4 x 6 thr | K=8 x 3 thr | K=12 x 2 thr | K=24 x 1 thr | K=24 / K=1 | RSS MB (K=1 -> 24) |
|---|---|---|---|---|---|---|---|---|
| Attn | 57,839 | 126,462 | 170,310 | 208,785 | 218,674 | 231,857 | 4.0x | 39 -> 559 |
| QScan | 66,079 | 142,631 | 217,723 | 292,278 | 318,060 | 381,794 | 5.8x | 30 -> 453 |
| Both | 41,720 | 83,601 | 132,346 | 152,895 | 173,359 | 199,581 | 4.8x | 43 -> 638 |
| HScan | 44,806 | 108,863 | 165,381 | 213,932 | 239,672 | 268,730 | 6.0x | 32 -> 501 |

### Rust parallel instances, full scale (dim 768, depth 12, attention, B=24, T=128)

| instances x threads | aggregate tok/s | per-instance tok/s | ms/step (slowest) | peak RSS GB |
|---|---|---|---|---|
| 1 x 24 | 3,705 | 3,705 | 829 | 0.29 |
| 2 x 12 | 4,788 | 2,394 | 1283 | 0.53 |
| 4 x 6 | 5,823 | 1,456 | 2110 | 1.03 |
| 8 x 3 | 6,242 | 780 | 3937 | 2.02 |
| 24 x 1 | 7,215 | 301 | 10218 | 5.88 |

### Rust sequence length, small cell, 16,384 tokens per step: tokens/s (peak RSS)

| mixer | T=128 | T=512 | T=2048 | T=8192 | T=32768 |
|---|---|---|---|---|---|
| qscan | 116,170 (148 MB) | 114,992 (147 MB) | 114,492 (148 MB) | 115,543 (148 MB) | 137,658 (285 MB) |
| hscan | 90,524 (157 MB) | 91,313 (157 MB) | 91,678 (156 MB) | 90,658 (157 MB) | 99,124 (304 MB) |
| attn | 108,856 (200 MB) | 75,791 (300 MB) | 15,482 (1102 MB) | 2,544 (4464 MB) | not run |

### Rust memory: stored vs reversible activations (dim 768, B=8, T=128)

| depth | params M | store MB | reversible MB | saved | store tok/s | reversible tok/s | time cost |
|---|---|---|---|---|---|---|---|
| 12 | 1.13 | 136 | 101 | 1.35x | 2,516 | 2,604 | -3.4% |
| 24 | 1.76 | 180 | 106 | 1.70x | 1,352 | 1,337 | +1.1% |
| 48 | 3.04 | 266 | 115 | 2.32x | 589 | 551 | +6.8% |
| 96 | 5.58 | 436 | 137 | 3.17x | 286 | 285 | +0.2% |

### Rust word problems, K parallel instances (one thread each)

| run | task | K | stop_acc / stop_len | steps min / median / max | solved (>=0.99 at T=512) | mean acc @512 | selected acc @512 | wall s | sum of instance s | RSS MB |
|---|---|---|---|---|---|---|---|---|---|---|
| A5_hscan_k1 | A5 | 1 | 0.0 / 0 | 600 / 600 / 600 | 1/1 | 1.000 | 1.000 | 12.9 | 12 | 334 |
| A5_hscan_k24 | A5 | 24 | 0.0 / 0 | 600 / 600 / 600 | 21/24 | 0.957 | 1.000 | 23.5 | 516 | 2708 |
| A5_qscan_k1 | A5 | 1 | 0.0 / 0 | 600 / 600 / 600 | 1/1 | 1.000 | 1.000 | 9.1 | 9 | 253 |
| A5_qscan_k24 | A5 | 24 | 0.0 / 0 | 600 / 600 / 600 | 22/24 | 0.956 | 1.000 | 17.7 | 388 | 1788 |
| A5_qscan_k24_stop128 | A5 | 24 | 0.999 / 128 | 100 / 200 / 600 | 17/24 | 0.914 | 1.000 | 15.5 | 180 | 3152 |
| A5_qscan_k24_stop32 | A5 | 24 | 0.999 / 0 | 100 / 100 / 300 | 3/24 | 0.581 | 0.766 | 8.2 | 93 | 2510 |
| S5g8_hscan_k1 | S5 | 1 | 0.999 / 0 | 6000 / 6000 / 6000 | 0/1 | 0.008 | 0.008 | 29.1 | 29 | 334 |
| S5g8_hscan_k24 | S5 | 24 | 0.999 / 0 | 1100 / 6000 / 6000 | 7/24 | 0.398 | 1.000 | 48.3 | 778 | 887 |
| S5g8_hscan_k24_stop128 | S5 | 24 | 0.999 / 128 | 1100 / 6000 / 6000 | 8/24 | 0.439 | 1.000 | 54.7 | 804 | 841 |

### Cell tasks (torch, restarts, mean +- sd over seeds)

| sweep | task | model | config | n | params | in-dist 3-40 | val 40-256 | test 256-1000 | test per seed |
|---|---|---|---|---|---|---|---|---|---|
| attn_d4 | A5_2 | H2Q-attn | d256/L4/hamilton/lr0.001 | 3 | 23,868 | 0.085 ± 0.013 | 0.032 ± 0.005 | 0.011 ± 0.006 | 0.02, 0.01, 0.01 |
| attn_dense | A5_2 | H2Q-attn | d128/L2/dense/lr0.003 | 3 | 58,556 | 0.088 ± 0.022 | 0.030 ± 0.004 | 0.016 ± 0.001 | 0.02, 0.02, 0.02 |
| attn_dense_d4 | A5_2 | H2Q-attn | d256/L4/dense/lr0.001 | 3 | 414,524 | 0.101 ± 0.021 | 0.033 ± 0.001 | 0.018 ± 0.004 | 0.02, 0.01, 0.02 |
| attn_pos | A5_2 | H2Q-attn | d128/L2/hamilton/pos/lr0.003 | 3 | 141,500 | 0.105 ± 0.017 | 0.027 ± 0.005 | 0.013 ± 0.002 | 0.02, 0.01, 0.01 |
| attn_pos_dense_d4 | A5_2 | H2Q-attn | d256/L4/dense/pos/lr0.001 | 3 | 676,668 | 0.105 ± 0.047 | 0.029 ± 0.005 | 0.010 ± 0.003 | 0.01, 0.01, 0.01 |
| hscan | A5_2 | H2Q-hscan | d128/L2/hamilton/lr0.003 | 3 | 46,972 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.954 ± 0.050 | 0.99, 0.99, 0.88 |
| hscan | A5_2 | H2Q-qhscan | d128/L2/hamilton/lr0.003 | 3 | 60,460 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.936 ± 0.006 | 0.93, 0.94, 0.94 |
| hscan | S5_8 | H2Q-hscan | d128/L2/hamilton/lr0.003 | 8 | 55,480 | 0.921 ± 0.209 | 0.878 ± 0.321 | 0.799 ± 0.306 | 0.79, 0.98, 0.96, 0.98, 0.01, 0.95, 0.89, 0.83 |
| hscan | S5_8 | H2Q-qhscan | d128/L2/hamilton/lr0.003 | 3 | 68,968 | 0.999 ± 0.001 | 0.911 ± 0.063 | 0.528 ± 0.331 | 0.29, 0.30, 1.00 |
| hscan_32 | A5_32 | H2Q-hscan | d128/L2/hamilton/lr0.003 | 3 | 50,812 | 0.809 ± 0.271 | 0.674 ± 0.449 | 0.463 ± 0.350 | 0.49, 0.88, 0.02 |
| hscan_32 | S5_32 | H2Q-hscan | d128/L2/hamilton/lr0.003 | 3 | 58,552 | 0.010 ± 0.007 | 0.023 ± 0.006 | 0.010 ± 0.005 | 0.02, 0.01, 0.00 |
| hscan_abl | S5_8 | H2Q-hscan_k1 | d128/L2/hamilton/lr0.003 | 3 | 39,880 | 0.047 ± 0.010 | 0.025 ± 0.005 | 0.014 ± 0.002 | 0.02, 0.01, 0.01 |
| hscan_abl | S5_8 | H2Q-hscan_k2 | d128/L2/hamilton/lr0.003 | 3 | 45,080 | 0.792 ± 0.293 | 0.361 ± 0.272 | 0.040 ± 0.038 | 0.01, 0.09, 0.02 |
| hscan_abl | S5_8 | H2Q-hscan_nogate | d128/L2/hamilton/lr0.003 | 3 | 51,320 | 0.167 ± 0.012 | 0.021 ± 0.003 | 0.006 ± 0.002 | 0.00, 0.01, 0.01 |
| hscan_ctl | A5_2 | H2Q-hscan_nogate | d128/L2/hamilton/lr0.003 | 3 | 42,812 | 1.000 ± 0.000 | 0.939 ± 0.086 | 0.691 ± 0.358 | 1.00, 0.88, 0.19 |
| main | A5_2 | H2Q-attn | d128/L2/hamilton/lr0.003 | 3 | 10,428 | 0.073 ± 0.005 | 0.031 ± 0.006 | 0.007 ± 0.005 | 0.01, 0.01, 0.00 |
| main | A5_2 | H2Q-both | d128/L2/hamilton/lr0.003 | 3 | 23,916 | 1.000 ± 0.000 | 0.949 ± 0.073 | 0.659 ± 0.323 | 0.20, 0.85, 0.92 |
| main | A5_2 | H2Q-qscan | d128/L2/hamilton/lr0.003 | 3 | 23,148 | 0.999 ± 0.002 | 0.915 ± 0.121 | 0.726 ± 0.320 | 0.92, 0.98, 0.28 |
| main | A5_32 | H2Q-attn | d128/L2/hamilton/lr0.003 | 3 | 14,268 | 0.016 ± 0.002 | 0.027 ± 0.002 | 0.014 ± 0.001 | 0.01, 0.02, 0.01 |
| main | A5_32 | H2Q-both | d128/L2/hamilton/lr0.003 | 3 | 27,756 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.976 ± 0.002 | 0.98, 0.98, 0.97 |
| main | A5_32 | H2Q-qscan | d128/L2/hamilton/lr0.003 | 3 | 26,988 | 0.995 ± 0.007 | 0.825 ± 0.248 | 0.665 ± 0.410 | 0.93, 0.09, 0.97 |
| main | S5_32 | H2Q-attn | d128/L2/hamilton/lr0.003 | 3 | 22,008 | 0.006 ± 0.000 | 0.020 ± 0.003 | 0.008 ± 0.006 | 0.01, 0.01, 0.00 |
| main | S5_32 | H2Q-both | d128/L2/hamilton/lr0.003 | 3 | 35,496 | 0.011 ± 0.007 | 0.021 ± 0.003 | 0.011 ± 0.005 | 0.01, 0.02, 0.01 |
| main | S5_32 | H2Q-qscan | d128/L2/hamilton/lr0.003 | 3 | 34,728 | 0.649 ± 0.451 | 0.226 ± 0.154 | 0.020 ± 0.010 | 0.01, 0.03, 0.02 |
| main | S5_8 | H2Q-attn | d128/L2/hamilton/lr0.003 | 3 | 18,936 | 0.021 ± 0.008 | 0.018 ± 0.001 | 0.010 ± 0.002 | 0.01, 0.01, 0.01 |
| main | S5_8 | H2Q-both | d128/L2/hamilton/lr0.003 | 3 | 32,424 | 0.564 ± 0.361 | 0.209 ± 0.182 | 0.028 ± 0.019 | 0.03, 0.05, 0.00 |
| main | S5_8 | H2Q-qscan | d128/L2/hamilton/lr0.003 | 3 | 31,656 | 0.981 ± 0.009 | 0.395 ± 0.089 | 0.032 ± 0.017 | 0.03, 0.05, 0.01 |
| s5_d4 | S5_8 | H2Q-both | d128/L4/hamilton/lr0.003 | 3 | 47,960 | 0.326 ± 0.355 | 0.091 ± 0.103 | 0.007 ± 0.001 | 0.01, 0.01, 0.01 |
| s5_d4 | S5_8 | H2Q-qscan | d128/L4/hamilton/lr0.003 | 3 | 46,424 | 0.923 ± 0.035 | 0.173 ± 0.023 | 0.008 ± 0.001 | 0.01, 0.01, 0.01 |
| s5_q32 | S5_8 | H2Q-both | d128/L2/hamilton/q32/lr0.003 | 3 | 72,504 | 0.597 ± 0.333 | 0.120 ± 0.090 | 0.017 ± 0.006 | 0.03, 0.01, 0.01 |
| s5_q32 | S5_8 | H2Q-qscan | d128/L2/hamilton/q32/lr0.003 | 3 | 71,736 | 0.927 ± 0.041 | 0.184 ± 0.057 | 0.015 ± 0.001 | 0.02, 0.01, 0.02 |
| s5_rounds2 | S5_8 | H2Q-both | d128/L2/hamilton/r2/lr0.003 | 3 | 32,424 | 0.419 ± 0.359 | 0.115 ± 0.115 | 0.021 ± 0.006 | 0.02, 0.01, 0.03 |
| s5_rounds2 | S5_8 | H2Q-qscan | d128/L2/hamilton/r2/lr0.003 | 3 | 31,656 | 0.947 ± 0.017 | 0.219 ± 0.058 | 0.006 ± 0.003 | 0.01, 0.00, 0.01 |

### Language model ablation (WikiText-2 bytes, 2000 steps, val BPB; ms/step of this table is contaminated, use the clean tables)

| config | params | val BPB (mean ± sd) | per seed | ms/step | peak VRAM GB |
|---|---|---|---|---|---|
| orig_layout | 1,127,968 | 2.914 ± 0.012 | 2.899, 2.929, 2.915 | 34.3 | 0.68 |
| heads_layout | 1,127,968 | 3.184 ± 0.030 | 3.154, 3.226, 3.172 | 45.3 | 0.66 |
| heads_free | 1,128,832 | 3.110 ± 0.007 | 3.113, 3.100, 3.117 | 41.5 | 0.66 |
| heads_rank4 | 832,912 | 3.317 ± 0.041 | 3.301, 3.374, 3.277 | 41.4 | 0.65 |
| heads_rank16 | 1,718,080 | 3.071 ± 0.025 | 3.037, 3.080, 3.095 | 46.3 | 0.66 |
| heads_gate_none | 1,127,968 | 3.228 ± 0.064 | 3.163, 3.316, 3.205 | 34.2 | 0.56 |
| heads_gate_component | 1,127,968 | 3.160 ± 0.028 | 3.121, 3.172, 3.187 | 35.9 | 0.66 |
| heads_per_layer_bank | 1,131,136 | 3.303 ± 0.038 | 3.342, 3.314, 3.252 | 142.2 | 0.65 |
| dense_dim768 | 11,154,688 | 2.307 ± 0.005 | 2.301, 2.312, 2.306 | 52.7 | 0.81 |
| dense_dim224_matched | 1,060,224 | 2.590 ± 0.009 | 2.588, 2.602, 2.580 | 118.5 | 0.39 |
| heads_both | 1,612,096 | 3.624 ± 0.064 | 3.714, 3.567, 3.590 | 83.8 | 0.74 |
| heads_qscan | 1,303,360 | 3.629 ± 0.010 | 3.615, 3.639, 3.634 | 69.2 | 0.51 |
| heads_both_nopos | 1,513,792 | 3.566 ± 0.011 | 3.565, 3.553, 3.579 | 81.6 | 0.74 |
| heads_hscan_nopos | 2,054,560 | 3.580 ± 0.004 | 3.583, 3.574, 3.582 | 115.5 | 0.93 |
| heads_hscan_nogate_nopos | 1,906,720 | 3.754 ± 0.006 | 3.761, 3.747, 3.754 | 80.6 | 0.92 |
