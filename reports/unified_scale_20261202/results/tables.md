# Auto-Generated Tables (`reports/unified_scale_20261202/results/tables.md`)

## 1. Google Colab Tesla T4 — WikiText-103 Byte-LM Scaling (10.24M fresh tokens, fp16)

| Config | Tier | Params | Layout / Mixer | Val BPB | Test BPB | Peak VRAM (GB) | tok/s | Wall (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `S_h2q_hamilton_heads` | S | 1,127,968 | hamilton/heads/attn | 3.3787 | 3.4385 | 0.72 | 64,992 | 163.4 |
| `S_h2q_hamilton_orig` | S | 1,127,968 | hamilton/orig/attn | 2.9521 | 3.0209 | 0.76 | 60,392 | 174.1 |
| `S_dense_matched` | S | 1,060,224 | dense/heads/attn | 2.6172 | 2.6533 | 0.39 | 67,150 | 159.6 |
| `M_h2q_hamilton_wide` | M | 2,681,344 | hamilton/heads/attn | 3.3655 | 3.4259 | 0.88 | 17,933 | 579.8 |
| `M_h2q_highrank32` | M | 2,898,304 | hamilton/heads/attn | 3.1682 | 3.2526 | 0.76 | 63,014 | 167.5 |
| `M_dense_matched_3.7m` | M | 3,926,528 | dense/heads/attn | 2.3102 | 2.3204 | 0.78 | 58,845 | 181.1 |

## 2. Local RTX 4070 Ti SUPER — XL WikiText-103 Byte-LM Scaling (32.77M fresh tokens, T=256, bf16)

| Config | Params | Structure / Mixer | Val BPB | Test BPB | Peak VRAM (GB) | tok/s | Wall (s) |
|---|---:|---|---:|---:|---:|---:|---:|
| `XL_h2q_hamilton_d2048_L24_r32` | 6,545,664 | hamilton/attn | 3.1774 | 3.2101 | 1.78 | 29,555 | 1117.7 |
| `XL_h2q_free_d2048_L24_r32` | 6,570,240 | free/attn | 2.9467 | 2.9738 | 1.78 | 29,784 | 1108.7 |
| `XL_dense_matched_13m` | 13,030,144 | dense/attn | 1.9604 | 1.9492 | 1.09 | 118,495 | 280.6 |
| `XL_dense_d1024_L24_38m` | 38,658,304 | dense/attn | 1.8659 | 1.8505 | 1.26 | 34,615 | 956.6 |
| `XL_dense_both_hybrid_15m` | 14,154,400 | dense/both | 2.1904 | 2.1883 | 1.73 | 36,702 | 904.4 |

## 3. Local RTX 4070 Ti SUPER — Context Scaling (T=128 vs T=512) & Decoupled Dense Mixers (10.24M tokens, bf16)

| Config | Seq T | Params | Structure / Layout / Mixer | Val BPB | Test BPB | VRAM (GB) | tok/s |
|---|---:|---:|---|---:|---:|---:|---:|
| `ctx_T128_h2q_orig` | 128 | 1,127,968 | hamilton/orig/attn | 2.9353 | 3.0008 | 0.76 | 161,192 |
| `ctx_T128_h2q_heads` | 128 | 1,127,968 | hamilton/heads/attn | 3.3525 | 3.4116 | 0.72 | 178,456 |
| `ctx_T128_dense_heads` | 128 | 11,154,688 | dense/heads/attn | 2.1391 | 2.1246 | 0.90 | 142,552 |
| `ctx_T128_dense_both` | 128 | 12,118,336 | dense/heads/both | 2.3332 | 2.3439 | 1.40 | 47,016 |
| `ctx_T512_h2q_orig` | 512 | 1,422,880 | hamilton/orig/attn | 3.0554 | 3.0847 | 0.76 | 144,752 |
| `ctx_T512_h2q_heads` | 512 | 1,422,880 | hamilton/heads/attn | 3.5425 | 3.5586 | 0.73 | 174,369 |
| `ctx_T512_dense_heads` | 512 | 11,449,600 | dense/heads/attn | 2.4155 | 2.4411 | 0.90 | 124,374 |
| `ctx_T512_dense_both` | 512 | 12,413,248 | dense/heads/both | 3.4938 | 3.5058 | 1.52 | 34,516 |
| `M_dense_qscan` | 128 | 6,697,792 | dense/heads/qscan | 3.5399 | 3.5879 | 0.99 | 55,867 |
| `M_dense_hscan` | 128 | 7,067,776 | dense/heads/hscan | 3.5346 | 3.5836 | 1.15 | 46,428 |

## 4. Non-Abelian State-Tracking Scaling (In-Dist 3..40, Val 40..256, Test 256..1000)

| Config | Task | Mixer | Supervision | Params | Seed | In-Dist (3..40) | Val (40..256) | Test (256..1000) | Wall (s) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `S5_32_hscan_base_last` | S5_32 | hscan | last | 58,552 | 0 | 0.0117 | 0.0156 | 0.0098 | 177.3 |
| `S5_32_hscan_base_last` | S5_32 | hscan | last | 58,552 | 1 | 0.0117 | 0.0215 | 0.0117 | 201.3 |
| `S5_32_hscan_wide_last` | S5_32 | hscan | last | 536,184 | 0 | 0.0098 | 0.0137 | 0.0039 | 246.2 |
| `S5_32_hscan_base_prefix` | S5_32 | hscan | prefix | 58,552 | 0 | 0.4785 | 0.0371 | 0.0098 | 87.6 |
| `S5_32_hscan_wide_prefix` | S5_32 | hscan | prefix | 536,184 | 0 | 0.6816 | 0.0781 | 0.0098 | 303.6 |
| `S5_32_hscan_large_prefix` | S5_32 | hscan | prefix | 1,172,856 | 0 | 0.9043 | 0.1621 | 0.0156 | 523.6 |
| `A5_2_attn_dense_1.6m_prefix` | A5_2 | attn | prefix | 613,692 | 0 | 0.2480 | 0.0254 | 0.0156 | 50.4 |
| `A5_2_attn_dense_8.5m_prefix` | A5_2 | attn | prefix | 3,198,524 | 0 | 0.2969 | 0.0332 | 0.0137 | 76.1 |
| `A5_2_attn_dense_8.5m_pos_prefix` | A5_2 | attn | prefix | 3,722,812 | 0 | 0.4316 | 0.0254 | 0.0195 | 76.5 |
| `S5_8_attn_dense_8.5m_prefix` | S5_8 | attn | prefix | 3,232,376 | 0 | 0.0605 | 0.0156 | 0.0059 | 76.9 |
| `S5_8_hscan_prefix_ctrl` | S5_8 | hscan | prefix | 55,480 | 0 | 0.3457 | 0.0234 | 0.0215 | 64.7 |

## 5. Colab T4 — Real WikiText-103 Next-Byte Bit Prediction (n=16 input bits, n_test=4096)

| Task | m_train | Majority | 1st-Order Linear | 1-NN Hamming | DAS OMP (d<=3, 16 terms) | OMP − Linear |
|---|---:|---:|---:|---:|---:|---:|
| `wt103_nextbyte_bit0` | 256 | 0.5430 | 0.5574 | 0.5801 | **0.5830** | +0.0256 |
| `wt103_nextbyte_bit0` | 1024 | 0.5430 | 0.5974 | 0.6133 | **0.6355** | +0.0381 |
| `wt103_nextbyte_bit0` | 4096 | 0.5430 | 0.5989 | 0.6074 | **0.6504** | +0.0515 |
| `wt103_nextbyte_bit2` | 256 | 0.5652 | 0.5823 | 0.5898 | **0.5879** | +0.0056 |
| `wt103_nextbyte_bit2` | 1024 | 0.5652 | 0.6079 | 0.5947 | **0.6057** | -0.0022 |
| `wt103_nextbyte_bit2` | 4096 | 0.5652 | 0.6179 | 0.5908 | **0.6240** | +0.0061 |
| `wt103_nextbyte_bit5` | 256 | 0.9492 | 0.9504 | 0.9463 | **0.9521** | +0.0017 |
| `wt103_nextbyte_bit5` | 1024 | 0.9492 | 0.9492 | 0.9326 | **0.9556** | +0.0064 |
| `wt103_nextbyte_bit5` | 4096 | 0.9492 | 0.9492 | 0.9355 | **0.9573** | +0.0081 |
| `wt103_nextbyte_bit6` | 256 | 0.7476 | 0.7573 | 0.7529 | **0.7822** | +0.0249 |
| `wt103_nextbyte_bit6` | 1024 | 0.7476 | 0.7583 | 0.7764 | **0.8232** | +0.0649 |
| `wt103_nextbyte_bit6` | 4096 | 0.7476 | 0.7615 | 0.8066 | **0.8079** | +0.0464 |
