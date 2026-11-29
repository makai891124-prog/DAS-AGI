# DASMind: a local ternary LLM with long-term memory

DASMind runs [PrismML Ternary-Bonsai](https://huggingface.co/prism-ml) language models, Qwen3 networks with weights in {−1, 0, +1}, entirely on your own computer. It includes:

- its own C++ inference kernel for ARM NEON and I8MM;
- a scheduler that batches concurrent chats and drafts tokens speculatively;
- an SQLite memory that persists facts and conversations across sessions and restarts;
- an offline web app, a terminal chat and a one-command installer.

No account, cloud service or telemetry is involved. Models are downloaded once and checked against pinned SHA-256 digests.

中文：DASMind 是一个完全本地运行的三值（{−1, 0, +1}）大语言模型应用，包含：

- 自研 C++ NEON/I8MM 推理内核；
- 连续批处理与自适应提示查找投机解码；
- 基于 SQLite 的跨会话长期记忆（二值超向量 + FTS5）；
- 离线中文网页界面、命令行对话和一键安装脚本，macOS 上自动生成 `DASMind.app`。

数据全部保存在本机 `~/.dasmind`。中文评估报告见 [reports/dasmind_20261128](../reports/dasmind_20261128/dasmind_report.pdf)；剪枝、激活稀疏、投机解码与 M4 加速实验见 [reports/dasmind_prune_20261129](../reports/dasmind_prune_20261129/dasmind_prune_report.pdf)。

## Install

You need a 64-bit ARM CPU with the Armv8.6 I8MM extension. That means Apple M2 or newer (development and all measurements used an Apple M4), or, untested, an ARM Linux machine such as AWS Graviton3. You also need clang++ and Python 3.10 or newer. Apple M1 lacks I8MM and is not supported.

```sh
cd dasmind
./install.sh                  # venv, kernel build, bonsai-1.7b download, ~/Applications/DASMind.app
./install.sh --mirror         # models from hf-mirror.com, packages from the TUNA PyPI mirror
./install.sh --model bonsai-4b
```

The installer creates `~/.dasmind/venv` and links `~/.local/bin/dasmind`. It then compiles the kernel with `-mcpu=apple-m4` on M4 and `-march=armv8.6-a+i8mm+dotprod+fp16` elsewhere, and downloads the model (463 MB for 1.7B). Set `DASMIND_HOME` to keep everything somewhere else.

## Use

| Command | What it does |
|---|---|
| Open `~/Applications/DASMind.app` | Starts the server if needed and opens the chat page |
| `dasmind serve --open` | Web app on http://127.0.0.1:8765 |
| `dasmind chat` | Terminal chat sharing the same sessions and memory |
| `dasmind stop` | Stops a running server; the status tab has the same button |
| `dasmind download bonsai-4b` | Adds another model (1.7B, 4B or 8B); switch models in the status tab |
| `dasmind models` | Lists models and the data directory |
| `dasmind serve --prune ffn:up:0.5` | Runs a pruned model (opt-in; see [Pruning and draft models](#pruning-and-draft-models)) |
| `dasmind serve --model bonsai-8b --draft bonsai-1.7b` | Lossless speculative decoding with a smaller draft model |
| `dasmind prune --model bonsai-4b --out r.json dense ffn:up:0.5` | Measures the capability and speed cost of pruning plans on your machine |

The web app keeps several sessions with their full history. It streams replies and shows the memories it retrieved for each answer. You can search, add and delete memories, summarize a session into memories, and change the sampling and memory settings. Statements such as "请记住…", "remember that…" or "my name is…" are stored as facts. Other turns are stored as low-importance episodes. Memories from other sessions are retrieved automatically and added to the prompt.

The server binds to 127.0.0.1. It rejects requests whose Host header is not a loopback name and cross-origin or form-encoded writes. It is meant for one local user, not for exposure on a network.

## How it works

| Part | File | Technique |
|---|---|---|
| Kernel | [kernel/dasmind_kernel.cpp](./dasmind/kernel/dasmind_kernel.cpp) | PQ2_0 weights (2-bit codes, one fp16 scale per 128) are repacked into 4-row bit-plane tiles. A single shift and mask produces SDOT/SMMLA operands; activations are int8 with one scale per 128 values; fp16 KV cache; thread pool pinned to user-interactive QoS. Kernel v1 also quantizes activations in parallel, fuses SwiGLU with int8 requantization for multi-token batches and shares each K/V row across the query heads of a GQA group; it is bit-identical to v0. Default threads: all P-cores plus up to 4 E-cores, leaving 2 free (8 on M4). |
| Engine | [engine.py](./dasmind/engine.py), [gguf.py](./dasmind/gguf.py) | GGUF reader, YaRN RoPE, ctypes binding, kernel build cached by source mtime |
| Scheduler | [generate.py](./dasmind/generate.py) | One forward batch per step for all decoding streams plus one prefill chunk. KV slots reuse the longest common token prefix. Prompt-lookup drafts, or drafts from a smaller model (`--draft`), are verified in one batched call. A cost model chooses the draft length from measured step times and acceptance; the draft model catches up on the prompt only when drafting pays. Greedy output is bit-identical. |
| Memory | [memory.py](./dasmind/memory.py) | 1024-bit SimHash-style hypervector per memory, NEON popcount scan in the kernel. Candidates are the Hamming top-64 plus a BM25 lookup of hashed features in SQLite FTS5. Reranked by IDF-weighted lexical overlap, Hamming similarity, importance and recency. |
| Pruning | [prune/](./dasmind/prune/) | Calibration statistics (block influence, FFN activation magnitudes, token frequencies) and plans: layer/sublayer removal (ShortGPT, Gromov, attention-only, greedy NLL search), threshold-based FFN activation sparsity run by a sparse kernel path, static FFN width pruning, and a reduced vocabulary for drafts. |
| App | [chat.py](./dasmind/chat.py), [server.py](./dasmind/server.py), [static/index.html](./dasmind/static/index.html), [cli.py](./dasmind/cli.py) | Standard-library HTTP server with server-sent events and a single offline HTML page |

The only runtime dependencies are NumPy and Hugging Face `tokenizers`. The kernel is checked against a PyTorch fp32 forward pass of the dequantized model ([verify_kernel.py](./tools/verify_kernel.py)). On four prompts the KL divergence of the next-token distribution is at most 0.0017. Because activations are int8, greedy continuations can drift: the four 32-token continuations matched the reference for 32, 32, 24 and 31 tokens.

## Measured speed (Apple M4, 16 GB, Ternary-Bonsai-1.7B)

Tokens per second, best of several runs on a machine with other applications open. llama.cpp is PrismML's fork (build 12232, commit `f70247610`) measured with `llama-bench` and `llama-batched-bench`, best of 3 samples. PyTorch 2.9.1 runs the dequantized model with stock Hugging Face `transformers`.

| Workload | DASMind CPU, 6 threads | llama.cpp CPU, 6 threads | llama.cpp Metal GPU | PyTorch MPS fp16 |
|---|---|---|---|---|
| Decode, empty context | **130.9** | 115.6 | 120.0 | 15.6 |
| Decode after 1,024 tokens | 96.3 | 51.7 (63.6 with 4 threads) | **104.6** | — |
| Prefill 512 tokens | 330.9 (369.8 with 8 threads) | 315.7 (364.6 with 8 threads) | **993.9** | 721.2 |
| 16 concurrent streams, total decode | 294 | 172.4 | **305.1** | — |

DASMind is faster than llama.cpp on the CPU for decode, decode with context and batched decode with the 1.7B and 4B models, and roughly equal on prefill. The Metal GPU backend remains about 2.7× faster at prefill and slightly faster with long contexts. DASMind does not use the GPU. With the 4B model, decode runs at 61.3 tok/s (llama.cpp CPU 54.0, Metal 63.1). With the 8B model the lead is gone: 38.5 tok/s against 40.0 for llama.cpp CPU and 41.5 for Metal. At that size both CPU kernels reach about 70% of the M4's nominal memory bandwidth.

Prompt-lookup speculation helps when the answer repeats its input: 1.56× when repeating a sentence, 1.26× when summarizing and 1.17× when editing code. On open-ended questions it gives 0.96–1.0×, so it switches itself off when drafts keep failing.

On chat turns through the app with 10,000 stored memories, the time to first token is 62–170 ms. Memory search over 50,000 memories takes 0.84 ms with NEON (1.66 ms with NumPy). The scripts are in [bench/](./bench/) and the raw results in [reports/dasmind_20261128/data](../reports/dasmind_20261128/data/).

The table was measured with kernel v0 at 6 threads. Kernel v1 makes forwards over 2–8 tokens 7–14 % faster, and the 8-thread default on M4 makes decode a further 6–9 % and prefill about 15 % faster ([pruning report](../reports/dasmind_prune_20261129/dasmind_prune_report.pdf), section 9).

## Pruning and draft models

`--prune <plan>` removes computation from the main model; `--draft <model>` adds lossless speculative decoding. Plans include `depth:shortgpt:4`, `depth:attn:8`, `greedy:4`, `ffn:up:0.5` (skip FFN neurons whose up-projection activation falls below a calibrated threshold, about half of them), `ffn:static:0.3` and combinations such as `combo:greedy:8+up:0.7`. Calibration runs once and is cached in `~/.dasmind/calib`.

Measured on the M4 (all details in the [report](../reports/dasmind_prune_20261129/dasmind_prune_report.pdf)):

| | 1.7B | 4B | 8B |
|---|---|---|---|
| `ffn:up:0.5`: change in quick score / GSM8K (points) | −0.6 / −2.7 | +0.7 / +1.7 | −1.7 / −1.0 |
| `ffn:up:0.5`: decode speed-up | 1.06× | 1.08× | 1.05× |
| `--draft bonsai-1.7b`, offline greedy benchmark | — | 0.85× | 1.08–1.10× |
| `--draft bonsai-1.7b`, app tasks (geometric mean) | — | 0.99–1.00× | 0.98–1.02× |
| Prompt lookup (default), repeat/summarise tasks | — | 1.53–1.55× | 1.63–1.78× |

Depth pruning costs much more on reasoning than on multiple choice: on 1.7B the best 4-sublayer plan loses 2.5 points on the quick suite but 15.7 points on GSM8K. Pruning is therefore off by default; `ffn:up:0.5` is the mildest option, and `--draft` is only worth trying with the 8B model. The 63 speculative runs in the report all reproduced the dense greedy output token for token.

## Tests and benchmarks

```sh
python3 -m pip install -e '.[test]'
python3 -m pytest -q tests          # model tests are skipped if bonsai-1.7b is not downloaded
# kernel vs PyTorch fp32 (needs the [reference] extra and ~9 GB RAM for the reference pass)
python3 -m dasmind.reference ~/.dasmind/models/<file>.gguf --prompts tools/verify_prompts.json --out ref.npz
python3 tools/verify_kernel.py ~/.dasmind/models/<file>.gguf --ref ref.npz
# 4B/8B are too large for the fp32 reference on 16 GB: compare greedy output with llama.cpp instead
python3 tools/xcheck_llama.py ~/.dasmind/models/<file>.gguf --llama-simple path/to/llama-simple
python3 bench/bench_engine.py --help
```

`bench_engine.py`, `bench_spec.py`, `bench_memory.py`, `bench_chat.py` and `bench_torch.py` reproduce the tables above. The PyTorch baseline needs `pip install -e '.[reference]'`.

The pruning report adds `prune_eval.py` (capability and decode speed of pruning plans), `prune_spec.py` (offline speculative decoding), `verify_cost.py` (cost of a forward over n tokens), `draft_spec.py` (speculation through the app scheduler), `prune_vocab.py`, `threads_sweep.py`, and three C++ micro-benchmarks for the M4: `m4_int8_throughput.cpp` (SDOT/SMMLA/SME instruction throughput), `m4_mem_bandwidth.cpp` and `sme_ternary_gemm.cpp` (a ternary matrix multiply on the SME unit using LUTI2 and SMOPA). Build them with `clang++ -O3 -std=c++20 -mcpu=apple-m4 bench/<name>.cpp -o /tmp/<name>`.

## Limitations

- **Small model.** Ternary-Bonsai-1.7B is fast but makes factual and reasoning mistakes, so verify its answers. The 4B and 8B models are better and slower.
- **Lexical memory.** Retrieval matches words and Chinese character n-grams, not meaning. In [bench_memory.py](./bench/bench_memory.py), a query that shares words with the stored fact finds it as the first result 97.5% of the time, and within the top 4 every time, even among 50,000 distractors. A paraphrase with different words finds it only 5% of the time. English stemming is minimal ("name" does not match "named").
- **Prompt format.** To reuse cached KV across turns, earlier assistant turns are re-rendered with an empty `<think></think>` block. The official Qwen3 template removes it. Turn this off with `kv_history_think` in settings.
- **CPU only.** There is no GPU backend, and it needs I8MM. The SME unit was benchmarked but is not used by the kernel: it beats NEON only for 16 or more tokens at once, i.e. prefill. Speculation pays off mainly for repetitive output.
- **Not a sandbox.** The model has no tools and no file access. The local server trusts every process on the machine.

## License and attribution

The DASMind code is MIT-licensed like the rest of this repository. Model weights are **not** included. They are downloaded from Hugging Face and remain under their own terms: *Created using Bonsai by Prism ML* (Apache-2.0), derived from Qwen3 by Alibaba Cloud (Apache-2.0). llama.cpp (MIT) was used only as a benchmark and is not redistributed. See [THIRD_PARTY.md](../THIRD_PARTY.md).
