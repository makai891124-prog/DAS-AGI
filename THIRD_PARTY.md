# Third-party notices and optional inputs

| Source | Use in this project | License / attribution |
|---|---|---|
| [H2Q-Evo, `0c15c8e`](https://github.com/makai891124-prog/H2Q-Evo/tree/0c15c8e81fe562dad86fd67b652aac6e56149fcb) | Vendored scalar world-model predictor | [Original MIT notice](./das_agi/_h2q_sources/evo/LICENSE) |
| [H2Q-MicroStream, `f5be546`](https://github.com/makai891124-prog/H2Q-MicroStream/tree/f5be5467a435065b5006f5e3dabc487702a2a908) | Vendored hash encoder and routing layer | [Original MIT notice](./das_agi/_h2q_sources/micro/LICENSE) |
| [HyperSSM, `787fe10`](https://github.com/anifshikder/HyperSSM/tree/787fe108b411413b92fbb8022d659dac95ec1de6) | Group-task protocol, S5 construction adapted in the HyperWorld tests, and an optional training adapter for a separate upstream checkout | [Original MIT notice](./licenses/HyperSSM-LICENSE) |

## DASMind models and baselines

[DASMind](./dasmind/README.md) ships no model weights or tokenizer files. On first use it downloads them from Hugging Face (or hf-mirror.com) at the revisions pinned in [models.py](./dasmind/dasmind/models.py), checks their SHA-256 digests and stores them under `~/.dasmind/models`, next to the upstream `LICENSE` and `NOTICE.txt`.

- **Ternary-Bonsai 1.7B / 4B / 8B (PQ2_0 GGUF) and tokenizer**: copyright 2026-present Prism ML, Inc., Apache-2.0, from [prism-ml on Hugging Face](https://huggingface.co/prism-ml). Created using Bonsai by Prism ML.
- **Qwen3** (base models of Ternary-Bonsai): copyright 2024 Alibaba Cloud, Apache-2.0. A. Yang et al., [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388), 2025.
- **PrismML llama.cpp** ([fork](https://github.com/PrismML-Eng/llama.cpp), MIT; build 12232, commit `f70247610`): used only as a locally built performance baseline in the [DASMind report](./reports/dasmind_20261128/dasmind_report.pdf). It is not vendored or redistributed. The DASMind kernel was written for this project; its design follows ideas published in bitnet.cpp ([arXiv:2410.16144](https://arxiv.org/abs/2410.16144)) and T-MAC ([arXiv:2407.00088](https://arxiv.org/abs/2407.00088)) but contains no code from them.
- **PyTorch and Hugging Face transformers**: optional, used only for the fp32 correctness reference and the PyTorch speed baseline (`pip install -e 'dasmind[reference]'`).

No datasets or papers are redistributed under this project's MIT license. The only model files are the two BTEC logic circuits in [btec/models/](./btec/models/) (34 KB and 64 KB of fixed 64-bit frames). They were trained on the Genomic Benchmarks and hls4ml jet data described below, which are credited here as those sources' terms require. The data themselves are not included, and their own terms continue to apply.

- **Genomic Benchmarks, `human_nontata_promoters`**: Katarína Grešová, Vlastimil Martinek, David Čechák, Petr Šimeček and Panagiotis Alexiou (2023), [Genomic benchmarks: a collection of datasets for genomic sequence classification](https://doi.org/10.1186/s12863-023-01123-8), BMC Genomic Data 24:25. The [upstream repository](https://github.com/ML-Bioinfo-CEITEC/genomic_benchmarks) is Apache-2.0. BTEC downloads the [Hugging Face Parquet copy](https://huggingface.co/datasets/katarinagresova/Genomic_Benchmarks_human_nontata_promoters) and checks pinned SHA-256 digests.
- **hls4ml LHC jet dataset (16 high-level features)**: Maurizio Pierini, Javier Mauricio Duarte, Nhan Tran and Marat Freytsis (2020), [HLS4ML LHC Jet dataset (150 particles), Zenodo 3602260](https://doi.org/10.5281/zenodo.3602260), CC BY 4.0. Benchmark from J. Duarte et al. (2018), [Fast inference of deep neural networks in FPGAs for particle physics](https://doi.org/10.1088/1748-0221/13/07/P07027), JINST 13 P07027. BTEC downloads [OpenML 42468](https://www.openml.org/d/42468), a Parquet copy of the 16 high-level features that cites this DOI, and checks a pinned SHA-256 digest.

- **Handwritten digits**: the optional M4 evaluation uses `sklearn.datasets.load_digits`, supplied with scikit-learn, from E. Alpaydin and C. Kaynak's [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) (UCI). No image, individual label or dataset archive is included here.

- **BROAD**: Daniel Laidig, Marco Caruso, Andrea Cereatti and Thomas Seel (2021), [paper](https://doi.org/10.3390/data6070072), [data at the pinned revision](https://github.com/dlaidig/broad/tree/7e2f8189bb4a3ac91eae32c69b6bc87f08a6e2ad/data_hdf5), CC BY 4.0. For the SE(3) benchmark, place the 14 HDF5 files listed in the [file manifest](./data/broad_hdf5/manifest.tsv) next to it. The second column is the Git blob ID.
- **FineWeb-Edu**: the optional text benchmark expects `data/fineweb_edu/rows_0_1300.jsonl`, one object with a `text` field per line, in the order of training rows 0 through 1299 of `sample-10BT`. Obtain them from the [upstream dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) and follow its data and source-content terms.
