# Third-party notices and optional inputs

| Source | Use in this project | License / attribution |
|---|---|---|
| [H2Q-Evo, `0c15c8e`](https://github.com/makai891124-prog/H2Q-Evo/tree/0c15c8e81fe562dad86fd67b652aac6e56149fcb) | Vendored scalar world-model predictor | [Original MIT notice](./das_agi/_h2q_sources/evo/LICENSE) |
| [H2Q-MicroStream, `f5be546`](https://github.com/makai891124-prog/H2Q-MicroStream/tree/f5be5467a435065b5006f5e3dabc487702a2a908) | Vendored hash encoder and routing layer | [Original MIT notice](./das_agi/_h2q_sources/micro/LICENSE) |
| [HyperSSM, `787fe10`](https://github.com/anifshikder/HyperSSM/tree/787fe108b411413b92fbb8022d659dac95ec1de6) | Group-task protocol, S5 construction adapted in the HyperWorld tests, and an optional training adapter for a separate upstream checkout | [Original MIT notice](./licenses/HyperSSM-LICENSE) |

No datasets, model checkpoints or papers are redistributed under this project's MIT license.

- **Handwritten digits**: the optional M4 evaluation uses `sklearn.datasets.load_digits`, supplied with scikit-learn, from E. Alpaydin and C. Kaynak's [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) (UCI). No image, individual label or dataset archive is included here.

- **BROAD**: Daniel Laidig, Marco Caruso, Andrea Cereatti and Thomas Seel (2021), [paper](https://doi.org/10.3390/data6070072), [data at the pinned revision](https://github.com/dlaidig/broad/tree/7e2f8189bb4a3ac91eae32c69b6bc87f08a6e2ad/data_hdf5), CC BY 4.0. For the SE(3) benchmark, place the 14 HDF5 files listed in the [file manifest](./data/broad_hdf5/manifest.tsv) next to it. The second column is the Git blob ID.
- **FineWeb-Edu**: the optional text benchmark expects `data/fineweb_edu/rows_0_1300.jsonl`, one object with a `text` field per line, in the order of training rows 0 through 1299 of `sample-10BT`. Obtain them from the [upstream dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) and follow its data and source-content terms.
