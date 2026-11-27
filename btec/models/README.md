# Trained BTEC circuits

These are the two circuits behind [BENCHMARK_REPORT.md](../BENCHMARK_REPORT.md). Each is a hard-collapsed DiffLogic network in `.btec` v2 format: fixed 64-bit frames, no weights and no floating-point values. Both were chosen on the validation split only.

| File | Bytes | SHA-256 | Task | Test accuracy | Test macro-F1 |
|---|---|---|---|---|---|
| `dna_f2.btec` | 34,368 | `9eabf3f52e5b863f74193e08cda4310384aa6e5fecffb6c930c272b4519ce9f8` | `human_nontata_promoters`, schema `dna2b512` | 80.55% (n = 9034) | 80.45% |
| `jet_a.btec` | 64,064 | `e0a7c092ec80cb213bef307d3112dcb21cda5d857be6933ac324be06e4c6f42f` | hls4ml LHC jets, 5 classes, schema `jet16x16t256` | 74.23% (n = 166,000) | 74.53% |

The training configurations are recorded in `spec` in [results/difflogic_dna_f2.json](../results/difflogic_dna_f2.json) and [results/difflogic_jet_a.json](../results/difflogic_jet_a.json).

To run a model, first build the slabs with `python3 experiments/pack_slabs.py dna jets`, then:

```sh
build/btec_run models/dna_f2.btec data/slabs/dna_test.bits --backend all
python3 experiments/rules.py jets models/jet_a.btec
```

The circuits were learned from third-party datasets. Genomic Benchmarks is distributed under Apache-2.0, and the hls4ml LHC jet dataset under CC BY 4.0. Attribution is in [THIRD_PARTY.md](../../THIRD_PARTY.md).
