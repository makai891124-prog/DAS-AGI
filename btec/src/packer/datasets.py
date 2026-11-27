"""Pinned dataset sources, deterministic splits and slot packing."""
from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import encoders, shm

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("BTEC_DATA", ROOT / "data"))
HF_PATH = "datasets/katarinagresova/Genomic_Benchmarks_human_nontata_promoters/resolve/main/data/"

SOURCES = {
    "human_nontata_promoters": {
        "license": "Genomic Benchmarks (Apache-2.0); sequences from GRCh38 / EPD",
        "citation": "Gresova et al., BMC Genomic Data 24:25 (2023), doi:10.1186/s12863-023-01123-8",
        "files": {
            "train": ("nontata_train.parquet",
                      "75e934078d6b880464c6a60f2e5ffd5b894204a11f32aac8c9607adcae625afa",
                      HF_PATH + "train-00000-of-00001-aeb55728756a44ae.parquet"),
            "test": ("nontata_test.parquet",
                     "baac2b635666547c56c6482d6c7dd53def995cdcc4acca367f980c82d15c9f39",
                     HF_PATH + "test-00000-of-00001-d7614d9116c62f44.parquet"),
        },
    },
    "hls4ml_lhc_jets_hlf": {
        "license": "CC-BY-4.0 (Zenodo 3602260, mirrored as OpenML 42468)",
        "citation": "Duarte et al., JINST 13 P07027 (2018); doi:10.5281/zenodo.3602260",
        "files": {
            "all": ("hls4ml_lhc_jets_hlf.pq",
                    "e8bd0961a47e09467ee10b12b7c37a6498692700e1f32de7953c83127bb3b463",
                    "https://data.openml.org/datasets/0004/42468/dataset_42468.pq"),
        },
    },
}
SCHEMAS = {
    "dna2b512": ("human_nontata_promoters", 512),
    "jet16x16t256": ("hls4ml_lhc_jets_hlf", 256),
}
JET_CLASSES = ["g", "q", "w", "z", "t"]
JET_FEATURES = ["zlogz", "c1_b0_mmdt", "c1_b1_mmdt", "c1_b2_mmdt", "c2_b1_mmdt", "c2_b2_mmdt",
                "d2_b1_mmdt", "d2_b2_mmdt", "d2_a1_b1_mmdt", "d2_a1_b2_mmdt", "m2_b1_mmdt",
                "m2_b2_mmdt", "n2_b1_mmdt", "n2_b2_mmdt", "mass_mmdt", "multiplicity"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _urls(spec: str):
    if spec.startswith("http"):
        return [spec]
    hosts = [os.environ.get("HF_ENDPOINT"), "https://huggingface.co", "https://hf-mirror.com"]
    return [f"{h.rstrip('/')}/{spec}" for h in dict.fromkeys(h for h in hosts if h)]


def fetch(dataset: str) -> dict:
    """Download missing files; every file must match its pinned SHA-256 (mirrors are transport only)."""
    out = {}
    raw = DATA / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for split, (name, digest, spec) in SOURCES[dataset]["files"].items():
        path = raw / name
        if not path.exists() or _sha256(path) != digest:
            errors = []
            for url in _urls(spec):
                tmp = path.with_suffix(".part")
                try:
                    print(f"[btec] fetching {url}", file=sys.stderr)
                    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as fh:
                        for chunk in iter(lambda: r.read(1 << 20), b""):
                            fh.write(chunk)
                    if _sha256(tmp) != digest:
                        raise ValueError("sha256 mismatch")
                    os.replace(tmp, path)
                    break
                except Exception as exc:  # try the next mirror
                    errors.append(f"{url}: {exc}")
                    tmp.unlink(missing_ok=True)
            else:
                raise RuntimeError(f"could not fetch {dataset}/{split}: " + "; ".join(errors))
        out[split] = {"path": str(path), "sha256": digest}
    return out


@lru_cache(maxsize=None)
def _dna_frames():
    import pandas as pd
    files = fetch("human_nontata_promoters")
    return pd.read_parquet(files["train"]["path"]), pd.read_parquet(files["test"]["path"])


def dna_split(split: str):
    """Official train/test; ``val`` is a seeded 10% carve-out of the official train split."""
    train, test = _dna_frames()
    if split == "test":
        frame = test
    else:
        perm = np.random.default_rng(0).permutation(len(train))
        n_val = len(train) // 10
        idx = np.sort(perm[:n_val] if split == "val" else perm[n_val:])
        if split not in ("train", "val"):
            raise ValueError(split)
        frame = train.iloc[idx]
    return frame["seq"].tolist(), frame["label"].to_numpy(np.uint8)


@lru_cache(maxsize=None)
def _jets():
    import pandas as pd
    frame = pd.read_parquet(fetch("hls4ml_lhc_jets_hlf")["all"]["path"])
    x = frame[JET_FEATURES].to_numpy(np.float64)
    y = frame["class"].cat.codes.to_numpy(np.uint8)
    if list(frame["class"].cat.categories) != JET_CLASSES:
        raise RuntimeError("unexpected jet class order")
    perm = np.random.default_rng(1234).permutation(len(y))
    n_test, n_val = len(y) // 5, len(y) // 10
    parts = {"test": perm[:n_test], "val": perm[n_test : n_test + n_val],
             "train": perm[n_test + n_val :]}
    return x, y, {k: np.sort(v) for k, v in parts.items()}


def jet_split(split: str):
    """Seeded 70/10/20 train/val/test split of the 830k OpenML table (raw float features)."""
    x, y, parts = _jets()
    return x[parts[split]], y[parts[split]]


@lru_cache(maxsize=None)
def jet_thresholds() -> np.ndarray:
    return encoders.fit_thermometer(jet_split("train")[0], 16)


def encode(schema: str, split: str):
    if schema == "dna2b512":
        seqs, y = dna_split(split)
        cells, info = encoders.encode_dna(seqs, 512)
        meta = {"planes": 2, "positions": 256, "bases": 251, "code": "A=00,C=01,G=10,T=11",
                "classes": ["negative", "promoter"], **info}
        return cells, y, 2, meta
    if schema == "jet16x16t256":
        x, y = jet_split(split)
        thr = jet_thresholds()
        meta = {"features": JET_FEATURES, "levels": 16, "classes": JET_CLASSES,
                "thresholds": thr.tolist(), "rule": "bit f*16+k = x_f > t[f][k]"}
        return encoders.encode_thermometer(x, thr), y, 5, meta
    raise ValueError(f"unknown schema {schema!r}; known: {sorted(SCHEMAS)}")


def pack(dataset: str, schema: str, slot: str | None = None, split: str = "train", path=None):
    """Encode one split into a POSIX shm slot (and/or a ``.bits`` file)."""
    if SCHEMAS.get(schema, (None,))[0] != dataset:
        raise ValueError(f"schema {schema!r} does not belong to dataset {dataset!r}")
    cells, labels, n_classes, meta = encode(schema, split)
    meta = {"dataset": dataset, "split": split, "sources": fetch(dataset), **meta}
    for v in meta["sources"].values():
        v["path"] = Path(v["path"]).name
    payload = hashlib.sha256(cells.tobytes() + labels.tobytes()).hexdigest()
    meta["payload_sha256"] = payload
    bits = SCHEMAS[schema][1]
    info = {"dataset": dataset, "schema": schema, "split": split, "rows": int(len(labels)),
            "cell_bits": bits, "row_bytes": int(cells.shape[1]), "payload_sha256": payload,
            "class_counts": np.bincount(labels, minlength=n_classes).tolist()}
    if slot:
        info["shm"] = shm.create_slot(slot, cells, labels, cell_bits=bits, n_classes=n_classes,
                                      schema=schema, meta=meta)
    if path:
        info["file"] = shm.write_file(path, cells, labels, cell_bits=bits, n_classes=n_classes,
                                      schema=schema, meta=meta)
    return info
