"""Calibration statistics for pruning, collected by the kernel and cached per model."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..evals import data
from ..gguf import GGUFFile
from ..models import home

KIND_U, KIND_G, KIND_H = 0, 1, 2
HIST_KEY0 = 103 << 4  # first histogram bin: float bits >> 19 (1/16 octave bins from 2^-24)


def calib_dir() -> Path:
    d = home() / "calib"
    d.mkdir(parents=True, exist_ok=True)
    return d


def calib_windows(tok, n_windows: int = 16, win: int = 512) -> list[list[int]]:
    """Half WikiText-2 *train* windows, half GSM8K *train* solutions (never the evaluation splits)."""
    wiki = tok.encode(data.load_wikitext("train"))
    gsm = []
    for r in data.load_gsm8k("train"):
        gsm += tok.encode(f"Question: {r['question']}\nAnswer: {r['solution']}\n\n")
        if len(gsm) >= (n_windows // 2 + 1) * win:
            break
    n_gsm = n_windows // 2
    out = [gsm[i * win:(i + 1) * win] for i in range(n_gsm)]
    out += [wiki[i * win:(i + 1) * win] for i in range(n_windows - n_gsm)]
    return out


def down_norms(gguf_path, n_layer: int) -> np.ndarray:
    """[L, F] Euclidean norms of the down-projection columns (exact, from the ternary codes)."""
    out = []
    with GGUFFile(gguf_path) as g:
        for l in range(n_layer):
            q, d = g.ternary_codes(f"blk.{l}.ffn_down.weight")  # [D, F] codes, [D, F/128] scales
            nz = (q != 1).reshape(q.shape[0], -1, 128).astype(np.float32)
            out.append(np.einsum("rbk,rb->bk", nz, d.astype(np.float32) ** 2).reshape(-1) ** 0.5)
    return np.stack(out)


def collect(E, windows: list[list[int]], facs: dict | None = None, ang_stride: int = 4, per_call: int = 2) -> dict:
    """Run the windows through the active profile with statistics on.

    ``facs`` maps kind (0 |u|, 1 |silu g|, 2 |h|) to [L, F] histogram factors."""
    E.stats_begin(ang_stride)
    try:
        for kind, f in (facs or {}).items():
            for l in range(E.n_layer):
                E.stats_fac(kind, l, f[l])
        for w0 in range(0, len(windows), per_call):
            seq, tk, pos = [], [], []
            for s, w in enumerate(windows[w0:w0 + per_call]):
                seq += [s] * len(w)
                tk += w
                pos += range(len(w))
            E.score(seq, tk, pos, [], [])
        st = E.stats_get()
    finally:
        E.stats_end()
    return st


def calibrate(E, tok, n_windows: int = 16, win: int = 512, refresh: bool = False) -> dict:
    """Two-pass calibration on the dense profile, cached under ``~/.dasmind/calib``.

    Pass 1 (unit factors) gives per-neuron moments; pass 2 re-collects histograms with
    contribution-aware factors: for routing by |u| the factor is E|silu g|*||W_down[:,j]||,
    by |silu g| it is E|u|*||W_down[:,j]||, by |h| it is ||W_down[:,j]|| (WINA-style).
    The result holds both the plain (``hist``) and weighted (``hist_w``) histograms."""
    key = hashlib.sha1(json.dumps([str(E.path.name), n_windows, win, 2]).encode()).hexdigest()[:12]
    path = calib_dir() / f"{E.path.stem}_{key}.npz"
    if path.exists() and not refresh:
        z = np.load(path)
        return {k: z[k] for k in z.files}
    prev = E.cfg_select(0)
    try:
        wins = calib_windows(tok, n_windows, win)
        st = collect(E, wins)
        cn = down_norms(E.path, E.n_layer).astype(np.float32)
        T = max(st["tokens"], 1)
        mu = (st["neuron"][:, 0] / T).astype(np.float32)
        mg = (st["neuron"][:, 1] / T).astype(np.float32)
        facs = {KIND_U: mg * cn, KIND_G: mu * cn, KIND_H: cn}
        st2 = collect(E, wins, facs)
    finally:
        E.cfg_select(prev)
    out = {"tokens": np.array(st["tokens"]), "cos_sub": st["cos_sub"] / T, "angular": st["angular"],
           "mean_sub": st["sum_sub"] / T, "neuron": st["neuron"] / T, "hist": st["hist"], "hist_w": st2["hist"],
           "colnorm": cn, "fac_u": facs[KIND_U], "fac_g": facs[KIND_G], "fac_h": facs[KIND_H]}
    np.savez_compressed(path, **out)
    return out


def hist_threshold(hist: np.ndarray, drop: float) -> float:
    """Threshold t such that about ``drop`` of the histogram mass has value <= t."""
    if drop <= 0:
        return 0.0
    c = np.cumsum(hist)
    k = int(np.searchsorted(c, drop * c[-1]))
    k = min(k, len(hist) - 1)
    return float(np.array([(k + 1 + HIST_KEY0) << 19], dtype=np.uint32).view(np.float32)[0])


def token_counts(tok, n_vocab: int) -> np.ndarray:
    """Token frequencies over the WikiText-2 and GSM8K *train* splits (for frequency-ranked trimmed heads)."""
    path = calib_dir() / f"token_counts_{n_vocab}.npy"
    if path.exists():
        return np.load(path)
    ids = tok.encode(data.load_wikitext("train"))
    for r in data.load_gsm8k("train"):
        ids += tok.encode(f"Question: {r['question']}\nAnswer: {r['solution']}\n\n")
    c = np.bincount(np.asarray(ids, dtype=np.int64), minlength=n_vocab)[:n_vocab].astype(np.int64)
    np.save(path, c)
    return c
