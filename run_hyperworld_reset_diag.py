"""Mechanism check for the keep/reset gate on the A5 reset word stream (benchmark 3, perm).

Retrains one variant exactly as ``run_hyperworld_stream.run_code(variant, seed, steps, "perm")``
and then, on the held-out evaluation sets (L = 16..128 letters after an unrelated segment), records
per layer:
  * the keep gate lambda of the quaternion channels at '#' (should be ~0: reset) and at letters
    (should be ~1: keep),
  * the retention prod(lambda) accumulated over the letters of the queried segment,
  * the norm |q| of the quaternion state at the query byte '=' (exactly 1 means the state is still
    a rotation; < 1 means the soft gate has contracted it towards the anchor mixture).
Usage: PYTHONPATH=. python3 run_hyperworld_reset_diag.py M5 [M5h ...]
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

import hyperworld.stream as S
import run_hyperworld_stream as R

OUT = f"{R.OUT}/perm_reset_diag.json"
HASH, EQ = ord("#"), ord("=")


def diagnose(variant: str, seed: int = 0, steps: int = 2000) -> dict:
    store = {}

    class Capture(S.ByteLM):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            store["model"] = self

    R.ByteLM = Capture
    run = R.run_code(variant, seed, steps, "perm")
    model = store["model"].eval()
    hard = variant == "M5h"
    norms, keeps = [], []
    orig = S.quad_features

    def spy(q):
        norms.append(q.norm(dim=-1))
        return orig(q)

    S.quad_features = spy
    hooks = [
        layer.mixer.keep.register_forward_hook(lambda m, i, o: keeps.append(torch.sigmoid(o)))
        for layer in model.layers
    ]
    kq = model.layers[0].mixer.kq
    res = {"variant": variant, "seed": seed, "steps": steps,
           "acc": {f"L{L}": run[f"L{L}"]["acc"] for L in (16, 32, 64, 128)}, "layers": {}}
    try:
        for L in (16, 32, 64, 128):
            x, pos, _ = R._code_eval_set(seed, L, prefix=True, bench="perm")
            acc = {li: {"keep_hash": [], "keep_letter": [], "retention": [], "qnorm_query": []} for li in range(2)}
            with torch.no_grad():
                for i in range(0, x.shape[0], 16):
                    norms.clear(); keeps.clear()
                    xb = x[i : i + 16]
                    model(xb)
                    for li in range(2):
                        k = keeps[li][..., :kq]
                        if hard:
                            k = (k > 0.5).float()
                        nrm = norms[li]
                        for j in range(xb.shape[0]):
                            q_pos = pos[i + j][0] - 1  # the '=' byte
                            start = int((xb[j, :q_pos] == HASH).nonzero().max())  # '#' of the queried segment
                            letters = slice(start + 1, q_pos)
                            acc[li]["keep_hash"].append(k[j, start].mean().item())
                            acc[li]["keep_letter"].append(k[j, letters].mean().item())
                            acc[li]["retention"].append(k[j, letters].log().sum(0).exp().mean().item())
                            acc[li]["qnorm_query"].append(nrm[j, q_pos].mean().item())
            for li in range(2):
                res["layers"].setdefault(f"layer{li}", {})[f"L{L}"] = {k: float(np.mean(v)) for k, v in acc[li].items()}
    finally:
        S.quad_features = orig
        for h in hooks:
            h.remove()
    return res


def main():
    for v in sys.argv[1:] or ["M5"]:
        r = diagnose(v)
        print(json.dumps(r, indent=1), flush=True)
        out = json.load(open(OUT)) if os.path.exists(OUT) else {}  # re-read: one process per variant may run in parallel
        out[v] = r
        json.dump(out, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
