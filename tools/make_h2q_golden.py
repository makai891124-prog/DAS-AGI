"""Golden files for the Rust H2Q core, produced by the ORIGINAL H2Q-Transformer code (main.py, unchanged) in float64.

Per case the original model is built from its own initialisers, every parameter is moved away from the orthogonal point with
seeded noise (the orthogonality norm has a kink there), and the following are recorded for a fixed batch:

  * logits                                  (float64 forward of the original)
  * cross-entropy, orthogonality sum, total (the original computes the orthogonality term in float32: `p.float()`)
  * d(cross-entropy)/d(parameters)          exact float64
  * d(total)/d(parameters)                  the orthogonality part carries the original's float32 rounding

Files: rust/tests/data/h2q_golden_<case>.json (header) and .bin (little-endian float64: params | logits | grad_ce | grad_total).
Parameter order is the order of `H2Q::param_names()` in the Rust crate.

  python tools/make_h2q_golden.py --orig D:\\H2Q-Transformer
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from run_h2q_baseline import load_original  # noqa: E402

CASES = {
    # s = 2 quaternion sub-blocks
    "a": dict(dim=128, factor_size=8, fixed_rank=4, depth=2, seq_len=16, vocab=32, batch=2, seed=11),
    # s = 3, as in the shipped configuration
    "b": dict(dim=192, factor_size=8, fixed_rank=3, depth=2, seq_len=24, vocab=40, batch=2, seed=12),
}


def rust_order(depth):
    n = ["structure_bank.factors_A", "token_emb.weight", "pos_emb"]
    for l in range(depth):
        p = f"layers.{l}"
        n += [f"{p}.norm1.weight", f"{p}.norm1.bias"]
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            n += [f"{p}.attn.{nm}.factors_B", f"{p}.attn.{nm}.bias"]
        n += [f"{p}.norm2.weight", f"{p}.norm2.bias"]
        for nm in ("ffn_1", "ffn_2"):
            n += [f"{p}.{nm}.factors_B", f"{p}.{nm}.bias"]
    return n + ["head.weight", "head.bias"]


def lookup(orig, name):
    d = dict(orig.named_parameters())
    if name in d:
        return d[name]
    if name == "structure_bank.factors_A":  # the shared bank is listed under whichever module registered it first
        return next(p for k, p in d.items() if k.endswith("factors_A"))
    raise KeyError(name)


def flat(orig, names, grad=False):
    out = []
    for n in names:
        p = lookup(orig, n)
        t = p.grad if grad else p.data
        out.append(t.detach().cpu().double().reshape(-1).numpy())
    return np.concatenate(out)


def make_case(o, key, spec, out_dir):
    cfg = dict(o.CONFIG)
    cfg.update(dim=spec["dim"], factor_size=spec["factor_size"], fixed_rank=spec["fixed_rank"], depth=spec["depth"],
               seq_len=spec["seq_len"], dropout_rate=0.0)
    torch.manual_seed(spec["seed"])
    orig = o.H2Q_Transformer_Stream(spec["vocab"], cfg).to(o.device_compute).double().eval()
    gen = torch.Generator().manual_seed(spec["seed"] + 100)
    with torch.no_grad():
        seen = set()
        for p in orig.parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            p.add_((0.1 * torch.randn(p.shape, generator=gen, dtype=torch.float64)).to(p.device))
    b, t, v = spec["batch"], spec["seq_len"], spec["vocab"]
    g = torch.Generator().manual_seed(spec["seed"] + 200)
    x = torch.randint(0, v, (b, t), generator=g).to(o.device_compute)
    y = torch.randint(0, v, (b, t), generator=g).to(o.device_compute)
    names = rust_order(spec["depth"])

    params = flat(orig, names)
    logits, total, _ = orig(x, y)
    ce = F.cross_entropy(logits.reshape(-1, v), y.reshape(-1))
    logits_np = logits.detach().cpu().double().reshape(-1).numpy()
    ortho = float((total - ce) / (cfg["axiom_lambda"] * 0.01))
    ce_v, total_v = float(ce), float(total)

    orig.zero_grad()
    logits, _, _ = orig(x, y)
    F.cross_entropy(logits.reshape(-1, v), y.reshape(-1)).backward()
    grad_ce = flat(orig, names, grad=True)
    orig.zero_grad()
    _, total, _ = orig(x, y)
    total.backward()
    grad_total = flat(orig, names, grad=True)

    lens = [int(lookup(orig, n).numel()) for n in names]
    assert sum(lens) == params.size
    head = dict(case=key, dtype="float64", vocab=v, dim=spec["dim"], factor=spec["factor_size"], rank=spec["fixed_rank"],
                depth=spec["depth"], seq=spec["seq_len"], heads=8, batch=b, axiom=cfg["axiom_lambda"],
                tokens=x.reshape(-1).tolist(), targets=y.reshape(-1).tolist(), names=names, lens=lens,
                ce=ce_v, ortho=ortho, total=total_v, n_params=int(params.size), n_logits=int(logits_np.size))
    blob = np.concatenate([params, logits_np, grad_ce, grad_total]).astype("<f8")
    with open(os.path.join(out_dir, f"h2q_golden_{key}.json"), "w") as f:
        json.dump(head, f)
    blob.tofile(os.path.join(out_dir, f"h2q_golden_{key}.bin"))
    print(f"case {key}: params={params.size} logits={logits_np.size} ce={ce_v:.12f} ortho={ortho:.9f} total={total_v:.12f}"
          f" bytes={blob.nbytes}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", default=os.environ.get("H2Q_ORIG", r"D:\manhua\H2Q-Transformer"))
    ap.add_argument("--out", default=os.path.join(ROOT, "rust", "tests", "data"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(a.orig)
    try:
        o = load_original(a.orig)
    finally:
        os.chdir(cwd)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for k, s in CASES.items():
        make_case(o, k, s, a.out)


if __name__ == "__main__":
    main()
