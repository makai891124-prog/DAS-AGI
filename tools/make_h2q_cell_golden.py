"""Golden files for the Rust cell network (quaternion-scan mixers), produced by `hyperworld.h2q.H2QLM` in float64.

Same format as `tools/make_h2q_golden.py` (header JSON + little-endian float64 blob: params | logits | grad_ce | grad_total)
plus the configuration fields the Rust loader needs: structure, layout, gate, mixer, scan_quats, pos, shared_bank.
The torch model runs its reference (non-fused) path, so no float32 cast enters the computation; the orthogonality term is
the one place where `HKL.ortho_loss` uses float32 (as the original does).

  case c: mixer 'qscan', position-free, Hamilton structure, layout 'orig' (not used by the scan), gate 'adjacent'
  case d: mixer 'both' (gated attention + scan), learned positions, layout 'heads', gate 'component'
  case e: mixer 'hscan' (Householder scan, 3 channels x 3 reflections, straight-through gate), position-free
  case f: mixer 'hscan' without reflection gate (house_gate 'none'), learned positions

  python tools/make_h2q_cell_golden.py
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
from hyperworld import h2q  # noqa: E402

CASES = {
    "c": dict(dim=128, factor=8, rank=4, depth=2, seq_len=16, vocab=32, batch=2, seed=21, mixer="qscan", pos=False,
              layout="orig", gate="adjacent", scan_quats=3),
    "d": dict(dim=128, factor=8, rank=3, depth=2, seq_len=12, vocab=40, batch=2, seed=22, mixer="both", pos=True,
              layout="heads", gate="component", scan_quats=2),
    "e": dict(dim=128, factor=8, rank=3, depth=2, seq_len=14, vocab=24, batch=2, seed=23, mixer="hscan", pos=False,
              layout="heads", gate="adjacent", scan_quats=3, house_k=3, house_gate="ste"),
    "f": dict(dim=128, factor=8, rank=3, depth=2, seq_len=10, vocab=24, batch=3, seed=24, mixer="hscan", pos=True,
              layout="heads", gate="adjacent", scan_quats=2, house_k=4, house_gate="none"),
}


def rust_order(cfg: h2q.H2QConfig):
    n = ["structure_bank.factors_A", "token_emb.weight"]
    if cfg.pos:
        n.append("pos_emb")
    for l in range(cfg.depth):
        p = f"layers.{l}"
        n += [f"{p}.norm1.weight", f"{p}.norm1.bias"]
        projs = ("q_proj", "k_proj", "v_proj", "o_proj") if cfg.mixer in ("attn", "both") else ("o_proj",)
        for nm in projs:
            n += [f"{p}.attn.{nm}.factors_B", f"{p}.attn.{nm}.bias"]
        if cfg.mixer in ("qscan", "both"):
            n += [f"{p}.attn.scan.mix.gen.weight", f"{p}.attn.scan.mix.gen.bias",
                  f"{p}.attn.scan.mix.out.weight", f"{p}.attn.scan.mix.out.bias"]
        if cfg.mixer == "hscan":
            n += [f"{p}.attn.hscan.u.weight", f"{p}.attn.hscan.u.bias"]
            if cfg.house_gate != "none":
                n += [f"{p}.attn.hscan.gate.weight", f"{p}.attn.hscan.gate.bias"]
            n += [f"{p}.attn.hscan.out.weight", f"{p}.attn.hscan.out.bias"]
        n += [f"{p}.norm2.weight", f"{p}.norm2.bias"]
        for nm in ("ffn_1", "ffn_2"):
            n += [f"{p}.{nm}.factors_B", f"{p}.{nm}.bias"]
    return n + ["head.weight", "head.bias"]


def flat(model, names, grad=False):
    d = dict(model.named_parameters())
    out = []
    for n in names:
        t = d[n].grad if grad else d[n].data
        out.append(t.detach().cpu().double().reshape(-1).numpy())
    return np.concatenate(out)


def make_case(key, spec, out_dir):
    cfg = h2q.H2QConfig(vocab=spec["vocab"], dim=spec["dim"], factor=spec["factor"], rank=spec["rank"], depth=spec["depth"],
                        seq_len=spec["seq_len"], heads=8, dropout=0.0, linear="einsum", sdpa=False, layout=spec["layout"],
                        gate=spec["gate"], mixer=spec["mixer"], pos=spec["pos"], scan_quats=spec["scan_quats"],
                        house_k=spec.get("house_k", 4), house_gate=spec.get("house_gate", "ste"))
    torch.manual_seed(spec["seed"])
    model = h2q.H2QLM(cfg).double().eval()
    gen = torch.Generator().manual_seed(spec["seed"] + 100)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.1 * torch.randn(p.shape, generator=gen, dtype=torch.float64))
    b, t, v = spec["batch"], spec["seq_len"], spec["vocab"]
    g = torch.Generator().manual_seed(spec["seed"] + 200)
    x = torch.randint(0, v, (b, t), generator=g)
    y = torch.randint(0, v, (b, t), generator=g)
    names = rust_order(cfg)
    params = flat(model, names)
    logits, total, _ = model(x, y)
    ce = F.cross_entropy(logits.reshape(-1, v), y.reshape(-1))
    logits_np = logits.detach().double().reshape(-1).numpy()
    ortho = float((total - ce) / (cfg.axiom_lambda * 0.01))
    ce_v, total_v = float(ce), float(total)

    model.zero_grad()
    logits, _, _ = model(x, y)
    F.cross_entropy(logits.reshape(-1, v), y.reshape(-1)).backward()
    grad_ce = flat(model, names, grad=True)
    model.zero_grad()
    _, total, _ = model(x, y)
    total.backward()
    grad_total = flat(model, names, grad=True)

    d = dict(model.named_parameters())
    lens = [int(d[n].numel()) for n in names]
    assert sum(lens) == params.size == sum(p.numel() for p in model.parameters()), "parameter table must cover the model"
    head = dict(case=key, dtype="float64", vocab=v, dim=spec["dim"], factor=spec["factor"], rank=spec["rank"],
                depth=spec["depth"], seq=spec["seq_len"], heads=8, batch=b, axiom=cfg.axiom_lambda,
                structure="hamilton", layout=spec["layout"], gate=spec["gate"], mixer=spec["mixer"],
                scan_quats=spec["scan_quats"], pos=spec["pos"], shared_bank=True,
                house_k=cfg.house_k, house_gate=cfg.house_gate != "none",
                tokens=x.reshape(-1).tolist(), targets=y.reshape(-1).tolist(), names=names, lens=lens,
                ce=ce_v, ortho=ortho, total=total_v, n_params=int(params.size), n_logits=int(logits_np.size))
    blob = np.concatenate([params, logits_np, grad_ce, grad_total]).astype("<f8")
    with open(os.path.join(out_dir, f"h2q_golden_{key}.json"), "w") as f:
        json.dump(head, f)
    blob.tofile(os.path.join(out_dir, f"h2q_golden_{key}.bin"))
    print(f"case {key}: mixer={spec['mixer']} pos={spec['pos']} params={params.size} logits={logits_np.size} "
          f"ce={ce_v:.12f} ortho={ortho:.9f} total={total_v:.12f} bytes={blob.nbytes}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "rust", "tests", "data"))
    ap.add_argument("--only", nargs="*", default=list(CASES), help="case keys to (re)generate")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for k, s in CASES.items():
        if k in a.only:
            make_case(k, s, a.out)


if __name__ == "__main__":
    main()
