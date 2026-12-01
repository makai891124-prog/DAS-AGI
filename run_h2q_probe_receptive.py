"""Receptive-field probe of the ORIGINAL H2Q-Transformer.

Question: how far back can a token influence later logits?  The only token-mixing op in the original is
QuaternionAttention, which calls  q.view(B,T,H,quat,4).reshape(B,H,T,-1)  with no transpose.
If that is a mis-indexed head split, a perturbation of token t0 can only reach logits of the same 16-token block.
"""
import json
import os
import sys

import torch

from run_h2q_baseline import load_original

ORIG = os.environ.get("H2Q_ORIG", r"D:\manhua\H2Q-Transformer")
os.chdir(ORIG)
o = load_original(ORIG)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(0)
cfg = dict(o.CONFIG)
cfg.update(depth=4, dropout_rate=0.0)
m = o.H2Q_Transformer_Stream(256, cfg).to(o.device_compute).eval()
T = cfg["seq_len"]
x = torch.randint(0, 256, (1, T), device=o.device_compute)
with torch.no_grad():
    base = m(x)[0]
    reach = {}
    for t0 in (0, 3, 15, 16, 40, 100):
        x2 = x.clone()
        x2[0, t0] = (x2[0, t0] + 1) % 256
        d = (m(x2)[0] - base).abs().amax(dim=-1)[0]  # (T,)
        changed = (d > 1e-6).nonzero().flatten().tolist()
        reach[t0] = {"first": changed[0], "last": changed[-1], "n": len(changed)}
        print(f"perturb token {t0:3d}: logits change at positions {changed[0]}..{changed[-1]} ({len(changed)} positions)")
print(json.dumps(reach))
