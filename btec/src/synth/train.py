"""DiffLogic training on MPS/CPU with hard-collapse model selection."""
from __future__ import annotations

import copy
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import btecfmt
from .difflogic import BTECNet


def device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def unpack(cells: np.ndarray, input_bits: int) -> torch.Tensor:
    bits = np.unpackbits(np.asarray(cells, np.uint8), axis=1, bitorder="little")[:, :input_bits]
    return torch.from_numpy(np.ascontiguousarray(bits))


@torch.no_grad()
def hard_counts(model: BTECNet, bits: torch.Tensor, dev, batch: int = 2048) -> np.ndarray:
    model.eval()
    out = []
    for lo in range(0, len(bits), batch):
        x = model.bits_to_input(bits[lo : lo + batch].to(dev))
        out.append(model.counts(x, hard=True).round().to(torch.int64).cpu())
    return torch.cat(out).numpy()


def shift_augment(bits: torch.Tensor, planes: int, max_shift: int, gen=None) -> torch.Tensor:
    """Shift each sample by a random number of positions in [-max_shift, max_shift] (zero fill)."""
    if not max_shift or not planes:
        return bits
    n, width = bits.shape
    s = torch.randint(-max_shift, max_shift + 1, (n, 1), generator=gen).to(bits.device) * planes
    idx = torch.arange(width, device=bits.device)[None] + s
    ok = (idx >= 0) & (idx < min(width, btecfmt.POSITIONS * planes))
    return torch.gather(bits, 1, idx.clamp(0, width - 1)) * ok


def accuracy(counts: np.ndarray, y: np.ndarray) -> float:
    return float((counts.argmax(1) == np.asarray(y)).mean())


def train(cfg: dict, train_cells, train_y, val_cells, val_y, *, epochs: int, batch: int = 256,
          lr: float = 0.01, dev=None, log=None, seed: int = 0):
    """Returns (best_hard_model, history).  Selection uses the validation split only."""
    dev = device(dev) if not isinstance(dev, torch.device) else dev
    torch.manual_seed(seed)
    model = BTECNet(cfg).to(dev)
    input_bits = model.planes * 256 if model.planes else cfg["scalar_inputs"]
    xb, yb = unpack(train_cells, input_bits).to(dev), torch.as_tensor(np.asarray(train_y), dtype=torch.long, device=dev)
    xv, yv = unpack(val_cells, input_bits), np.asarray(val_y)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    steps = (len(yb) + batch - 1) // batch
    # Optional training-only knobs: cosine LR decay to 0 and an exponential moving average of the
    # gate logits (the EMA weights are what gets evaluated, selected and hard-collapsed).
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps) if cfg.get("cosine") else None
    ema_decay = float(cfg.get("ema", 0.0))
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()} if ema_decay else None
    best, best_acc, history = None, -1.0, []
    for epoch in range(epochs):
        model.train()
        t0, total, seen = time.time(), 0.0, 0
        for idx in torch.randperm(len(yb), generator=gen).split(batch):
            idx = idx.to(dev)
            xi = shift_augment(xb[idx], model.planes, int(cfg.get("aug_shift", 0)), gen)
            loss = F.cross_entropy(model(model.bits_to_input(xi)), yb[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched:
                sched.step()
            if ema:
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.dtype.is_floating_point:
                            ema[k].lerp_(v, 1.0 - ema_decay)
            total += float(loss.detach()) * len(idx)
            seen += len(idx)
        live = None
        if ema:
            live = copy.deepcopy(model.state_dict())
            model.load_state_dict(ema)
        acc = accuracy(hard_counts(model, xv, dev), yv)
        rec = {"epoch": epoch + 1, "loss": round(total / seen, 5), "val_hard_acc": round(acc, 5),
               "seconds": round(time.time() - t0, 2)}
        history.append(rec)
        (log or (lambda m: print(m, file=sys.stderr, flush=True)))(json.dumps(rec))
        if acc > best_acc:
            best_acc, best = acc, copy.deepcopy(model.state_dict())
        if live is not None:
            model.load_state_dict(live)
    model.load_state_dict(best)
    model.eval()
    return model, history
