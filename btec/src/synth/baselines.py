"""FP32 reference models (training-time only) and PyTorch throughput measurement."""
from __future__ import annotations

import copy
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def dna_onehot(cells: np.ndarray, length: int = 251) -> torch.Tensor:
    """2-bit cells -> (N, 4, length) one-hot float32 (decoding the same deterministic code)."""
    bits = np.unpackbits(np.asarray(cells, np.uint8), axis=1, bitorder="little")[:, : 2 * length]
    codes = bits[:, 0::2] | (bits[:, 1::2] << 1)
    return torch.from_numpy(np.eye(4, dtype=np.float32)[codes].transpose(0, 2, 1).copy())


def bit_planes(cells: np.ndarray, planes: int = 2) -> torch.Tensor:
    bits = np.unpackbits(np.asarray(cells, np.uint8), axis=1, bitorder="little")[:, : 256 * planes]
    return torch.from_numpy(bits.reshape(-1, 256, planes).transpose(0, 2, 1).astype(np.float32))


def bits_flat(cells: np.ndarray, n: int) -> torch.Tensor:
    return torch.from_numpy(np.unpackbits(np.asarray(cells, np.uint8), axis=1, bitorder="little")[:, :n].astype(np.float32))


class GBCNN(nn.Module):
    """Genomic Benchmarks reference CNN (Gresova et al. 2023) with a one-hot stem instead of the char embedding."""

    def __init__(self, classes=2, length=251, channels=4):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(channels, 16, 8), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 8, 8), nn.BatchNorm1d(8), nn.MaxPool1d(2),
            nn.Conv1d(8, 4, 8), nn.BatchNorm1d(4), nn.MaxPool1d(2), nn.Flatten())
        with torch.no_grad():
            flat = self.body(torch.zeros(1, channels, length)).shape[1]
        self.head = nn.Sequential(nn.Linear(flat, 512), nn.Linear(512, classes))

    def forward(self, x):
        return self.head(self.body(x))


class ConvMirror(nn.Module):
    """FP32 counterpart of the logic model: same planes, kernel count, field, pooling windows and FC widths."""

    def __init__(self, planes, kernels, field, window, stride, hidden, classes):
        super().__init__()
        self.conv = nn.Conv1d(planes, kernels, field)
        self.field, self.window, self.stride = field, window, stride
        n = kernels * ((256 - window) // stride + 1)
        layers, d = [], n
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, classes))

    def forward(self, x):
        h = F.relu(self.conv(F.pad(x, (0, self.field - 1))))
        return self.mlp(F.max_pool1d(h, self.window, self.stride).flatten(1))


class MLP(nn.Module):
    def __init__(self, n_in, hidden, classes, standardize=None):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.net = nn.Sequential(*layers, nn.Linear(d, classes))
        mean, std = standardize if standardize is not None else (torch.zeros(n_in), torch.ones(n_in))
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


@torch.no_grad()
def predict(model, x: torch.Tensor, dev, batch=8192) -> np.ndarray:
    model.eval()
    return torch.cat([model(x[i : i + batch].to(dev)).argmax(1).cpu() for i in range(0, len(x), batch)]).numpy()


def fit(model, xtr, ytr, xva, yva, *, epochs, dev, batch=256, lr=1e-3, wd=0.0, seed=0, log=None):
    """Adam + cross-entropy; keeps the epoch with the best validation accuracy."""
    torch.manual_seed(seed)
    model = model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    ytr_t = torch.as_tensor(np.asarray(ytr), dtype=torch.long)
    xtr_d, ytr_d = xtr.to(dev), ytr_t.to(dev)
    gen = torch.Generator().manual_seed(seed)
    best, best_acc, hist = None, -1.0, []
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        for idx in torch.randperm(len(ytr_t), generator=gen).split(batch):
            idx = idx.to(dev)
            loss = F.cross_entropy(model(xtr_d[idx]), ytr_d[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        acc = float((predict(model, xva, dev) == np.asarray(yva)).mean())
        hist.append({"epoch": ep + 1, "val_acc": round(acc, 5), "seconds": round(time.time() - t0, 2)})
        (log or (lambda m: print(m, file=sys.stderr, flush=True)))(hist[-1])
        if acc > best_acc:
            best_acc, best = acc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    return model.eval(), hist


def _sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def throughput(model, x_host: torch.Tensor, *, configs, min_rows=1_000_000, reps=3, single_reps=2000):
    """Best-of-``reps`` samples/s for each (device, dtype, batch); inputs start in host memory.

    ``resident`` rows additionally pre-stage inputs on the device (excludes transfers),
    which is the most favourable setting for PyTorch.
    """
    out = []
    rep = max(1, -(-min_rows // len(x_host)))
    for dev_name, dtype, batch in configs:
        dev = torch.device(dev_name)
        m = copy.deepcopy(model).to(dev, dtype).eval()
        xs = x_host.to(dtype)
        resident = xs.to(dev)
        for staged in (False, True):
            src = resident if staged else xs
            m(src[:batch].to(dev))
            _sync(dev)
            best = float("inf")
            for _ in range(reps):
                t0 = time.perf_counter()
                for _r in range(rep):
                    for i in range(0, len(src), batch):
                        pred = m(src[i : i + batch].to(dev, non_blocking=True)).argmax(1)
                        if not staged:
                            pred = pred.cpu()
                _sync(dev)
                best = min(best, time.perf_counter() - t0)
            out.append({"device": dev_name, "dtype": str(dtype).replace("torch.", ""), "batch": batch,
                        "resident": staged, "rows": rep * len(src),
                        "samples_per_s": rep * len(src) / best})
    lat = []
    m = copy.deepcopy(model).to("cpu", torch.float32).eval()
    one = x_host[:1]
    for _ in range(200):
        m(one)
    for i in range(single_reps):
        t0 = time.perf_counter_ns()
        m(x_host[i % len(x_host)][None]).argmax(1)
        lat.append(time.perf_counter_ns() - t0)
    lat = np.array(lat)
    single = {"device": "cpu", "dtype": "float32", "batch": 1, "p50_ns": int(np.percentile(lat, 50)),
              "p99_ns": int(np.percentile(lat, 99)), "mean_ns": int(lat.mean())}
    return out, single
