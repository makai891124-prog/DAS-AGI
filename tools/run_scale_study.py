"""Multi-scale capability-attribution benchmark suite for DAS-AGI / H2Q / HyperWorld.

Tests the core hypothesis:
    "Are the capability limits measured at small scale (WikiText-2, 1.1M params, 2k steps;
     S5_32 unsolved; Attention at chance on A5/S5; dense spectral tasks) caused by insufficient
     scale (parameters, tokens, data diversity, context length, optimization budget), or by
     structural / algebraic bottlenecks?"

Suites:
    lm_scale       WikiText-103 byte-LM scaling across parameter & token ladders:
                   H2Q-Hamilton vs H2Q-Free vs Dense (param-matched & width-matched)
                   and Attention vs qscan vs hscan vs hybrid(both) with dense weights.
    lm_context     Context-length scaling (T = 128, 512, 1024) on WikiText-103:
                   orig_layout (16-tok block defect) vs heads_layout vs dense vs scans.
    state_scale    Non-Abelian state-tracking scaling (A5_2, S5_8, S5_32):
                   (a) scaling hscan width/depth/channels/steps & supervision density on S5_32;
                   (b) scaling pure Attention (10x-40x params) on A5_2/S5_8 to test TC^0 barrier.
    spectral_scale Sparse spectral (Walsh-Fourier OMP/MDL) scaling with input dimension n
                   and on real WikiText-103 next-byte bit prediction.

All outputs are written as structured JSON/JSONL with explicit hardware, seed, dataset hash,
parameter counts, token budgets, validation learning curves, and held-out test metrics.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hyperworld import h2q
from hyperworld.tasks import parse_task


# ---------------------------------------------------------------------------
# Dataset utilities (memory-efficient uint8 streaming for WikiText-103)
# ---------------------------------------------------------------------------

def _sha256_head(path: Path, max_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(max_bytes))
    return f"sha256_head1m:{h.hexdigest()[:16]}:size={path.stat().st_size}"


def ensure_wikitext103(data_dir: Path) -> Dict[str, Path]:
    """Download/extract WikiText-103 raw byte arrays (.bin uint8) if missing.

    Uses HuggingFace parquet files directly via huggingface_hub/pyarrow or datasets,
    or falls back to raw text files if already present. Stores compact uint8 .bin files
    matching H2Q's exact byte mapping (ord(c) if < 256 else 0).
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": data_dir / "wt103_train.u8",
        "valid": data_dir / "wt103_valid.u8",
        "test": data_dir / "wt103_test.u8",
    }
    if all(p.exists() and p.stat().st_size > 100_000 for p in paths.values()):
        return paths

    # Option 1: HuggingFace parquet direct download (fast, low RAM)
    import urllib.request
    import pyarrow.parquet as pq

    base_url = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1"
    split_files = {
        "train": ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"],
        "valid": ["validation-00000-of-00001.parquet"],
        "test": ["test-00000-of-00001.parquet"],
    }

    def _download(url: str, dst: Path):
        if dst.exists() and dst.stat().st_size > 100_000:
            return
        tmp = dst.with_suffix(".part")
        print(f"[data] downloading {url} -> {dst.name}", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "das-agi-scale-study/1.0"})
        with urllib.request.urlopen(req, timeout=180) as r, tmp.open("wb") as out:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        tmp.replace(dst)

    def _encode_chunk(texts: List[str]) -> np.ndarray:
        joined = "".join(texts)
        # Fast UTF-8 / Latin-1 hybrid matching H2Q load_text_bytes:
        # ord(c) < 256 keeps ord(c), ord(c) >= 256 -> 0.
        raw = joined.encode("latin-1", errors="replace")
        # Wait: errors='replace' emits b'?' (63), not 0! Use exact codepoint map on non-ASCII.
        # Faster exact path: encode to uint32 via utf-32-le (4 bytes per char), clip >= 256 to 0.
        arr = np.frombuffer(joined.encode("utf-32-le"), dtype=np.uint32)
        out = np.where(arr < 256, arr, 0).astype(np.uint8)
        return out

    for split, files in split_files.items():
        if paths[split].exists() and paths[split].stat().st_size > 100_000:
            continue
        tmp_bin = paths[split].with_suffix(".u8.part")
        total = 0
        with tmp_bin.open("wb") as out_f:
            for fname in files:
                pq_path = data_dir / fname
                _download(f"{base_url}/{fname}", pq_path)
                pf = pq.ParquetFile(pq_path)
                for rg in range(pf.num_row_groups):
                    tbl = pf.read_row_group(rg, columns=["text"])
                    col = tbl["text"].to_pylist()
                    # Batch in chunks of 50k lines to keep peak RAM < 1 GB
                    for i in range(0, len(col), 50000):
                        enc = _encode_chunk([s for s in col[i : i + 50000] if s])
                        out_f.write(enc.tobytes())
                        total += len(enc)
        tmp_bin.replace(paths[split])
        print(f"[data] prepared {split}: {total:,} bytes -> {paths[split].name}", flush=True)
    return paths


class ByteStream:
    """Memory-efficient uint8 stream: keeps corpus in CPU RAM (uint8), streams int64 minibatches to GPU."""

    def __init__(self, bin_path: Path, seq_len: int, batch: int, device: torch.device):
        raw = np.memmap(bin_path, dtype=np.uint8, mode="r")
        self.total_bytes = len(raw)
        n = self.total_bytes // batch
        # Materialise compact uint8 tensor in CPU RAM (~540 MB for full WikiText-103 train)
        arr = np.array(raw[: n * batch], dtype=np.uint8, copy=True)
        self.data = torch.from_numpy(arr).view(batch, n)
        self.block = seq_len
        self.n = n
        self.batch = batch
        self.device = device
        self.i = 0

    def reset(self):
        self.i = 0

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.i + self.block + 1 > self.n:
            self.i = 0
        x = self.data[:, self.i : self.i + self.block].to(self.device, dtype=torch.long, non_blocking=True)
        y = self.data[:, self.i + 1 : self.i + self.block + 1].to(self.device, dtype=torch.long, non_blocking=True)
        self.i += self.block
        return x, y


# ---------------------------------------------------------------------------
# Suite 1 & 2: Language Modeling Scaling (WikiText-103)
# ---------------------------------------------------------------------------

def train_lm_run(
    cfg_spec: Dict[str, Any],
    paths: Dict[str, Path],
    device: torch.device,
    host_tag: str,
    seed: int = 0,
    amp_mode: str = "fp16",
    eval_batches: int = 64,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    seq = int(cfg_spec["seq"])
    batch = int(cfg_spec["batch"])
    grad_accum = int(cfg_spec.get("grad_accum", 1))
    steps = int(cfg_spec["steps"])
    lr = float(cfg_spec.get("lr", 6e-4))
    wd = float(cfg_spec.get("wd", 0.02))

    mcfg = h2q.H2QConfig(
        vocab=256,
        dim=int(cfg_spec["dim"]),
        factor=int(cfg_spec.get("factor", 32)),
        rank=int(cfg_spec.get("rank", 8)),
        depth=int(cfg_spec["depth"]),
        seq_len=seq,
        heads=int(cfg_spec.get("heads", 8)),
        dropout=float(cfg_spec.get("dropout", 0.1)),
        axiom_lambda=float(cfg_spec.get("axiom_lambda", 0.1)),
        linear=str(cfg_spec.get("linear", "dense")),
        structure=str(cfg_spec.get("structure", "hamilton")),
        layout=str(cfg_spec.get("layout", "heads")),
        gate=str(cfg_spec.get("gate", "adjacent")),
        shared_bank=bool(cfg_spec.get("shared_bank", True)),
        sdpa=True,
        checkpoint=bool(cfg_spec.get("checkpoint", False)),
        mixer=str(cfg_spec.get("mixer", "attn")),
        scan_quats=int(cfg_spec.get("scan_quats", 8)),
        house_k=int(cfg_spec.get("house_k", 4)),
        house_gate=str(cfg_spec.get("house_gate", "ste")),
        scan_backend=str(cfg_spec.get("scan_backend", "torch")),
        pos=bool(cfg_spec.get("pos", True)),
        rounds=int(cfg_spec.get("rounds", 1)),
    )
    model = h2q.H2QLM(mcfg).to(device)
    n_params = model.n_params()

    tr = ByteStream(paths["train"], seq, batch, device)
    va = ByteStream(paths["valid"], seq, 8, device)
    te = ByteStream(paths["test"], seq, 8, device)

    use_fused = device.type == "cuda"
    try:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, fused=use_fused)
    except Exception:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    warm = max(50, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warm
        if s < warm
        else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(1, steps - warm))),
    )

    use_amp = device.type == "cuda" and amp_mode != "off"
    adt = torch.bfloat16 if (amp_mode == "bf16" and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and adt == torch.float16))

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    def eval_bpb(stream: ByteStream, n_batches: int) -> float:
        model.eval()
        stream.reset()
        tot = 0.0
        with torch.no_grad(), torch.amp.autocast(device.type, dtype=adt, enabled=use_amp):
            for _ in range(n_batches):
                x, y = stream.next_batch()
                logits = model(x)[0]
                tot += F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1)).item()
        model.train()
        return tot / n_batches / math.log(2)

    toks_per_step = batch * grad_accum * seq
    eval_points = sorted({max(1, int(steps * f)) for f in (0.1, 0.25, 0.5, 0.75, 1.0)})
    curve: List[Dict[str, Any]] = []
    step_times: List[float] = []
    train_ces: List[float] = []

    t_wall0 = time.perf_counter()
    model.train()
    for it in range(steps):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        ce_acc = 0.0
        for _ in range(grad_accum):
            x, y = tr.next_batch()
            with torch.amp.autocast(device.type, dtype=adt, enabled=use_amp):
                _, loss, _ = model(x, y)
                loss_scaled = loss / grad_accum
            scaler.scale(loss_scaled).backward()
            ce_acc += float(model.last_ce.item()) / grad_accum
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        step_times.append(time.perf_counter() - t0)
        train_ces.append(ce_acc)

        step_num = it + 1
        if step_num in eval_points:
            vbpb = eval_bpb(va, eval_batches)
            pt = {
                "step": step_num,
                "tokens_seen": step_num * toks_per_step,
                "val_bpb": round(vbpb, 5),
                "train_bpb_recent": round(float(np.mean(train_ces[-50:])) / math.log(2), 5),
                "elapsed_s": round(time.perf_counter() - t_wall0, 2),
            }
            curve.append(pt)
            print(
                f"  [{cfg_spec['name']}|s{seed}] step {step_num}/{steps} "
                f"tok={pt['tokens_seen']/1e6:.2f}M val_bpb={vbpb:.4f} elapsed={pt['elapsed_s']}s",
                flush=True,
            )

    test_bpb = eval_bpb(te, eval_batches)
    skip = min(20, len(step_times) // 4)
    warm_times = step_times[skip:]
    ms_per_step = 1e3 * sum(warm_times) / max(1, len(warm_times))
    peak_vram = torch.cuda.max_memory_allocated() / (2**30) if device.type == "cuda" else 0.0
    total_tokens = steps * toks_per_step
    finite = bool(all(math.isfinite(v) for v in train_ces))

    return {
        "suite": cfg_spec.get("suite", "lm_scale"),
        "name": cfg_spec["name"],
        "tier": cfg_spec.get("tier", "custom"),
        "seed": seed,
        "host": host_tag,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor(),
        "torch": torch.__version__,
        "amp": str(adt) if use_amp else "off",
        "dataset": "wikitext-103-raw-v1",
        "dataset_train_bytes": tr.total_bytes,
        "dataset_hash": _sha256_head(paths["train"]),
        "config": cfg_spec,
        "params": n_params,
        "tokens_seen": total_tokens,
        "tokens_per_step": toks_per_step,
        "ms_per_step": round(ms_per_step, 3),
        "tokens_per_s": round(toks_per_step / (ms_per_step / 1e3), 1),
        "peak_vram_gb": round(peak_vram, 4),
        "val_bpb": round(curve[-1]["val_bpb"], 5),
        "test_bpb": round(test_bpb, 5),
        "train_bpb_last50": round(float(np.mean(train_ces[-50:])) / math.log(2), 5),
        "val_curve": curve,
        "wall_seconds": round(time.perf_counter() - t_wall0, 2),
        "finite": finite,
    }


def get_lm_scale_specs(profile: str = "colab_t4") -> List[Dict[str, Any]]:
    """Scale ladder covering Small (~1.1M), Medium (~3.5M-11M), and Large (~12M-38M) regimes."""
    if profile == "colab_t4":
        # Iso-token 10.24M fresh WikiText-103 bytes (2500 steps x 4096 tok/step) across S/M/L/Mixer tiers on Tesla T4.
        return [
            # --- Tier S (~1.1M params, 10.24M fresh WT-103 tokens) ---
            dict(suite="lm_scale", tier="S", name="S_h2q_hamilton_heads", dim=768, depth=12, factor=32, rank=8, heads=8, structure="hamilton", layout="heads", mixer="attn", seq=128, batch=32, steps=2500, lr=6e-4),
            dict(suite="lm_scale", tier="S", name="S_h2q_hamilton_orig", dim=768, depth=12, factor=32, rank=8, heads=8, structure="hamilton", layout="orig", mixer="attn", seq=128, batch=32, steps=2500, lr=6e-4),
            dict(suite="lm_scale", tier="S", name="S_dense_matched", dim=224, depth=12, factor=4, rank=8, heads=4, structure="dense", layout="heads", mixer="attn", seq=128, batch=32, steps=2500, lr=6e-4),
            # --- Tier M (~3.5M-11.2M params, 10.24M fresh WT-103 tokens) ---
            dict(suite="lm_scale", tier="M", name="M_h2q_hamilton_wide", dim=1536, depth=16, factor=32, rank=16, heads=8, structure="hamilton", layout="heads", mixer="attn", seq=128, batch=32, steps=2500, lr=5e-4, checkpoint=True),
            dict(suite="lm_scale", tier="M", name="M_h2q_highrank32", dim=768, depth=12, factor=32, rank=32, heads=8, structure="hamilton", layout="heads", mixer="attn", seq=128, batch=32, steps=2500, lr=5e-4),
            dict(suite="lm_scale", tier="M", name="M_dense_matched_3.7m", dim=448, depth=12, factor=4, rank=8, heads=8, structure="dense", layout="heads", mixer="attn", seq=128, batch=32, steps=2500, lr=5e-4),
            dict(suite="lm_scale", tier="M", name="M_dense_dim768_11m", dim=768, depth=12, factor=32, rank=8, heads=8, structure="dense", layout="heads", mixer="attn", seq=128, batch=32, steps=2500, lr=5e-4),
            # --- Decoupling scan mixers with DENSE weights (removes HKL confound!) ---
            dict(suite="lm_scale", tier="M_mixer", name="M_dense_qscan", dim=768, depth=12, factor=32, rank=8, heads=8, structure="dense", layout="heads", mixer="qscan", scan_quats=16, pos=False, seq=128, batch=32, steps=2500, lr=5e-4),
            dict(suite="lm_scale", tier="M_mixer", name="M_dense_hscan", dim=768, depth=12, factor=32, rank=8, heads=8, structure="dense", layout="heads", mixer="hscan", scan_quats=8, house_k=4, pos=False, seq=128, batch=32, steps=2500, lr=5e-4),
            dict(suite="lm_scale", tier="M_mixer", name="M_dense_both_hybrid", dim=768, depth=12, factor=32, rank=8, heads=8, structure="dense", layout="heads", mixer="both", scan_quats=16, pos=True, seq=128, batch=32, steps=2500, lr=5e-4),
            # --- Tier L (~12M-19M params on T4 with checkpointing, 10.24M fresh WT-103 tokens) ---
            dict(suite="lm_scale", tier="L", name="L_h2q_hamilton_d2048", dim=2048, depth=16, factor=32, rank=32, heads=16, structure="hamilton", layout="heads", mixer="attn", seq=128, batch=16, grad_accum=2, steps=2500, lr=4e-4, checkpoint=True),
            dict(suite="lm_scale", tier="L", name="L_dense_d1024_19m", dim=1024, depth=12, factor=32, rank=8, heads=8, structure="dense", layout="heads", mixer="attn", seq=128, batch=16, grad_accum=2, steps=2500, lr=4e-4, checkpoint=True),
        ]
    else:
        # Local RTX 4070 Ti SUPER (16GB, ~4x faster than T4): push deeper to 38M params & 49M tokens + long context!
        return [
            dict(suite="lm_scale", tier="XL", name="XL_h2q_hamilton_d2048_L24_r32", dim=2048, depth=24, factor=32, rank=32, heads=16, structure="hamilton", layout="heads", mixer="attn", seq=256, batch=16, grad_accum=2, steps=4000, lr=4e-4, checkpoint=True),
            dict(suite="lm_scale", tier="XL", name="XL_h2q_free_d2048_L24_r32", dim=2048, depth=24, factor=32, rank=32, heads=16, structure="free", layout="heads", mixer="attn", seq=256, batch=16, grad_accum=2, steps=4000, lr=4e-4, checkpoint=True),
            dict(suite="lm_scale", tier="XL", name="XL_dense_matched_13m", dim=768, depth=14, factor=32, rank=8, heads=8, structure="dense", layout="heads", mixer="attn", seq=256, batch=16, grad_accum=2, steps=4000, lr=4e-4, checkpoint=False),
            dict(suite="lm_scale", tier="XL", name="XL_dense_d1024_L24_38m", dim=1024, depth=24, factor=32, rank=8, heads=8, structure="dense", layout="heads", mixer="attn", seq=256, batch=16, grad_accum=2, steps=4000, lr=3e-4, checkpoint=True),
            dict(suite="lm_scale", tier="XL", name="XL_dense_both_hybrid_15m", dim=768, depth=14, factor=32, rank=8, heads=8, structure="dense", layout="heads", mixer="both", scan_quats=16, pos=True, seq=256, batch=16, grad_accum=2, steps=4000, lr=4e-4, checkpoint=False),
        ]


def get_lm_context_specs() -> List[Dict[str, Any]]:
    """Context-length scaling (T = 128 vs 512) at constant 4096 tokens/step on WikiText-103."""
    specs = []
    for seq, batch in ((128, 32), (512, 8)):
        for tag, extra in (
            ("h2q_orig", dict(structure="hamilton", layout="orig", mixer="attn")),
            ("h2q_heads", dict(structure="hamilton", layout="heads", mixer="attn")),
            ("dense_heads", dict(structure="dense", layout="heads", mixer="attn")),
            ("dense_both", dict(structure="dense", layout="heads", mixer="both", scan_quats=16)),
        ):
            specs.append(
                dict(
                    suite="lm_context",
                    tier=f"T{seq}",
                    name=f"ctx_T{seq}_{tag}",
                    dim=768,
                    depth=12,
                    factor=32,
                    rank=8,
                    heads=8,
                    seq=seq,
                    batch=batch,
                    steps=2500,
                    lr=6e-4,
                    **extra,
                )
            )
    return specs


# ---------------------------------------------------------------------------
# Suite 3: Non-Abelian State-Tracking Scaling (S5_32, A5_2, S5_8)
# ---------------------------------------------------------------------------

def sample_with_prefixes(wp, batch: int, lmin: int, lmax: int, rng: np.random.Generator):
    """Sample word-problem sequences AND exact prefix states at every position t=0..lmax-1."""
    lengths = rng.integers(lmin, lmax + 1, batch)
    tok = rng.integers(1, len(wp.gens) + 1, (batch, lmax))
    tok[np.arange(lmax)[None] >= lengths[:, None]] = 0
    prefix_y = np.full((batch, lmax), -100, dtype=np.int64)
    cur = np.full(batch, wp.identity, dtype=np.int64)
    for t in range(lmax):
        g = wp.gens[np.maximum(tok[:, t] - 1, 0)]
        cur = np.where(t < lengths, wp.mul[g, cur], cur)
        prefix_y[:, t] = np.where(t < lengths, cur, -100)
    return tok, cur, prefix_y, lengths


def run_state_scale_one(spec: Dict[str, Any], device: torch.device, host_tag: str, seed: int = 0) -> Dict[str, Any]:
    wp = parse_task(spec["task"])
    V, C = wp.vocab, wp.n_classes
    indist = wp.sample(512, 3, 40, np.random.default_rng(30000 + seed))
    val = wp.sample(512, 40, 256, np.random.default_rng(10000 + seed))
    test = wp.sample(512, 256, 1000, np.random.default_rng(20000 + seed))

    def build_model():
        cfg = h2q.H2QConfig(
            vocab=V,
            out_vocab=C,
            dim=int(spec["dim"]),
            factor=int(spec.get("factor", 4)),
            rank=int(spec.get("rank", 4)),
            depth=int(spec["depth"]),
            heads=int(spec.get("heads", 4)),
            dropout=0.0,
            pos=bool(spec.get("pos", False)),
            seq_len=1024 if spec.get("pos", False) else 128,
            rounds=int(spec.get("rounds", 1)),
            scan_backend="torch",
            sdpa=True,
            structure=str(spec.get("structure", "hamilton")),
            layout="heads",
            mixer=str(spec["mixer"]),
            scan_quats=int(spec.get("scan_quats", 8)),
            house_k=int(spec.get("house_k", 4)),
            house_gate=str(spec.get("house_gate", "ste")),
        )
        return h2q.H2QLM(cfg).to(device)

    def evaluate(model, data):
        tok, y, L = data
        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(L), 64):
                x = torch.tensor(tok[i : i + 64], device=device)
                logits = model(x)[0]
                idx = torch.tensor(L[i : i + 64], device=device) - 1
                preds.append(logits[torch.arange(len(idx), device=device), idx].argmax(-1).cpu().numpy())
        model.train()
        return float((np.concatenate(preds) == y).mean())

    steps = int(spec["steps"])
    batch = int(spec.get("batch", 128))
    lr = float(spec.get("lr", 3e-3))
    supervision = str(spec.get("supervision", "last"))  # "last" or "prefix"
    attempts = int(spec.get("attempts", 2))

    t0 = time.perf_counter()
    best_overall = (-1.0, None)
    used_attempts = 0
    n_params = 0
    hist: List[Dict[str, Any]] = []

    for att in range(attempts):
        used_attempts += 1
        torch.manual_seed(seed * 100 + att)
        rng = np.random.default_rng(seed * 100 + att)
        model = build_model()
        n_params = model.n_params()
        hkls = [m for m in model.modules() if isinstance(m, h2q.HKL)]
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
        warm = max(100, steps // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: (s + 1) / warm
            if s < warm
            else 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(1, steps - warm))),
        )
        best = (-1.0, None)
        for step in range(steps):
            frac = step / steps
            lmax = 6 if frac < 0.25 else int(6 + (40 - 6) * min(1.0, (frac - 0.25) / 0.45))
            tok, y_last, prefix_y, L = sample_with_prefixes(wp, batch, 3, lmax, rng)
            x = torch.tensor(tok, device=device)
            logits = model(x)[0]
            if supervision == "prefix":
                ce = F.cross_entropy(logits.reshape(-1, C), torch.tensor(prefix_y, device=device).reshape(-1), ignore_index=-100)
            else:
                idx = torch.tensor(L, device=device) - 1
                ce = F.cross_entropy(logits[torch.arange(batch, device=device), idx], torch.tensor(y_last, device=device))
            ortho = sum(h.ortho_loss() for h in hkls) if hkls else 0.0
            loss = ce + 1e-3 * ortho
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            if (step + 1) % 500 == 0 or step == steps - 1:
                acc_val = evaluate(model, val)
                acc_in = evaluate(model, indist)
                hist.append({"attempt": att, "step": step + 1, "indist": round(acc_in, 4), "val_40_256": round(acc_val, 4)})
                print(
                    f"  [{spec['name']}|s{seed}|a{att}] step {step+1}/{steps} "
                    f"indist={acc_in:.3f} val_40_256={acc_val:.3f}",
                    flush=True,
                )
                if acc_val > best[0]:
                    best = (acc_val, copy.deepcopy(model.state_dict()))
                if acc_val >= 0.998:
                    break
        if best[0] > best_overall[0]:
            best_overall = best
        if best_overall[0] >= 0.95:
            break

    model = build_model()
    if best_overall[1] is not None:
        model.load_state_dict(best_overall[1])
    res_in = evaluate(model, indist)
    res_val = best_overall[0]
    res_test = evaluate(model, test)
    return {
        "suite": "state_scale",
        "name": spec["name"],
        "task": spec["task"],
        "seed": seed,
        "host": host_tag,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor(),
        "params": n_params,
        "config": spec,
        "indist_3_40": round(res_in, 4),
        "val_40_256": round(res_val, 4),
        "test_256_1000": round(res_test, 4),
        "attempts": used_attempts,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "history": hist[-12:],
    }


def get_state_scale_specs() -> List[Dict[str, Any]]:
    return [
        # 1. S5_32 scaling ladder: isolate capacity vs supervision density (each run with --seeds 2 gives 2 independent trajectories)
        dict(name="S5_32_hscan_base_last", task="S5_32", mixer="hscan", structure="hamilton", dim=128, depth=2, factor=4, rank=4, scan_quats=8, house_k=4, steps=4000, batch=128, lr=3e-3, supervision="last", attempts=1),
        dict(name="S5_32_hscan_wide_last", task="S5_32", mixer="hscan", structure="dense", dim=256, depth=4, factor=4, rank=4, scan_quats=16, house_k=4, steps=4000, batch=128, lr=2e-3, supervision="last", attempts=1),
        dict(name="S5_32_hscan_base_prefix", task="S5_32", mixer="hscan", structure="hamilton", dim=128, depth=2, factor=4, rank=4, scan_quats=8, house_k=4, steps=4000, batch=128, lr=3e-3, supervision="prefix", attempts=1),
        dict(name="S5_32_hscan_wide_prefix", task="S5_32", mixer="hscan", structure="dense", dim=256, depth=4, factor=4, rank=4, scan_quats=16, house_k=4, steps=5000, batch=128, lr=2e-3, supervision="prefix", attempts=1),
        dict(name="S5_32_hscan_large_prefix", task="S5_32", mixer="hscan", structure="dense", dim=384, depth=4, factor=4, rank=4, scan_quats=24, house_k=4, steps=6000, batch=128, lr=1.5e-3, supervision="prefix", attempts=1),
        # 2. Pure Attention scaling on A5_2 and S5_8 (testing TC^0 barrier with 10x-40x larger dense Transformers + prefix supervision)
        dict(name="A5_2_attn_dense_1.6m_prefix", task="A5_2", mixer="attn", structure="dense", dim=256, depth=6, factor=4, rank=4, heads=8, pos=False, steps=3500, batch=128, lr=1e-3, supervision="prefix", attempts=1),
        dict(name="A5_2_attn_dense_8.5m_prefix", task="A5_2", mixer="attn", structure="dense", dim=512, depth=8, factor=4, rank=4, heads=8, pos=False, steps=4000, batch=64, lr=5e-4, supervision="prefix", attempts=1),
        dict(name="A5_2_attn_dense_8.5m_pos_prefix", task="A5_2", mixer="attn", structure="dense", dim=512, depth=8, factor=4, rank=4, heads=8, pos=True, steps=4000, batch=64, lr=5e-4, supervision="prefix", attempts=1),
        dict(name="S5_8_attn_dense_8.5m_prefix", task="S5_8", mixer="attn", structure="dense", dim=512, depth=8, factor=4, rank=4, heads=8, pos=False, steps=4000, batch=64, lr=5e-4, supervision="prefix", attempts=1),
        # 3. Positive control: hscan prefix on S5_8
        dict(name="S5_8_hscan_prefix_ctrl", task="S5_8", mixer="hscan", structure="hamilton", dim=128, depth=2, factor=4, rank=4, scan_quats=8, house_k=4, steps=3000, batch=128, lr=3e-3, supervision="prefix", attempts=1),
    ]


# ---------------------------------------------------------------------------
# Suite 4: Sparse Spectral Scaling (Experiment 2 of Strategic Master Plan)
# ---------------------------------------------------------------------------

def run_spectral_scale(paths: Optional[Dict[str, Path]], host_tag: str) -> Dict[str, Any]:
    """Scale Walsh-Fourier OMP/MDL across dimensions n=8..20 and on real WikiText-103 byte-bit prediction."""
    from das_agi.spectral import SpectralLearner, accuracy, baseline_knn, baseline_linear_bits

    results: Dict[str, Any] = {"suite": "spectral_scale", "host": host_tag, "synthetic_scaling": [], "real_text_bits": []}
    rng = np.random.default_rng(2026)

    # Part A: Synthetic dimension scaling (n = 8, 12, 16, 20) for parity3 vs threshold vs random-dense
    for n in (8, 12, 16, 20):
        for kind in ("parity3", "majority_k5", "carry_half", "dense_hash"):
            for m in (64, 192, 512):
                n_test = 1024
                X_tr = rng.integers(0, 2, size=(m, n))
                X_te = rng.integers(0, 2, size=(n_test, n))

                def _label(X):
                    if kind == "parity3":
                        return ((X[:, 0] ^ X[:, n // 3] ^ X[:, (2 * n) // 3]) & 1).astype(float)
                    if kind == "majority_k5":
                        return (X[:, :5].sum(axis=1) >= 3).astype(float)
                    if kind == "carry_half":
                        h = n // 2
                        p = (1 << np.arange(h))
                        a = (X[:, :h] * p).sum(axis=1)
                        b = (X[:, h : 2 * h] * p).sum(axis=1)
                        return ((a + b) >= (1 << h)).astype(float)
                    # deterministic pseudo-random dense boolean function
                    packed = np.packbits(X, axis=1)
                    return np.array(
                        [hashlib.blake2b(row.tobytes(), digest_size=1).digest()[0] & 1 for row in packed],
                        dtype=float,
                    )

                y_tr, y_te = _label(X_tr), _label(X_te)
                # Fast vectorized degree<=3 OMP for scaling to n=20
                t0 = time.perf_counter()
                omp_acc, terms_found = _fast_omp_eval(X_tr, y_tr, X_te, y_te, max_degree=3, max_terms=12)
                dt = time.perf_counter() - t0
                lin_acc = accuracy(baseline_linear_bits(X_tr, y_tr, X_te), y_te)
                # Vectorized 1-NN Hamming
                dists = np.abs(X_te[:, None, :] - X_tr[None, :, :]).sum(axis=2)
                knn_acc = float(np.mean(y_tr[dists.argmin(axis=1)] == y_te))
                row = {
                    "n": n,
                    "kind": kind,
                    "m_train": m,
                    "n_test": n_test,
                    "omp_d3_acc": round(omp_acc, 4),
                    "linear_acc": round(lin_acc, 4),
                    "knn_acc": round(knn_acc, 4),
                    "terms_found": terms_found,
                    "seconds": round(dt, 3),
                }
                results["synthetic_scaling"].append(row)

    # Part B: Real natural task — WikiText-103 byte-stream next-byte bit prediction (n=16 bits = prev 2 bytes)
    if paths and paths["train"].exists() and paths["valid"].exists():
        tr_bytes = np.fromfile(paths["train"], dtype=np.uint8, count=200_000)
        va_bytes = np.fromfile(paths["valid"], dtype=np.uint8, count=50_000)

        def make_bit_dataset(buf: np.ndarray, n_samples: int, bit_pos: int, seed_local: int):
            r = np.random.default_rng(seed_local)
            idx = r.integers(2, len(buf) - 1, size=n_samples)
            b0 = buf[idx - 2][:, None]
            b1 = buf[idx - 1][:, None]
            X0 = ((b0 >> np.arange(8, dtype=np.uint8)) & 1).astype(np.int64)
            X1 = ((b1 >> np.arange(8, dtype=np.uint8)) & 1).astype(np.int64)
            X = np.hstack([X0, X1])  # 16 binary input features (2 previous bytes)
            y = ((buf[idx] >> bit_pos) & 1).astype(float)
            return X, y

        for bit_pos in (0, 2, 5, 6):  # LSB, mid, ASCII-case/class bits
            for m in (256, 1024, 4096):
                X_tr, y_tr = make_bit_dataset(tr_bytes, m, bit_pos, 100 + bit_pos * 10 + m)
                X_te, y_te = make_bit_dataset(va_bytes, 4096, bit_pos, 900 + bit_pos)
                omp_acc, terms_found = _fast_omp_eval(X_tr, y_tr, X_te, y_te, max_degree=3, max_terms=16)
                lin_acc = accuracy(baseline_linear_bits(X_tr, y_tr, X_te), y_te)
                maj = max(float(np.mean(y_te)), 1.0 - float(np.mean(y_te)))
                dists = np.abs(X_te[:1024, None, :] - X_tr[None, :, :]).sum(axis=2)
                knn_acc = float(np.mean(y_tr[dists.argmin(axis=1)] == y_te[:1024]))
                results["real_text_bits"].append(
                    {
                        "task": f"wt103_nextbyte_bit{bit_pos}",
                        "n_bits": 16,
                        "m_train": m,
                        "n_test": 4096,
                        "majority_baseline": round(maj, 4),
                        "omp_d3_acc": round(omp_acc, 4),
                        "linear_acc": round(lin_acc, 4),
                        "knn_acc": round(knn_acc, 4),
                        "terms_found": terms_found,
                    }
                )
    return results


def _fast_omp_eval(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, max_degree: int = 3, max_terms: int = 12) -> Tuple[float, int]:
    """Vectorized Walsh-Fourier OMP up to degree `max_degree` (scales smoothly to n=20+)."""
    import itertools

    n = X_tr.shape[1]
    S_tr = 1.0 - 2.0 * X_tr.astype(np.float64)  # {0,1} -> {+1,-1}
    S_te = 1.0 - 2.0 * X_te.astype(np.float64)

    combos = []
    cols_tr = []
    for d in range(1, max_degree + 1):
        for comb in itertools.combinations(range(n), d):
            combos.append(comb)
            col = S_tr[:, comb[0]].copy()
            for idx in comb[1:]:
                col *= S_tr[:, idx]
            cols_tr.append(col)
    Phi_tr = np.column_stack(cols_tr)  # (m, B)
    bias = float(np.mean(y_tr))
    target = y_tr - bias
    residual = target.copy()
    selected: List[int] = []
    for _ in range(min(max_terms, Phi_tr.shape[1])):
        corrs = np.abs(Phi_tr.T @ residual)
        if selected:
            corrs[selected] = -1.0
        best = int(np.argmax(corrs))
        if corrs[best] < 1e-9:
            break
        selected.append(best)
        A = Phi_tr[:, selected]
        coef, *_ = np.linalg.lstsq(A, target, rcond=None)
        residual = target - A @ coef
        if float(np.linalg.norm(residual)) < 1e-9:
            break

    if not selected:
        pred = np.full(len(y_te), bias)
    else:
        A_tr = Phi_tr[:, selected]
        coef, *_ = np.linalg.lstsq(A_tr, target, rcond=None)
        A_te_cols = []
        for idx_c in selected:
            comb = combos[idx_c]
            col = S_te[:, comb[0]].copy()
            for j in comb[1:]:
                col *= S_te[:, j]
            A_te_cols.append(col)
        pred = bias + np.column_stack(A_te_cols) @ coef
    acc = float(np.mean((pred >= 0.5) == y_te))
    return acc, len(selected)


# ---------------------------------------------------------------------------
# Main runner (resumable JSONL output)
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="DAS-AGI / H2Q Large-Scale Attribution Suite")
    ap.add_argument("--suite", choices=["lm_scale", "lm_context", "state_scale", "spectral_scale", "all"], default="lm_scale")
    ap.add_argument("--profile", choices=["colab_t4", "local_4070tis"], default="colab_t4")
    ap.add_argument("--host", default="")
    ap.add_argument("--data-dir", default="/content/data_wikitext103")
    ap.add_argument("--out-dir", default="/content/das_scale_results")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--amp", choices=["fp16", "bf16", "off"], default="fp16")
    ap.add_argument("--only", nargs="*", default=None, help="Optional subset of run names")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    host_tag = args.host or args.profile
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    suites = ["lm_scale", "lm_context", "state_scale", "spectral_scale"] if args.suite == "all" else [args.suite]
    paths = None
    if any(s in suites for s in ("lm_scale", "lm_context", "spectral_scale")):
        paths = ensure_wikitext103(data_dir)

    for suite in suites:
        if suite in ("lm_scale", "lm_context"):
            specs = get_lm_scale_specs(args.profile) if suite == "lm_scale" else get_lm_context_specs()
            out_jsonl = out_dir / f"{suite}_{host_tag}.jsonl"
            done = set()
            if out_jsonl.exists():
                for line in out_jsonl.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        r = json.loads(line)
                        done.add((r["name"], r["seed"]))
            for spec in specs:
                if args.only and spec["name"] not in args.only:
                    continue
                for seed in range(args.seeds):
                    if (spec["name"], seed) in done:
                        print(f"[skip] {spec['name']} s{seed} already done", flush=True)
                        continue
                    print(f"=== RUN {suite}: {spec['name']} (seed={seed}) ===", flush=True)
                    res = train_lm_run(spec, paths, device, host_tag, seed=seed, amp_mode=args.amp)
                    with out_jsonl.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(res) + "\n")
                    print(
                        f"=== DONE {spec['name']} s{seed}: params={res['params']:,} "
                        f"tok={res['tokens_seen']/1e6:.2f}M val_bpb={res['val_bpb']:.4f} "
                        f"test_bpb={res['test_bpb']:.4f} vram={res['peak_vram_gb']:.2f}GB "
                        f"tok/s={res['tokens_per_s']:.0f} wall={res['wall_seconds']}s ===",
                        flush=True,
                    )
        elif suite == "state_scale":
            specs = get_state_scale_specs()
            out_jsonl = out_dir / f"state_scale_{host_tag}.jsonl"
            done = set()
            if out_jsonl.exists():
                for line in out_jsonl.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        r = json.loads(line)
                        done.add((r["name"], r["seed"]))
            for spec in specs:
                if args.only and spec["name"] not in args.only:
                    continue
                for seed in range(args.seeds):
                    if (spec["name"], seed) in done:
                        print(f"[skip] {spec['name']} s{seed} already done", flush=True)
                        continue
                    print(f"=== RUN state_scale: {spec['name']} (seed={seed}) ===", flush=True)
                    res = run_state_scale_one(spec, device, host_tag, seed=seed)
                    with out_jsonl.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(res) + "\n")
                    print(
                        f"=== DONE {spec['name']} s{seed}: params={res['params']:,} "
                        f"in={res['indist_3_40']:.3f} val={res['val_40_256']:.3f} "
                        f"test={res['test_256_1000']:.3f} wall={res['wall_seconds']}s ===",
                        flush=True,
                    )
        elif suite == "spectral_scale":
            out_json = out_dir / f"spectral_scale_{host_tag}.json"
            print("=== RUN spectral_scale ===", flush=True)
            res = run_spectral_scale(paths, host_tag)
            out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
            print(f"=== DONE spectral_scale -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
