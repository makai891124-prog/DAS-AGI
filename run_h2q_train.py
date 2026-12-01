"""One harness for every torch/GPU H2Q experiment: the ORIGINAL model or hyperworld.h2q variants, same data, same loop.

  python run_h2q_train.py --model orig   --steps 400 --out results/x.json
  python run_h2q_train.py --model h2q --linear dense --layout orig --steps 400

Reported per run: parameters, ms/step and tokens/s (after warm-up, CUDA-synchronised), peak VRAM, and the validation
cross-entropy in bits per byte on a fixed set of validation batches.  The cross-entropy is computed from the logits, so it
never contains the original's orthogonality term (which makes the original's printed "loss" look ~2 nats higher).
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from hyperworld import h2q


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["orig", "h2q"], default="h2q")
    ap.add_argument("--orig", default=r"D:\manhua\H2Q-Transformer")
    ap.add_argument("--data", default=h2q.default_data_dir())
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--factor", type=int, default=32)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--axiom", type=float, default=0.1)
    ap.add_argument("--linear", default="dense")
    ap.add_argument("--structure", default="hamilton")
    ap.add_argument("--layout", default="orig")
    ap.add_argument("--gate", default="adjacent")
    ap.add_argument("--no-shared-bank", action="store_true")
    ap.add_argument("--no-sdpa", action="store_true")
    ap.add_argument("--checkpoint", action="store_true")
    ap.add_argument("--mixer", choices=["attn", "qscan", "both", "hscan", "qhscan"], default="attn")
    ap.add_argument("--scan-quats", type=int, default=8)
    ap.add_argument("--house-k", type=int, default=4, help="Householder reflections per token (hscan / qhscan)")
    ap.add_argument("--house-gate", choices=["ste", "none"], default="ste")
    ap.add_argument("--scan-backend", choices=["torch", "cuda"], default="torch")
    ap.add_argument("--no-pos", action="store_true", help="position-free model (the original has learned positions)")
    ap.add_argument("--rounds", type=int, default=1, help="weight-tied passes through the layer stack")
    ap.add_argument("--amp", choices=["fp16", "bf16", "off"], default="fp16")
    ap.add_argument("--tf32", choices=["on", "off"], default="on", help="the original enables TF32 at import; default keeps that")
    ap.add_argument("--fused-opt", action="store_true", help="fused AdamW kernel (the original uses the default foreach path)")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--eval-batches", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    return ap.parse_args(argv)


def build(args, dev):
    if args.model == "orig":
        from run_h2q_baseline import load_original

        cwd = os.getcwd()
        os.chdir(args.orig)
        try:
            o = load_original(args.orig)
        finally:
            os.chdir(cwd)
        cfg = dict(o.CONFIG)
        cfg.update(dim=args.dim, factor_size=args.factor, fixed_rank=args.rank, depth=args.depth, seq_len=args.seq, dropout_rate=args.dropout, axiom_lambda=args.axiom)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return o.H2Q_Transformer_Stream(256, cfg).to(dev)
    cfg = h2q.H2QConfig(
        vocab=256, dim=args.dim, factor=args.factor, rank=args.rank, depth=args.depth, seq_len=args.seq, heads=args.heads,
        dropout=args.dropout, axiom_lambda=args.axiom, linear=args.linear, structure=args.structure, layout=args.layout,
        gate=args.gate, shared_bank=not args.no_shared_bank, sdpa=not args.no_sdpa, checkpoint=args.checkpoint,
        mixer=args.mixer, scan_quats=args.scan_quats, scan_backend=args.scan_backend, pos=not args.no_pos, rounds=args.rounds,
        house_k=args.house_k, house_gate=args.house_gate,
    )
    return h2q.H2QLM(cfg).to(dev)


def run(args):
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = build(args, dev)
    flag = args.tf32 == "on"
    torch.backends.cuda.matmul.allow_tf32 = flag
    torch.backends.cudnn.allow_tf32 = flag
    n_params = sum(p.numel() for p in model.parameters())
    tr = h2q.Stream(h2q.load_text_bytes(os.path.join(args.data, "wiki.train.raw")), args.seq, args.batch, dev)
    va = h2q.Stream(h2q.load_text_bytes(os.path.join(args.data, "wiki.valid.raw")), args.seq, 8, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, fused=args.fused_opt)
    use_amp = args.amp != "off"
    adt = torch.float16 if args.amp == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp == "fp16"))
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    def val_bpb():
        model.eval()
        va.i = 0
        tot = 0.0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=adt, enabled=use_amp):
            for _ in range(args.eval_batches):
                x, y = va.next_batch()
                logits = model(x)[0]
                tot += F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1)).item()
        model.train()
        return tot / args.eval_batches / math.log(2)

    times, losses, curve = [], [], []
    model.train()
    for it in range(args.steps):
        x, y = tr.next_batch()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=adt, enabled=use_amp):
            _, loss, _ = model(x, y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        losses.append(loss.item())
        if (it + 1) in (args.steps // 4, args.steps // 2, 3 * args.steps // 4):
            curve.append((it + 1, val_bpb()))
    skip = min(20, len(times) // 4)
    warm = times[skip:]
    ms = 1e3 * sum(warm) / len(warm)
    final = val_bpb()
    curve.append((args.steps, final))
    res = {
        "tag": args.tag,
        "model": args.model,
        "args": vars(args),
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "params": n_params,
        "ms_per_step": ms,
        "tokens_per_s": args.batch * args.seq / (ms / 1e3),
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30,
        "val_bpb": final,
        "val_curve_bpb": curve,
        "train_loss_last50": sum(losses[-50:]) / len(losses[-50:]),
        "finite": bool(all(math.isfinite(v) for v in losses)),
    }
    return res


def main():
    args = get_args()
    res = run(args)
    print(json.dumps({k: v for k, v in res.items() if k != "args"}))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
