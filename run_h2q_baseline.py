"""Baseline measurement of the ORIGINAL H2Q-Transformer (makai891124-prog/H2Q-Transformer, main.py).

The original module is imported unchanged (its CONFIG and classes), so every number here is that code's own behaviour.
Only the training loop is re-written (no checkpoint files, fixed number of steps, timing).

  python run_h2q_baseline.py --orig D:\\manhua\\H2Q-Transformer --steps 400 --out reports/h2q_cell_20261202/results/baseline_orig.json
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import torch
import torch.optim as optim


def load_original(path):
    sys.path.insert(0, path)
    spec = importlib.util.spec_from_file_location("h2q_orig_main", os.path.join(path, "main.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["h2q_orig_main"] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", default=r"D:\manhua\H2Q-Transformer")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    os.chdir(args.orig)
    o = load_original(args.orig)
    cfg = dict(o.CONFIG)
    torch.manual_seed(args.seed)
    tr = o.SequentialLoader(cfg["seq_len"], cfg["batch_size"], cfg["data_dir"], "train")
    va = o.SequentialLoader(cfg["seq_len"], cfg["batch_size"], cfg["data_dir"], "val")
    model = o.H2Q_Transformer_Stream(256, cfg).to(o.device_compute)
    n_params = sum(p.numel() for p in model.parameters())
    per_module = {}
    for name, p in model.named_parameters():
        key = name.split(".")[0] if not name.startswith("layers") else "layers"
        per_module[key] = per_module.get(key, 0) + p.numel()
    opt = optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")
    torch.cuda.reset_peak_memory_stats()

    losses, vals, times = [], [], []
    model.train()
    for it in range(args.steps):
        xb, yb = tr.next_batch()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            _, loss, _ = model(xb, yb)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        losses.append(loss.item())
        if (it + 1) % args.eval_every == 0 or it == 0:
            vx, vy = va.next_batch()
            model.eval()
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                _, vl, _ = model(vx, vy)
            model.train()
            vals.append((it + 1, vl.item()))
            print(f"step {it + 1:5d} train {loss.item():.4f} val {vl.item():.4f}  {times[-1] * 1e3:.1f} ms", flush=True)

    warm = times[20:] if len(times) > 40 else times
    ms = 1e3 * sum(warm) / len(warm)
    tok = cfg["batch_size"] * cfg["seq_len"]
    res = {
        "what": "original H2Q-Transformer main.py, unchanged model, fp16 autocast + GradScaler, B=24 T=128",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "params": n_params,
        "params_by_module": per_module,
        "steps": args.steps,
        "ms_per_step": ms,
        "tokens_per_s": tok / (ms / 1e3),
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30,
        "train_loss_first": losses[0],
        "train_loss_mean_last50": sum(losses[-50:]) / len(losses[-50:]),
        "val": vals,
        "config": cfg,
    }
    print(json.dumps({k: v for k, v in res.items() if k != "config"}, indent=1))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
