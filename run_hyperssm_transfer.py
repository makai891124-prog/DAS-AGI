"""Train the pinned upstream model and export a small, portable DAS evaluation bundle."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

REV = "787fe108b411413b92fbb8022d659dac95ec1de6"
TASKS_HASH = "b973232397bdfb005c82f6b1497c1a3efe8479258f2db498b777824ac7f15d51"
SEEDS = (0, 1, 2)
SPLITS = {"short": (3, 40, 62001), "medium": (40, 256, 62002), "long": (256, 1000, 62003)}


def make_confirmation(gen, out: Path) -> None:
    x, y, lengths = gen(1024, 257, 1000, np.random.default_rng(71001))
    np.savez_compressed(out / "A5_confirm.npz", x=x.astype(np.uint8), y=y.astype(np.uint8),
                        lengths=lengths.astype(np.uint16))


def train(upstream: Path, out: Path) -> None:
    if hashlib.sha256((upstream / "hyperssm/tasks.py").read_bytes()).hexdigest() != TASKS_HASH:
        raise ValueError(f"Expected official tasks.py from {REV}")
    sys.path.insert(0, str(upstream.resolve()))
    import torch
    from hyperssm import get_task, train_word_problem

    torch.set_num_threads(1)
    out.mkdir(exist_ok=True, parents=True)
    for task in ("parity", "A5_2"):
        gen, _, _ = get_task(task)
        data = {}
        for split, (lo, hi, seed) in SPLITS.items():
            x, y, lengths = gen(512, lo, hi, np.random.default_rng(seed))
            data[f"{split}_x"] = x.astype(np.uint8)
            data[f"{split}_y"] = y.astype(np.uint8)
            data[f"{split}_lengths"] = lengths.astype(np.uint16)
        # An independently fitted XOR-state classifier; never fits on test data.
        x, y, _ = gen(8192, 3, 40, np.random.default_rng(61000))
        data["fit_x"], data["fit_y"] = x.astype(np.uint8), y.astype(np.uint8)
        np.savez_compressed(out / f"{task}_data.npz", **data)
        if task == "A5_2":
            make_confirmation(gen, out)

    with np.load(out / "A5_2_data.npz", allow_pickle=False) as archive:
        test = {k: archive[k] for k in archive.files if not k.startswith("fit_")}
    runs = []
    for seed in SEEDS:
        logs = []
        start = time.monotonic()
        model, report = train_word_problem("A5_2", layers=["H"], steps=2000, batch=64,
                                           seed=seed, restarts=0, eval_every=200,
                                           n_val=256, device="cpu", log=logs.append)
        layer = model.layers[0]
        with torch.no_grad():
            tr = layer.alg.transition(layer.generator(torch.eye(3))).detach().numpy().copy()
            tr[0] = [1, 0, 0, 0]
            portable = dict(transitions=tr, weight=model.head.weight.detach().numpy(),
                            bias=model.head.bias.detach().numpy())
            np.savez_compressed(out / f"model_s{seed}.npz", **portable)
            model.eval()
            refs = {}
            for split in SPLITS:
                x = torch.tensor(test[f"{split}_x"], dtype=torch.long)
                lengths = torch.tensor(test[f"{split}_lengths"], dtype=torch.long)
                # Bound peak memory on the length-1000 sequences.
                refs[split] = torch.cat([
                    model.last(model(xx), ll) for xx, ll in zip(x.split(16), lengths.split(16))
                ]).numpy()
            np.savez_compressed(out / f"reference_s{seed}.npz", **refs)
        runs.append(dict(seed=seed, upstream=report, log=logs,
                         seconds=round(time.monotonic() - start, 2)))
        print(f"seed={seed} val={report['val']:.4f} time={runs[-1]['seconds']}s", flush=True)
    metadata = dict(commit=REV, generator_sha256=TASKS_HASH, python=platform.python_version(),
                    numpy=np.__version__, torch=torch.__version__, hardware=platform.machine(),
                    splits=SPLITS, n_test=512, fit_seed=61000, n_fit=8192,
                    steps=2000, batch=64, restarts=0, n_val=256, eval_every=200, runs=runs)
    (out / "training.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path,
                        help=f"unmodified HyperSSM checkout at {REV}")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    train(args.upstream, args.out)
