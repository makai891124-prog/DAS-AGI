"""Replay the locked HyperSSM bundle using only NumPy and the local DAS algebra."""

import argparse
import json
from pathlib import Path

import numpy as np

from das_agi.core import DirectionalGroup
from das_agi.rotation_memory import RotorClassifier


def xor_states(x: np.ndarray) -> np.ndarray:
    g = DirectionalGroup(2)
    a = ((x == 1).sum(1) % 2) * g.generator(0)
    b = ((x == 2).sum(1) % 2) * g.generator(1)
    return np.array([g.compose(int(i), int(j)) for i, j in zip(a, b)])


def evaluate(bundle: Path) -> dict:
    output = {}
    meta = json.loads((bundle / "training.json").read_text())
    for task in ("parity", "A5_2"):
        with np.load(bundle / f"{task}_data.npz", allow_pickle=False) as ar:
            train_z, train_y = xor_states(ar["fit_x"]), ar["fit_y"]
            lookup = np.array([np.bincount(train_y[train_z == k]).argmax() for k in range(4)])
            task_out = {}
            for split in meta["splits"]:
                x, y = ar[f"{split}_x"], ar[f"{split}_y"]
                z = xor_states(x)
                row = dict(n=len(y), xor_correct=int((lookup[z] == y).sum()),
                           xor_sample_ceiling=sum(int(np.bincount(y[z == k]).max())
                                                  for k in np.unique(z)), runs=[])
                if task == "A5_2":
                    for run in meta["runs"]:
                        seed = run["seed"]
                        model = RotorClassifier.load(bundle / f"model_s{seed}.npz")
                        logits = model.logits(x)
                        pred = logits.argmax(axis=1)
                        reverse = model.logits(x[:, ::-1]).argmax(axis=1)
                        with np.load(bundle / f"reference_s{seed}.npz", allow_pickle=False) as ref:
                            original = ref[split]
                        row["runs"].append(dict(seed=seed, correct=int((pred == y).sum()),
                                                reversed_correct=int((reverse == y).sum()),
                                                upstream_agree=int((original.argmax(1) == pred).sum()),
                                                max_logit_error=float(abs(original - logits).max())))
                task_out[split] = row
        output[task] = task_out
    rows = []
    differences = []
    with np.load(bundle / "A5_confirm.npz", allow_pickle=False) as ar:
        x, y = ar["x"], ar["y"]
        for run in meta["runs"]:
            seed = run["seed"]
            model = RotorClassifier.load(bundle / f"model_s{seed}.npz")
            methods = {"raw": model, "angles_only": model.calibrate_a5_pair(joint=False),
                       "joint": model.calibrate_a5_pair()}
            hits = {name: m.logits(x).argmax(axis=1) == y for name, m in methods.items()}
            differences.append(hits["angles_only"].astype(float) - hits["raw"])
            rows.append(dict(seed=seed, n=len(y), correct={k: int(v.sum()) for k, v in hits.items()},
                             fixed=int((~hits["raw"] & hits["joint"]).sum()),
                             regressed=int((hits["raw"] & ~hits["joint"]).sum())))
    output["A5_confirm"] = rows
    # Resample words, retaining all three predictions per word (seeds share the test set).
    paired = np.mean(differences, axis=0)
    ix = np.random.default_rng(72001).integers(len(paired), size=(2000, len(paired)))
    output["angle_gain_pp"] = dict(mean=100*float(paired.mean()),
                                   conditional_ci95=(100*np.quantile(paired[ix].mean(1),
                                                                    [.025, .975])).tolist())
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    print(json.dumps(evaluate(parser.parse_args().bundle), indent=2))
