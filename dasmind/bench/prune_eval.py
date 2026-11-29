"""Capability vs. speed of pruned Ternary-Bonsai models on the native M4 engine.

Each configuration is installed on engine profile 0, evaluated with the batched
harness (paired with the dense run of the same suite), and timed as single-stream
greedy decoding with the sparse kernels on.  Results are appended to a JSON file
after every configuration, so a sweep can be resumed.

Config strings
  dense
  depth:<shortgpt|gromov|attn|sublayer>:<n>[:nobias]
  greedy:<n>[:nobias]                     BlockPruner-style calibration-PPL search
  ffn:<up|gate|h|static>:<drop>[:plain|:nobias]
  vocab:<n>                               trimmed LM head (decode argmax only; scores use the full head)
  combo:<spec>+<spec>[+...]               e.g. combo:attn:8+up:0.5, combo:greedy:8+up:0.7+vocab:32768

  python3 bench/prune_eval.py --model bonsai-1.7b --suite quick --out prune_1p7b.json \\
      dense depth:shortgpt:4 ffn:up:0.7
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dasmind.engine import Engine  # noqa: E402
from dasmind.evals import harness as H  # noqa: E402
from dasmind.models import ensure  # noqa: E402
from dasmind.prune import calib as CB  # noqa: E402
from dasmind.prune.plan import apply_plan, needs_token_counts, plan_from_spec  # noqa: E402
from dasmind.prune.selfspec import decode_speed  # noqa: E402
from dasmind.tokenizer import Tokenizer, render_chat  # noqa: E402

SPEED_PROMPT = "Explain, step by step, why the sky looks blue during the day and red at sunset."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bonsai-1.7b")
    ap.add_argument("--suite", default="quick")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-seq", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=0, help="0 = auto")
    ap.add_argument("--speed-tokens", type=int, default=64)
    ap.add_argument("--no-speed", action="store_true")
    ap.add_argument("--no-eval", action="store_true", help="decode speed only")
    ap.add_argument("--greedy-from", help="reuse greedy depth searches stored in another result file")
    ap.add_argument("configs", nargs="+")
    a = ap.parse_args()

    gguf, tj = ensure(a.model)
    tok = Tokenizer(tj)
    E = Engine(gguf, n_threads=a.threads, n_seq=a.n_seq, ctx=a.ctx)
    E.sparse_exec(True)
    out_path = Path(a.out)
    db = json.loads(out_path.read_text()) if out_path.exists() else {}
    db.setdefault("meta", {}).update({"model": a.model, "suite": a.suite, "machine": platform.machine(),
                                      "threads": E.n_threads, "layers": E.n_layer, "dim": E.dim, "ffn": E.ffn,
                                      "vocab": E.n_vocab})
    db.setdefault("runs", {})
    db.setdefault("greedy", {})
    if a.greedy_from:
        src = json.loads(Path(a.greedy_from).read_text())
        if src.get("meta", {}).get("model") != a.model:
            sys.exit(f"--greedy-from {a.greedy_from} holds searches for {src.get('meta', {}).get('model')}, not {a.model}")
        db["greedy"].update(src.get("greedy", {}))

    def log(*x):
        print(*x, flush=True)

    def save():
        out_path.write_text(json.dumps(db, indent=1))

    t0 = time.perf_counter()
    cal = CB.calibrate(E, tok)
    if any(map(needs_token_counts, a.configs)):
        cal["token_counts"] = CB.token_counts(tok, E.n_vocab)
    log(f"calibration ready ({time.perf_counter() - t0:.0f}s, {int(cal['tokens'])} tokens)")
    prompt = tok.encode(render_chat([{"role": "user", "content": SPEED_PROMPT}]))

    ref = None
    import pickle
    run_dir = Path(os.environ.get("DASMIND_HOME", Path.home() / ".dasmind")) / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    # per-item dense predictions for paired deltas; keyed by the suite definition so a resized suite is re-run
    import hashlib
    suite_key = hashlib.sha1(repr(H.SUITES[a.suite]).encode()).hexdigest()[:8]
    ref_path = run_dir / f"{a.model}_{a.suite}_{suite_key}_dense.pkl"
    if ref_path.exists():
        ref = pickle.loads(ref_path.read_bytes())
    for spec in a.configs:
        if spec in db["runs"] and (spec != "dense" or ref is not None or a.no_eval):
            log(f"skip {spec} (done)")
            continue
        plan = plan_from_spec(spec, cal, E, tok, db["greedy"], log)
        info = apply_plan(E, plan, cal)
        log(f"== {spec}: skip_attn={plan.skip_attn} skip_ffn={plan.skip_ffn} ffn={plan.ffn_mode}:{plan.ffn_drop}")
        E.sparse_counts(reset=True)
        row = {"plan": json.loads(plan.to_json())}
        if not a.no_eval:
            t1 = time.perf_counter()
            res = H.evaluate(E, tok, a.suite, log=log)
            row["eval_seconds"] = time.perf_counter() - t1
            if spec == "dense":
                ref = res
                ref_path.write_bytes(pickle.dumps(res))
            row["eval"] = H.summary(res, ref if spec != "dense" else None)
        cnt = E.sparse_counts(reset=True)
        if not a.no_eval and plan.ffn_mode != "dense" and plan.ffn_drop > 0:
            seen = cnt[:, 1].astype(np.float64)
            dens = np.where(seen > 0, cnt[:, 0] / np.maximum(seen, 1), np.nan)
            row["observed_density"] = {"mean": float(np.nanmean(dens)), "per_layer": [
                None if np.isnan(v) else round(float(v), 4) for v in dens]}
            row["thresholds"] = info["thr"]
        if not a.no_speed:
            sp = decode_speed(E, prompt, a.speed_tokens, 0, reps=3)
            cnt = E.sparse_counts(reset=True)
            if plan.ffn_mode != "dense" and plan.ffn_drop > 0:
                seen = cnt[:, 1].astype(np.float64)
                sp["decode_density"] = float(cnt[:, 0].sum() / max(seen.sum(), 1))
            E.cfg_reset(0)
            base = decode_speed(E, prompt, a.speed_tokens, 0, reps=3)
            sp["dense_ms_per_token"] = base["ms_per_token"]
            sp["speedup"] = base["ms_per_token"] / sp["ms_per_token"]
            row["speed"] = sp
            log(f"  decode {sp['ms_per_token']:.2f} ms/tok vs dense {base['ms_per_token']:.2f} "
                f"(x{sp['speedup']:.2f})")
        if not a.no_eval:
            v = row["eval"].get("vs_ref", {})
            ppl = f"  ppl {res['ppl']['ppl']:.3f}  fidelity {v.get('top1_fidelity', 1.0):.3f}" if "ppl" in res else ""
            log(f"  score {res['score']:.4f}{ppl}")
        db["runs"][spec] = row
        save()
        E.cfg_reset(0)
    E.close()


if __name__ == "__main__":
    main()
