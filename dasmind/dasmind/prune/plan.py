"""Pruning plans: what to remove, chosen from calibration statistics, and how to install it.

Depth (layer / sublayer removal)
    ``shortgpt``   whole layers with the lowest Block Influence, i.e. the smallest
                   angular distance between a layer's input and output (ShortGPT).
    ``gromov``     the block of n consecutive layers whose input and output states are
                   closest in angular distance (Gromov et al., "unreasonable ineffectiveness").
    ``attn``       attention sublayers only, lowest BI first ("What matters in
                   transformers? Not all attention is needed").
    ``sublayer``   attention or FFN sublayers, lowest BI first (BlockPruner granularity).
    ``greedy``     BlockPruner-style iterative removal of the sublayer that hurts the
                   calibration perplexity least (shortlist by BI).
  Removed sublayers can be replaced by their calibration-mean output (``bias``).

Width (FFN intermediate neurons)
    ``up`` / ``gate`` / ``h``  dynamic activation sparsity: neuron j is skipped for a
                   token when |u_j|, |silu g_j| or |h_j| (times an optional
                   contribution factor, WINA-style) is below a per-layer threshold
                   calibrated to drop the requested fraction (TEAL/CATS-style).
    ``static``     structured width pruning: keep the neurons with the largest
                   Var(h_j) * ||W_down[:, j]||^2 (FLAP fluctuation metric) and add the
                   removed neurons' mean contribution as a bias.

Vocabulary
    ``vocab``      LM head restricted to a token subset (FR-Spec-style), meant for drafts.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np

from .calib import KIND_G, KIND_H, KIND_U, calib_windows, hist_threshold

DEPTH_METHODS = ("shortgpt", "gromov", "attn", "sublayer", "greedy")


@dataclass
class Plan:
    name: str = "dense"
    skip_attn: list[int] = field(default_factory=list)
    skip_ffn: list[int] = field(default_factory=list)
    bias: bool = True            # mean-output compensation of removed sublayers
    ffn_mode: str = "dense"      # dense | up | gate | h | static
    ffn_drop: float = 0.0        # fraction of intermediate neurons removed per layer
    weighted: bool = True        # contribution-aware routing factors
    ffn_layers: list[int] | None = None  # layers that get the FFN mode (None: all)
    vocab: int = 0               # trimmed LM head size (0: full vocabulary)
    vocab_method: str = "rank"

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_dict(d: dict) -> "Plan":
        return Plan(**d)

    @property
    def removed_sublayers(self) -> int:
        return len(self.skip_attn) + len(self.skip_ffn)


# ---------------------------------------------------------------- depth selection
def layer_distance(calib: dict) -> np.ndarray:
    """[L] mean angular distance between the input and the output of each layer."""
    A = calib["angular"]
    return np.array([A[l, l + 1] for l in range(A.shape[0] - 1)])


def sublayer_bi(calib: dict) -> np.ndarray:
    """[L, 2] Block Influence 1 - E cos(x_in, x_out) of attention / FFN sublayers."""
    return 1.0 - calib["cos_sub"]


def select_depth(calib: dict, n: int, method: str, keep_last: bool = True) -> tuple[list[int], list[int]]:
    """(skip_attn, skip_ffn) for removing ``n`` layers (or ``n`` sublayers for attn/sublayer)."""
    L = calib["cos_sub"].shape[0]
    allowed = list(range(L - 1)) if keep_last else list(range(L))
    if n <= 0:
        return [], []
    if method == "shortgpt":
        d = layer_distance(calib)
        ls = sorted(sorted(allowed, key=lambda l: d[l])[:n])
        return ls, list(ls)
    if method == "gromov":
        A = calib["angular"]
        last = (L - 1 if keep_last else L) - n
        start = int(np.argmin([A[l, l + n] for l in range(last + 1)]))
        ls = list(range(start, start + n))
        return ls, list(ls)
    bi = sublayer_bi(calib)
    if method == "attn":
        return sorted(sorted(allowed, key=lambda l: bi[l, 0])[:n]), []
    if method == "sublayer":
        cand = sorted(((bi[l, k], l, k) for l in allowed for k in (0, 1)))[:n]
        return sorted(l for _, l, k in cand if k == 0), sorted(l for _, l, k in cand if k == 1)
    raise ValueError(f"unknown depth method {method}")


def greedy_depth(E, calib: dict, windows: list[list[int]], n: int, shortlist: int = 10, bias: bool = True,
                 keep_last: bool = True, log=None) -> tuple[list[int], list[int], list[float]]:
    """BlockPruner-style: repeatedly remove the sublayer whose removal gives the lowest calibration NLL."""
    L = E.n_layer
    allowed = list(range(L - 1)) if keep_last else list(range(L))
    bi = sublayer_bi(calib)
    sa, sf, trace = [], [], []
    for step in range(n):
        cand = sorted((bi[l, k], l, k) for l in allowed for k in (0, 1)
                      if not ((k == 0 and l in sa) or (k == 1 and l in sf)))[:shortlist]
        best = None
        for _, l, k in cand:
            p = Plan(skip_attn=sa + [l] if k == 0 else sa, skip_ffn=sf + [l] if k == 1 else sf, bias=bias)
            apply_plan(E, p, calib)
            nll = window_nll(E, windows)
            if best is None or nll < best[0]:
                best = (nll, l, k)
        nll, l, k = best
        (sa if k == 0 else sf).append(l)
        trace.append(nll)
        if log:
            log(f"  greedy step {step + 1}: drop {'attn' if k == 0 else 'ffn'} {l}  calib nll {nll:.4f}")
    E.cfg_reset(0)
    return sorted(sa), sorted(sf), trace


def window_nll(E, windows: list[list[int]], per_call: int = 2) -> float:
    tot, cnt = 0.0, 0
    for w0 in range(0, len(windows), per_call):
        seq, tk, pos, rows, tgt = [], [], [], [], []
        for s, w in enumerate(windows[w0:w0 + per_call]):
            b = len(tk)
            seq += [s] * len(w)
            tk += w
            pos += range(len(w))
            rows += range(b, b + len(w) - 1)
            tgt += w[1:]
        lp, _ = E.score(seq, tk, pos, rows, tgt)
        tot -= float(lp.astype(np.float64).sum())
        cnt += len(lp)
    return tot / max(cnt, 1)


# ---------------------------------------------------------------- width
def static_keep(calib: dict, l: int, drop: float) -> np.ndarray:
    """Sorted kept neuron ids of layer l by the FLAP fluctuation metric Var(h) * ||W_down col||^2."""
    N = calib["neuron"][l]
    var = np.maximum(N[4] - N[3] ** 2, 0.0)
    score = var * calib["colnorm"][l].astype(np.float64) ** 2
    F = len(score)
    k = max(1, int(round(F * (1.0 - drop))))
    return np.sort(np.argsort(-score, kind="stable")[:k]).astype(np.int32)


def vocab_subset(n_vocab: int, n: int, method: str = "rank", counts: np.ndarray | None = None) -> np.ndarray:
    """Token ids for a trimmed head: the n lowest BPE ids (``rank``: merge rank ~ corpus frequency), the
    n most frequent ids in ``counts`` (``freq``), or half of each (``mix``); control tokens are always kept."""
    special = list(range(151643, n_vocab))  # Qwen3 control tokens (<|endoftext|>, <|im_end|>, <think>, ...)
    if method == "rank":
        base = list(range(min(n, 151643)))
    elif method in ("freq", "mix"):
        if counts is None:
            raise ValueError(f"{method} needs token counts")
        order = np.argsort(-counts[:151643], kind="stable")
        if method == "freq":
            base = order[:n].tolist()
        else:  # half most frequent in the corpus, filled up with the lowest BPE ranks
            base, seen = order[:n // 2].tolist(), set(order[:n // 2].tolist())
            base += [i for i in range(151643) if i not in seen][:n - len(base)]
    else:
        raise ValueError(method)
    return np.array(sorted(set(base) | set(special)), dtype=np.int32)


# ---------------------------------------------------------------- install
_KIND = {"up": (KIND_U, "fac_u"), "gate": (KIND_G, "fac_g"), "h": (KIND_H, "fac_h")}


def apply_plan(E, plan: Plan, calib: dict, profile: int = 0, vocab_ids=None) -> dict:
    """Install ``plan`` on an engine profile; returns per-layer details (thresholds, kept counts)."""
    E.cfg_reset(profile)
    L = E.n_layer
    info = {"thr": [None] * L, "static_kept": [None] * L}
    for l in range(L):
        a, f = l in plan.skip_attn, l in plan.skip_ffn
        if a or f:
            E.cfg_skip(l, attn=a, ffn=f, profile=profile)
        if plan.bias and a:
            E.cfg_bias(l, 0, calib["mean_sub"][l, 0], profile=profile)
        if plan.bias and f:
            E.cfg_bias(l, 1, calib["mean_sub"][l, 1], profile=profile)
    if plan.ffn_mode != "dense" and plan.ffn_drop > 0:
        layers = plan.ffn_layers if plan.ffn_layers is not None else range(L)
        for l in layers:
            if l in plan.skip_ffn:
                continue
            if plan.ffn_mode == "static":
                keep = static_keep(calib, l, plan.ffn_drop)
                E.cfg_ffn(l, "static", idx=keep, profile=profile)
                info["static_kept"][l] = int(len(keep))
                if plan.bias:
                    m = calib["neuron"][l, 3].astype(np.float32).copy()  # E[h_j]
                    m[keep] = 0.0
                    E.cfg_bias(l, 1, E.matvec(l, 3, m), profile=profile)
                continue
            kind, fkey = _KIND[plan.ffn_mode]
            hist = (calib["hist_w"] if plan.weighted else calib["hist"])[l, kind]
            thr = hist_threshold(hist, plan.ffn_drop)
            E.cfg_ffn(l, plan.ffn_mode, thr=thr, fac=calib[fkey][l] if plan.weighted else None, profile=profile)
            info["thr"][l] = thr
    if plan.vocab:
        if vocab_ids is None:
            counts = calib.get("token_counts")
            if plan.vocab_method != "rank" and counts is None:
                raise ValueError(f"vocab_method {plan.vocab_method!r} needs calib['token_counts'] or vocab_ids")
            vocab_ids = vocab_subset(E.n_vocab, plan.vocab, plan.vocab_method, counts)
        E.set_subhead(vocab_ids)
        info["vocab"] = int(len(vocab_ids))
        E.cfg_subhead(True, profile=profile)
    return info


# ---------------------------------------------------------------- config strings
def needs_token_counts(spec: str) -> bool:
    """True if ``spec`` has a frequency-based vocabulary subset (``calib["token_counts"]`` must be set)."""
    parts = [p.split(":") for p in spec.removeprefix("combo:").split("+")]
    return any(p[0] == "vocab" and len(p) > 2 and p[2] != "rank" for p in parts)


def plan_from_spec(spec: str, calib: dict, E=None, tok=None, greedy_cache: dict | None = None, log=None) -> Plan:
    """Build a Plan from a config string (see bench/prune_eval.py):

    dense | depth:<shortgpt|gromov|attn|sublayer>:<n>[:nobias] | greedy:<n>[:nobias]
    | ffn:<up|gate|h|static>:<drop>[:plain|:nobias] | vocab:<n>[:rank|freq|mix] | combo:<part>+<part>[+...]

    ``greedy`` needs the engine and tokenizer (it runs the search; results are memoised in ``greedy_cache``)."""
    if spec == "dense":
        return Plan("dense")
    if spec.startswith("combo:"):
        out = Plan(spec)
        for part in spec[6:].split("+"):
            head = part.split(":")[0]
            if head not in ("depth", "greedy", "ffn", "vocab"):
                part = ("depth:" if head in ("shortgpt", "gromov", "attn", "sublayer") else "ffn:") + part
            p = plan_from_spec(part, calib, E, tok, greedy_cache, log)
            if p.skip_attn or p.skip_ffn:
                out.skip_attn, out.skip_ffn, out.bias = p.skip_attn, p.skip_ffn, p.bias
            if p.ffn_mode != "dense":
                out.ffn_mode, out.ffn_drop, out.weighted = p.ffn_mode, p.ffn_drop, p.weighted
            if p.vocab:
                out.vocab, out.vocab_method = p.vocab, p.vocab_method
        return out
    parts = spec.split(":")
    kind = parts[0]
    if kind == "depth":
        sa, sf = select_depth(calib, int(parts[2]), parts[1])
        return Plan(spec, sa, sf, bias="nobias" not in parts[3:])
    if kind == "greedy":
        n, bias = int(parts[1]), "nobias" not in parts[2:]
        cache = greedy_cache if greedy_cache is not None else {}
        key = f"{n}:{bias}"
        if key not in cache:
            if E is None or tok is None:
                raise ValueError("greedy depth search needs the engine and tokenizer")
            wins = [w[:256] for w in calib_windows(tok, 8, 512)[::2]]
            sa, sf, trace = greedy_depth(E, calib, wins, n, bias=bias, log=log)
            cache[key] = {"skip_attn": sa, "skip_ffn": sf, "trace": trace}
        g = cache[key]
        return Plan(spec, list(g["skip_attn"]), list(g["skip_ffn"]), bias=bias)
    if kind == "ffn":
        return Plan(spec, ffn_mode=parts[1], ffn_drop=float(parts[2]), weighted="plain" not in parts[3:],
                    bias="nobias" not in parts[3:])
    if kind == "vocab":
        return Plan(spec, vocab=int(parts[1]), vocab_method=parts[2] if len(parts) > 2 else "rank")
    raise ValueError(f"bad plan spec {spec!r}")
