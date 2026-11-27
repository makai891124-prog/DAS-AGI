"""White-box decompiler: ``.btec`` circuits -> minimised Boolean rules (DNF/CNF) with data statistics.

* Every vector wire (a weight-shared logic kernel) is a Boolean function of input plane bits at
  relative offsets.  Its truth table is minimised with Quine-McCluskey into DNF and CNF.  For the
  2-bit DNA code (A=00, C=01, G=10, T=11; plane 0 = low bit) a product term becomes an IUPAC motif:
  plane0=1 -> Y (C/T), plane0=0 -> R (A/G), plane1=1 -> K (G/T), plane1=0 -> M (A/C), both -> a base.
* Every scalar wire (pool feature / logic gate) is a Boolean function of earlier scalar wires.  Output
  gates vote for their class (GroupSum), so "output gate fires -> class c" is a rule taken verbatim from
  the deployed circuit.  Thermometer inputs (bit f*16+k = x_f > t[f][k]) are rendered as intervals.
* Statistics: support, confidence P(class | rule), lift and a one-sided Fisher exact test.  Ranking uses
  the validation split only; the reported numbers are re-measured on the held-out test split.

High-confidence criteria (fixed before looking at test data): test support >= 1 %, lift >= 1.25 and
Fisher p < 1e-6.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from . import btecfmt as F

IUPAC = {frozenset("A"): "A", frozenset("C"): "C", frozenset("G"): "G", frozenset("T"): "T",
         frozenset("AG"): "R", frozenset("CT"): "Y", frozenset("GT"): "K", frozenset("AC"): "M",
         frozenset("CG"): "S", frozenset("AT"): "W", frozenset("ACGT"): "N"}
BASE_BITS = {"A": (0, 0), "C": (1, 0), "G": (0, 1), "T": (1, 1)}
MAX_LEAVES = 14
CRITERIA = {"min_support": 0.01, "min_lift": 1.25, "max_fisher_p": 1e-6}


# ---------------------------------------------------------------- Quine-McCluskey ----------
def quine_mccluskey(tt: np.ndarray) -> list[tuple[int, int]]:
    """Minimal-ish DNF of a truth table (index bit i = variable i) as (value, care_mask) terms.

    Prime implicants are exact; the cover takes essential primes, then greedy max-coverage.
    """
    tt = np.asarray(tt, bool)
    n = int(math.log2(len(tt)))
    ones = [int(i) for i in np.nonzero(tt)[0]]
    if not ones:
        return []
    full = (1 << n) - 1
    if len(ones) == len(tt):
        return [(0, 0)]
    current = {(m, full) for m in ones}
    primes = set()
    while current:
        merged, nxt = set(), set()
        by_mask: dict[int, list[tuple[int, int]]] = {}
        for v, care in current:
            by_mask.setdefault(care, []).append((v, care))
        for care, terms in by_mask.items():
            seen = {v for v, _ in terms}
            for v, _ in terms:
                for i in range(n):
                    bit = 1 << i
                    if care & bit and not v & bit and (v | bit) in seen:
                        nxt.add((v, care & ~bit))
                        merged.add((v, care))
                        merged.add((v | bit, care))
        primes |= current - merged
        current = {(v & c, c) for v, c in nxt}
    primes = sorted(primes, key=lambda t: (-bin(t[1] ^ full).count("1"), t))
    cover = {p: {m for m in ones if (m & p[1]) == p[0]} for p in primes}
    chosen, left = [], set(ones)
    for m in ones:  # essential primes
        owners = [p for p in primes if m in cover[p]]
        if len(owners) == 1 and owners[0] not in chosen:
            chosen.append(owners[0])
    for p in chosen:
        left -= cover[p]
    while left:
        best = max(primes, key=lambda p: (len(cover[p] & left), bin(p[1] ^ full).count("1")))
        chosen.append(best)
        left -= cover[best]
    return chosen


def eval_dnf(terms, n: int) -> np.ndarray:
    idx = np.arange(1 << n)
    out = np.zeros(1 << n, bool)
    for v, care in terms:
        out |= (idx & care) == v
    return out


def cnf(tt: np.ndarray) -> list[tuple[int, int]]:
    """CNF clauses as (value, care) of the *false* products: clause = OR of negated literals."""
    return quine_mccluskey(~np.asarray(tt, bool))


# ---------------------------------------------------------------- cones ----------------------
def _depends(lut: int, i: int) -> bool:
    for k in range(8):
        if not k >> i & 1 and (lut >> k & 1) != (lut >> (k | 1 << i) & 1):
            return True
    return False


def _lut_apply(lut: int, a, b, c):
    out = np.zeros_like(a, dtype=bool)
    for k in range(8):
        if lut >> k & 1:
            out |= (a if k & 1 else ~a) & (b if k & 2 else ~b) & (c if k & 4 else ~c)
    return out


def vector_cone(prog: F.Program, vid: int, offset: int = 0):
    """Leaves [(plane, offset)] and truth table of vector wire ``vid`` read at ``p + offset``."""
    leaves: dict[tuple[int, int], int] = {}

    def collect(v, off):
        if off >= F.POSITIONS:
            return
        if v < prog.planes:
            leaves.setdefault((v, off), len(leaves))
            return
        lut, a, sa, b, sb, c, sc = (int(x) for x in prog.vec[v - prog.planes])
        for i, (x, s) in enumerate(((a, sa), (b, sb), (c, sc))):
            if _depends(lut, i):
                collect(x, off + s)

    collect(vid, offset)
    if len(leaves) > MAX_LEAVES:
        return sorted(leaves), None
    order = sorted(leaves)
    pos = {k: i for i, k in enumerate(order)}
    n = len(order)
    idx = np.arange(1 << n)
    zero = np.zeros(1 << n, bool)
    memo = {}

    def value(v, off):
        if off >= F.POSITIONS:
            return zero
        if v < prog.planes:
            return (idx >> pos[(v, off)] & 1).astype(bool)
        key = (v, off)
        if key not in memo:
            lut, a, sa, b, sb, c, sc = (int(x) for x in prog.vec[v - prog.planes])
            ins = [value(x, off + s) if _depends(lut, i) else zero
                   for i, (x, s) in enumerate(((a, sa), (b, sb), (c, sc)))]
            memo[key] = _lut_apply(lut, *ins)
        return memo[key]

    return order, value(vid, offset)


def scalar_cone(prog: F.Program, wire: int):
    """Leaves (scalar input / pool wire ids) and truth table of scalar wire ``wire``."""
    base = prog.scalar_inputs + len(prog.pool)
    leaves: dict[int, int] = {}

    def collect(w):
        if w < base:
            leaves.setdefault(w, len(leaves))
            return
        lut, a, b, c = (int(x) for x in prog.scal[w - base])
        for i, x in enumerate((a, b, c)):
            if _depends(lut, i):
                collect(x)

    collect(wire)
    if len(leaves) > MAX_LEAVES:
        return sorted(leaves), None
    order = sorted(leaves)
    pos = {k: i for i, k in enumerate(order)}
    idx = np.arange(1 << len(order))
    zero = np.zeros(1 << len(order), bool)
    memo = {}

    def value(w):
        if w < base:
            return (idx >> pos[w] & 1).astype(bool)
        if w not in memo:
            lut, a, b, c = (int(x) for x in prog.scal[w - base])
            ins = [value(x) if _depends(lut, i) else zero for i, x in enumerate((a, b, c))]
            memo[w] = _lut_apply(lut, *ins)
        return memo[w]

    return order, value(wire)


# ---------------------------------------------------------------- rendering ------------------
def dna_motif(term, leaves) -> str:
    """One product term over (plane, offset) leaves -> IUPAC motif with its anchor offset."""
    v, care = term
    cons: dict[int, dict[int, int]] = {}
    for i, (plane, off) in enumerate(leaves):
        if care >> i & 1:
            cons.setdefault(off, {})[plane] = v >> i & 1
    if not cons:
        return "<always>"
    lo, hi = min(cons), max(cons)
    out = []
    for off in range(lo, hi + 1):
        c = cons.get(off, {})
        bases = frozenset(b for b, (p0, p1) in BASE_BITS.items()
                          if c.get(0, p0) == p0 and c.get(1, p1) == p1)
        out.append(IUPAC.get(bases, "?") if bases else "-")
    return f"+{lo}:{''.join(out)}"


def therm_literal(bit: int, positive: bool, meta) -> tuple[int, float, bool]:
    f, k = divmod(bit, meta["levels"])
    return f, float(meta["thresholds"][f][k]), positive


def therm_term(term, leaves, meta) -> str:
    v, care = term
    bounds: dict[int, list[float]] = {}
    for i, bit in enumerate(leaves):
        if care >> i & 1:
            f, t, pos = therm_literal(bit, bool(v >> i & 1), meta)
            lo, hi = bounds.setdefault(f, [-math.inf, math.inf])
            bounds[f] = [max(lo, t), hi] if pos else [lo, min(hi, t)]
    parts = []
    for f, (lo, hi) in sorted(bounds.items()):
        name = meta["features"][f]
        if lo >= hi:
            return "<empty>"
        if math.isinf(hi):
            parts.append(f"{name} > {lo:.4g}")
        elif math.isinf(lo):
            parts.append(f"{name} <= {hi:.4g}")
        else:
            parts.append(f"{lo:.4g} < {name} <= {hi:.4g}")
    return " AND ".join(parts) or "<always>"


def generic_term(term, names) -> str:
    v, care = term
    lits = [(n if v >> i & 1 else f"NOT {n}") for i, n in enumerate(names) if care >> i & 1]
    return " AND ".join(lits) or "<always>"


def generic_clause(term, names) -> str:  # clause from a false product
    v, care = term
    lits = [(f"NOT {n}" if v >> i & 1 else n) for i, n in enumerate(names) if care >> i & 1]
    return "(" + " OR ".join(lits) + ")"


# ---------------------------------------------------------------- statistics -----------------
def wires(prog: F.Program, cells: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """All scalar wire values (N, n_scalar) uint8 via the exact reference semantics."""
    cells = np.asarray(cells, np.uint8)
    vlut, slut = F.lut_bits(prog.vec[:, 0]), F.lut_bits(prog.scal[:, 0])
    levels = F.scal_levels(prog)
    groups = [np.nonzero(levels == L)[0] for L in np.unique(levels)]
    base = prog.scalar_inputs + len(prog.pool)
    out = np.zeros((len(cells), prog.n_scalar), np.uint8)
    for lo in range(0, len(cells), chunk):
        bits = np.unpackbits(cells[lo : lo + chunk], axis=1, bitorder="little")[:, : prog.input_bits]
        n = len(bits)
        vec = [bits[:, c : F.POSITIONS * prog.planes : prog.planes] for c in range(prog.planes)]
        for i, (lut, a, sa, b, sb, c, sc) in enumerate(prog.vec):
            idx = F._shift(vec[a], sa) | (F._shift(vec[b], sb) << 1) | (F._shift(vec[c], sc) << 2)
            vec.append(vlut[i][idx])
        w = out[lo : lo + n]
        w[:, : prog.scalar_inputs] = bits[:, : prog.scalar_inputs]
        for j, (v, start, length) in enumerate(prog.pool):
            w[:, prog.scalar_inputs + j] = vec[v][:, start : start + length].any(1)
        for g in groups:
            ops = prog.scal[g]
            idx = w[:, ops[:, 1]] | (w[:, ops[:, 2]] << 1) | (w[:, ops[:, 3]] << 2)
            w[:, base + g] = slut[g, idx]
    return out


@lru_cache(maxsize=4096)
def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def fisher_greater(a: int, b: int, c: int, d: int) -> float:
    """One-sided Fisher exact p for the 2x2 table [[a, b], [c, d]] (rule&class, rule&other, ...)."""
    try:
        from scipy.stats import fisher_exact
        return float(fisher_exact([[a, b], [c, d]], alternative="greater")[1])
    except ImportError:  # hypergeometric upper tail
        n1, n2, k = a + b, c + d, a + c
        total = _log_comb(n1 + n2, k)
        return float(min(1.0, sum(math.exp(_log_comb(n1, x) + _log_comb(n2, k - x) - total)
                                  for x in range(a, min(n1, k) + 1))))


def rule_stats(fires: np.ndarray, y: np.ndarray, cls: int) -> dict:
    fires, hit = np.asarray(fires, bool), np.asarray(y) == cls
    n, s = len(y), int(fires.sum())
    a, b = int((fires & hit).sum()), int((fires & ~hit).sum())
    c, d = int((~fires & hit).sum()), int((~fires & ~hit).sum())
    prior = float(hit.mean())
    conf = a / s if s else 0.0
    return {"support": s / n, "confidence": conf, "lift": conf / prior if prior else 0.0,
            "fisher_p": fisher_greater(a, b, c, d) if s else 1.0, "n": n, "fires": s, "hits": a}


def high_confidence(st: dict) -> bool:
    return (st["support"] >= CRITERIA["min_support"] and st["lift"] >= CRITERIA["min_lift"]
            and st["fisher_p"] < CRITERIA["max_fisher_p"])


# ---------------------------------------------------------------- driver ---------------------
def _class_names(meta, k):
    return list(meta.get("classes", [str(i) for i in range(k)]))


def describe_features(prog: F.Program, meta: dict, schema: str):
    """Names + readable definitions of every leaf the scalar rules can mention."""
    names, defs = {}, {}
    for i in range(prog.scalar_inputs):
        if schema.startswith("jet"):
            f, t, _ = therm_literal(i, True, meta)
            names[i] = f"[{meta['features'][f]} > {t:.4g}]"
        else:
            names[i] = f"bit{i}"
    kernels = {}
    for j, (v, start, length) in enumerate(prog.pool):
        w = prog.scalar_inputs + j
        names[w] = f"K{int(v)}@[{int(start)},{int(start + length)})"  # kernel fires at any anchor in window
        if int(v) not in kernels:
            leaves, tt = vector_cone(prog, int(v))
            if tt is None:
                kernels[int(v)] = {"leaves": len(leaves), "dnf": None}
            else:
                terms = quine_mccluskey(tt)
                assert np.array_equal(eval_dnf(terms, len(leaves)), tt)
                motifs = [dna_motif(t, leaves) for t in terms] if schema.startswith("dna") else None
                leaf_names = [f"p{p}[+{o}]" for p, o in leaves]
                kernels[int(v)] = {
                    "leaves": len(leaves), "true_fraction": float(tt.mean()),
                    "dnf": " OR ".join("(" + generic_term(t, leaf_names) + ")" for t in terms) or "FALSE",
                    "cnf": " AND ".join(generic_clause(t, leaf_names) for t in cnf(tt)) or "TRUE",
                    "motifs": motifs}
        defs[w] = {"kernel": int(v), "window": [int(start), int(start + length)]}
    return names, defs, kernels


def decompile(prog: F.Program, *, meta: dict, schema: str, val=None, test=None, top_k: int = 10) -> dict:
    names, defs, kernels = describe_features(prog, meta, schema)
    classes = _class_names(meta, prog.classes)
    n_out = prog.classes * prog.group
    first_out = prog.n_scalar - n_out
    wv = wires(prog, val[0]) if val is not None else None
    wt = wires(prog, test[0]) if test is not None else None
    candidates = []
    # (1) model output gates: "gate fires -> +1 vote for class c" (verbatim deployed sub-circuits)
    for o in range(n_out):
        w, cls = first_out + o, o // prog.group
        leaves, tt = scalar_cone(prog, w)
        if tt is None or tt.all() or not tt.any():
            continue
        candidates.append(("output_gate", w, cls, leaves, tt))
    # (2) pooled kernel features: "motif / threshold feature present -> class c"
    for w in range(prog.scalar_inputs, prog.scalar_inputs + len(prog.pool)):
        for cls in range(prog.classes):
            candidates.append(("pool_feature", w, cls, [w], np.array([False, True])))
    scored = []
    for kind, w, cls, leaves, tt in candidates:
        rec = {"kind": kind, "wire": int(w), "class": classes[cls], "class_id": int(cls),
               "leaves": [names.get(x, f"w{x}") for x in leaves]}
        if wv is not None:
            rec["val"] = rule_stats(wv[:, w], val[1], cls)
        scored.append((rec, leaves, tt))
    key = (lambda r: (high_confidence(r[0]["val"]), r[0]["val"]["lift"] * min(1.0, r[0]["val"]["support"] / 0.05))
           if wv is not None else (lambda r: 0))
    scored.sort(key=key, reverse=True)
    rules, seen = [], set()
    for rec, leaves, tt in scored:
        sig = (rec["kind"], tuple(rec["leaves"]), tt.tobytes(), rec["class_id"])
        if sig in seen:
            continue
        seen.add(sig)
        terms = quine_mccluskey(tt)
        assert np.array_equal(eval_dnf(terms, len(leaves)), tt)
        rec["dnf"] = " OR ".join("(" + generic_term(t, rec["leaves"]) + ")" for t in terms)
        rec["cnf"] = " AND ".join(generic_clause(t, rec["leaves"]) for t in cnf(tt)) or "TRUE"
        # The readable form drops terms that cannot fire on encoded inputs (contradictory thermometer
        # intervals, or a negated constant-true kernel); "dnf"/"cnf" keep the exact minimised logic.
        if schema.startswith("jet"):
            live = [s for s in (therm_term(t, leaves, meta) for t in terms) if s != "<empty>"]
            rec["readable"] = " OR ".join(f"({s})" for s in live) or "FALSE"
        elif schema.startswith("dna"):
            parts = []
            for t in terms:
                lits, dead = [], False
                for i, x in enumerate(leaves):
                    if t[1] >> i & 1 and x in defs:
                        d = defs[x]
                        k = kernels[d["kernel"]]
                        if k.get("motifs") == ["<always>"]:
                            dead = dead or not t[0] >> i & 1
                            continue
                        mot = "|".join(k["motifs"]) if k.get("motifs") else f"K{d['kernel']}"
                        lits.append(("" if t[0] >> i & 1 else "NOT ") +
                                    f"motif{{{mot}}} in bases [{d['window'][0]},{d['window'][1]})")
                if not dead:
                    parts.append(tuple(lits))
            sets = [frozenset(p) for p in parts]  # absorption: drop duplicates and terms implied by another
            keep = [p for i, p in enumerate(parts)
                    if not any(s < sets[i] or (s == sets[i] and j < i) for j, s in enumerate(sets))]
            rec["readable"] = " OR ".join("(" + (" AND ".join(p) or "<always>") + ")" for p in keep) or "FALSE"
        if wt is not None:
            rec["test"] = rule_stats(wt[:, rec["wire"]], test[1], rec["class_id"])
            rec["high_confidence"] = high_confidence(rec["test"])
        rules.append(rec)
        if len(rules) >= top_k:
            break
    used = sorted({defs[x]["kernel"] for r in rules for x in _leaf_ids(r, names) if x in defs})
    return {"schema": schema, "classes": classes, "criteria": CRITERIA, "ranking_split": "val",
            "reported_split": "test", "rules": rules,
            "n_high_confidence": sum(bool(r.get("high_confidence")) for r in rules),
            "kernels": {f"K{k}": kernels[k] for k in used}}


def _leaf_ids(rule, names):
    inv = {v: k for k, v in names.items()}
    return [inv[n] for n in rule["leaves"] if n in inv]


def netlist_text(prog: F.Program, limit: int | None = None) -> str:
    """Readable listing of the raw frames (vector, pool, scalar)."""
    lines = [f"# {prog.schema} planes={prog.planes} scalar_inputs={prog.scalar_inputs} classes={prog.classes} "
             f"group={prog.group}"]
    for i, (lut, a, sa, b, sb, c, sc) in enumerate(prog.vec):
        lines.append(f"V{prog.planes + i} = LUT{int(lut):02X}(V{a}>>{sa}, V{b}>>{sb}, V{c}>>{sc})")
    for j, (v, s, n) in enumerate(prog.pool):
        lines.append(f"S{prog.scalar_inputs + j} = OR(V{v}[{s}:{s + n}])")
    base = prog.scalar_inputs + len(prog.pool)
    for i, (lut, a, b, c) in enumerate(prog.scal):
        lines.append(f"S{base + i} = LUT{int(lut):02X}(S{a}, S{b}, S{c})")
    return "\n".join(lines[: limit + 1] if limit else lines)
