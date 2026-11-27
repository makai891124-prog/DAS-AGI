"""Group word problems (A5 / S5) following the protocol of upstream HyperSSM (787fe10, MIT).

Independent re-implementation: same permutation ordering, standard generators and random extra
generators (``np.random.default_rng(seed + n).choice(rest, n - 2, replace=False)``), so the
generated datasets coincide with the paper's open-source task generator.  Token 0 is padding,
tokens 1..n are generators, and the state update is ``cur = g_t o cur`` (left action).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

_STD = {"A5": [(1, 2, 0, 3, 4), (1, 2, 3, 4, 0)], "S5": [(1, 0, 2, 3, 4), (1, 2, 3, 4, 0)]}


def _inversions(p) -> int:
    return sum(p[i] > p[j] for i in range(5) for j in range(i + 1, 5))


@dataclass
class WordProblem:
    group: str
    n_generators: int
    elems: list
    mul: np.ndarray
    gens: np.ndarray
    identity: int

    @property
    def vocab(self) -> int:
        return len(self.gens) + 1

    @property
    def n_classes(self) -> int:
        return len(self.elems)

    def sample(self, batch: int, lmin: int, lmax: int, rng: np.random.Generator):
        lengths = rng.integers(lmin, lmax + 1, batch)
        tok = rng.integers(1, len(self.gens) + 1, (batch, lmax))
        tok[np.arange(lmax)[None] >= lengths[:, None]] = 0
        cur = np.full(batch, self.identity)
        for t in range(lmax):
            g = self.gens[np.maximum(tok[:, t] - 1, 0)]
            cur = np.where(t < lengths, self.mul[g, cur], cur)
        return tok, cur, lengths

    def sign_of(self, idx: int) -> int:
        return 1 if _inversions(self.elems[idx]) % 2 == 0 else -1


def word_problem(group: str = "A5", n_generators: int = 2, seed: int = 12345) -> WordProblem:
    elems = [p for p in itertools.permutations(range(5)) if group == "S5" or _inversions(p) % 2 == 0]
    index = {p: i for i, p in enumerate(elems)}
    mul = np.array([[index[tuple(g[h[i]] for i in range(5))] for h in elems] for g in elems])
    e = index[tuple(range(5))]
    gens = [index[p] for p in _STD[group]]
    rest = [i for i in range(len(elems)) if i not in gens and i != e]
    extra = np.random.default_rng(seed + n_generators).choice(rest, n_generators - 2, replace=False)
    gens += [int(x) for x in extra]
    return WordProblem(group, n_generators, elems, mul, np.array(gens), e)


def parse_task(name: str) -> WordProblem:
    group, n = name.split("_")
    return word_problem(group, int(n))
