"""离线 Q8 群词实验：Clifford 矩阵递推 vs. 方向群 XOR 的最佳读出。"""

from collections import Counter, defaultdict
from itertools import product
import json
import platform

import numpy as np

from .clifford import CliffordAlgebra
from .core import DirectionalGroup


# 整数 ±(1,2,3,4) 标记 ±(1,i,j,k)。真值表只用 Hamilton 规则，不用 Clifford 矩阵。
_LEFT = ((2, -1, 4, -3), (3, -4, -1, 2))


def evaluate_length(length: int) -> dict[str, int]:
    """穷举 {i,j}^length；每读一个符号都从左侧相乘。"""
    if length < 0:
        raise ValueError("length must be nonnegative")
    cl = CliffordAlgebra(3)
    group = DirectionalGroup(2)
    q = cl.quaternion_basis()
    assert q is not None
    identity = np.eye(cl.matrix_dim, dtype=complex)
    transitions = (q["i"], q["j"])
    axes = (group.generator(0), group.generator(1))
    labels = {idx: mat for idx, mat in enumerate((identity, *transitions, q["k"]), 1)}
    labels.update({-idx: -mat for idx, mat in list(labels.items())})
    if any(np.array_equal(a, b) for x, a in labels.items() for y, b in labels.items() if x < y):
        raise ValueError("Q8 readout requires eight distinct matrices")

    hist: dict[int, Counter[int]] = defaultdict(Counter)
    correct = quotient_correct = 0
    for word in product(range(2), repeat=length):
        expected, xor, state = 1, group.identity, identity
        for symbol in word:
            sign = 1 if expected > 0 else -1
            expected = sign * _LEFT[symbol][abs(expected) - 1]
            state = transitions[symbol] @ state
            xor = group.compose(axes[symbol], xor)
        correct += int(np.array_equal(state, labels[expected]))
        quotient_correct += int(xor == abs(expected) - 1)
        hist[xor][expected] += 1

    return {"length": length, "words": 2**length, "clifford_correct": correct,
            "xor_best_correct": sum(max(counts.values()) for counts in hist.values()),
            "xor_quotient_correct": quotient_correct}


if __name__ == "__main__":
    print(json.dumps({"task": "Q8 left product; uniform exhaustive words; no training",
                      "python": platform.python_version(), "numpy": np.__version__,
                      "rows": [evaluate_length(n) for n in (0, 1, 2, 4, 8, 12)]},
                     indent=2))
