"""
DAS 谱理论: 从「构造容器」到「可学习机制」的跨越
==================================================

核心定理 (谱完备性 Spectral Completeness):
  方向群 G = (Z2)^n 的特征族 { χ_g(x) = (-1)^{g·x} : g ∈ G } 构成实值函数
  空间 R^G 的正交完备基; 任意函数 f: G → R 可唯一表示为这些特征 (即 DAS
  概念) 的线性组合。DAS 三公理恰好递归构造这组基:
    - 公理 I  (对偶生成):   产生 χ_0 与第一生成元的特征 χ_{e1}
    - 公理 II (正交扩展):   每扩展一维, 增加一个新生成元的独立特征
    - 公理 III (度规不变性): 特征变换保持距离 (Plancherel 正交性)

推论 (可学习性): 若目标函数在特征基下谱稀疏 (只依赖少数低阶交互),
  正交匹配追踪 (OMP) 用约 k·n 个样本即可精确恢复并推广到全部输入。
  这就是「公理构造在什么条件下产生能力」的可证伪答案:
  当且仅当目标函数在 DAS 特征基下低阶/稀疏, 构造才产生可测优势。

本模块是交换方向群的 Walsh–Fourier 分析。字符的逐点乘法交换；
  clifford.py 的反交换生成元使用另一种乘法。

诚实边界: 谱密集函数上 DAS 不提供样本优势; 理论同时给出能力边界,
  并由对抗实验验证 (run_spectral_experiments.py)。
"""

import json
import math
import itertools
import hashlib
from typing import Dict, List, Optional, Tuple

import numpy as np

NL = chr(10)


# ══════════════════════════════════════════════════════════════════════════════
# 1. 群与特征基
# ══════════════════════════════════════════════════════════════════════════════

def int_to_bits(v: int, n: int) -> np.ndarray:
    return np.array([(v >> i) & 1 for i in range(n)], dtype=float)


def bits_to_int(bits) -> int:
    v = 0
    for i, b in enumerate(bits):
        if int(b):
            v |= 1 << i
    return v


def popcount(v: int) -> int:
    return v.bit_count()


def hadamard(n: int) -> np.ndarray:
    """Sylvester 序 Walsh-Hadamard 矩阵: H[k, g] = (-1)^{popcount(k & g)}"""
    H = np.array([[1.0]])
    for _ in range(n):
        H = np.block([[H, H], [H, -H]])
    return H


def character(g: int, x_int: int) -> float:
    """特征 χ_g(x) = (-1)^{g·x}"""
    return 1.0 if ((g & x_int).bit_count() % 2) == 0 else -1.0


def basis_indices_degree(n: int, max_degree: Optional[int]) -> List[int]:
    if max_degree is None:
        return list(range(1 << n))
    return [g for g in range(1 << n) if popcount(g) <= max_degree]


# ══════════════════════════════════════════════════════════════════════════════
# 2. 谱变换 (定理: 完备性)
# ══════════════════════════════════════════════════════════════════════════════

def full_spectrum(y: np.ndarray) -> np.ndarray:
    """f 的全部 2^n 个特征系数: c_g = (1/2^n) Σ_x f(x) χ_g(x)"""
    n = int(round(math.log2(len(y))))
    return hadamard(n) @ y / (2 ** n)


def reconstruct(coef: np.ndarray) -> np.ndarray:
    n = int(round(math.log2(len(coef))))
    return hadamard(n) @ coef


# ══════════════════════════════════════════════════════════════════════════════
# 3. 稀疏谱学习器 (正交匹配追踪 OMP)
# ══════════════════════════════════════════════════════════════════════════════

class SpectralLearner:
    """DAS 特征基上的稀疏学习器

    在受限特征集 { χ_g : popcount(g) ≤ max_degree } 上做正交匹配追踪,
    从 m 个样本中恢复 k 稀疏的谱, 并对全部输入做推广预测。
    """

    def __init__(self, max_degree: int = 3, max_terms: int = 8):
        self.max_degree = max_degree
        self.max_terms = max_terms
        self.n = 0
        self.bias = 0.0
        self.weights: Dict[int, float] = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SpectralLearner":
        X = np.asarray(X, dtype=int)
        y = np.asarray(y, dtype=float)
        self.n = int(X.shape[1])
        self.bias = float(np.mean(y))
        indices = basis_indices_degree(self.n, self.max_degree)
        selected: List[int] = []
        residual = y - self.bias
        for _ in range(min(self.max_terms, len(indices))):
            best_g, best_corr = None, -1.0
            for g in indices:
                if g in selected:
                    continue
                col = np.array([character(g, bits_to_int(row)) for row in X])
                corr = abs(float(np.dot(col, residual))) / max(1.0, float(np.linalg.norm(col)))
                if corr > best_corr:
                    best_g, best_corr = g, corr
            if best_g is None:
                break
            selected.append(best_g)
            A = np.array([[character(g, bits_to_int(row)) for g in selected] for row in X])
            coef, *_ = np.linalg.lstsq(A, y - self.bias, rcond=None)
            residual = y - self.bias - A @ coef
            if float(np.linalg.norm(residual)) < 1e-9:
                break
        if selected:
            A = np.array([[character(g, bits_to_int(row)) for g in selected] for row in X])
            coef, *_ = np.linalg.lstsq(A, y - self.bias, rcond=None)
            self.weights = {g: float(c) for g, c in zip(selected, coef)}
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=int)
        out = np.full(X.shape[0], self.bias)
        for g, w in self.weights.items():
            for i, row in enumerate(X):
                out[i] += w * character(g, bits_to_int(row))
        return out

    def spectrum(self) -> List[Tuple[int, float]]:
        return sorted(self.weights.items(), key=lambda kv: abs(kv[1]), reverse=True)

    def explain(self, feature_names: Optional[List[str]] = None) -> str:
        parts = []
        for g, w in self.spectrum():
            bits = [i for i in range(self.n) if (g >> i) & 1]
            if not bits:
                label = "常数项"
            elif feature_names and all(i < len(feature_names) for i in bits):
                label = " XOR ".join(feature_names[i] for i in bits)
            else:
                label = " XOR ".join(f"x{i}" for i in bits)
            parts.append(f"{label}(权重 {w:+.2f})")
        return "; ".join(parts) if parts else "无显著模式"


# ══════════════════════════════════════════════════════════════════════════════
# 4. 诚实基线 (对抗实验参照)
# ══════════════════════════════════════════════════════════════════════════════

def baseline_random(y_train: np.ndarray, n_test: int) -> np.ndarray:
    """随机基线: 永远预测训练集多数类"""
    return np.full(n_test, float(np.mean(y_train)))


def baseline_knn(X_train, y_train, X_test) -> np.ndarray:
    """1-最近邻 (汉明距离): 记忆型系统 (当前 DAS 记忆召回) 的推广上限"""
    preds = []
    for x in X_test:
        xi = bits_to_int(x)
        best_j, best_d = 0, 10 ** 9
        for j, t in enumerate(X_train):
            d = (xi ^ bits_to_int(t)).bit_count()
            if d < best_d:
                best_d, best_j = d, j
        preds.append(y_train[best_j])
    return np.array(preds)


def baseline_linear_bits(X_train, y_train, X_test) -> np.ndarray:
    """一阶线性基线: 输入比特的线性模型 (无交互项)"""
    A = np.hstack([np.ones((len(X_train), 1)), X_train])
    coef, *_ = np.linalg.lstsq(A, y_train, rcond=None)
    At = np.hstack([np.ones((len(X_test), 1)), X_test])
    return At @ coef


def baseline_hash_ridge(X_train, y_train, X_test, n_buckets: int = 64) -> np.ndarray:
    """当前 LocalAGI 风格的 md5 哈希桶特征 + 岭回归"""
    def feats(X):
        F = np.zeros((len(X), n_buckets))
        for i, row in enumerate(X):
            s = "".join(str(int(b)) for b in row)
            h = int.from_bytes(hashlib.md5(s.encode("utf-8")).digest()[:8], "little")
            F[i, h % n_buckets] = 1.0
        return F
    Ft, Fv = feats(X_train), feats(X_test)
    coef = np.linalg.solve(Ft.T @ Ft + 0.1 * np.eye(n_buckets), Ft.T @ y_train)
    return Fv @ coef


# ══════════════════════════════════════════════════════════════════════════════
# 5. 实验: 函数族与对抗评估
# ══════════════════════════════════════════════════════════════════════════════

def make_function(n: int, kind: str, rng) -> np.ndarray:
    size = 1 << n
    if kind.startswith("parity") and kind[6:].isdigit():
        k = int(kind[6:])
        mask = 0
        for i in range(k):
            mask |= 1 << ((i * 3 + 2) % n)
        ys = np.array([1.0 if ((x & mask).bit_count() % 2) == 1 else 0.0 for x in range(size)])
    elif kind == "and2":
        ys = np.array([1.0 if (x & 3) == 3 else 0.0 for x in range(size)])
    elif kind == "majority3":
        ys = np.array([1.0 if (x & 7).bit_count() >= 2 else 0.0 for x in range(size)])
    elif kind == "dense":
        ys = rng.integers(0, 2, size=size).astype(float)
    else:
        raise ValueError(f"未知函数族: {kind}")
    return ys


def accuracy(scores: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(scores) >= 0.5) == np.asarray(y)))


def run_experiment(n: int, kind: str, m: int, max_degree: int, max_terms: int,
                   seed: int = 42) -> dict:
    """对抗实验: 在全部 2^n 个输入上定义函数, 随机取 m 个训练,
    在其余全部输入上评估推广准确率 (无信息泄漏的留出检验)。"""
    rng = np.random.default_rng(seed)
    all_x = np.array([int_to_bits(x, n) for x in range(1 << n)])
    ys = make_function(n, kind, rng)
    perm = rng.permutation(1 << n)
    tr_idx, te_idx = perm[:m], perm[m:]
    X_tr, y_tr = all_x[tr_idx], ys[tr_idx]
    X_te, y_te = all_x[te_idx], ys[te_idx]

    learner = SpectralLearner(max_degree=max_degree, max_terms=max_terms)
    learner.fit(X_tr, y_tr)
    das_pred = learner.predict(X_te)

    return {
        "task": kind, "n": n, "m": m, "max_degree": max_degree,
        "test_size": len(te_idx),
        "das_omp": accuracy(das_pred, y_te),
        "das_terms": learner.explain()[:100],
        "random": accuracy(baseline_random(y_tr, len(te_idx)), y_te),
        "knn_memory": accuracy(baseline_knn(X_tr, y_tr, X_te), y_te),
        "linear_bits": accuracy(baseline_linear_bits(X_tr, y_tr, X_te), y_te),
        "hash_ridge": accuracy(baseline_hash_ridge(X_tr, y_tr, X_te), y_te),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 6. 定理验证 (可证伪检查)
# ══════════════════════════════════════════════════════════════════════════════

def verify_spectral_theorems() -> List[Tuple[str, bool, str]]:
    checks: List[Tuple[str, bool, str]] = []
    # 定理 1: 完备性 — 任意函数被特征基唯一重构 (n=3..8)
    rng = np.random.default_rng(42)
    max_err = 0.0
    for n in range(3, 9):
        y = rng.standard_normal(1 << n)
        rec = reconstruct(full_spectrum(y))
        max_err = max(max_err, float(np.max(np.abs(rec - y))))
    checks.append(("谱完备性: 任意函数 = DAS 特征的唯一线性组合 (n=3..8)",
                   max_err < 1e-9, f"最大重构误差 {max_err:.2e}"))
    # 定理 2: 正交性 (公理 III 的谱版本) — H H^T = 2^n I
    n = 8
    H = hadamard(n)
    off = float(np.max(np.abs(H @ H.T - (2 ** n) * np.eye(2 ** n))))
    checks.append(("正交性 (公理 III): 特征变换保持距离",
                   off < 1e-9, f"非对角最大值 {off:.2e}"))
    # 定理 3: 群作用在谱上的刚性 — 平移输入等价于系数乘 ±1
    n = 6
    rng2 = np.random.default_rng(7)
    y = rng2.standard_normal(1 << n)
    coef = full_spectrum(y)
    g = 0b101001
    y_shift = np.array([y[x ^ g] for x in range(1 << n)])
    coef_shift = full_spectrum(y_shift)
    worst = 0.0
    for h in range(1 << n):
        expect = coef[h] * character(h, g)
        worst = max(worst, float(abs(coef_shift[h] - expect)))
    checks.append(("谱刚性: 群作用平移 ≡ 系数乘 χ_h(g) (公理 III 的谱形式)",
                   worst < 1e-9, f"最大偏差 {worst:.2e}"))
    # 定理 4: Donoho-Stark 不确定性 (无免费午餐定律)
    ok_u, detail_u = verify_uncertainty_principle()
    checks.append(("不确定性原理: 表征与概念空间不可同时局域化",
                   ok_u, detail_u))
    # 定理 5: 卷积定理 (概念组合 = 谱点乘)
    ok_c, detail_c = verify_convolution_theorem()
    checks.append(("卷积定理: 概念组合对应谱点乘 (对偶生成的代数化)",
                   ok_c, detail_c))
    return checks


def main():
    print("═" * 64)
    print("DAS 谱理论: 定理验证")
    print("═" * 64)
    for name, ok, detail in verify_spectral_theorems():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        print(f"       {detail}")
    print("═" * 64)
    print("对抗实验 (n=12, m=96, 留出 4000 个未见输入)")
    print("═" * 64)
    header = f"{'任务':<22}{'DAS OMP':>9}{'1-NN记忆':>10}{'线性1阶':>9}{'哈希岭':>9}{'随机':>8}"
    print(header)
    for kind, deg, terms in [("parity2", 2, 1), ("parity3", 3, 1), ("parity4", 4, 1)]:
        r = run_experiment(12, kind, 96, max_degree=deg, max_terms=terms)
        print(f"{r['task'] + ' (稀疏谱)':<22}{r['das_omp']:>9.3f}{r['knn_memory']:>10.3f}"
              f"{r['linear_bits']:>9.3f}{r['hash_ridge']:>9.3f}{r['random']:>8.3f}")
    for kind, deg, terms in [("and2", 2, 4), ("majority3", 3, 4), ("dense", 3, 8)]:
        r = run_experiment(10, kind, 64, max_degree=deg, max_terms=terms)
        print(f"{r['task'] + ' (边界)':<22}{r['das_omp']:>9.3f}{r['knn_memory']:>10.3f}"
              f"{r['linear_bits']:>9.3f}{r['hash_ridge']:>9.3f}{r['random']:>8.3f}")


if __name__ == "__main__":
    main()



# ══════════════════════════════════════════════════════════════════════════════
# 7. 跨理论创见落地: 不确定性原理 / 对称发现 / MDL / 谱熵 / 压缩
# ══════════════════════════════════════════════════════════════════════════════

def verify_uncertainty_principle(n: int = 7, trials: int = 20, seed: int = 42) -> Tuple[bool, str]:
    """Donoho-Stark 不确定性原理: |supp f| · |supp f̂| ≥ |G| = 2^n

    DAS 版的「无免费午餐」定律: 表征空间与概念空间不可同时局域化。
    验证: 随机函数满足不等式; δ 函数与常值函数取到等号 (紧致)。
    """
    rng = np.random.default_rng(seed)
    size = 1 << n
    worst_ratio = 1.0
    for _ in range(trials):
        y = rng.standard_normal(size)
        coef = full_spectrum(y)
        supp_f = int(np.count_nonzero(np.abs(y) > 1e-9))
        supp_c = int(np.count_nonzero(np.abs(coef) > 1e-9))
        worst_ratio = min(worst_ratio, (supp_f * supp_c) / size)
    delta = np.zeros(size)
    delta[0] = 1.0
    cd = full_spectrum(delta)
    ratio_delta = (1 * int(np.count_nonzero(np.abs(cd) > 1e-9))) / size
    const = np.ones(size)
    cc = full_spectrum(const)
    ratio_const = (size * int(np.count_nonzero(np.abs(cc) > 1e-9))) / size
    ok = (worst_ratio >= 0.999 and abs(ratio_delta - 1.0) < 1e-9
          and abs(ratio_const - 1.0) < 1e-9)
    return (ok, f"随机函数最差 |supp f|·|supp f̂|/2^n = {worst_ratio:.3f}, "
                f"δ 函数 = {ratio_delta:.3f}, 常值 = {ratio_const:.3f} (等号情形)")


def verify_convolution_theorem(n: int = 6, seed: int = 9) -> Tuple[bool, str]:
    """卷积定理: (f*g)̂(h) = 2^n · f̂(h) · ĝ(h)

    重述: 概念空间的组合 (卷积) 对应谱的点乘 — 对偶生成的代数化。
    """
    rng = np.random.default_rng(seed)
    size = 1 << n
    f = rng.standard_normal(size)
    g = rng.standard_normal(size)
    conv = np.zeros(size)
    for x in range(size):
        for y in range(size):
            conv[x] += f[y] * g[x ^ y]
    lhs = full_spectrum(conv)
    rhs = (2 ** n) * full_spectrum(f) * full_spectrum(g)
    err = float(np.max(np.abs(lhs - rhs)))
    return (err < 1e-9, f"最大偏差 {err:.2e}")


def discover_symmetries(learner: SpectralLearner) -> dict:
    """发现模式的不变子群 (Noether-lite)

    谱刚性定理的直接推论: f 在平移 g 下不变 ⇔ 对所有 h ∈ supp(f̂)
    有 h·g 为偶。由此可测出稳定子群与「无关坐标」:
    翻转无关坐标不改变函数输出。
    """
    n = learner.n
    support = set(learner.weights.keys())
    if not support:
        return {"order": 1 << n, "irrelevant": list(range(n)), "generators": []}
    stab = [g for g in range(1 << n)
            if all(((g & h).bit_count() % 2) == 0 for h in support)]
    irrelevant = [i for i in range(n) if (1 << i) in stab]
    seen = {0}
    gens = []
    for g in stab:
        if g in seen:
            continue
        gens.append(g)
        seen |= {s ^ g for s in list(seen)}
    return {"order": len(stab), "irrelevant": irrelevant, "generators": gens}


def spectral_entropy(weights: Dict[int, float], n: int) -> float:
    """谱熵 (RG/临界性诊断): 权重平方分布的信息熵, 归一化到 [0,1]

    低熵 = 有序/可压缩 (稀疏谱 = 重整化群不动点);
    高熵 = 近临界/不可压缩 (所有尺度相关, 无低能有效描述)。
    """
    w = np.array([abs(v) for v in weights.values()])
    total = float(np.sum(w ** 2))
    if total < 1e-12 or len(w) == 0:
        return 1.0
    p = (w ** 2) / total
    H = float(-np.sum(p * np.log2(p + 1e-300)))
    return max(0.0, min(1.0, H / max(1, n)))


def mdl_fit(X: np.ndarray, y: np.ndarray, max_degree: int = 3) -> Tuple[SpectralLearner, int, float]:
    """MDL 模型选择 (Solomonoff/奥卡姆): 在 1..max_degree 阶中选最短描述

    描述长度 = 训练错误数 + λ·模型比特; 模型比特 = 项数·(log2(n)+1)。
    谱描述长度是 Kolmogorov 复杂度的可证上界 (k 稀疏谱 ⇒ O(kn) 比特程序)。
    """
    X = np.asarray(X, dtype=int)
    y = np.asarray(y, dtype=float)
    n = int(X.shape[1])
    m = len(y)
    best_learner, best_deg, best_score = None, 1, 1e18
    for d in range(1, max_degree + 1):
        learner = SpectralLearner(max_degree=d, max_terms=min(8, max(1, m // 4)))
        learner.fit(X, y)
        pred = learner.predict(X)
        errs = int(np.count_nonzero((pred >= 0.5) != y))
        model_bits = len(learner.weights) * (math.log2(n + 1) + 1.0)
        score = errs + 0.15 * model_bits
        if score < best_score:
            best_learner, best_deg, best_score = learner, d, score
    return best_learner, best_deg, best_score


def compression_ratio(learner: SpectralLearner) -> dict:
    """Kolmogorov 压缩界实测: 谱描述长度 vs 查找表描述长度"""
    n = learner.n
    k = len(learner.weights)
    model_bits = max(1, k) * (n + 2.0) + 8.0
    table_bits = float(1 << max(1, n))
    return {"model_bits": model_bits, "table_bits": table_bits,
            "ratio": model_bits / table_bits}

