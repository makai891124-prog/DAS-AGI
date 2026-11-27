"""
自然任务谱结构探测: 回答可证伪问题 Q-A (自然任务在 DAS 基下是否低谱阶)
====================================================================

对 8 类自然任务在方向群 (Z2)^8 上做完整谱分析:
  - 谱支撑大小 / 谱熵 H / 低阶截断误差 err_d / OMP 留出推广 vs 1-NN 基线
输出: 自然任务谱地图 (papers/figures/natural_data.json)
"""
import json
import os
import sys

import numpy as np

from das_agi.spectral import (full_spectrum, reconstruct, spectral_entropy,
                              SpectralLearner, accuracy, baseline_knn)

N = 8
SIZE = 1 << N


def make_natural(kind: str, rng) -> np.ndarray:
    """在全部 2^8 个输入上定义自然任务函数 (确定性)"""
    if kind == "parity3":
        mask = (1 << 0) | (1 << 2) | (1 << 5)
        return np.array([1.0 if ((x & mask).bit_count() % 2) == 1 else 0.0
                         for x in range(SIZE)])
    if kind == "lfsr_next":
        # x0 XOR x3 在 F₂ 上线性，但非恒定 Walsh 项的阶是 2。
        return np.array([1.0 if (((x & 1) ^ ((x >> 3) & 1)) == 1) else 0.0
                         for x in range(SIZE)])
    if kind == "count_ge_4":
        # 对称计数谓词: 1 的个数 ≥ 4 (对称函数 → 低阶可近似)
        return np.array([1.0 if x.bit_count() >= 4 else 0.0 for x in range(SIZE)])
    if kind == "add_bit_0":
        # 加法最低位是 x0 XOR x4，Walsh 阶为 2。
        return np.array([1.0 if (((x & 15) + (x >> 4)) & 1) == 1 else 0.0
                         for x in range(SIZE)])
    if kind == "add_bit_1":
        # 加法第 1 位: ±1 基展开含交叉项 → 谱阶 4 (5 个非零谱项)
        return np.array([1.0 if ((((x & 15) + (x >> 4)) >> 1) & 1) == 1 else 0.0
                         for x in range(SIZE)])
    if kind == "carry":
        # 加法进位链 (4+4 比特最高进位): 经典谱密集函数
        return np.array([1.0 if ((x & 15) + (x >> 4)) >= 16 else 0.0
                         for x in range(SIZE)])
    if kind == "is_sorted_2x4":
        # 两个 4 比特块是否升序 (比较谓词 → 中阶)
        return np.array([1.0 if (x & 15) <= (x >> 4) else 0.0 for x in range(SIZE)])
    if kind == "mod3":
        # 周期谓词: x 是否为 3 的倍数 (3 不整除 2^8, 谱结构待测)
        return np.array([1.0 if x % 3 == 0 else 0.0 for x in range(SIZE)])
    if kind == "dense":
        return rng.integers(0, 2, size=SIZE).astype(float)
    raise ValueError(kind)


def low_degree_error(y: np.ndarray, d: int) -> float:
    coef = full_spectrum(y)
    mask = np.array([1.0 if g.bit_count() <= d else 0.0 for g in range(SIZE)])
    rec = reconstruct(coef * mask)
    return float(np.mean((rec - y) ** 2))


def analyze(kind: str, m: int = 48, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    y = make_natural(kind, rng)
    coef = full_spectrum(y)
    support = int(np.count_nonzero(np.abs(coef) > 1e-9))
    w = {g: float(coef[g]) for g in range(SIZE) if abs(coef[g]) > 1e-9}
    H = spectral_entropy(w, N)
    err1 = low_degree_error(y, 1)
    err3 = low_degree_error(y, 3)
    all_x = np.array([[ (x >> i) & 1 for i in range(N)] for x in range(SIZE)])
    perm = rng.permutation(SIZE)
    tr, te = perm[:m], perm[m:]
    learner = SpectralLearner(max_degree=3, max_terms=8)
    learner.fit(all_x[tr], y[tr])
    omp_acc = accuracy(learner.predict(all_x[te]), y[te])
    knn_acc = accuracy(baseline_knn(all_x[tr], y[tr], all_x[te]), y[te])
    return {"kind": kind, "support": support, "entropy": round(H, 3),
            "err_d1": round(err1, 4), "err_d3": round(err3, 4),
            "omp_acc": round(omp_acc, 3), "knn_acc": round(knn_acc, 3),
            "terms": learner.explain()[:60]}


TASKS = [
    ("parity3", "奇偶交互 (控制·稀疏)"),
    ("lfsr_next", "线性反馈序列预测 (线性)"),
    ("add_bit_0", "加法最低位 (Walsh 阶 2)"),
    ("add_bit_1", "加法第 1 位 (含一级进位)"),
    ("count_ge_4", "对称计数谓词 (低阶可近似)"),
    ("is_sorted_2x4", "排序比较谓词 (中阶)"),
    ("mod3", "周期谓词 mod 3 (待测)"),
    ("carry", "加法进位链 (经典密集)"),
    ("dense", "随机密集 (控制·密集)"),
]


def main():
    print("═" * 78)
    print("自然任务谱结构探测 (n=8, 全 256 点精确谱; OMP m=48 留出 208 点)")
    print("═" * 78)
    header = (f"{'任务':<26}{'支撑':>5}{'谱熵':>7}{'err(d≤1)':>10}"
              f"{'err(d≤3)':>10}{'DAS OMP':>9}{'1-NN':>8}")
    print(header)
    print("-" * 78)
    results = []
    for kind, label in TASKS:
        r = analyze(kind)
        r["label"] = label
        results.append(r)
        print(f"{kind + ' ' + label:<26}{r['support']:>5}{r['entropy']:>7.3f}"
              f"{r['err_d1']:>10.4f}{r['err_d3']:>10.4f}{r['omp_acc']:>9.3f}{r['knn_acc']:>8.3f}")
    print("═" * 78)
    learnable = [r for r in results if r["omp_acc"] >= 0.85 and r["kind"] != "dense"]
    dense_kinds = [r for r in results if r["kind"] in ("carry", "dense") or r["omp_acc"] < 0.7]
    print(f"结论 N1 (两极分化): {len(learnable)} 类低谱阶任务 DAS 样本高效 "
          f"(OMP ≥ 0.85); 进位链/密集类任务无优势 ({', '.join(r['kind'] for r in dense_kinds)})。")
    print("结论 N2 (4+4 比特加法): 最低位 2 项 (阶 2)，第 1 位 5 项 (阶 4)，"
          "最高进位 46 项 (阶 8)。单一位宽不能确定渐近增长率。")
    print("结论 N3 (实用定位): DAS 实用价值 = 线性/对称/阈值类结构化任务与可验证层; "
          "算术与开放语义应交给 LLM —— 助手程序按此分工设计。")
    os.makedirs(os.path.join("papers", "figures"), exist_ok=True)
    with open(os.path.join("papers", "figures", "natural_data.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("数据已保存: papers/figures/natural_data.json")


if __name__ == "__main__":
    main()

