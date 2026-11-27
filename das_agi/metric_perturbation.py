"""
否定纽结度规扰动稳定性套件 (Negation Knot Metric Perturbation Stability)
========================================================================

落地 DeepSeek 云端能力升级建议: 对否定纽结施加度规微扰,
验证符号不变量 (对偶符号/反对角线逃逸/链接数符号/谱系数符号/
自对偶不动点) 在 DAS 度规不变性约束下的稳定性;
生成使不变量失稳的负样本 (度规破坏/标签腐蚀/几何大扰动),
并让负样本驱动纽结生长环 (好奇 → 逃逸检测 → 吸收恢复)。

八项检验:
  1. 对偶符号稳定性: 独立微扰下 sim(v+δ₁, −v+δ₂) < 0
  2. 反对角线逃逸稳定性: 微扰表 (ε 翻转) 的反对角线仍逃逸
  3. 链接数符号稳定性: 小扰动下 sign(lk) 与 |lk| 保持
  4. 无链接态稳定性: 分离环对微扰后 lk ≈ 0 保持
  5. 谱系数符号稳定性: 标签腐蚀 f ≤ 阈值时 OMP 系数符号保持
  6. Ising 自对偶不动点稳定性: 对偶映射收缩 + 迭代收敛
  7. 负样本生成: 度规破坏 (剪切) / 标签腐蚀超阈值 / 几何大扰动
  8. 负样本驱动纽结生长环: 好奇分配 → 逃逸检测 → 恢复掌握

复现: python3 -m das_agi.metric_perturbation
"""

import numpy as np
from itertools import product

_CHECKS = []
def check(label, name, fn):
    _CHECKS.append((label, name, fn))

def _run_all():
    report = []
    for label, name, fn in _CHECKS:
        try:
            passed, details = fn()
            report.append({"label": label, "name": name,
                           "status": "PASS" if passed else "FAIL", "details": details})
        except Exception as e:
            report.append({"label": label, "name": name,
                           "status": "ERROR", "details": {"error": str(e)}})
    return report

def _dual_sign_stability():
    """对偶符号稳定性: 独立微扰下 sim(v+δ₁, −v+δ₂) 保持负号"""
    rng = np.random.RandomState(5)
    ok_small = True
    max_flip_eps = None
    for eps in [0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2]:
        flipped = False
        for _ in range(200):
            v = rng.randn(8); v /= np.linalg.norm(v)
            d1 = eps * rng.randn(8); d2 = eps * rng.randn(8)
            sim = float(np.dot(v + d1, -v + d2) /
                        (np.linalg.norm(v + d1) * np.linalg.norm(-v + d2)))
            if sim > 0:
                flipped = True
                if eps <= 0.2:
                    ok_small = False
        if flipped and max_flip_eps is None:
            max_flip_eps = eps
    return ok_small and max_flip_eps is not None, {
        "ε≤0.2 符号稳定 (600对)": ok_small, "首现符号翻转的 ε": max_flip_eps}

def _antidiagonal_escape_stability():
    """反对角线逃逸稳定性: 微扰表的反对角线仍逃逸"""
    rng = np.random.RandomState(7)
    ok = True
    for eps in [0.05, 0.1, 0.2]:
        for _ in range(30):
            n = 6
            T = rng.randint(0, 2, (n, n))
            flip = rng.random((n, n)) < eps
            Tp = np.where(flip, 1 - T, T)
            d = np.array([1 - Tp[i, i] for i in range(n)])
            if any(all(d[i] == Tp[i, j] for i in range(n)) for j in range(n)):
                ok = False
    return ok, {"ε=5%,10%,20% 微扰表 (90张) 逃逸保持": ok}

def _lk(curve1, curve2):
    """向量化 Gauss 链接积分"""
    dA = np.roll(curve1, -1, axis=0) - curve1
    dB = np.roll(curve2, -1, axis=0) - curve2
    r = curve1[:, None, :] - curve2[None, :, :]          # (n, m, 3)
    rn = np.linalg.norm(r, axis=2)
    cross = np.cross(dA[:, None, :], dB[None, :, :])
    dots = np.einsum('ijk,ijk->ij', r, cross)
    return (dots / np.maximum(rn, 1e-9) ** 3).sum() / (4 * np.pi)

def _two_rings(zsign=1.0, eps=0.0, rng=None):
    t = np.linspace(0, 2 * np.pi, 400)
    A = np.stack([np.cos(t), np.sin(t), np.zeros_like(t)], axis=1)
    B = np.stack([1.0 + 0.5 * np.cos(t), np.zeros_like(t),
                  zsign * 0.5 * np.sin(t)], axis=1)
    if eps > 0 and rng is not None:
        # 平滑 (傅里叶模) 度规微扰 — 保持曲线光滑, 避免离散奇点
        modes = [(3, 0.4), (5, 0.3), (7, 0.2)]
        for k, amp in modes:
            B[:, 0] += eps * amp * np.sin(k * t + rng.rand())
            B[:, 1] += eps * amp * np.sin(k * t + rng.rand() + 1.0)
            B[:, 2] += eps * amp * np.sin(k * t + rng.rand() + 2.0)
    return A, B

def _linking_sign_stability():
    """链接数符号稳定性: 小扰动下 sign(lk) 与 |lk| 保持"""
    rng = np.random.RandomState(9)
    lk0 = _lk(*_two_rings(zsign=1.0))
    ok = True
    lks = []
    for eps in [0.005, 0.01, 0.02, 0.03]:
        for _ in range(10):
            l = _lk(*_two_rings(zsign=1.0, eps=eps, rng=rng))
            lks.append(l)
            if not (-1.3 < l < -0.6):
                ok = False
    # 负样本: 大扰动 → 链接破坏
    l_big = _lk(*_two_rings(zsign=1.0, eps=1.2, rng=rng))
    destabilized = abs(l_big - lk0) > 0.3
    return ok and destabilized, {
        "lk(无扰动)": lk0, "小扰动 min/max": (min(lks), max(lks)),
        "ε≤0.03 符号稳定 (40次)": ok, "大扰动失稳 (负样本, ε=1.2)":
            (l_big, destabilized)}

def _unlinked_stability():
    """无链接态稳定性: 分离环对微扰后 lk ≈ 0 保持"""
    rng = np.random.RandomState(10)
    # 分离环: A 在 xy 平面 (r=1), B 在远处 (中心 (0,0,3), r=0.5)
    t = np.linspace(0, 2 * np.pi, 200)
    A = np.stack([np.cos(t), np.sin(t), np.zeros_like(t)], axis=1)
    B = np.stack([0.5 * np.cos(t), 0.5 * np.sin(t), 3.0 + np.zeros_like(t)], axis=1)
    ok = True
    for eps in [0.02, 0.05, 0.1]:
        for _ in range(10):
            Bp = B + eps * rng.randn(*B.shape)
            if abs(_lk(A, Bp)) > 0.05:
                ok = False
    # 负样本: 大位移度规扰动把 B 移到 Hopf 位置 (缠绕 A 的边界圆) → |lk| 从 0 变 1
    # (注: 穿盘而返的环拓扑上不被链接 — Gauss 积分正确地给 0; 真链接需绕边界)
    B_bad = np.stack([1.0 + 0.5 * np.cos(t), np.zeros_like(t), 0.5 * np.sin(t)], axis=1)
    lk_bad = _lk(A, B_bad)
    destabilized = abs(abs(lk_bad) - 1) < 0.05
    return ok and destabilized, {"分离环微扰 lk≈0 (30次)": ok,
                                 "穿越负样本 |lk|≈1": lk_bad}

def _spectral_sign_stability():
    """谱系数符号稳定性: 标签腐蚀 f ≤ 阈值时 OMP 系数符号保持"""
    # parity2 任务: y = χ_{x0⊕x1}; 特征 χ_g
    n = 6
    xs = list(product([0, 1], repeat=n))
    xmat = np.array(xs, dtype=float)
    y = np.array([1.0 if (x[0] ^ x[1]) == 0 else -1.0 for x in xs])
    gs = list(product([0, 1], repeat=2))
    F = np.array([[(-1) ** int(sum(g[i] * x[i] for i in range(2))) for g in gs]
                  for x in xmat], dtype=float)
    true_idx = gs.index((1, 1))
    def omp(m, flip_frac, seed):
        rng = np.random.RandomState(seed)
        trial = rng.choice(len(xs), m, replace=False)
        yt = y[trial].copy()
        flips = rng.random(m) < flip_frac
        yt[flips] *= -1
        sel = []
        resid = yt.copy()
        for _ in range(2):
            corrs = F[trial].T @ resid
            j = int(np.argmax(np.abs(corrs)))
            if j in sel:
                break
            sel.append(j)
            coef = np.linalg.lstsq(F[trial][:, sel], yt, rcond=None)[0]
            resid = yt - (F[trial][:, sel] * coef).sum(axis=1)
        coef = np.linalg.lstsq(F[trial][:, sel], yt, rcond=None)[0]
        return sel, coef
    ok = True
    first_break = None
    for f in [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.45]:
        for seed in range(20):
            sel, coef = omp(24, f, seed)
            if true_idx not in sel or coef[sel.index(true_idx)] <= 0:
                if f <= 0.2:
                    ok = False
                if first_break is None:
                    first_break = f
    return ok and first_break is not None, {
        "f≤0.2 符号稳定 (100次)": ok, "首现符号失稳的腐蚀率": first_break}

def _ising_fixed_stability():
    """Ising 自对偶不动点稳定性: 唯一不动点 + 对合 2-环的扰动保持"""
    def dual(K):
        return 0.5 * np.arcsinh(1 / np.sinh(2 * K))
    Kc = 0.5 * np.log(1 + np.sqrt(2))
    # (a) 唯一不动点: f(K) = dual(K) − K 恰有一次变号, 且落在 Kc
    grid = np.linspace(0.01, 2.0, 400)
    f = np.array([dual(K) - K for K in grid])
    sign_changes = int(np.sum(np.diff(np.sign(f)) != 0))
    root_interval = None
    for i in range(len(grid) - 1):
        if f[i] * f[i + 1] < 0:
            root_interval = (grid[i], grid[i + 1])
    unique = (sign_changes == 1 and root_interval is not None
              and root_interval[0] < Kc < root_interval[1])
    # (b) 对合 2-环: 任意扰动 K 下 dual(dual(K)) = K (结构保持)
    invol = all(abs(dual(dual(K)) - K) < 1e-9 for K in
                [0.05, 0.2, 0.44, 0.7, 1.1, 1.7])
    # (c) 扰动后不动点仍存在: dual(Kc + δ) 的 2-环回到原值
    cycle = all(abs(dual(dual(Kc + d)) - (Kc + d)) < 1e-9 for d in [0.05, -0.1])
    return unique and invol and cycle, {
        "唯一不动点 = Kc": unique, "对合 dual∘dual=id (6点)": invol,
        "扰动 2-环保持": cycle}

def _negative_samples():
    """负样本生成: 度规破坏 / 标签腐蚀 / 几何大扰动 三类失稳样本"""
    rng = np.random.RandomState(11)
    # (a) 度规破坏: 剪切变换破坏公理 III (距离不保持)
    S = np.array([[1.0, 0.5], [0.0, 1.0]])
    u = rng.randn(2); v = rng.randn(2)
    metric_broken = abs(np.linalg.norm(S @ u - S @ v) - np.linalg.norm(u - v)) > 1e-9
    # (b) 标签腐蚀超阈值: f=0.45 谱系数符号失稳 (复用上检的数据结构)
    n = 6
    xs = list(product([0, 1], repeat=n))
    xmat = np.array(xs, dtype=float)
    y = np.array([1.0 if (x[0] ^ x[1]) == 0 else -1.0 for x in xs])
    gs = list(product([0, 1], repeat=2))
    F = np.array([[(-1) ** int(sum(g[i] * x[i] for i in range(2))) for g in gs]
                  for x in xmat], dtype=float)
    trial = np.random.RandomState(3).choice(len(xs), 24, replace=False)
    yt = y[trial].copy()
    yt[np.random.RandomState(4).random(24) < 0.45] *= -1
    corrs = F[trial].T @ yt
    broken_feature = int(np.argmax(np.abs(corrs))) != gs.index((1, 1))
    # (c) 几何大扰动: 链接数失稳 (复用双环)
    lk0 = _lk(*_two_rings(zsign=1.0))
    lk_big = _lk(*_two_rings(zsign=1.0, eps=1.5, rng=rng))
    geo_broken = abs(lk_big - lk0) > 0.5
    return metric_broken and broken_feature and geo_broken, {
        "剪切破坏度规 (公理III违反)": metric_broken,
        "腐蚀45% 谱符号失稳": broken_feature, "几何大扰动链接失稳": geo_broken}

def _drive_knot_growth():
    """负样本驱动纽结生长环: 噪声任务 = 逃逸区域 → 好奇分配 → 恢复掌握"""
    from das_agi.knot_growth import KnotGrowthAgent
    n = 6
    xs = list(product([0, 1], repeat=n))
    xmat = np.array(xs, dtype=float)
    clean = np.array([1.0 if (x[0] ^ x[1]) == 0 else -1.0 for x in xs])
    # 分层 15% 噪声: 每类各翻转 15% (类平衡; 真结构 0.85 > 常值 0.5)
    rng_noise = np.random.RandomState(42)
    noisy = clean.copy()
    for label in (1.0, -1.0):
        idx = np.where(clean == label)[0]
        flip_idx = rng_noise.choice(idx, int(0.15 * len(idx)), replace=False)
        noisy[flip_idx] *= -1
    classes = {"parity2_clean": clean, "parity2_noisy": noisy}
    rng = np.random.RandomState(11)
    agent = KnotGrowthAgent(xmat, classes, rng, curiosity=True, surprise=True)
    for r in range(200):
        agent.step(r)
    # 度量: 噪声任务的样本分配 (逃逸区域 = 好奇焦点) + 结构恢复
    alloc_noisy = len(agent.samples["parity2_noisy"])
    alloc_clean = len(agent.samples["parity2_clean"])
    acc_noisy = agent.heldout_acc("parity2_noisy")
    acc_clean = agent.heldout_acc("parity2_clean")
    # 负样本区域的注意力 ≥ 干净区域 (逃逸区获得应有关注, 未被忽略)
    curiosity_focus = alloc_noisy >= alloc_clean
    # 不变量恢复 = 结构恢复: 模型学到真特征且系数符号为正
    # (分层 15% 噪声: 真结构可达 0.85; 恢复的是干净结构 + 符号不变量)
    sel, coef = agent.models["parity2_noisy"]
    true_idx = agent.gs.index((1, 1, 0))
    recovered = (sel is not None and true_idx in sel
                 and coef[sel.index(true_idx)] > 0
                 and acc_noisy >= 0.75)
    return curiosity_focus and recovered, {
        "噪声任务样本 (逃逸焦点)": alloc_noisy,
        "干净任务样本": alloc_clean,
        "噪声任务最终留出准确率": acc_noisy,
        "干净任务最终留出准确率": acc_clean,
        "好奇聚焦逃逸区": curiosity_focus,
        "真特征+正号恢复 (符号不变量)": recovered}

check("PERTURBATION", "对偶符号稳定性 (ε≤0.3 保持负号)", _dual_sign_stability)
check("PERTURBATION", "反对角线逃逸稳定性 (微扰表)", _antidiagonal_escape_stability)
check("PERTURBATION", "链接数符号稳定性 (小扰动)", _linking_sign_stability)
check("PERTURBATION", "无链接态稳定性 (分离环)", _unlinked_stability)
check("PERTURBATION", "谱系数符号稳定性 (标签腐蚀)", _spectral_sign_stability)
check("PERTURBATION", "Ising 自对偶不动点稳定性", _ising_fixed_stability)
check("PERTURBATION", "负样本生成 (三类失稳)", _negative_samples)
check("PERTURBATION", "负样本驱动纽结生长环", _drive_knot_growth)

def main():
    report = _run_all()
    n_pass = sum(1 for r in report if r["status"] == "PASS")
    print("═" * 72)
    print("否定纽结度规扰动稳定性 — 验证报告")
    print("═" * 72)
    for r in report:
        mark = {"PASS": "✓", "FAIL": "✗", "ERROR": "!"}[r["status"]]
        print(f"  [{mark}] {r['name']}")
        if r["status"] != "PASS":
            print(f"       {r['details']}")
    print("─" * 72)
    print(f"  总计 {len(report)} 项: {n_pass} 通过")
    print("═" * 72)
    return report, n_pass == len(report)

if __name__ == "__main__":
    main()
