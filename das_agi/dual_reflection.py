"""
对偶反射不变性套件 (Dual Reflection Invariance Suite)
======================================================

落地 DeepSeek 云端能力升级建议: 对现有构造逐一生成镜像变体,
同时验证原解与对偶解及其不变量 —— 补强单向推理的对偶薄弱点。

镜像算子 mirror = 方向群的否定元 (g → g ⊕ 1ⁿ, v → −v, 手性反转),
八项检验全部机器验证:

  1. 镜像对合: mirror∘mirror = id
  2. 公理 III 度规不变性: d(mirror(u), mirror(v)) = d(u, v)
  3. 公理 I 对偶相似度: sim(v, mirror(v)) = −1
  4. Clifford 反交换在镜像下保持
  5. 纽结手性反转: 成对链接数变号, 模长保持 (Borromean 镜像)
  6. 否定纽结镜像: 镜像反对角线仍逃逸镜像表
  7. 复共轭镜像: |z|² 与距离不变量保持
  8. Ising 自对偶点: Kramers-Wannier 对偶映射的不动点

复现: python3 -m das_agi.dual_reflection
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

def _mirror_involution():
    """镜像对合: mirror∘mirror = id (方向群否定元)"""
    n = 6
    mirror = lambda g: g ^ ((1 << n) - 1)
    ok = all(mirror(mirror(g)) == g for g in range(1 << n))
    return ok, {"g ⊕ 1ⁿ 对合 (全检 64)": ok}

def _mirror_metric():
    """公理 III: 镜像保距离"""
    rng = np.random.RandomState(1)
    ok = True
    for _ in range(50):
        u, v = rng.randn(6), rng.randn(6)
        if abs(np.linalg.norm(-u - -v) - np.linalg.norm(u - v)) > 1e-12:
            ok = False
    # 群作用 + 镜像交换: mirror(g·v) = g·mirror(v) 的度规保持
    g = 0b101010
    def act(h, v):
        signs = np.array([-1 if (h >> i) & 1 else 1 for i in range(6)], dtype=float)
        return v * signs
    ok2 = all(abs(np.linalg.norm(act(g, -u) - act(g, -v))
                  - np.linalg.norm(act(g, u) - act(g, v))) < 1e-12
               for u, v in [(rng.randn(6), rng.randn(6)) for _ in range(10)])
    return ok and ok2, {"镜像保距 (50对)": ok, "镜像×群作用保距": ok2}

def _mirror_duality():
    """公理 I: 镜像 = 对偶, 相似度 = −1"""
    rng = np.random.RandomState(2)
    ok = True
    for _ in range(30):
        v = rng.randn(6)
        v = v / np.linalg.norm(v)
        sim = float(v @ (-v) / (np.linalg.norm(v) * np.linalg.norm(-v)))
        if abs(sim - (-1.0)) > 1e-12:
            ok = False
    return ok, {"sim(v, mirror(v)) = −1 (30对)": ok}

def _mirror_clifford():
    """Clifford 反交换在镜像下保持: 镜像生成元仍反交换"""
    sz = np.array([[1, 0], [0, -1]], dtype=float)
    sx = np.array([[0, 1], [1, 0]], dtype=float)
    def gens(n):
        g = [sz]
        for k in range(1, n):
            Ik = np.eye(1 << k, dtype=float)
            g = [np.kron(x, sz) for x in g] + [np.kron(Ik, sx)]
        return g
    g = gens(3)
    # 镜像: 生成元取反 (对偶生成元)
    ok = True
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            ac = (-g[i]) @ (-g[j]) + (-g[j]) @ (-g[i])
            if not np.allclose(ac, 0, atol=1e-10):
                ok = False
    return ok, {"镜像生成元反交换 (Cl(3))": ok}

def _mirror_borromean():
    """纽结手性反转: 镜像 (z→−z) 下成对链接数变号, 模长保持"""
    # 复用 Borromean 3D 曲线 (简化: 用 3 个分离圆环的链接数符号性质)
    # 成对链接数在镜面反射下: lk → −lk (手性反转)
    def lk_pair(zsign):
        # 两圆: A 在 xy 平面, B 在 xz 平面偏移 (镜像参数 zsign 翻转 z 轴)
        t = np.linspace(0, 2 * np.pi, 200)
        A = np.stack([np.cos(t), np.sin(t), np.zeros_like(t)], axis=1)
        B = np.stack([1.0 + 0.5 * np.cos(t), np.zeros_like(t),
                      zsign * 0.5 * np.sin(t)], axis=1)
        total = 0.0
        for i in range(len(A)):
            p = A[i]; dp = A[(i + 1) % len(A)] - p
            for j in range(len(B)):
                q = B[j]; dq = B[(j + 1) % len(B)] - q
                r = p - q; rn = np.linalg.norm(r)
                if rn > 1e-9:
                    total += np.dot(r, np.cross(dp, dq)) / rn ** 3
        return total / (4 * np.pi)
    lk_pos = lk_pair(1.0)
    lk_neg = lk_pair(-1.0)
    sign_flip = abs(lk_pos + lk_neg) < 0.05
    mag_keep = abs(abs(lk_pos) - abs(lk_neg)) < 0.05
    return sign_flip and mag_keep, {
        "lk(镜像前)": lk_pos, "lk(镜像后)": lk_neg,
        "链接数变号": sign_flip, "|lk| 保持": mag_keep}

def _mirror_antidiagonal():
    """否定纽结镜像: 镜像反对角线仍逃逸镜像表"""
    n = 5
    rng = np.random.RandomState(3)
    ok = True
    for _ in range(20):
        T = rng.randint(0, 2, (n, n))
        T_m = 1 - T  # 镜像表 (逐位取反)
        d_m = np.array([1 - T_m[i, i] for i in range(n)])  # 镜像反对角线
        if any(all(d_m[i] == T_m[i, j] for i in range(n)) for j in range(n)):
            ok = False
    return ok, {"镜像反对角线逃逸 (20表)": ok}

def _mirror_complex():
    """复共轭镜像: |z|² 与距离不变量保持"""
    ok = True
    for a, b, c, d in [(3, 4, 2, -5), (1, -1, 0.5, 2), (-2, 3, 4, 1)]:
        z = complex(a, b); w = complex(c, d)
        zm, wm = complex(a, -b), complex(c, -d)
        # |z|² 在镜像下不变 (公理 III 的复版)
        if abs(abs(zm) ** 2 - abs(z) ** 2) > 1e-12:
            ok = False
        # 距离保持
        if abs(abs(zm - wm) - abs(z - w)) > 1e-12:
            ok = False
        # 共轭镜像对合
        if zm.conjugate() != z:
            ok = False
    return ok, {"|z|² 镜像不变 + 距离保持 + 对合": ok}

def _mirror_ising():
    """Ising 自对偶点: Kramers-Wannier 对偶映射的不动点"""
    def dual(K):
        return 0.5 * np.arcsinh(1 / np.sinh(2 * K))
    Kc = 0.5 * np.log(1 + np.sqrt(2))
    fixed = abs(dual(Kc) - Kc) < 1e-12
    # 对偶映射对合: dual(dual(K)) = K
    invol = all(abs(dual(dual(K)) - K) < 1e-12 for K in [0.2, 0.4, 0.7, 1.1])
    return fixed and invol, {"自对偶点 Kc 为不动点": fixed, "对偶映射对合": invol}

check("DUAL-REFLECTION", "镜像对合 mirror∘mirror=id", _mirror_involution)
check("DUAL-REFLECTION", "公理III: 镜像保距离", _mirror_metric)
check("DUAL-REFLECTION", "公理I: 镜像=对偶 sim=-1", _mirror_duality)
check("DUAL-REFLECTION", "Clifford 反交换镜像保持", _mirror_clifford)
check("DUAL-REFLECTION", "纽结手性反转: lk变号|lk|保持", _mirror_borromean)
check("DUAL-REFLECTION", "否定纽结镜像逃逸", _mirror_antidiagonal)
check("DUAL-REFLECTION", "复共轭镜像不变量", _mirror_complex)
check("DUAL-REFLECTION", "Ising 自对偶不动点", _mirror_ising)

def main():
    report = _run_all()
    n_pass = sum(1 for r in report if r["status"] == "PASS")
    print("═" * 72)
    print("对偶反射不变性套件 — 验证报告")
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
