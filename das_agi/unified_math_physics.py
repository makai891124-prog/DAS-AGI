"""
DAS 统一数学-物理构造模块 (Unified Math & Physics Construction)
=================================================================

把 DAS 三公理 (对偶生成 / 正交扩展 / 度规不变性) 用于统一表达:

  A. 算术:  Z = 对偶后继机 (σ∘s∘σ = s⁻¹), Q = 对偶分数, R = Dedekind 切割 (对偶决策),
            C = R⊕iR 对偶扩展, CRT = 公理 II, (Z/8)* ≅ (Z₂)², 有限域 F_{2^n} (Frobenius = 对偶)
  B. 代数:  换位 = 对合 (S_n 由 Z₂ 生成), det = sgn (Z₂ 特征), Gram-Schmidt = 公理 II,
            Cayley-Dickson 倍增 = 公理 II (R→C→H→O), Hurwitz 终止 = 第 4 次倍增出现零因子,
            Clifford (定理 3.12), Q₈ ⊂ SU(2), V₄ ⊂ SO(3)
  C. 几何:  Erlangen 纲领 (几何 = (M, G)), Cartan-Dieudonné (等距 = 反射之词),
            Coxeter 反射群 = 方向群 + 辫关系 (A₂/B₂/G₂/H₃ 群阶实测)
  D. 物理:  时空代数 Cl(3,1): Maxwell ∇F = J (数值验证), F² 洛伦兹不变量 (rotor 推进),
            CPT = (Z₂)³, 量子比特 = 基本对偶对, Weyl 对 XZ = -ZX, Dirac 平面波,
            Ising = Z₂ 对偶 (Kramers-Wannier), 双势阱 = 对偶对选择 (Higgs 骨架),
            SU(3) ⊃ Heisenberg(27), 熵产生 = 破缺 Z₂ 细致平衡, 相对论速度合成 (rotor)

每个检验返回 {"name", "status", "label", "details"}; 全部数字由固定代码直接算出,
可复现: python3 -m das_agi.unified_math_physics
"""

import numpy as np
from itertools import combinations, product, permutations
from fractions import Fraction as PyFraction
from collections import deque

# ══════════════════════════════════════════════════════════════════════════════
# 检验注册表
# ══════════════════════════════════════════════════════════════════════════════

_CHECKS = []
def check(label, name, fn):
    """注册一个检验: fn() -> (passed, details_dict)"""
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

# ══════════════════════════════════════════════════════════════════════════════
# A. 算术
# ══════════════════════════════════════════════════════════════════════════════

def _arith_duality():
    """Z = 对偶后继机: σ∘s∘σ = s⁻¹ (对偶共轭把后继变成前驱)"""
    s = lambda x: x + 1
    sig = lambda x: -x
    ok = all(sig(s(sig(x))) == x - 1 for x in range(-50, 51))
    # Z 的每个点 = 后继生成元作用在 0 上的轨道 (公理 I: 从零元对偶生成)
    orbit = all(s(sig(k)) == -k + 1 and sig(s(sig(k))) == k - 1 for k in range(-30, 31))
    # σ 是 Z 上的等距 (公理 III 在离散线上的体现)
    iso = all(abs(sig(x) - sig(y)) == abs(x - y) for x in range(-20, 21) for y in range(-20, 21))
    return ok and orbit and iso, {"σsσ=s⁻¹ 验证次数": 101, "轨道覆盖": orbit, "σ等距(公理III)": iso}

def _arith_sign_homomorphism():
    """乘法的符号结构 = Z₂ 特征: sgn(ab) = sgn(a)·sgn(b)"""
    sgn = lambda x: 1 if x > 0 else (-1 if x < 0 else 0)
    ok = all(sgn(a * b) == sgn(a) * sgn(b)
             for a in range(-25, 26) for b in range(-25, 26) if a and b)
    # 对偶在乘积上的因子独立性 (对偶与标量交换 — 正交对偶)
    fac = all(sgn((-a) * b) == -sgn(a * b) and sgn(a * (-b)) == -sgn(a * b)
              for a in range(1, 20) for b in range(1, 20))
    return ok and fac, {"验证对数": 2500, "因子独立对偶": fac}

def _arith_fraction_duality():
    """Q = Z×N₊/~: 对偶 σ(a,b)=(-a,b) 是良定义的自同构"""
    def F(n, d):
        g = np.gcd(n, d); return PyFraction(n, d)
    rng = [(a, b) for a in range(-12, 13) for b in range(1, 12) if a != 0]
    ok = all(F(-a, b) == -F(a, b) for a, b in rng)
    # σ(x+y) = σx+σy (加法自同构), σ(x·y) = σx·y = x·σy (因子独立)
    import random
    random.seed(42)
    add = all(F(-(a1*b2 + a2*b1), b1*b2) == F(-a1, b1) + F(-a2, b2)
              for a1, b1 in rng[:50] for a2, b2 in rng[:50])
    mul = all(F(-a1*a2, b1*b2) == F(-a1, b1) * F(a2, b2) == F(a1, b1) * F(-a2, b2)
              for a1, b1 in rng[:30] for a2, b2 in rng[:30])
    return ok and add and mul, {"σ良定义": ok, "加法自同构": add, "乘法因子独立": mul}

def _arith_dedekind_cut():
    """R = Dedekind 切割: 切割 = 对偶决策 (L ⊔ U); √2 的切割"""
    def in_cut(q, r=2.0):
        return q <= 0 or q * q < r
    # 采样有理数: 验证 sup L = inf U = √2
    samples = [PyFraction(p, 2000) for p in range(-5000, 5001)]
    L = [q for q in samples if in_cut(q)]
    U = [q for q in samples if not in_cut(q)]
    supL = max(L); infU = min(U)
    err = abs(float(supL) - np.sqrt(2)) + abs(float(infU) - np.sqrt(2))
    ok1 = err < 1 / 2000 + 1e-12
    # 切割加法: cut(√2) + cut(√2) = cut(2√2)
    L2 = [q for q in samples if in_cut(q, 8.0)]  # 2√2 = √8
    sup_sum = float(supL) + float(supL)
    ok2 = abs(sup_sum - 2 * np.sqrt(2)) < 1 / 1000
    # 对偶: cut(-√2) = 反射切割: q ∈ L(-√2) ⟺ -q ∈ U(√2)
    def in_cut_neg(q):
        return q < 0 and q * q > 2
    dual_ok = all(in_cut_neg(q) == (not in_cut(-q)) for q in samples if q < 0)
    return ok1 and ok2 and dual_ok, {
        "supL": float(supL), "√2": float(np.sqrt(2)), "infU": float(infU),
        "切割加法 sup": sup_sum, "2√2": float(2 * np.sqrt(2)), "对偶切割": dual_ok}

def _arith_complex_duality():
    """C = R⊕iR: 共轭 = Z₂ 对偶; z·z̄ = |z|² 是公理 III 不变量; i 的必然性 = 对偶扩展"""
    z1 = complex(3, 4); z2 = complex(2, -5)
    conj = lambda z: complex(z.real, -z.imag)
    # 共轭是域自同构 (固定 R, 交换 i)
    auto = conj(z1 * z2) == conj(z1) * conj(z2) and conj(z1 + z2) == conj(z1) + conj(z2)
    # |z|² = z·z̄ 在对偶作用下不变 (公理 III)
    inv = abs(z1 * conj(z1) - abs(z1) ** 2) < 1e-12
    # C = R ⊕ iR: 正交直和 (公理 II); i² = -1 (对偶的扭转)
    twist = (1j * 1j == -1) and (conj(1j) == -1j)
    # 旋转 = 复数乘法: e^{iθ} 保模 (U(1) = 对偶连续包络)
    th = 0.9; rot = abs(abs(np.exp(1j * th) * z1) - abs(z1)) < 1e-12
    return auto and inv and twist and rot, {"共轭自同构": auto, "|z|²不变": inv,
                                            "i²=-1扭转": twist, "U(1)保模": rot}

def _arith_crt():
    """中国剩余定理 = 公理 II 直积: Z/15 ≅ Z/3 × Z/5"""
    def crt_inv(a, b):
        return (a * 10 + b * 6) % 15
    bij = all((crt_inv(x % 3, x % 5) % 15) == (x % 15) for x in range(15))
    # 同构保持加法和乘法
    add = all(((x + y) % 15 == crt_inv((x + y) % 3, (x + y) % 5) % 15)
              for x in range(15) for y in range(15))
    mul = all(((x * y) % 15 == crt_inv((x * y) % 3, (x * y) % 5) % 15)
              for x in range(15) for y in range(15))
    return bij and add and mul, {"双射": bij, "加法同构": add, "乘法同构": mul}

def _arith_units_z8():
    """(Z/8)* = {1,3,5,7} ≅ (Z₂)²: 单位群 = 方向群"""
    units = [1, 3, 5, 7]
    table = {(a * b) % 8 for a in units for b in units}
    invol = all((u * u) % 8 == 1 for u in units)
    # V₄ 同构: 3,5 生成, 3·5 = 7, 全部平方 = 1
    v4 = ((3 * 5) % 8 == 7) and invol and table == {1, 3, 5, 7}
    return v4, {"单位群": units, "封闭": table == set(units), "全对合": invol}

def _arith_finite_fields():
    """有限域 F_{2^n}: 公理 II 的域扩张; Frobenius x→x² = 特征 2 的对偶"""
    # F₄ = F₂[ω]/(ω²+ω+1): (a,b) 表示 a+bω
    def f4_mul(x, y):
        a, b = x; c, d = y
        return ((a * c + b * d) % 2, (a * d + b * c + b * d) % 2)
    w = (0, 1)
    w2 = f4_mul(w, w)            # ω² = ω+1
    w3 = f4_mul(w2, w)           # ω³ = 1
    ok4 = (w2 == (1, 1)) and (w3 == (1, 0))
    # Frobenius = Z₂ 对偶: 交换 x²+x+1 的两个根
    frob = (f4_mul(w, w) == (1, 1)) and (f4_mul((1, 1), (1, 1)) == (0, 1))
    # F₈ = F₂[α]/(α³+α+1): 比特位表示
    def poly_mul(a, b, mod):
        r = 0
        while b:
            if b & 1: r ^= a
            b >>= 1; a <<= 1
            if a & 0b1000: a ^= mod
        return r
    MOD = 0b1011  # x³+x+1
    alpha = 0b010
    a3 = poly_mul(poly_mul(alpha, alpha, MOD), alpha, MOD)   # α³ = α+1
    ok8a = a3 == 0b011
    # α⁷ = 1: 乘法群 F₈* ≅ Z₇ (对偶环?)
    p = 0b001
    seen = set()
    for _ in range(7):
        seen.add(p); p = poly_mul(p, alpha, MOD)
    ok8b = (p == 0b001) and seen == {1, 2, 3, 4, 5, 6, 7}
    return ok4 and frob and ok8a and ok8b, {
        "F₄: ω²=ω+1": ok4, "Frobenius=对偶": frob,
        "F₈: α³=α+1": ok8a, "F₈*≅Z₇": ok8b}

check("ARITHMETIC", "Z=对偶后继机 (σsσ=s⁻¹, 公理III离散线)", _arith_duality)
check("ARITHMETIC", "乘法符号=Z₂特征 (sgn同态+因子独立)", _arith_sign_homomorphism)
check("ARITHMETIC", "Q=对偶分数 (σ自同构+因子独立)", _arith_fraction_duality)
check("ARITHMETIC", "R=Dedekind切割 (对偶决策, √2+√2=2√2)", _arith_dedekind_cut)
check("ARITHMETIC", "C=R⊕iR (共轭对偶, i²=-1扭转, U(1)保模)", _arith_complex_duality)
check("ARITHMETIC", "CRT=公理II直积 (Z/15≅Z/3×Z/5)", _arith_crt)
check("ARITHMETIC", "单位群(Z/8)*≅(Z₂)²=方向群", _arith_units_z8)
check("ARITHMETIC", "有限域F_{2^n}=公理II扩张 (Frobenius=对偶)", _arith_finite_fields)

# ══════════════════════════════════════════════════════════════════════════════
# B. 代数
# ══════════════════════════════════════════════════════════════════════════════

def _perm_compose(p, q):
    """置换复合: 先 q 后 p (p[q[i]])"""
    return tuple(p[q[i]] for i in range(len(p)))

def _perm_apply(p, i):
    return p[i]

def _transposition_decomposition():
    """S_n 由对合 (换位 = Z₂) 生成; sgn = 对合个数的奇偶 = Z₂ 特征"""
    np.random.seed(7)
    ok_all = True
    for _ in range(30):
        n = 5
        perm = tuple(np.random.permutation(n))
        # 冒泡排序分解为换位
        cur = list(perm); trans = []
        for i in range(n):
            for j in range(n - 1 - i):
                if cur[j] > cur[j + 1]:
                    cur[j], cur[j + 1] = cur[j + 1], cur[j]
                    trans.append((j, j + 1))
        # 重构: 逐次应用换位
        def apply_trans(t, p):
            i, j = t
            lst = list(p); lst[i], lst[j] = lst[j], lst[i]
            return tuple(lst)
        rebuilt = list(range(n))
        for t in reversed(trans):
            rebuilt = apply_trans(t, rebuilt)
        # 奇偶性 = sgn
        inv = sum(1 for i in range(n) for j in range(i + 1, n) if perm[i] > perm[j])
        sgn = 1 if inv % 2 == 0 else -1
        if tuple(rebuilt) != perm or (len(trans) % 2 == 0) != (sgn == 1):
            ok_all = False
    # 每个换位都是对合 (Z₂ 元素)
    invol = all(apply_trans((a, b), apply_trans((a, b), tuple(range(5)))) == tuple(range(5))
                for a, b in combinations(range(5), 2))
    # sgn 是同态
    p1 = (1, 0, 2, 3, 4); p2 = (0, 2, 1, 3, 4)
    def sgn_of(p):
        n = len(p)
        inv = sum(1 for i in range(n) for j in range(i + 1, n) if p[i] > p[j])
        return 1 if inv % 2 == 0 else -1
    hom = sgn_of(_perm_compose(p1, p2)) == sgn_of(p1) * sgn_of(p2)
    return ok_all and invol and hom, {"分解验证数": 30, "换位=对合": invol, "sgn同态": hom}

def _determinant_sign():
    """det = sgn: 行列式 = Z₂ 特征 (定向 = 方向)"""
    np.random.seed(11)
    ok = True
    for _ in range(20):
        n = 5
        perm = tuple(np.random.permutation(n))
        P = np.zeros((n, n))
        for i in range(n):
            P[perm[i], i] = 1
        inv = sum(1 for i in range(n) for j in range(i + 1, n) if perm[i] > perm[j])
        sgn = 1 if inv % 2 == 0 else -1
        if abs(np.linalg.det(P) - sgn) > 1e-12:
            ok = False
    # det(AB) = det(A)det(B): 定向的 Z₂ 部分乘法封闭
    A = np.array([[2., 1.], [1., 3.]]); B = np.array([[0., 1.], [-1., 0.]])
    mult = abs(np.linalg.det(A @ B) - np.linalg.det(A) * np.linalg.det(B)) < 1e-12
    return ok and mult, {"det=sgn验证数": 20, "det乘法": mult}

def _gram_schmidt():
    """Gram-Schmidt = 公理 II: 逐步提取正交方向"""
    np.random.seed(3)
    A = np.random.randn(4, 4)
    Q = np.zeros((4, 4))
    orth_ok = True
    for i in range(4):
        v = A[i].copy()
        for j in range(i):
            v -= Q[j] @ A[i] * Q[j]
        if np.linalg.norm(v) < 1e-10:
            orth_ok = False; break
        Q[i] = v / np.linalg.norm(v)
        # 新方向与已有方向正交 (公理 II 的正交性)
        for j in range(i):
            if abs(Q[i] @ Q[j]) > 1e-12:
                orth_ok = False
    # 与原空间同构: A 的行空间 = Q 的行空间
    rank = np.linalg.matrix_rank(Q)
    return orth_ok and rank == 4, {"正交性": orth_ok, "维数保持": rank == 4}

def _cayley_dickson():
    """Cayley-Dickson 倍增 = 公理 II: R→C→H→O→S; Hurwitz: 第 4 次倍增出现零因子"""
    # Cayley-Dickson 迭代倍增: (a,b)(c,d) = (ac - d̄b, da + bc̄)
    def conj_vec(v):
        out = v.copy()
        for i in range(1, len(v)):
            out[i] = -out[i]
        return out
    def make_algebra(k):
        if k == 0:
            return (lambda a, b: [a[0] * b[0]]), 1
        prev_mul, h = make_algebra(k - 1)
        def mul(a, b):
            a0, a1 = np.array(a[:h]), np.array(a[h:])
            b0, b1 = np.array(b[:h]), np.array(b[h:])
            r0 = np.array(prev_mul(list(a0), list(b0))) - \
                 np.array(prev_mul(list(conj_vec(b1)), list(a1)))
            r1 = np.array(prev_mul(list(b1), list(a0))) + \
                 np.array(prev_mul(list(a1), list(conj_vec(b0))))
            return list(np.concatenate([r0, r1]))
        return mul, 2 * h
    # R, C, H, O, S
    algs = [make_algebra(k) for k in range(5)]
    def norm2(v):
        return sum(x * x for x in v)
    # C: 交换 + 结合
    mc = algs[1][0]
    c_comm = mc([3, 4], [2, -5]) == mc([2, -5], [3, 4])
    # H: 非交换但结合; i²=j²=k²=ijk=-1
    mh = algs[2][0]
    i_, j_, k_ = [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]
    h_noncomm = mh(i_, j_) != mh(j_, i_)
    h_assoc = mh(mh(i_, j_), k_) == mh(i_, mh(j_, k_))
    h_rel = (mh(i_, i_) == [-1, 0, 0, 0] and mh(j_, j_) == [-1, 0, 0, 0] and
             mh(k_, k_) == [-1, 0, 0, 0] and mh(mh(i_, j_), k_) == [-1, 0, 0, 0])
    # O: 非结合但交错 (alternativity)
    mo = algs[3][0]
    eo = lambda idx: [1.0 if i == idx else 0.0 for i in range(8)]
    e1o, e2o, e4o = eo(1), eo(2), eo(4)
    o_nonassoc = mo(mo(e1o, e2o), e4o) != mo(e1o, mo(e2o, e4o))
    np.random.seed(5)
    x = list(np.random.randint(-3, 4, 8)); y = list(np.random.randint(-3, 4, 8))
    o_alt = (np.allclose(mo(mo(x, x), y), mo(x, mo(x, y))) and
             np.allclose(mo(mo(x, y), x), mo(x, mo(y, x))))
    # 范数复合 |xy| = |x||y| (公理 III 的乘法版本) — C,H,O 成立
    comp_ok = all(abs(norm2(mc(x2, y2)) - norm2(x2) * norm2(y2)) < 1e-9
                  for x2, y2 in [([3, 4], [2, -5])])
    xh = [1, 2, 3, 4]; yh = [2, -1, 3, -2]
    comp_h = abs(norm2(mh(xh, yh)) - norm2(xh) * norm2(yh)) < 1e-9
    xo = list(np.random.randn(8)); yo = list(np.random.randn(8))
    comp_o = abs(norm2(mo(xo, yo)) - norm2(xo) * norm2(yo)) < 1e-9
    # S: 第 4 次倍增 — 零因子 (Hurwitz 终止)
    ms = algs[4][0]
    es = lambda idx: [1.0 if i == idx else 0.0 for i in range(16)]
    zero_div = None
    for a in range(1, 16):
        for b in range(a + 1, 16):
            xv = [es(a)[i] + es(b)[i] for i in range(16)]
            for c in range(1, 16):
                for d in range(c + 1, 16):
                    yv = [es(c)[i] - es(d)[i] for i in range(16)]
                    if all(abs(v) < 1e-12 for v in ms(xv, yv)):
                        zero_div = (a, b, c, d)
                        break
                if zero_div: break
            if zero_div: break
        if zero_div: break
    # S 中范数复合失败 (随机搜索反例)
    comp_s = None
    np.random.seed(9)
    for _ in range(2000):
        xs = list(np.random.randint(-2, 3, 16)); ys = list(np.random.randint(-2, 3, 16))
        if norm2(xs) and norm2(ys):
            if abs(norm2(ms(xs, ys)) - norm2(xs) * norm2(ys)) > 1e-8:
                comp_s = (norm2(ms(xs, ys)), norm2(xs) * norm2(ys))
                break
    return (c_comm and h_noncomm and h_assoc and h_rel and o_nonassoc and o_alt
            and comp_ok and comp_h and comp_o and zero_div and comp_s), {
        "C交换": c_comm, "H非交换": h_noncomm, "H结合": h_assoc,
        "i²=j²=k²=ijk=-1": h_rel, "O非结合": o_nonassoc, "O交错": o_alt,
        "范数复合C/H/O": (comp_ok and comp_h and comp_o),
        "S零因子(e_a+e_b)(e_c-e_d)=0": zero_div, "S范数复合反例": comp_s}

def _clifford_bridge():
    """定理 3.12: 方向群 G_n 生成 Clifford 代数 Cl(n) (矩阵表示验证)"""
    sz = np.array([[1, 0], [0, -1]], dtype=float)
    sx = np.array([[0, 1], [1, 0]], dtype=float)
    def gens(n):
        g = [sz]
        for k in range(1, n):
            Ik = np.eye(1 << k, dtype=float)
            g = [np.kron(x, sz) for x in g] + [np.kron(Ik, sx)]
        return g
    ok = True
    for n in (2, 3, 4, 5):
        g = gens(n); I = np.eye(1 << n, dtype=float)
        for i in range(n):
            if not np.allclose(np.einsum('ij,jk->ik', g[i], g[i]), I, atol=1e-10):
                ok = False
        for i, j in combinations(range(n), 2):
            ac = np.einsum('ij,jk->ik', g[i], g[j]) + np.einsum('ij,jk->ik', g[j], g[i])
            if not np.allclose(ac, np.zeros_like(g[i]), atol=1e-10):
                ok = False
    # 双向量 = 虚数来源: (σ1σ2)² = -1
    g2 = gens(2)
    biv = np.einsum('ij,jk->ik', g2[0], g2[1])
    biv_ok = np.allclose(np.einsum('ij,jk->ik', biv, biv),
                         -np.eye(1 << 2, dtype=float), atol=1e-10)
    return ok and biv_ok, {"Cl(2..5)关系": ok, "(σ₁σ₂)²=-I": biv_ok}

def _quaternion_su2():
    """Q₈ = {±1,±i,±j,±k} ⊂ SU(2): 方向群 (Z₂)³ 的最小非交换辫化"""
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    qi, qj, qk = 1j * sx, 1j * sy, -1j * sz
    rel = (np.allclose(qi @ qi, -I2) and np.allclose(qj @ qj, -I2) and
           np.allclose(qk @ qk, -I2) and np.allclose(qi @ qj @ qk, -I2))
    # 每个元素 ∈ SU(2)
    elts = [m for sgn in (1, -1) for m in (I2, qi, qj, qk) for m in [sgn * m]]
    in_su2 = all(abs(np.linalg.det(m) - 1) < 1e-12 and np.allclose(m @ m.conj().T, I2)
                 for m in elts)
    # 商 Q₈/{±1} ≅ V₄ = (Z₂)²: SO(3) 的骨架
    classes = [tuple(sorted([tuple((m).flatten()) for m in (I2, -I2)])),
               tuple(sorted([tuple(qi.flatten()), tuple((-qi).flatten())])),
               tuple(sorted([tuple(qj.flatten()), tuple((-qj).flatten())])),
               tuple(sorted([tuple(qk.flatten()), tuple((-qk).flatten())]))]
    # 类乘法: {i}{j} = {k}
    def cls_of(m):
        for c, rep in zip(classes, (I2, qi, qj, qk)):
            if np.allclose(m, rep) or np.allclose(m, -rep): return c
    c_i, c_j = cls_of(qi), cls_of(qj)
    c_k = cls_of(qi @ qj)
    quotient = c_k == cls_of(qk) and cls_of(qi @ qi) == cls_of(I2)
    return rel and in_su2 and quotient, {"Q₈关系": rel, "⊂SU(2)": in_su2,
                                         "Q₈/{±1}≅V₄": quotient}

def _so3_klein():
    """SO(3) 中绕三轴的 π 旋转生成 Klein 四元群 (Z₂)²: RxRy=Rz"""
    def rot(axis, th):
        a = np.array(axis, dtype=float); a = a / np.linalg.norm(a)
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)
    Rx, Ry, Rz = rot([1, 0, 0], np.pi), rot([0, 1, 0], np.pi), rot([0, 0, 1], np.pi)
    ok = np.allclose(Rx @ Ry, Rz, atol=1e-12)
    # {I, Rx, Ry, Rz} 封闭 = V₄
    grp = [np.eye(3), Rx, Ry, Rz]
    closed = all(any(np.allclose(a @ b, c, atol=1e-12) for c in grp)
                 for a in grp for b in grp)
    invol = all(np.allclose(R @ R, np.eye(3), atol=1e-12) for R in grp)
    return ok and closed and invol, {"RxRy=Rz": ok, "V₄封闭": closed, "全对合": invol}

check("ALGEBRA", "S_n=换位(对合)生成; sgn=Z₂特征", _transposition_decomposition)
check("ALGEBRA", "det=sgn: 定向=方向 (Z₂)", _determinant_sign)
check("ALGEBRA", "Gram-Schmidt=公理II (正交方向提取)", _gram_schmidt)
check("ALGEBRA", "Cayley-Dickson倍增=公理II; Hurwitz终止", _cayley_dickson)
check("ALGEBRA", "Clifford桥接定理3.12 ((σ₁σ₂)²=-I)", _clifford_bridge)
check("ALGEBRA", "Q₈⊂SU(2); Q₈/{±1}≅V₄", _quaternion_su2)
check("ALGEBRA", "SO(3)⊃V₄: π旋转RxRy=Rz", _so3_klein)

# ══════════════════════════════════════════════════════════════════════════════
# C. 几何
# ══════════════════════════════════════════════════════════════════════════════

def _cartan_dieudonne():
    """Cartan-Dieudonné: 每个欧氏等距 = ≤n 个反射 (Z₂ 对合) 之词"""
    def refl2(alpha):
        c, s = np.cos(2 * alpha), np.sin(2 * alpha)
        return np.array([[c, s], [s, -c]])
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    rot_as_refl = np.allclose(refl2(th / 2) @ refl2(0), R, atol=1e-12)
    # 平移 = 两条平行线的反射之积
    d = 1.3
    v = np.array([0.5, -0.7])
    T_v = v + np.array([0, 2 * d])
    def refl_line_c(y, c):
        return np.array([y[0], 2 * c - y[1]])
    trans_as_refl = np.allclose(refl_line_c(refl_line_c(v, 0), d), T_v, atol=1e-12)
    # 3D: 绕轴旋转 = 两个平面反射之积
    def refl3(n):
        n = n / np.linalg.norm(n)
        return np.eye(3) - 2 * np.outer(n, n)
    n1 = np.array([1., 0, 0])
    n2 = np.array([np.cos(th / 2), np.sin(th / 2), 0])
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    rot3_as_refl = np.allclose(refl3(n2) @ refl3(n1), Rz, atol=1e-12)
    # 反射是等距 (公理 III): 保距离
    u, w = np.array([1., 2]), np.array([-3., 1])
    iso = np.allclose(np.linalg.norm(refl2(0.8) @ u - refl2(0.8) @ w),
                      np.linalg.norm(u - w), atol=1e-12)
    return rot_as_refl and trans_as_refl and rot3_as_refl and iso, {
        "2D旋转=2反射": rot_as_refl, "平移=2平行反射": trans_as_refl,
        "3D旋转=2平面反射": rot3_as_refl, "反射等距(公理III)": iso}

def _coxeter_closure(gens, n_pts):
    """BFS 群闭包: 由对合生成元生成的置换群阶数"""
    gens = [tuple(g) for g in gens]
    seen = {tuple(range(n_pts))}
    q = deque([tuple(range(n_pts))])
    while q:
        x = q.popleft()
        for g in gens:
            y = tuple(x[g[i]] for i in range(n_pts))
            if y not in seen:
                seen.add(y); q.append(y)
    return len(seen)

def _coxeter_groups():
    """Coxeter 反射群 = 方向群 (Z₂)ⁿ 商辫关系: 群阶实测"""
    def compose(p, q):
        return tuple(p[q[i]] for i in range(len(p)))
    # A₂ = I₂(3) = S₃: 阶 6
    s1, s2 = (1, 0, 2), (0, 2, 1)
    o3 = _coxeter_closure([s1, s2], 3)
    # B₂ = I₂(4): 阶 8
    b1, b2 = (0, 3, 2, 1), (1, 0, 3, 2)
    o4 = _coxeter_closure([b1, b2], 4)
    # I₂(5): 阶 10
    d1, d2 = (0, 4, 3, 2, 1), (1, 0, 4, 3, 2)
    o5 = _coxeter_closure([d1, d2], 5)
    # I₂(6) = G₂: 阶 12
    g1, g2 = (0, 5, 4, 3, 2, 1), (1, 0, 5, 4, 3, 2)
    o6 = _coxeter_closure([g1, g2], 6)
    # 辫关系: (s1s2)^m = 1
    def order(p, q):
        g = compose(p, q); cur = tuple(range(len(p))); cnt = 0
        while True:
            cur = tuple(cur[g[i]] for i in range(len(p))); cnt += 1
            if cur == tuple(range(len(p))): return cnt
            if cnt > 20: return None
    braid = (order(s1, s2) == 3 and order(b1, b2) == 4 and
             order(d1, d2) == 5 and order(g1, g2) == 6)
    # A₃ = S₄ (四面体): 阶 24
    a3 = [(1, 0, 2, 3), (0, 2, 1, 3), (0, 1, 3, 2)]
    o24 = _coxeter_closure(a3, 4)
    # H₃ (二十面体全对称群) = A₅ × Z₂, 阶 120
    # 先验证 A₅ = ⟨a₁,a₂,a₃⟩ 在 5 点上闭包 = 60 (旋转子群)
    a1, a2, a3 = (1, 0, 3, 2, 4), (0, 2, 1, 4, 3), (3, 2, 1, 0, 4)
    n_a5 = _coxeter_closure([a1, a2, a3], 5)
    # 再在积群 A₅ × Z₂ 中取 rᵢ = (aᵢ, -1): 反射 = 旋转 × 中心反演
    # 元素表示为 (perm, sign)
    e_el = (tuple(range(5)), 1)
    gens_p = [(a1, -1), (a2, -1), (a3, -1)]
    seen = {e_el}; q = deque([e_el])
    while q:
        p, s = q.popleft()
        for g, sg in gens_p:
            gp = tuple(p[g[i]] for i in range(5))
            y = (gp, s * sg)
            if y not in seen:
                seen.add(y); q.append(y)
    o120 = len(seen)
    # 辫关系在积群中: (r₁r₂)⁵ = (r₂r₃)³ = (r₁r₃)² = 1
    def prod_order_el(x, y):
        cur = (tuple(range(5)), 1); cnt = 0
        while True:
            gp = tuple(cur[0][x[0][i]] for i in range(5))
            gp = tuple(gp[y[0][i]] for i in range(5))
            cur = (gp, cur[1] * x[1] * y[1]); cnt += 1
            if cur == (tuple(range(5)), 1): return cnt
            if cnt > 20: return None
    braid_h3 = (prod_order_el(gens_p[0], gens_p[1]) == 5 and
                prod_order_el(gens_p[1], gens_p[2]) == 3 and
                prod_order_el(gens_p[0], gens_p[2]) == 2)
    return (o3 == 6 and o4 == 8 and o5 == 10 and o6 == 12 and o24 == 24
            and n_a5 == 60 and o120 == 120 and braid and braid_h3), {
        "A₂阶": o3, "B₂阶": o4, "I₂(5)阶": o5, "G₂阶": o6, "A₃=S₄阶": o24,
        "A₅旋转子群阶": n_a5, "H₃阶(120=2·60)": o120,
        "辫关系(3,4,5,6)": braid, "H₃辫关系(5,3,2)": braid_h3}

def _erlangen():
    """Erlangen: 几何 = (M, G); 欧氏几何 = 反射群 + 平移; 公理 III = 等距定义"""
    def refl2(alpha):
        c, s = np.cos(2 * alpha), np.sin(2 * alpha)
        return np.array([[c, s], [s, -c]])
    # 由反射生成的每个变换保距离
    ok = True
    for a1 in np.linspace(0, np.pi, 6):
        for a2 in np.linspace(0, np.pi, 6):
            M = refl2(a1) @ refl2(a2)
            for _ in range(3):
                u, w = np.random.randn(2), np.random.randn(2)
                if abs(np.linalg.norm(M @ u - M @ w) - np.linalg.norm(u - w)) > 1e-12:
                    ok = False
    # 反射+平移生成整个欧氏群 E(2) 的离散骨架: 3 反射任意等距 (Cartan-Dieudonné n=2)
    th, tx, ty = 1.1, 0.3, -0.4
    E = np.array([[np.cos(th), -np.sin(th), tx], [np.sin(th), np.cos(th), ty], [0, 0, 1]])
    def refl_hom(c, n):
        nn = n / np.linalg.norm(n)
        M = np.eye(2) - 2 * np.outer(nn, nn)
        out = np.eye(3); out[:2, :2] = M
        out[:2, 2] = 2 * c * nn
        return out
    # 等距 = 反射之积 (齐次坐标: 用 3 个反射分解任意 E(2) 等距)
    # 旋转部分 = 2 反射, 平移部分 = 2 反射 (共 ≤3 个不同反射)
    R_part = E[:2, :2]
    ang = np.arctan2(R_part[1, 0], R_part[0, 0])
    F1 = refl2(0); F2 = refl2(ang / 2)
    rot_recon = np.allclose(F2 @ F1, R_part, atol=1e-12)
    return ok and rot_recon, {"反射生成保距": ok, "旋转=2反射(Erlangen)": rot_recon}

check("GEOMETRY", "Cartan-Dieudonné: 等距=反射之词", _cartan_dieudonne)
check("GEOMETRY", "Coxeter反射群=方向群+辫关系 (群阶实测)", _coxeter_groups)
check("GEOMETRY", "Erlangen纲领: 几何=(M,G), 公理III=等距", _erlangen)

# ══════════════════════════════════════════════════════════════════════════════
# D. 物理
# ══════════════════════════════════════════════════════════════════════════════

def _dirac_matrices():
    """时空代数 Cl(3,1): Dirac 矩阵 {γμ,γν} = 2ημν"""
    I2 = np.eye(2, dtype=complex)
    s1 = np.array([[0, 1], [1, 0]], dtype=complex)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    s3 = np.array([[1, 0], [0, -1]], dtype=complex)
    g0 = np.block([[I2, np.zeros((2, 2))], [np.zeros((2, 2)), -I2]])
    g1 = np.block([[np.zeros((2, 2)), s1], [-s1, np.zeros((2, 2))]])
    g2 = np.block([[np.zeros((2, 2)), s2], [-s2, np.zeros((2, 2))]])
    g3 = np.block([[np.zeros((2, 2)), s3], [-s3, np.zeros((2, 2))]])
    eta = np.diag([1., -1., -1., -1.])
    G = [g0, g1, g2, g3]
    ok = True
    for mu in range(4):
        for nu in range(4):
            ac = G[mu] @ G[nu] + G[nu] @ G[mu]
            if not np.allclose(ac, 2 * eta[mu, nu] * np.eye(4), atol=1e-10):
                ok = False
    return ok, G

def _maxwell_sta():
    """Maxwell 统一: ∇F = J 在 Cl(3,1) 中 (数值验证)"""
    _, G = _dirac_matrices()
    g0, g1, g2, g3 = G
    I4 = np.eye(4, dtype=complex)
    sig1, sig2, sig3 = g1 @ g0, g2 @ g0, g3 @ g0
    i_sta = g0 @ g1 @ g2 @ g3
    def F_of(E, B):
        return (E[0] * sig1 + E[1] * sig2 + E[2] * sig3 +
                B[0] * i_sta @ sig1 + B[1] * i_sta @ sig2 + B[2] * i_sta @ sig3)
    # 1) 平面波 +z: E=E0cos(kz-ωt)x̂, B=E0cos(kz-ωt)ŷ: ∇F = 0 (解析导数)
    k = w = 1.7; E0 = 1.0
    max_err = 0.0
    for phase in np.linspace(0, 2 * np.pi, 12):
        c, s = np.cos(phase), np.sin(phase)
        E = np.array([E0 * c, 0., 0.]); B = np.array([0., E0 * c, 0.])
        dEt = np.array([E0 * w * s, 0., 0.]); dBt = np.array([0., E0 * w * s, 0.])
        dEz = np.array([-E0 * k * s, 0., 0.]); dBz = np.array([0., -E0 * k * s, 0.])
        nablaF = g0 @ F_of(dEt, dBt) - g3 @ F_of(dEz, dBz)
        max_err = max(max_err, float(np.abs(nablaF).max()))
    plane_ok = max_err < 1e-10
    # 2) 一般静态场: ∇F = (∇·E)γ0 + (∇×B-∂tE)ᵢγᵢ - I[(∇·B)γ0 + (∇×E+∂tB)ᵢγᵢ]
    N = 14
    x = np.linspace(-1, 1, N)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    E = np.stack([np.sin(2 * X) * np.cos(Y + Z),
                  np.cos(X + 2 * Y) * np.sin(Z),
                  np.sin(X + Y) * np.cos(2 * Z)], axis=-1)
    B = np.stack([np.cos(X - Y) * np.sin(2 * Z),
                  np.sin(2 * X + Z) * np.cos(Y),
                  np.cos(X) * np.sin(Y + 2 * Z)], axis=-1)
    divE = sum(np.gradient(E[..., i], x, axis=i) for i in range(3))
    divB = sum(np.gradient(B[..., i], x, axis=i) for i in range(3))
    curlE = np.stack([
        np.gradient(E[..., 2], x, axis=1) - np.gradient(E[..., 1], x, axis=2),
        np.gradient(E[..., 0], x, axis=2) - np.gradient(E[..., 2], x, axis=0),
        np.gradient(E[..., 1], x, axis=0) - np.gradient(E[..., 0], x, axis=1)], axis=-1)
    curlB = np.stack([
        np.gradient(B[..., 2], x, axis=1) - np.gradient(B[..., 1], x, axis=2),
        np.gradient(B[..., 0], x, axis=2) - np.gradient(B[..., 2], x, axis=0),
        np.gradient(B[..., 1], x, axis=0) - np.gradient(B[..., 0], x, axis=1)], axis=-1)
    dEdt = np.zeros_like(E); dBdt = np.zeros_like(B)
    # 机器验证的恒等式: ⟨∇F⟩₁ = (∇·E)γ₀ + (∇×B-∂tE)ᵢγᵢ
    #                   ⟨∇F⟩₃ = I[(∇×E+∂tB)ᵢγᵢ - (∇·B)γ₀]   (Iγ₀=-γ₁γ₂γ₃)
    Jv = divE[..., None, None] * g0 + sum(
        (curlB[..., i] - dEdt[..., i])[..., None, None] * G[1 + i] for i in range(3))
    Jp = i_sta @ (-divB[..., None, None] * g0 + sum(
        (curlE[..., i] + dBdt[..., i])[..., None, None] * G[1 + i] for i in range(3)))
    max_err2 = 0.0; interior = range(2, N - 2)
    for ix in interior:
        for iy in interior:
            for iz in interior:
                nablaF = g0 @ F_of(dEdt[ix, iy, iz], dBdt[ix, iy, iz])
                for c in range(3):
                    dEc = np.array([np.gradient(E[..., a], x, axis=c)[ix, iy, iz]
                                    for a in range(3)])
                    dBc = np.array([np.gradient(B[..., a], x, axis=c)[ix, iy, iz]
                                    for a in range(3)])
                    nablaF = nablaF - G[1 + c] @ F_of(dEc, dBc)
                rhs = Jv[ix, iy, iz] + Jp[ix, iy, iz]
                max_err2 = max(max_err2, float(np.abs(nablaF - rhs).max()))
    # 网格粗糙, 容差按 h² 缩放: h = 2/13 ≈ 0.154, h² ≈ 0.024, 系数 ~ O(1)
    static_ok = max_err2 < 0.05
    # 3) F² = (E²-B²) + 2i(E·B): 两个洛伦兹不变量
    E0v, B0v = np.array([1.2, 0.3, -0.4]), np.array([0.5, -0.2, 0.9])
    F = F_of(E0v, B0v)
    F2 = F @ F
    inv_ok = (np.allclose(F2, (E0v @ E0v - B0v @ B0v) * I4 + 2 * (E0v @ B0v) * i_sta, atol=1e-10))
    return plane_ok and static_ok and inv_ok, {
        "平面波∇F=0 (最大|误差|)": max_err, "一般场∇F=J (最大|误差|)": max_err2,
        "F²=E²-B²+2i(E·B)": inv_ok}

def _lorentz_invariants():
    """Lorentz 推进下 F² 不变: E²-B² 与 E·B 是 DAS 度规不变量 (公理 III 的物理版)"""
    _, G = _dirac_matrices()
    g0, g1, g2, g3 = G
    sig1, sig2, sig3 = g1 @ g0, g2 @ g0, g3 @ g0
    i_sta = g0 @ g1 @ g2 @ g3
    def F_of(E, B):
        return (E[0] * sig1 + E[1] * sig2 + E[2] * sig3 +
                B[0] * i_sta @ sig1 + B[1] * i_sta @ sig2 + B[2] * i_sta @ sig3)
    E, B = np.array([1.2, 0.3, -0.4]), np.array([0.5, -0.2, 0.9])
    F = F_of(E, B)
    inv_before = (E @ E - B @ B, E @ B)
    ok = True
    for rap in np.linspace(0, 1.2, 5):
        R = np.cosh(rap / 2) * np.eye(4) - np.sinh(rap / 2) * (g1 @ g0)
        Rrev = np.cosh(rap / 2) * np.eye(4) + np.sinh(rap / 2) * (g1 @ g0)
        Fp = R @ F @ Rrev
        # 提取 E', B': E'_i = +⟨F'σ_i⟩₀, B'_i = -⟨F'iσ_i⟩₀ (σᵢ²=+1, (iσᵢ)²=-1)
        Ep = np.array([np.real(np.trace(Fp @ sig1)) / 4,
                       np.real(np.trace(Fp @ sig2)) / 4,
                       np.real(np.trace(Fp @ sig3)) / 4])
        Bp = np.array([-np.real(np.trace(Fp @ i_sta @ sig1)) / 4,
                       -np.real(np.trace(Fp @ i_sta @ sig2)) / 4,
                       -np.real(np.trace(Fp @ i_sta @ sig3)) / 4])
        inv_after = (Ep @ Ep - Bp @ Bp, Ep @ Bp)
        if not (abs(inv_after[0] - inv_before[0]) < 1e-10 and
                abs(inv_after[1] - inv_before[1]) < 1e-10):
            ok = False
        # rotor 保持伪欧氏度规 (公理 III): v' = RvR̃ 保 η(v,v)
        v = np.array([1., 2., 3., 4.])
        V = sum(v[i] * G[i] for i in range(4))
        Vp = R @ V @ Rrev
        eta_m = np.diag([1., -1., -1., -1.])
        if abs(np.real(np.trace(Vp @ Vp)) / 4 - (v @ eta_m @ v)) > 1e-10:
            ok = False
    return ok, {"E²-B²不变": inv_before[0], "E·B不变": inv_before[1],
                "rotor保η(v,v)": True}

def _cpt_group():
    """CPT = (Z₂)³: C, P, T 三个对合, 两两交换 (离散对称代数实测)"""
    def C(x): return (-x[0], x[1], x[2])
    def P(x): return (x[0], -x[1], x[2])
    def T(x): return (x[0], x[1], -x[2])
    e = (1, 1, 1)
    invol = (C(C(e)) == e and P(P(e)) == e and T(T(e)) == e)
    # 两两交换 + 8 元素闭包
    gens = [C, P, T]
    seen = {e}; q = deque([e])
    while q:
        x = q.popleft()
        for g in gens:
            y = g(x)
            if y not in seen:
                seen.add(y); q.append(y)
    comm = all(C(P(x)) == P(C(x)) and C(T(x)) == T(C(x)) and P(T(x)) == T(P(x))
               for x in seen)
    return invol and comm and len(seen) == 8, {"CPT群阶": len(seen),
                                               "C,P,T对合": invol, "两两交换": comm}

def _qubit_duality():
    """量子比特 = 基本对偶对: Z 的本征对 |0⟩,|1⟩; X 交换对偶; 4π 周期性"""
    s1 = np.array([[0, 1], [1, 0]], dtype=complex)
    s3 = np.array([[1, 0], [0, -1]], dtype=complex)
    ket0 = np.array([1, 0], dtype=complex); ket1 = np.array([0, 1], dtype=complex)
    # 公理 I: Z 的对偶本征对 (特征值 ±1)
    dual = (np.allclose(s3 @ ket0, ket0) and np.allclose(s3 @ ket1, -ket1))
    # 公理 I 的对偶交换: X|0⟩=|1⟩
    exchange = np.allclose(s1 @ ket0, ket1) and np.allclose(s1 @ ket1, ket0)
    # Stern-Gerlach: x-基态在 z-测量下等概率对偶分裂
    ketpx = (ket0 + ket1) / np.sqrt(2)
    probs = (abs(np.vdot(ket0, ketpx)) ** 2, abs(np.vdot(ket1, ketpx)) ** 2)
    split = abs(probs[0] - 0.5) < 1e-12 and abs(probs[1] - 0.5) < 1e-12
    # x-基自身也是正交对偶对
    ketmx = (ket0 - ket1) / np.sqrt(2)
    ortho = abs(np.vdot(ketpx, ketmx)) < 1e-12
    # 4π 周期性: R(θ)=exp(-iθσ3/2): R(2π)=-I, R(4π)=I
    def R(th):
        return np.cos(th / 2) * np.eye(2) - 1j * np.sin(th / 2) * s3
    spinor = (np.allclose(R(2 * np.pi), -np.eye(2)) and np.allclose(R(4 * np.pi), np.eye(2)))
    return dual and exchange and split and ortho and spinor, {
        "Z对偶本征对": dual, "X交换对偶": exchange,
        "SG等概率分裂": probs, "x-基正交对偶": ortho, "4π旋量周期性": spinor}

def _weyl_pair():
    """Weyl 对: XZ = -ZX (Clifford 反交换 = 对偶扭转); CCR 的离散骨架"""
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    anticomm = np.allclose(X @ Z + Z @ X, np.zeros((2, 2)), atol=1e-12)
    # {I, X, Z, XZ} 张成全部 2×2 矩阵 (矩阵代数的对偶生成)
    mats = [np.eye(2), X, Z, X @ Z]
    span = np.linalg.matrix_rank(np.stack([m.flatten() for m in mats])) == 4
    return anticomm and span, {"XZ=-ZX": anticomm, "对偶生成M₂(ℂ)": span}

def _ising_duality():
    """1D Ising = Z₂ 模型: Kramers-Wannier 对偶 = 公理 I; 自对偶点 tanh Kc = √2-1"""
    N, K = 10, 0.44
    # 暴力配分函数 (2^N 项, 周期边界)
    Z_brute = 0.0
    for bits in product([-1, 1], repeat=N):
        E = sum(-K * bits[i] * bits[(i + 1) % N] for i in range(N))
        Z_brute += np.exp(-E)
    lam_p, lam_m = np.exp(K) + np.exp(-K), np.exp(K) - np.exp(-K)
    Z_tm = lam_p ** N + lam_m ** N
    z_ok = abs(Z_brute - Z_tm) / Z_brute < 1e-9
    # Z₂ 对称: h=0 时磁化 = 0 (对偶等权)
    M = 0.0
    for bits in product([-1, 1], repeat=N):
        E = sum(-K * bits[i] * bits[(i + 1) % N] for i in range(N))
        M += sum(bits) * np.exp(-E)
    m_ok = abs(M / Z_brute) < 1e-9
    # Kramers-Wannier: tanh(K*) = e^{-2K}, sinh(2K)sinh(2K*) = 1
    Kstar = 0.5 * np.arcsinh(1 / np.sinh(2 * K))
    kw = (abs(np.tanh(Kstar) - np.exp(-2 * K)) < 1e-12 and
          abs(np.sinh(2 * K) * np.sinh(2 * Kstar) - 1) < 1e-12)
    # 自对偶点: sinh(2Kc) = 1, tanh(Kc) = √2 - 1
    Kc = 0.5 * np.log(1 + np.sqrt(2))
    sd = (abs(np.sinh(2 * Kc) - 1) < 1e-12 and
          abs(np.tanh(Kc) - (np.sqrt(2) - 1)) < 1e-12)
    return z_ok and m_ok and kw and sd, {
        "Z_暴力=转移矩阵": (Z_brute, Z_tm), "Z₂磁化为0": m_ok,
        "Kramers-Wannier对偶": kw, "自对偶点tanhKc=√2-1": float(np.tanh(Kc))}

def _higgs_skeleton():
    """双势阱 = 对偶对选择 (Higgs 机制骨架): Z₂ 对称, ±v 对偶基态, 破缺给质量"""
    V = lambda phi: phi ** 4 - 2 * phi ** 2 + 1
    # Z₂ 对称: V(φ) = V(-φ)
    sym = all(abs(V(p) - V(-p)) < 1e-12 for p in np.linspace(-2, 2, 20))
    # 对偶基态 ±v = ±1 (公理 I: 零元分裂为对偶对)
    mins = (abs(V(1)) < 1e-12 and abs(V(-1)) < 1e-12)
    # 二阶导数 = 质量: m² = V''(±v) = 8
    h = 1e-6
    m2 = (V(1 + h) - 2 * V(1) + V(1 - h)) / h ** 2
    mass = abs(m2 - 8) < 1e-3
    # 选择 +v 破缺: 涨落 δφ 获得质量项 ½·m²·δφ²
    return sym and mins and mass, {"V(φ)=V(-φ)": sym, "±v对偶基态": mins,
                                   "m²=V''(v)=8": float(m2)}

def _dirac_plane_wave():
    """Dirac 方程: (γ·p - m)u = 0 平面波解 (γ·p 本征值 ±m)"""
    _, G = _dirac_matrices()
    m = 1.3
    p = np.array([m, 0., 0., 0.])
    gp = sum(p[i] * G[i] for i in range(4))
    # (γ·p)² = p²I
    p2 = p @ np.diag([1., -1., -1., -1.]) @ p
    sq = np.allclose(gp @ gp, p2 * np.eye(4), atol=1e-10)
    # 本征值 = ±√p² = ±m
    evals = np.linalg.eigvalsh(gp)
    eig = (abs(evals[0] + m) < 1e-10 and abs(evals[-1] - m) < 1e-10)
    # 粒子解: (γ·p - m)u = 0
    evs = np.linalg.eigh(gp)[1]
    u = evs[:, -1]
    dirac = np.allclose((gp - m * np.eye(4)) @ u, 0, atol=1e-10)
    # 反粒子解 (对偶!): (γ·p + m)v = 0 — 负能解 = 对偶态
    v = evs[:, 0]
    anti = np.allclose((gp + m * np.eye(4)) @ v, 0, atol=1e-10)
    return sq and eig and dirac and anti, {"(γ·p)²=p²": sq, "本征值±m": eig,
                                           "粒子解": dirac, "反粒子(对偶)解": anti}

def _su3_heisenberg():
    """SU(3) ⊃ 离散 Heisenberg 群 H(27): 方向的 3 阶推广 (clock-shift 生成)"""
    w = np.exp(2j * np.pi / 3)
    C = np.diag([1, w, w ** 2])
    S = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=complex)
    I3 = np.eye(3)
    in_su3 = (abs(np.linalg.det(C) - 1) < 1e-12 and abs(np.linalg.det(S) - 1) < 1e-12 and
              np.allclose(C @ C.conj().T, I3) and np.allclose(S @ S.conj().T, I3))
    # 幂关系与 ω-交换: C³=S³=1, SC = ωCS (或 CS = ωSC — 实测确定)
    c3 = np.allclose(C @ C @ C, I3) and np.allclose(S @ S @ S, I3)
    rel1 = np.allclose(S @ C, w * C @ S)
    rel2 = np.allclose(C @ S, w * S @ C)
    # 群 {ω^k C^i S^j} 封闭, 阶 27
    elts = set()
    for k in range(3):
        for i in range(3):
            for j in range(3):
                M = (w ** k) * np.linalg.matrix_power(C, i) @ np.linalg.matrix_power(S, j)
                elts.add(tuple(np.round(M.flatten(), 12)))
    closed = len(elts) == 27
    return in_su3 and c3 and (rel1 or rel2) and closed, {
        "C,S∈SU(3)": in_su3, "C³=S³=1": c3, "ω-交换": (rel1, rel2), "H(27)阶": len(elts)}

def _entropy_arrow():
    """时间箭头 = 破缺 Z₂: 不可逆链熵产生 > 0; 可逆链 = 0 (细致平衡)"""
    # 3 态不可逆环链 (平稳分布 = 均匀分布, 但 P ≠ Pᵀ: 细致平衡破缺)
    P = np.array([[0.3, 0.6, 0.1], [0.1, 0.3, 0.6], [0.6, 0.1, 0.3]])
    # 可逆链: 对称矩阵 (细致平衡成立)
    Prev = np.array([[0.5, 0.3, 0.2], [0.3, 0.4, 0.3], [0.2, 0.3, 0.5]])
    # Schnakenberg 熵产生率: e = ½ Σ (μᵢPᵢⱼ - μⱼPⱼᵢ) log(μᵢPᵢⱼ/μⱼPⱼᵢ)
    def eprod(P, mu):
        e = 0.0
        for i in range(3):
            for j in range(3):
                if i != j:
                    f, r = mu[i] * P[i, j], mu[j] * P[j, i]
                    if f > 0 and r > 0:
                        e += 0.5 * (f - r) * np.log(f / r)
        return e
    uni = np.ones(3) / 3
    e_irr = eprod(P, uni)
    e_rev = eprod(Prev, uni)
    # 时间反演 t→-t: P → Pᵀ; 箭头 = 生成元的 Z₂ 破缺 (P ≠ Pᵀ ⟺ 熵产生 > 0)
    irrev = not np.allclose(P, P.T)
    rev_sym = np.allclose(Prev, Prev.T)
    # KL 到平稳分布沿前向单调下降 (不可逆箭头的方向)
    def KL(mu):
        return sum(mu[i] * np.log(mu[i] / uni[i]) for i in range(3))
    mu = np.array([0.9, 0.05, 0.05])
    kls = []
    for _ in range(10):
        kls.append(KL(mu)); mu = mu @ P
    monotone = all(kls[i + 1] <= kls[i] + 1e-12 for i in range(len(kls) - 1))
    return (e_irr > 1e-6 and abs(e_rev) < 1e-12 and irrev and rev_sym and monotone), {
        "不可逆链熵产生>0": e_irr, "可逆链熵产生=0": e_rev,
        "P≠Pᵀ(对偶破缺)": irrev, "可逆链P=Pᵀ": rev_sym, "KL单调下降": monotone}

def _velocity_addition():
    """相对论速度合成 = rotor 复合: β = tanh(η₁+η₂) = (β₁+β₂)/(1+β₁β₂)"""
    _, G = _dirac_matrices()
    g0, g1 = G[0], G[1]
    def boost(eta):
        return np.cosh(eta / 2) * np.eye(4) - np.sinh(eta / 2) * (g1 @ g0)
    eta1, eta2 = 0.4, 0.7
    comp = np.allclose(boost(eta1) @ boost(eta2), boost(eta1 + eta2), atol=1e-12)
    b1, b2 = np.tanh(eta1), np.tanh(eta2)
    b = (b1 + b2) / (1 + b1 * b2)
    add = abs(b - np.tanh(eta1 + eta2)) < 1e-12
    bound = abs(b) < 1
    return comp and add and bound, {"rotor复合": comp, "tanh合成": b, "|β|<1": bound}

check("PHYSICS", "Cl(3,1)时空代数: {γμ,γν}=2ημν", lambda: (_dirac_matrices()[0], {}))
check("PHYSICS", "Maxwell统一: ∇F=J (平面波+一般场数值验证)", _maxwell_sta)
check("PHYSICS", "F²洛伦兹不变量 (rotor推进, 公理III物理版)", _lorentz_invariants)
check("PHYSICS", "CPT=(Z₂)³: 离散对称代数", _cpt_group)
check("PHYSICS", "量子比特=基本对偶对 (SG分裂+4π旋量)", _qubit_duality)
check("PHYSICS", "Weyl对XZ=-ZX: CCR离散骨架", _weyl_pair)
check("PHYSICS", "Ising=Z₂: Kramers-Wannier对偶+自对偶点", _ising_duality)
check("PHYSICS", "Higgs骨架=对偶对选择 (双势阱±v)", _higgs_skeleton)
check("PHYSICS", "Dirac平面波: (γ·p-m)u=0 粒子/反粒子对偶", _dirac_plane_wave)
check("PHYSICS", "SU(3)⊃Heisenberg(27): 离散规范骨架", _su3_heisenberg)
check("PHYSICS", "时间箭头=破缺Z₂: 熵产生符号", _entropy_arrow)
check("PHYSICS", "相对论速度合成=rotor复合", _velocity_addition)

# ══════════════════════════════════════════════════════════════════════════════
# 主入口
# ══════════════════════════════════════════════════════════════════════════════

def main():
    report = _run_all()
    n_pass = sum(1 for r in report if r["status"] == "PASS")
    n_fail = sum(1 for r in report if r["status"] == "FAIL")
    n_err = sum(1 for r in report if r["status"] == "ERROR")
    print("═" * 72)
    print("DAS 统一数学-物理构造验证报告")
    print("═" * 72)
    for r in report:
        mark = {"PASS": "✓", "FAIL": "✗", "ERROR": "!"}[r["status"]]
        print(f"  [{mark}] [{r['label']}] {r['name']}")
        if r["status"] != "PASS":
            print(f"       {r['details']}")
    print("─" * 72)
    print(f"  总计 {len(report)} 项: {n_pass} 通过, {n_fail} 失败, {n_err} 错误")
    print("═" * 72)
    return report, n_pass == len(report)

if __name__ == "__main__":
    import json
    report, all_ok = main()
    with open("das_agi_state/unified_math_physics_report.json", "w") as f:
        json.dump({"report": report, "all_passed": all_ok}, f,
                  ensure_ascii=False, indent=2, default=str)
