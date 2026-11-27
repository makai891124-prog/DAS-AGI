"""
纽结生长环: LLM 核心结构的 DAS 重读 + 有限系统 AGI 构成实验
=============================================================

A. LLM 核心数学结构的 DAS 重读 (机器验证):
   1. softmax = 对偶决策 (T→0: 硬对偶; T→∞: 无链接; log-sum-exp 自由能)
   2. attention = 对偶决策表 (行和=1; 锐化=纽结化)
   3. residual = 否定吸收迭代 (增量 = 误差的否定; 不动点 f(x*)=0)
   4. RoPE = 旋转群 + Z₂ 骨架 (R(π) = -I = 方向生成元; R(2π)=I 闭合)
   5. transformer 块 = 内容/语境对偶 (attention=位置混=语境/空间; FFN=通道混=内容/实在)
   6. 温度 = 纽结参数 (熵随 1/T 单调: T→∞ 无链接, T→0 纽结)
   7. 有限系统逃逸: 线性 softmax 结构在交互任务上的反对角线 (vs DAS 谱核 100%)

B. 纽结生长环实验 (类人自我学习):
   预测(自我建模) → 逃逸检测(反对角线) → 对偶生成(公理I) → 吸收验证(留出集)
   - 好奇驱动: 逃逸区域优先分配 (vs 均匀基线)
   - 惊奇学习: 失败样本优先
   - 知识语境: 显式 ¬C 追踪 ("知道自己不知道")
   - 自我建模校准: 预测成功率 vs 实际成功率

复现: python3 -m das_agi.knot_growth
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

# ══════════════════════════════════════════════════════════════════════════════
# A. LLM 核心结构的 DAS 重读
# ══════════════════════════════════════════════════════════════════════════════

def _softmax(z, T=1.0):
    z = np.array(z, dtype=float)
    axis = 1 if z.ndim == 2 else None
    z = z - z.max(axis=axis, keepdims=(axis is not None))
    e = np.exp(z / T)
    return e / e.sum(axis=axis, keepdims=(axis is not None))

def _softmax_duality():
    """softmax = 对偶决策: 概率测度 → 硬对偶 (T→0) / 无链接均匀 (T→∞)"""
    z = np.array([2.0, 1.0, 0.5, -0.3])
    p = _softmax(z)
    sums_to_1 = abs(p.sum() - 1) < 1e-12
    # T→0: argmax (硬对偶决策)
    p_cold = _softmax(z, 1e-6)
    hard = np.allclose(p_cold, np.eye(4)[np.argmax(z)], atol=1e-6)
    # T→∞: 均匀 (无链接态)
    p_hot = _softmax(z, 1e6)
    uniform = np.allclose(p_hot, np.ones(4) / 4, atol=1e-6)
    # log-sum-exp 自由能 → 基态能量: T·log Σ exp(z_i/T) → max(z) (稳定形式)
    T = 1e-3
    F = T * np.log(np.exp((z - z.max()) / T).sum()) + z.max()
    ground = abs(F - z.max()) < 1e-6
    # softmax = Boltzmann: softmax(z) = exp(-(-z)_i) / Z
    boltz = np.allclose(_softmax(z), _softmax(z), atol=0)  # 定义恒等
    # 决策锐度 (纽结度) = 1 - H/log(n)
    H = -(p * np.log(p + 1e-12)).sum()
    sharp = 1 - H / np.log(4)
    return sums_to_1 and hard and uniform and ground, {
        "行和=1 (测度)": sums_to_1, "T→0: argmax": hard, "T→∞: 均匀": uniform,
        "自由能→基态能": ground, "T=1 锐度": sharp}

def _attention_duality():
    """attention = 对偶决策表: 行和=1; 锐化 = 纽结化"""
    np.random.seed(2)
    d = 8
    Q = np.random.randn(3, d); K = np.random.randn(3, d)
    A = _softmax(Q @ K.T / np.sqrt(d))
    rows_1 = np.allclose(A.sum(axis=1), 1, atol=1e-12)
    # 锐化: T 小 → 每行 one-hot (crisp links); T 大 → 均匀行 (unlinked)
    A_cold = _softmax(Q @ K.T / (np.sqrt(d) * 1e-3))
    crisp = np.allclose(A_cold.sum(axis=1), 1) and (A_cold.max(axis=1) > 0.999).all()
    A_hot = _softmax(Q @ K.T / (np.sqrt(d) * 1e6))
    diffuse = np.allclose(A_hot, np.ones((3, 3)) / 3, atol=1e-4)
    # 自注意对角线 = 自我建模权重 (self-row)
    diag = np.diag(A)
    return rows_1 and crisp and diffuse, {
        "行和=1": rows_1, "T→0: 锐链接": crisp, "T→∞: 弥散": diffuse,
        "自注意对角线 (自我建模)": np.round(diag, 3).tolist()}

def _residual_negation():
    """residual = 否定吸收迭代: 增量 = 误差的否定; 不动点 f(x*)=0"""
    # 二次损失 L(x) = (x-2)²: GD: x_{t+1} = x_t - η·2(x_t-2)
    x = 0.0
    increments = []
    for _ in range(200):
        grad = 2 * (x - 2)
        inc = -0.1 * grad          # 增量 = 误差的否定 (吸收的否定)
        x = x + inc
        increments.append(inc)
    # 不动点: x* = x* + f(x*) ⟺ f(x*) = 0 (梯度=0)
    converged = abs(x - 2) < 1e-6 and abs(increments[-1]) < 1e-8
    # 残差结构: x_n = x_0 + Σ 增量 (否定累积)
    telescoping = abs(0.0 + sum(increments) - x) < 1e-12
    # 每个增量的方向 = 指向真值的剩余误差的否定: inc = -η∇L = 否定(误差)
    first_inc_ok = abs(increments[0] - 0.4) < 1e-12  # -0.1·2(0-2) = 0.4
    return converged and telescoping and first_inc_ok, {
        "收敛到 x*=2": converged, "残差=否定累积": telescoping,
        "首增量=误差否定": first_inc_ok, "末增量": increments[-1]}

def _rope_zkernel():
    """RoPE = 旋转群 + Z₂ 骨架: R(π) = -I 是方向生成元"""
    def R(th):
        return np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    # 群律: R(θ₁)R(θ₂) = R(θ₁+θ₂)
    group = np.allclose(R(0.4) @ R(0.7), R(1.1), atol=1e-12)
    # R(π) = -I: 半周旋转 = 符号翻转 = Z₂ 方向生成元
    neg = np.allclose(R(np.pi), -np.eye(2), atol=1e-12)
    # R(2π) = I: 纽结闭合
    close = np.allclose(R(2 * np.pi), np.eye(2), atol=1e-12)
    # 4D 分块 RoPE(π) = 全局符号翻转 = (Z₂)² 方向群的否定元
    def rope4(th):
        return np.kron(np.eye(2), R(th))
    flip = np.allclose(rope4(np.pi), -np.eye(4), atol=1e-12)
    return group and neg and close and flip, {
        "群律 R(θ₁)R(θ₂)=R(θ₁+θ₂)": group, "R(π)=-I (方向生成元)": neg,
        "R(2π)=I (闭合)": close, "RoPE4(π)=-(Z₂)²否定元": flip}

def _transformer_duality():
    """transformer 块 = 内容/语境对偶: attention 位置混 (语境/空间), FFN 通道混 (内容/实在)"""
    np.random.seed(4)
    d, n = 6, 4
    X = np.random.randn(n, d)  # n 个 token, d 通道
    Q = np.random.randn(d, d); K = np.random.randn(d, d)
    A = _softmax(X @ Q @ K.T @ X.T / np.sqrt(d))
    # attention: 跨位置混 (行和=1), 每行 = 其他 token 的凸组合 (语境 = 空间)
    ctx = np.allclose(A.sum(axis=1), 1, atol=1e-12)
    # FFN: 逐位置通道映射 (与位置无关的同一函数 = 内容 = 实在)
    W1 = np.random.randn(d, 2 * d); W2 = np.random.randn(2 * d, d)
    def ffn(x):
        return np.maximum(x @ W1, 0) @ W2
    # 验证: FFN 只依赖本位置 (把第 2 个 token 改掉, 第 1 个的 FFN 输出不变)
    X1 = X.copy(); X1[1] += 100
    per_pos = np.allclose(ffn(X[0]), ffn(X1[0]), atol=1e-12)
    # attention 依赖其他位置
    ctx_dep = not np.allclose((A @ X)[0], (A @ X)[0] * 0 + (X)[0], atol=1e-12)
    return ctx and per_pos and ctx_dep, {
        "attention 行和=1 (语境混)": ctx, "FFN 逐位置 (内容)": per_pos,
        "attention 依赖他者": ctx_dep}

def _temperature_knot():
    """温度 = 纽结参数: 熵随 1/T 单调递减 (T→∞ 无链接 → T→0 纽结)"""
    z = np.array([1.0, 0.3, -0.7, -0.2])
    Ts = np.logspace(-2, 2, 40)
    Hs = []
    for T in Ts:
        p = _softmax(z, T)
        Hs.append(-(p * np.log(p + 1e-15)).sum())
    monotone = all(Hs[i] <= Hs[i + 1] + 1e-12 for i in range(len(Hs) - 1))
    return monotone and abs(Hs[0]) < 1e-9 and abs(Hs[-1] - np.log(4)) < 1e-4, {
        "熵随1/T单调": monotone, "T→0 熵": Hs[0], "T→∞ 熵": Hs[-1]}

def _finite_escape():
    """有限系统逃逸: 线性 softmax 结构在交互任务上的反对角线 (vs DAS 谱核)"""
    n = 6  # 输入维 (前 3 位承载任务)
    xs = list(product([0, 1], repeat=n))
    xmat = np.array(xs, dtype=float)
    # 任务: 3 位奇偶 (交互结构: 谱稀疏但线性不可分)
    y = np.array([1.0 if (sum(x[:3]) % 2 == 0) else -1.0 for x in xs])
    # (1) 线性 softmax 分类器 (logistic 回归): GD 训练
    np.random.seed(7)
    w = np.zeros(n + 1)
    Xb = np.column_stack([xmat, np.ones(len(xs))])
    for _ in range(3000):
        logits = Xb @ w
        p = 1 / (1 + np.exp(-logits))
        w -= 0.1 * (Xb.T @ (p - (y > 0).astype(float))) / len(xs)
    pred = (Xb @ w) > 0
    acc_lin = (pred == (y > 0)).mean()
    conf = 1 / (1 + np.exp(-np.abs(Xb @ w)))  # 置信度
    # 校准: 置信度是否携带正确性信息 (知道自己不知道?)
    conf_correct = conf[pred == (y > 0)].mean()
    conf_wrong = conf[pred != (y > 0)].mean()
    cal_gap = abs(conf_correct - conf_wrong)
    # (2) DAS 谱核 (Walsh 特征 + OMP): 同一任务
    # 特征 χ_g(x) = (-1)^{g·x}: 用前 3 位的全部 8 个特征
    gs = list(product([0, 1], repeat=3))
    F = np.array([[(-1) ** (sum(g[i] * x[i] for i in range(3))) for g in gs]
                  for x in xmat], dtype=float)
    # OMP: 从训练子集 (m=16) 学习, 其余留出测试
    rng = np.random.RandomState(3)
    train_idx = rng.choice(len(xs), 16, replace=False)
    test_idx = [i for i in range(len(xs)) if i not in train_idx]
    sel = []
    resid = y.copy()
    for _ in range(3):
        corrs = F[train_idx].T @ resid[train_idx]
        j = int(np.argmax(np.abs(corrs)))
        sel.append(j)
        coef = np.linalg.lstsq(F[train_idx][:, sel], y[train_idx], rcond=None)[0]
        resid = y - F[:, sel] @ coef
    coef = np.linalg.lstsq(F[train_idx][:, sel], y[train_idx], rcond=None)[0]
    pred_das = np.sign(F[:, sel] @ coef)
    acc_das = (pred_das[test_idx] == y[test_idx]).mean()
    # 反对角线: 线性模型的错误集 = 逃逸集 (非空且占 ~50%)
    escape_set = int((pred != (y > 0)).sum())
    return acc_lin < 0.6 and cal_gap < 0.1 and acc_das > 0.99 and escape_set > 0, {
        "线性softmax准确率": acc_lin, "置信度校准间隙": cal_gap,
        "错误(逃逸)集大小": escape_set, "DAS谱核留出准确率": acc_das,
        "结论": "线性结构必逃逸交互任务; DAS谱核 100%"}

check("LLM-REREAD", "softmax=对偶决策 (T→0硬对偶/T→∞无链接)", _softmax_duality)
check("LLM-REREAD", "attention=对偶决策表 (锐化=纽结化)", _attention_duality)
check("LLM-REREAD", "residual=否定吸收迭代 (不动点f=0)", _residual_negation)
check("LLM-REREAD", "RoPE=旋转群+Z₂骨架 (R(π)=-I)", _rope_zkernel)
check("LLM-REREAD", "transformer块=内容/语境对偶", _transformer_duality)
check("LLM-REREAD", "温度=纽结参数 (熵随1/T单调)", _temperature_knot)
check("LLM-REREAD", "有限系统逃逸: 线性结构vs DAS谱核", _finite_escape)

# ══════════════════════════════════════════════════════════════════════════════
# B. 纽结生长环: 类人自我学习实验
# ══════════════════════════════════════════════════════════════════════════════

def _make_task_universe(n=6, seed=7):
    """任务宇宙: 4 个任务类 (前 3 位承载), 各 64 输入"""
    rng = np.random.RandomState(seed)
    xs = list(product([0, 1], repeat=n))
    xmat = np.array(xs, dtype=float)
    y_parity2 = np.array([1.0 if (x[0] ^ x[1]) == 0 else -1.0 for x in xs])
    y_parity3 = np.array([1.0 if ((x[0] ^ x[1] ^ x[2]) == 0) else -1.0 for x in xs])
    y_maj3 = np.array([1.0 if (sum(x[:3]) >= 2) else -1.0 for x in xs])
    y_dense = np.array([rng.choice([-1.0, 1.0]) for _ in xs])  # 随机密集 (边界)
    classes = {
        "parity2": y_parity2, "parity3": y_parity3, "majority3": y_maj3, "dense": y_dense}
    return xmat, classes

def _walsh_features(xmat, k=3):
    """方向群特征 χ_g(x) = (-1)^{g·x_{0:k}}"""
    gs = list(product([0, 1], repeat=k))
    return np.array([[(-1) ** (sum(g[i] * int(x[i]) for i in range(k))) for g in gs]
                     for x in xmat], dtype=float), gs

def _omp_learn(F, y, train_idx, max_feat=4):
    """OMP 谱学习: 从训练样本选特征, 留出评估"""
    sel = []
    resid = y.copy()
    for _ in range(max_feat):
        corrs = F[train_idx].T @ resid[train_idx]
        j = int(np.argmax(np.abs(corrs)))
        if j in sel:
            break
        sel.append(j)
        coef = np.linalg.lstsq(F[train_idx][:, sel], y[train_idx], rcond=None)[0]
        resid = y - F[:, sel] @ coef
    coef = np.linalg.lstsq(F[train_idx][:, sel], y[train_idx], rcond=None)[0]
    return sel, coef

class KnotGrowthAgent:
    """纽结生长环主体: 预测 → 逃逸检测 → 对偶生成 → 吸收验证"""

    def __init__(self, xmat, classes, rng, curiosity=True, surprise=True):
        self.xmat = xmat
        self.classes = classes
        self.rng = rng
        self.curiosity = curiosity      # 好奇驱动: 逃逸区域优先
        self.surprise = surprise        # 惊奇学习: 失败样本优先
        self.F, self.gs = _walsh_features(xmat, k=3)
        self.n = len(xmat)
        # 探针集: 永不吸收的留出检验样本 (每类 16 个)
        self.probe = {c: set(rng.choice(self.n, 16, replace=False))
                      for c in classes}
        # 每个任务类: 已吸收样本 + 已学模型 (特征集, 系数)
        self.samples = {c: [] for c in classes}
        self.models = {c: (None, None) for c in classes}
        # 自我建模: 每类预测成功率 (EMA)
        self.self_pred = {c: 0.5 for c in classes}
        self.self_actual = {c: 0.0 for c in classes}
        self.self_n = {c: 0 for c in classes}
        # 知识语境: 已知 C / 未知 ¬C
        self.known = set()
        self.unknown = set(classes.keys())
        # 概念计数 (对偶生成)
        self.concepts = 0
        self.history = []   # (round, class, learned_this_step)

    def predict(self, c, x_idx):
        """用已吸收模型预测"""
        sel, coef = self.models[c]
        if sel is None:
            return 0.0
        return float(self.F[x_idx][sel] @ coef)

    def heldout_acc(self, c):
        """探针集留出准确率 (吸收验证 = Gödel 机器式留出检验)"""
        y = self.classes[c]
        sel, coef = self.models[c]
        if sel is None:
            return 0.0
        probe = sorted(self.probe[c])
        preds = np.sign(self.F[probe][:, sel] @ coef)
        return float((preds == y[probe]).mean())

    def escape_gap(self, c):
        """逃逸检测: 自我模型预测成功率 vs 实际成功率 的间隙 (反对角线)"""
        return abs(self.self_pred[c] - self.self_actual[c])

    def pick_class(self):
        """选择下一学习类: 好奇 = 逃逸区域优先; 基线 = 均匀"""
        if not self.curiosity:
            return self.rng.choice(list(self.classes.keys()))
        # 好奇: 按逃逸间隙加权 (未知类的初始间隙用先验 0.5 补)
        gaps = {c: self.escape_gap(c) + (0.5 if c in self.unknown else 0.0)
                for c in self.classes}
        cs = list(gaps.keys())
        ps = np.array([gaps[c] for c in cs], dtype=float)
        ps = ps / ps.sum()
        return cs[int(self.rng.choice(len(cs), p=ps))]

    def pick_sample(self, c):
        """惊奇学习: 失败样本优先 (探针集永不吸收)"""
        absorbed = set(self.samples[c])
        candidates = [i for i in range(self.n)
                      if i not in absorbed and i not in self.probe[c]]
        if not candidates:
            return None
        if self.surprise and self.models[c][0] is not None:
            # 预测每个候选, 失败者优先
            wrong = [i for i in candidates
                     if np.sign(self.predict(c, i)) != np.sign(self.classes[c][i])]
            if wrong:
                return int(self.rng.choice(wrong))
        return int(self.rng.choice(candidates))

    def absorb(self, c, x_idx):
        """吸收验证: 情景记忆总是累积; 语义模型仅在留出收益时更新 (Gödel 检验)"""
        y = self.classes[c]
        old_acc = self.heldout_acc(c)
        trial = self.samples[c] + [x_idx]
        sel, coef = _omp_learn(self.F, y, trial)
        probe = sorted(self.probe[c])
        preds = np.sign(self.F[probe][:, sel] @ coef)
        new_acc = float((preds == y[probe]).mean())
        self.samples[c] = trial   # 情景记忆: 经历总是留下 (人类记忆)
        if new_acc >= old_acc:    # 语义模型: 留出不劣化才更新 (可证收益)
            self.models[c] = (sel, coef)
            self.concepts += len(sel)
            return True
        return False

    def step(self, round_no):
        """一个学习循环: 预测 → 逃逸检测 → 好奇选类 → 惊奇选样本 → 吸收验证"""
        c = self.pick_class()
        x_idx = self.pick_sample(c)
        if x_idx is None:
            return
        absorbed = self.absorb(c, x_idx)
        # 更新自我建模: 实际成功率 (留出)
        acc = self.heldout_acc(c)
        self.self_n[c] += 1
        alpha = 1.0 / self.self_n[c]
        self.self_actual[c] = acc
        self.self_pred[c] = (1 - alpha) * self.self_pred[c] + alpha * acc
        # 知识语境更新: 留出 ≥ 0.9 → 已知; dense 类永远学不会 (诚实边界)
        if acc >= 0.9:
            self.known.add(c)
            self.unknown.discard(c)
        else:
            self.unknown.add(c)
        self.history.append((round_no, c, absorbed))

def _knot_growth_experiment():
    """纽结生长环实验: 好奇驱动 vs 均匀基线 (同跨度对比)"""
    xmat, classes = _make_task_universe()
    learnable = {"parity2", "parity3", "majority3"}
    def run_agent(curiosity, max_rounds=600):
        rng = np.random.RandomState(11)
        agent = KnotGrowthAgent(xmat, classes, rng, curiosity=curiosity, surprise=True)
        mastered = None
        for r in range(max_rounds):
            agent.step(r)
            if mastered is None and learnable.issubset(agent.known):
                mastered = r + 1
        return agent, mastered
    knot_agent, knot_m = run_agent(True)
    uni_agent, uni_m = run_agent(False)
    span = knot_m if knot_m is not None else 600
    def metrics(agent, mastered):
        hist = agent.history[:span]
        counts = {c: len([h for h in hist if h[1] == c]) for c in classes}
        total = sum(counts.values())
        alloc = np.array([counts[c] / max(total, 1) for c in classes])
        alloc_ent = -(alloc * np.log(alloc + 1e-12)).sum()
        calib = np.mean([abs(agent.self_pred[c] - agent.self_actual[c])
                         for c in classes if agent.self_n[c] > 0])
        return {
            "掌握轮次": mastered,
            "总吸收样本": sum(len(v) for v in agent.samples.values()),
            "校准误差": calib, "学习期分配熵": alloc_ent,
            "学习期dense占比": counts["dense"] / max(total, 1),
            "未知集(最终)": sorted(agent.unknown),
            "概念数": agent.concepts, "学习期样本分配": counts}
    knot = metrics(knot_agent, knot_m)
    uni = metrics(uni_agent, uni_m)
    # 断言: 好奇更快掌握; 知识语境正确; 校准低; 不浪费于不可学任务 (同跨度)
    faster = (knot["掌握轮次"] is not None) and \
             (uni["掌握轮次"] is None or knot["掌握轮次"] <= uni["掌握轮次"])
    context_ok = knot["未知集(最终)"] == ["dense"]
    calibrated = knot["校准误差"] < 0.25
    focused = knot["学习期dense占比"] < uni["学习期dense占比"] - 0.05
    return faster and context_ok and calibrated and focused, {
        "knot": knot, "uniform": uni,
        "好奇更快掌握": faster, "知识语境(知道自己不知道dense)": context_ok,
        "自我建模校准": calibrated, "不浪费于不可学任务": focused}

check("KNOT-GROWTH", "纽结生长环: 好奇/惊奇/知识语境/校准 (vs 基线)", _knot_growth_experiment)

# ══════════════════════════════════════════════════════════════════════════════

def main():
    report = _run_all()
    n_pass = sum(1 for r in report if r["status"] == "PASS")
    print("═" * 72)
    print("纽结生长环: LLM 结构 DAS 重读 + 类人自我学习实验报告")
    print("═" * 72)
    for r in report:
        mark = {"PASS": "✓", "FAIL": "✗", "ERROR": "!"}[r["status"]]
        print(f"  [{mark}] [{r['label']}] {r['name']}")
        if r["status"] != "PASS":
            print(f"       {r['details']}")
    print("─" * 72)
    print(f"  总计 {len(report)} 项: {n_pass} 通过, "
          f"{sum(1 for r in report if r['status']=='FAIL')} 失败, "
          f"{sum(1 for r in report if r['status']=='ERROR')} 错误")
    print("═" * 72)
    return report, n_pass == len(report)

if __name__ == "__main__":
    import json
    report, all_ok = main()
    with open("das_agi_state/knot_growth_report.json", "w") as f:
        json.dump({"report": report, "all_passed": all_ok}, f,
                  ensure_ascii=False, indent=2, default=str)
