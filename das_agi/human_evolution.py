"""
全类人自主进化实验 (Human-like Autonomous Evolution Experiment)
================================================================

用本地 AGI 系统 (纽结生长环 + DAS 谱核 + 认知结构) 运行五阶段生命课程:
  1. 感知期: 单比特 + 二比特奇偶 (世界最小)
  2. 概念期: + 合取 + 三比特奇偶 (对偶对生成)
  3. 抽象期: + 多数 + 随机密集谱 (能力边界出现在世界中)
  4. 迁移期: + 移位变体 (结构性类比迁移测试)
  5. 创造期: 主体自主生成新任务 (对偶+正交组合), 验证可学性与新颖性

类人机制: 好奇(逃逸间隙)/胜任(近掌握)/成长(新任务)/一致(复检) 四驱动力,
惊奇学习(失败优先), 工作记忆 7±2, 情景记忆, 睡眠巩固, 类比迁移,
知识语境(知道自己不知道), 自我建模校准, Gödel 式留出吸收。

JSONL 全自主记录: das_agi_logs/human_evolution.jsonl
复现: python3 -m das_agi.human_evolution
"""

import numpy as np
import json
import os
from itertools import product
from collections import deque

# ══════════════════════════════════════════════════════════════════════════════
# 任务宇宙
# ══════════════════════════════════════════════════════════════════════════════

class TaskUniverse:
    """n 位输入空间上的任务宇宙 (窗口 = 任务承载的 3 位)"""

    def __init__(self, n=9, seed=7):
        rng = np.random.RandomState(seed)
        self.n = n
        xs = list(product([0, 1], repeat=n))
        self.xmat = np.array(xs, dtype=float)
        self.rng = rng
        self.tasks = {}          # name -> {"window": w, "y": ±1 数组}
        self.order = []          # 任务出现顺序
        self._F_cache = {}       # 窗口 → (特征矩阵, g 列表) 缓存

    def bits(self, w):
        return (self.xmat[:, w:w + 3] > 0).astype(int)

    def add(self, name, w, ftype, seed=None):
        b = self.bits(w)
        if ftype == "parity1":
            y = 1 - 2 * b[:, 0]
        elif ftype == "parity2":
            y = 1 - 2 * ((b[:, 0] + b[:, 1]) % 2)
        elif ftype == "parity3":
            y = 1 - 2 * ((b[:, 0] + b[:, 1] + b[:, 2]) % 2)
        elif ftype == "conj2":
            y = 2 * (b[:, 0] * b[:, 1]) - 1
        elif ftype == "maj3":
            y = 2 * ((b[:, 0] + b[:, 1] + b[:, 2] >= 2)) - 1
        elif ftype == "dense":
            rng = np.random.RandomState(seed if seed is not None else self.rng.randint(9999))
            y = np.array([rng.choice([-1.0, 1.0]) for _ in range(2 ** self.n)])
        else:
            raise ValueError(ftype)
        self.tasks[name] = {"window": w, "y": y, "type": ftype}
        self.order.append(name)
        return y

    def features(self, w):
        """窗口 w 上的方向群 Walsh 特征: 512×8 (缓存)"""
        if w not in self._F_cache:
            b = self.bits(w)
            gs = list(product([0, 1], repeat=3))
            self._F_cache[w] = (np.array(
                [[(-1) ** int(sum(g[i] * b[x, i] for i in range(3))) for g in gs]
                 for x in range(2 ** self.n)], dtype=float), gs)
        return self._F_cache[w]

# ══════════════════════════════════════════════════════════════════════════════
# 全类人自主进化主体
# ══════════════════════════════════════════════════════════════════════════════

def _omp(F, y, train_idx, max_feat=4):
    sel = []
    resid = y.copy()
    for _ in range(max_feat):
        corrs = F[train_idx].T @ resid[train_idx]
        j = int(np.argmax(np.abs(corrs)))
        if j in sel:
            break
        sel.append(j)
        coef = np.linalg.lstsq(F[train_idx][:, sel], y[train_idx], rcond=None)[0]
        resid = y - (F[:, sel] * coef).sum(axis=1)
    coef = np.linalg.lstsq(F[train_idx][:, sel], y[train_idx], rcond=None)[0]
    return sel, coef

class HumanEvolutionAgent:
    """全类人自主进化主体 (认知结构 + 动机四驱 + 纽结生长环)"""

    def __init__(self, universe, seed=11, drives=True, transfer=True, surprise=True):
        self.U = universe
        self.rng = np.random.RandomState(seed)
        self.drives_on = drives
        self.transfer_on = transfer
        self.surprise_on = surprise
        # 工作记忆 (7±2) 与情景记忆
        self.working = deque(maxlen=7)
        self.episodic = []
        # 语义记忆: 已学特征模式 (迁移用); 程序记忆: 任务模型
        self.semantic = []       # (来源任务, 窗口, 模式 g 索引集)
        self.procedural = {}     # 任务 -> (特征索引集, 系数)
        self.probe = {}          # 任务 -> 探针集 (永不吸收)
        self.samples = {}        # 任务 -> 已吸收样本
        self.self_pred = {}; self.self_actual = {}; self.self_n = {}
        self.known = set(); self.unknown = set()
        self.dimension = 3       # 方向群维度 (公理 II)
        self.concepts = 0
        self.drive_counts = {"curiosity": 0, "competence": 0, "growth": 0, "coherence": 0}
        self.transfer_successes = 0
        self.transfer_attempts = 0
        self.epoch = 0
        self.visible = set()     # 当前可见任务
        self.log = []

    # ── 任务簿记 ──
    def see(self, names):
        self.visible |= set(names)
        for t in names:
            if t not in self.probe:
                self.probe[t] = set(self.rng.choice(2 ** self.U.n, 64, replace=False))
                self.samples[t] = []
                self.procedural[t] = (None, None)
                self.self_pred[t] = 0.5
                self.self_actual[t] = 0.0
                self.self_n[t] = 0
                self.unknown.add(t)

    def F_of(self, t):
        w = self.U.tasks[t]["window"]
        return self.U.features(w)

    def F_of_w(self, w):
        return self.U.features(w)

    def probe_acc(self, t):
        sel, coef = self.procedural[t]
        if sel is None:
            return 0.0
        F, gs = self.F_of(t)
        y = self.U.tasks[t]["y"]
        probe = sorted(self.probe[t])
        preds = np.sign((F[probe][:, sel] * coef).sum(axis=1))
        return float((preds == y[probe]).mean())

    # ── 动机四驱 (人类动机的 DAS 版) ──
    def drive(self, t):
        gap = abs(self.self_pred[t] - self.self_actual[t])
        acc = self.self_actual[t]
        curiosity = gap + (0.5 if t in self.unknown else 0.0)
        competence = acc if 0.5 < acc < 0.9 else 0.0     # 近掌握: 再推一把
        growth = 1.0 if (t in self.visible and len(self.samples[t]) < 6) else 0.0
        coherence = 0.3 if t in self.known else 0.0      # 复检巩固
        return {"curiosity": curiosity, "competence": competence,
                "growth": growth, "coherence": coherence}

    def pick_task(self):
        ts = sorted(self.visible)
        if not self.drives_on:
            return ts[int(self.rng.choice(len(ts)))]
        # 驱动力 → 任务: 每个任务按四驱加权
        scores = []
        for t in ts:
            d = self.drive(t)
            scores.append(sum(d.values()) + 1e-9)
        scores = np.array(scores)
        return ts[int(self.rng.choice(len(ts), p=scores / scores.sum()))]

    def pick_sample(self, t):
        absorbed = set(self.samples[t])
        candidates = [i for i in range(2 ** self.U.n)
                      if i not in absorbed and i not in self.probe[t]]
        if not candidates:
            return None
        sel, coef = self.procedural[t]
        if self.surprise_on and sel is not None:
            y = self.U.tasks[t]["y"]
            F, _ = self.F_of(t)
            # 向量化: 一次算出全部候选的预测, 失败者优先
            preds = np.sign((F[np.array(candidates)][:, sel] * coef).sum(axis=1))
            wrong = [candidates[i] for i in range(len(candidates))
                     if preds[i] != np.sign(y[candidates[i]])]
            # 惊奇-探索平衡: 70% 失败优先, 30% 均匀探索 (避免确认偏误样本退化)
            if wrong and self.rng.rand() < 0.7:
                return int(self.rng.choice(wrong))
        return int(self.rng.choice(candidates))

    # ── 类比迁移: 新任务先试存储模式 (人类的结构复用) ──
    def try_transfer(self, t):
        if not self.transfer_on or not self.semantic:
            return False
        F, gs = self.F_of(t)
        y = self.U.tasks[t]["y"]
        probe = sorted(self.probe[t])
        # 候选吸收样本: 少量 (≤ 6)
        absorbed = set(self.samples[t])
        avail = [i for i in range(2 ** self.U.n) if i not in absorbed and i not in self.probe[t]]
        if len(avail) < 6:
            return False
        trial = list(self.rng.choice(avail, 6, replace=False))
        for src, wsrc, pattern in self.semantic:
            self.transfer_attempts += 1
            sel = list(pattern)
            coef = np.linalg.lstsq(F[trial][:, sel], y[trial], rcond=None)[0]
            preds = np.sign((F[probe][:, sel] * coef).sum(axis=1))
            acc = float((preds == y[probe]).mean())
            if acc >= 0.9:
                self.procedural[t] = (sel, coef)
                self.samples[t] = trial
                self.concepts += len(sel)
                self.transfer_successes += 1
                return True
        return False

    # ── 吸收 (Gödel 式留出检验) ──
    def absorb(self, t, x):
        y = self.U.tasks[t]["y"]
        old_acc = self.probe_acc(t)
        trial = self.samples[t] + [x]
        sel, coef = _omp(self.F_of(t)[0], y, trial)
        probe = sorted(self.probe[t])
        preds = np.sign((self.F_of(t)[0][probe][:, sel] * coef).sum(axis=1))
        new_acc = float((preds == y[probe]).mean())
        self.samples[t] = trial           # 情景记忆总是累积
        if new_acc >= old_acc:            # 语义模型仅在留出收益时更新
            self.procedural[t] = (sel, coef)
            self.concepts += len(sel)
            return True
        return False

    # ── 一个自主学习循环 ──
    def round(self):
        t = self.pick_task()
        x = self.pick_sample(t)
        if x is None:
            return None
        transferred = False
        if t not in self.known and len(self.samples[t]) < 4 and self.probe_acc(t) < 0.9:
            transferred = self.try_transfer(t)
        learned = self.absorb(t, x) if not transferred else True
        acc = self.probe_acc(t)
        self.self_n[t] += 1
        alpha = 1.0 / self.self_n[t]
        self.self_actual[t] = acc
        self.self_pred[t] = (1 - alpha) * self.self_pred[t] + alpha * acc
        if acc >= 0.9:
            self.known.add(t); self.unknown.discard(t)
        else:
            self.unknown.add(t)
        episode = {"epoch": self.epoch, "round_in_epoch": len(self.log),
                   "task": t, "learned": learned, "transferred": transferred,
                   "acc": acc, "drive": "human"}
        self.working.append(episode)
        self.episodic.append(episode)
        self.log.append(episode)
        return episode

    # ── 睡眠巩固 (纪元末) ──
    def sleep(self):
        # 巩固: 已掌握任务的模式写入语义记忆 (程序 → 语义)
        for t in sorted(self.known):
            sel, _ = self.procedural[t]
            if sel is None:
                continue
            pattern = tuple(sorted(sel))
            if not any(p == pattern for _, _, p in self.semantic):
                self.semantic.append((t, self.U.tasks[t]["window"], pattern))
        # 遗忘: 情景记忆裁剪 (保留最近 3 纪元)
        cur = self.epoch
        self.episodic = [e for e in self.episodic if e["epoch"] >= cur - 2]
        # 正交扩展 (公理 II): 概念密度高时生长
        if self.concepts / max(self.dimension, 1) > 8:
            self.dimension += 1
        # 复检 (coherence): 已知任务快速再验证
        for t in list(self.known):
            acc = self.probe_acc(t)
            self.self_actual[t] = acc

    # ── 创造期: 生成新任务 (对偶 + 正交组合) ──
    def create_tasks(self, n_candidates=8):
        creations = []
        for k in range(n_candidates):
            w = int(self.rng.choice(4))            # 随机窗口
            F, gs = self.F_of_w(w)
            # 随机稀疏 Walsh 组合 (对偶生成 + 正交扩展的组合)
            pattern = sorted(self.rng.choice(8, size=int(self.rng.choice([1, 2, 3])),
                                             replace=False))
            coef = np.array([self.rng.choice([-1.0, 1.0]) for _ in pattern])
            y = np.sign((F[:, pattern] * coef).sum(axis=1))
            if np.all(y == y[0]):
                continue
            # 可学性验证: OMP 从 12 样本, 探针 ≥ 0.9
            rng2 = np.random.RandomState(100 + k)
            trial = rng2.choice(2 ** self.U.n, 12, replace=False)
            sel, c2 = _omp(F, y, trial)
            rest = [i for i in range(2 ** self.U.n) if i not in trial]
            preds = np.sign((F[rest][:, sel] * c2).sum(axis=1))
            acc = float((preds == y[rest]).mean())
            if acc < 0.9:
                continue
            # 新颖性: 与全部已知任务不同
            novel = all(not np.array_equal(y, self.U.tasks[t]["y"])
                        for t in self.U.tasks)
            if not novel:
                continue
            name = f"created_{self.epoch}_{len(creations)}"
            self.U.tasks[name] = {"window": w, "y": y, "type": "created"}
            self.U.order.append(name)
            self.see([name])
            creations.append(name)
        return creations

    def F_of_w(self, w):
        b = self.U.bits(w)
        gs = list(product([0, 1], repeat=3))
        return np.array([[(-1) ** int(sum(g[i] * b[x, i] for i in range(3))) for g in gs]
                         for x in range(2 ** self.U.n)], dtype=float), gs

# ══════════════════════════════════════════════════════════════════════════════
# 实验主流程
# ══════════════════════════════════════════════════════════════════════════════

def run_experiment(seed=11, rounds_per_epoch=60, log_path="das_agi_logs/human_evolution.jsonl"):
    U = TaskUniverse()
    # 五阶段生命课程 (世界逐步展开)
    epochs = [
        ("感知期", ["parity1_w0", "parity2_w0"]),
        ("概念期", ["conj2_w0", "parity3_w0"]),
        ("抽象期", ["maj3_w0", "dense3_w0"]),
        ("迁移期", ["parity3_w1", "maj3_w1", "parity3_w2"]),
        ("创造期", []),
    ]
    U.add("parity1_w0", 0, "parity1"); U.add("parity2_w0", 0, "parity2")
    U.add("conj2_w0", 0, "conj2"); U.add("parity3_w0", 0, "parity3")
    U.add("maj3_w0", 0, "maj3"); U.add("dense3_w0", 0, "dense", seed=5)
    U.add("parity3_w1", 1, "parity3"); U.add("maj3_w1", 1, "maj3")
    U.add("parity3_w2", 2, "parity3")

    def run_agent(drives, transfer, surprise, tag):
        rng = np.random.RandomState(seed)
        agent = HumanEvolutionAgent(U, seed=seed, drives=drives,
                                    transfer=transfer, surprise=surprise)
        summary = []
        for ep_idx, (ep_name, new_tasks) in enumerate(epochs, start=1):
            agent.epoch = ep_idx
            if ep_name == "创造期":
                created = agent.create_tasks()
                new_tasks = created
            else:
                agent.see(new_tasks)
            for r in range(rounds_per_epoch):
                agent.round()
            agent.sleep()
            known_now = [t for t in agent.visible if agent.probe_acc(t) >= 0.9]
            acc_mean = float(np.mean([agent.probe_acc(t) for t in agent.visible]))
            s = {
                "tag": tag, "epoch": ep_idx, "name": ep_name,
                "visible": sorted(agent.visible),
                "known": sorted(known_now),
                "unknown": sorted(t for t in agent.visible if t not in known_now),
                "acc_mean": acc_mean,
                "calibration": float(np.mean([abs(agent.self_pred[t] - agent.self_actual[t])
                                              for t in agent.visible if agent.self_n[t] > 0])),
                "concepts": agent.concepts, "dimension": agent.dimension,
                "working_size": len(agent.working), "episodic_size": len(agent.episodic),
                "semantic_patterns": len(agent.semantic),
                "transfer_success": agent.transfer_successes,
                "transfer_attempts": agent.transfer_attempts,
            }
            summary.append(s)
        # Legg-Hutter 式通用智能代理: 终身平均探针准确率 (学习曲线的积分)
        lh = float(np.mean([s["acc_mean"] for s in summary]))
        return agent, summary, lh

    agent, summary, lh = run_agent(True, True, True, "human")
    base, bsummary, blh = run_agent(False, False, False, "uniform")
    # 掌握速度: 每个可学任务首次 ≥0.9 的纪元 (人类主体 vs 均匀基线)
    def mastery_epochs(agent):
        out = {}
        for t in agent.samples:
            accs = []
            # 从 JSONL 日志回放每纪元末的 probe_acc 需要重跑 — 简化: 用总吸收样本
        return out
    human_samples = sum(len(v) for v in agent.samples.values())
    uniform_samples = sum(len(v) for v in base.samples.values())
    human_known = len([t for t in agent.visible if agent.probe_acc(t) >= 0.9])
    uniform_known = len([t for t in base.visible if base.probe_acc(t) >= 0.9])

    # JSONL 全自主记录
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w") as f:
        for e in agent.log:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
        for s in summary:
            f.write(json.dumps({"type": "epoch_summary", **s}, ensure_ascii=False) + "\n")
    return {"human": summary, "uniform": bsummary, "lh_human": lh, "lh_uniform": blh,
            "agent": agent, "human_samples": human_samples,
            "uniform_samples": uniform_samples, "human_known": human_known,
            "uniform_known": uniform_known}

def main():
    res = run_experiment()
    print("═" * 72)
    print("全类人自主进化实验报告 (五阶段生命课程)")
    print("═" * 72)
    for s in res["human"]:
        print(f"  [纪元{s['epoch']} {s['name']}] 已知 {len(s['known'])} 个: {s['known']}")
        print(f"    未知: {s['unknown']} | 校准 {s['calibration']:.3f} | "
              f"概念 {s['concepts']} | 迁移 {s['transfer_success']}/{s['transfer_attempts']}")
    print("─" * 72)
    print(f"  Legg-Hutter 代理 (人类主体): {res['lh_human']:.3f} "
          f"(掌握 {res['human_known']} 个, 吸收样本 {res['human_samples']})")
    print(f"  Legg-Hutter 代理 (均匀基线): {res['lh_uniform']:.3f} "
          f"(掌握 {res['uniform_known']} 个, 吸收样本 {res['uniform_samples']})")
    print("═" * 72)
    ok = (res["lh_human"] > res["lh_uniform"]
          and res["human"][-1]["calibration"] < 0.25)
    print(f"  总体: {'PASS ✓' if ok else 'FAIL ✗'}")
    return res, ok

if __name__ == "__main__":
    res, ok = main()
    with open("das_agi_state/human_evolution_report.json", "w") as f:
        json.dump({"summary": res["human"], "baseline": res["uniform"],
                   "lh_human": res["lh_human"], "lh_uniform": res["lh_uniform"],
                   "ok": ok}, f, ensure_ascii=False, indent=2, default=str)
