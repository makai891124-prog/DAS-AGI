"""
自扭结记忆模块 (Corollary 3.6)

推论 3.6: 稳定实体作为自扭结

持久性需要高维自干涉，形成在扰动下不变的拓扑扭结。

在 DAS-AGI 中，这意味着：
  - 概念通过多维关联形成"知识扭结"
  - 扭结度越高的概念越不容易被遗忘
  - 记忆巩固 = 增加扭结拓扑复杂度
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass, field
from .core import Concept, ConstructiveUniverse


@dataclass
class MemoryKnot:
    """一个记忆扭结：由多个相互缠绕的概念组成"""

    knot_id: str
    member_uids: List[str]         # 组成扭结的概念 UID 列表
    knot_invariant: float           # 扭结不变量 (类似 Alexander 多项式的主系数)
    stability: float                # 稳定性 (0-1)
    formation_layer: int            # 形成时的构造层级
    access_count: int = 0           # 被访问次数
    properties: Dict = field(default_factory=dict)


class SelfKnottingMemory:
    """
    自扭结记忆系统

    基于 Corollary 3.6，在 n ≥ 3 维空间中的概念环路形成
    拓扑扭结，这些扭结在公理 III 的刚性下保持稳定。

    关键操作：
      1. detect_knots: 检测概念间形成的扭结
      2. consolidate: 记忆巩固 (增强扭结稳定性)
      3. forget: 遗忘低扭结度概念 (释放资源)
      4. recall: 通过扭结拓扑召回相关概念
    """

    # 扭结检测的超参数
    KNOT_SIMILARITY_THRESHOLD = 0.3    # 形成扭结所需的最小相似度
    KNOT_CYCLE_MIN_LENGTH = 3          # 最小扭结环路长度
    KNOT_STABILITY_DECAY = 0.98        # 每次遗忘周期的稳定性衰减
    KNOT_CONSOLIDATION_RATE = 0.05     # 每次巩固的提升速率

    def __init__(self, universe: ConstructiveUniverse):
        self.universe = universe
        self.knots: Dict[str, MemoryKnot] = {}
        self._knot_counter = 0
        self.consolidation_count = 0
        self.forgotten_count = 0

    # ── 扭结检测 ─────────────────────────────────────────────────────────

    def detect_knots(self) -> List[MemoryKnot]:
        """
        检测概念空间中的自扭结结构。

        算法：
          1. 构建概念相似度图
          2. 寻找长度 ≥ 3 的高相似度环
          3. 对每个环计算"扭结不变量"
          4. 将检测到的扭结注册到记忆中
        """
        new_knots = []

        concepts = list(self.universe.concepts.values())
        if len(concepts) < self.KNOT_CYCLE_MIN_LENGTH:
            return new_knots

        # 性能保护: 概念过多时采样
        MAX_KNOT_CONCEPTS = 60
        if len(concepts) > MAX_KNOT_CONCEPTS:
            # 采样最新添加的概念 (最近学习的最有可能形成新扭结)
            sampled = sorted(concepts, key=lambda c: c.layer, reverse=True)[:MAX_KNOT_CONCEPTS]
            # 加上已有高扭结度的概念
            existing_knotted = [c for c in concepts if c.knottedness > 0.5 and c not in sampled]
            sampled = sampled + existing_knotted[:20]
        else:
            sampled = concepts

        # 步骤 1: 构建相似度矩阵
        n = len(sampled)
        sim_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                sim = sampled[i].similarity_to(sampled[j])
                sim_matrix[i, j] = sim
                sim_matrix[j, i] = sim

        # 步骤 2: 寻找高相似度三元组 (最小扭结环)
        visited_triples = set()
        max_new_knots = 50   # 每次检测最多新增扭结数 (降低防止爆炸)

        for i in range(n):
            if len(new_knots) >= max_new_knots:
                break
            for j in range(i + 1, n):
                if len(new_knots) >= max_new_knots:
                    break
                if abs(sim_matrix[i, j]) < self.KNOT_SIMILARITY_THRESHOLD:
                    continue
                for k in range(j + 1, n):
                    if len(new_knots) >= max_new_knots:
                        break
                    if (abs(sim_matrix[j, k]) < self.KNOT_SIMILARITY_THRESHOLD or
                        abs(sim_matrix[k, i]) < self.KNOT_SIMILARITY_THRESHOLD):
                        continue

                    triple_key = (sampled[i].uid, sampled[j].uid, sampled[k].uid)
                    if triple_key in visited_triples:
                        continue
                    visited_triples.add(triple_key)

                    # 计算扭结不变量: 基于三向相似度的几何平均
                    sims = [abs(sim_matrix[i, j]),
                           abs(sim_matrix[j, k]),
                           abs(sim_matrix[k, i])]
                    invariant = float(np.prod(sims) ** (1 / 3))

                    # 创建扭结 (使用 sampled 中的索引映射回原始 concepts)
                    orig_indices = []
                    for s_c in [sampled[i], sampled[j], sampled[k]]:
                        for idx, oc in enumerate(concepts):
                            if oc.uid == s_c.uid:
                                orig_indices.append(idx)
                                break

                    knot = self._create_knot(
                        member_indices=orig_indices,
                        concepts=concepts,
                        invariant=invariant
                    )
                    new_knots.append(knot)
                    self.knots[knot.knot_id] = knot

                    # 更新概念扭结度
                    for idx in orig_indices:
                        concepts[idx].knottedness = max(
                            concepts[idx].knottedness,
                            invariant
                        )

        return new_knots

    def _create_knot(self, member_indices: List[int],
                     concepts: List[Concept],
                     invariant: float) -> MemoryKnot:
        """创建记忆扭结"""
        self._knot_counter += 1
        uid = f"knot_{self._knot_counter}"

        member_uids = [concepts[i].uid for i in member_indices]
        # 稳定性与扭结不变量正相关
        stability = min(1.0, invariant * 2.0)

        return MemoryKnot(
            knot_id=uid,
            member_uids=member_uids,
            knot_invariant=invariant,
            stability=stability,
            formation_layer=len(self.universe.concepts),
        )

    # ── 记忆巩固 ─────────────────────────────────────────────────────────

    def consolidate(self) -> Dict:
        """
        记忆巩固: 增强已有扭结的稳定性。

        模拟睡眠中的记忆巩固过程：
          - 高访问频率的扭结稳定性上升
          - 新形成的扭结获得初始巩固
          - 计算全局记忆健康度
        """
        self.consolidation_count += 1
        consolidated = 0

        for knot in self.knots.values():
            old_stability = knot.stability

            # 巩固规则:
            # 1. 被访问过的扭结获得更多稳定
            if knot.access_count > 0:
                knot.stability += self.KNOT_CONSOLIDATION_RATE * knot.access_count
                knot.access_count = 0

            # 2. 自然巩固: 扭结不变量高的自然更稳定
            knot.stability += self.KNOT_CONSOLIDATION_RATE * knot.knot_invariant

            # 3. 上限钳制
            knot.stability = min(1.0, knot.stability)

            if knot.stability > old_stability + 1e-10:
                consolidated += 1

        return {
            "consolidation_round": self.consolidation_count,
            "total_knots": len(self.knots),
            "consolidated_knots": consolidated,
            "avg_stability": float(np.mean([k.stability for k in self.knots.values()]))
            if self.knots else 0.0,
        }

    # ── 遗忘机制 ─────────────────────────────────────────────────────────

    def forget(self, threshold: float = 0.15) -> List[str]:
        """
        遗忘低稳定性的扭结和相关概念。

        这是 DAS-AGI 的"突触修剪"机制：
          - 稳定性低于阈值的扭结被移除
          - 仅属于被移除扭结的概念也被清理
        """
        removed_knots = []
        removed_uids = set()

        for knot_id, knot in list(self.knots.items()):
            # 衰减
            knot.stability *= self.KNOT_STABILITY_DECAY

            if knot.stability < threshold:
                removed_knots.append(knot_id)
                removed_uids.update(knot.member_uids)
                del self.knots[knot_id]

        # 清理孤立概念
        for uid in list(removed_uids):
            # 检查该概念是否还被其他扭结引用
            still_referenced = any(
                uid in k.member_uids for k in self.knots.values()
            )
            if not still_referenced and uid in self.universe.concepts:
                del self.universe.concepts[uid]
                self.forgotten_count += 1

        return removed_knots

    # ── 记忆召回 ─────────────────────────────────────────────────────────

    def recall(self, query_vector: np.ndarray, top_k: int = 5) -> List[Tuple[Concept, float]]:
        """
        通过扭结拓扑召回相关概念。

        给定一个查询向量，找到与之在扭结网络中关联最强的概念。
        这利用了 Corollary 3.6: 扭结连接的概念具有语义关联。
        """
        concepts = list(self.universe.concepts.values())
        if not concepts:
            return []

        # 计算查询与所有概念的相似度
        sims = []
        for c in concepts:
            sim = float(np.dot(query_vector, c.vector) /
                       (np.linalg.norm(query_vector) * c.norm + 1e-10))
            # 扭结度加成
            boosted_sim = sim * (1.0 + c.knottedness)
            sims.append((c, boosted_sim))

        # 排序
        sims.sort(key=lambda x: x[1], reverse=True)

        # 更新访问计数
        for c, _ in sims[:top_k]:
            for knot in self.knots.values():
                if c.uid in knot.member_uids:
                    knot.access_count += 1

        return sims[:top_k]

    def recall_by_knot(self, concept_uid: str) -> List[Concept]:
        """通过扭结关联召回: 给定一个概念，找到所有与之共扭结的概念"""
        related_uids = set()
        for knot in self.knots.values():
            if concept_uid in knot.member_uids:
                related_uids.update(knot.member_uids)

        related_uids.discard(concept_uid)
        return [self.universe.concepts[uid] for uid in related_uids
                if uid in self.universe.concepts]

    # ── 统计与诊断 ───────────────────────────────────────────────────────

    def stats(self) -> Dict:
        if not self.knots:
            return {
                "total_knots": 0,
                "avg_invariant": 0.0,
                "avg_stability": 0.0,
                "max_knottedness": 0.0,
            }

        return {
            "total_knots": len(self.knots),
            "avg_invariant": float(np.mean([k.knot_invariant for k in self.knots.values()])),
            "avg_stability": float(np.mean([k.stability for k in self.knots.values()])),
            "max_knottedness": float(max(c.knottedness for c in self.universe.concepts.values())) if self.universe.concepts else 0.0,
            "consolidation_rounds": self.consolidation_count,
            "forgotten_concepts": self.forgotten_count,
            "active_concepts": len(self.universe.concepts),
        }
