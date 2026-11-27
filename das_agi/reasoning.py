"""
DAS-AGI 推理引擎

整合 DAS 三公理与 Clifford 代数桥接，提供高级推理能力：
  1. 对偶推理 (Axiom I): 从正题生成反题
  2. 类比推理 (Clifford): A:B :: C:D
  3. 不变量发现 (Axiom III): 提取本质特征
  4. 知识综合: 跨维度信息整合
"""

import numpy as np
from typing import List, Tuple, Dict, Optional, Set
from dataclasses import dataclass
from itertools import combinations

from .core import Concept, ConstructiveUniverse, DirectionalGroup, DASAxiomSystem
from .clifford import CliffordAlgebra, AnalogicalReasoner
from .memory import SelfKnottingMemory


@dataclass
class Inference:
    """推理结果"""
    inference_type: str       # "dual", "analogy", "invariant", "synthesis"
    premises: List[str]       # 前提概念名
    conclusion: str           # 结论描述
    confidence: float         # 置信度 [0, 1]
    supporting_concepts: List[str]  # 支持该推理的概念
    details: Dict             # 额外细节


class DASReasoner:
    """
    DAS 推理引擎

    将 DAS 公理系统应用于实际推理任务。
    """

    def __init__(self, universe: ConstructiveUniverse,
                 memory: Optional[SelfKnottingMemory] = None):
        self.universe = universe
        self.memory = memory
        self.clifford: Optional[CliffordAlgebra] = None
        self.analogy_engine: Optional[AnalogicalReasoner] = None
        self.inference_log: List[Inference] = []

        # 初始化 Clifford 代数 (如果有足够的维度)
        if universe.G.n >= 2:
            try:
                cliff_n = min(universe.G.n, CliffordAlgebra.MAX_MATRIX_DIM)
                self.clifford = CliffordAlgebra(cliff_n)
                self.analogy_engine = AnalogicalReasoner(self.clifford)
            except ValueError:
                pass

    # ── 对偶推理 (Axiom I) ───────────────────────────────────────────────

    def dual_reason(self, concept: Concept) -> Optional[Inference]:
        """
        对偶推理: 给定一个概念，推理其反题。

        应用场景：
          - "成功" → "失败" (对偶对)
          - "有序" → "混沌"
          - "粒子" → "反粒子"
        """
        # 查找对偶伙伴
        dual = None
        if concept.generating_pair is not None:
            for c in self.universe.concepts.values():
                if hash(c.uid) == concept.generating_pair:
                    dual = c
                    break

        if dual is None:
            # 没有显式对偶，通过群作用计算
            if self.universe.G.n > 0:
                dual_vec = self.universe.G.act_on_vector(1, concept.vector)
                # 寻找最接近的概念
                best_match = None
                best_sim = -2.0
                for c in self.universe.concepts.values():
                    if c.uid == concept.uid:
                        continue
                    sim = float(np.dot(dual_vec, c.vector) /
                               (np.linalg.norm(dual_vec) * c.norm + 1e-10))
                    if sim > best_sim:
                        best_sim = sim
                        best_match = c
                if best_match and best_sim > 0.5:
                    dual = best_match

        if dual is None:
            return None

        inference = Inference(
            inference_type="dual",
            premises=[concept.name],
            conclusion=f"~{concept.name} ↔ {dual.name}",
            confidence=abs(concept.similarity_to(dual)) if dual else 0.0,
            supporting_concepts=[dual.name] if dual else [],
            details={"similarity": concept.similarity_to(dual) if dual else None}
        )
        self.inference_log.append(inference)
        return inference

    # ── 类比推理 (Clifford Bridge) ───────────────────────────────────────

    def analogy_reason(self, source_plus: Concept, source_minus: Concept,
                       target_plus: Concept) -> Optional[Inference]:
        """
        类比推理: A:B :: C:?

        使用 Clifford 代数将 A→B 的旋转应用于 C，得到 D。
        """
        if self.analogy_engine is None:
            return None

        try:
            target_minus_vec, confidence, angles = self.analogy_engine.find_analogy(
                source_plus.vector,
                source_minus.vector,
                target_plus.vector,
            )

            # 归一化结果
            norm = np.linalg.norm(target_minus_vec)
            if norm > 1e-10:
                target_minus_vec = target_minus_vec / norm

            # 生成结论名称
            conclusion = f"analogy({source_plus.name}:{source_minus.name} :: "
            conclusion += f"{target_plus.name}:D) → D ≈ {target_minus_vec[:3]}..."

            inference = Inference(
                inference_type="analogy",
                premises=[source_plus.name, source_minus.name, target_plus.name],
                conclusion=conclusion,
                confidence=confidence,
                supporting_concepts=[],
                details={
                    "target_vector": target_minus_vec.tolist(),
                    "rotation_angles": angles,
                    "clifford_dim": self.clifford.n if self.clifford else 0,
                }
            )
            self.inference_log.append(inference)
            return inference

        except Exception as e:
            return None

    # ── 不变量推理 (Axiom III) ───────────────────────────────────────────

    def invariant_reason(self) -> List[Inference]:
        """
        不变量推理: 发现概念空间中的本质特征。

        公理 III 指出：刚性的性质 = 群表示的不可约成分。
        在实践中 = 在群作用下保持不变的概念相似度模式。
        """
        invariants = self.universe.discover_invariants()
        inferences = []

        # 从对偶相似度不变量推理
        for inv in invariants:
            if inv["type"] == "dual_similarity_invariance":
                mean_dual_sim = inv.get("mean", 0)
                conclusion = (
                    f"对偶对之间的相似度恒为 {mean_dual_sim:.2f}，"
                    f"表明 DAS 空间中的对偶关系是一个刚性不变量。"
                )
                inf = Inference(
                    inference_type="invariant",
                    premises=["Axiom I & III"],
                    conclusion=conclusion,
                    confidence=0.95 if abs(mean_dual_sim + 1.0) < 0.1 else 0.5,
                    supporting_concepts=[],
                    details=inv,
                )
                inferences.append(inf)
                self.inference_log.append(inf)

            elif inv["type"] == "norm_invariance" and inv.get("constant"):
                inf = Inference(
                    inference_type="invariant",
                    premises=["Axiom III"],
                    conclusion="向量模长在所有群作用下保持不变，验证了度规不变性。",
                    confidence=1.0,
                    supporting_concepts=[],
                    details=inv,
                )
                inferences.append(inf)
                self.inference_log.append(inf)

        return inferences

    # ── 综合推理 ─────────────────────────────────────────────────────────

    def synthesize(self, query: str,
                   top_k: int = 3) -> List[Inference]:
        """
        综合推理: 结合对偶、类比、不变量进行多层次推理。

        这是 DAS-AGI 的核心推理方法。
        """
        inferences = []

        # 步骤 1: 通过记忆召回相关概念
        if self.memory and self.universe.concepts:
            # 将 query 编码为简单向量 (hash-based embedding)
            query_vec = self._simple_embed(query)
            related = self.memory.recall(query_vec, top_k=top_k)

            rel_concepts = [c for c, score in related]
            if len(rel_concepts) >= 2:
                # 对每个相关概念进行对偶推理
                for c in rel_concepts[:2]:
                    inf = self.dual_reason(c)
                    if inf:
                        inferences.append(inf)

                # 如果至少有 3 个概念，尝试类比推理
                if len(rel_concepts) >= 3 and self.analogy_engine:
                    inf = self.analogy_reason(
                        rel_concepts[0], rel_concepts[1], rel_concepts[2]
                    )
                    if inf:
                        inferences.append(inf)

        # 步骤 2: 不变量推理
        inv_infs = self.invariant_reason()
        inferences.extend(inv_infs)

        return inferences

    def _simple_embed(self, text: str, dim: Optional[int] = None) -> np.ndarray:
        """简单文本嵌入: 基于字符 n-gram 哈希的向量化"""
        if dim is None:
            dim = max(self.universe.G.n, 1)  # 与概念向量维度严格一致

        vec = np.zeros(dim)

        # 字符三元组哈希
        text_lower = text.lower()
        for i in range(len(text_lower) - 2):
            trigram = text_lower[i:i + 3]
            h = hash(trigram) % dim
            vec[h] += 1.0

        # 归一化
        norm = np.linalg.norm(vec)
        if norm > 1e-10:
            vec = vec / norm

        return vec

    # ── 诊断 ─────────────────────────────────────────────────────────────

    def stats(self) -> Dict:
        return {
            "total_inferences": len(self.inference_log),
            "inference_types": {
                t: sum(1 for i in self.inference_log if i.inference_type == t)
                for t in set(i.inference_type for i in self.inference_log)
            },
            "avg_confidence": float(np.mean([i.confidence for i in self.inference_log]))
            if self.inference_log else 0.0,
            "clifford_enabled": self.clifford is not None,
            "clifford_dim": self.clifford.n if self.clifford else 0,
            "analogy_enabled": self.analogy_engine is not None,
        }
