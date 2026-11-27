"""
DAS-AGI: 基于方向构造公理系统的通用人工智能

完整整合：
  - DAS 三公理引擎 (core.py)
  - Clifford 代数桥接 (clifford.py)
  - 自扭结记忆 (memory.py)
  - DAS 推理引擎 (reasoning.py)

提供：
  - 知识获取与编码
  - 自主进化循环
  - 联网学习能力
  - 自我诊断与优化
"""

import numpy as np
import time
import json
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime

from .core import (
    Concept, ConstructiveUniverse, DirectionalGroup, DASAxiomSystem
)
from .clifford import CliffordAlgebra, AnalogicalReasoner
from .memory import SelfKnottingMemory
from .reasoning import DASReasoner, Inference


@dataclass
class LearningObservation:
    """一次学习观察"""
    timestamp: str
    source: str                    # "web", "manual", "inference"
    query: str
    concepts_added: int
    dimensions_added: int
    knots_detected: int
    inferences_made: int
    cycle_duration_s: float


class DASAGI:
    """
    DAS-AGI 全自主进化系统

    通过 DAS 公理系统的三个核心操作实现持续学习：
      1. 对偶生成 (Axiom I): 每个新知识生成其反面
      2. 正交扩展 (Axiom II): 新领域独立于已有知识
      3. 度规保持 (Axiom III): 知识的本质特征不可变
    """

    def __init__(self, name: str = "DAS-AGI",
                 initial_dimension: int = 4,
                 enable_clifford: bool = True):
        self.name = name
        self.universe = ConstructiveUniverse(f"{name}-Universe")
        self.memory = SelfKnottingMemory(self.universe)
        self.reasoner = DASReasoner(self.universe, self.memory)

        # 学习历史
        self.learning_history: List[LearningObservation] = []
        self.total_cycles = 0
        self.start_time = datetime.now()

        # 初始化基础概念空间
        self._initialize_concept_space(initial_dimension)

        # 知识库
        self.knowledge_topics: Dict[str, List[str]] = {}

        if enable_clifford and initial_dimension >= 2:
            print(f"[{self.name}] Clifford algebra Cl({min(initial_dimension, 6)}) enabled for geometric reasoning")

    def _initialize_concept_space(self, dim: int):
        """
        初始化概念空间

        从零维开始，通过公理 I 和公理 II 逐步构建初始维度。
        """
        for step in range(dim):
            if step == 0:
                # 创建第一个对偶对
                seed = np.random.randn(1) if step == 0 else np.zeros(step + 1)
                self.universe.generate_dual_pair(seed, f"axis_{step}")
            else:
                self.universe.orthogonal_extension(force=True)  # 初始化阶段强制扩展

        print(f"[{self.name}] Initialized concept space: dim={self.universe.G.n}, "
              f"|G|={self.universe.G.order}, concepts={self.universe.size}")

    # ── 知识获取 ─────────────────────────────────────────────────────────

    def learn_text(self, text: str, topic: str = "general",
                   source: str = "manual") -> LearningObservation:
        """
        从文本学习

        处理流程:
          1. 将文本编码为 DAS 概念向量
          2. 应用公理 I: 生成对偶概念
          3. 若概念饱和，应用公理 II: 扩展维度
          4. 检测自扭结 (Corollary 3.6)
          5. 尝试推理

        Returns:
            学习观察记录
        """
        start = time.time()
        concepts_before = self.universe.size
        dims_before = self.universe.G.n

        # 步骤 1: 提取关键概念
        key_phrases = self._extract_key_phrases(text)
        added = 0

        for phrase in key_phrases:
            # 编码为向量
            vec = self._encode_phrase(phrase)

            # 公理 I: 生成对偶对 (核心学习操作)
            try:
                c_pos, c_neg = self.universe.generate_dual_pair(
                    vec, name=phrase, properties={"topic": topic, "source": source}
                )
                added += 2

                # 记录主题
                if topic not in self.knowledge_topics:
                    self.knowledge_topics[topic] = []
                self.knowledge_topics[topic].extend([c_pos.name, c_neg.name])

            except Exception:
                continue

        # 步骤 2: 检查是否需要维度扩展 (带密度保护)
        density = self.universe.size / max(1, self.universe.G.n)
        if (self.universe.size > 20 and self.universe.G.n < 8 and
            density >= ConstructiveUniverse.MIN_CONCEPT_DENSITY):
            try:
                self.universe.orthogonal_extension()
            except RuntimeError:
                pass  # 密度不足, 跳过扩展

        # 步骤 3: 检测自扭结
        knots = self.memory.detect_knots()

        # 步骤 4: 推理
        if self.universe.concepts:
            inferences = self.reasoner.synthesize(
                text[:200], top_k=min(3, len(self.universe.concepts))
            )
        else:
            inferences = []

        # 步骤 5: 记忆巩固
        self.memory.consolidate()

        elapsed = time.time() - start

        obs = LearningObservation(
            timestamp=datetime.now().isoformat(),
            source=source,
            query=text[:100],
            concepts_added=added,
            dimensions_added=self.universe.G.n - dims_before,
            knots_detected=len(knots),
            inferences_made=len(inferences),
            cycle_duration_s=elapsed,
        )
        self.learning_history.append(obs)
        self.total_cycles += 1

        print(f"[{self.name}] Learned {added} concepts from "
              f"'{text[:50]}...' ({elapsed:.2f}s) "
              f"| knots: {len(knots)} | inferences: {len(inferences)}")

        return obs

    def learn_from_web_results(self, results: List[Dict],
                               topic: str = "web") -> LearningObservation:
        """
        从网络搜索结果学习

        Args:
            results: [{"title": ..., "snippet": ..., "url": ...}, ...]
        """
        combined_text = " ".join(
            r.get("title", "") + " " + r.get("snippet", "")
            for r in results[:10]
        )
        return self.learn_text(combined_text, topic=topic, source="web")

    def learn_from_knowledge_items(self, items: List[str],
                                   topic: str = "structured") -> LearningObservation:
        """
        从结构化知识条目学习 (如: ["猫是哺乳动物", "狗是哺乳动物", ...])
        """
        combined = " ".join(items)
        return self.learn_text(combined, topic=topic, source="structured")

    # ── 自主进化循环 ─────────────────────────────────────────────────────

    def evolution_cycle(self, sleep_s: float = 2.0) -> Dict:
        """
        执行一次完整的自主进化循环

        循环包含:
          1. 自扭结检测 — 发现新的稳定知识结构
          2. 记忆巩固 — 强化重要知识
          3. 遗忘清理 — 移除不稳定概念
          4. 推理综合 — 生成新知识
          5. 自我诊断 — 评估系统健康度
        """
        cycle_start = time.time()
        events = []

        # 1. 自扭结检测
        knots_before = len(self.memory.knots)
        new_knots = self.memory.detect_knots()
        if new_knots:
            events.append(f"Detected {len(new_knots)} new knowledge knots")

        # 2. 记忆巩固
        consol = self.memory.consolidate()
        if consol.get("consolidated_knots", 0) > 0:
            events.append(f"Consolidated {consol['consolidated_knots']} memory knots")

        # 3. 遗忘
        removed = self.memory.forget(threshold=0.1)
        if removed:
            events.append(f"Pruned {len(removed)} unstable memory knots")

        # 4. 不变量推理
        inv_inferences = self.reasoner.invariant_reason()
        if inv_inferences:
            events.append(f"Discovered {len(inv_inferences)} new invariants")

        # 5. 维度健康检查 (带密度保护)
        density = self.universe.size / max(1, self.universe.G.n)
        if (self.universe.size > 30 and
            density >= ConstructiveUniverse.MIN_CONCEPT_DENSITY and
            self.universe.G.n < ConstructiveUniverse.MAX_DIMENSION):
            try:
                msg = self.universe.orthogonal_extension()
                events.append(msg)
            except RuntimeError as e:
                events.append(f"Extension skipped: {e}")

        elapsed = time.time() - cycle_start

        # 若需要延迟 (模拟人类速度)
        if sleep_s > 0 and elapsed < sleep_s:
            time.sleep(sleep_s - elapsed)
            elapsed = sleep_s

        result = {
            "cycle": self.total_cycles,
            "elapsed_s": elapsed,
            "events": events,
            "universe_dim": self.universe.G.n,
            "universe_concepts": self.universe.size,
            "total_knots": len(self.memory.knots),
            "inferences": len(self.reasoner.inference_log),
        }
        self.total_cycles += 1
        return result

    def run_autonomous_loop(self, cycles: int = 30,
                            sleep_interval_s: float = 1.0,
                            callback: Optional[callable] = None) -> List[Dict]:
        """
        运行自主进化循环

        模拟 24 小时连续学习过程 (按比例缩减)

        Args:
            cycles: 循环次数 (30 ≈ 模拟 24 小时)
            sleep_interval_s: 每次循环间隔秒数
            callback: 每周期回调 (接收 cycle_result dict)
        """
        history = []

        print(f"\n{'='*60}")
        print(f"  DAS-AGI Autonomous Evolution Loop")
        print(f"  Cycles: {cycles} | Interval: {sleep_interval_s}s")
        print(f"  Start:  {self.universe.summary()}")
        print(f"{'='*60}\n")

        for i in range(cycles):
            result = self.evolution_cycle(sleep_s=sleep_interval_s)
            history.append(result)

            if callback:
                callback(result)

            # 定期摘要
            if (i + 1) % 5 == 0 or i == 0:
                knots = self.memory.stats()
                print(f"  Cycle {i+1}/{cycles}: "
                      f"concepts={result['universe_concepts']}, "
                      f"knots={result['total_knots']}, "
                      f"dim={result['universe_dim']}, "
                      f"inf={result['inferences']}, "
                      f"stability={knots.get('avg_stability', 0):.3f}")

        print(f"\n  DAS-AGI Loop complete. {cycles} cycles finished.")

        return history

    # ── 查询与推理 ───────────────────────────────────────────────────────

    def query(self, text: str, top_k: int = 5) -> Dict:
        """
        查询系统: 给定问题，返回推理结果

        流程:
          1. 编码查询
          2. 通过扭结记忆召回相关概念
          3. 执行多类型推理
          4. 返回综合结果
        """
        if not self.universe.concepts:
            return {"error": "No knowledge in universe", "results": []}

        # 编码查询
        query_vec = self.reasoner._simple_embed(text)

        # 记忆召回
        recalled = self.memory.recall(query_vec, top_k=top_k)

        # 推理
        inferences = self.reasoner.synthesize(text, top_k=min(top_k, len(recalled)))

        # 组装结果
        results = []
        for concept, score in recalled:
            results.append({
                "concept": concept.name,
                "similarity": float(score),
                "knottedness": concept.knottedness,
                "layer": concept.layer,
            })

        return {
            "query": text,
            "recalled_concepts": results,
            "inferences": [
                {
                    "type": inf.inference_type,
                    "conclusion": inf.conclusion,
                    "confidence": inf.confidence,
                }
                for inf in inferences
            ],
            "universe_state": {
                "dim": self.universe.G.n,
                "concepts": self.universe.size,
                "knots": len(self.memory.knots),
            },
        }

    # ── 自我诊断 ─────────────────────────────────────────────────────────

    def diagnose(self) -> Dict:
        """系统自诊断"""
        memory_stats = self.memory.stats()
        reasoner_stats = self.reasoner.stats()

        # 公理验证
        validator = DASAxiomSystem()
        validator.universe = self.universe
        axiom_results = validator.validate_all_axioms()

        return {
            "name": self.name,
            "uptime": str(datetime.now() - self.start_time),
            "total_cycles": self.total_cycles,
            "universe": {
                "dimension": self.universe.G.n,
                "group_order": self.universe.G.order,
                "concepts": self.universe.size,
                "topics": list(self.knowledge_topics.keys()),
            },
            "memory": memory_stats,
            "reasoning": reasoner_stats,
            "axiom_validation": [
                {"axiom": r["axiom"], "passed": r.get("passed", False)}
                for r in axiom_results
            ],
            "learning": {
                "total_observations": len(self.learning_history),
                "total_concepts_learned": sum(
                    obs.concepts_added for obs in self.learning_history
                ),
                "avg_cycle_time_s": float(np.mean([
                    obs.cycle_duration_s for obs in self.learning_history
                ])) if self.learning_history else 0.0,
            },
        }

    def export_state(self) -> Dict:
        """导出完整系统状态"""
        return {
            "name": self.name,
            "version": "1.0",
            "dimension": self.universe.G.n,
            "group_order": self.universe.G.order,
            "concepts": {
                uid: {
                    "name": c.name,
                    "norm": float(c.norm),
                    "layer": c.layer,
                    "knottedness": c.knottedness,
                    "vector": c.vector.tolist()[:10],  # 截断
                }
                for uid, c in list(self.universe.concepts.items())[:50]
            },
            "memory_knots": len(self.memory.knots),
            "inference_count": len(self.reasoner.inference_log),
            "knowledge_topics": self.knowledge_topics,
            "total_cycles": self.total_cycles,
        }

    def import_state(self, state: Dict) -> bool:
        """
        从 export_state() 导出的状态恢复系统

        恢复内容:
          - 方向群维度 (G ≃ (Z₂)^n)
          - 概念空间 (向量截断到导出长度, 不足补零)
          - 知识主题映射与周期计数

        注意: 记忆扭结与推理日志为过程性结构, 仅恢复计数统计,
        会在后续进化循环中自然重建。

        Returns:
            是否成功恢复
        """
        try:
            dim = int(state.get('dimension', 0))
            if dim < 0:
                dim = 0

            # 1. 恢复方向群维度 (不触发初始化概念生成)
            self.universe.set_dimension(dim)

            # 2. 恢复概念空间
            concepts = state.get('concepts', {})
            if isinstance(concepts, dict):
                restored = 0
                for uid, info in concepts.items():
                    if not isinstance(info, dict):
                        continue
                    name = info.get('name', uid)
                    vec = list(info.get('vector', []))
                    if not vec and dim > 0:
                        vec = [0.0] * dim
                    # 对齐维度: 截断或补零
                    if len(vec) > dim:
                        vec = vec[:dim]
                    elif len(vec) < dim:
                        vec = vec + [0.0] * (dim - len(vec))
                    arr = np.array(vec, dtype=float)
                    try:
                        c = self.universe.add_concept(name, arr,
                                                      properties={"restored": True,
                                                                  "layer": info.get('layer', 0),
                                                                  "knottedness": info.get('knottedness', 0.0)})
                        c.knottedness = float(info.get('knottedness', 0.0) or 0.0)
                        c.layer = int(info.get('layer', 0) or 0)
                        restored += 1
                    except Exception:
                        continue
            else:
                restored = 0

            # 3. 恢复知识主题
            topics = state.get('knowledge_topics', {})
            if isinstance(topics, dict):
                self.knowledge_topics = topics

            # 4. 恢复计数器
            self.total_cycles = int(state.get('total_cycles', 0) or 0)

            print(f"[{self.name}] State imported: dim={self.universe.G.n}, "
                  f"concepts={self.universe.size} (restored {restored}), "
                  f"topics={len(self.knowledge_topics)}, cycles={self.total_cycles}")
            return True
        except Exception as e:
            print(f"[{self.name}] State import failed: {e}")
            return False

    # ── 辅助方法 ─────────────────────────────────────────────────────────

    def _extract_key_phrases(self, text: str,
                             max_phrases: int = 10) -> List[str]:
        """
        从文本中提取关键短语

        简化实现: 基于词频和停用词过滤
        """
        # 简单分词
        words = text.lower().replace(".", " ").replace(",", " ")
        words = words.replace(";", " ").replace(":", " ").split()
        words = [w.strip() for w in words if len(w.strip()) > 2]

        # 停用词
        stopwords = {"the", "and", "for", "are", "but", "not", "you", "all",
                      "can", "had", "her", "was", "one", "our", "out", "has",
                      "have", "that", "this", "with", "from", "they", "will",
                      "been", "when", "what", "make", "like", "just", "into",
                      "over", "some", "such", "than", "then", "them", "very",
                      "about", "also", "many"}

        # 提取有意义的词对 (bigrams)
        phrases = []
        for i in range(len(words) - 1):
            if (words[i] not in stopwords and
                len(words[i]) > 2 and
                len(words[i+1]) > 2):
                phrase = f"{words[i]}_{words[i+1]}"
                if phrase not in phrases:
                    phrases.append(phrase)

        return phrases[:max_phrases]

    def _encode_phrase(self, phrase: str) -> np.ndarray:
        """
        将短语编码为 DAS 概念空间中的向量

        使用字符 n-gram 哈希在现有维度空间内生成分布表示。
        """
        dim = max(self.universe.G.n, 1)  # 与概念向量维度严格一致
        vec = np.zeros(dim)

        # 字符三元组特征
        s = phrase.lower()
        for i in range(len(s) - 2):
            h = abs(hash(s[i:i + 3])) % dim
            vec[h] += 1.0

        # 字符一元组位置加权
        for i, ch in enumerate(s):
            h = abs(hash(ch)) % dim
            vec[h] += 0.1 / (i + 1)

        # 归一化
        norm = np.linalg.norm(vec)
        if norm > 1e-10:
            vec = vec / norm
        else:
            vec = np.random.randn(dim)
            vec = vec / np.linalg.norm(vec)

        return vec

    def __repr__(self):
        return (f"DASAGI('{self.name}', dim={self.universe.G.n}, "
                f"concepts={self.universe.size}, knots={len(self.memory.knots)})")
