"""
DAS-AGI 助手层 — 将进化系统转化为实用的本地 AGI 助手

核心能力:
  1. 知识查询 — 基于 DAS 概念空间的语义问答
  2. 类比推理 — A:B :: C:D 类型推理
  3. 对偶分析 — 自动生成正反观点
  4. 知识综合 — 跨领域概念融合
  5. 持续学习 — 从对话中更新知识库
  6. 工具调用 — 文件/搜索/代码执行

用法:
  from das_agi.assistant import DASAssistant
  asst = DASAssistant()
  asst.ask("量子力学和广义相对论有什么联系？")
"""

import sys, os, json, time, hashlib, re
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from das_agi.core import ConstructiveUniverse, Concept, DirectionalGroup
from das_agi.memory import SelfKnottingMemory
from das_agi.reasoning import DASReasoner
from das_agi.clifford import CliffordAlgebra, AnalogicalReasoner
from das_agi.agi import DASAGI
from das_agi.embedding import get_embedding, SemanticEmbedding


@dataclass
class AssistantResponse:
    """助手响应"""
    query: str
    answer: str
    reasoning_path: List[str]     # 推理路径
    relevant_concepts: List[str]   # 相关概念
    confidence: float
    inferences_used: List[str]     # 使用的推理类型
    timestamp: str


class DASAssistant:
    """
    DAS-AGI 本地助手

    整合 DAS 进化系统的推理能力，提供可用的 AGI 助手接口。
    支持持续学习：每次对话都会更新概念空间。
    """

    def __init__(self, state_dir: str = "./das_agi_state",
                 log_dir: str = "./das_agi_logs"):
        self.state_dir = Path(state_dir)
        self.log_dir = Path(log_dir)

        # 初始化或加载 AGI 核心
        self.agi = DASAGI(name="AssistantAGI", initial_dimension=6,
                          enable_clifford=True)

        # 推理引擎
        self.reasoner = DASReasoner(self.agi.universe, self.agi.memory)

        # 语义嵌入层 (替代字符hash)
        self.embedding = get_embedding(
            target_dim=max(self.agi.universe.G.n, 64),
            cache_path=str(self.state_dir / "embedding.pkl")
        )

        # 对话历史
        self.conversation_history: List[Dict] = []
        self._load_state()

        # 启动时初始化基础概念
        self._bootstrap_knowledge()

        print(f"[Assistant] DAS-AGI Assistant ready | "
              f"dim={self.agi.universe.G.n} | "
              f"concepts={self.agi.universe.size} | "
              f"knots={len(self.agi.memory.knots)} | "
              f"embedding={'TF-IDF' if self.embedding.is_fitted else 'hash'}")

    # ── 核心接口 ──────────────────────────────────────────────────────

    def ask(self, query: str, top_k: int = 5) -> AssistantResponse:
        """
        向 AGI 助手提问

        处理流程:
          1. 编码查询到 DAS 概念空间
          2. 通过扭结记忆召回相关概念
          3. 执行多层推理 (对偶/类比/不变量)
          4. 综合生成回答
          5. 记录对话并更新知识
        """
        start_time = time.time()

        # 1. 编码查询
        query_vec = self._encode(query)

        # 2. 记忆召回
        recalled = self.agi.memory.recall(query_vec, top_k=top_k)

        # 3. 推理
        inferences = self.reasoner.synthesize(query, top_k=min(top_k, len(recalled)))

        # 4. 生成回答
        answer, reasoning_path = self._generate_answer(
            query, recalled, inferences
        )

        # 5. 置信度评估
        confidence = self._estimate_confidence(recalled, inferences)

        # 6. 学习反馈
        self._learn_from_query(query, query_vec, recalled)

        response = AssistantResponse(
            query=query,
            answer=answer,
            reasoning_path=reasoning_path,
            relevant_concepts=[c.name for c, _ in recalled[:top_k]],
            confidence=confidence,
            inferences_used=[inf.inference_type for inf in inferences],
            timestamp=datetime.now().isoformat(),
        )

        self.conversation_history.append({
            "query": query, "answer": answer,
            "confidence": confidence, "time": response.timestamp
        })

        return response

    def analogy(self, a: str, b: str, c: str) -> Dict:
        """
        DAS 类比推理: A:B :: C:?

        使用 Clifford 代数双向量的旋转操作。
        """
        # 编码 A, B, C
        va = self._encode(a)
        vb = self._encode(b)
        vc = self._encode(c)

        # 搜索或创建概念
        ca = self._find_or_create_concept(a, va)
        cb = self._find_or_create_concept(b, vb)
        cc = self._find_or_create_concept(c, vc)

        # 尝试 Clifford 类比推理
        if self.reasoner.analogy_engine:
            try:
                d_vec, conf, angles = self.reasoner.analogy_engine.find_analogy(
                    ca.vector, cb.vector, cc.vector
                )
                # 在概念空间中搜索最接近 D 的概念
                d_name = self._find_closest_concept_name(d_vec)
                return {
                    "analogy": f"{a}:{b} :: {c}:{d_name}",
                    "confidence": conf,
                    "d_vector": d_vec[:6].tolist(),
                    "rotation_angles": [round(a, 3) for a in angles[:4]],
                }
            except Exception as e:
                pass

        # 回退: 基于对偶相似度的简单类比
        sim_ab = ca.similarity_to(cb)
        # 搜索与 cc 相似度接近 sim_ab 的概念
        best = None
        best_diff = float('inf')
        for concept in self.agi.universe.concepts.values():
            if concept.uid in (ca.uid, cb.uid, cc.uid):
                continue
            sim = cc.similarity_to(concept)
            diff = abs(sim - sim_ab)
            if diff < best_diff:
                best_diff = diff
                best = concept

        if best:
            return {
                "analogy": f"{a}:{b} :: {c}:{best.name}",
                "confidence": max(0, 1 - best_diff),
                "method": "similarity_match",
            }

        return {"analogy": f"{a}:{b} :: {c}:?", "confidence": 0.1}

    def dual_analysis(self, topic: str) -> Dict:
        """
        对偶分析: 为主题生成正反观点

        利用公理 I 的对偶生成机制。
        修正: 确保对偶对的相似度为 -1.0 (完全反向)
        """
        vec = self._encode(topic)
        c_pos, c_neg = self.agi.universe.generate_dual_pair(
            vec, name=topic, properties={"type": "query"}
        )

        # 修正: 强制 c_neg = -c_pos (完全对偶)
        # 因为 generate_dual_pair 在高维空间中只翻转第一个分量
        c_neg.vector = -c_pos.vector.copy()

        # 查找与正反概念最相关的已有概念
        pos_related = self._find_related(c_pos, k=5)
        neg_related = self._find_related(c_neg, k=5)

        return {
            "topic": topic,
            "positive_perspective": {
                "concept": c_pos.name,
                "related": [c.name for c, _ in pos_related],
            },
            "negative_perspective": {
                "concept": c_neg.name,
                "related": [c.name for c, _ in neg_related],
            },
            "duality_similarity": c_pos.similarity_to(c_neg),
        }

    def synthesize(self, topics: List[str]) -> Dict:
        """
        知识综合: 跨领域概念融合

        将多个主题在 DAS 空间中正交组合，发现新的关联。
        """
        if len(topics) < 2:
            return {"error": "Need at least 2 topics"}

        vectors = []
        concepts = []
        for t in topics:
            v = self._encode(t)
            c = self._find_or_create_concept(t, v)
            vectors.append(v)
            concepts.append(c)

        # 计算质心
        centroid = np.mean(vectors, axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-10)

        # 找最接近质心的已有概念
        nearest = self._find_closest(centroid, k=5)

        # 发现正交维度 (主成分)
        if len(vectors) >= 2:
            diffs = []
            for i in range(len(vectors)):
                for j in range(i+1, len(vectors)):
                    d = vectors[i] - vectors[j]
                    d = d / (np.linalg.norm(d) + 1e-10)
                    diffs.append(d)
            orthogonal_axes = diffs[:3]
        else:
            orthogonal_axes = []

        return {
            "topics": topics,
            "synthesis_vector": centroid[:6].tolist(),
            "nearest_concepts": [c.name for c in nearest],
            "orthogonal_dimensions": len(orthogonal_axes),
            "cross_domain_potential": self._estimate_cross_domain(topics),
        }

    def learn(self, text: str, topic: str = "manual") -> Dict:
        """
        手动教 AI 新知识
        """
        obs = self.agi.learn_text(text, topic=topic, source="manual")
        return {
            "concepts_added": obs.concepts_added,
            "knots_detected": obs.knots_detected,
            "inferences": obs.inferences_made,
            "universe_size": self.agi.universe.size,
        }

    # ── 诊断 ──────────────────────────────────────────────────────────

    def status(self) -> Dict:
        mem = self.agi.memory.stats()
        return {
            "universe": {
                "dimension": self.agi.universe.G.n,
                "concepts": self.agi.universe.size,
                "group_order": self.agi.universe.G.order,
            },
            "memory": {
                "knots": mem["total_knots"],
                "avg_stability": mem["avg_stability"],
                "consolidations": mem["consolidation_rounds"],
            },
            "reasoning": {
                "total_inferences": len(self.reasoner.inference_log),
                "clifford_enabled": self.reasoner.clifford is not None,
            },
            "conversation": {
                "total_queries": len(self.conversation_history),
            },
            "learning": {
                "total_sessions": self.agi.total_cycles,
            },
        }

    def memory_dump(self, top_k: int = 20) -> List[Dict]:
        """导出最重要的记忆概念"""
        concepts = sorted(
            self.agi.universe.concepts.values(),
            key=lambda c: c.knottedness,
            reverse=True
        )
        return [
            {
                "name": c.name,
                "knottedness": c.knottedness,
                "layer": c.layer,
                "norm": c.norm,
            }
            for c in concepts[:top_k]
        ]

    # ── 内部方法 ──────────────────────────────────────────────────────

    def _encode(self, text: str) -> np.ndarray:
        """文本 → DAS 概念空间向量 (使用语义嵌入)"""
        # 使用 TF-IDF 语义嵌入
        vec = self.embedding.encode(text)

        # 如果 DAS 维度与嵌入维度不同，投影到 DAS 空间
        target_dim = max(self.agi.universe.G.n, 6)
        if len(vec) != target_dim:
            if len(vec) > target_dim:
                vec = vec[:target_dim]
            else:
                vec = np.pad(vec, (0, target_dim - len(vec)))

        norm = np.linalg.norm(vec)
        return vec / norm if norm > 1e-10 else np.random.randn(target_dim) / np.sqrt(target_dim)

    def _find_or_create_concept(self, name: str, vector: np.ndarray) -> Concept:
        for c in self.agi.universe.concepts.values():
            if c.name == name:
                return c
        return self.agi.universe.add_concept(name, vector)

    def _find_closest(self, vector: np.ndarray, k: int = 5) -> List[Concept]:
        scored = []
        for c in self.agi.universe.concepts.values():
            sim = float(np.dot(vector, c.vector) /
                       (np.linalg.norm(vector) * c.norm + 1e-10))
            scored.append((c, sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [c for c, _ in scored[:k]]

    def _find_closest_concept_name(self, vector: np.ndarray) -> str:
        closest = self._find_closest(vector, k=1)
        return closest[0].name if closest else "unknown"

    def _find_related(self, concept: Concept, k: int = 5) -> List[Tuple[Concept, float]]:
        scored = []
        for c in self.agi.universe.concepts.values():
            if c.uid == concept.uid:
                continue
            sim = concept.similarity_to(c)
            scored.append((c, sim))
        scored.sort(key=lambda x: abs(x[1]), reverse=True)
        return scored[:k]

    def _generate_answer(self, query: str,
                         recalled: List[Tuple[Concept, float]],
                         inferences) -> Tuple[str, List[str]]:
        """基于召回概念和推理生成自然语言回答"""
        reasoning_path = []

        if not recalled:
            return ("我目前还没有足够的背景知识来回答这个问题。"
                    "请尝试教我更多相关内容，或稍后再问。",
                    ["no_knowledge"])

        # 提取有意义的主题词
        top_concepts = [c for c, s in recalled[:8] if abs(s) > 0.1]
        topics = self._extract_topics(top_concepts)
        reasoning_path.append(f"retrieved {len(top_concepts)} concepts")

        # 根据推理类型生成不同的回答结构
        has_dual = any(inf.inference_type == "dual" for inf in inferences)
        has_analogy = any(inf.inference_type == "analogy" for inf in inferences)

        # 构建自然语言回答
        answer = self._synthesize_natural_response(
            query, topics, inferences, has_dual, has_analogy
        )

        if has_dual: reasoning_path.append("dual_reasoning")
        if has_analogy: reasoning_path.append("analogy_reasoning")
        for inf in inferences:
            if inf.inference_type == "invariant":
                reasoning_path.append("invariant_discovery")

        return answer, reasoning_path

    def _extract_topics(self, concepts: List[Concept]) -> List[str]:
        """从概念名中提取有意义的主题词，过滤无意义n-gram"""
        # 无意义词列表 (需要过滤的)
        noise_words = {
            'is the', 'the study', 'of the', 'and the', 'for the', 'in the',
            'can be', 'that are', 'which is', 'to the', 'by the', 'on the',
            'are the', 'was the', 'with the', 'from the', 'has been',
            'a set', 'set of', 'all of', 'one of', 'part of', 'type of',
            'process of', 'ability to', 'capacity for', 'state of',
            'study of', 'studies the', 'that can', 'used for',
            'they are', 'it is', 'there are', 'these are',
        }
        stop_words = {'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all',
                      'can', 'had', 'her', 'was', 'one', 'our', 'out', 'has',
                      'have', 'that', 'this', 'with', 'from', 'they', 'will',
                      'been', 'when', 'what', 'make', 'like', 'just', 'into',
                      'over', 'some', 'such', 'than', 'then', 'them', 'very',
                      'about', 'also', 'many', 'which', 'their', 'being',
                      'there', 'these', 'would', 'could', 'should'}

        # 领域关键词权重
        domain_keywords = {
            'physics': ['energy', 'matter', 'force', 'particle', 'quantum', 'wave', 'field', 'atom', 'nuclear'],
            'mathematics': ['math', 'number', 'shape', 'pattern', 'geometry', 'algebra', 'topology', 'proof'],
            'biology': ['life', 'organism', 'cell', 'gene', 'dna', 'protein', 'evolution', 'species'],
            'computer': ['computer', 'algorithm', 'computation', 'program', 'code', 'software', 'data', 'network'],
            'intelligence': ['intelligence', 'learning', 'knowledge', 'reasoning', 'consciousness', 'mind', 'brain', 'cognition'],
            'language': ['language', 'communication', 'word', 'grammar', 'semantic', 'text', 'speech'],
            'creativity': ['creativity', 'creative', 'novel', 'innovation', 'design', 'art', 'create'],
        }

        topics = []
        seen = set()

        for c in concepts:
            name = c.name
            # 去除对偶后缀
            for suffix in ['_+', '_-']:
                if name.endswith(suffix):
                    name = name[:-len(suffix)]

            # 跳过系统内部概念名
            if re.match(r'^(axis_\d+|dim\d+|base_\w+)$', name):
                continue

            words = name.replace('_', ' ').strip().lower()

            # 跳过无意义组合
            if words in noise_words:
                continue
            if len(words) < 3:
                continue

            # 跳过纯停用词组合
            word_parts = words.split()
            meaningful = [w for w in word_parts if w not in stop_words]
            if len(meaningful) < 1:
                continue

            # 尝试映射到领域
            domain = None
            for dname, keywords in domain_keywords.items():
                for kw in keywords:
                    if kw in words:
                        domain = dname
                        break
                if domain:
                    break

            if domain and domain not in seen:
                seen.add(domain)
                topics.append(domain.capitalize())
            elif words not in seen and len(meaningful) >= 1:
                clean_words = ' '.join(meaningful[:2])
                if clean_words not in seen and len(clean_words) > 2:
                    seen.add(clean_words)
                    topics.append(clean_words)

        # 最终过滤: 移除明显是原始n-gram的噪音话题
        noise_patterns = {
            'study', 'studies', 'process', 'processes', 'ability', 'capacity',
            'state', 'acquiring', 'understanding', 'generating', 'applying',
            'consciously', 'fundamental', 'abstract', 'various', 'involves',
            'provides', 'consists', 'explores', 'describes', 'enables',
            'oneself', 'behaviors', 'skills', 'solutions', 'conclusions',
            'environment', 'structured', 'information', 'communication',
            'computation', 'processing', 'organisms', 'living',
            'numbers', 'shapes', 'patterns', 'structures',
            'new', 'novel', 'valuable', 'human', 'level',
        }

        filtered = []
        for t in topics:
            words = t.lower().split()
            # 如果所有词都是噪音词，跳过
            if all(w in noise_patterns for w in words):
                continue
            # 如果话题太短且是噪音词，跳过
            if len(words) == 1 and words[0] in noise_patterns:
                continue
            filtered.append(t)

        # 如果过滤后为空，返回领域名
        if not filtered:
            domain_names = [t for t in topics if t[0].isupper()]
            if domain_names:
                return domain_names[:4]
            return []

        return filtered[:6]

    def _synthesize_natural_response(self, query: str, topics: List[str],
                                     inferences, has_dual: bool,
                                     has_analogy: bool) -> str:
        """综合生成自然语言回答"""

        # 无主题时的回退
        if not topics:
            return (f"关于「{query}」，我目前正在学习和积累相关知识。"
                    f"请告诉我更多相关信息，帮助我建立更完整的理解。")

        # 识别查询类型
        query_lower = query.lower()
        is_what = any(w in query_lower for w in ['什么是', '是什么', 'what is', '定义', 'define'])
        is_how = any(w in query_lower for w in ['如何', '怎么', 'how', '怎样'])
        is_why = any(w in query_lower for w in ['为什么', 'why'])
        is_relation = any(w in query_lower for w in ['关系', '联系', '区别', '对比', 'relation', 'difference'])

        # 去重和清理主题
        unique_topics = list(dict.fromkeys(topics))[:6]

        # 根据查询类型构建回答
        if is_what:
            return self._answer_what(query, unique_topics, inferences)
        elif is_how:
            return self._answer_how(query, unique_topics, inferences)
        elif is_why:
            return self._answer_why(query, unique_topics, inferences)
        elif is_relation:
            return self._answer_relation(query, unique_topics, inferences, has_dual)
        else:
            return self._answer_general(query, unique_topics, inferences, has_dual, has_analogy)

    def _answer_what(self, query, topics, inferences) -> str:
        parts = []
        if topics:
            parts.append(f"根据我当前的知识库，「{query}」涉及以下几个关键领域：")
            parts.append("、".join(topics[:5]) + "。")
        if inferences:
            # 提取有用推理
            for inf in inferences[:2]:
                if inf.confidence > 0.3:
                    conclusion = inf.conclusion
                    # 清理推理结论中的内部名
                    conclusion = self._clean_concept_refs(conclusion)
                    if len(conclusion) > 10:
                        parts.append(conclusion + "。")
        if len(parts) == 1:
            parts.append("我正在持续学习这方面的知识，后续会给出更完整的回答。")
        return " ".join(parts)

    def _answer_how(self, query, topics, inferences) -> str:
        parts = [f"关于「{query}」，基于我已有的知识："]
        if topics:
            parts.append("相关的知识领域包括 " + "、".join(topics[:4]) + "。")
        parts.append("这涉及到多个层面的理解和实践。")
        for inf in inferences[:2]:
            conclusion = self._clean_concept_refs(inf.conclusion)
            if len(conclusion) > 10:
                parts.append(conclusion + "。")
        return " ".join(parts)

    def _answer_why(self, query, topics, inferences) -> str:
        parts = [f"关于「{query}」的原因分析："]
        if topics:
            parts.append("从知识图谱来看，相关因素包括 " + "、".join(topics[:4]) + "。")
        for inf in inferences[:2]:
            conclusion = self._clean_concept_refs(inf.conclusion)
            if len(conclusion) > 10:
                parts.append(conclusion + "。")
        if hasattr(self, 'agi'):
            dual = self.dual_analysis(query)
            if abs(dual.get("duality_similarity", 0) + 1.0) < 0.01:
                parts.append("从对偶视角来看，这个问题存在正反两面的分析维度。")
        return " ".join(parts)

    def _answer_relation(self, query, topics, inferences, has_dual) -> str:
        parts = [f"关于「{query}」的关系分析："]
        if topics:
            if len(topics) >= 2:
                parts.append(f"主要涉及 {' 和 '.join(topics[:2])} 等领域，它们之间存在多层次的关联。")
            else:
                parts.append(f"涉及的领域包括 {topics[0]} 等。")
        if has_dual:
            parts.append("从 DAS 对偶分析的角度，这些概念存在正反对应的结构关系。")
        for inf in inferences[:2]:
            conclusion = self._clean_concept_refs(inf.conclusion)
            if len(conclusion) > 10:
                parts.append(conclusion + "。")
        return " ".join(parts)

    def _answer_general(self, query, topics, inferences, has_dual, has_analogy) -> str:
        parts = []
        if topics:
            topic_str = "、".join(topics[:4])
            parts.append(f"关于「{query}」，我了解到相关的知识主题包括：{topic_str}。")
        else:
            parts.append(f"关于「{query}」，我正在调动知识库中的相关信息。")

        # 推理洞察
        insights = []
        for inf in inferences:
            conclusion = self._clean_concept_refs(inf.conclusion)
            if len(conclusion) > 15:
                insights.append(conclusion)

        if insights:
            parts.append("以下是我的分析：")
            for i, ins in enumerate(insights[:3]):
                parts.append(f"{i+1}. {ins}。")

        if has_dual and not insights:
            parts.append("从对偶分析框架来看，这个问题可以从正反两个角度来理解。")

        if has_analogy:
            parts.append("通过类比推理，我们可以将已知概念映射到这个新问题上。")

        if len(parts) == 1:
            parts.append("如果你能提供更多具体信息，我可以给出更精准的分析。")

        return " ".join(parts)

    def _clean_concept_refs(self, text: str) -> str:
        """清理文本中的内部概念名引用"""
        import re
        # 移除 D ≈ [...] 向量表示
        text = re.sub(r'D\s*≈\s*\[[^\]]+\]', '', text)
        # 移除 ~concept_± ↔ concept_∓ 对偶引用 (双向)
        text = re.sub(r'~\w+_[+-]\s*[↔→]\s*\w+_[+-]', '', text)
        # 移除 analogy(...) 内部表示
        text = re.sub(r'analogy\([^)]+\)', '', text)
        # 移除单个 ~concept_± 引用
        text = re.sub(r'~\w+_[+-](?:\s*\w+_[+-])?', '', text)
        # 移除 trailing 的下划线词 (如单独出现的 _+ _- 词)
        text = re.sub(r'\b\w+_\+\b', '', text)
        text = re.sub(r'\b\w+_-\b', '', text)
        # 清理多余空格和标点
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\s*\.\s*\.', '.', text)
        text = re.sub(r'，\s*，', '，', text)
        text = re.sub(r'。\s*。', '。', text)
        text = text.strip()
        return text if len(text) > 5 else ""

    def _estimate_confidence(self, recalled, inferences) -> float:
        if not recalled:
            return 0.1
        avg_sim = np.mean([abs(s) for _, s in recalled[:5]])
        inf_conf = np.mean([inf.confidence for inf in inferences]) if inferences else 0.5
        return float(0.5 * avg_sim + 0.3 * min(1.0, len(recalled) / 3) + 0.2 * inf_conf)

    def _learn_from_query(self, query: str, vec: np.ndarray,
                          recalled: List[Tuple[Concept, float]]):
        """从查询中学习: 强化相关概念的扭结度"""
        for concept, sim in recalled[:3]:
            if abs(sim) > 0.3:
                concept.knottedness = min(1.0, concept.knottedness + 0.01)

    def _bootstrap_knowledge(self):
        """初始化基础世界知识"""
        bootstrap_texts = [
            "mathematics is the study of numbers, shapes, patterns, and abstract structures",
            "physics is the science of matter, energy, space, time, and fundamental forces",
            "biology is the study of living organisms and life processes",
            "computer science studies computation, algorithms, and information processing",
            "consciousness is the state of being aware of and able to think about oneself and the environment",
            "language is a structured system of communication used by humans",
            "learning is the process of acquiring new understanding, knowledge, behaviors, and skills",
            "reasoning is the capacity of consciously applying logic to reach conclusions",
            "creativity is the ability to generate novel and valuable ideas or solutions",
            "intelligence is the capacity for logic, understanding, self-awareness, learning, and problem solving",
        ]
        for text in bootstrap_texts:
            self.agi.learn_text(text, topic="bootstrap", source="bootstrap")

    def _estimate_cross_domain(self, topics: List[str]) -> float:
        """估算跨领域融合潜力 (支持中英文)"""
        # 中英文领域关键词映射
        domain_keywords = {
            "math": ["math", "数学", "几何", "代数", "拓扑"],
            "physics": ["physic", "物理", "量子", "相对论", "力学"],
            "biology": ["biolog", "生物", "基因", "细胞", "进化"],
            "computer": ["comput", "计算机", "算法", "编程", "程序", "代码"],
            "philosophy": ["philosoph", "哲学", "伦理", "逻辑学", "形而上学"],
            "chemistry": ["chem", "化学", "分子", "元素"],
            "astronomy": ["astronom", "天文", "宇宙", "星系", "行星"],
            "neuroscience": ["neurosci", "神经", "大脑", "认知"],
            "art": ["art", "艺术", "音乐", "绘画", "设计"],
            "economy": ["econom", "经济", "金融", "市场"],
            "linguistics": ["linguist", "语言", "语法", "语义"],
            "medicine": ["medic", "医学", "疾病", "治疗", "健康"],
        }
        categories = set()
        for t in topics:
            t_lower = t.lower()
            for domain, keywords in domain_keywords.items():
                for kw in keywords:
                    if kw.lower() in t_lower:
                        categories.add(domain)
                        break
        # 最少应有 1 个类别, 跨域越多潜力越大
        return min(1.0, len(categories) / max(1, len(topics)) * 2.0)

    def _load_state(self):
        """尝试加载已有状态"""
        latest = self.state_dir / "state_latest.json"
        if latest.exists():
            try:
                with open(latest) as f:
                    state = json.load(f)
                print(f"[Assistant] Loaded state from {latest.stat().st_mtime}")
            except Exception:
                pass

    def save(self):
        """保存当前状态"""
        export = self.agi.export_state()
        export["conversation_count"] = len(self.conversation_history)
        path = self.state_dir / f"assistant_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(path, 'w') as f:
            json.dump(export, f, indent=2)
        return path


# ── 命令行接口 ─────────────────────────────────────────────────────────

def main():
    print("""
╔══════════════════════════════════════════════════════════════╗
║         🧬 DAS-AGI Local Assistant                         ║
║        基于方向构造公理系统的通用人工智能助手                  ║
╚══════════════════════════════════════════════════════════════╝
""")
    asst = DASAssistant()

    # 交互式演示
    test_queries = [
        "什么是智能？",
        "数学和物理有什么关系？",
        "如何理解意识和物质的关系？",
    ]

    for q in test_queries:
        print(f"\n{'─'*60}")
        print(f"❓ Q: {q}")
        resp = asst.ask(q)
        print(f"💡 A: {resp.answer[:200]}...")
        print(f"   Confidence: {resp.confidence:.2f} | "
              f"Path: {resp.reasoning_path}")

    print(f"\n{'─'*60}")
    # 类比推理
    print("🔄 Analogy: 电子:原子 :: 行星:?")
    result = asst.analogy("电子", "原子", "行星")
    print(f"   {result}")

    # 状态
    status = asst.status()
    print(f"\n📊 Status: dim={status['universe']['dimension']}, "
          f"concepts={status['universe']['concepts']}, "
          f"knots={status['memory']['knots']}")

    asst.save()
    print("✅ State saved.")


if __name__ == "__main__":
    main()
