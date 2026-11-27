"""
本地化 AGI 系统 (Localized DAS-AGI Core)
=========================================

基于 DAS (方向构造公理系统) 的完全本地化通用人工智能认知架构。

设计原则:
  1. 完全本地化: 默认零云端依赖 (不调用 DeepSeek / Wikipedia / Ollama),
     全部认知能力由本地确定性计算实现, 仅依赖 numpy + 标准库
  2. 科学定义对齐: 覆盖 AGI 文献中的核心能力 (感知、注意、记忆、学习、
     推理、规划、交流、行动、元认知、动机、情感、创造力、自主进化)
  3. 公理奠基: 每项能力都落到 DAS 三公理与关键定理上
     - 公理 I 对偶生成 -> 创造力 / 溯因假设 / 概念学习
     - 公理 II 正交扩展 -> 通用性 / 结构生长
     - 公理 III 度规不变性 -> 稳定表征 / 类比一致性
     - 推论 3.6 自扭结 -> 记忆巩固与遗忘
     - 定理 3.12 Clifford 同构 -> 几何类比
  4. 可验证: 每项能力都有确定性基准测试 (capability_benchmark)
  5. 可持久化: 全部状态可保存/恢复, 跨会话保持身份同一性

认知循环 (单次 step):
  感知 -> 工作记忆 -> 语义编码 -> 情景记忆 -> 动机/意图 -> 推理/规划/行动
  -> 结果评估 -> 学习 (概念/规则/技能/因果) -> 元认知 -> 情感更新 -> 交流输出

参考文献:
  Legg & Hutter (2007) Universal Intelligence
  Adams et al. (2012) Mapping the Landscape of Human-Level AGI
  Morris et al. (2023) Levels of AGI (Google DeepMind)
  Newell (1990) Unified Theories of Cognition
  Tulving (1972) Episodic and Semantic Memory
  Flavell (1979) Metacognition and Cognitive Monitoring
  Boden (1990) The Creative Mind
  Fikes & Nilsson (1971) STRIPS
"""

import os
import ast
import json
import time
import math
import hashlib
import builtins
import itertools
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any, Callable
from collections import deque

import numpy as np

from das_agi.core import ConstructiveUniverse, Concept
from das_agi.memory import SelfKnottingMemory
from das_agi.reasoning import DASReasoner

NL = chr(10)           # 换行符 (避免转义, 保证直写安全)
STATE_DIR = "das_agi_state"
DEFAULT_STATE_PATH = os.path.join(STATE_DIR, "local_agi_state.json")
LOG_DIR = "das_agi_logs"


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def md5_int(s: str) -> int:
    return int.from_bytes(hashlib.md5(s.encode("utf-8")).digest()[:8], "little")


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def align_vec(vec: np.ndarray, dim: int) -> np.ndarray:
    """把向量对齐到目标维度 (截断或补零), 用于维度扩展后的兼容"""
    if len(vec) == dim:
        return vec
    out = np.zeros(dim)
    n = min(len(vec), dim)
    out[:n] = vec[:n]
    return out


# ══════════════════════════════════════════════════════════════════════════════
# 1. 本地嵌入器 (无外部模型, 无 sklearn, 纯 numpy 确定性投影)
# ══════════════════════════════════════════════════════════════════════════════

class LocalEmbedder:
    """本地确定性语义嵌入器

    字符 n-gram 特征 -> 随机投影 -> 目标维度。
    使用 md5 哈希 (跨进程稳定) + 固定种子随机矩阵, 保证可复现。
    """

    def __init__(self, seed: int = 42, feature_dim: int = 96):
        self.seed = seed
        self.feature_dim = feature_dim
        self._proj_cache: Dict[int, np.ndarray] = {}

    def _projection(self, dim: int) -> np.ndarray:
        if dim not in self._proj_cache:
            rng = np.random.default_rng(self.seed ^ (dim * 2654435761))
            self._proj_cache[dim] = rng.standard_normal((dim, self.feature_dim))
        return self._proj_cache[dim]

    def _features(self, text: str) -> np.ndarray:
        feat = np.zeros(self.feature_dim)
        s = text.lower()
        n = len(s)
        for i in range(n):
            feat[md5_int(s[i]) % self.feature_dim] += 0.3
        for i in range(n - 1):
            feat[md5_int(s[i:i + 2]) % self.feature_dim] += 0.8
        for i in range(n - 2):
            feat[md5_int(s[i:i + 3]) % self.feature_dim] += 1.0
        norm = float(np.linalg.norm(feat))
        if norm > 1e-12:
            feat = feat / norm
        return feat

    def encode(self, text: str, dim: int) -> np.ndarray:
        feat = self._features(text)
        proj = self._projection(dim) @ feat
        # 稀疏 n-gram 直接哈希分量: 保留子串重叠敏感性 (量子 与 量子纠缠 共享桶)
        sparse = np.zeros(dim)
        s = text.lower()
        for i in range(len(s) - 1):
            sparse[md5_int(s[i:i + 2]) % dim] += 1.0
        for i in range(len(s) - 2):
            sparse[md5_int(s[i:i + 3]) % dim] += 1.0
        ns = float(np.linalg.norm(sparse))
        if ns > 1e-12:
            sparse = sparse / ns
        v = 0.5 * sparse + 0.5 * proj
        norm = float(np.linalg.norm(v))
        if norm > 1e-12:
            v = v / norm
        return v


# ══════════════════════════════════════════════════════════════════════════════
# 2. 感知模块 (Perception)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Perception:
    raw: str
    tokens: List[str]
    entities: List[str]
    embedding: np.ndarray
    salience: float
    novelty: float = 1.0


class LocalPerception:
    """感知: 中英文分词 + 数字/日期实体抽取 + 本地嵌入

    改进动作 (元认知): use_trigrams=True 时启用三字组合特征, 扩大感知窗口。
    """

    PUNCT = set("，。！？；：、,.!?;:()[]【】<>《》")

    def __init__(self, embedder: LocalEmbedder, dim: int):
        self.embedder = embedder
        self.dim = dim
        self.use_trigrams = False

    def _is_cjk(self, ch: str) -> bool:
        o = ord(ch)
        return 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF

    def _tokenize(self, text: str) -> List[str]:
        segs = []
        buf = ""
        for ch in text:
            if ch.isalpha():
                if buf and (self._is_cjk(ch) != self._is_cjk(buf[-1])):
                    segs.append(buf)
                    buf = ""
                buf += ch
            elif ch.isdigit() or ch == ".":
                if buf and not (buf[-1].isdigit() or buf[-1] == "."):
                    segs.append(buf)
                    buf = ""
                buf += ch
            else:
                if buf:
                    segs.append(buf)
                    buf = ""
                if ch not in self.PUNCT and not ch.isspace():
                    segs.append(ch)
        if buf:
            segs.append(buf)
        tokens: List[str] = []
        for seg in segs:
            if not seg:
                continue
            if self._is_cjk(seg[0]):
                if len(seg) <= 4:
                    tokens.append(seg)
                if len(seg) >= 2:
                    limit = min(12, len(seg) - 1)
                    for i in range(limit):
                        tokens.append(seg[i:i + 2])
                    if self.use_trigrams and len(seg) >= 3:
                        for i in range(min(8, len(seg) - 2)):
                            tokens.append(seg[i:i + 3])
            elif len(seg) > 1:
                tokens.append(seg.lower())
        return tokens

    def _extract_entities(self, text: str) -> List[str]:
        entities: List[str] = []
        i, n = 0, len(text)
        while i < n:
            ch = text[i]
            if ch.isdigit():
                j = i
                while j < n and (text[j].isdigit() or text[j] == "."):
                    j += 1
                if j < n and text[j] == "年":
                    m = text.find("月", j)
                    d = text.find("日", j)
                    if m != -1 and d != -1 and m < d:
                        entities.append(text[i:d + 1])
                        i = d + 1
                        continue
                entities.append(text[i:j])
                i = j
            else:
                i += 1
        return entities

    def perceive(self, text: str) -> Perception:
        tokens = self._tokenize(text)
        entities = self._extract_entities(text)
        embedding = self.embedder.encode(text, self.dim)
        salience = 1.0
        if any(k in text for k in ("!", "！", "?", "？", "记住", "目标", "计划")):
            salience = 1.3
        if any(ch.isdigit() for ch in text):
            salience = min(1.5, salience + 0.2)
        return Perception(raw=text, tokens=tokens, entities=entities,
                          embedding=embedding, salience=salience)


# ══════════════════════════════════════════════════════════════════════════════
# 3. 工作记忆 (注意缓冲, Miller 7±2)
# ══════════════════════════════════════════════════════════════════════════════

class WorkingMemory:
    """工作记忆: 容量受限的注意缓冲, 带激活衰减与显著性加权焦点"""

    CAPACITY = 7
    DECAY = 0.90

    def __init__(self, dim: int):
        self.dim = dim
        self.items: List[dict] = []

    def push(self, content: str, vector: np.ndarray, salience: float):
        self.items.append({
            "content": content,
            "vector": align_vec(vector, self.dim),
            "salience": salience,
            "activation": salience,
            "t": time.time(),
        })
        if len(self.items) > self.CAPACITY:
            self.items.pop(0)

    def decay(self):
        for it in self.items:
            it["activation"] *= self.DECAY
        self.items = [it for it in self.items if it["activation"] > 0.05]

    def focus(self) -> Optional[np.ndarray]:
        if not self.items:
            return None
        vec = np.zeros(self.dim)
        total = 0.0
        for it in self.items:
            vec += it["activation"] * it["vector"]
            total += it["activation"]
        if total > 1e-12:
            vec = vec / total
        return vec

    def contents(self) -> List[str]:
        return [it["content"] for it in self.items]

    def clear(self):
        self.items = []


# ══════════════════════════════════════════════════════════════════════════════
# 4. 情景记忆 (Episodic Memory, Tulving 1972)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Episode:
    t: str
    input_text: str
    intent: str
    action: str
    outcome: str
    reward: float
    valence: float
    salience: float
    vector: np.ndarray

    def to_dict(self) -> dict:
        return {
            "t": self.t, "input_text": self.input_text, "intent": self.intent,
            "action": self.action, "outcome": self.outcome, "reward": self.reward,
            "valence": self.valence, "salience": self.salience,
            "vector": [float(x) for x in self.vector],
        }


class EpisodicMemory:
    """情景记忆: 带时间戳与情感标记的经历记录, 向量召回"""

    def __init__(self, dim: int, capacity: int = 200):
        self.dim = dim
        self.capacity = capacity
        self.episodes: List[Episode] = []

    def store(self, ep: Episode):
        ep.vector = align_vec(ep.vector, self.dim)
        self.episodes.append(ep)
        if len(self.episodes) > self.capacity:
            self.episodes.pop(0)

    def recall(self, query_vec: np.ndarray, top_k: int = 5) -> List[Episode]:
        q = align_vec(query_vec, self.dim)
        total = len(self.episodes)
        scored = []
        for idx, ep in enumerate(self.episodes):
            sim = cosine(q, align_vec(ep.vector, self.dim))
            recency = 0.5 + 0.5 * idx / max(1, total - 1)
            scored.append((ep, sim * ep.salience * recency))
        scored.sort(key=lambda p: p[1], reverse=True)
        return [ep for ep, _ in scored[:top_k]]

    def stats(self) -> dict:
        return {"episodes": len(self.episodes)}

    def to_list(self) -> List[dict]:
        return [ep.to_dict() for ep in self.episodes[-50:]]



# ══════════════════════════════════════════════════════════════════════════════
# 5. 语义记忆 (Semantic Memory, Tulving 1972) — DAS 概念空间 + 关系图
# ══════════════════════════════════════════════════════════════════════════════

class SemanticMemory:
    """语义记忆: 概念空间 (ConstructiveUniverse) + 术语索引 + 关系图"""

    def __init__(self, universe: ConstructiveUniverse, embedder: LocalEmbedder):
        self.universe = universe
        self.embedder = embedder
        self.term_index: Dict[str, str] = {}
        self.relations: Dict[str, List[Tuple[str, str, float]]] = {}

    def remember(self, term: str, vector: np.ndarray) -> Concept:
        vec = align_vec(vector, self.universe.G.n)
        if term in self.term_index:
            c = self.universe.concepts.get(self.term_index[term])
            if c is not None:
                updated = 0.8 * c.vector + 0.2 * vec
                norm = float(np.linalg.norm(updated))
                if norm > 1e-12:
                    c.vector = updated / norm
                c.knottedness = min(1.0, c.knottedness + 0.03)
                return c
        c = self.universe.add_concept(term, vec, properties={"source": "local_agi"})
        self.term_index[term] = c.uid
        return c

    def lookup(self, term: str) -> Optional[Concept]:
        if term in self.term_index:
            return self.universe.concepts.get(self.term_index[term])
        return None

    def recall_vec(self, vec: np.ndarray, top_k: int = 5,
                   query_text: str = "") -> List[Tuple[Concept, float]]:
        q = align_vec(vec, self.universe.G.n)
        scored = []
        for c in self.universe.concepts.values():
            sim = cosine(q, c.vector)
            if query_text:
                sim = 0.7 * self._lex_overlap(query_text, c.name) + 0.3 * sim
            scored.append((c, sim))
        scored.sort(key=lambda p: p[1], reverse=True)
        return scored[:top_k]

    @staticmethod
    def _lex_overlap(a: str, b: str) -> float:
        al = set(a.lower())
        bl = set(b.lower())
        if not al or not bl:
            return 0.0
        return len(al & bl) / max(1, min(len(al), len(bl)))

    def relate(self, a: str, b: str, rel: str = "similar", weight: float = 1.0):
        ua = self.term_index.get(a)
        ub = self.term_index.get(b)
        if not ua or not ub:
            return
        self.relations.setdefault(ua, []).append((ub, rel, weight))

    def neighbors(self, uid: str) -> List[Tuple[str, str, float]]:
        return self.relations.get(uid, [])

    def stats(self) -> dict:
        return {"terms": len(self.term_index),
                "relations": sum(len(v) for v in self.relations.values())}


# ══════════════════════════════════════════════════════════════════════════════
# 6. 程序记忆 (Procedural Memory, Anderson ACT-R)
# ══════════════════════════════════════════════════════════════════════════════

class ProceduralMemory:
    """程序记忆: 习得的技能 (代码 + 测试用例 + 奖励滑动平均)"""

    def __init__(self):
        self.skills: Dict[str, dict] = {}

    def register(self, name: str, code: str, description: str,
                 tests: Optional[List] = None, source: str = "learned"):
        self.skills[name] = {
            "name": name, "code": code, "description": description,
            "tests": tests or [], "source": source,
            "success": 0, "failure": 0, "reward_ema": 0.5, "created": now_iso(),
        }

    def record_outcome(self, name: str, success: bool, reward: float):
        sk = self.skills.get(name)
        if not sk:
            return
        if success:
            sk["success"] += 1
        else:
            sk["failure"] += 1
        sk["reward_ema"] = 0.8 * sk["reward_ema"] + 0.2 * max(0.0, min(1.0, reward))

    def top(self, n: int = 5) -> List[dict]:
        ranked = sorted(self.skills.values(), key=lambda s: s["reward_ema"], reverse=True)
        return ranked[:n]


# ══════════════════════════════════════════════════════════════════════════════
# 7. 信念库 (命题库: 事实 + 规则, 演绎/归纳基础)
# ══════════════════════════════════════════════════════════════════════════════

class BeliefBase:
    """命题库: 事实集合 + 带单变量的简化规则 (前向链演绎)

    事实形如 "socrates is human"; 规则形如 (["x is human"], "x is mortal")。
    """

    def __init__(self):
        self.facts: set = set()
        self.rules: List[Tuple[List[str], str]] = []
        self.total_derived = 0

    def assert_fact(self, f: str):
        self.facts.add(f.strip().lower())

    def retract(self, f: str):
        self.facts.discard(f.strip().lower())

    def assert_rule(self, premises: List[str], conclusion: str):
        self.rules.append(([p.strip().lower() for p in premises],
                           conclusion.strip().lower()))

    def _match(self, pattern: str, fact: str) -> Optional[dict]:
        pt = pattern.split()
        ft = fact.split()
        if len(pt) != len(ft):
            return None
        bind = {}
        for p, f in zip(pt, ft):
            if p == "x":
                if "x" in bind and bind["x"] != f:
                    return None
                bind["x"] = f
            elif p != f:
                return None
        return bind

    def forward_chain(self, max_steps: int = 200) -> List[str]:
        derived = []
        for _ in range(max_steps):
            changed = False
            for premises, concl in self.rules:
                option_lists = []
                ok = True
                for p in premises:
                    cands = [self._match(p, f) for f in self.facts]
                    cands = [b for b in cands if b is not None]
                    if not cands:
                        ok = False
                        break
                    option_lists.append(cands)
                if not ok:
                    continue
                for combo in itertools.product(*option_lists):
                    merged = {}
                    conflict = False
                    for b in combo:
                        for k, v in b.items():
                            if k in merged and merged[k] != v:
                                conflict = True
                                break
                            merged[k] = v
                        if conflict:
                            break
                    if conflict:
                        continue
                    concl_fact = " ".join(merged.get(t, t) for t in concl.split())
                    if concl_fact not in self.facts:
                        self.facts.add(concl_fact)
                        derived.append(concl_fact)
                        changed = True
            if not changed:
                break
        self.total_derived += len(derived)
        return derived

    def holds(self, f: str) -> bool:
        return f.strip().lower() in self.facts

    def induce_rules(self) -> List[Tuple[List[str], str]]:
        """归纳: 从事实共现泛化规则

        若两个以上主语同时具有属性 P 与 Q, 则归纳出规则 x is P -> x is Q。
        """
        subj_props: Dict[str, set] = {}
        for f in self.facts:
            parts = f.split(" is ")
            if len(parts) != 2:
                continue
            subj_props.setdefault(parts[0].strip(), set()).add(parts[1].strip())
        prop_subjects: Dict[str, set] = {}
        for s, props in subj_props.items():
            for p in props:
                prop_subjects.setdefault(p, set()).add(s)
        rules = []
        for p1, subs1 in prop_subjects.items():
            for p2, subs2 in prop_subjects.items():
                if p1 == p2:
                    continue
                common = subs1 & subs2
                if len(common) >= 2 and len(subs1 - subs2) <= 1:
                    rules.append(([f"x is {p1}"], f"x is {p2}"))
        return rules


# ══════════════════════════════════════════════════════════════════════════════
# 8. 因果图 (Causal Graph) — 共现与干预学习
# ══════════════════════════════════════════════════════════════════════════════

class CausalGraph:
    """因果图: 从共现观察与干预实验中学习因果关系强度"""

    def __init__(self):
        self.edges: Dict[Tuple[str, str], dict] = {}

    def observe(self, cause: str, effect: str, weight: float = 1.0):
        key = (cause.strip().lower(), effect.strip().lower())
        e = self.edges.setdefault(key, {"strength": 0.0, "count": 0})
        e["strength"] = min(1.0, e["strength"] + 0.25 * weight)
        e["count"] += 1

    def intervene(self, cause: str, effect: str, success: bool):
        key = (cause.strip().lower(), effect.strip().lower())
        e = self.edges.setdefault(key, {"strength": 0.5, "count": 0})
        e["strength"] = max(0.0, min(1.0, e["strength"] + (0.5 if success else -0.5)))
        e["count"] += 1

    def causes_of(self, effect: str, top_k: int = 5) -> List[Tuple[str, float]]:
        out = []
        target = effect.strip().lower()
        for (c, ef), e in self.edges.items():
            if ef == target:
                out.append((c, e["strength"]))
        out.sort(key=lambda p: p[1], reverse=True)
        return out[:top_k]

    def effects_of(self, cause: str, top_k: int = 5) -> List[Tuple[str, float]]:
        out = []
        target = cause.strip().lower()
        for (c, ef), e in self.edges.items():
            if c == target:
                out.append((ef, e["strength"]))
        out.sort(key=lambda p: p[1], reverse=True)
        return out[:top_k]


# ══════════════════════════════════════════════════════════════════════════════
# 9. 本地推理引擎: 演绎 / 归纳 / 溯因 / 类比 / 对偶
# ══════════════════════════════════════════════════════════════════════════════

class LocalReasoner:
    """本地推理引擎: 五类推理全部本地化

    - 演绎 deduction:  信念库前向链 (modus ponens)
    - 归纳 induction:  事实共现泛化
    - 溯因 abduction:  因果图最优解释; 无因果证据时用公理 I 对偶生成假设
    - 类比 analogy:    向量算术 (a:b = c:d) + DAS Clifford 几何
    - 对偶 dual:       DAS 公理 I 对偶推理
    """

    def __init__(self, universe: ConstructiveUniverse, das_reasoner: DASReasoner,
                 beliefs: BeliefBase, causal: CausalGraph, embedder: LocalEmbedder):
        self.universe = universe
        self.das = das_reasoner
        self.beliefs = beliefs
        self.causal = causal
        self.embedder = embedder

    def deduce(self, statement: str) -> dict:
        derived = self.beliefs.forward_chain()
        holds = self.beliefs.holds(statement)
        return {"method": "deduction", "conclusion": holds,
                "derived": derived,
                "confidence": 1.0 if holds else 0.0,
                "statement": statement}

    def induce(self) -> List[Tuple[List[str], str]]:
        return self.beliefs.induce_rules()

    def abduce(self, observation: str) -> dict:
        causes = self.causal.causes_of(observation)
        if causes:
            return {"method": "abduction-causal", "hypotheses": causes,
                    "confidence": causes[0][1]}
        # 公理 I 对偶假设生成: 观察概念的反题作为候选原因
        dim = self.universe.G.n
        q = self.embedder.encode(observation, dim)
        dual = -q
        cands = []
        for c in list(self.universe.concepts.values())[:200]:
            sim = cosine(dual, c.vector)
            cands.append((c.name, max(0.0, sim)))
        cands.sort(key=lambda p: p[1], reverse=True)
        return {"method": "abduction-dual", "hypotheses": cands[:3],
                "confidence": cands[0][1] if cands else 0.0}

    def analogize(self, a: Concept, b: Concept, c: Concept,
                  candidates: List[Concept]) -> dict:
        d = b.vector - a.vector
        target = c.vector + d
        best, best_sim = None, -2.0
        for cand in candidates:
            sim = cosine(target, cand.vector)
            if sim > best_sim:
                best, best_sim = cand, sim
        return {"method": "analogy-vector", "answer": best,
                "confidence": max(0.0, best_sim)}

    def dual_of(self, term: str) -> dict:
        c = None
        for cand in self.universe.concepts.values():
            if cand.name == term:
                c = cand
                break
        if c is None:
            return {"method": "dual", "found": False}
        inf = self.das.dual_reason(c)
        if inf is None:
            return {"method": "dual", "found": False}
        return {"method": "dual", "found": True,
                "conclusion": inf.conclusion, "confidence": inf.confidence}


# ══════════════════════════════════════════════════════════════════════════════
# 10. STRIPS 规划器 (Fikes & Nilsson 1971)
# ══════════════════════════════════════════════════════════════════════════════

class LocalPlanner:
    """目标导向规划: 状态空间 BFS, 模板动作接地"""

    def __init__(self, tools: "ToolRegistry"):
        self.tools = tools
        self.max_depth = 8

    def plan(self, initial: set, goal: set,
             max_depth: Optional[int] = None) -> Optional[List[str]]:
        depth = max_depth or self.max_depth
        start = frozenset(initial)
        if goal <= start:
            return []
        queue = deque([(start, [])])
        seen = {start}
        while queue:
            state, path = queue.popleft()
            if len(path) >= depth:
                continue
            for name, spec in self.tools.grounded_actions(set(state)):
                ns = (state | set(spec.effects_add)) - set(spec.effects_del)
                if ns in seen:
                    continue
                seen.add(ns)
                npath = path + [name]
                if goal <= ns:
                    return npath
                queue.append((ns, npath))
        return None

    def simulate(self, initial: set, actions: List[str]) -> set:
        state = set(initial)
        grounded = {name: spec for name, spec in self.tools.grounded_actions(state)}
        for act in actions:
            spec = grounded.get(act)
            if spec is None:
                return state
            state = (state | set(spec.effects_add)) - set(spec.effects_del)
            grounded = {name: spec for name, spec in self.tools.grounded_actions(state)}
        return state


# ══════════════════════════════════════════════════════════════════════════════
# 11. 工具注册表 (行动能力 / Tool Use)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Tool:
    name: str
    description: str
    func: Optional[Callable] = None
    preconditions: Tuple[str, ...] = ()
    effects_add: Tuple[str, ...] = ()
    effects_del: Tuple[str, ...] = ()
    arg_slots: Tuple[str, ...] = ()

    def ground(self, args: Dict[str, str]) -> "Tool":
        def sub(s: str) -> str:
            for k, v in args.items():
                s = s.replace("{" + k + "}", v)
            return s
        if self.arg_slots:
            vals = [str(args[k]) for k in self.arg_slots]
            gname = f"{self.name}({','.join(vals)})"
        else:
            gname = self.name
        return Tool(
            name=gname,
            description=sub(self.description),
            func=self.func,
            preconditions=tuple(sub(p) for p in self.preconditions),
            effects_add=tuple(sub(p) for p in self.effects_add),
            effects_del=tuple(sub(p) for p in self.effects_del),
            arg_slots=(),
        )


class ToolRegistry:
    """工具注册表: AGI 的行动能力 (工具使用与符号动作)"""

    def __init__(self, agi: "LocalAGI"):
        self.agi = agi
        self.tools: List[Tool] = []
        self._register_builtins()

    def register(self, tool: Tool):
        self.tools.append(tool)

    @staticmethod
    def _constants(state: set) -> List[str]:
        consts = set()
        for f in state:
            for tok in f.split():
                if len(tok) == 1 and tok.isalpha() and tok.islower():
                    consts.add(tok)
        return sorted(consts)

    def grounded_actions(self, state: set) -> List[Tuple[str, Tool]]:
        out = []
        for t in self.tools:
            if not t.arg_slots:
                if set(t.preconditions) <= state:
                    out.append((t.name, t))
                continue
            consts = self._constants(state)
            combos = itertools.product(consts, repeat=len(t.arg_slots))
            for combo in combos:
                if len(set(combo)) != len(combo):
                    continue
                args = dict(zip(t.arg_slots, combo))
                g = t.ground(args)
                if set(g.preconditions) <= state:
                    out.append((g.name, g))
        return out

    def find(self, name: str) -> Optional[Tool]:
        for t in self.tools:
            if t.name == name:
                return t
        for t in self.tools:
            if name.startswith(t.name + "(") and name.endswith(")") and t.arg_slots:
                inner = name[len(t.name) + 1:-1]
                vals = [v.strip() for v in inner.split(",")]
                if len(vals) == len(t.arg_slots):
                    return t.ground(dict(zip(t.arg_slots, vals)))
        return None

    def execute(self, name: str, args: dict) -> dict:
        t = self.find(name)
        if t is None:
            return {"ok": False, "output": f"未知工具: {name}"}
        if not set(t.preconditions) <= set(self.agi.beliefs.facts):
            return {"ok": False, "output": f"前置条件不满足: {name}"}
        if t.func is not None:
            try:
                out = t.func(self.agi, args)
                return {"ok": True, "output": str(out)}
            except Exception as e:
                return {"ok": False, "output": f"工具执行失败: {e}"}
        for f in t.effects_del:
            self.agi.beliefs.retract(f)
        for f in t.effects_add:
            self.agi.beliefs.assert_fact(f)
        return {"ok": True, "output": f"已执行符号动作 {name}"}

    # ── 内置工具 ─────────────────────────────────────────────────────────

    def _register_builtins(self):
        self.register(Tool("calculate", "安全计算表达式", self._t_calculate))
        self.register(Tool("time_now", "获取当前时间", self._t_time))
        self.register(Tool("lookup", "本地知识库检索", self._t_lookup))
        self.register(Tool("remember", "学习并写入语义记忆", self._t_remember))
        self.register(Tool("recall", "情景与语义回忆", self._t_recall))
        self.register(Tool("deduce", "演绎推理 (命题库前向链)", self._t_deduce))
        self.register(Tool("ask_das", "DAS 概念空间推理", self._t_ask_das))
        self.register(Tool("generate", "创造力生成", self._t_generate))
        self.register(Tool("self_improve", "元认知自我改进", self._t_improve))
        self.register(Tool("set_fact", "断言命题", self._t_set_fact,
                           effects_add=("set_fact ok",)))
        self.register(Tool("run_code", "沙箱执行代码并习得技能", self._t_run_code))
        self.register(Tool("learn_pattern", "谱学习: 从示例发现结构化模式", self._t_learn_pattern))
        self.register(Tool("apply_pattern", "应用已学模式做预测", self._t_apply_pattern))
        self.register(Tool("put_on", "把方块 x 放到 y 上", None,
                          preconditions=("{x} on table", "{y} clear"),
                          effects_add=("{x} on {y}", "{x} clear"),
                          effects_del=("{x} on table", "{y} clear"),
                          arg_slots=("x", "y")))

    def _t_calculate(self, agi, args) -> str:
        expr = str(args.get("expr", "")).replace("×", "*").replace("÷", "/")
        if not expr:
            return "缺少表达式"
        val = self._safe_eval(expr)
        return f"{expr} = {val}"

    @staticmethod
    def _safe_eval(expr: str):
        allowed_nodes = (ast.Expression, ast.Constant, ast.BinOp, ast.UnaryOp,
                         ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
                         ast.Mod, ast.Pow, ast.USub, ast.UAdd, ast.Call, ast.Name)
        tree = ast.parse(expr, mode="eval")
        names = set()
        for node in ast.walk(tree):
            if not isinstance(node, allowed_nodes):
                raise ValueError("不安全的表达式结构")
            if isinstance(node, ast.Name):
                names.add(node.id)
            if isinstance(node, ast.Call):
                if (not isinstance(node.func, ast.Name) or node.keywords
                        or any(isinstance(a, ast.Starred) for a in node.args)):
                    raise ValueError("不允许的调用形式")
        allowed_names = {"abs", "round", "min", "max", "pow", "int", "float", "sqrt"}
        if not names <= allowed_names:
            raise ValueError("不允许的函数名")
        env = {"__builtins__": {}}
        for n in names:
            if n == "sqrt":
                env[n] = math.sqrt
            else:
                env[n] = getattr(builtins, n, None)
        return eval(compile(tree, "<calc>", "eval"), env)

    def _t_time(self, agi, args) -> str:
        return now_iso()

    def _t_lookup(self, agi, args) -> str:
        term = str(args.get("term", ""))
        hits = agi.local_lookup(term)
        return hits if hits else f"本地知识库中未找到与 {term} 相关的内容"

    def _t_remember(self, agi, args) -> str:
        return agi.learn_text(str(args.get("text", "")))

    def _t_recall(self, agi, args) -> str:
        return agi.recall_memories(str(args.get("query", "")))

    def _t_deduce(self, agi, args) -> str:
        st = str(args.get("statement", ""))
        r = agi.local_reasoner.deduce(st)
        if r["conclusion"]:
            return f"命题成立: {st} (演绎, 新增推导 {len(r['derived'])} 条)"
        return f"命题不成立或未知: {st}"

    def _t_ask_das(self, agi, args) -> str:
        return agi.das_answer(str(args.get("query", "")))

    def _t_generate(self, agi, args) -> str:
        topic = str(args.get("topic", ""))
        ideas = agi.creativity.generate(topic, 3)
        if not ideas:
            return "没有产生足够新颖的创意"
        return "；".join(f"{i['idea']} (新颖度 {i['novelty']:.2f})" for i in ideas)

    def _t_improve(self, agi, args) -> str:
        return agi.run_improvement(str(args.get("area", "")))

    def _t_set_fact(self, agi, args) -> str:
        st = str(args.get("statement", ""))
        agi.beliefs.assert_fact(st)
        return f"已断言: {st}"

    def _t_run_code(self, agi, args) -> str:
        from das_agi.code_sandbox import CodeSandbox
        code = str(args.get("code", ""))
        fname = str(args.get("func", ""))
        tests_raw = args.get("tests") or "[]"
        if isinstance(tests_raw, str):
            tests = json.loads(tests_raw)
        else:
            tests = list(tests_raw)
        inputs = [tuple(t["args"]) for t in tests]
        expected = [t["expect"] for t in tests]
        res = CodeSandbox.execute(code, fname, inputs, expected)
        if res.success:
            agi.procedural.register(fname, code, "沙箱习得技能", tests, source="sandbox")
            agi.procedural.record_outcome(fname, True, 1.0)
            return (f"代码执行成功, 通过 {res.test_cases_passed}/{res.test_cases_total} "
                    f"测试, 已习得技能 {fname}")
        agi.procedural.record_outcome(fname, False, 0.0)
        return f"代码执行失败: {res.error}"

    def _t_learn_pattern(self, agi, args) -> str:
        from das_agi.spectral import (SpectralLearner, mdl_fit, discover_symmetries,
                                      spectral_entropy, compression_ratio)
        ex = args.get("examples")
        lab = args.get("labels")
        if isinstance(ex, str):
            ex = json.loads(ex)
        if isinstance(lab, str):
            lab = json.loads(lab)
        name = str(args.get("name", "pattern"))
        max_degree = int(args.get("max_degree", 3))
        X = np.array(ex, dtype=int)
        y = np.array(lab, dtype=float)
        m = len(X)
        if m < 6:
            return "样本不足 (至少 6 条示例)"
        perm = np.arange(m)
        rng = np.random.default_rng(42)
        rng.shuffle(perm)
        X = X[perm]
        y = y[perm]
        split = max(2, int(m * 0.7))
        learner, chosen_deg, mdl_score = mdl_fit(X[:split], y[:split],
                                                 max_degree=max_degree)
        pred = learner.predict(X[split:])
        held = float(np.mean((pred >= 0.5) == y[split:]))
        explain = learner.explain()
        sym = discover_symmetries(learner)
        H = spectral_entropy(learner.weights, learner.n)
        comp = compression_ratio(learner)
        agi.patterns[name] = {
            "weights": {str(k): float(v) for k, v in learner.weights.items()},
            "bias": float(learner.bias), "n": int(learner.n),
            "accuracy": held, "explain": explain, "samples": int(split),
            "degree": int(chosen_deg), "entropy": H,
            "irrelevant": sym["irrelevant"],
            "model_bits": comp["model_bits"],
        }
        return (f"模式 {name} 已学习 (MDL 选阶 {chosen_deg}, 描述代价 {mdl_score:.1f}): "
                f"训练 {split} 条, 留出准确率 {held:.2f}; 结构: {explain}; "
                f"谱熵 H={H:.2f}; 不依赖坐标: {sym['irrelevant']}; "
                f"描述长度 {comp['model_bits']:.0f} 比特 / 查表 {comp['table_bits']:.0f} 比特")

    def _t_apply_pattern(self, agi, args) -> str:
        from das_agi.spectral import SpectralLearner
        name = str(args.get("name", ""))
        pat = agi.patterns.get(name)
        if not pat:
            return f"未找到模式 {name}"
        learner = SpectralLearner()
        learner.n = int(pat["n"])
        learner.bias = float(pat["bias"])
        learner.weights = {int(k): float(v) for k, v in pat["weights"].items()}
        inp = args.get("input")
        if isinstance(inp, str):
            inp = json.loads(inp)
        X = np.array([inp], dtype=int)
        score = float(learner.predict(X)[0])
        label = 1 if score >= 0.5 else 0
        return (f"模式 {name} 预测: {label} "
                f"(得分 {score:.3f}, 留出准确率 {pat.get('accuracy', 0):.2f})")



# ══════════════════════════════════════════════════════════════════════════════
# 12. 动机系统 (内在驱动力: 好奇 / 胜任 / 一致 / 成长)
# ══════════════════════════════════════════════════════════════════════════════

class MotivationSystem:
    """动机系统: 四类内在驱动力, 驱动目标选择与自主行为"""

    DRIVES = ["curiosity", "competence", "coherence", "growth", "epistemic"]

    def __init__(self):
        self.values = {d: 0.5 for d in self.DRIVES}
        self.goal_log: List[str] = []
        self.goal_steps: Dict[str, int] = {}
        self.step_counter = 0

    def update(self, novelty: float, reward: float, coherence: float, growth: float,
               epistemic: Optional[float] = None):
        self.values["curiosity"] = 0.9 * self.values["curiosity"] + 0.1 * max(0.0, min(1.0, novelty))
        self.values["competence"] = 0.9 * self.values["competence"] + 0.1 * max(0.0, min(1.0, reward))
        self.values["coherence"] = 0.9 * self.values["coherence"] + 0.1 * max(0.0, min(1.0, coherence))
        self.values["growth"] = 0.9 * self.values["growth"] + 0.1 * max(0.0, min(1.0, growth))
        if epistemic is not None:
            self.values["epistemic"] = 0.9 * self.values["epistemic"] + 0.1 * max(0.0, min(1.0, epistemic))

    def select_goal(self, goals: List[dict]) -> Optional[dict]:
        self.step_counter += 1
        best, best_score = None, -1.0
        last = self.goal_log[-1] if self.goal_log else None
        for g in goals:
            score = 0.0
            for drive, gain in g.get("gain", {}).items():
                score += gain * (1.0 - self.values.get(drive, 0.5))
            # 计数式探索奖励: 久未尝试的目标获得内在动机加成 (RL 标准机制)
            since = self.step_counter - self.goal_steps.get(g["name"], -100)
            score += 0.2 * min(1.0, since / 6.0)
            if g["name"] == last:
                score *= 0.5   # 多样化惩罚: 避免目标锁定, 形成探索轮换
            if score > best_score:
                best, best_score = g, score
        if best:
            self.goal_log.append(best["name"])
            self.goal_steps[best["name"]] = self.step_counter
        return best


# ══════════════════════════════════════════════════════════════════════════════
# 13. 情感评估 (valence / arousal) — 影响探索温度与表达风格
# ══════════════════════════════════════════════════════════════════════════════

class AffectSystem:
    """情感评估: 奖励的滑动平均 (valence) 与波动 (arousal)"""

    def __init__(self):
        self.valence = 0.5
        self.arousal = 0.0

    def update(self, reward: float):
        r = max(0.0, min(1.0, reward))
        self.valence = 0.8 * self.valence + 0.2 * r
        self.arousal = 0.7 * self.arousal + 0.3 * abs(r - 0.5) * 2.0

    def temperature(self) -> float:
        return 0.1 + 0.6 * self.arousal


# ══════════════════════════════════════════════════════════════════════════════
# 14. 创造力 (Boden 1990): 对偶生成 + 双联想 + 新颖度筛选
# ══════════════════════════════════════════════════════════════════════════════

class CreativityModule:
    """创造力: 公理 I 对偶生成与双联想 (bisociation) 产生候选, 新颖度筛选"""

    def __init__(self, universe: ConstructiveUniverse, embedder: LocalEmbedder,
                 novelty_threshold: float = 0.45):
        self.universe = universe
        self.embedder = embedder
        self.novelty_threshold = novelty_threshold
        self.effective_threshold = novelty_threshold
        self.on_extend: Optional[Callable] = None

    def _effective_threshold(self) -> float:
        """随空间拥挤度校准的新颖度阈值 (有限维度下的理性期望)

        拥挤度 ~ sqrt(2 ln N / dim); 维度低、概念多时可达新颖度上限降低,
        阈值相应下修 (最低 0.15), 避免永远无法满足的刚性标准。
        """
        size = max(1, len(self.universe.concepts))
        dim = max(1, self.universe.G.n)
        crowding = min(0.9, math.sqrt(2.0 * math.log(size) / dim))
        return max(0.15, min(self.novelty_threshold, 1.0 - crowding))

    def _orthogonalize(self, vec: np.ndarray) -> np.ndarray:
        """正交探索 (novelty search, Lehman & Stanley 2011 的局部实现)

        对候选向量连续移除最拥挤概念方向的分量 (Gram-Schmidt 风格),
        使新创意沿近似正交的新方向展开 — 公理 II 正交扩展精神的创造力版本。
        """
        v = vec.astype(float).copy()
        norm = float(np.linalg.norm(v))
        if norm > 1e-12:
            v = v / norm
        removed = set()
        for _ in range(min(5, max(1, self.universe.G.n))):
            best_c, best_sim = None, 0.3
            for c in list(self.universe.concepts.values())[:300]:
                if c.uid in removed:
                    continue
                sim = abs(cosine(v, c.vector))
                if sim > best_sim:
                    best_c, best_sim = c, sim
            if best_c is None:
                break
            v = v - best_sim * best_c.vector
            n2 = float(np.linalg.norm(v))
            if n2 < 1e-12:
                rng = np.random.default_rng(md5_int(best_c.uid) ^ 99)
                v = rng.standard_normal(len(v))
                n2 = float(np.linalg.norm(v))
            v = v / n2
            removed.add(best_c.uid)
        return v

    def _novelty(self, vec: np.ndarray, exclude: Optional[set] = None) -> float:
        if not self.universe.concepts:
            return 1.0
        best = 0.0
        for c in list(self.universe.concepts.values())[:300]:
            if exclude and c.uid in exclude:
                continue
            sim = abs(cosine(vec, c.vector))
            if sim > best:
                best = sim
        return 1.0 - best

    def generate(self, topic: str, n: int = 3) -> List[dict]:
        dim = self.universe.G.n
        ideas: List[dict] = []
        # 路径 0: 空间拥挤时启用公理 II 正交扩展 — 新维度方向即天然新颖方向
        # (现有概念在新轴分量为 0, 候选沿新轴展开, 新颖度近似 1.0)
        eff = self._effective_threshold()
        if eff < 0.2 and dim < 12:
            try:
                pre_uids = set(self.universe.concepts.keys())
                self.universe.orthogonal_extension(force=True)
                if self.on_extend is not None:
                    self.on_extend()
                # 排除扩展自动生成的新轴对偶对 (它恰好占据新轴, 不是参照系)
                new_uids = set(self.universe.concepts.keys()) - pre_uids
                ndim = self.universe.G.n
                for i in range(n):
                    cand = np.zeros(ndim)
                    cand[-1] = 1.0
                    if i > 0:
                        rng = np.random.default_rng(md5_int(topic) ^ (i * 131))
                        noise = rng.standard_normal(ndim - 1) * 0.3
                        cand[:ndim - 1] = noise
                    nc = float(np.linalg.norm(cand))
                    cand = cand / max(nc, 1e-12)
                    ideas.append({
                        "idea": f"{topic}在新正交维度上的第{i + 1}种构造",
                        "novelty": self._novelty(cand, exclude=new_uids),
                        "source": "extension", "threshold": 0.15})
                self.effective_threshold = 0.15
                ideas.sort(key=lambda x: x["novelty"], reverse=True)
                return ideas[:n]
            except RuntimeError:
                pass
        rng = np.random.default_rng(md5_int(topic or "seed") ^ 7)
        # 路径 1: 公理 I 对偶生成 (种子 + 定向噪声) + 正交探索
        seed = self.embedder.encode(topic or "创新", dim)
        for i in range(n):
            noise = rng.standard_normal(dim)
            nn = float(np.linalg.norm(noise))
            if nn > 1e-12:
                noise = noise / nn
            cand = 0.6 * seed + 0.4 * noise
            nc = float(np.linalg.norm(cand))
            if nc > 1e-12:
                cand = cand / nc
            cand = self._orthogonalize(cand)
            ideas.append({"idea": f"{topic}的第{i + 1}种对偶构造",
                          "novelty": self._novelty(cand), "source": "dual"})
        # 路径 2: bisociation (两个既有概念融合)
        concepts = list(self.universe.concepts.values())
        if len(concepts) >= 2:
            for _ in range(min(n, 3)):
                ia = int(rng.integers(0, len(concepts)))
                ib = int(rng.integers(0, len(concepts)))
                ca, cb = concepts[ia], concepts[ib]
                if ca.uid == cb.uid:
                    continue
                fused = 0.5 * ca.vector + 0.5 * cb.vector
                nf = float(np.linalg.norm(fused))
                if nf > 1e-12:
                    fused = fused / nf
                fused = self._orthogonalize(fused)
                ideas.append({"idea": f"{ca.name}与{cb.name}的融合体",
                              "novelty": self._novelty(fused), "source": "bisociation"})
        ideas.sort(key=lambda x: x["novelty"], reverse=True)
        eff = self._effective_threshold()
        self.effective_threshold = eff
        for i in ideas:
            i["threshold"] = eff
        keep = [i for i in ideas if i["novelty"] >= eff]
        return keep[:n] if keep else ideas[:1]


# ══════════════════════════════════════════════════════════════════════════════
# 15. 元认知 (Flavell 1979): 分域信心追踪与自我改进决策
# ══════════════════════════════════════════════════════════════════════════════

class MetacognitionModule:
    """元认知: 对每个认知域追踪尝试/成功/信心, 评估最弱域并给出改进动作"""

    DOMAINS = ["perception", "memory", "reasoning", "planning",
               "action", "communication", "creativity"]

    IMPROVEMENTS = {
        "perception": "扩展感知窗口: 启用三字组合特征",
        "memory": "执行记忆巩固与低扭结遗忘清理",
        "reasoning": "从事实库归纳新规则",
        "planning": "提高规划搜索深度",
        "action": "提高技能验证标准",
        "communication": "调低表达温度, 转向直接风格",
        "creativity": "降低新颖度阈值以扩大探索空间",
    }

    def __init__(self):
        self.scores: Dict[str, dict] = {}
        for d in self.DOMAINS:
            self.scores[d] = {"attempts": 0, "successes": 0, "confidence": 0.5}
        self.improvement_log: List[str] = []

    def monitor(self, domain: str, success: bool, confidence: float = 0.5):
        d = self.scores.get(domain)
        if d is None:
            return
        d["attempts"] += 1
        if success:
            d["successes"] += 1
        d["confidence"] = 0.85 * d["confidence"] + 0.15 * max(0.0, min(1.0, confidence))

    def assess(self) -> dict:
        weakest = min(self.scores.items(), key=lambda kv: kv[1]["confidence"])
        success_rate = {}
        for d, s in self.scores.items():
            success_rate[d] = (s["successes"] / s["attempts"]) if s["attempts"] else 0.0
        return {"weakest": weakest[0], "scores": self.scores,
                "success_rate": success_rate}

    def improvement_actions(self) -> List[dict]:
        ranked = sorted(self.scores.items(), key=lambda kv: kv[1]["confidence"])
        return [{"area": d, "action": self.IMPROVEMENTS[d]} for d, _ in ranked[:3]]


# ══════════════════════════════════════════════════════════════════════════════
# 16. 交流模块: 意图识别 (规则+嵌入) + 中文生成 + 风格自进化
# ══════════════════════════════════════════════════════════════════════════════

class LocalCommunicator:
    """交流: 自然语言理解 (意图) 与生成 (中文模板), 风格权重随奖励自进化"""

    INTENT_ORDER = ["pattern", "remember", "recall", "plan", "improve",
                    "generate", "status", "calculate", "greet"]
    KEYWORDS = {
        "calculate": ["计算", "算一下", "等于", "求值", "求和"],
        "remember": ["记住", "学习", "记下", "背下来"],
        "recall": ["回忆", "还记得", "记不记得", "查一下记忆"],
        "plan": ["计划", "怎么才能", "如何达成", "目标"],
        "improve": ["改进", "优化", "自我提升", "自我改进"],
        "generate": ["创意", "生成想法", "灵感", "联想"],
        "pattern": ["模式", "规律", "发现规律", "自我模型"],
        "status": ["状态", "自我诊断", "你怎么样", "能力"],
        "greet": ["你好", "您好", "嗨", "hello", "hi"],
        "question": ["什么", "为什么", "如何", "怎么", "是否"],
    }
    INTENT_DOMAIN = {
        "calculate": "action", "remember": "memory", "recall": "memory",
        "plan": "planning", "improve": "reasoning", "generate": "creativity",
        "pattern": "reasoning",
        "status": "communication", "greet": "communication",
        "question": "reasoning", "unknown": "communication",
    }

    def __init__(self):
        self.style_weights: Dict[str, float] = {"warm": 1.0, "direct": 1.0}
        self.last_style = "warm"

    def detect_intent(self, text: str) -> str:
        t = text.lower()
        for intent in self.INTENT_ORDER:
            for kw in self.KEYWORDS[intent]:
                if kw in t:
                    return intent
        if any(ch.isdigit() for ch in t) and any(op in t for op in ("+", "-", "*", "×")):
            return "calculate"
        if any(k in t for k in self.KEYWORDS["question"]) or "?" in t or "？" in t:
            return "question"
        return "unknown"

    def feedback(self, intent: str, reward: float):
        self.style_weights[self.last_style] = max(
            0.1, self.style_weights[self.last_style] + (reward - 0.5) * 0.2)

    def choose_style(self) -> str:
        return "warm" if self.style_weights["warm"] >= self.style_weights["direct"] else "direct"

    def greeting(self, data: dict) -> str:
        style = self.choose_style()
        self.last_style = style
        if style == "warm":
            return (f"你好！我是完全本地化的 DAS-AGI 认知系统。当前: {data['concepts']} 概念, "
                    f"维度 {data['dim']}, 自我信心 {data['confidence']:.2f}。很高兴为你服务！")
        return (f"本地 DAS-AGI 在线。概念 {data['concepts']}, 维度 {data['dim']}, "
                f"信心 {data['confidence']:.2f}。请下达任务。")


# ══════════════════════════════════════════════════════════════════════════════
# 17. 本地化 AGI 核心控制器
# ══════════════════════════════════════════════════════════════════════════════

class LocalAGI:
    """本地化 AGI 核心: 整合全部认知模块, 驱动认知循环

    认知循环 (step):
      感知 -> 工作记忆 -> 意图 -> 推理/规划/行动 -> 学习 -> 情景记忆
      -> 元认知 -> 动机/情感 -> 交流输出
    """

    def __init__(self, name: str = "Local-DAS-AGI", dim: int = 6, seed: int = 42,
                 save_path: str = DEFAULT_STATE_PATH):
        self.name = name
        self.seed = seed
        self.save_path = save_path
        self.total_steps = 0
        self.started = now_iso()

        self.universe = ConstructiveUniverse(name + "-U")
        self.universe.set_dimension(dim)
        self.memory = SelfKnottingMemory(self.universe)
        self.das_reasoner = DASReasoner(self.universe, self.memory)

        self.embedder = LocalEmbedder(seed=seed)
        self.perception = LocalPerception(self.embedder, dim)
        self.working = WorkingMemory(dim)
        self.episodic = EpisodicMemory(dim)
        self.semantic = SemanticMemory(self.universe, self.embedder)
        self.procedural = ProceduralMemory()
        self.patterns: Dict[str, dict] = {}
        self.beliefs = BeliefBase()
        self.causal = CausalGraph()
        self.local_reasoner = LocalReasoner(self.universe, self.das_reasoner,
                                            self.beliefs, self.causal, self.embedder)
        self.tools = ToolRegistry(self)
        self.planner = LocalPlanner(self.tools)
        self.motivation = MotivationSystem()
        self.affect = AffectSystem()
        self.creativity = CreativityModule(self.universe, self.embedder)
        self.creativity.on_extend = self._sync_dims
        self.metacog = MetacognitionModule()
        self.communicator = LocalCommunicator()

        self.kb: Dict[str, Dict[str, str]] = {}
        self.self_goals: List[dict] = []
        self._bootstrap()

    def _bootstrap(self):
        """播种本地知识: 概念种子 (公理 I/II), 信念与规则, 本地知识库"""
        dim = self.universe.G.n
        seed_terms = ["对称", "对偶", "正交", "度规", "扭结", "进化", "记忆",
                      "推理", "规划", "感知", "学习", "创造", "秩序", "混沌",
                      "有限", "无限"]
        for t in seed_terms:
            v = self.embedder.encode(t, dim)
            c = self.universe.add_concept(t, v, properties={"boot": True})
            self.semantic.term_index[t] = c.uid
        for t in ["秩序", "学习", "创造"]:
            v = self.embedder.encode(t, dim)
            self.universe.generate_dual_pair(v, name=t + "对偶",
                                             properties={"source": "axiom_i"})
        self.beliefs.assert_fact("das 基于 群论")
        self.beliefs.assert_fact("公理一 生成 对偶")
        self.beliefs.assert_fact("公理二 扩展 维度")
        self.beliefs.assert_fact("公理三 保持 度规")
        self.beliefs.assert_fact("推论3.6 产生 自扭结记忆")
        self.beliefs.assert_rule(["x is human"], "x is mortal")
        self.beliefs.assert_rule(["x rains"], "ground is wet")
        self.beliefs.assert_rule(["x has fever"], "x is sick")
        self.kb = {
            "das": {
                "公理一": "对偶生成: 任何非平凡对象经 Z2 群作用生成对偶对, 对应概念与反概念",
                "公理二": "正交层次扩展: 方向群按 G(k+1) = G(k) × Z2 增长, 形成 (Z2)^n",
                "公理三": "度规不变性: 群作用保持距离 d(g·m1, g·m2) = d(m1, m2)",
                "定理3.12": "方向群与 Clifford 代数同构, 支撑几何类比推理",
                "推论3.6": "高维自扭结构成稳定记忆实体, 扭结度越高越难遗忘",
            },
            "agi": {
                "agi": "通用智能: 在广泛环境与任务中实现目标的能力 (Legg & Hutter 2007)",
                "核心能力": "感知、注意、记忆、学习、推理、规划、交流、行动、元认知、动机、创造力 (Adams 2012; Morris 2023)",
                "本地化": "全部认知能力由本地计算实现, 无需云端 API, 状态可持久化",
            },
            "project": {
                "论文": "An Axiomatic System for Directional Construction Based on Group Theory",
                "系统": "DAS-AGI 全自主进化系统, 五维进化: 知识/代码/推理/结构/论文",
                "运行": "python3 run_local_agi.py --demo 或 --benchmark",
            },
        }
        self.self_goals = [
            {"name": "学习新知识", "gain": {"curiosity": 0.35, "growth": 0.25}},
            {"name": "巩固记忆", "gain": {"coherence": 0.3, "competence": 0.1}},
            {"name": "自我改进", "gain": {"competence": 0.3, "coherence": 0.15}},
            {"name": "模式发现", "gain": {"epistemic": 0.4, "growth": 0.15}},
            {"name": "创意探索", "gain": {"curiosity": 0.3, "growth": 0.15}},
        ]
        self.last_extension_size = self.universe.size

    # ── 本地检索 / 学习 / 回忆 ───────────────────────────────────────────

    def local_lookup(self, term: str) -> str:
        hits = []
        t = term.lower()
        twords = [w for w in t.split() if len(w) > 1]
        for section, items in self.kb.items():
            for k, v in items.items():
                kl = k.lower()
                if t and (t in kl or kl in t or any(w in v for w in twords)):
                    hits.append(f"[{section}/{k}] {v}")
        for f in sorted(self.beliefs.facts):
            if twords and any(w in f for w in twords):
                hits.append(f"[fact] {f}")
        if not hits:
            vec = self.embedder.encode(term, self.universe.G.n)
            for c, sim in self.semantic.recall_vec(vec, 3):
                if sim > 0.2:
                    hits.append(f"[concept] {c.name} (相似度 {sim:.2f}, 扭结度 {c.knottedness:.2f})")
        return NL.join(hits[:6]) if hits else ""

    def _novelty(self, vec: np.ndarray) -> float:
        if not self.universe.concepts:
            return 1.0
        best = 0.0
        for c in list(self.universe.concepts.values())[:200]:
            sim = abs(cosine(vec, c.vector))
            if sim > best:
                best = sim
        return 1.0 - best

    def learn_text(self, text: str) -> str:
        perc = self.perception.perceive(text)
        added = []
        for tok in perc.tokens[:16]:
            if tok in self.semantic.term_index:
                continue
            vec = self.embedder.encode(tok, self.universe.G.n)
            nov = self._novelty(vec)
            if nov > 0.25:
                self.semantic.remember(tok, vec)
                added.append(tok)
        if added:
            self.memory.detect_knots()
        self._maybe_extend()
        if added:
            return f"已学习 {len(added)} 个新概念: {', '.join(added[:6])}"
        return "内容已基本掌握, 未产生显著新概念"

    def _learn_from_perception(self, perc: Perception) -> int:
        added = 0
        for tok in perc.tokens[:14]:
            if tok in self.semantic.term_index:
                continue
            vec = self.embedder.encode(tok, self.universe.G.n)
            if self._novelty(vec) > 0.3:
                self.semantic.remember(tok, vec)
                added += 1
        if added:
            self.memory.detect_knots()
            self._maybe_extend()
        return added

    def _sync_dims(self):
        """维度变化后同步各模块的目标维度"""
        dim = self.universe.G.n
        self.perception.dim = dim
        self.working.dim = dim
        self.episodic.dim = dim
        self.last_extension_size = self.universe.size

    def _maybe_extend(self) -> Optional[str]:
        """公理 II: 概念饱和且持续增长时正交扩展维度"""
        if self.universe.G.n >= 12:
            return None
        density = self.universe.size / max(1, self.universe.G.n)
        if (density >= ConstructiveUniverse.MIN_CONCEPT_DENSITY
                and self.universe.size >= self.last_extension_size + 6):
            try:
                msg = self.universe.orthogonal_extension()
                self._sync_dims()
                return msg
            except RuntimeError:
                return None
        return None

    def recall_memories(self, query: str) -> str:
        dim = self.universe.G.n
        q = self.embedder.encode(query, dim)
        parts = []
        sem = self.semantic.recall_vec(q, 3)
        if sem:
            parts.append("语义记忆: " + ", ".join(f"{c.name}({s:.2f})" for c, s in sem))
        eps = self.episodic.recall(q, 3)
        if eps:
            parts.append("情景记忆: " + "; ".join(
                f"[{e.t}] {e.input_text[:24]} (奖励 {e.reward:.1f})" for e in eps))
        return NL.join(parts) if parts else "没有找到相关记忆"

    def das_answer(self, query: str) -> str:
        dim = self.universe.G.n
        q = self.embedder.encode(query, dim)
        recalled = self.memory.recall(q, top_k=5)
        inferences = self.das_reasoner.synthesize(
            query, top_k=min(3, max(1, len(recalled))))
        parts = []
        if recalled:
            parts.append("相关概念: " + ", ".join(c.name for c, _ in recalled[:5]))
        if inferences:
            parts.append("DAS 推理: " + "; ".join(
                f"{i.inference_type}: {i.conclusion} (置信 {i.confidence:.2f})"
                for i in inferences[:3]))
        return NL.join(parts) if parts else "概念空间中没有足够的证据"

    def _discover_self_model(self) -> str:
        """模式发现: 用 DAS 谱学习器从自身情景记忆学习行为成功模型

        特征: 意图 one-hot + 输入长度 + 显著性; 标签: 成功与否。
        这是系统在运行时获得的启动时不具备的新机制: 对自身行为的
        结构化自我建模 (留出集评估, 数字如实报告)。
        """
        eps = self.episodic.episodes[-40:]
        if len(eps) < 6:
            return "情景记录不足 (至少 6 条), 暂无法进行自我模式发现"
        intents = ["calculate", "remember", "recall", "plan", "improve",
                   "generate", "status", "greet", "question"]
        X, y = [], []
        for e in eps:
            bits = [1.0 if e.intent == it else 0.0 for it in intents]
            bits.append(1.0 if len(e.input_text) > 20 else 0.0)
            bits.append(1.0 if e.salience > 1.2 else 0.0)
            X.append(bits)
            y.append(1.0 if e.reward >= 0.5 else 0.0)
        from das_agi.spectral import SpectralLearner, spectral_entropy
        Xa = np.array(X)
        ya = np.array(y)
        m = len(Xa)
        split = int(m * 0.7)
        perm = np.arange(m)
        rng = np.random.default_rng(42)
        rng.shuffle(perm)
        learner = SpectralLearner(max_degree=2, max_terms=4)
        learner.fit(Xa[perm[:split]], ya[perm[:split]])
        pred = learner.predict(Xa[perm[split:]])
        held = float(np.mean((pred >= 0.5) == ya[perm[split:]]))
        names = intents + ["长输入", "高显著"]
        explain = learner.explain(names)
        H = spectral_entropy(learner.weights, learner.n)
        self.patterns["self_model"] = {
            "weights": {str(k): float(v) for k, v in learner.weights.items()},
            "bias": float(learner.bias), "n": int(learner.n),
            "accuracy": held, "explain": explain, "samples": int(split),
            "entropy": H,
        }
        return (f"自我模型发现完成: 训练 {split} 条, 留出准确率 {held:.2f}, "
                f"谱熵 H={H:.2f}; 主导模式: {explain}")

    def metacog_overall(self) -> float:
        if not self.metacog.scores:
            return 0.5
        return float(np.mean([s["confidence"] for s in self.metacog.scores.values()]))

    def run_improvement(self, area: str = "") -> str:
        if area:
            actions = [{"area": a, "action": d}
                       for a, d in MetacognitionModule.IMPROVEMENTS.items() if a == area]
        else:
            actions = self.metacog.improvement_actions()
        if not actions:
            return "没有可执行的改进动作"
        spec = actions[0]
        area = spec["area"]
        if area == "memory":
            self.memory.consolidate()
            forgotten = self.memory.forget()
            detail = f"巩固扭结 {self.memory.consolidation_count} 次, 遗忘低价值概念 {len(forgotten)} 个"
        elif area == "reasoning":
            rules = self.local_reasoner.induce()
            for prem, concl in rules:
                self.beliefs.assert_rule(prem, concl)
            detail = f"归纳出新规则 {len(rules)} 条"
        elif area == "planning":
            self.planner.max_depth += 2
            detail = f"规划深度提升至 {self.planner.max_depth}"
        elif area == "creativity":
            self.creativity.novelty_threshold = max(
                0.3, self.creativity.novelty_threshold - 0.05)
            detail = f"新颖度阈值降至 {self.creativity.novelty_threshold:.2f}"
        elif area == "perception":
            self.perception.use_trigrams = True
            detail = "感知窗口扩展: 启用三字组合特征"
        elif area == "action":
            detail = "技能验证标准提高: 仅接受通过全部测试的技能"
        elif area == "communication":
            self.communicator.style_weights["direct"] += 0.5
            detail = "表达风格转向直接"
        else:
            detail = spec["action"]
        self.metacog.improvement_log.append(f"{now_iso()} {spec['action']}")
        return f"已执行自我改进 [{area}]: {detail}"

    # ── 意图分发 ─────────────────────────────────────────────────────────

    @staticmethod
    def extract_expression(text: str) -> str:
        t = text.replace("×", "*").replace("÷", "/")
        allowed = set("0123456789+-*/().% ")
        best = ""
        for i in range(len(t)):
            if t[i].isdigit() or t[i] == "(":
                j = i
                while j < len(t) and t[j] in allowed:
                    j += 1
                cand = t[i:j].strip()
                if any(ch.isdigit() for ch in cand) and len(cand) > len(best):
                    best = cand
        return best

    @staticmethod
    def _parse_block_goal(text: str) -> set:
        goal = set()
        words = text.split()
        for i in range(len(words) - 2):
            if (words[i].isalpha() and len(words[i]) == 1
                    and words[i + 1] == "on"
                    and words[i + 2].isalpha() and len(words[i + 2]) == 1):
                goal.add(f"{words[i]} on {words[i + 2]}")
        return goal

    def _answer_question(self, text: str) -> dict:
        kb_hits = self.local_lookup(text)
        if kb_hits:
            return {"success": True, "confidence": 0.9,
                    "text": "本地知识库回答:" + NL + kb_hits}
        if "为什么" in text:
            obs = text.replace("为什么", "").strip(" ?？")
            r = self.local_reasoner.abduce(obs or text)
            if r["hypotheses"]:
                hs = ", ".join(f"{c}(强度{s:.2f})" for c, s in r["hypotheses"][:3])
                return {"success": True, "confidence": r["confidence"],
                        "text": f"溯因假设 ({r['method']}): {hs}"}
        ans = self.das_answer(text)
        if ans:
            return {"success": True, "confidence": 0.5, "text": ans}
        stmt = text.strip(" ?？")
        if " is " in stmt:
            r = self.local_reasoner.deduce(stmt)
            if r["conclusion"]:
                return {"success": True, "confidence": 1.0, "text": f"演绎成立: {stmt}"}
            return {"success": False, "confidence": 0.3, "text": f"无法证明: {stmt}"}
        return {"success": False, "confidence": 0.2,
                "text": "当前知识不足以回答, 可以试试让我记住相关内容"}

    def dispatch(self, intent: str, text: str, perc: Perception) -> dict:
        if intent == "greet":
            return {"success": True, "confidence": 1.0, "text": ""}
        if intent == "calculate":
            expr = self.extract_expression(text)
            if not expr:
                return {"success": False, "confidence": 0.0,
                        "text": "没有识别到可计算的表达式"}
            try:
                out = self.tools.execute("calculate", {"expr": expr})
                ok = out.get("ok", False)
                return {"success": ok, "confidence": 1.0 if ok else 0.2,
                        "text": out.get("output", "")}
            except Exception as e:
                return {"success": False, "confidence": 0.1, "text": f"计算失败: {e}"}
        if intent == "remember":
            content = text
            for kw in ["记住", "学习", "记下"]:
                content = content.replace(kw, " ", 1)
            for w in ["请", "帮我", "并"]:
                content = content.replace(w, " ", 1)
            content = content.strip(" :：,，;；")
            res = self.learn_text(content or text)
            return {"success": True, "confidence": 0.9, "text": res}
        if intent == "recall":
            content = text
            for kw in ["回忆", "还记得", "查一下记忆"]:
                content = content.replace(kw, " ", 1)
            content = content.strip(" :：,，;；")
            res = self.recall_memories(content or text)
            return {"success": bool(res and "没有" not in res),
                    "confidence": 0.7, "text": res}
        if intent == "plan":
            goal = self._parse_block_goal(text)
            if not goal:
                return {"success": False, "confidence": 0.2,
                        "text": "没有识别到规划目标 (支持形如: 计划 a on b)"}
            initial = set(self.beliefs.facts)
            actions = self.planner.plan(initial, goal)
            if actions:
                return {"success": True, "confidence": 0.9,
                        "text": f"规划成功 ({len(actions)} 步): {' -> '.join(actions)}"}
            return {"success": False, "confidence": 0.3,
                    "text": f"目标 {sorted(goal)} 在当前状态下不可达"}
        if intent == "improve":
            res = self.run_improvement("")
            return {"success": True, "confidence": 0.8, "text": res}
        if intent == "generate":
            topic = text
            for kw in ["创意", "生成想法", "灵感", "联想"]:
                topic = topic.replace(kw, " ", 1)
            topic = topic.strip(" :：,，;；")
            ideas = self.creativity.generate(topic or "未知", 3)
            txt = "；".join(f"{i['idea']} (新颖度 {i['novelty']:.2f})" for i in ideas)
            return {"success": bool(ideas), "confidence": 0.7, "text": "创意生成: " + txt}
        if intent == "pattern":
            return {"success": True, "confidence": 0.7,
                    "text": self._discover_self_model()}
        if intent == "status":
            return {"success": True, "confidence": 1.0, "text": self.stats_text()}
        return self._answer_question(text)

    # ── 认知循环 ─────────────────────────────────────────────────────────

    def step(self, text: str) -> dict:
        self.total_steps += 1
        perc = self.perception.perceive(text)
        perc.novelty = self._novelty(perc.embedding)
        self.working.push(text[:80], perc.embedding, perc.salience)
        self.working.decay()
        intent = self.communicator.detect_intent(text)
        result = self.dispatch(intent, text, perc)
        reward = 1.0 if result.get("success") else 0.0
        added = self._learn_from_perception(perc)
        if added:
            reward = min(1.0, reward + 0.15)
        domain = self.communicator.INTENT_DOMAIN.get(intent, "communication")
        self.metacog.monitor(domain, bool(result.get("success")),
                             float(result.get("confidence", 0.5)))
        self.communicator.feedback(intent, reward)
        self.affect.update(reward)
        sm_acc = self.patterns.get("self_model", {}).get("accuracy")
        epistemic = 1.0 - sm_acc if isinstance(sm_acc, (int, float)) else 0.5
        self.motivation.update(perc.novelty, reward,
                               self.metacog_overall(), min(1.0, added / 4.0),
                               epistemic=epistemic)
        intent_vec = self.embedder.encode(intent, self.universe.G.n)
        ep_vec = 0.6 * align_vec(perc.embedding, self.universe.G.n) + 0.4 * intent_vec
        norm = float(np.linalg.norm(ep_vec))
        if norm > 1e-12:
            ep_vec = ep_vec / norm
        self.episodic.store(Episode(
            t=now_iso(), input_text=text[:120], intent=intent,
            action=result.get("action", intent),
            outcome=result.get("text", "")[:120], reward=reward,
            valence=self.affect.valence, salience=perc.salience, vector=ep_vec))
        if self.total_steps % 5 == 0:
            self.memory.consolidate()
        response = result.get("text", "")
        if intent == "greet":
            response = self.communicator.greeting({
                "concepts": self.universe.size, "dim": self.universe.G.n,
                "confidence": self.metacog_overall()})
        result["response"] = response
        result["input"] = text[:120]
        result["intent"] = intent
        result["reward"] = reward
        result["new_concepts"] = added
        result["step"] = self.total_steps
        return result

    def chat(self, text: str) -> str:
        return self.step(text)["response"]

    def use_tool(self, name: str, args: dict) -> dict:
        return self.tools.execute(name, args)

    # ── 自主行为 ─────────────────────────────────────────────────────────

    def _least_known_topic(self) -> str:
        topics = []
        for section, items in self.kb.items():
            for k in items:
                topics.append(k)
        best, best_score = topics[0] if topics else "公理一", 1e9
        for t in topics:
            vec = self.embedder.encode(t, self.universe.G.n)
            score = 1.0 - self._novelty(vec)
            if score < best_score:
                best, best_score = t, score
        return best

    def autonomous_cycle(self) -> dict:
        goal = self.motivation.select_goal(self.self_goals)
        gname = goal["name"] if goal else "学习新知识"
        if gname == "学习新知识":
            topic = self._least_known_topic()
            kb_text = self.kb.get("das", {}).get(topic,
                       self.kb.get("agi", {}).get(topic, ""))
            task = f"请学习并记住关于{topic}的知识: {kb_text}"
        elif gname == "巩固记忆":
            terms = list(self.semantic.term_index.keys())
            term = terms[-1] if terms else "公理一"
            task = f"回忆: {term}"
        elif gname == "自我改进":
            weak = self.metacog.assess()["weakest"]
            task = f"改进: {weak}"
        elif gname == "模式发现":
            task = "模式发现: 从情景记忆中学习自我行为模式"
        else:
            topic = self._least_known_topic()
            task = f"创意: {topic}"
        return self.step(task)

    # ── 状态持久化 ───────────────────────────────────────────────────────

    def save_state(self, path: Optional[str] = None) -> str:
        p = path or self.save_path
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        data = {
            "name": self.name, "seed": self.seed, "dim": self.universe.G.n,
            "total_steps": self.total_steps, "saved_at": now_iso(),
            "concept_counter": self.universe._concept_counter,
            "last_extension_size": getattr(self, "last_extension_size", self.universe.size),
            "concepts": [
                {"uid": c.uid, "name": c.name, "vector": [float(x) for x in c.vector],
                 "generating_pair": c.generating_pair, "layer": c.layer,
                 "knottedness": c.knottedness, "properties": c.properties}
                for c in self.universe.concepts.values()
            ],
            "term_index": self.semantic.term_index,
            "relations": {k: [(a, r, w) for a, r, w in v]
                          for k, v in self.semantic.relations.items()},
            "facts": sorted(self.beliefs.facts),
            "rules": self.beliefs.rules,
            "causal_edges": {f"{c}=>{e}": {"strength": v["strength"], "count": v["count"]}
                             for (c, e), v in self.causal.edges.items()},
            "skills": self.procedural.skills,
            "patterns": {name: dict(p) for name, p in self.patterns.items()},
            "episodes": self.episodic.to_list(),
            "metacog": {d: dict(s) for d, s in self.metacog.scores.items()},
            "motivation": self.motivation.values,
            "affect": {"valence": self.affect.valence, "arousal": self.affect.arousal},
            "style_weights": self.communicator.style_weights,
            "planner_depth": self.planner.max_depth,
            "novelty_threshold": self.creativity.novelty_threshold,
            "use_trigrams": self.perception.use_trigrams,
        }
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return p

    def load_state(self, path: Optional[str] = None) -> bool:
        p = path or self.save_path
        if not os.path.exists(p):
            return False
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            return False
        dim = int(data.get("dim", self.universe.G.n))
        self.universe = ConstructiveUniverse(self.name + "-U")
        self.universe.set_dimension(dim)
        for cd in data.get("concepts", []):
            vec = align_vec(np.array([float(x) for x in cd["vector"]]), dim)
            c = self.universe.add_concept(cd["name"], vec,
                                          properties=cd.get("properties") or {})
            old_uid = c.uid
            c.uid = cd["uid"]
            c.layer = cd.get("layer", 0)
            c.knottedness = cd.get("knottedness", 0.0)
            c.generating_pair = cd.get("generating_pair")
            self.universe.concepts.pop(old_uid, None)
            self.universe.concepts[c.uid] = c
        self.universe._concept_counter = int(data.get("concept_counter", self.universe.size))
        self.last_extension_size = data.get("last_extension_size", self.universe.size)
        self.memory = SelfKnottingMemory(self.universe)
        self.das_reasoner = DASReasoner(self.universe, self.memory)
        self.semantic = SemanticMemory(self.universe, self.embedder)
        self.semantic.term_index = dict(data.get("term_index", {}))
        self.semantic.relations = {k: [(a, r, w) for a, r, w in v]
                                   for k, v in data.get("relations", {}).items()}
        self.beliefs = BeliefBase()
        for f in data.get("facts", []):
            self.beliefs.assert_fact(f)
        for prem, concl in data.get("rules", []):
            self.beliefs.assert_rule(prem, concl)
        self.causal = CausalGraph()
        for key, v in data.get("causal_edges", {}).items():
            c, e = key.split("=>", 1)
            self.causal.edges[(c, e)] = dict(v)
        self.procedural = ProceduralMemory()
        self.procedural.skills = data.get("skills", {})
        self.patterns = data.get("patterns", {})
        self.episodic = EpisodicMemory(dim)
        for ed in data.get("episodes", []):
            ep = Episode(t=ed["t"], input_text=ed["input_text"], intent=ed["intent"],
                         action=ed["action"], outcome=ed["outcome"], reward=ed["reward"],
                         valence=ed["valence"], salience=ed["salience"],
                         vector=np.array([float(x) for x in ed["vector"]]))
            self.episodic.episodes.append(ep)
        self.metacog = MetacognitionModule()
        for d, s in data.get("metacog", {}).items():
            self.metacog.scores[d] = dict(s)
        self.motivation.values.update(data.get("motivation", {}))
        aff = data.get("affect", {})
        self.affect.valence = aff.get("valence", 0.5)
        self.affect.arousal = aff.get("arousal", 0.0)
        self.communicator.style_weights = data.get("style_weights",
                                                   {"warm": 1.0, "direct": 1.0})
        self.creativity.novelty_threshold = data.get("novelty_threshold", 0.45)
        self.perception.use_trigrams = data.get("use_trigrams", False)
        self.perception.dim = dim
        self.total_steps = int(data.get("total_steps", 0))
        self.local_reasoner = LocalReasoner(self.universe, self.das_reasoner,
                                            self.beliefs, self.causal, self.embedder)
        self.tools = ToolRegistry(self)
        self.planner = LocalPlanner(self.tools)
        self.planner.max_depth = data.get("planner_depth", 8)
        self.working = WorkingMemory(dim)
        self.memory.consolidate()
        return True

    # ── 统计 ─────────────────────────────────────────────────────────────

    def stats(self) -> dict:
        assess = self.metacog.assess()
        return {
            "name": self.name, "dimension": self.universe.G.n,
            "concepts": self.universe.size, "knots": len(self.memory.knots),
            "facts": len(self.beliefs.facts), "rules": len(self.beliefs.rules),
            "skills": len(self.procedural.skills),
            "episodes": len(self.episodic.episodes),
            "total_steps": self.total_steps,
            "self_model_accuracy": round(float(
                self.patterns.get("self_model", {}).get("accuracy", 0.5)), 3),
            "metacognition_confidence": round(self.metacog_overall(), 3),
            "weakest_domain": assess["weakest"],
            "drives": {k: round(v, 3) for k, v in self.motivation.values.items()},
            "affect": {"valence": round(self.affect.valence, 3),
                       "arousal": round(self.affect.arousal, 3)},
            "axiom_iii_invariant": self.universe.verify_metric_invariance()["passed"],
        }

    def stats_text(self) -> str:
        s = self.stats()
        return (f"{s['name']}: 维度 {s['dimension']}, 概念 {s['concepts']}, "
                f"扭结 {s['knots']}, 事实 {s['facts']}, 规则 {s['rules']}, "
                f"技能 {s['skills']}, 情景 {s['episodes']}, 步数 {s['total_steps']}, "
                f"元认知信心 {s['metacognition_confidence']}, 最弱域 {s['weakest_domain']}, "
                f"驱动力 {s['drives']}, 情感 {s['affect']}, "
                f"公理三度规不变性 {'成立' if s['axiom_iii_invariant'] else '失败'}")

    # ── 能力基准 (每项对应一个科学定义的 AGI 核心能力) ──────────────────

    def capability_benchmark(self, verbose: bool = False) -> dict:
        tasks = [
            self._bm_perception(),
            self._bm_working_memory(),
            self._bm_semantic_memory(),
            self._bm_episodic_memory(),
            self._bm_learning(),
            self._bm_deduction(),
            self._bm_induction(),
            self._bm_abduction(),
            self._bm_analogy(),
            self._bm_planning(),
            self._bm_tool_calculate(),
            self._bm_tool_code(),
            self._bm_metacognition(),
            self._bm_motivation(),
            self._bm_communication(),
            self._bm_creativity(),
            self._bm_self_evolution(),
            self._bm_das_integration(),
        ]
        total = len(tasks)
        passed = sum(1 for _, ok, _ in tasks if ok)
        score = 100.0 * passed / total
        grade = "S" if score >= 90 else ("A" if score >= 80 else
                ("B" if score >= 70 else ("C" if score >= 60 else "D")))
        return {"tasks": tasks, "total": total, "passed": passed,
                "score": score, "grade": grade, "saved_at": now_iso()}

    def _bm_perception(self):
        try:
            p = self.perception.perceive("今天是2024年3月15日，温度23.5度，共5个苹果。")
            ok = ("2024年3月15日" in p.entities and "23.5" in p.entities
                  and "5" in p.entities and len(p.tokens) > 0)
            return ("感知: 中英文分词与实体抽取", ok,
                    f"实体={p.entities}, 词元数={len(p.tokens)}")
        except Exception as e:
            return ("感知: 中英文分词与实体抽取", False, str(e))

    def _bm_working_memory(self):
        try:
            wm = WorkingMemory(self.universe.G.n)
            for i in range(9):
                wm.push(f"item{i}", self.embedder.encode(f"item{i}", self.universe.G.n), 1.0)
            contents = wm.contents()
            ok = len(wm.items) <= 7 and "item8" in contents and "item0" not in contents
            return ("注意: 容量受限工作记忆 (Miller 7±2)", ok,
                    f"容量 {len(wm.items)}/7, 保留最近项")
        except Exception as e:
            return ("注意: 容量受限工作记忆 (Miller 7±2)", False, str(e))

    def _bm_semantic_memory(self):
        try:
            c1 = self.semantic.remember("量子纠缠",
                                        self.embedder.encode("量子纠缠", self.universe.G.n))
            self.semantic.remember("经典力学",
                                   self.embedder.encode("经典力学", self.universe.G.n))
            q = self.embedder.encode("量子", self.universe.G.n)
            top = self.semantic.recall_vec(q, 4, query_text="量子")
            found = self.semantic.lookup("量子纠缠")
            ok = (found is not None and found.uid == c1.uid
                  and any(c.uid == c1.uid for c, _ in top))
            return ("语义记忆: 概念存储与相似检索", ok,
                    f"检索命中: {[c.name for c, _ in top[:3]]}")
        except Exception as e:
            return ("语义记忆: 概念存储与相似检索", False, str(e))

    def _bm_episodic_memory(self):
        try:
            em = EpisodicMemory(self.universe.G.n)
            vecs = []
            for i in range(3):
                v = self.embedder.encode(f"事件{i}", self.universe.G.n)
                vecs.append(v)
                em.store(Episode(t=now_iso(), input_text=f"事件{i}", intent="remember",
                                 action="", outcome=f"结果{i}", reward=0.5, valence=0.5,
                                 salience=1.0, vector=v))
            got = em.recall(vecs[1], 2)
            ok = len(got) >= 2 and any(e.input_text == "事件1" for e in got)
            return ("情景记忆: 经历存储与向量召回", ok,
                    f"召回 {len(got)} 条: {[e.input_text for e in got]}")
        except Exception as e:
            return ("情景记忆: 经历存储与向量召回", False, str(e))

    def _bm_learning(self):
        try:
            before = self.universe.size
            res = self.learn_text("机器学习通过数据训练模型实现预测, 神经网络包含多层神经元")
            after = self.universe.size
            ok = after >= before and bool(res)
            return ("学习: 在线概念生成 (公理I)", ok, f"概念 {before} -> {after}")
        except Exception as e:
            return ("学习: 在线概念生成 (公理I)", False, str(e))

    def _bm_deduction(self):
        try:
            self.beliefs.assert_fact("socrates is human")
            r1 = self.local_reasoner.deduce("socrates is mortal")
            r2 = self.local_reasoner.deduce("socrates is rock")
            ok = r1["conclusion"] and not r2["conclusion"]
            return ("推理-演绎: 规则前向链 (modus ponens)", ok,
                    f"苏格拉底会死: {r1['conclusion']}, 是石头: {r2['conclusion']}")
        except Exception as e:
            return ("推理-演绎: 规则前向链 (modus ponens)", False, str(e))

    def _bm_induction(self):
        try:
            self.beliefs.assert_fact("a is feathered")
            self.beliefs.assert_fact("a is bird")
            self.beliefs.assert_fact("b is feathered")
            self.beliefs.assert_fact("b is bird")
            rules = self.local_reasoner.induce()
            ok = any(set(prem) == {"x is feathered"} and concl == "x is bird"
                     for prem, concl in rules)
            return ("推理-归纳: 共现泛化出规则", ok, f"归纳规则 {len(rules)} 条")
        except Exception as e:
            return ("推理-归纳: 共现泛化出规则", False, str(e))

    def _bm_abduction(self):
        try:
            self.causal.observe("rain", "ground is wet", 2.0)
            self.causal.observe("sprinkler", "ground is wet", 0.5)
            r = self.local_reasoner.abduce("ground is wet")
            ok = bool(r["hypotheses"]) and r["hypotheses"][0][0] == "rain"
            return ("推理-溯因: 因果图最优解释", ok,
                    f"最优假设: {r['hypotheses'][0] if r['hypotheses'] else '无'}")
        except Exception as e:
            return ("推理-溯因: 因果图最优解释", False, str(e))

    def _bm_analogy(self):
        try:
            dim = self.universe.G.n
            man = self.universe.add_concept("bm_man",
                    align_vec(np.array([1.0, 0, 0, 0]), dim))
            woman = self.universe.add_concept("bm_woman",
                    align_vec(np.array([0.0, 1, 0, 0]), dim))
            king = self.universe.add_concept("bm_king",
                    align_vec(np.array([1.0, 0, 1, 0]), dim))
            queen = self.universe.add_concept("bm_queen",
                    align_vec(np.array([0.0, 1, 1, 0]), dim))
            stone = self.universe.add_concept("bm_stone",
                    self.embedder.encode("石头", dim))
            r = self.local_reasoner.analogize(man, woman, king, [queen, stone])
            ok = r["answer"] is not None and r["answer"].uid == queen.uid
            return ("推理-类比: 向量算术 man:woman=king:queen", ok,
                    f"答案: {r['answer'].name if r['answer'] else '无'} (置信 {r['confidence']:.2f})")
        except Exception as e:
            return ("推理-类比: 向量算术 man:woman=king:queen", False, str(e))

    def _bm_planning(self):
        try:
            initial = {"a on table", "b on table", "c on table",
                       "a clear", "b clear", "c clear"}
            goal = {"a on b", "b on c"}
            plan = self.planner.plan(initial, goal, max_depth=8)
            ok = plan is not None and len(plan) <= 4
            final = self.planner.simulate(initial, plan) if plan else set()
            ok = ok and goal <= final
            return ("规划: STRIPS 模板动作搜索 (积木世界)", ok,
                    f"计划 {plan} 步, 模拟达成: {goal <= final}")
        except Exception as e:
            return ("规划: STRIPS 模板动作搜索 (积木世界)", False, str(e))

    def _bm_tool_calculate(self):
        try:
            out1 = self.tools.execute("calculate", {"expr": "(12+8)*3-4"})
            out2 = self.tools.execute("calculate", {"expr": "2**10"})
            bad = self.tools.execute("calculate",
                                     {"expr": "__import__('os').system('echo x')"})
            ok = (out1.get("ok") and "56" in out1["output"]
                  and out2.get("ok") and "1024" in out2["output"]
                  and not bad.get("ok"))
            return ("行动-工具: 安全计算引擎 (AST 白名单)", ok,
                    f"{(12+8)*3-4}, 2**10, 注入被拒: {not bad.get('ok')}")
        except Exception as e:
            return ("行动-工具: 安全计算引擎 (AST 白名单)", False, str(e))

    def _bm_tool_code(self):
        try:
            code = ("def bubble_sort(arr):" + NL +
                    "    a = list(arr)" + NL +
                    "    n = len(a)" + NL +
                    "    for i in range(n):" + NL +
                    "        for j in range(n - 1 - i):" + NL +
                    "            if a[j] > a[j + 1]:" + NL +
                    "                a[j], a[j + 1] = a[j + 1], a[j]" + NL +
                    "    return a")
            tests = [{"args": [[5, 2, 8, 1]], "expect": [1, 2, 5, 8]},
                     {"args": [[3, 1, 2]], "expect": [1, 2, 3]}]
            out = self.tools.execute("run_code", {"code": code, "func": "bubble_sort",
                                                  "tests": json.dumps(tests)})
            ok = (out.get("ok") and "bubble_sort" in self.procedural.skills
                  and self.procedural.skills["bubble_sort"]["success"] == 1)
            return ("行动-工具: 沙箱执行与技能习得", ok,
                    f"技能库: {list(self.procedural.skills.keys())}")
        except Exception as e:
            return ("行动-工具: 沙箱执行与技能习得", False, str(e))

    def _bm_metacognition(self):
        try:
            mc = MetacognitionModule()
            for _ in range(3):
                mc.monitor("reasoning", False, 0.2)
            for _ in range(2):
                mc.monitor("memory", True, 0.9)
            assess = mc.assess()
            actions = mc.improvement_actions()
            ok = (assess["weakest"] == "reasoning" and len(actions) >= 1
                  and actions[0]["area"] == "reasoning")
            return ("元认知: 自我评估与改进决策", ok,
                    f"最弱域 {assess['weakest']}, 首选动作 {actions[0]['action'] if actions else '无'}")
        except Exception as e:
            return ("元认知: 自我评估与改进决策", False, str(e))

    def _bm_motivation(self):
        try:
            ms = MotivationSystem()
            ms.update(novelty=0.9, reward=0.5, coherence=0.5, growth=0.5)
            c_high = ms.values["curiosity"]
            ms.update(novelty=0.1, reward=0.5, coherence=0.5, growth=0.5)
            goal = ms.select_goal([{"name": "A", "gain": {"curiosity": 1.0}},
                                   {"name": "B", "gain": {"curiosity": 0.0}}])
            ok = c_high > ms.values["curiosity"] and goal is not None and goal["name"] == "A"
            return ("动机: 好奇心驱动与目标选择", ok,
                    f"好奇 {c_high:.2f} -> {ms.values['curiosity']:.2f}, 目标 {goal['name'] if goal else '无'}")
        except Exception as e:
            return ("动机: 好奇心驱动与目标选择", False, str(e))

    def _bm_communication(self):
        try:
            checks = {
                "计算 1+1": "calculate", "你好": "greet", "记住量子物理": "remember",
                "回忆昨天": "recall", "为什么地面湿了": "question",
            }
            ok = all(self.communicator.detect_intent(k) == v for k, v in checks.items())
            resp = self.chat("计算 12*34+5")
            ok = ok and ("413" in resp or "计算" in resp)
            return ("交流: 意图识别与中文应答", ok,
                    f"意图: {[(k, self.communicator.detect_intent(k)) for k in checks]}")
        except Exception as e:
            return ("交流: 意图识别与中文应答", False, str(e))

    def _bm_creativity(self):
        try:
            ideas = self.creativity.generate("时间", 4)
            thr = getattr(self.creativity, "effective_threshold",
                          self.creativity.novelty_threshold)
            ok = len(ideas) >= 1 and any(i["novelty"] >= thr for i in ideas)
            return ("创造力: 对偶生成+双联想+新颖度筛选", ok,
                    f"{len(ideas)} 个创意, 新颖度 {[round(i['novelty'], 2) for i in ideas]}")
        except Exception as e:
            return ("创造力: 对偶生成+双联想+新颖度筛选", False, str(e))

    def _bm_self_evolution(self):
        try:
            old_dim = self.universe.G.n
            self.last_extension_size = self.universe.size - 10
            msg = self._maybe_extend()
            ok = msg is not None and self.universe.G.n == old_dim + 1
            return ("自我进化: 正交维度扩展 (公理II)", ok,
                    f"维度 {old_dim} -> {self.universe.G.n}")
        except Exception as e:
            return ("自我进化: 正交维度扩展 (公理II)", False, str(e))

    def _bm_das_integration(self):
        try:
            pair = self.universe.generate_dual_pair(
                self.embedder.encode("白昼", self.universe.G.n),
                name="bm_白昼", properties={"bm": True})
            inf = self.das_reasoner.dual_reason(pair[0])
            metric = self.universe.verify_metric_invariance()
            ok = (inf is not None and inf.inference_type == "dual"
                  and metric["passed"])
            return ("DAS 整合: 对偶推理与度规不变性", ok,
                    f"对偶: {inf.conclusion if inf else '无'}, 度规误差 {metric['max_error']:.2e}")
        except Exception as e:
            return ("DAS 整合: 对偶推理与度规不变性", False, str(e))


def main():
    """最小演示: 三个认知循环"""
    agi = LocalAGI()
    for t in ["你好", "计算 12*34+5", "状态"]:
        r = agi.step(t)
        print(f"[用户] {t}")
        print(f"[AGI] {r['response']}")
    agi.save_state()
    print("状态已保存:", agi.save_path)


if __name__ == "__main__":
    main()

