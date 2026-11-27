"""
DAS-AGI 全自主进化引擎 — 24小时联网学习系统

核心能力：
  1. 🌐 联网知识获取 (Wikipedia API, 免费免密钥)
  2. 🧠 DAS 公理学习 (对偶→扩展→不变量→扭结)
  3. 🔄 持续进化循环 (自主学习-巩固-遗忘-推理)
  4. 💾 状态持久化 (可中断恢复)
  5. ⏱️ 人类基准速度节流
  6. 📊 完整日志与诊断

运行: python3 run_24h.py [--hours 24] [--resume]
"""

import numpy as np
import time
import json
import os
import sys
import urllib.request
import urllib.parse
import urllib.error
import random
import hashlib
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any
from abc import ABC, abstractmethod

# DAS-AGI 核心
from das_agi.core import ConstructiveUniverse, Concept, DirectionalGroup
from das_agi.memory import SelfKnottingMemory
from das_agi.reasoning import DASReasoner
from das_agi.agi import DASAGI, LearningObservation


# ══════════════════════════════════════════════════════════════════════════════
# 知识源基类
# ══════════════════════════════════════════════════════════════════════════════

class KnowledgeSource(ABC):
    """知识源抽象基类"""

    @abstractmethod
    def fetch(self, topic: str, count: int = 3) -> List[Dict]:
        """获取关于某主题的知识条目"""
        pass

    @abstractmethod
    def ping(self) -> bool:
        """检查知识源是否可用"""
        pass


# ══════════════════════════════════════════════════════════════════════════════
# Wikipedia 联网知识源
# ══════════════════════════════════════════════════════════════════════════════

class WikipediaSource(KnowledgeSource):
    """
    Wikipedia 免费 API 知识源

    无需任何 API 密钥，使用 MediaWiki API。
    包含人类速度节流 (请求间隔 5-15 秒)。
    """

    BASE_URL = "https://en.wikipedia.org/w/api.php"
    USER_AGENT = "DAS-AGI/1.0 (Autonomous Learning System; Academic Research)"

    def __init__(self, min_delay_s: float = 3.0, max_delay_s: float = 8.0):
        self.min_delay = min_delay_s
        self.max_delay = max_delay_s
        self.last_request = 0.0
        self.request_count = 0
        self.cache: Dict[str, List[Dict]] = {}

    def _throttle(self):
        """人类速度节流"""
        elapsed = time.time() - self.last_request
        if elapsed < self.min_delay:
            sleep_time = self.min_delay - elapsed + random.uniform(0, self.max_delay - self.min_delay)
            time.sleep(sleep_time)

    def ping(self) -> bool:
        try:
            self._throttle()
            params = {
                'action': 'query',
                'format': 'json',
                'list': 'search',
                'srsearch': 'test',
                'srlimit': 1,
            }
            url = self.BASE_URL + '?' + urllib.parse.urlencode(params)
            req = urllib.request.Request(url, headers={'User-Agent': self.USER_AGENT})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode())
                self.last_request = time.time()
                return 'query' in data
        except Exception:
            return False

    def fetch(self, topic: str, count: int = 3) -> List[Dict]:
        """
        从 Wikipedia 搜索并获取知识

        流程：
          1. 搜索相关页面
          2. 获取页面摘要
          3. 返回结构化知识条目
        """
        if topic in self.cache:
            return self.cache[topic][:count]

        results = []

        try:
            # 步骤 1: 搜索
            self._throttle()
            search_params = {
                'action': 'query',
                'format': 'json',
                'list': 'search',
                'srsearch': topic,
                'srlimit': min(count + 2, 10),
            }
            url = self.BASE_URL + '?' + urllib.parse.urlencode(search_params)
            req = urllib.request.Request(url, headers={'User-Agent': self.USER_AGENT})
            with urllib.request.urlopen(req, timeout=15) as resp:
                search_data = json.loads(resp.read().decode())
            self.last_request = time.time()
            self.request_count += 1

            pages = search_data.get('query', {}).get('search', [])

            # 步骤 2: 获取每页摘要
            for page in pages[:count]:
                try:
                    self._throttle()
                    page_id = page['pageid']
                    extract_params = {
                        'action': 'query',
                        'format': 'json',
                        'pageids': page_id,
                        'prop': 'extracts',
                        'exintro': 1,
                        'explaintext': 1,
                        'exlimit': 1,
                    }
                    url2 = self.BASE_URL + '?' + urllib.parse.urlencode(extract_params)
                    req2 = urllib.request.Request(url2, headers={'User-Agent': self.USER_AGENT})
                    with urllib.request.urlopen(req2, timeout=15) as resp2:
                        extract_data = json.loads(resp2.read().decode())
                    self.last_request = time.time()
                    self.request_count += 1

                    pages_info = extract_data.get('query', {}).get('pages', {})
                    for pid, info in pages_info.items():
                        extract = info.get('extract', '')
                        if extract:
                            # 截取前 500 字符作为摘要
                            summary = extract[:500]
                            results.append({
                                'title': page['title'],
                                'snippet': summary,
                                'url': f"https://en.wikipedia.org/?curid={page_id}",
                                'source': 'wikipedia',
                                'timestamp': datetime.now().isoformat(),
                            })

                    # 人类阅读速度延迟
                    time.sleep(random.uniform(0.3, 1.0))

                except Exception:
                    continue

        except urllib.error.URLError as e:
            print(f"  [Wiki] Network error: {e}")
        except Exception as e:
            print(f"  [Wiki] Error: {e}")

        self.cache[topic] = results
        return results[:count]


# ══════════════════════════════════════════════════════════════════════════════
# 内置知识库 (离线模式 / 补充)
# ══════════════════════════════════════════════════════════════════════════════

CURATED_KNOWLEDGE = {
    "mathematics": [
        "Group theory studies algebraic structures called groups, which consist of a set and an operation satisfying closure, associativity, identity, and invertibility",
        "Category theory provides a unified framework for mathematical structures using objects and morphisms between them",
        "Topology studies properties of spaces preserved under continuous deformations, such as connectedness and compactness",
        "Clifford algebras generalize complex numbers and quaternions, encoding geometric operations like rotations via the geometric product",
        "The Z2 group is the simplest non-trivial group with elements {0,1} under addition modulo 2, representing binary symmetry",
        "Noether's theorem states that every differentiable symmetry of a physical action corresponds to a conservation law",
        "Riemannian geometry generalizes Euclidean geometry to curved spaces using metric tensors and curvature invariants",
        "Knot theory classifies embeddings of circles in 3D space using invariants like the Alexander and Jones polynomials",
        "Lie groups are smooth manifolds that are also groups, forming the mathematical foundation of continuous symmetries in physics",
        "Homological algebra uses chain complexes to study topological and algebraic structures through homology and cohomology",
    ],
    "physics": [
        "Quantum mechanics describes nature at atomic scales using wave functions, operators, and the Schrödinger equation",
        "General relativity explains gravity as curvature of spacetime caused by mass-energy, governed by Einstein's field equations",
        "The Standard Model classifies all known elementary particles: quarks, leptons, gauge bosons, and the Higgs boson",
        "Gauge theory explains fundamental forces as connections on principal bundles, with U(1) for EM, SU(2) for weak, SU(3) for strong",
        "Quantum entanglement creates correlations between particles that cannot be explained by classical local hidden variables",
        "The Berry phase is a geometric phase acquired by a quantum system during adiabatic cyclic evolution, with topological significance",
        "Spin networks are graph-based representations of quantum states in loop quantum gravity, labeling edges with SU(2) representations",
        "Symmetry breaking occurs when a system transitions from a symmetric state to an asymmetric one, creating distinct phases",
        "The holographic principle suggests that all information in a volume of space can be represented on its boundary surface",
        "Quantum field theory combines quantum mechanics with special relativity, describing particles as excitations of underlying fields",
    ],
    "biology": [
        "DNA is a double-helix molecule encoding genetic information through sequences of four nucleotide bases: A, T, C, G",
        "Natural selection drives evolution by favoring organisms with traits better suited to their environment for survival and reproduction",
        "The cell is the fundamental unit of life, containing organelles like mitochondria (energy), ribosomes (protein synthesis), and nucleus (DNA storage)",
        "Neurons transmit information through electrochemical signals across synapses, forming the basis of neural computation and learning",
        "The immune system distinguishes self from non-self using T-cells and B-cells, producing antibodies against foreign pathogens",
        "Photosynthesis converts light energy to chemical energy in plants, using chlorophyll to split water and fix carbon dioxide",
        "Epigenetics studies heritable changes in gene expression that do not involve alterations to the underlying DNA sequence",
        "The human microbiome consists of trillions of microorganisms living in symbiosis with our bodies, affecting health and disease",
        "Protein folding determines the three-dimensional structure of proteins from amino acid sequences, crucial for biological function",
        "CRISPR-Cas9 is a gene-editing technology that allows precise modification of DNA sequences in living organisms",
    ],
    "computer_science": [
        "Turing machines provide a theoretical model of computation defining what problems are computable and with what complexity",
        "Neural networks are computational models inspired by biological brains, using layers of interconnected nodes to learn patterns",
        "The P vs NP problem asks whether every problem whose solution can be verified quickly can also be solved quickly",
        "Blockchain technology creates decentralized, immutable ledgers using cryptographic hashes and distributed consensus mechanisms",
        "Quantum computing uses qubits in superposition states, potentially solving certain problems exponentially faster than classical computers",
        "Reinforcement learning trains agents to make sequential decisions by maximizing cumulative rewards through trial and error",
        "Graph theory models pairwise relationships between objects, with applications from social networks to circuit design",
        "Information theory quantifies information using entropy, with Shannon's theorems establishing fundamental limits on compression and transmission",
        "Compiler design translates high-level programming languages into machine code through lexical analysis, parsing, and code generation",
        "Cryptography secures communication through mathematical techniques like public-key encryption, digital signatures, and hash functions",
    ],
    "philosophy": [
        "Epistemology investigates the nature, sources, and limits of knowledge, asking what we can know and how we can know it",
        "Ontology studies the nature of being, existence, and reality, categorizing what types of entities fundamentally exist",
        "The mind-body problem addresses the relationship between consciousness and the physical brain, with dualist and materialist views",
        "Philosophy of science examines the foundations, methods, and implications of science, including induction, falsification, and paradigm shifts",
        "Ethics explores concepts of right and wrong, with frameworks including deontology (duty), consequentialism (outcomes), and virtue ethics",
        "Phenomenology studies structures of consciousness and experience from the first-person perspective, as developed by Husserl and Merleau-Ponty",
        "Logic is the study of valid reasoning, with propositional and predicate logic forming the foundation of mathematical proof",
        "The Chinese Room argument challenges the claim that running a program can create understanding or consciousness",
        "Free will debates ask whether human decisions are determined by prior causes or involve genuine agent-level choice",
        "Eastern philosophy traditions like Taoism and Buddhism emphasize harmony, impermanence, and non-dual awareness",
    ],
    "artificial_intelligence": [
        "Large language models use transformer architectures with self-attention mechanisms to process and generate human language",
        "The alignment problem concerns ensuring that AI systems pursue goals that match human values and intentions",
        "Few-shot learning enables models to adapt to new tasks from just a handful of examples, mimicking human rapid learning",
        "Embodied AI integrates perception, action, and reasoning in physical or simulated environments for grounded intelligence",
        "The frame problem in AI asks how to determine which aspects of knowledge are relevant to a given situation without exhaustive search",
        "Artificial general intelligence aims to create systems with human-level cognitive abilities across diverse domains",
        "Explainable AI develops techniques to make machine learning model decisions interpretable and transparent to humans",
        "Multi-agent systems study how multiple AI entities interact, cooperate, and compete in shared environments",
        "Transfer learning leverages knowledge from one task to improve performance on related tasks, reducing data requirements",
        "Neuro-symbolic AI combines neural networks with symbolic reasoning to achieve both pattern recognition and logical inference",
    ],
    "neuroscience": [
        "Synaptic plasticity is the ability of synapses to strengthen or weaken over time, forming the cellular basis of learning and memory",
        "The default mode network is active during rest and self-referential thought, deactivating during focused external tasks",
        "Dopamine neurons encode reward prediction errors, driving reinforcement learning in both biological and artificial systems",
        "The hippocampus is crucial for forming new episodic memories and spatial navigation, using place cells and grid cells",
        "Cortical columns are repeating functional units in the cerebral cortex, processing information in hierarchical layers",
        "Sleep consolidates memories through hippocampal-neocortical dialogue, with slow-wave sleep and REM playing complementary roles",
        "Predictive coding theory proposes that the brain constantly generates and updates predictions about sensory input",
        "Mirror neurons fire both when performing an action and when observing others perform it, potentially underlying empathy and imitation",
        "The global workspace theory suggests consciousness arises from information being globally broadcast across specialized brain modules",
        "Neuroplasticity continues throughout life, allowing the brain to reorganize itself in response to experience, learning, and injury",
    ],
    "astronomy": [
        "Stars form from collapsing clouds of gas and dust, with nuclear fusion in their cores converting hydrogen to helium and releasing energy",
        "Black holes are regions of spacetime where gravity is so strong that nothing, not even light, can escape the event horizon",
        "The cosmic microwave background is remnant radiation from the early universe, providing evidence for the Big Bang theory",
        "Dark matter is invisible mass that interacts gravitationally but not electromagnetically, comprising about 85% of matter in the universe",
        "Dark energy is a mysterious force causing the accelerated expansion of the universe, constituting about 68% of total energy density",
        "Exoplanets are planets orbiting stars other than our Sun, with thousands discovered through transit and radial velocity methods",
        "Galaxies are vast collections of stars, gas, and dark matter, organized into spiral, elliptical, and irregular morphologies",
        "The Hertzsprung-Russell diagram plots stellar luminosity against temperature, revealing evolutionary paths of stars",
        "Neutron stars are incredibly dense remnants of supernova explosions, with a teaspoon of their material weighing billions of tons",
        "Gravitational waves are ripples in spacetime caused by accelerating masses, first directly detected by LIGO in 2015",
    ],
    "chemistry": [
        "The periodic table organizes elements by atomic number, revealing periodic trends in chemical properties and electron configurations",
        "Chemical bonds include ionic (electron transfer), covalent (electron sharing), and metallic (electron sea) types with distinct properties",
        "Catalysts accelerate chemical reactions without being consumed, lowering activation energy through alternative reaction pathways",
        "Thermodynamics governs energy transformations, with entropy always increasing in isolated systems per the second law",
        "Organic chemistry studies carbon-containing compounds, with functional groups determining reactivity and molecular properties",
        "Electrochemistry explores the relationship between electrical and chemical energy, underlying batteries, fuel cells, and corrosion",
        "Polymerization creates long-chain molecules from monomer units, producing materials from plastics to DNA and proteins",
        "Quantum chemistry applies quantum mechanics to molecular systems, calculating electronic structure and predicting reaction outcomes",
        "Acid-base reactions involve proton transfer, with pH measuring hydrogen ion concentration on a logarithmic scale",
        "Spectroscopy identifies substances by analyzing their interaction with electromagnetic radiation across the spectrum",
    ],
}

class CuratedKnowledgeSource(KnowledgeSource):
    """内置知识源 (离线模式 / Wikipedia 补充)"""

    def __init__(self):
        self.categories = list(CURATED_KNOWLEDGE.keys())
        self.used_items: Dict[str, set] = {cat: set() for cat in self.categories}

    def ping(self) -> bool:
        return True

    def fetch(self, topic: str, count: int = 3) -> List[Dict]:
        """根据主题获取相关内置知识"""
        results = []

        # 尝试精确匹配类别
        if topic in CURATED_KNOWLEDGE:
            items = CURATED_KNOWLEDGE[topic]
            available = [i for i, item in enumerate(items)
                        if i not in self.used_items.get(topic, set())]
            if not available:
                self.used_items[topic] = set()
                available = list(range(len(items)))

            selected = random.sample(available, min(count, len(available)))
            for idx in selected:
                self.used_items[topic].add(idx)
                results.append({
                    'title': f"{topic.title()} Knowledge #{idx+1}",
                    'snippet': items[idx],
                    'source': 'curated',
                    'topic': topic,
                })
        else:
            # 模糊匹配: 从所有类别随机选取
            all_items = []
            for cat, items in CURATED_KNOWLEDGE.items():
                for i, item in enumerate(items):
                    if topic.lower() in item.lower() or topic.lower() in cat.lower():
                        all_items.append((cat, i, item))

            if not all_items:
                # 无匹配时随机选取作为探索
                cat = random.choice(self.categories)
                items = CURATED_KNOWLEDGE[cat]
                idx = random.randint(0, len(items) - 1)
                all_items.append((cat, idx, items[idx]))

            selected = random.sample(all_items, min(count, len(all_items)))
            for cat, idx, item in selected:
                results.append({
                    'title': f"{cat.title()}: {item[:50]}...",
                    'snippet': item,
                    'source': 'curated',
                    'topic': cat,
                })

        return results[:count]


# ══════════════════════════════════════════════════════════════════════════════
# 课程调度器 — 决定学什么、何时学
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class CurriculumItem:
    topic: str
    category: str
    difficulty: float  # 0-1
    last_studied: Optional[datetime] = None
    study_count: int = 0
    mastery: float = 0.0  # 掌握的估计程度

class CurriculumScheduler:
    """
    课程调度器：管理学习计划和节奏

    模拟人类的学习策略：
      - 间隔重复 (spaced repetition)
      - 从简到难 (curriculum learning)
      - 跨域交叉 (interleaving)
    """

    CATEGORIES = [
        "mathematics", "physics", "biology", "computer_science",
        "philosophy", "artificial_intelligence", "neuroscience",
        "astronomy", "chemistry",
    ]

    # 每类下的子主题
    SUBTOPICS = {
        "mathematics": ["group theory", "topology", "algebra", "geometry", "number theory",
                        "category theory", "knot theory", "Lie groups", "homology"],
        "physics": ["quantum mechanics", "relativity", "particle physics", "thermodynamics",
                    "electromagnetism", "optics", "nuclear physics", "fluid dynamics"],
        "biology": ["genetics", "evolution", "cell biology", "neuroscience basics",
                    "ecology", "microbiology", "botany", "zoology"],
        "computer_science": ["algorithms", "machine learning", "programming languages",
                            "databases", "networks", "security", "compilers", "AI"],
        "philosophy": ["epistemology", "ethics", "metaphysics", "logic",
                       "philosophy of mind", "philosophy of science", "aesthetics"],
        "artificial_intelligence": ["deep learning", "reinforcement learning", "NLP",
                                     "computer vision", "robotics", "AGI theory",
                                     "knowledge representation", "planning"],
        "neuroscience": ["synaptic plasticity", "memory systems", "neural coding",
                         "brain networks", "cognitive neuroscience", "computational neuroscience"],
        "astronomy": ["stellar evolution", "cosmology", "exoplanets", "galaxies",
                      "black holes", "dark matter", "solar system"],
        "chemistry": ["organic chemistry", "inorganic chemistry", "physical chemistry",
                      "biochemistry", "analytical chemistry", "materials science"],
    }

    def __init__(self):
        self.items: Dict[str, CurriculumItem] = {}
        self._build_curriculum()

    def _build_curriculum(self):
        for cat in self.CATEGORIES:
            subtopics = self.SUBTOPICS.get(cat, [cat])
            for i, st in enumerate(subtopics):
                key = f"{cat}:{st}"
                difficulty = 0.2 + 0.8 * (i / max(len(subtopics), 1))
                self.items[key] = CurriculumItem(
                    topic=st, category=cat, difficulty=difficulty
                )

    def next_topic(self) -> Tuple[str, str, float]:
        """
        选择下一个学习主题

        策略：
          1. 优先选择掌握度低的主题
          2. 跨域交替 (不同类别之间切换)
          3. 间隔重复 (长时间未学的高优先级)
        """
        now = datetime.now()
        candidates = []

        for key, item in self.items.items():
            # 计算优先级分数
            hours_since_study = 1000  # 默认高优先级
            if item.last_studied:
                delta = now - item.last_studied
                hours_since_study = delta.total_seconds() / 3600

            # 间隔重复: 学习过且未超过间隔的不优先
            if item.study_count > 0 and hours_since_study < 0.5:
                continue

            # 综合分数: 低掌握度 + 适中间隔 + 难度适中
            mastery_penalty = 1.0 - item.mastery
            interval_bonus = min(hours_since_study / 24, 3.0)
            difficulty_match = 1.0 - abs(item.difficulty - 0.5)

            score = (mastery_penalty * 0.5 + interval_bonus * 0.3 + difficulty_match * 0.2)

            candidates.append((key, item, score))

        if not candidates:
            # 所有主题都刚学过，选最久远的
            candidates = []
            for key, item in self.items.items():
                hours = 0
                if item.last_studied:
                    hours = (now - item.last_studied).total_seconds() / 3600
                candidates.append((key, item, hours))

        candidates.sort(key=lambda x: x[2], reverse=True)

        # 从 top 5 随机选 (增加多样性)
        top = candidates[:min(5, len(candidates))]
        key, item, _ = random.choice(top)

        # 更新状态
        item.last_studied = now
        item.study_count += 1
        item.mastery = min(1.0, item.mastery + 0.05)

        return item.topic, item.category, item.difficulty

    def update_mastery(self, topic: str, category: str, amount: float):
        """更新某个主题的掌握度"""
        key = f"{category}:{topic}"
        if key in self.items:
            self.items[key].mastery = min(1.0, max(0.0,
                self.items[key].mastery + amount))

    def stats(self) -> Dict:
        items_list = list(self.items.values())
        if not items_list:
            return {}
        return {
            "total_topics": len(items_list),
            "avg_mastery": np.mean([i.mastery for i in items_list]),
            "studied_topics": sum(1 for i in items_list if i.study_count > 0),
            "categories_covered": len(set(i.category for i in items_list if i.study_count > 0)),
        }


# ══════════════════════════════════════════════════════════════════════════════
# 状态管理器 — 持久化与恢复
# ══════════════════════════════════════════════════════════════════════════════

class StateManager:
    """管理 DAS-AGI 状态的保存和恢复"""

    def __init__(self, save_dir: str = "./das_agi_state"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def save(self, agi: DASAGI, curriculum: CurriculumScheduler,
             metadata: Dict) -> str:
        """保存完整系统状态"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(self.save_dir, f"state_{timestamp}.json")

        state = {
            "timestamp": timestamp,
            "version": "1.0",
            "agi_export": agi.export_state(),
            "curriculum": {
                key: {
                    "topic": item.topic,
                    "category": item.category,
                    "difficulty": item.difficulty,
                    "last_studied": item.last_studied.isoformat() if item.last_studied else None,
                    "study_count": item.study_count,
                    "mastery": item.mastery,
                }
                for key, item in curriculum.items.items()
            },
            "metadata": metadata,
        }

        with open(save_path, 'w') as f:
            json.dump(state, f, indent=2)

        # 同时保存最新状态
        latest_path = os.path.join(self.save_dir, "state_latest.json")
        with open(latest_path, 'w') as f:
            json.dump(state, f, indent=2)

        return save_path

    def load_latest(self) -> Optional[Dict]:
        """加载最新状态"""
        latest_path = os.path.join(self.save_dir, "state_latest.json")
        if os.path.exists(latest_path):
            with open(latest_path, 'r') as f:
                return json.load(f)
        return None

    def list_saves(self) -> List[str]:
        return sorted([
            f for f in os.listdir(self.save_dir)
            if f.startswith("state_") and f.endswith(".json")
        ])


# ══════════════════════════════════════════════════════════════════════════════
# 全自主进化学习器
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class SessionLog:
    """单次学习会话日志"""
    timestamp: str
    topic: str
    category: str
    knowledge_items: int
    concepts_added: int
    knots_detected: int
    inferences: int
    source: str  # "wikipedia", "curated"
    duration_s: float


class AutonomousLearner:
    """
    DAS-AGI 全自主进化学习器

    核心循环 (每次迭代):
      1. 选择学习主题 (Curriculum Scheduler)
      2. 从知识源获取知识 (Wikipedia + Curated)
      3. 喂入 DAS-AGI 系统学习
      4. 运行进化循环 (扭结检测-巩固-遗忘-推理)
      5. 人类速度节流延迟
      6. 定期保存状态

    24小时运行参数:
      - 学习会话间隔: 3-8 分钟 (人类阅读速度)
      - 进化循环: 每次学习后执行
      - 状态保存: 每 30 分钟
      - 休息期: 模拟 "睡眠" — 低活动期
      - 日志轮转: 每 6 小时
    """

    def __init__(self,
                 save_dir: str = "./das_agi_state",
                 log_dir: str = "./das_agi_logs",
                 initial_dim: int = 4,
                 enable_wikipedia: bool = True):
        """
        初始化自主学习者

        Args:
            save_dir: 状态保存目录
            log_dir: 日志保存目录
            initial_dim: DAS-AGI 初始维度
            enable_wikipedia: 是否启用 Wikipedia 联网搜索
        """
        # 目录
        self.save_dir = save_dir
        self.log_dir = log_dir
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        # 核心组件
        self.agi = DASAGI(name="AutonomousAGI",
                          initial_dimension=initial_dim,
                          enable_clifford=True)
        self.curriculum = CurriculumScheduler()
        self.state_manager = StateManager(save_dir)

        # 知识源
        self.wiki_source = WikipediaSource(min_delay_s=2.0, max_delay_s=6.0)
        self.curated_source = CuratedKnowledgeSource()
        self.enable_wikipedia = enable_wikipedia

        # 运行时状态
        self.start_time: Optional[datetime] = None
        self.session_logs: List[SessionLog] = []
        self.total_knowledge_items = 0
        self.total_sessions = 0
        self.last_save_time: Optional[datetime] = None
        self.is_running = False

        # 配置
        self.SESSION_INTERVAL_MIN_S = 120   # 最少间隔 2 分钟
        self.SESSION_INTERVAL_MAX_S = 300   # 最多间隔 5 分钟
        self.SAVE_INTERVAL_S = 1800         # 30 分钟保存
        self.EVOLUTION_CYCLES_PER_SESSION = 2
        self.SLEEP_HOURS_START = 2          # 凌晨 2 点开始休息
        self.SLEEP_HOURS_END = 5            # 凌晨 5 点结束休息
        self.SLEEP_INTERVAL_S = 600         # 休息期检查间隔 10 分钟

        # 检查 Wikipedia 可用性
        if self.enable_wikipedia:
            print("[Init] Checking Wikipedia connectivity...")
            wiki_ok = self.wiki_source.ping()
            if wiki_ok:
                print("[Init] Wikipedia API: ✓ Connected")
            else:
                print("[Init] Wikipedia API: ✗ Unavailable, using curated knowledge only")
                self.enable_wikipedia = False

    # ── 主循环 ──────────────────────────────────────────────────────────

    def run(self, duration_hours: float = 24.0,
            resume: bool = False,
            verbose: bool = True) -> Dict:
        """
        运行全自主进化学习

        Args:
            duration_hours: 运行时长 (小时)
            resume: 是否从上次状态恢复
            verbose: 详细输出

        Returns:
            最终报告 dict
        """
        self.is_running = True
        self.start_time = datetime.now()
        end_time = self.start_time + timedelta(hours=duration_hours)

        # 尝试恢复
        if resume:
            self._restore_state()

        print(f"\n{'='*70}")
        print(f"  🧬 DAS-AGI Autonomous Evolution Engine")
        print(f"  Duration: {duration_hours}h | Start: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"  Wikipedia: {'enabled' if self.enable_wikipedia else 'disabled'}")
        print(f"  Curriculum: {len(self.curriculum.items)} topics across "
              f"{len(self.curriculum.CATEGORIES)} categories")
        print(f"  Save dir: {self.save_dir} | Log dir: {self.log_dir}")
        print(f"{'='*70}\n")

        cycle_num = 0
        last_status_time = time.time()

        try:
            while time.time() < end_time.timestamp() and self.is_running:
                cycle_num += 1

                # 检查是否在休息期
                now = datetime.now()
                if self.SLEEP_HOURS_START <= now.hour < self.SLEEP_HOURS_END:
                    if verbose:
                        print(f"  😴 Sleep period ({now.hour}:{now.minute:02d}) — "
                              f"reduced activity, next check in {self.SLEEP_INTERVAL_S}s")
                    time.sleep(self.SLEEP_INTERVAL_S)
                    continue

                # ── 步骤 1: 选择学习主题 ──
                topic, category, difficulty = self.curriculum.next_topic()

                # ── 步骤 2: 获取知识 ──
                knowledge_items = self._fetch_knowledge(topic, category, difficulty)

                if not knowledge_items:
                    if verbose:
                        print(f"  [{cycle_num}] No knowledge for '{topic}', skipping")
                    time.sleep(random.uniform(30, 60))
                    continue

                # ── 步骤 3: DAS-AGI 学习 ──
                session_start = time.time()
                concepts_before = self.agi.universe.size

                # 将知识条目合并为文本
                combined_text = " ".join(
                    item.get('snippet', item.get('title', ''))
                    for item in knowledge_items
                )

                # 学习
                obs = self.agi.learn_text(combined_text, topic=category,
                                          source="wikipedia" if self.enable_wikipedia else "curated")

                # ── 步骤 4: 进化循环 ──
                for _ in range(self.EVOLUTION_CYCLES_PER_SESSION):
                    self.agi.evolution_cycle(sleep_s=0.1)

                session_elapsed = time.time() - session_start

                # ── 步骤 5: 记录日志 ──
                log = SessionLog(
                    timestamp=datetime.now().isoformat(),
                    topic=topic,
                    category=category,
                    knowledge_items=len(knowledge_items),
                    concepts_added=obs.concepts_added,
                    knots_detected=obs.knots_detected,
                    inferences=obs.inferences_made,
                    source="wikipedia" if any(
                        k.get('source') == 'wikipedia' for k in knowledge_items
                    ) else "curated",
                    duration_s=session_elapsed,
                )
                self.session_logs.append(log)
                self.total_sessions += 1
                self.total_knowledge_items += len(knowledge_items)

                if verbose:
                    self._print_session_summary(cycle_num, log, difficulty)

                # ── 步骤 6: 人类速度节流 ──
                delay = random.uniform(self.SESSION_INTERVAL_MIN_S,
                                      self.SESSION_INTERVAL_MAX_S)
                # 难度越高，休息越久 (模拟人类)
                delay *= (0.8 + 0.4 * difficulty)

                if verbose and cycle_num % 5 == 0:
                    remaining = end_time - datetime.now()
                    hours_left = max(0, remaining.total_seconds() / 3600)
                    print(f"  ── Progress: {self.total_sessions} sessions, "
                          f"{self.total_knowledge_items} items, "
                          f"dim={self.agi.universe.G.n}, "
                          f"concepts={self.agi.universe.size}, "
                          f"knots={len(self.agi.memory.knots)}, "
                          f"{hours_left:.1f}h remaining ──")

                # ── 步骤 7: 定期保存状态 ──
                now_ts = time.time()
                if (self.last_save_time is None or
                    now_ts - self.last_save_time > self.SAVE_INTERVAL_S):
                    self._save_state()
                    self.last_save_time = now_ts

                # ── 人类速度延迟 ──
                if verbose and delay > 120:
                    print(f"  ⏳ Next session in {delay/60:.1f}min...")
                time.sleep(delay)

        except KeyboardInterrupt:
            print("\n  ⚠️  Interrupted by user. Saving state...")
            self._save_state()
        except Exception as e:
            print(f"\n  ❌ Error: {e}")
            import traceback
            traceback.print_exc()
            self._save_state()
        finally:
            self.is_running = False
            self._save_state()

        # 最终报告
        report = self._generate_report()
        self._save_report(report)

        return report

    # ── 知识获取 ────────────────────────────────────────────────────────

    def _fetch_knowledge(self, topic: str, category: str,
                         difficulty: float) -> List[Dict]:
        """从知识源获取学习材料"""
        count = max(2, min(5, int(3 + difficulty * 2)))  # 难度越高，一次学越多

        items = []

        # 优先 Wikipedia
        if self.enable_wikipedia:
            try:
                wiki_items = self.wiki_source.fetch(topic, count=count)
                items.extend(wiki_items)
            except Exception:
                pass

        # 补充内置知识
        if len(items) < 2:
            curated = self.curated_source.fetch(topic, count=count)
            items.extend(curated)

        # 额外补充相关类别
        if len(items) < 2:
            curated = self.curated_source.fetch(category, count=count)
            items.extend(curated)

        return items[:count]

    # ── 状态持久化 ─────────────────────────────────────────────────────

    def _save_state(self):
        """保存当前状态"""
        try:
            metadata = {
                "total_sessions": self.total_sessions,
                "total_knowledge_items": self.total_knowledge_items,
                "running_time_s": (datetime.now() - self.start_time).total_seconds()
                if self.start_time else 0,
                "wikipedia_available": self.enable_wikipedia,
            }
            path = self.state_manager.save(self.agi, self.curriculum, metadata)
            print(f"  💾 State saved: {os.path.basename(path)}")
        except Exception as e:
            print(f"  ⚠️  Save failed: {e}")

    def _restore_state(self):
        """恢复上次状态 (AGI 概念空间 + 课程进度 + 计数器)"""
        state = self.state_manager.load_latest()
        if not state:
            print("  📂 No previous state found, starting fresh")
            return

        print(f"  📂 Restored state from {state.get('timestamp', 'unknown')}")

        # 1. 恢复 DAS-AGI 概念空间 (维度 + 概念)
        agi_export = state.get('agi_export')
        if agi_export:
            self.agi.import_state(agi_export)

        # 2. 恢复课程进度
        curriculum = state.get('curriculum', {})
        for key, info in curriculum.items():
            if key in self.curriculum.items and isinstance(info, dict):
                item = self.curriculum.items[key]
                item.study_count = int(info.get('study_count', 0) or 0)
                item.mastery = float(info.get('mastery', 0.0) or 0.0)
                last = info.get('last_studied')
                item.last_studied = (datetime.fromisoformat(last)
                                     if last else None)

        # 3. 恢复计数器
        meta = state.get('metadata', {})
        self.total_sessions = int(meta.get('total_sessions', 0) or 0)
        self.total_knowledge_items = int(meta.get('total_knowledge_items', 0) or 0)

    def _generate_report(self) -> Dict:
        """生成最终报告"""
        now = datetime.now()
        elapsed = now - self.start_time if self.start_time else timedelta(0)

        # DAS-AGI 诊断
        diagnosis = self.agi.diagnose()
        memory_stats = self.agi.memory.stats()
        curriculum_stats = self.curriculum.stats()

        # 按类别统计学习
        cat_counts = {}
        for log in self.session_logs:
            cat_counts[log.category] = cat_counts.get(log.category, 0) + 1

        report = {
            "session_info": {
                "start_time": self.start_time.isoformat() if self.start_time else None,
                "end_time": now.isoformat(),
                "duration_hours": elapsed.total_seconds() / 3600,
                "total_sessions": self.total_sessions,
                "total_knowledge_items": self.total_knowledge_items,
            },
            "das_agi_state": {
                "dimension": self.agi.universe.G.n,
                "concepts": self.agi.universe.size,
                "total_knots": len(self.agi.memory.knots),
                "total_inferences": len(self.agi.reasoner.inference_log),
            },
            "memory": memory_stats,
            "curriculum": curriculum_stats,
            "learning_by_category": cat_counts,
            "wikipedia_used": self.enable_wikipedia,
        }

        return report

    def _save_report(self, report: Dict):
        """保存报告到文件"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = os.path.join(self.log_dir, f"report_{timestamp}.json")
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)

        # 可读报告
        readable_path = os.path.join(self.log_dir, f"report_{timestamp}.txt")
        with open(readable_path, 'w') as f:
            f.write(self._format_report(report))

        print(f"\n  📊 Reports saved: {report_path}")
        print(f"  📄 Readable: {readable_path}")

    def _format_report(self, report: Dict) -> str:
        """格式化可读报告"""
        lines = [
            "=" * 70,
            "  DAS-AGI Autonomous Evolution — Final Report",
            "=" * 70,
            "",
            "─ Session Info ─",
            f"  Duration:       {report['session_info']['duration_hours']:.1f} hours",
            f"  Sessions:       {report['session_info']['total_sessions']}",
            f"  Knowledge items: {report['session_info']['total_knowledge_items']}",
            f"  Wikipedia:      {report['wikipedia_used']}",
            "",
            "─ DAS-AGI State ─",
            f"  Dimension:      {report['das_agi_state']['dimension']}",
            f"  Concepts:       {report['das_agi_state']['concepts']}",
            f"  Memory Knots:   {report['das_agi_state']['total_knots']}",
            f"  Inferences:     {report['das_agi_state']['total_inferences']}",
            "",
            "─ Memory Health ─",
            f"  Avg Stability:  {report['memory'].get('avg_stability', 0):.3f}",
            f"  Avg Invariant:  {report['memory'].get('avg_invariant', 0):.3f}",
            f"  Consolidations: {report['memory'].get('consolidation_rounds', 0)}",
            "",
            "─ Curriculum ─",
            f"  Topics available: {report['curriculum'].get('total_topics', 0)}",
            f"  Topics studied:   {report['curriculum'].get('studied_topics', 0)}",
            f"  Avg mastery:      {report['curriculum'].get('avg_mastery', 0):.2%}",
            "",
            "─ Learning by Category ─",
        ]
        for cat, count in sorted(report.get('learning_by_category', {}).items(),
                                  key=lambda x: x[1], reverse=True):
            lines.append(f"  {cat:25s}: {count}")

        lines.extend([
            "",
            "=" * 70,
            "  End of Report",
            "=" * 70,
        ])

        return "\n".join(lines)

    # ── 输出 ────────────────────────────────────────────────────────────

    def _print_session_summary(self, cycle: int, log: SessionLog, difficulty: float):
        """打印会话摘要"""
        source_icon = "🌐" if log.source == "wikipedia" else "📚"
        diff_bar = "█" * int(difficulty * 10) + "░" * (10 - int(difficulty * 10))
        print(f"  [{cycle:04d}] {source_icon} {log.topic[:30]:30s} "
              f"| +{log.concepts_added:3d} concepts "
              f"| {log.knots_detected:4d} knots "
              f"| {log.inferences} infs "
              f"| {log.duration_s:.1f}s "
              f"| [{diff_bar}]")

    def stop(self):
        """停止学习"""
        self.is_running = False
        self._save_state()
        print("  🛑 Autonomous learner stopped.")


# ══════════════════════════════════════════════════════════════════════════════
# 独立运行入口
# ══════════════════════════════════════════════════════════════════════════════

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="DAS-AGI 24h Autonomous Evolution Engine"
    )
    parser.add_argument('--hours', type=float, default=1.0,
                       help='运行时长 (小时), 默认 1 小时 (测试), 24 小时用 --hours 24')
    parser.add_argument('--resume', action='store_true',
                       help='从上次状态恢复')
    parser.add_argument('--no-wiki', action='store_true',
                       help='禁用 Wikipedia，仅用内置知识')
    parser.add_argument('--save-dir', default='./das_agi_state',
                       help='状态保存目录')
    parser.add_argument('--log-dir', default='./das_agi_logs',
                       help='日志保存目录')
    parser.add_argument('--dim', type=int, default=4,
                       help='初始概念空间维度')

    args = parser.parse_args()

    learner = AutonomousLearner(
        save_dir=args.save_dir,
        log_dir=args.log_dir,
        initial_dim=args.dim,
        enable_wikipedia=not args.no_wiki,
    )

    try:
        report = learner.run(
            duration_hours=args.hours,
            resume=args.resume,
            verbose=True,
        )

        print(f"\n{'='*70}")
        print(f"  ✅ DAS-AGI Autonomous Run Complete!")
        print(f"  Sessions: {report['session_info']['total_sessions']}")
        print(f"  Knowledge: {report['session_info']['total_knowledge_items']} items")
        print(f"  Concepts:  {report['das_agi_state']['concepts']}")
        print(f"  Knots:     {report['das_agi_state']['total_knots']}")
        print(f"  Inferences:{report['das_agi_state']['total_inferences']}")
        print(f"{'='*70}")

    except KeyboardInterrupt:
        print("\n  Interrupted. State saved.")


if __name__ == "__main__":
    main()
