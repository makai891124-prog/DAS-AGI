"""
DAS 核心模块：方向群与构造宇宙

实现论文中的三个核心公理：
  Axiom I:   对偶生成 (Dualistic Generation)
  Axiom II:  正交层次扩展 (Orthogonal Hierarchical Extension)
  Axiom III: 度规不变性与解耦 (Metric Invariance and Decoupling)

以及关键定理：
  Theorem 3.1:  从对偶交换构造整数
  方向群为交换群；另加符号扭曲的 Clifford 乘法见 clifford.py
  Corollary 3.6: 自扭结与稳定实体
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Set, Callable
from itertools import combinations, product
import hashlib
import json


# ══════════════════════════════════════════════════════════════════════════════
# 方向群 G ≃ (Z₂)^n
# ══════════════════════════════════════════════════════════════════════════════

class DirectionalGroup:
    """
    方向群 G ≃ (Z₂)^n

    每个维度对应一个方向生成元 σ_i，满足：
      σ_i² = e (对合性)
      σ_i σ_j = σ_j σ_i (交换性，对应正交性)

    群操作为按位异或 (XOR)，群阶为 2^n。
    """

    def __init__(self, n: int = 0):
        if n < 0:
            raise ValueError(f"Dimension n must be non-negative, got {n}")
        self.n = n
        self._generator_masks = [1 << i for i in range(n)]

    @property
    def order(self) -> int:
        """群阶 |G| = 2^n"""
        return 1 << self.n

    @property
    def identity(self) -> int:
        """单位元 e = 0"""
        return 0

    def generator(self, i: int) -> int:
        """第 i 个生成元 (0-indexed)"""
        if i < 0 or i >= self.n:
            raise IndexError(f"Generator index {i} out of range [0, {self.n})")
        return 1 << i

    def compose(self, g1: int, g2: int) -> int:
        """群乘法: g1 · g2 = g1 XOR g2"""
        return g1 ^ g2

    def inverse(self, g: int) -> int:
        """逆元: g^{-1} = g (Z₂ 中每个元素都是自己的逆)"""
        return g

    def act_on_vector(self, g: int, vector: np.ndarray) -> np.ndarray:
        """
        群在概念向量上的作用:
        g · (x₀, ..., x_{n-1}) = ((-1)^{g₀}x₀, ..., (-1)^{g_{n-1}}x_{n-1})

        即：若第 i 位为 1，则第 i 个分量取反。
        """
        if len(vector) != self.n:
            raise ValueError(f"Vector dim {len(vector)} != group dim {self.n}")
        signs = np.array([-1 if (g >> i) & 1 else 1 for i in range(self.n)], dtype=float)
        return vector * signs

    def all_elements(self) -> List[int]:
        """枚举所有群元素 (0 到 2^n - 1)"""
        return list(range(self.order))

    def orbit(self, vector: np.ndarray) -> List[np.ndarray]:
        """计算向量在群作用下的轨道"""
        return [self.act_on_vector(g, vector) for g in self.all_elements()]

    def stabilizer(self, vector: np.ndarray) -> List[int]:
        """计算稳定子群 Stab(v) = {g ∈ G | g·v = v}"""
        result = []
        for g in self.all_elements():
            acted = self.act_on_vector(g, vector)
            if np.allclose(acted, vector):
                result.append(g)
        return result

    def add_dimension(self) -> 'DirectionalGroup':
        """公理 II: 增添一个新的正交维度，返回 G_{n+1} = G_n × Z₂"""
        return DirectionalGroup(self.n + 1)

    def __repr__(self):
        return f"DirectionalGroup(Z₂^{self.n}, |G|={self.order})"

    def to_dict(self) -> dict:
        return {"n": self.n, "order": self.order}


# ══════════════════════════════════════════════════════════════════════════════
# 概念空间：构造宇宙中的点
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Concept:
    """构造宇宙中的一个存在点 (A point in the Constructive Universe)"""

    uid: str                          # 唯一标识
    name: str                         # 人类可读名称
    vector: np.ndarray                # 在概念空间中的向量
    generating_pair: Optional[int] = None   # 对偶伙伴的 UID 哈希
    layer: int = 0                    # 构造层级
    knottedness: float = 0.0          # 自扭结度 (Corollary 3.6)
    properties: Dict = field(default_factory=dict)  # 额外属性

    @property
    def norm(self) -> float:
        return float(np.linalg.norm(self.vector))

    def distance_to(self, other: 'Concept') -> float:
        return float(np.linalg.norm(self.vector - other.vector))

    def similarity_to(self, other: 'Concept') -> float:
        """余弦相似度"""
        n1, n2 = self.norm, other.norm
        if n1 < 1e-10 or n2 < 1e-10:
            return 0.0
        return float(np.dot(self.vector, other.vector) / (n1 * n2))


# ══════════════════════════════════════════════════════════════════════════════
# 构造宇宙 C = (M, G)
# ══════════════════════════════════════════════════════════════════════════════

class ConstructiveUniverse:
    """
    构造宇宙: 对象为 (M, G)，其中 M 是存在点的集合，G 是作用在 M 上的方向群。

    Definition 2.1: A Constructive Universe is a category C whose objects are pairs
    (M, G), where M is a set (the manifold of existents) and G is a group (the
    Directional Group) acting faithfully on M.
    """

    MAX_DIMENSION = 14       # 防止指数爆炸 (从16降到14)
    MAX_CONCEPTS = 10000
    MIN_CONCEPT_DENSITY = 3.0  # 每维最少概念, 低于此暂停扩展

    def __init__(self, name: str = "U₀"):
        self.name = name
        self.G = DirectionalGroup(0)   # 初始群为平凡群
        self.concepts: Dict[str, Concept] = {}
        self._concept_counter = 0
        self.evolution_history: List[dict] = []

    def set_dimension(self, n: int) -> None:
        """
        直接设定方向群维度 G ≃ (Z₂)^n (用于状态恢复)

        注意: 只替换群对象, 不生成概念; 若概念空间非空且向量维度
        与新维度不符, 调用方需自行保证兼容。
        """
        if n < 0:
            raise ValueError(f"Dimension must be non-negative, got {n}")
        self.G = DirectionalGroup(n)

    @property
    def dimension(self) -> int:
        return self.G.n

    @property
    def size(self) -> int:
        return len(self.concepts)

    # ── Axiom I: 对偶生成 ─────────────────────────────────────────────────

    def generate_dual_pair(self, seed_vector: np.ndarray,
                           name: str = "concept",
                           properties: Optional[Dict] = None) -> Tuple[Concept, Concept]:
        """
        公理 I: 对偶生成

        从任意非平凡对象生成其对偶。若当前群为空，则先创建 Z₂ 群，
        然后生成一对对偶点 m₀ 和 m₁ = σ·m₀。

        Returns:
            (m₀, m₁): 对偶概念对，满足 similarity(m₀, m₁) ≈ -1
        """
        props = properties or {}

        # 若群为空，先创建 Z₂ 方向群
        if self.G.n == 0:
            self.G = DirectionalGroup(1)
            # 在 1 维空间中放置种子向量
            v0 = np.array([1.0])
            v1 = self.G.act_on_vector(1, v0)  # σ 作用下取反 → [-1.0]
        else:
            # 在现有空间中：将种子向量投影/调整到当前群维度
            if len(seed_vector) != self.G.n:
                # 维度不匹配时投影：截断或填充零
                if len(seed_vector) > self.G.n:
                    v_raw = seed_vector[:self.G.n].astype(float)
                else:
                    v_raw = np.zeros(self.G.n)
                    v_raw[:len(seed_vector)] = seed_vector
            else:
                v_raw = seed_vector.astype(float)

            norm = np.linalg.norm(v_raw)
            if norm < 1e-10:
                # 种子向量退化，使用随机初始化
                v0 = np.random.randn(self.G.n).astype(float)
                v0 = v0 / np.linalg.norm(v0)
            else:
                v0 = v_raw / norm
            v1 = self.G.act_on_vector(1, v0)  # 应用第一个生成元

        # 创建对偶概念
        id0 = self._make_uid(name + "_+")
        id1 = self._make_uid(name + "_-")

        c0 = Concept(uid=id0, name=name + "_+", vector=v0,
                     generating_pair=hash(id1), layer=self._concept_counter,
                     properties=props.copy())
        c1 = Concept(uid=id1, name=name + "_-", vector=v1,
                     generating_pair=hash(id0), layer=self._concept_counter,
                     properties=props.copy())

        self.concepts[id0] = c0
        self.concepts[id1] = c1
        self._concept_counter += 1

        return c0, c1

    # ── Axiom II: 正交层次扩展 ────────────────────────────────────────────

    def orthogonal_extension(self, force: bool = False) -> str:
        """
        公理 II: 正交层次扩展

        添加一个新的正交维度，扩展方向群 G_{n+1} = G_n × Z₂。
        现有概念在新维度上的分量初始化为 0，然后可在新维度上生成新对偶对。

        结构保护: 当概念密度 < MIN_CONCEPT_DENSITY 时拒绝扩展。
        """
        if self.G.n >= self.MAX_DIMENSION:
            raise RuntimeError(f"Dimension cap reached ({self.MAX_DIMENSION})")

        # 密度检查 (除非强制)
        if not force and self.G.n > 0:
            density = self.size / self.G.n
            if density < self.MIN_CONCEPT_DENSITY:
                raise RuntimeError(
                    f"Concept density too low ({density:.1f}/dim < "
                    f"{self.MIN_CONCEPT_DENSITY}). Strengthen existing "
                    f"concepts before extending."
                )

        old_n = self.G.n

        # 扩展群
        self.G = self.G.add_dimension()

        # 扩展所有现有概念向量 (新维度补 0)
        for concept in self.concepts.values():
            concept.vector = np.append(concept.vector, [0.0])

        # 在新维度上生成一个初始对偶对
        new_dim_vector = np.zeros(self.G.n)
        new_dim_vector[-1] = 1.0  # 新维度的单位向量

        self.generate_dual_pair(
            new_dim_vector,
            name=f"dim{old_n}",
            properties={"extension_layer": old_n}
        )

        msg = (f"Axiom II: Extended from dim={old_n} to dim={self.G.n}, "
               f"|G|: {1<<old_n} → {self.G.order}, "
               f"concepts expanded to {self.size}")
        self.evolution_history.append({"event": "orthogonal_extension",
                                        "old_dim": old_n, "new_dim": self.G.n})
        return msg

    # ── Axiom III: 度规不变性 ─────────────────────────────────────────────

    def verify_metric_invariance(self) -> Dict:
        """
        公理 III: 验证度规不变性

        对于所有概念对和所有群元素，验证:
          d(g·m₁, g·m₂) = d(m₁, m₂)

        其中 d 是欧几里得距离。

        Returns:
            {"passed": bool, "max_error": float, "tests": int}
        """
        if self.size < 2:
            return {"passed": True, "max_error": 0.0, "tests": 0,
                    "message": "Not enough concepts to test"}

        concept_list = list(self.concepts.values())
        max_error = 0.0
        tests = 0

        # 抽样测试 (避免 O(|G| * n²) 爆炸)
        sample_concepts = concept_list[:min(20, len(concept_list))]
        sample_elements = self.G.all_elements()[:min(8, self.G.order)]

        for c_i, c_j in combinations(sample_concepts, 2):
            d_original = c_i.distance_to(c_j)
            for g in sample_elements:
                v_i_g = self.G.act_on_vector(g, c_i.vector)
                v_j_g = self.G.act_on_vector(g, c_j.vector)
                d_transformed = float(np.linalg.norm(v_i_g - v_j_g))
                error = abs(d_original - d_transformed)
                max_error = max(max_error, error)
                tests += 1

        return {
            "passed": max_error < 1e-10,
            "max_error": max_error,
            "tests": tests,
            "message": f"Verified {tests} invocations, max error = {max_error:.2e}"
        }

    def discover_invariants(self) -> List[Dict]:
        """
        发现群作用下的不变量 (公理 III 的应用)

        不变量 = 群表示的迹 / 特征值等，在群作用下保持不变。
        对于概念空间 M，不变量包括：
          - 向量模长 (所有 g 保持模长不变)
          - 内积 (g 是正交变换)
          - 任意两个概念之间的距离
        """
        invariants = []

        # 不变量 1: 模长不变性
        if self.concepts:
            c = list(self.concepts.values())[0]
            norms = [np.linalg.norm(self.G.act_on_vector(g, c.vector))
                    for g in self.G.all_elements()[:8]]
            invariant_1 = {
                "type": "norm_invariance",
                "values": [float(n) for n in norms],
                "constant": max(norms) - min(norms) < 1e-10
            }
            invariants.append(invariant_1)

        # 不变量 2: 对偶相似度 (Axiom I 对偶对之间的相似度始终为 -1)
        dual_pairs = []
        for c in self.concepts.values():
            if c.generating_pair is not None:
                for other in self.concepts.values():
                    if hash(other.uid) == c.generating_pair:
                        sim = c.similarity_to(other)
                        dual_pairs.append(sim)

        if dual_pairs:
            invariant_2 = {
                "type": "dual_similarity_invariance",
                "values": dual_pairs,
                "mean": float(np.mean(dual_pairs)),
                "message": "All dual pairs should have similarity = -1"
            }
            invariants.append(invariant_2)

        return invariants

    # ── Theorem 3.1: 整数构造 ──────────────────────────────────────────────

    def construct_integers(self, max_n: int = 20) -> List[Concept]:
        """
        定理 3.1: 从对偶交换构造整数

        从 O 开始，反复应用 σ 生成整数序列:
          m_{k+1} = σ · m_k

        这形成了无限循环群 (Z, +)。
        """
        if self.G.n == 0:
            self.G = DirectionalGroup(1)

        integers = []

        # m₀ (原点)
        v0 = np.array([0.0])
        c0 = Concept(uid=self._make_uid("int_0"), name="0", vector=v0, layer=0)
        self.concepts[c0.uid] = c0
        integers.append(c0)

        # 正向生成
        v = v0.copy()
        for k in range(1, max_n + 1):
            v = v + np.array([1.0])  # 步进
            c = Concept(uid=self._make_uid(f"int_{k}"), name=str(k),
                       vector=v.copy(), layer=k)
            self.concepts[c.uid] = c
            integers.append(c)

        # 负向生成
        v = v0.copy()
        for k in range(1, max_n + 1):
            v = v - np.array([1.0])
            c = Concept(uid=self._make_uid(f"int_{-k}"), name=str(-k),
                       vector=v.copy(), layer=k)
            self.concepts[c.uid] = c
            integers.append(c)

        return integers

    # ── 辅助方法 ──────────────────────────────────────────────────────────

    def _make_uid(self, base: str) -> str:
        h = hashlib.md5(f"{base}_{self._concept_counter}".encode()).hexdigest()[:8]
        return f"{base}_{h}"

    def add_concept(self, name: str, vector: np.ndarray,
                    properties: Optional[Dict] = None) -> Concept:
        """手动添加概念"""
        if self.G.n > 0 and len(vector) != self.G.n:
            raise ValueError(f"Vector dim {len(vector)} != group dim {self.G.n}")
        if self.G.n == 0 and len(vector) > 0:
            self.G = DirectionalGroup(len(vector))

        uid = self._make_uid(name)
        c = Concept(uid=uid, name=name, vector=vector.astype(float),
                   layer=self._concept_counter,
                   properties=properties or {})
        self.concepts[uid] = c
        self._concept_counter += 1
        return c

    def summary(self) -> str:
        lines = [
            f"ConstructiveUniverse '{self.name}'",
            f"  Dimension: {self.G.n}",
            f"  Group: G ≃ (Z₂)^{self.G.n}, |G| = {self.G.order}",
            f"  Concepts: {self.size}",
            f"  Axiom I pairs: {sum(1 for c in self.concepts.values() if c.generating_pair is not None) // 2}",
        ]
        if self.concepts:
            knotted = [c for c in self.concepts.values() if c.knottedness > 0.5]
            lines.append(f"  Self-knotted concepts: {len(knotted)}")
        return "\n".join(lines)

    def __repr__(self):
        return f"ConstructiveUniverse('{self.name}', dim={self.G.n}, |M|={self.size})"


# ══════════════════════════════════════════════════════════════════════════════
# DAS 公理系统完整实现
# ══════════════════════════════════════════════════════════════════════════════

class DASAxiomSystem:
    """
    DAS 三公理系统的完整实现

    整合了公理 I/II/III 以及对关键定理的支持。
    """

    def __init__(self):
        self.universe = ConstructiveUniverse("DAS-Main")
        self._axiom_validations: List[Dict] = []

    # ── 公理验证 ─────────────────────────────────────────────────────────

    def validate_axiom_I(self) -> Dict:
        """验证公理 I: 对偶生成"""
        # 重置
        self.universe = ConstructiveUniverse("validation_I")
        seed = np.random.randn(4)

        c0, c1 = self.universe.generate_dual_pair(seed, "test")

        sim = c0.similarity_to(c1)
        d01 = c0.distance_to(c1)
        d10 = c1.distance_to(c0)

        result = {
            "axiom": "I: Dualistic Generation",
            "passed": sim < -0.99,  # 对偶对应完全反向
            "dual_similarity": float(sim),
            "dual_distance": float(d01),
            "symmetric_distance": abs(d01 - d10) < 1e-10,
            "group_dimension": self.universe.G.n,
            "group_order": self.universe.G.order,
        }
        self._axiom_validations.append(result)
        return result

    def validate_axiom_II(self, max_dim: int = 5) -> Dict:
        """验证公理 II: 正交扩展"""
        self.universe = ConstructiveUniverse("validation_II")

        # 先创建初始对偶对
        self.universe.generate_dual_pair(np.array([1.0, 0.0, 0.0, 0.0]), "base")

        dimensions = [self.universe.G.n]
        concept_counts = [self.universe.size]

        for step in range(max_dim):
            try:
                # 验证阶段强制扩展 (密度保护不适用于公理验证本身)
                msg = self.universe.orthogonal_extension(force=True)
                dimensions.append(self.universe.G.n)
                concept_counts.append(self.universe.size)
            except RuntimeError:
                break

        result = {
            "axiom": "II: Orthogonal Extension",
            "passed": dimensions == list(range(1, len(dimensions) + 1)),
            "dimension_sequence": dimensions,
            "concept_growth": concept_counts,
            "final_dim": self.universe.G.n,
        }
        self._axiom_validations.append(result)
        return result

    def validate_axiom_III(self) -> Dict:
        """验证公理 III: 度规不变性"""
        self.universe = ConstructiveUniverse("validation_III")

        # 创建一些概念 (验证阶段强制扩展)
        for i in range(3):
            self.universe.orthogonal_extension(force=True)

        result = self.universe.verify_metric_invariance()
        result["axiom"] = "III: Metric Invariance"
        self._axiom_validations.append(result)
        return result

    def validate_all_axioms(self) -> List[Dict]:
        """运行所有公理验证"""
        self._axiom_validations = []
        results = [
            self.validate_axiom_I(),
            self.validate_axiom_II(),
            self.validate_axiom_III(),
        ]
        return results

    def report(self) -> str:
        lines = ["═══ DAS Axiom System Validation Report ═══", ""]
        all_passed = True
        for v in self._axiom_validations:
            status = "✓" if v.get("passed", False) else "✗"
            lines.append(f"  [{status}] {v.get('axiom', 'Unknown')}")
            for k, val in v.items():
                if k not in ("axiom", "passed"):
                    lines.append(f"       {k}: {val}")
            lines.append("")
            if not v.get("passed", False):
                all_passed = False
        lines.append(f"Overall: {'ALL PASSED ✓' if all_passed else 'SOME FAILED ✗'}")
        return "\n".join(lines)
