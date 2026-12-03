"""
Clifford 代数桥接模块 (Theorem 3.12)

方向群 G_n ≃ (Z₂)^n 给出基的下标；乘法还需要交换轴时的符号。
这里构造的是 Clifford 关系的矩阵模型，而非交换方向群的普通表示。

关键关系：
  σ_i² = 1
  {σ_i, σ_j} = σ_i σ_j + σ_j σ_i = 0  (i ≠ j, 反交换)

应用：
  - 几何推理 (旋转、反射)
  - 双向量 = 虚数 i 的本体论来源
  - 四元数 (n=3): 3D 旋转
  - 类比推理: A:B :: C:D 对应双向量关系
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from itertools import combinations


class CliffordAlgebra:
    """
    Clifford 代数 Cl(n, 0) (欧几里得签名)

    通过迭代构造生成矩阵表示:
      基: γ₁ = σ_z (Pauli Z, 2×2)
      迭代: γ'ᵢ = γᵢ ⊗ σ_z, γ'_{n+1} = I ⊗ σ_x
    """

    MAX_MATRIX_DIM = 6  # 最大 Clifford 维度 (2^6 = 64×64 矩阵)

    def __init__(self, n: int):
        if n < 0:
            raise ValueError(f"Clifford dimension n must be >= 0, got {n}")
        if n > self.MAX_MATRIX_DIM:
            raise ValueError(f"Clifford dimension capped at {self.MAX_MATRIX_DIM}, got {n}")

        self.n = n
        self._generators: Optional[List[np.ndarray]] = None
        self._basis: Optional[Dict[Tuple[int, ...], np.ndarray]] = None

    @property
    def matrix_dim(self) -> int:
        """矩阵表示的维度: 2^n × 2^n"""
        return 1 << self.n

    @property
    def generators(self) -> List[np.ndarray]:
        """Clifford 生成元 {σ₁, ..., σ_n}"""
        if self._generators is None:
            self._generators = self._construct_generators()
        return self._generators

    def _construct_generators(self) -> List[np.ndarray]:
        """迭代构造 Clifford 生成元的矩阵表示"""
        if self.n == 0:
            return []

        # Pauli 矩阵
        sx = np.array([[0, 1], [1, 0]], dtype=complex)   # σ_x
        sy = np.array([[0, -1j], [1j, 0]], dtype=complex) # σ_y
        sz = np.array([[1, 0], [0, -1]], dtype=complex)  # σ_z

        # 基情况: n=1
        if self.n == 1:
            return [sz.copy()]

        # 迭代构造: Cl(k+1) 的生成元
        # γ'ᵢ = γᵢ ⊗ σ_z  (i = 1,...,k)
        # γ'_{k+1} = I ⊗ σ_x

        # 从 k=1 开始迭代
        gens = [sz]  # Cl(1): {σ_z}

        for k in range(1, self.n):
            I_k = np.eye(1 << k, dtype=complex)

            new_gens = []
            # 扩展已有生成元: γ'ᵢ = γᵢ ⊗ σ_z
            for g in gens:
                new_gens.append(np.kron(g, sz))
            # 新生成元: γ'_{k+1} = I ⊗ σ_x
            new_gens.append(np.kron(I_k, sx))

            gens = new_gens

        return gens

    @property
    def basis(self) -> Dict[Tuple[int, ...], np.ndarray]:
        """
        Clifford 代数基

        基元素: {1, σ_i, σ_i σ_j (i<j), σ_i σ_j σ_k (i<j<k), ..., σ₁...σ_n}
        总计 2^n 个基元素。

        Returns:
            {(i₁, ..., i_k): matrix} 的字典
        """
        if self._basis is None:
            self._basis = self._construct_basis()
        return self._basis

    def _construct_basis(self) -> Dict[Tuple[int, ...], np.ndarray]:
        basis = {}
        I = np.eye(self.matrix_dim, dtype=complex)

        if self.n == 0:
            basis[()] = I
            return basis

        gens = self.generators

        # 标量 (grade 0)
        basis[()] = I.copy()

        # 向量 (grade 1)
        for i in range(self.n):
            basis[(i,)] = gens[i].copy()

        # 更高 grade
        for r in range(2, self.n + 1):
            for indices in combinations(range(self.n), r):
                mat = I.copy()
                for idx in indices:
                    mat = mat @ gens[idx]
                basis[indices] = mat

        return basis

    def geometric_product(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """几何积: Clifford 代数的基本乘法"""
        return A @ B

    def grade_project(self, M: np.ndarray, k: int) -> np.ndarray:
        """
        将矩阵 M 投影到 grade-k 子空间

        通过和基元素的内积来提取分量。
        """
        if k < 0 or k > self.n:
            return np.zeros_like(M)

        result = np.zeros_like(M, dtype=complex)
        for indices, basis_mat in self.basis.items():
            if len(indices) == k:
                # 系数 = Tr(M · basis_mat†) / Tr(basis_mat · basis_mat†)
                coeff = np.trace(M @ basis_mat.conj().T) / np.trace(basis_mat @ basis_mat.conj().T)
                result += coeff * basis_mat

        return result

    def bivector(self, i: int, j: int) -> np.ndarray:
        """
        有向双向量 σ_i ∧ σ_j：交换指标变号，相同指标为零。

        双向量是 Clifford 代数中的 grade-2 元素，代表旋转生成元。
        在论文中，双向量 σ₁σ₂ 就是虚数 i 的来源:
          (σ₁σ₂)² = -1
        """
        if not (0 <= i < self.n and 0 <= j < self.n):
            raise IndexError(f"Bivector axes {(i, j)} out of range [0, {self.n})")
        if i == j:
            return np.zeros_like(self.basis[()])
        return self.basis[(i, j)] if i < j else -self.basis[(j, i)]

    def rotor(self, theta: float, i: int, j: int) -> np.ndarray:
        """
        旋转子 (Rotor): R = exp(-θ/2 · σ_i σ_j)

        在概念空间的 i-j 平面上执行角度为 θ 的旋转。
        这是 DAS 中最基本的连续变换操作符。
        """
        B = self.bivector(i, j)
        if i == j:
            raise ValueError("A rotation plane requires two distinct axes")
        I = np.eye(self.matrix_dim, dtype=complex)

        # R = cos(θ/2) I - sin(θ/2) σ_i σ_j
        return np.cos(theta / 2) * I - np.sin(theta / 2) * B

    def reflect(self, vector_matrix: np.ndarray, normal_index: int) -> np.ndarray:
        """
        反射: v' = -σ_n · v · σ_n

        其中 σ_n 是反射超平面的法向量生成元。
        """
        sigma = self.generators[normal_index]
        return -sigma @ vector_matrix @ sigma

    def is_clifford_valid(self) -> bool:
        """验证 Clifford 代数关系是否成立"""
        if self.n == 0:
            return True

        gens = self.generators
        eps = 1e-10
        I = np.eye(self.matrix_dim, dtype=complex)

        # 检查 σ_i² = I
        for i, g in enumerate(gens):
            if not np.allclose(g @ g, I, atol=eps):
                return False

        # 检查 {σ_i, σ_j} = 0 (i ≠ j)
        for i, j in combinations(range(self.n), 2):
            anticom = gens[i] @ gens[j] + gens[j] @ gens[i]
            if not np.allclose(anticom, np.zeros_like(anticom), atol=eps):
                return False

        return True

    def quaternion_basis(self) -> Optional[Dict[str, np.ndarray]]:
        """
        Cl(3,0) 的偶子代数（更高维中取前三根轴）给出四元数。

        对于 n=3:
          i = σ₂σ₃, j = σ₁σ₃, k = σ₁σ₂
        满足: i² = j² = k² = ijk = -1
        """
        if self.n < 3:
            return None

        return {
            'i': self.bivector(1, 2),  # σ₂σ₃ (0-indexed: 1,2)
            'j': self.bivector(0, 2),  # σ₁σ₃，使 ij = k，保留原矩阵取向
            'k': self.bivector(0, 1),  # σ₁σ₂
        }

    def __repr__(self):
        return f"CliffordAlgebra(Cl({self.n}), matrix_dim={self.matrix_dim}×{self.matrix_dim})"


# ══════════════════════════════════════════════════════════════════════════════
# 类比推理引擎 (基于 Clifford 双向量)
# ══════════════════════════════════════════════════════════════════════════════

class AnalogicalReasoner:
    """
    基于 Clifford 代数双向量的类比推理引擎。

    核心思想：A:B :: C:D
    → 存在一个双向量 B 使得 B·A ≈ B 且 B·C ≈ D
    → B 将 A 旋转到 B，同样的旋转将 C 带到 D
    """

    def __init__(self, clifford: CliffordAlgebra):
        self.cl = clifford

    def find_analogy(self,
                     source_A: np.ndarray,
                     source_B: np.ndarray,
                     target_C: np.ndarray) -> Tuple[np.ndarray, float, List[float]]:
        """
        寻找类比: 若 A:B :: C:?，则求 ?

        Args:
            source_A, source_B: 源域对偶对
            target_C: 目标域中的已知概念

        Returns:
            (target_D, confidence, rotation_angles): 推断的目标对偶概念
        """
        n = self.cl.n
        if n < 2:
            raise ValueError("Analogy reasoning requires at least 2 Clifford dimensions")

        # 步骤 1: 将 A, B, C 嵌入到 Clifford 代数中的向量
        vec_A = self._embed_vector(source_A)
        vec_B = self._embed_vector(source_B)
        vec_C = self._embed_vector(target_C)

        # 步骤 2: 识别旋转参数
        # 在每一对平面 (i,j) 上计算旋转角度
        angles = []
        total_rotor = np.eye(self.cl.matrix_dim, dtype=complex)

        for i in range(n):
            for j in range(i + 1, n):
                # 投影到 (i,j) 平面
                a_proj = np.array([source_A[i], source_A[j]])
                b_proj = np.array([source_B[i], source_B[j]])

                # 计算从 A 到 B 在这个平面上的旋转角
                dot = np.dot(a_proj, b_proj)
                cross = a_proj[0] * b_proj[1] - a_proj[1] * b_proj[0]

                na = np.linalg.norm(a_proj)
                nb = np.linalg.norm(b_proj)

                if na > 1e-10 and nb > 1e-10:
                    cos_theta = max(-1.0, min(1.0, dot / (na * nb)))
                    sin_theta = cross / (na * nb)
                    theta = np.arctan2(sin_theta, cos_theta)
                    angles.append(theta)

                    # 构造标准 Clifford 旋转子 R = exp(-theta/2 * e_i e_j) 并累积
                    R = self.cl.rotor(theta, i, j)
                    total_rotor = R @ total_rotor

        # 步骤 3: 使用标准 Clifford 三明治夹积 R v R̃ (酉表示中 R̃ = R†) 保持正交轴与范数严格不变
        vec_D = total_rotor @ vec_C @ total_rotor.conj().T

        # 步骤 4: 将结果映射回向量空间
        target_D = self._extract_vector(vec_D)

        # 置信度: 基于旋转角度的一致性和显著性
        if angles:
            # 使用角度绝对值的均值作为置信度基础
            # 大角度 = 明确的旋转 = 高置信度
            abs_angles = [abs(a) for a in angles]
            mean_abs = np.mean(abs_angles)

            # 主要旋转平面的一致性 (取最大几个角度)
            sorted_angles = sorted(abs_angles, reverse=True)
            top_k = min(3, len(sorted_angles))
            top_consistency = 1.0 - np.std(sorted_angles[:top_k]) / (np.pi + 1e-10)

            # 综合置信度
            confidence = float(0.5 * np.tanh(mean_abs * 3) + 0.5 * top_consistency)
            confidence = max(0.0, min(1.0, confidence))
        else:
            confidence = 0.5

        return target_D, confidence, angles

    def _embed_vector(self, v: np.ndarray) -> np.ndarray:
        """将向量嵌入到 Clifford 代数中 (作为 grade-1 元素)"""
        n = min(len(v), self.cl.n)
        result = np.zeros((self.cl.matrix_dim, self.cl.matrix_dim), dtype=complex)
        for i in range(n):
            if abs(v[i]) > 1e-10:
                result += v[i] * self.cl.generators[i]
        return result

    def _extract_vector(self, mat: np.ndarray) -> np.ndarray:
        """从 Clifford 矩阵提取向量分量"""
        n = self.cl.n
        v = np.zeros(n, dtype=float)
        for i in range(n):
            gen = self.cl.generators[i]
            coeff = np.real(np.trace(mat @ gen.conj().T) /
                           np.trace(gen @ gen.conj().T))
            v[i] = float(coeff)
        return v

    def similarity_via_clifford(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """通过 Clifford 代数计算两个概念的结构相似度"""
        mat1 = self._embed_vector(v1)
        mat2 = self._embed_vector(v2)

        # 使用 Frobenius 内积
        inner = np.real(np.trace(mat1.conj().T @ mat2))
        n1 = np.sqrt(np.real(np.trace(mat1.conj().T @ mat1)))
        n2 = np.sqrt(np.real(np.trace(mat2.conj().T @ mat2)))

        if n1 < 1e-10 or n2 < 1e-10:
            return 0.0
        return float(inner / (n1 * n2))
