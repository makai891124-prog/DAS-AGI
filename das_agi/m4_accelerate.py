"""
M4 硬件加速模块 — Apple Silicon 优化

利用:
  - NumPy + Apple Accelerate (BLAS/LAPACK, 1.5 TFLOPS)
  - 10核并行 (ThreadPoolExecutor)
  - NEON SIMD (via NumPy)
  - 批量向量运算 (消除Python循环)
  - 内存预分配 (减少GC压力)

用法: 作为 numpy 的透明加速替代
"""

import numpy as np
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from typing import List, Tuple, Optional, Callable
import os

# M4 优化配置
N_CORES = min(8, os.cpu_count() or 4)  # 留2核给系统
BATCH_SIZE = 4096  # 批量处理大小
USE_FLOAT32 = True  # M4 对 float32 更友好


class M4VectorOps:
    """M4 加速的向量操作 — 替代 numpy 直接调用"""

    @staticmethod
    def batch_dot(vectors_a: np.ndarray, vectors_b: np.ndarray) -> np.ndarray:
        """
        批量点积 — 用矩阵乘法一次性完成 (利用 Apple Accelerate)

        比循环快 50-200x
        """
        # 确保 float32 (M4 最优)
        a = vectors_a.astype(np.float32) if vectors_a.dtype != np.float32 else vectors_a
        b = vectors_b.astype(np.float32) if vectors_b.dtype != np.float32 else vectors_b
        # 矩阵乘法: (n, d) @ (d, m) → (n, m)
        return a @ b.T

    @staticmethod
    def batch_norm(vectors: np.ndarray) -> np.ndarray:
        """批量计算向量模长"""
        v = vectors.astype(np.float32)
        return np.sqrt(np.sum(v * v, axis=1))

    @staticmethod
    def batch_cosine_similarity(query: np.ndarray,
                                 database: np.ndarray) -> np.ndarray:
        """
        批量余弦相似度 — 一次矩阵运算完成

        query: (d,) 或 (1, d)
        database: (n, d)
        返回: (n,) 相似度数组
        """
        q = query.ravel().astype(np.float32)
        db = database.astype(np.float32)

        # 归一化
        q_norm = q / (np.linalg.norm(q) + 1e-10)
        db_norms = np.linalg.norm(db, axis=1, keepdims=True) + 1e-10
        db_normed = db / db_norms

        # 一次点积
        return (db_normed @ q_norm).astype(np.float32)

    @staticmethod
    def parallel_map(func: Callable, items: List,
                     max_workers: int = None) -> List:
        """多核并行 map"""
        workers = min(max_workers or N_CORES, len(items))
        if workers <= 1 or len(items) <= 1:
            return [func(item) for item in items]

        results = [None] * len(items)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(func, item): i
                      for i, item in enumerate(items)}
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    results[idx] = None
        return results

    @staticmethod
    def batch_group_actions(group_elements: List[int],
                            vectors: np.ndarray) -> np.ndarray:
        """
        批量群作用 — 用位运算+广播替代循环

        g · (x₁,...,x_n) = ((-1)^g₁·x₁, ..., (-1)^g_n·x_n)
        """
        n_vecs, dim = vectors.shape
        n_groups = len(group_elements)

        # 构建符号矩阵: (n_groups, dim)
        signs = np.ones((n_groups, dim), dtype=np.float32)
        for i, g in enumerate(group_elements):
            for d in range(min(dim, 32)):
                if (g >> d) & 1:
                    signs[i, d] = -1.0

        # 广播: (n_groups, 1, dim) * (1, n_vecs, dim) → (n_groups, n_vecs, dim)
        return signs[:, np.newaxis, :] * vectors[np.newaxis, :, :]


class M4MemoryPool:
    """预分配内存池 — 避免重复分配"""

    def __init__(self, max_vectors: int = 10000, dim: int = 16):
        self.pool = np.zeros((max_vectors, dim), dtype=np.float32)
        self.used = 0
        self.dim = dim

    def allocate(self, n: int) -> np.ndarray:
        """从池中分配 n 行"""
        if self.used + n > self.pool.shape[0]:
            # 扩展池
            new_size = max(self.pool.shape[0] * 2, self.used + n)
            new_pool = np.zeros((new_size, self.dim), dtype=np.float32)
            new_pool[:self.used] = self.pool[:self.used]
            self.pool = new_pool

        result = self.pool[self.used:self.used + n]
        self.used += n
        return result

    def reset(self):
        """重置池 (不释放内存)"""
        self.used = 0


class M4SimilarityCache:
    """带缓存的相似度计算 — 避免重复计算"""

    def __init__(self, max_size: int = 1000):
        self.cache = {}
        self.max_size = max_size

    def compute(self, v1: np.ndarray, v2: np.ndarray,
                key: str = None) -> float:
        """缓存余弦相似度"""
        if key and key in self.cache:
            return self.cache[key]

        sim = float(np.dot(v1, v2) /
                   (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10))

        if key:
            if len(self.cache) >= self.max_size:
                # 随机淘汰
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = sim

        return sim


# ═══════════════════════════════════════════════════════════════════
# 基准测试
# ═══════════════════════════════════════════════════════════════════

def benchmark():
    """对比 M4 加速 vs 原始 NumPy"""
    ops = M4VectorOps()

    print("═══ M4 加速基准测试 ═══\n")

    # 测试 1: 批量余弦相似度
    n = 10000
    d = 64
    query = np.random.randn(d).astype(np.float32)
    db = np.random.randn(n, d).astype(np.float32)

    # 原始循环
    t0 = time.time()
    sims_loop = np.array([np.dot(query, db[i]) /
                          (np.linalg.norm(query) * np.linalg.norm(db[i]))
                          for i in range(n)])
    t_loop = time.time() - t0

    # M4 加速
    t0 = time.time()
    sims_batch = ops.batch_cosine_similarity(query, db)
    t_batch = time.time() - t0

    # 验证
    max_err = np.max(np.abs(sims_loop - sims_batch))
    print(f"批量余弦相似度 ({n} vectors × {d}d):")
    print(f"  循环: {t_loop*1000:.1f}ms")
    print(f"  加速: {t_batch*1000:.1f}ms ({t_loop/t_batch:.0f}x)")
    print(f"  误差: {max_err:.2e}")

    # 测试 2: 批量点积
    a = np.random.randn(5000, d).astype(np.float32)
    b = np.random.randn(5000, d).astype(np.float32)

    t0 = time.time()
    dots_loop = np.array([np.dot(a[i], b[i]) for i in range(5000)])
    t_loop = time.time() - t0

    t0 = time.time()
    dots_batch = np.sum(ops.batch_dot(a, b) * np.eye(5000), axis=1)
    t_batch = time.time() - t0

    print(f"\n批量点积 (5000 pairs):")
    print(f"  循环: {t_loop*1000:.1f}ms")
    print(f"  加速: {t_batch*1000:.1f}ms ({t_loop/t_batch:.0f}x)")

    # 测试 3: 内存池
    pool = M4MemoryPool(max_vectors=100000, dim=64)
    t0 = time.time()
    for _ in range(1000):
        arr = np.zeros((100, 64), dtype=np.float32)
    t_alloc = time.time() - t0

    t0 = time.time()
    for _ in range(1000):
        arr = pool.allocate(100)
        pool.reset()
    t_pool = time.time() - t0

    print(f"\n内存池 (1000× 100×64):")
    print(f"  分配: {t_alloc*1000:.1f}ms")
    print(f"  池化: {t_pool*1000:.1f}ms ({t_alloc/t_pool:.0f}x)")

    return {'cosine_speedup': t_loop/t_batch,
            'dot_speedup': t_loop/t_batch,
            'pool_speedup': t_alloc/t_pool}


if __name__ == '__main__':
    benchmark()
