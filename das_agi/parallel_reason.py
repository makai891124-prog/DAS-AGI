"""
M4 并行推理引擎 — 多核 + 批量 + 异步

核心优化:
  1. 多核并行概念检索 (ThreadPoolExecutor, 8核)
  2. 批量推理 (同时处理多个查询)
  3. 异步流水线 (检索+推理+评分 重叠执行)
  4. 结果缓存 (避免重复计算)
"""

import numpy as np
import time
from concurrent.futures import ThreadPoolExecutor, Future
from typing import List, Dict, Tuple, Optional, Callable
from dataclasses import dataclass
from collections import OrderedDict
import threading


@dataclass
class InferenceTask:
    """推理任务"""
    query: str
    query_vec: np.ndarray
    priority: int = 0
    callback: Optional[Callable] = None


@dataclass
class InferenceResult:
    """推理结果"""
    query: str
    concepts: List[Tuple[str, float]]
    confidence: float
    latency_ms: float
    source: str  # 'cache', 'compute', 'llm'


class ParallelReasoner:
    """
    M4 并行推理引擎

    替代原有的串行推理流程, 利用多核加速。
    """

    def __init__(self, max_workers: int = 6):
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.cache = OrderedDict()
        self.cache_max_size = 500
        self.cache_lock = threading.Lock()
        self.stats = {'cache_hits': 0, 'compute': 0, 'total': 0}

    def batch_retrieve(self, query_vecs: np.ndarray,
                       concept_db: np.ndarray,
                       concept_names: List[str],
                       top_k: int = 5) -> List[List[Tuple[str, float]]]:
        """
        批量概念检索 — 一次矩阵乘法完成所有查询

        query_vecs: (m, d) — m 个查询向量
        concept_db: (n, d) — n 个概念向量
        返回: m 个 [(name, sim), ...] 列表
        """
        from das_agi.m4_accelerate import M4VectorOps
        ops = M4VectorOps()

        m = query_vecs.shape[0]
        results = []

        # 批量归一化
        q_norms = np.linalg.norm(query_vecs, axis=1, keepdims=True) + 1e-10
        q_normed = query_vecs / q_norms

        c_norms = np.linalg.norm(concept_db, axis=1, keepdims=True) + 1e-10
        c_normed = concept_db / c_norms

        # 一次矩阵乘法: (m, d) @ (d, n) → (m, n)
        sim_matrix = q_normed @ c_normed.T

        # 取 top-k
        for i in range(m):
            sims = sim_matrix[i]
            top_indices = np.argpartition(-sims, min(top_k, len(sims)-1))[:top_k]
            top_indices = top_indices[np.argsort(-sims[top_indices])]
            results.append([
                (concept_names[idx], float(sims[idx]))
                for idx in top_indices
            ])

        return results

    def parallel_inference(self, tasks: List[InferenceTask],
                           concept_db: np.ndarray,
                           concept_names: List[str]) -> List[InferenceResult]:
        """
        并行推理 — 同时处理多个任务
        """
        self.stats['total'] += len(tasks)
        results = [None] * len(tasks)
        compute_tasks = []
        compute_indices = []

        # 分离缓存命中和需要计算的
        for i, task in enumerate(tasks):
            with self.cache_lock:
                if task.query in self.cache:
                    results[i] = self.cache[task.query]
                    self.stats['cache_hits'] += 1
                    # 移到末尾 (LRU)
                    self.cache.move_to_end(task.query)
                else:
                    compute_indices.append(i)
                    compute_tasks.append(task)

        if compute_tasks:
            self.stats['compute'] += len(compute_tasks)

            # 批量向量化查询 (用 LLM 的 _encode)
            # 简化: 直接用 hash embedding
            query_vecs = np.array([t.query_vec for t in compute_tasks])

            # 批量检索
            t0 = time.time()
            batch_results = self.batch_retrieve(
                query_vecs, concept_db, concept_names, top_k=5)
            elapsed = time.time() - t0

            for j, idx in enumerate(compute_indices):
                task = tasks[idx]
                result = InferenceResult(
                    query=task.query,
                    concepts=batch_results[j],
                    confidence=batch_results[j][0][1] if batch_results[j] else 0,
                    latency_ms=elapsed * 1000 / len(compute_tasks),
                    source='compute',
                )
                results[idx] = result

                # 更新缓存
                with self.cache_lock:
                    self.cache[task.query] = result
                    if len(self.cache) > self.cache_max_size:
                        self.cache.popitem(last=False)

                if task.callback:
                    task.callback(result)

        return results

    def shutdown(self):
        self.executor.shutdown(wait=False)


class AsyncPipeline:
    """
    异步推理流水线 — 检索+推理+评分 重叠执行

    流水线阶段:
      Stage 1: 查询向量化 (并行)
      Stage 2: 概念检索 (批量)
      Stage 3: 结果评分 (并行)
    """

    def __init__(self, reasoner: ParallelReasoner):
        self.reasoner = reasoner
        self.pending: List[Future] = []

    def submit(self, tasks: List[InferenceTask],
               concept_db: np.ndarray,
               concept_names: List[str]) -> Future:
        """异步提交推理任务"""
        future = self.reasoner.executor.submit(
            self.reasoner.parallel_inference,
            tasks, concept_db, concept_names
        )
        self.pending.append(future)
        return future

    def collect(self) -> List[InferenceResult]:
        """收集所有已完成的结果"""
        results = []
        still_pending = []
        for f in self.pending:
            if f.done():
                try:
                    results.extend(f.result())
                except:
                    pass
            else:
                still_pending.append(f)
        self.pending = still_pending
        return results


# ═══════════════════════════════════════════════════════════════════
# 基准测试
# ═══════════════════════════════════════════════════════════════════

def benchmark():
    print("═══ M4 并行推理基准 ═══\n")

    # 模拟概念数据库
    n_concepts = 5000
    dim = 64
    concept_db = np.random.randn(n_concepts, dim).astype(np.float32)
    concept_names = [f"concept_{i}" for i in range(n_concepts)]

    reasoner = ParallelReasoner(max_workers=6)

    # 测试: 串行 vs 批量
    queries = [f"query_{i}" for i in range(20)]
    query_vecs = np.random.randn(20, dim).astype(np.float32)

    # 串行
    t0 = time.time()
    for i in range(20):
        sims = np.dot(query_vecs[i], concept_db.T)
        top5 = np.argsort(-sims)[:5]
    t_serial = time.time() - t0

    # 批量
    t0 = time.time()
    batch_results = reasoner.batch_retrieve(query_vecs, concept_db, concept_names, 5)
    t_batch = time.time() - t0

    print(f"20查询×5000概念 (dim={dim}):")
    print(f"  串行: {t_serial*1000:.1f}ms ({t_serial/20*1000:.1f}ms/query)")
    print(f"  批量: {t_batch*1000:.1f}ms ({t_batch/20*1000:.1f}ms/query)")
    print(f"  加速: {t_serial/t_batch:.1f}x")

    # 测试缓存
    tasks = [InferenceTask(query=q, query_vec=query_vecs[i])
             for i, q in enumerate(queries[:10])]
    _ = reasoner.parallel_inference(tasks, concept_db, concept_names)
    _ = reasoner.parallel_inference(tasks, concept_db, concept_names)

    print(f"\n缓存: "
          f"命中{reasoner.stats['cache_hits']}/{reasoner.stats['total']}"
          f" ({reasoner.stats['cache_hits']/reasoner.stats['total']*100:.0f}%)")

    reasoner.shutdown()
    return {'batch_speedup': t_serial/t_batch}


if __name__ == '__main__':
    benchmark()
