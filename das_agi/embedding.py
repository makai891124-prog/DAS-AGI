"""
DAS-AGI 语义嵌入引擎

升级方案：从字符 n-gram 哈希 → sklearn TF-IDF 语义嵌入

特点:
  - 字符级 TF-IDF: 同时支持中英文
  - 增量训练: 随学习自动更新词汇表
  - 降维: 自动 PCA 到目标维度
  - 缓存: 避免重复计算
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import pickle
import os


class SemanticEmbedding:
    """
    TF-IDF 语义嵌入层

    提供比字符哈希更高质量的文本向量化。
    """

    def __init__(self, target_dim: int = 64, cache_path: Optional[str] = None):
        self.target_dim = target_dim
        self.cache_path = cache_path

        # TF-IDF 向量化器 (字符 n-gram, 支持中英文)
        self.vectorizer = TfidfVectorizer(
            analyzer='char_wb',       # 字符级 (word boundary)
            ngram_range=(2, 4),        # 2-4 字符 n-gram
            max_features=2000,         # 最多 2000 特征
            sublinear_tf=True,         # 1 + log(tf) 平滑
            strip_accents='unicode',
        )

        # 降维器 (可选)
        self.reducer: Optional[TruncatedSVD] = None
        self.is_fitted = False
        self._corpus: List[str] = []

    def fit(self, texts: List[str]):
        """在文本语料上训练"""
        if not texts:
            return
        self._corpus = list(texts)

        # 训练 TF-IDF
        self.vectorizer.fit(texts)
        n_features = len(self.vectorizer.get_feature_names_out())

        # 如果特征数大于目标维度，使用 SVD 降维
        if n_features > self.target_dim:
            tfidf_matrix = self.vectorizer.transform(texts)
            self.reducer = TruncatedSVD(
                n_components=min(self.target_dim, n_features - 1),
                random_state=42
            )
            self.reducer.fit(tfidf_matrix)

        self.is_fitted = True

        # 保存
        if self.cache_path:
            self.save()

    def partial_fit(self, texts: List[str]):
        """增量训练 (添加新文本)"""
        if not self.is_fitted:
            self.fit(texts)
            return

        self._corpus.extend(texts)
        # 全量重新训练 (TF-IDF 不支持真正的增量)
        combined = self._corpus[-500:]  # 保留最近 500 条
        self.fit(combined)

    def encode(self, text: str) -> np.ndarray:
        """文本 → 语义向量"""
        if not self.is_fitted:
            # 未训练时回退到简单哈希
            return self._fallback_hash(text)

        # TF-IDF 向量 (稀疏矩阵)
        vec_sparse = self.vectorizer.transform([text])

        # 降维 (SVD 输入稀疏矩阵, 输出 numpy array)
        if self.reducer is not None:
            vec = self.reducer.transform(vec_sparse).flatten()
        else:
            vec = vec_sparse.toarray().flatten()

        # 补齐或截断到目标维度
        if len(vec) < self.target_dim:
            vec = np.pad(vec, (0, self.target_dim - len(vec)))
        else:
            vec = vec[:self.target_dim]

        # 归一化
        norm = np.linalg.norm(vec)
        if norm > 1e-10:
            vec = vec / norm

        return vec

    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """批量编码"""
        return np.array([self.encode(t) for t in texts])

    def similarity(self, text1: str, text2: str) -> float:
        """计算两段文本的语义相似度"""
        v1 = self.encode(text1)
        v2 = self.encode(text2)
        return float(np.dot(v1, v2))

    def _fallback_hash(self, text: str) -> np.ndarray:
        """回退: 字符 n-gram 哈希 (比之前更好的版本)"""
        vec = np.zeros(self.target_dim)
        s = text.lower()
        # 字符 n-gram (2-5)
        for n in range(2, 6):
            for i in range(len(s) - n + 1):
                h = abs(hash(s[i:i+n])) % self.target_dim
                vec[h] += 1.0 / (n * n)  # 较长 n-gram 权重更高
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 1e-10 else np.random.randn(self.target_dim) * 0.01

    def save(self):
        """保存嵌入模型"""
        if not self.cache_path:
            return
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        with open(self.cache_path, 'wb') as f:
            pickle.dump({
                'vectorizer': self.vectorizer,
                'reducer': self.reducer,
                'target_dim': self.target_dim,
                'is_fitted': self.is_fitted,
                'corpus_len': len(self._corpus),
            }, f)

    def load(self):
        """加载嵌入模型"""
        if not self.cache_path or not os.path.exists(self.cache_path):
            return False
        try:
            with open(self.cache_path, 'rb') as f:
                data = pickle.load(f)
            self.vectorizer = data['vectorizer']
            self.reducer = data.get('reducer')
            self.target_dim = data.get('target_dim', self.target_dim)
            self.is_fitted = data.get('is_fitted', False)
            return True
        except Exception:
            return False


# ── 全局嵌入缓存 ─────────────────────────────────────────────

_global_embedding: Optional[SemanticEmbedding] = None


def get_embedding(target_dim: int = 64,
                  cache_path: str = "./das_agi_state/embedding.pkl") -> SemanticEmbedding:
    """获取全局嵌入实例"""
    global _global_embedding
    if _global_embedding is None:
        _global_embedding = SemanticEmbedding(
            target_dim=target_dim, cache_path=cache_path
        )
        # 尝试加载缓存
        if not _global_embedding.load():
            # 用基础文本初始化
            bootstrap_texts = [
                "mathematics is the study of numbers shapes patterns and abstract structures",
                "physics is the science of matter energy space time and fundamental forces",
                "biology is the study of living organisms and life processes",
                "computer science studies computation algorithms and information processing",
                "consciousness is the state of being aware of and able to think about oneself",
                "language is a structured system of communication used by humans",
                "learning is the process of acquiring new understanding knowledge behaviors",
                "reasoning is the capacity of consciously applying logic to reach conclusions",
                "creativity is the ability to generate novel and valuable ideas or solutions",
                "intelligence is the capacity for logic understanding self-awareness learning",
                "数学是研究数量结构变化和空间模式的科学",
                "物理学研究物质能量时空和基本力",
                "生物学是研究生命体和生命过程的科学",
                "计算机科学研究计算算法和信息处理",
                "人工智能是让机器展现智能行为的技术",
                "意识是对自身和环境有觉察和思考能力的状态",
                "学习是获取新知识行为和技能的过程",
                "推理是有意识地应用逻辑得出结论的能力",
                "量子力学描述微观粒子的行为规律",
                "机器学习是人工智能的一个分支",
            ]
            _global_embedding.fit(bootstrap_texts)
    return _global_embedding
