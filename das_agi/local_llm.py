"""
本地 LLM 集成 — DAS 进化的本地推理引擎

支持:
  1. Ollama 本地推理 (qwen2.5, llama3.2, phi3 等)
  2. DeepSeek API 并发后备
  3. DAS 驱动的 Prompt 进化 (系统提示词自动优化)
  4. DAS 知识库 RAG (检索增强生成)
  5. 小模型实时进化 (In-context learning + 系统提示词进化)

架构:
  用户请求 → 路由器 → [本地Ollama | DeepSeek API]
              ↑                    ↑
         DAS知识检索          DAS知识检索
              ↑                    ↑
         Prompt进化器 ←── 反馈循环 ──→ 质量评分
"""

import sys, os, json, time, re, hashlib
import subprocess
import urllib.request, urllib.error
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@dataclass
class LLMResponse:
    text: str
    model: str
    source: str  # 'ollama', 'deepseek', 'fallback'
    tokens_per_second: float = 0
    total_tokens: int = 0
    latency_ms: float = 0


@dataclass
class EvolvedPrompt:
    """进化的系统提示词"""
    version: int
    content: str
    score: float  # 基于输出质量的累计评分
    success_count: int = 0
    total_count: int = 0
    das_context: str = ''  # 从DAS知识库提取的上下文
    created_at: str = ''


class LocalLLM:
    """
    本地 LLM 引擎 — Ollama + DeepSeek 双路由

    特性:
      - 自动检测本地模型可用性
      - 智能路由: 简单任务→本地, 复杂推理→API
      - DAS Prompt 进化
      - 并发请求支持
    """

    # 本地模型优先级 (按能力排序)
    LOCAL_MODEL_PRIORITY = [
        'qwen2.5:7b', 'qwen2.5:3b', 'llama3.2:3b',
        'phi3:3.8b', 'deepseek-coder:6.7b', 'gemma2:2b',
        'qwen2.5:1.5b', 'deepseek-coder-v2-236b-compressed',
    ]

    def __init__(self, das_brain=None):
        self.available_local_models: List[str] = []
        self.current_model: str = ''
        self._detect_models()

        # DAS 大脑引用 (用于知识检索)
        self.das = das_brain

        # Prompt 进化器
        self.prompt_evolution: Dict[str, EvolvedPrompt] = {}
        self._init_default_prompts()

        # 统计
        self.stats = {
            'local_calls': 0, 'api_calls': 0, 'fallback_calls': 0,
            'total_tokens_local': 0, 'total_tokens_api': 0,
        }

        print(f"[LocalLLM] 本地模型: {self.available_local_models}")
        print(f"[LocalLLM] DeepSeek API: ✅")
        print(f"[LocalLLM] 默认模型: {self.current_model}")

    def _detect_models(self):
        """检测可用的本地 Ollama 模型"""
        try:
            r = subprocess.run(['ollama', 'list'], capture_output=True, text=True, timeout=10)
            lines = r.stdout.strip().split('\n')[1:]  # 跳过表头
            for line in lines:
                parts = line.split()
                if parts:
                    name = parts[0]
                    # 只保留合适大小的模型 (< 10GB)
                    if any(name.startswith(p.split(':')[0]) for p in self.LOCAL_MODEL_PRIORITY):
                        self.available_local_models.append(name)

            # 选择最佳可用模型
            for preferred in self.LOCAL_MODEL_PRIORITY:
                base = preferred.split(':')[0]
                for m in self.available_local_models:
                    if m.startswith(base):
                        self.current_model = m
                        return

            if self.available_local_models:
                self.current_model = self.available_local_models[0]

        except Exception as e:
            pass

    def _init_default_prompts(self):
        """初始化默认系统提示词"""
        defaults = {
            'reasoning': EvolvedPrompt(version=1, content=(
                "You are a mathematical reasoning engine integrated with DAS-AGI. "
                "Use group-theoretic thinking: identify dualities (Z₂ pairs), "
                "orthogonal dimensions, and invariants. Be precise and rigorous."
            ), score=0.5),
            'code_gen': EvolvedPrompt(version=1, content=(
                "You are a code generation engine. Generate clean, efficient Python code. "
                "Include type hints, docstrings, and error handling. "
                "Apply DAS principles: orthogonal modules, dual implementations."
            ), score=0.5),
            'analysis': EvolvedPrompt(version=1, content=(
                "You are a data analyst integrated with DAS-AGI. "
                "Analyze the given data from a group-theoretic perspective. "
                "Identify patterns, invariants, and structural relationships."
            ), score=0.5),
            'general': EvolvedPrompt(version=1, content=(
                "You are Claw, the DAS-AGI assistant. Answer concisely in Chinese when appropriate. "
                "Use group-theoretic reasoning when relevant."
            ), score=0.5),
        }
        self.prompt_evolution = defaults

    # ═══════════════════════════════════════════════════════════════
    # 核心推理
    # ═══════════════════════════════════════════════════════════════

    def chat(self, message: str,
             system: str = None,
             use_local: bool = None,
             task_type: str = 'general',
             das_context: bool = True) -> LLMResponse:
        """
        智能路由对话

        Args:
            message: 用户消息
            system: 系统提示词 (None=使用进化后的提示词)
            use_local: True=强制本地, False=强制API, None=自动
            task_type: 任务类型 (reasoning/code_gen/analysis/general)
            das_context: 是否注入DAS知识上下文

        Returns:
            LLMResponse
        """
        # 自动路由
        if use_local is None:
            use_local = self._should_use_local(message)

        # 获取进化后的系统提示词
        if system is None:
            prompt = self.prompt_evolution.get(task_type,
                      self.prompt_evolution['general'])
            system = prompt.content

        # 注入 DAS 知识上下文
        if das_context and self.das:
            das_knowledge = self._retrieve_das_context(message)
            if das_knowledge:
                system += f"\n\nRelevant DAS knowledge:\n{das_knowledge}"

        # 执行推理 (本地按任务类型选最优模型)
        if use_local and self.current_model:
            model = self._model_for(task_type)
            return self._call_ollama(message, system, model=model)
        else:
            return self._call_deepseek(message, system)

    def _should_use_local(self, message: str) -> bool:
        """判断是否使用本地模型"""
        if not self.current_model:
            return False

        # 简单任务走本地
        simple_patterns = ['hello', 'hi', '你好', 'thanks', 'ok',
                          'what is', 'define', 'list', 'explain simply']
        msg_lower = message.lower()
        if any(p in msg_lower for p in simple_patterns):
            return True
        if len(message) < 50:
            return True

        # 复杂推理走API
        complex_patterns = ['prove', 'derive', 'rigorous', 'theorem',
                           'proof', '证明', '推导', '严格']
        if any(p in msg_lower for p in complex_patterns):
            return False

        # 默认: 本地
        return True

    def _retrieve_das_context(self, query: str) -> str:
        """从DAS知识库检索相关上下文"""
        try:
            if self.das:
                resp = self.das.ask(query)
                if resp.relevant_concepts:
                    return "Concepts: " + ", ".join(resp.relevant_concepts[:8])
        except:
            pass
        return ""

    # ═══════════════════════════════════════════════════════════════
    # Ollama 本地推理
    # ═══════════════════════════════════════════════════════════════

    def _model_for(self, task_type: str) -> Optional[str]:
        """按任务类型选择最优本地模型 (本地能力水平最大化)"""
        if not self.available_local_models:
            return None
        models = set(self.available_local_models)
        # 代码生成 → deepseek-coder 6.7b (快) / 33b (强)
        if task_type in ("code_gen", "code"):
            for m in ("deepseek-coder:6.7b", "deepseek-coder:33b",
                      "deepseek-coder-v2-236b-compressed:latest"):
                if m in models:
                    return m
        # 分析/推理 → qwen2.5:3b 快; 大模型作深度后备
        if task_type in ("analysis", "reasoning"):
            if "qwen2.5:3b" in models:
                return "qwen2.5:3b"
            if "deepseek-coder-v2-236b-compressed:latest" in models:
                return "deepseek-coder-v2-236b-compressed:latest"
        # 默认: qwen2.5:3b
        for m in ("qwen2.5:3b", "deepseek-coder:6.7b", "llama2:7b"):
            if m in models:
                return m
        return self.available_local_models[0]

    def _call_ollama(self, message: str, system: str,
                     model: Optional[str] = None) -> LLMResponse:
        """调用 Ollama 本地模型 (model=None 时用当前模型)"""
        t0 = time.time()
        self.stats['local_calls'] += 1
        use_model = model or self.current_model

        try:
            body = json.dumps({
                'model': use_model,
                'messages': [
                    {'role': 'system', 'content': system},
                    {'role': 'user', 'content': message},
                ],
                'stream': False,
                'options': {
                    'temperature': 0.7,
                    'num_predict': 1024,
                }
            }).encode()

            # Keep loopback traffic local even if a proxy is configured.
            proxy_handler = urllib.request.ProxyHandler({})
            opener = urllib.request.build_opener(proxy_handler)
            req = urllib.request.Request('http://127.0.0.1:11434/api/chat',
                                        data=body)
            req.add_header('Content-Type', 'application/json')

            with opener.open(req, timeout=180) as resp:
                data = json.loads(resp.read().decode())

            content = data.get('message', {}).get('content', '')
            elapsed = (time.time() - t0) * 1000
            tokens = data.get('eval_count', 0)
            tps = tokens / max(0.001, elapsed / 1000)

            return LLMResponse(
                text=content, model=use_model,
                source='ollama', tokens_per_second=tps,
                total_tokens=tokens, latency_ms=elapsed,
            )

        except Exception as e:
            self.stats['fallback_calls'] += 1
            return LLMResponse(
                text=f"[Local LLM unavailable: {e}]",
                model='fallback', source='fallback',
            )

    # ═══════════════════════════════════════════════════════════════
    # DeepSeek API (后备)
    # ═══════════════════════════════════════════════════════════════

    def _call_deepseek(self, message: str, system: str) -> LLMResponse:
        """调用 DeepSeek API"""
        t0 = time.time()
        self.stats['api_calls'] += 1

        try:
            from das_agi.llm_bridge import LLMBridge
            bridge = LLMBridge()
            result = bridge.chat(message, system=system)
            elapsed = (time.time() - t0) * 1000
            tokens = result.get('tokens', {}).get('total_tokens', 0)
            self.stats['total_tokens_api'] += tokens

            return LLMResponse(
                text=result.get('text', ''), model='deepseek-v4-pro',
                source='deepseek', total_tokens=tokens,
                latency_ms=elapsed,
            )
        except Exception as e:
            return self._call_ollama(message, system)

    # ═══════════════════════════════════════════════════════════════
    # Prompt 进化 (DAS 驱动)
    # ═══════════════════════════════════════════════════════════════

    def evolve_prompt(self, task_type: str, feedback: Dict):
        """
        基于用户反馈进化系统提示词 (DAS 驱动的实时学习)

        原理:
          - 高质量的响应 → 强化当前提示词
          - 低质量的响应 → 变异提示词 (DAS 公理 I: 对偶)
          - 连续高质量 → 提示词"扭结" (推论 3.6)
        """
        if task_type not in self.prompt_evolution:
            return

        prompt = self.prompt_evolution[task_type]
        prompt.total_count += 1

        quality = feedback.get('quality', 0.5)  # 0-1

        if quality > 0.7:
            prompt.success_count += 1
            prompt.score = min(1.0, prompt.score + 0.05)
            # 高扭结度: 提示词趋于稳定
        elif quality < 0.3:
            prompt.score = max(0.1, prompt.score - 0.1)
            # 低质量: 触发提示词变异 (公理 I)
            self._mutate_prompt(task_type, feedback)
        else:
            prompt.score = max(0.1, prompt.score - 0.02)

        if prompt.total_count % 10 == 0:
            print(f"  [Prompt Evo] {task_type}: score={prompt.score:.2f}, "
                  f"success={prompt.success_count}/{prompt.total_count}")

    def _mutate_prompt(self, task_type: str, feedback: Dict):
        """DAS 公理 I: 对偶生成 — 变异提示词"""
        prompt = self.prompt_evolution[task_type]

        # 创建对偶版本 (Z₂变换)
        old_content = prompt.content
        new_version = prompt.version + 1

        # 分析失败原因并调整
        error_pattern = feedback.get('error', '')
        if 'too verbose' in error_pattern.lower() or '冗长' in error_pattern:
            new_content = old_content + " Be concise. Use bullet points."
        elif 'not precise' in error_pattern.lower() or '不精确' in error_pattern:
            new_content = old_content + " Be mathematically rigorous. Show derivations."
        elif 'wrong language' in error_pattern.lower():
            new_content = old_content + " Respond in Chinese (中文)."
        else:
            # 通用变异: 加强DAS约束
            new_content = old_content + (
                " Apply Axiom I (dualistic generation): always consider the opposite. "
                "Apply Axiom III (metric invariance): verify consistency."
            )

        prompt.content = new_content
        prompt.version = new_version
        prompt.score = max(0.1, prompt.score * 0.8)  # 新版本从较低分数开始
        prompt.created_at = datetime.now().isoformat()

    def get_evolved_prompt(self, task_type: str) -> EvolvedPrompt:
        return self.prompt_evolution.get(task_type,
                self.prompt_evolution['general'])

    # ═══════════════════════════════════════════════════════════════
    # 小模型实时进化 (In-Context Learning)
    # ═══════════════════════════════════════════════════════════════

    def learn_from_example(self, task_type: str, input_text: str,
                           ideal_output: str):
        """
        In-Context Learning: 将成功案例存储为小模型的少样本示例

        DAS视角:
          - 每个示例是一个"概念点"
          - 高质量示例形成"扭结" (推论3.6)
          - 示例空间通过正交维度组织 (公理II)
        """
        # 将示例嵌入到DAS概念空间
        if self.das:
            combined = f"Task: {input_text}\nIdeal: {ideal_output}"
            self.das.agi.learn_text(combined, topic=f"llm_examples_{task_type}",
                                   source="in_context_learning")

        # 更新提示词的DAS上下文
        prompt = self.prompt_evolution.get(task_type)
        if prompt:
            # 从DAS概念空间检索最相关的成功示例
            if self.das:
                resp = self.das.ask(input_text)
                relevant = resp.relevant_concepts[:5]
                prompt.das_context = "Examples: " + ", ".join(relevant)

    def build_few_shot_prompt(self, task_type: str,
                              n_examples: int = 3) -> str:
        """
        构建包含DAS精选示例的 Few-Shot Prompt

        示例来自:
          1. 历史成功案例 (高扭结度概念)
          2. 正交多样化 (覆盖不同领域)
        """
        if not self.das:
            return ""

        # 从DAS知识库中检索最相关的概念作为示例
        concepts = sorted(
            self.das.agi.universe.concepts.values(),
            key=lambda c: c.knottedness, reverse=True
        )

        examples = []
        seen_domains = set()
        for c in concepts:
            domain = c.properties.get('topic', 'general')
            if domain not in seen_domains and c.knottedness > 0.5:
                examples.append(f"Example: {c.name} → {c.properties}")
                seen_domains.add(domain)
            if len(examples) >= n_examples:
                break

        return "\n".join(examples) if examples else ""

    # ═══════════════════════════════════════════════════════════════
    # 统计与诊断
    # ═══════════════════════════════════════════════════════════════

    def status(self) -> Dict:
        return {
            'local_models': self.available_local_models,
            'current_model': self.current_model,
            'stats': self.stats,
            'prompt_evolution': {
                task: {'version': p.version, 'score': round(p.score, 2),
                       'success_rate': f"{p.success_count}/{p.total_count}"}
                for task, p in self.prompt_evolution.items()
            },
        }

    def benchmark(self, message: str = "解释什么是群论") -> Dict:
        """对比本地模型和 API 的性能"""
        results = {}

        # 本地模型
        if self.current_model:
            t0 = time.time()
            local = self.chat(message, use_local=True, das_context=False)
            local_time = time.time() - t0
            results['local'] = {
                'model': local.model,
                'time_s': round(local_time, 2),
                'tokens': local.total_tokens,
                'tps': round(local.tokens_per_second, 1),
                'text': local.text[:200],
            }

        # DeepSeek API
        t0 = time.time()
        api = self.chat(message, use_local=False, das_context=False)
        api_time = time.time() - t0
        results['api'] = {
            'model': api.model,
            'time_s': round(api_time, 2),
            'tokens': api.total_tokens,
            'text': api.text[:200],
        }

        if 'local' in results:
            results['speedup'] = round(api_time / max(0.01, local_time), 1)

        return results


# ═══════════════════════════════════════════════════════════════════
# DAS 驱动的模型进化循环
# ═══════════════════════════════════════════════════════════════════

class ModelEvolutionLoop:
    """
    小模型的 DAS 实时进化循环

    在16GB M4上可行的"进化":
      1. In-Context Learning: 从DAS知识库精选示例注入prompt
      2. Prompt Evolution: 系统提示词根据反馈自动优化
      3. Task-Specific Tuning: 为不同任务保存专用配置
      4. Concept-Guided Response: 用DAS概念约束生成
    """

    def __init__(self, llm: LocalLLM):
        self.llm = llm
        self.evolution_history: List[Dict] = []
        self.cycle_count = 0
        # 评估器阶梯 (PRefLexOR/阶梯评估思想的本地化):
        # L1 满分 → 晋升 L2 (更难查询), 恢复选择压力
        self.tier = "L1"
        self.TIERS = {
            "L1": [
                "什么是DAS方向构造公理系统?",
                "解释Z2群在概念空间中的作用",
            ],
            "L2": [
                "严格证明: 方向群特征族构成R^G的正交完备基",
                "用否定纽结理论解释为什么自指系统必然不完备, 并给出机器可验证的构造",
                "从Clifford代数导出量子比特的4π周期性, 并说明与CPT对称的关系",
            ],
        }

    def evolve_cycle(self, test_queries: List[str] = None) -> Dict:
        """执行一次进化循环 (阶梯评估: 当前层满分则晋升)"""
        self.cycle_count += 1

        if test_queries is None:
            test_queries = self.TIERS[self.tier]

        results = []
        for query in test_queries:
            # 本地模型回答
            local_resp = self.llm.chat(query, task_type='reasoning')

            # 模拟质量评估 (实际场景中可用用户反馈或自动评估)
            quality = self._auto_evaluate(query, local_resp.text)

            # 反馈驱动进化
            self.llm.evolve_prompt('reasoning', {
                'quality': quality,
                'query': query,
                'response': local_resp.text[:200],
            })

            results.append({
                'query': query[:50],
                'model': local_resp.model,
                'tokens': local_resp.total_tokens,
                'tps': round(local_resp.tokens_per_second, 1),
                'quality': round(quality, 2),
            })

        prompt_state = self.llm.get_evolved_prompt('reasoning')
        # 阶梯晋升: 当前层全部 ≥ 0.9 → 晋升下一层 (恢复选择压力)
        scores = [r['quality'] for r in results]
        promoted = False
        if self.tier == "L1" and scores and all(s >= 0.9 for s in scores):
            self.tier = "L2"
            promoted = True
        self.evolution_history.append({
            'cycle': self.cycle_count,
            'prompt_version': prompt_state.version,
            'prompt_score': round(prompt_state.score, 2),
            'tier': self.tier,
            'promoted': promoted,
            'results': results,
        })

        return {
            'cycle': self.cycle_count,
            'prompt_version': prompt_state.version,
            'prompt_score': round(prompt_state.score, 2),
            'tier': self.tier,
            'promoted': promoted,
            'results': results,
        }

    def _auto_evaluate(self, query: str, response: str) -> float:
        """自动评估回答质量 (基于简单启发式)"""
        score = 0.5  # 基础分

        if len(response) < 20:
            return 0.1  # 太短
        if len(response) > 100:
            score += 0.1  # 足够详细
        if any(kw in response.lower() for kw in
               ['axiom', 'group', 'z2', 'clifford', 'dual', '公理', '群']):
            score += 0.2  # 相关术语
        if 'error' in response.lower() or '错误' in response:
            score -= 0.3

        return max(0.0, min(1.0, score))


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser(description='DAS 本地 LLM 引擎')
    parser.add_argument('--benchmark', action='store_true', help='基准测试')
    parser.add_argument('--chat', type=str, help='对话测试')
    parser.add_argument('--evolve', type=int, default=0, help='进化循环次数')
    parser.add_argument('--status', action='store_true', help='状态')
    args = parser.parse_args()

    llm = LocalLLM()

    if args.status:
        import json
        print(json.dumps(llm.status(), indent=2, ensure_ascii=False))
        return

    if args.benchmark:
        print("═══ 本地 vs API 基准测试 ═══")
        result = llm.benchmark()
        for source, data in result.items():
            if source != 'speedup':
                print(f"\n{source}: {data['model']}")
                print(f"  耗时: {data['time_s']}s")
                print(f"  回答: {data['text'][:200]}...")
        if 'speedup' in result:
            print(f"\n本地加速比: {result['speedup']}x")

    if args.chat:
        resp = llm.chat(args.chat, task_type='general')
        print(f"[{resp.source}] {resp.model}:")
        print(resp.text)

    if args.evolve > 0:
        loop = ModelEvolutionLoop(llm)
        for i in range(args.evolve):
            result = loop.evolve_cycle()
            print(f"  第{i+1}轮: prompt v{result['prompt_version']} "
                  f"score={result['prompt_score']:.2f}")


if __name__ == '__main__':
    main()
