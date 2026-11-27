"""
DAS-AGI × LLM 混合推理桥接

架构:
  DAS-AGI (本地)        LLM (DeepSeek/API)
  ├─ 知识管理           ├─ 语义理解
  ├─ 概念组织           ├─ 文本生成
  ├─ 自主进化           ├─ 复杂推理
  └─ 结构分析           └─ 代码/翻译

  两者互补:
  DAS-AGI 提供结构化的知识上下文 → LLM 进行深度推理
  LLM 的输出 → DAS-AGI 学习并整合到概念空间

配置:
  从进程环境变量 DEEPSEEK_API_KEY 读取密钥，不写入磁盘。
"""

import sys, os, json, time, re
import urllib.request, urllib.error, urllib.parse
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

@dataclass
class LLMConfig:
    provider: str = "deepseek"
    model: str = "deepseek-v4-pro"
    api_key: str = field(default="", repr=False)
    base_url: str = "https://api.deepseek.com/v1"
    max_tokens: int = 2048
    temperature: float = 0.7
    system_prompt: str = (
        "You are an AI reasoning core integrated with the DAS-AGI framework. "
        "DAS = Directional Axiomatic System (方向构造公理系统), based on group theory:\n"
        "- Axiom I (Dualistic Generation): Any non-trivial object is generated from "
        "the null-point via Z₂ group action, creating dual pairs (concept + anti-concept).\n"
        "- Axiom II (Orthogonal Hierarchical Extension): New independent dimensions "
        "are added via G_{k+1}=G_k×Z₂, forming (Z₂)^n directional groups.\n"
        "- Axiom III (Metric Invariance): Group actions preserve distance: "
        "d(g·m₁,g·m₂)=d(m₁,m₂). Rigid properties are irreducible representation invariants.\n"
        "- Theorem 3.12: G_n≃(Z₂)^n generates Clifford algebras Cl(n), enabling "
        "geometric reasoning (rotations, analogies) in concept space.\n"
        "- Corollary 3.6: Self-knotting in n≥3 dimensions creates persistent memory structures.\n\n"
        "You help analyze the DAS-AGI system's knowledge, generate insights from its "
        "structured concept space, and accelerate its autonomous evolution. "
        "Respond in Chinese when the user writes in Chinese."
    )

    @classmethod
    def load(cls) -> 'LLMConfig':
        return cls(api_key=os.environ.get('DEEPSEEK_API_KEY', ''))

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and len(self.api_key) > 10)


class LLMBridge:
    """
    DAS-AGI × LLM 桥接

    提供:
      1. chat() — LLM 对话
      2. analyze() — 让 LLM 分析 DAS 知识库数据
      3. reason_with_context() — 将 DAS 上下文传给 LLM 推理
      4. learn_from_llm() — 将 LLM 输出学习到 DAS 概念空间
    """

    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig.load()
        self.available = self.config.is_configured
        self._das_brain = None  # 延迟加载

        if self.available:
            print(f"[LLM] DeepSeek API configured (model: {self.config.model})")
        else:
            print("[LLM] Not configured. Set DEEPSEEK_API_KEY to enable.")

    @property
    def das(self):
        if self._das_brain is None:
            from das_agi.assistant import DASAssistant
            self._das_brain = DASAssistant()
        return self._das_brain

    def chat(self, message: str, context: Optional[str] = None,
             system: Optional[str] = None) -> Dict:
        """
        LLM 对话 — 支持 DAS 知识库上下文

        Args:
            message: 用户消息
            context: 可选的 DAS 知识上下文 (自动检索)
            system: 自定义 system prompt
        """
        if not self.available:
            return self._fallback_response(message)

        # 如果没有提供上下文, 从 DAS 知识库检索
        if context is None:
            context = self._retrieve_context(message)

        # 构建消息
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        else:
            messages.append({"role": "system", "content": self.config.system_prompt})

        if context:
            messages.append({
                "role": "system",
                "content": f"Relevant DAS knowledge context:\n{context}"
            })

        messages.append({"role": "user", "content": message})

        # 调用 API
        try:
            return self._call_api(messages)
        except Exception as e:
            return {"error": str(e), "text": self._fallback_text(message)}

    def analyze(self, topic: str, data: Dict) -> Dict:
        """
        让 LLM 分析 DAS-AGI 的结构化数据

        Args:
            topic: 分析主题
            data: DAS 系统状态数据 (概念数、领域分布等)
        """
        prompt = (
            f"Analyze the following DAS-AGI system data about '{topic}':\n\n"
            f"```json\n{json.dumps(data, indent=2, ensure_ascii=False)}\n```\n\n"
            f"Provide:\n"
            f"1. Key patterns and insights\n"
            f"2. Structural observations (from group theory perspective)\n"
            f"3. Recommendations for system evolution\n"
            f"4. Cross-domain connections worth exploring\n"
        )
        return self.chat(prompt, context=None)

    def reason(self, query: str, depth: int = 2) -> Dict:
        """
        混合推理: DAS 检索 + LLM 深度推理

        Args:
            query: 推理问题
            depth: 推理深度 (1-3)
        """
        # 步骤 1: DAS 知识检索
        das_resp = self.das.ask(query)

        # 步骤 2: 构建上下文
        concepts_str = ', '.join(das_resp.relevant_concepts[:8])
        context = (
            f"DAS Concept Space: {self.das.agi.universe.size} concepts, "
            f"{self.das.agi.universe.G.n} dimensions.\n"
            f"Retrieved concepts: {concepts_str}\n"
            f"Memory knots: {len(self.das.agi.memory.knots)}\n"
            f"System state: dim={self.das.agi.universe.G.n}, "
            f"cycles={self.das.agi.total_cycles}"
        )

        # 步骤 3: LLM 推理
        system_prompt = (
            "You are a reasoning engine integrated with DAS-AGI. "
            "Use the provided DAS knowledge context for your analysis. "
            "Apply group-theoretic thinking: identify dualities (Axiom I), "
            "orthogonal dimensions (Axiom II), and invariants (Axiom III). "
            f"Provide analysis at depth level {depth}."
        )

        return self.chat(query, context=context, system=system_prompt)

    def learn_from_llm(self, topic: str, depth: int = 1) -> Dict:
        """
        让 LLM 生成关于某主题的深度分析, 然后喂入 DAS 学习

        Args:
            topic: 学习主题
            depth: 深度
        """
        prompt = (
            f"Provide a comprehensive analysis of '{topic}'. Include:\n"
            f"1. Core concepts and definitions\n"
            f"2. Key relationships with other domains\n"
            f"3. Open questions and frontiers\n"
            f"4. Practical applications\n"
        )

        result = self.chat(prompt)

        # 将 LLM 输出学习到 DAS
        if result.get('text') and 'error' not in result:
            obs = self.das.agi.learn_text(
                result['text'][:2000], topic=topic, source="llm_deepseek"
            )
            result['learned_concepts'] = obs.concepts_added
            result['knots_formed'] = obs.knots_detected

        return result

    def _retrieve_context(self, query: str) -> str:
        """从 DAS 知识库检索相关上下文"""
        try:
            resp = self.das.ask(query)
            if resp.relevant_concepts:
                return "Concepts: " + ", ".join(resp.relevant_concepts[:10])
        except Exception:
            pass
        return ""

    def _call_api(self, messages: List[Dict]) -> Dict:
        """调用 DeepSeek API"""
        url = f"{self.config.base_url}/chat/completions"
        body = json.dumps({
            "model": self.config.model,
            "messages": messages,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "stream": False,
        }).encode('utf-8')

        req = urllib.request.Request(url, data=body)
        req.add_header('Content-Type', 'application/json')
        req.add_header('Authorization', f'Bearer {self.config.api_key}')

        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode())

        choice = data.get('choices', [{}])[0]
        message = choice.get('message', {})
        # DeepSeek v4 Pro: 推理模型有 reasoning_content + content
        content = message.get('content', '')
        reasoning = message.get('reasoning_content', '')
        # 如果 content 为空但 reasoning 有内容, 使用 reasoning
        if not content and reasoning:
            content = reasoning

        return {
            'text': content,
            'reasoning': reasoning,
            'model': data.get('model', ''),
            'tokens': data.get('usage', {}),
            'finish_reason': choice.get('finish_reason', ''),
        }

    def _fallback_response(self, message: str) -> Dict:
        """无 LLM 时的回退"""
        return {
            'text': self._fallback_text(message),
            'model': 'das-local',
            'tokens': {'total_tokens': 0},
            'note': 'LLM not configured. Set DEEPSEEK_API_KEY.',
        }

    def _fallback_text(self, message: str) -> str:
        """本地回退回答"""
        try:
            resp = self.das.ask(message)
            return resp.answer
        except Exception:
            return f"[Local] Unable to process: '{message}'. Configure DeepSeek API for full LLM reasoning."


# ── 智能助手 (混合模式) ────────────────────────────────────────────────

class HybridAssistant:
    """
    DAS-AGI + LLM 混合助手

    自动路由:
      - macOS 命令 → 本地工具执行
      - 简单问答 → DAS 检索
      - 复杂推理 → LLM 深度分析
      - 知识学习 → LLM生成 → DAS吸收
    """

    def __init__(self):
        self.llm = LLMBridge()
        self.das = self.llm.das

    def ask(self, message: str, use_llm: bool = None) -> Dict:
        """
        智能问答 — 自动选择最佳处理方式

        Args:
            message: 用户消息
            use_llm: True=强制LLM, False=强制本地, None=自动
        """
        # 自动判断是否使用 LLM
        if use_llm is None:
            use_llm = self._should_use_llm(message)

        if use_llm and self.llm.available:
            return self.llm.reason(message, depth=2)
        else:
            resp = self.das.ask(message)
            return {'text': resp.answer, 'source': 'das-local',
                    'confidence': resp.confidence}

    def _should_use_llm(self, message: str) -> bool:
        """判断是否应该调用 LLM"""
        # 需要深度推理的关键词
        deep_keywords = [
            '为什么', '分析', '解释', '推理', '关系', '区别',
            '对比', '总结', '评估', '预测', '建议', '方案',
            '设计', '实现', '优化', 'why', 'analyze', 'explain',
            'reason', 'compare', 'evaluate', 'design',
        ]
        # 简单操作不需要 LLM
        simple_keywords = [
            '你好', '谢谢', '再见', '打开', '截图', '文件',
            '列表', '搜索', '系统信息', 'open', 'list',
        ]

        msg_lower = message.lower()

        if any(kw in msg_lower for kw in simple_keywords):
            return False
        if any(kw in msg_lower for kw in deep_keywords):
            return True

        # 默认: 消息较长 (>15词) 用 LLM
        return len(message.split()) > 15

    def learn_topic(self, topic: str) -> Dict:
        """学习新主题: LLM 生成 → DAS 吸收"""
        return self.llm.learn_from_llm(topic)

    def analyze_system(self) -> Dict:
        """让 LLM 分析 DAS-AGI 系统状态"""
        from das_agi.analyst import RealAnalyst
        analyst = RealAnalyst()
        report = analyst.comprehensive_analysis()

        return self.llm.analyze(
            "DAS-AGI System State",
            {
                'metadata': report['metadata'],
                'domains': report.get('sections', {}).get('domain_landscape', {}).get('data', {}).get('domains', []),
                'knowledge_gaps': report.get('knowledge_gaps', {}),
            }
        )


# ── CLI ─────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description='DAS-AGI × LLM Bridge')
    parser.add_argument('--chat', type=str, help='Send a message to LLM')
    parser.add_argument('--analyze', action='store_true', help='Analyze DAS system state')
    parser.add_argument('--learn', type=str, help='Learn about a topic (LLM→DAS)')
    parser.add_argument('--status', action='store_true', help='Show configuration status')
    args = parser.parse_args()

    bridge = LLMBridge()

    if args.status:
        print(f"Provider:  {bridge.config.provider}")
        print(f"Model:     {bridge.config.model}")
        print(f"API Key:   {'✅ Configured' if bridge.available else '❌ Not set'}")
        print(f"Base URL:  {bridge.config.base_url}")
        return

    if args.chat:
        result = bridge.chat(args.chat)
        print(f"\n{'='*60}")
        print(result.get('text', result.get('error', 'No response')))
        print(f"{'='*60}")
        if 'tokens' in result:
            print(f"Tokens: {result['tokens']}")
        return

    if args.analyze:
        assistant = HybridAssistant()
        result = assistant.analyze_system()
        print(f"\n{'='*60}")
        print(result.get('text', result.get('error', 'No analysis')))
        print(f"{'='*60}")
        return

    if args.learn:
        assistant = HybridAssistant()
        result = assistant.learn_topic(args.learn)
        print(f"\n📚 Learning: {args.learn}")
        print(f"   Concepts added: {result.get('learned_concepts', 0)}")
        print(f"   Knots formed: {result.get('knots_formed', 0)}")
        return

    parser.print_help()


if __name__ == '__main__':
    main()
