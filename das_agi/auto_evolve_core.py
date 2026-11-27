"""
全自动 AGI 自进化核心 — 零人工干预

DeepSeek v4 Pro 担任三个角色:
  1. 代码生成者: 为函数生成对偶实现
  2. 进化裁判: 评估对偶质量, 决定采纳/拒绝
  3. 进化导师: 分析失败原因, 指导下一轮进化

循环:
  函数池 → DeepSeek生成对偶 → 沙箱测试 → DeepSeek裁判评分
     ↑                                                    ↓
  进化导师(分析+建议) ←────────────────────────── 拒绝/采纳
"""

import sys, os, json, time, re, ast, threading
import http.server
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from das_agi.llm_bridge import LLMBridge
from das_agi.code_sandbox import CodeSandbox
from das_agi.evolution_pressure import CodeQualityAnalyzer

PORT = 8910


class AutoEvolutionEngine:
    """全自动自进化引擎 — DeepSeek 担任全角色"""

    def __init__(self, enable_llm: Optional[bool] = None,
                 auto_start: bool = False):
        """
        Args:
            enable_llm: 是否允许调用 DeepSeek LLM (None = 自动检测)
            auto_start: 是否立即启动后台进化线程 (默认关闭,
                        由外部调度器统一驱动, 避免失控的 API 消耗)
        """
        self.bridge = LLMBridge()
        self.sandbox = CodeSandbox()
        self.analyzer = CodeQualityAnalyzer()

        # LLM 可用性
        self.llm_available = (self.bridge.available
                              if enable_llm is None else bool(enable_llm))

        # 进化函数池
        self.func_pool = self._build_pool()

        # 状态
        self.generation = 0
        self.accepted = 0
        self.rejected = 0
        self.history: List[Dict] = []
        self.current_code: Dict[str, str] = {}  # 当前最佳版本
        self.mentor_insights: List[str] = []    # 进化导师的洞察
        self.fallback_used = 0                  # 确定性对偶生成使用次数

        # 进化配置
        self.confidence_threshold = 0.6
        self.max_retry_per_func = 3

        self._init_current_code()

        if auto_start:
            self.start_background()

    def _build_pool(self) -> List[Tuple[str, str, List]]:
        return [
            ("bubble_sort",
             "def bubble_sort(arr):\n    n = len(arr)\n    for i in range(n):\n        for j in range(n-i-1):\n            if arr[j] > arr[j+1]:\n                arr[j], arr[j+1] = arr[j+1], arr[j]\n    return arr",
             [(([3,1,2],),[1,2,3]), (([5,4,3,2,1],),[1,2,3,4,5]), (([1],),[1])]),
            ("gcd",
             "def gcd(a, b):\n    while b != 0:\n        a, b = b, a % b\n    return a",
             [((12,8),4), ((7,13),1), ((48,18),6), ((100,10),10)]),
            ("binary_search",
             "def binary_search(arr, target):\n    left, right = 0, len(arr)-1\n    while left <= right:\n        mid = (left+right)//2\n        if arr[mid] == target: return mid\n        elif arr[mid] < target: left = mid+1\n        else: right = mid-1\n    return -1",
             [(([1,3,5,7,9],5),2), (([1,3,5,7,9],1),0), (([1,3,5,7,9],6),-1)]),
            ("merge_sorted",
             "def merge_sorted(a, b):\n    result = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] < b[j]:\n            result.append(a[i]); i += 1\n        else:\n            result.append(b[j]); j += 1\n    result.extend(a[i:])\n    result.extend(b[j:])\n    return result",
             [(([1,3,5],[2,4,6]),[1,2,3,4,5,6]), (([],[1,2]),[1,2])]),
            ("levenshtein",
             "def levenshtein(s1, s2):\n    m, n = len(s1), len(s2)\n    dp = [[0]*(n+1) for _ in range(m+1)]\n    for i in range(m+1): dp[i][0] = i\n    for j in range(n+1): dp[0][j] = j\n    for i in range(1, m+1):\n        for j in range(1, n+1):\n            cost = 0 if s1[i-1]==s2[j-1] else 1\n            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+cost)\n    return dp[m][n]",
             [(("kitten","sitting"),3), (("abc","abc"),0), (("","abc"),3)]),
        ]

    def _init_current_code(self):
        for name, code, _ in self.func_pool:
            self.current_code[name] = code

    def start_background(self, interval_s: float = 30.0):
        """显式启动后台进化线程 (可选)"""
        def loop():
            while True:
                try:
                    self.evolve_one()
                    time.sleep(max(1.0, interval_s))
                except Exception as e:
                    print(f"[Evo] Error: {e}")
                    time.sleep(10)
        threading.Thread(target=loop, daemon=True, name="das-evo-bg").start()
        print(f"[Evo] Background evolution started (interval={interval_s}s)")

    def run_generations(self, n: int = 1, sleep_s: float = 0.0) -> List[Dict]:
        """受控执行 n 次进化 (供统一进化引擎调度)"""
        results = []
        for _ in range(max(0, n)):
            entry = self.evolve_one()
            if entry is not None:
                results.append(entry)
            if sleep_s > 0:
                time.sleep(sleep_s)
        return results

    # ═══════════════════════════════════════════════════════════════
    # 角色1: 代码生成者
    # ═══════════════════════════════════════════════════════════════

    def generate_dual(self, name: str, code: str,
                      mentor_advice: str = "") -> Optional[str]:
        """代码生成者: 优先 DeepSeek LLM, 离线时回退确定性变换"""
        if self.llm_available:
            try:
                text = self._generate_dual_llm(name, code, mentor_advice)
                if text:
                    return text
            except Exception as e:
                print(f"[Evo] LLM generation failed ({str(e)[:60]}), using deterministic fallback")

        # 离线 / LLM 失败: 确定性对偶生成 (保证自主进化不中断)
        return self._deterministic_dual(name, code)

    def _generate_dual_llm(self, name: str, code: str,
                           mentor_advice: str = "") -> Optional[str]:
        """DeepSeek 作为代码生成者"""
        advice = f"\nEvolution mentor advice: {mentor_advice}" if mentor_advice else ""

        prompt = f"""You are an expert code optimizer. Transform this function to a better implementation.
Keep identical behavior. Consider: recursion, iteration, generators, cleaner algorithms.
{advice}

```python
{code}
```

Output ONLY valid Python code. No explanation."""

        resp = self.bridge.chat(prompt,
            system="You are a code optimizer. Output ONLY valid Python code. No markdown.")
        text = resp.get('text', '')

        m = re.search(r'```python\n(.*?)```', text, re.DOTALL)
        if m: text = m.group(1).strip()

        if 'def ' in text and len(text) > 15:
            return text
        return None

    def _deterministic_dual(self, name: str, code: str) -> Optional[str]:
        """
        确定性对偶生成 (离线回退)

        对进化函数池中的已知函数应用「行为保持」的确定性变换,
        与 DAS 公理 I 对应: 在同一行为 (不变量) 下生成对偶实现
        (递归↔迭代、朴素算法↔优化算法)。
        """
        self.fallback_used += 1
        duals = {
            "bubble_sort": (
                "def bubble_sort(arr):\n"
                "    n = len(arr)\n"
                "    for i in range(n):\n"
                "        swapped = False\n"
                "        for j in range(n - i - 1):\n"
                "            if arr[j] > arr[j + 1]:\n"
                "                arr[j], arr[j + 1] = arr[j + 1], arr[j]\n"
                "                swapped = True\n"
                "        if not swapped:\n"
                "            break\n"
                "    return arr"
            ),
            "gcd": (
                "def gcd(a, b):\n"
                "    return a if b == 0 else gcd(b, a % b)"
            ),
            "binary_search": (
                "import bisect\n"
                "def binary_search(arr, target):\n"
                "    idx = bisect.bisect_left(arr, target)\n"
                "    return idx if idx < len(arr) and arr[idx] == target else -1"
            ),
            "merge_sorted": (
                "import heapq\n"
                "def merge_sorted(a, b):\n"
                "    return list(heapq.merge(a, b))"
            ),
            "levenshtein": (
                "def levenshtein(s1, s2):\n"
                "    if len(s1) < len(s2):\n"
                "        return levenshtein(s2, s1)\n"
                "    prev = list(range(len(s2) + 1))\n"
                "    for i, c1 in enumerate(s1, 1):\n"
                "        curr = [i]\n"
                "        for j, c2 in enumerate(s2, 1):\n"
                "            curr.append(min(prev[j] + 1, curr[j - 1] + 1,\n"
                "                            prev[j - 1] + (c1 != c2)))\n"
                "        prev = curr\n"
                "    return prev[-1]"
            ),
        }
        # 若当前代码已是对偶版本, 生成反向变换 (保持进化持续)
        if name == "gcd" and code.strip().startswith("def gcd(a, b):\n    return"):
            return ("def gcd(a, b):\n"
                    "    while b != 0:\n"
                    "        a, b = b, a % b\n"
                    "    return a")
        return duals.get(name)

    # ═══════════════════════════════════════════════════════════════
    # 角色2: 进化裁判
    # ═══════════════════════════════════════════════════════════════

    def judge_evolution(self, name: str, original: str, dual: str,
                        test_result: Dict) -> Dict:
        """DeepSeek 作为进化裁判 — 决定是否采纳"""
        if not self.llm_available:
            # 离线: 直接使用确定性规则 (公理 III: 测试通过是刚性不变量)
            auto_accept = (test_result['passed'] == test_result['total'] and
                          test_result['dual_cc'] <= test_result['orig_cc'])
            return {
                'accept': auto_accept,
                'confidence': 0.8 if auto_accept else 0.5,
                'reason': ('auto-rule: tests pass + CC improved' if auto_accept
                           else 'auto-rule: test failure or CC worse'),
                'suggestion': 'try different transformation',
            }

        prompt = f"""You are an AGI evolution judge. Evaluate this code evolution:

Function: {name}
Original (CC={test_result['orig_cc']}, LOC={test_result['orig_loc']}):
```python
{original[:300]}
```

Evolved (CC={test_result['dual_cc']}, LOC={test_result['dual_loc']}):
```python
{dual[:300]}
```

Test results: {test_result['passed']}/{test_result['total']} passed

Judge criteria:
1. Tests must ALL pass (non-negotiable)
2. Prefer lower cyclomatic complexity
3. Prefer shorter code (if equally clear)
4. Prefer more readable/idiomatic code

Return JSON: {{"accept": true/false, "confidence": 0.0-1.0, "reason": "brief reason", "suggestion": "what to try next if rejected"}}"""

        resp = self.bridge.chat(prompt,
            system="You are an AGI evolution judge. Return ONLY JSON.")
        text = resp.get('text', '{}')

        try:
            m = re.search(r'\{.*\}', text, re.DOTALL)
            if m:
                return json.loads(m.group(0))
        except:
            pass

        # 回退: 自动规则
        auto_accept = (test_result['passed'] == test_result['total'] and
                      test_result['dual_cc'] <= test_result['orig_cc'])
        return {
            'accept': auto_accept,
            'confidence': 0.5,
            'reason': 'auto-rule: tests pass + CC improved' if auto_accept else 'auto-rule: test failure or CC worse',
            'suggestion': 'try different transformation'
        }

    # ═══════════════════════════════════════════════════════════════
    # 角色3: 进化导师
    # ═══════════════════════════════════════════════════════════════

    def mentor_analyze(self, failures: List[Dict]) -> str:
        """DeepSeek 作为进化导师 — 分析失败模式"""
        if not failures:
            return "Continue current strategy. Results are good."

        fail_summary = "\n".join(
            f"- {f['func']}: {f.get('reason','?')} (CC {f.get('orig_cc',0)}->{f.get('dual_cc',0)}, tests {f.get('passed',0)}/{f.get('total',0)})"
            for f in failures[-5:]
        )

        prompt = f"""You are an AGI evolution mentor. Recent code evolution attempts failed:

{fail_summary}

Analyze the failure patterns and give ONE concise suggestion (1-2 sentences) for the code generator to try next.
Focus on: what transformation approach might work better."""

        resp = self.bridge.chat(prompt,
            system="You are an evolution mentor. Give ONE concise suggestion. Be specific.")
        advice = resp.get('text', '').strip()[:200]

        if advice:
            self.mentor_insights.append(advice)
        return advice or "Try a different algorithmic approach."

    # ═══════════════════════════════════════════════════════════════
    # 完整进化循环
    # ═══════════════════════════════════════════════════════════════

    def evolve_one(self):
        """执行一次完整进化"""
        import random
        self.generation += 1

        name, code, tests = random.choice(self.func_pool)
        current_code = self.current_code.get(name, code)

        orig_cc = self.analyzer.cyclomatic_complexity(current_code)

        # 进化导师建议
        mentor_advice = self.mentor_insights[-1] if self.mentor_insights else ""

        # 生成对偶
        dual = self.generate_dual(name, current_code, mentor_advice)
        if not dual:
            entry = {
                'gen': self.generation, 'func': name, 'result': 'gen_failed',
                'accepted': False, 'time': datetime.now().strftime('%H:%M:%S'),
            }
            self.history.append(entry)
            return entry

        # 沙箱测试
        inputs = [t[0] for t in tests]
        expected = [t[1] for t in tests]
        dual_ns = {}
        try:
            exec(dual, dual_ns)
            func = dual_ns.get(name)
            passed = sum(1 for (inp, exp) in zip(inputs, expected)
                        if func(*inp) == exp)
            dual_cc = self.analyzer.cyclomatic_complexity(dual)
        except Exception as e:
            passed = 0
            dual_cc = 999

        test_result = {
            'orig_cc': orig_cc, 'dual_cc': dual_cc,
            'orig_loc': len(current_code.split('\n')),
            'dual_loc': len(dual.split('\n')),
            'passed': passed, 'total': len(tests),
        }

        # 裁判
        judgment = self.judge_evolution(name, current_code, dual, test_result)

        # 记录
        entry = {
            'gen': self.generation, 'func': name,
            'orig_cc': orig_cc, 'dual_cc': dual_cc,
            'passed': passed, 'total': len(tests),
            'accepted': judgment.get('accept', False),
            'confidence': judgment.get('confidence', 0),
            'reason': judgment.get('reason', '')[:100],
            'time': datetime.now().strftime('%H:%M:%S'),
        }
        self.history.append(entry)

        if judgment.get('accept', False):
            self.accepted += 1
            self.current_code[name] = dual  # 采纳!
            print(f"[Gen{self.generation}] ✅ ACCEPT {name}: CC{orig_cc}->{dual_cc}")
        else:
            self.rejected += 1
            suggestion = judgment.get('suggestion', '')
            if suggestion:
                self.mentor_insights.append(suggestion)
            print(f"[Gen{self.generation}] ❌ REJECT {name}: CC{orig_cc}->{dual_cc} ({judgment.get('reason','?')[:50]})")

        # 定期导师分析 (仅 LLM 可用时)
        if (self.llm_available and self.rejected > 0 and
                self.rejected % 3 == 0):
            recent_fails = [h for h in self.history[-10:] if not h.get('accepted')]
            advice = self.mentor_analyze(recent_fails)
            print(f"[Mentor] {advice[:100]}")

        return entry

    def stats(self) -> Dict:
        """进化统计摘要"""
        return {
            "generation": self.generation,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "fallback_used": self.fallback_used,
            "pool_size": len(self.func_pool),
            "llm_available": self.llm_available,
            "best_versions": {name: self.current_code.get(name) is not None
                              for name, _, _ in self.func_pool},
        }

    def get_state(self) -> Dict:
        return {
            'generation': self.generation,
            'accepted': self.accepted,
            'rejected': self.rejected,
            'accept_rate': round(self.accepted / max(1, self.generation) * 100, 1),
            'history': self.history[-20:],
            'mentor_insights': self.mentor_insights[-5:],
            'current_best': {
                name: {'cc': self.analyzer.cyclomatic_complexity(code)}
                for name, code in list(self.current_code.items())[:5]
            },
        }


# ═══════════════════════════════════════════════════════════════════
# 监控服务器 (纯数据推送, 零交互)
# ═══════════════════════════════════════════════════════════════════

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>🧬 DAS-AGI 全自动进化</title>
<style>
:root{--bg:#0a0a14;--card:#12122a;--border:#2a2a4a;--text:#e0e0ff;--dim:#6060a0;--acc:#7c7cff;--grn:#4aff8b;--red:#ff4a6a;--org:#ffa040}
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:-apple-system,monospace;background:var(--bg);color:var(--text);padding:16px}
.header{text-align:center;padding:20px;background:var(--card);border:1px solid var(--border);border-radius:12px;margin-bottom:16px}
.header h1{font-size:22px;color:var(--acc)} .sub{font-size:11px;color:var(--dim)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin-bottom:12px}
.card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px}
.card-title{font-size:11px;color:var(--dim);text-transform:uppercase;letter-spacing:1px;margin-bottom:10px}
.big{font-size:32px;font-weight:700}.big.grn{color:var(--grn)}.big.org{color:var(--org)}.big.acc{color:var(--acc)}
.pbar{height:8px;background:var(--border);border-radius:4px;overflow:hidden}.pfill{height:100%;background:linear-gradient(90deg,var(--acc),var(--grn));border-radius:4px}
.list{max-height:350px;overflow-y:auto}.item{display:flex;align-items:center;gap:8px;padding:5px 0;border-bottom:1px solid var(--border);font-size:11px}
.item:last-child{border:none}.name{flex:1}.stat{color:var(--dim);min-width:70px;text-align:right}
.acc{color:var(--grn)}.rej{color:var(--red)}.mentor{color:var(--org)}
.status-bar{display:flex;gap:4px;margin-top:6px}.dot{width:8px;height:8px;border-radius:50%}.dot.on{background:var(--grn);animation:pulse 2s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.3}}
.insight{font-size:10px;color:var(--org);padding:4px 8px;background:rgba(255,160,64,.1);border-radius:6px;margin-top:6px}
.rf{text-align:center;font-size:10px;color:var(--dim);margin-top:12px}
</style>
</head>
<body>
<div class="header">
  <h1>🧬 DAS-AGI 全自动进化引擎</h1>
  <div class="sub">零人工干预 · DeepSeek 裁判+导师 · 自主进化</div>
  <div class="status-bar" style="justify-content:center;margin-top:8px">
    <div class="dot on"></div><span style="font-size:10px;color:var(--dim);margin:0 8px">运行中 · 第 <b id="gen" style="color:var(--acc)">-</b> 代</span><div class="dot on"></div>
  </div>
</div>

<div class="grid">
  <div class="card">
    <div class="card-title">✅ 采纳率</div>
    <div class="big grn" id="rate">-%</div>
    <div class="pbar"><div class="pfill" id="bar" style="width:0%"></div></div>
    <div style="font-size:10px;color:var(--dim);margin-top:4px"><span id="acc">-</span>采纳 / <span id="rej">-</span>拒绝</div>
  </div>
  <div class="card">
    <div class="card-title">🧠 进化导师</div>
    <div id="insights" style="font-size:10px;color:var(--dim)">等待分析...</div>
  </div>
  <div class="card">
    <div class="card-title">📊 当前最优</div>
    <div id="best" style="font-size:10px;color:var(--dim)">...</div>
  </div>
</div>

<div class="card">
  <div class="card-title">📜 进化历史 (实时)</div>
  <div class="list" id="history"><div style="color:var(--dim);text-align:center">开始进化...</div></div>
</div>

<div class="rf">🔄 每3秒自动刷新 · 完全自主 · 零人工审批</div>

<script>
async function poll(){
  try{
    const r=await fetch('/api/state');const d=await r.json();
    document.getElementById('gen').textContent=d.generation;
    document.getElementById('rate').textContent=d.accept_rate+'%';
    document.getElementById('bar').style.width=d.accept_rate+'%';
    document.getElementById('acc').textContent=d.accepted;
    document.getElementById('rej').textContent=d.rejected;

    const ins=document.getElementById('insights');
    ins.innerHTML=(d.mentor_insights||[]).slice(-3).map(s=>'<div class="insight">💡 '+s+'</div>').join('')||'等待分析...';

    const best=document.getElementById('best');
    const cb=d.current_best||{};
    best.innerHTML=Object.entries(cb).slice(0,5).map(([n,v])=>'<div style="margin:2px 0">'+n+': CC='+v.cc+'</div>').join('')||'...';

    const hist=document.getElementById('history');
    const hh=d.history||[];
    hist.innerHTML=hh.length?hh.slice().reverse().map(h=>{
      const icon=h.accepted?'✅':'❌';
      const cls=h.accepted?'acc':'rej';
      return '<div class="item"><span>'+icon+'</span><span class="name">#'+h.gen+' '+h.func+'</span><span class="stat '+cls+'">CC'+h.orig_cc+'→'+h.dual_cc+'</span><span class="stat">'+h.passed+'/'+h.total+'</span></div>';
    }).join(''):'<div style="color:var(--dim);text-align:center">开始进化...</div>';
  }catch(e){}
}
poll();setInterval(poll,3000);
</script>
</body>
</html>"""


class AutoEvoHandler(http.server.BaseHTTPRequestHandler):
    engine: AutoEvolutionEngine = None

    def do_GET(self):
        if self.path == '/api/state':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            state = self.engine.get_state() if self.engine else {}
            self.wfile.write(json.dumps(state, ensure_ascii=False, default=str).encode())
        elif self.path == '/':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(DASHBOARD_HTML.encode())
        else:
            self.send_error(404)
    def log_message(self, *a): pass


def main():
    import webbrowser

    engine = AutoEvolutionEngine()
    AutoEvoHandler.engine = engine

    server = http.server.HTTPServer(('127.0.0.1', PORT), AutoEvoHandler)
    server.allow_reuse_address = True
    threading.Timer(1.5, lambda: webbrowser.open(f'http://127.0.0.1:{PORT}')).start()

    print(f"""
╔══════════════════════════════════════════════════════════════╗
║  🧬 DAS-AGI 全自动进化引擎 v4 — 零人工干预                    ║
║                                                            ║
║  🌐 http://127.0.0.1:{PORT}                                    ║
║                                                            ║
║  DeepSeek 角色:                                             ║
║    🎨 代码生成者 — 生成对偶实现                              ║
║    ⚖️  进化裁判 — 评估质量+决定采纳/拒绝                      ║
║    🧠 进化导师 — 分析失败+指导下一轮                          ║
║                                                            ║
║  进化频率: 每30秒                                           ║
║  审批模式: 完全自动 (DeepSeek判定)                           ║
║  Press Ctrl+C to stop                                      ║
╚══════════════════════════════════════════════════════════════╝
""")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n停止进化引擎...")
        server.shutdown()


if __name__ == '__main__':
    main()
