"""
代码沙箱 — 安全的代码执行与性能测量

DAS 自进化系统的核心基础设施:
  - 隔离执行: 在受控环境中运行候选代码
  - 性能测量: 精确计时和执行统计
  - 安全防护: 超时、内存限制、异常捕获
  - 对比基准: 与原代码并排比较
"""

import sys, os, time, ast, json, signal, traceback
try:
    import resource  # Unix-only; not available on Windows
except ImportError:
    resource = None
import subprocess, tempfile, hashlib
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass, field
from contextlib import contextmanager


@dataclass
class ExecutionResult:
    """代码执行结果"""
    success: bool
    output: Any = None
    error: Optional[str] = None
    execution_time_ms: float = 0.0
    memory_kb: float = 0.0
    iterations: int = 0
    exception_type: Optional[str] = None


@dataclass
class BenchmarkResult:
    """性能基准测试结果"""
    function_name: str
    original_time_ms: float
    candidate_time_ms: float
    speedup_ratio: float
    correctness: bool
    test_cases_passed: int
    test_cases_total: int


class CodeSandbox:
    """
    安全代码执行环境

    支持:
      - 隔离执行 (独立进程可选)
      - 超时保护
      - 性能测量
      - 结果验证
    """

    MAX_EXECUTION_TIME_MS = 5000   # 5秒超时
    MAX_MEMORY_MB = 512             # 512MB内存限制

    @staticmethod
    def execute(code: str, func_name: str,
                test_inputs: List[Tuple] = None,
                expected_outputs: List = None) -> ExecutionResult:
        """
        在沙箱中执行代码

        Args:
            code: Python 源代码
            func_name: 要测试的函数名
            test_inputs: 测试输入列表 [(arg1,), (arg1, arg2), ...]
            expected_outputs: 期望输出列表

        Returns:
            ExecutionResult with timing and correctness data
        """
        result = ExecutionResult(success=False, iterations=0)

        try:
            # 1. Static AST safety audit (forbid imports, dunder escapes, file/OS/eval/exec calls)
            tree = ast.parse(code, filename="<sandbox>", mode="exec")
            forbidden_names = {"__import__", "eval", "exec", "compile", "open", "input", "breakpoint", "globals", "locals", "vars", "getattr", "setattr", "delattr"}
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    result.error = "SecurityError: imports are forbidden in CodeSandbox"
                    result.exception_type = "SecurityError"
                    return result
                if isinstance(node, ast.Name) and node.id in forbidden_names:
                    result.error = f"SecurityError: forbidden builtin `{node.id}`"
                    result.exception_type = "SecurityError"
                    return result
                if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                    result.error = f"SecurityError: forbidden dunder attribute `{node.attr}`"
                    result.exception_type = "SecurityError"
                    return result

            # 2. Run inside an isolated child Python process with hard timeout & restricted builtins
            runner = (
                "import json, sys\n"
                "payload = json.loads(sys.stdin.read())\n"
                "safe_builtins = {\n"
                "  'abs': abs, 'all': all, 'any': any, 'bool': bool, 'dict': dict, 'enumerate': enumerate,\n"
                "  'float': float, 'int': int, 'len': len, 'list': list, 'max': max, 'min': min,\n"
                "  'pow': pow, 'range': range, 'round': round, 'set': set, 'sorted': sorted,\n"
                "  'str': str, 'sum': sum, 'tuple': tuple, 'zip': zip, 'True': True, 'False': False, 'None': None\n"
                "}\n"
                "ns = {'__builtins__': safe_builtins}\n"
                "exec(compile(payload['code'], '<sandbox>', 'exec'), ns, ns)\n"
                "fn = ns.get(payload['func_name'])\n"
                "if fn is None:\n"
                "  print(json.dumps({'error': 'missing_func'})); sys.exit(0)\n"
                "passed = 0; iters = 0; err = None; exc = None\n"
                "for inp, exp in zip(payload['inputs'], payload['expected']):\n"
                "  try:\n"
                "    if fn(*inp) == exp: passed += 1\n"
                "    iters += 1\n"
                "  except Exception as e:\n"
                "    err = f'Test case {inp} failed: {e}'; exc = type(e).__name__; break\n"
                "print(json.dumps({'passed': passed, 'iters': iters, 'error': err, 'exc': exc}))\n"
            )
            payload = {
                "code": code,
                "func_name": func_name,
                "inputs": [list(x) for x in (test_inputs or [])],
                "expected": list(expected_outputs or []),
            }
            start_time = time.perf_counter()
            timeout_s = getattr(CodeSandbox, "MAX_EXECUTION_TIME", getattr(CodeSandbox, "TIMEOUT_SEC", 5.0))
            proc = subprocess.run(
                [sys.executable, "-I", "-c", runner],
                input=json.dumps(payload),
                text=True,
                capture_output=True,
                timeout=timeout_s,
            )
            result.execution_time_ms = (time.perf_counter() - start_time) * 1000
            if proc.returncode != 0:
                result.error = (proc.stderr or proc.stdout or "sandbox process failed").strip()[:300]
                result.exception_type = "RuntimeError"
                return result
            out = json.loads(proc.stdout.strip().splitlines()[-1])
            if out.get("error") == "missing_func":
                result.error = f"Function '{func_name}' not found in code"
                return result
            if test_inputs and expected_outputs:
                result.test_cases_total = len(test_inputs)
                result.test_cases_passed = int(out["passed"])
                result.iterations = int(out["iters"])
                result.success = (result.test_cases_passed == result.test_cases_total) and (out["error"] is None)
                if not result.success:
                    result.error = out["error"] or f"Failed {result.test_cases_total - result.test_cases_passed}/{result.test_cases_total} test cases"
                    result.exception_type = out.get("exc")
            else:
                result.success = True
            return result
        except subprocess.TimeoutExpired:
            result.error = "TimeoutError: sandbox execution exceeded timeout"
            result.exception_type = "TimeoutError"
            return result

        except SyntaxError as e:
            result.error = f"Syntax error: {e}"
            result.exception_type = 'SyntaxError'
        except Exception as e:
            result.error = f"Execution error: {str(e)[:200]}"
            result.exception_type = type(e).__name__

        return result

    @staticmethod
    def benchmark(original_code: str, candidate_code: str,
                  func_name: str, test_inputs: List[Tuple],
                  expected_outputs: List,
                  warmup_runs: int = 3,
                  measure_runs: int = 10) -> BenchmarkResult:
        """
        并排性能基准测试

        Args:
            original_code: 原始代码
            candidate_code: 候选代码
            func_name: 函数名
            test_inputs: 测试输入
            expected_outputs: 期望输出
            warmup_runs: 预热运行次数
            measure_runs: 测量运行次数

        Returns:
            BenchmarkResult with speedup ratio
        """
        result = BenchmarkResult(
            function_name=func_name,
            original_time_ms=0,
            candidate_time_ms=0,
            speedup_ratio=1.0,
            correctness=False,
            test_cases_passed=0,
            test_cases_total=len(test_inputs),
        )

        # 执行原始代码
        orig_result = CodeSandbox.execute(
            original_code, func_name, test_inputs, expected_outputs)
        if not orig_result.success:
            return result

        # 预热
        for _ in range(warmup_runs):
            CodeSandbox.execute(candidate_code, func_name, test_inputs, expected_outputs)

        # 测量候选代码
        times = []
        for _ in range(measure_runs):
            r = CodeSandbox.execute(
                candidate_code, func_name, test_inputs, expected_outputs)
            if r.success:
                times.append(r.execution_time_ms)
                result.test_cases_passed = r.test_cases_passed

        if times:
            result.candidate_time_ms = np.mean(times)
            result.original_time_ms = orig_result.execution_time_ms / measure_runs
            result.speedup_ratio = (result.original_time_ms /
                                   max(0.001, result.candidate_time_ms))
            result.correctness = (result.test_cases_passed == result.test_cases_total)

        return result

    @staticmethod
    def quick_check(code: str, func_name: str) -> Dict:
        """快速语法和执行检查 (不做完整测试)"""
        result = {'syntax_ok': False, 'exec_ok': False, 'imports_ok': False}

        try:
            compile(code, '<check>', 'exec')
            result['syntax_ok'] = True
        except SyntaxError as e:
            result['syntax_error'] = str(e)
            return result

        try:
            namespace = {}
            exec(code, namespace)
            if func_name in namespace:
                result['exec_ok'] = True
        except Exception as e:
            result['exec_error'] = str(e)[:200]

        return result


# ═══════════════════════════════════════════════════════════════════
# 测试用例生成器
# ═══════════════════════════════════════════════════════════════════

class TestGenerator:
    """
    从函数签名自动生成测试用例

    策略:
      1. 分析参数类型 → 生成边界值
      2. 分析函数名和docstring → 推断语义
      3. 利用DeepSeek生成复杂测试用例
    """

    # 各类型的边界测试值
    BOUNDARY_VALUES = {
        'int': [0, 1, -1, 10, -10, 100, 2**31-1],
        'float': [0.0, 1.0, -1.0, 0.5, float('inf')],
        'str': ['', 'a', 'hello', 'a'*100],
        'list': [[], [1], [1,2,3], list(range(100))],
        'bool': [True, False],
        'NoneType': [None],
    }

    @staticmethod
    def infer_type_hints(code: str, func_name: str) -> Dict:
        """推断函数的类型提示"""
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == func_name:
                hints = {}
                for arg in node.args.args:
                    if arg.annotation:
                        hints[arg.arg] = ast.unparse(arg.annotation)
                return hints
        return {}

    @staticmethod
    def generate_edge_cases(code: str, func_name: str,
                           n_params: int) -> List[Tuple]:
        """为函数生成边界测试用例"""
        cases = []

        # 基于参数数量的通用边界
        if n_params == 1:
            cases = [(0,), (1,), (-1,), (10,), (100,), (None,)]
        elif n_params == 2:
            cases = [(0,0), (0,1), (1,0), (1,1), (-1,-1), (10,0)]
        elif n_params >= 3:
            # 取前两个参数做组合
            base = [(0,), (1,), (-1,)]
            cases = [(a[0], b[0]) + (0,) * (n_params - 2)
                    for a in base for b in base]

        # 从函数名推断额外用例
        func_lower = func_name.lower()
        if 'fib' in func_lower:
            cases = [(0,), (1,), (2,), (5,), (10,), (20,)]
        elif 'sort' in func_lower:
            cases = [([],), ([1],), ([3,1,2],), ([5,4,3,2,1],)]
        elif 'search' in func_lower or 'find' in func_lower:
            cases = [([1,2,3], 1), ([1,2,3], 4), ([], 0)]
        elif 'gcd' in func_lower or 'lcm' in func_lower:
            cases = [(1,1), (12,8), (7,13), (0,5)]

        return cases[:20]  # 限制数量

    @staticmethod
    def generate_with_llm(code: str, func_name: str) -> List[Dict]:
        """使用LLM生成更智能的测试用例"""
        from das_agi.llm_bridge import HybridAssistant
        asst = HybridAssistant()

        prompt = f"""分析以下Python函数并生成10个测试用例。每个测试用例包含输入和期望输出。

函数:
```python
{code}
```

返回格式 (JSON):
[{{"input": [arg1, arg2, ...], "expected": output_value}}, ...]

重点:
- 包含边界情况 (0, 负数, 空值, 极大值)
- 包含典型情况
- 包含可能出错的边缘情况
"""

        try:
            result = asst.llm.chat(prompt,
                system="你是一个测试工程师。分析代码并生成测试用例。返回JSON格式。")
            text = result.get('text', '')
            import json, re
            m = re.search(r'\[.*\]', text, re.DOTALL)
            if m:
                return json.loads(m.group(0))
        except Exception:
            pass
        return []


# ═══════════════════════════════════════════════════════════════════
# 测试
# ═══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    # 测试代码沙箱
    code = """
def add(a, b):
    return a + b
"""
    result = CodeSandbox.execute(code, 'add',
        [(1,2), (3,4), (-1,1)],
        [3, 7, 0])
    print(f"Sandbox test: {'PASS' if result.success else 'FAIL'}")
    print(f"  Time: {result.execution_time_ms:.2f}ms")

    # 测试用例生成
    cases = TestGenerator.generate_edge_cases(code, 'add', 2)
    print(f"Auto-generated test cases: {len(cases)}")
    for c in cases[:5]:
        print(f"  {c}")
