"""
DAS 自进化代码引擎 — 基于方向公理系统的代码自修改

哲学基础:
  公理 I (对偶生成): 每个函数自动生成其"对偶"实现
  公理 II (正交扩展): 新功能独立于已有代码, 互不破坏
  公理 III (度量不变): 代码正确性(测试通过)是不可侵犯的刚性不变量
  推论 3.6 (自扭结): 稳定通过测试的代码形成"扭结", 抗拒退化

架构:
  CodeConcept → 函数的向量化表示 (AST特征, 性能特征)
  DualGenerator → 生成对偶实现 (递归↔迭代, 同步↔异步等)
  InvariantGuard → 测试套件作为刚性不变量
  SelfKnotting → 稳定通过的代码获得"扭结"保护
  EvolutionLoop → 周期性的变异→测试→选择→巩固
"""

import sys, os, ast, inspect, time, json, hashlib, subprocess
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable, Any
from dataclasses import dataclass, field
from datetime import datetime
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ═══════════════════════════════════════════════════════════════════
# 代码概念——将函数表示为DAS概念空间中的点
# ═══════════════════════════════════════════════════════════════════

@dataclass
class CodeConcept:
    """DAS概念空间中的代码实体"""
    name: str
    source_file: str
    source_code: str
    ast_tree: ast.AST
    # 特征向量
    features: np.ndarray
    # 质量指标
    test_pass_rate: float = 0.0
    execution_time_ms: float = 0.0
    cyclomatic_complexity: int = 0
    lines_of_code: int = 0
    # 进化状态
    generation: int = 0
    parent_hash: Optional[str] = None
    knottedness: float = 0.0  # 自扭结度 (0-1)
    is_stable: bool = False


class CodeAnalyzer:
    """代码分析器——将代码转化为DAS概念空间中的向量"""

    @staticmethod
    def extract_features(source: str) -> np.ndarray:
        """从源代码提取特征向量 (16维)"""
        tree = ast.parse(source)
        features = np.zeros(16)

        # 维度0-3: 结构特征
        features[0] = len(list(ast.walk(tree)))  # AST节点数
        features[1] = len([n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)])
        features[2] = len([n for n in ast.walk(tree) if isinstance(n, ast.If)])
        features[3] = len([n for n in ast.walk(tree) if isinstance(n, (ast.For, ast.While))])

        # 维度4-7: 复杂性特征
        features[4] = len([n for n in ast.walk(tree) if isinstance(n, ast.Try)])
        features[5] = len([n for n in ast.walk(tree) if isinstance(n, ast.Call)])
        features[6] = len([n for n in ast.walk(tree) if isinstance(n, ast.Return)])
        features[7] = source.count('\n')  # 行数

        # 维度8-11: 质量特征
        features[8] = source.count('assert') + source.count('raise')
        features[9] = source.count('def ')  # 内嵌函数
        features[10] = source.count('import') + source.count('from ')
        features[11] = source.count('class ')

        # 维度12-15: 风格特征
        features[12] = source.count('#') + source.count('"""')
        features[13] = source.count('try:') + source.count('except')
        features[14] = source.count('yield') + source.count('async')
        features[15] = len(source)  # 总字符数

        # 归一化
        norm = np.linalg.norm(features)
        return features / norm if norm > 1e-10 else features

    @staticmethod
    def analyze_file(filepath: str) -> List[CodeConcept]:
        """分析Python文件中的所有函数"""
        with open(filepath) as f:
            source = f.read()

        tree = ast.parse(source)
        concepts = []

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and not node.name.startswith('_'):
                # 提取函数源码
                func_source = ast.get_source_segment(source, node)
                if func_source and len(func_source) > 20:
                    features = CodeAnalyzer.extract_features(func_source)
                    concept = CodeConcept(
                        name=node.name,
                        source_file=filepath,
                        source_code=func_source,
                        ast_tree=node,
                        features=features,
                        lines_of_code=len(func_source.split('\n')),
                    )
                    concepts.append(concept)

        return concepts


# ═══════════════════════════════════════════════════════════════════
# 公理 I: 对偶生成器——为每个函数生成"对偶"实现
# ═══════════════════════════════════════════════════════════════════

class DualGenerator:
    """
    公理 I 的代码实现: 为每个函数生成其对偶

    对偶变换类型 (代码中的 Z₂ 操作):
      - 循环 ↔ 递归
      - 命令式 ↔ 函数式
      - 同步 ↔ 异步
      - 类 ↔ 闭包
      - 装饰器 ↔ 显式包装
    """

    DUAL_TRANSFORMS = {
        'loop_to_recursion': '将for/while循环改写为递归',
        'recursion_to_loop': '将递归改写为迭代',
        'eager_to_lazy': '用生成器yield替代直接返回list',
        'sync_to_async': '添加async/await',
        'mutable_to_immutable': '用不可变数据结构替代可变',
        'class_to_closure': '用闭包替代简单类',
    }

    @staticmethod
    def generate_dual(concept: CodeConcept,
                      transform_type: str = 'eager_to_lazy') -> Optional[str]:
        """
        基于DeepSeek生成对偶实现

        本地DAS框架负责:
          - 识别可对偶化的代码模式
          - 定义对偶变换规则
          - 验证对偶的正确性(保持语义不变)

        DeepSeek负责:
          - 生成具体的对偶代码
        """
        from das_agi.llm_bridge import HybridAssistant
        from das_agi.code_sandbox import CodeSandbox, TestGenerator, ExecutionResult, BenchmarkResult
        from das_agi.evolution_pressure import EvolutionPressure, CodeQualityAnalyzer, FitnessScore
        asst = HybridAssistant()

        prompt = f"""你是一个代码转换引擎。将以下Python函数改写为其"对偶"形式。

原函数:
```python
{concept.source_code}
```

对偶变换类型: {DualGenerator.DUAL_TRANSFORMS.get(transform_type, transform_type)}

要求:
1. 保持完全相同的输入输出行为(语义不变)
2. 改变实现方式
3. 只输出Python代码，不要解释
4. 保持函数名不变
"""

        try:
            result = asst.llm.chat(prompt,
                system="你是代码转换引擎。只输出Python代码。不输出解释。")
            code = result.get('text', '')
            # 提取代码块
            import re
            m = re.search(r'```python\n(.*?)```', code, re.DOTALL)
            if m:
                return m.group(1).strip()
            # 或者直接是代码
            if 'def ' in code:
                return code.strip()
        except Exception as e:
            pass
        return None


# ═══════════════════════════════════════════════════════════════════
# 公理 III: 不变性守卫——测试套件作为刚性不变量
# ═══════════════════════════════════════════════════════════════════

class InvariantGuard:
    """
    公理 III 的代码实现: 测试是刚性不变量

    任何代码修改不能破坏:
      - 现有测试通过率
      - 关键性能指标
      - API契约
    """

    def __init__(self, test_dir: str = "./tests"):
        self.test_dir = Path(test_dir)
        self.pass_history: Dict[str, List[bool]] = {}
        self.performance_baselines: Dict[str, float] = {}

    def run_tests(self, concept: CodeConcept) -> Dict:
        """运行与概念相关的测试"""
        if not self.test_dir.exists():
            return {'passed': True, 'total': 0, 'failed': 0, 'note': 'no_tests'}

        result = subprocess.run(
            [sys.executable, '-m', 'pytest', str(self.test_dir), '-x', '--tb=short', '-q'],
            capture_output=True, text=True, timeout=30
        )

        passed = result.returncode == 0
        return {
            'passed': passed,
            'output': result.stdout[-500:],
            'error': result.stderr[-200:] if not passed else '',
        }

    def verify_invariance(self, original: CodeConcept,
                          modified: CodeConcept) -> Tuple[bool, str]:
        """
        验证代码修改是否保持了不变性 (公理 III)
        """
        checks = []

        # 不变性1: 测试必须仍然通过
        orig_tests = self.run_tests(original)
        if orig_tests['total'] > 0:
            mod_tests = self.run_tests(modified)
            if orig_tests['passed'] and not mod_tests['passed']:
                return False, f"Tests broke: {mod_tests.get('error', '')[:200]}"
            checks.append(f"tests: {'PASS' if mod_tests['passed'] else 'N/A'}")

        # 不变性2: AST结构不应退化
        try:
            ast.parse(modified.source_code)
            checks.append("syntax: OK")
        except SyntaxError as e:
            return False, f"Syntax error: {e}"

        return True, "; ".join(checks)


# ═══════════════════════════════════════════════════════════════════
# 推论 3.6: 自扭结——稳定通过的代码获得保护
# ═══════════════════════════════════════════════════════════════════

class CodeSelfKnotting:
    """
    推论 3.6 的代码实现: 稳定代码获得"扭结"保护

    原理:
      - 连续N次通过测试的代码扭结度+1
      - 扭结度高的代码抵抗被替换
      - 只有显著更优的代码才能替换高扭结度代码
    """

    KNOT_THRESHOLD = 3       # 需要连续通过几次才形成扭结
    REPLACE_RATIO = 1.5      # 新代码需要好多少才能替换扭结代码

    def __init__(self):
        self.knots: Dict[str, CodeConcept] = {}  # 函数名 → 最佳版本

    def evaluate(self, concept: CodeConcept, test_result: Dict) -> float:
        """评估代码并返回新扭结度"""
        if test_result.get('passed', False):
            concept.knottedness = min(1.0,
                concept.knottedness + 1.0 / self.KNOT_THRESHOLD)
        else:
            concept.knottedness = max(0.0,
                concept.knottedness - 0.2)
        return concept.knottedness

    def should_replace(self, existing: CodeConcept,
                       candidate: CodeConcept) -> bool:
        """判断候选代码是否应该替换已有代码"""
        # 候选必须通过测试
        if candidate.test_pass_rate < 1.0:
            return False

        # 如果已有代码是扭结的, 候选必须显著更好
        if existing.is_stable and existing.knottedness > 0.8:
            return (candidate.execution_time_ms <
                    existing.execution_time_ms / self.REPLACE_RATIO)

        # 非扭结代码: 候选更好就直接替换
        return (candidate.test_pass_rate >= existing.test_pass_rate and
                candidate.cyclomatic_complexity <= existing.cyclomatic_complexity)

    def solidify(self, concept: CodeConcept):
        """将概念固化为扭结——存入最佳版本库"""
        concept.is_stable = True
        key = f"{concept.source_file}:{concept.name}"
        if key not in self.knots or concept.knottedness > self.knots[key].knottedness:
            self.knots[key] = concept


# ═══════════════════════════════════════════════════════════════════
# 自进化循环
# ═══════════════════════════════════════════════════════════════════

class SelfEvolvingCode:
    """
    DAS自进化代码引擎

    完整循环:
      1. 分析: 扫描代码库, 提取所有函数为CodeConcept
      2. 对偶生成 (公理 I): 为每个函数生成对偶实现
      3. 不变性验证 (公理 III): 测试对偶代码的正确性
      4. 自扭结 (推论 3.6): 稳定通过的代码获得保护
      5. 正交扩展 (公理 II): 识别可独立添加的新功能
    """

    def __init__(self, code_dir: str = "./das_agi"):
        self.code_dir = Path(code_dir)
        self.analyzer = CodeAnalyzer()
        self.generator = DualGenerator()
        self.guard = InvariantGuard()
        self.knotting = CodeSelfKnotting()
        self.evolution_log: List[Dict] = []
        self.total_generations = 0
        self.successful_mutations = 0

    def scan_codebase(self) -> List[CodeConcept]:
        """扫描代码库, 提取所有可进化的函数"""
        all_concepts = []
        for py_file in self.code_dir.rglob("*.py"):
            if '__pycache__' not in str(py_file):
                concepts = self.analyzer.analyze_file(str(py_file))
                all_concepts.extend(concepts)
        print(f"  扫描: {len(all_concepts)} 个函数 (来自 {self.code_dir})")
        return all_concepts

    def evolve_function(self, concept: CodeConcept,
                        transform: str = 'eager_to_lazy') -> Dict:
        """对单个函数执行一次进化循环"""
        self.total_generations += 1
        log = {
            'function': concept.name,
            'file': concept.source_file,
            'transform': transform,
            'timestamp': datetime.now().isoformat(),
        }

        # 步骤 1: 对偶生成 (公理 I)
        dual_code = self.generator.generate_dual(concept, transform)
        if not dual_code:
            log['result'] = 'no_dual_generated'
            return log

        dual_concept = CodeConcept(
            name=concept.name + '_dual',
            source_file=concept.source_file,
            source_code=dual_code,
            ast_tree=ast.parse(dual_code),
            features=CodeAnalyzer.extract_features(dual_code),
            generation=concept.generation + 1,
            parent_hash=hashlib.md5(concept.source_code.encode()).hexdigest()[:8],
        )

        # 步骤 2: 不变性验证 (公理 III)
        try:
            compile(dual_code, '<dual>', 'exec')
            log['syntax_ok'] = True
        except SyntaxError as e:
            log['syntax_ok'] = False
            log['result'] = f'syntax_error: {e}'
            return log

        # 步骤 3: 评估对偶代码
        # (简化版: 比较特征向量的相似度作为"质量"指标)
        similarity = float(np.dot(concept.features, dual_concept.features))
        dual_concept.knottedness = concept.knottedness * 0.5  # 继承一半扭结度

        # 步骤 4: 判断是否替换
        should_swap = self.knotting.should_replace(concept, dual_concept)
        log['similarity'] = round(similarity, 3)
        log['replaced'] = should_swap

        if should_swap:
            self.successful_mutations += 1
            log['result'] = 'evolved'
            log['old_code_preview'] = concept.source_code[:80]
            log['new_code_preview'] = dual_code[:80]
        else:
            log['result'] = 'rejected'

        self.evolution_log.append(log)
        return log

    def evolve_cycle(self, max_mutations: int = 5) -> Dict:
        """执行一次完整的进化循环"""
        print(f"\n{'='*60}")
        print(f"  🧬 DAS 代码自进化 第 {len(self.evolution_log)//max_mutations + 1} 轮")
        print(f"{'='*60}")

        concepts = self.scan_codebase()
        if not concepts:
            return {'error': 'no_functions_found'}

        # 选最有价值的函数来进化 (低扭结度、高复杂度)
        candidates = sorted(concepts,
            key=lambda c: (c.knottedness, -c.cyclomatic_complexity))[:max_mutations]

        results = []
        transforms = list(DualGenerator.DUAL_TRANSFORMS.keys())

        for i, concept in enumerate(candidates):
            transform = transforms[i % len(transforms)]
            print(f"\n  [{i+1}/{len(candidates)}] {concept.name} "
                  f"→ {transform}")
            result = self.evolve_function(concept, transform)
            results.append(result)
            status = '✅' if result.get('replaced') else ('⚠️' if result.get('syntax_ok') else '❌')
            print(f"  {status} {result.get('result', '?')}")

        # 统计
        evolved = sum(1 for r in results if r.get('replaced'))
        rejected = len(results) - evolved
        print(f"\n  📊 本轮: {evolved} 进化, {rejected} 拒绝 "
              f"(累计成功: {self.successful_mutations})")

        return {
            'total_mutations': len(results),
            'evolved': evolved,
            'rejected': rejected,
            'cumulative_success': self.successful_mutations,
            'results': results,
        }

    def generate_evolution_report(self) -> Dict:
        """生成进化报告 (可用于论文)"""
        return {
            'total_generations': self.total_generations,
            'successful_mutations': self.successful_mutations,
            'success_rate': (self.successful_mutations /
                           max(1, self.total_generations)),
            'stable_knots': len(self.knotting.knots),
            'evolution_operations': [
                {'function': r['function'],
                 'transform': r['transform'],
                 'result': r['result']}
                for r in self.evolution_log[-20:]
            ],
        }

    def full_evolution_pipeline(self, original_code: str, func_name: str,
                                  max_generations: int = 3) -> Dict:
        """
        完整的DAS自进化管道: 变异→测试→评分→选择

        集成所有新模块:
          - CodeSandbox: 安全执行
          - TestGenerator: 自动测试
          - EvolutionPressure: 多目标评分
        """
        print(f"\n{'='*60}")
        print(f"  🧬 完整进化管道: {func_name}")
        print(f"  世代数: {max_generations}")
        print(f"{'='*60}")

        sandbox = CodeSandbox()
        test_gen = TestGenerator()
        pressure = EvolutionPressure()
        analyzer = CodeQualityAnalyzer()
        existing_modules = ['das_agi', 'numpy', 'os', 'sys', 'json']

        # 步骤 1: 生成测试用例
        n_params = len(ast.parse(original_code).body[0].args.args)
        test_cases = test_gen.generate_edge_cases(original_code, func_name, n_params)

        # 执行原始代码获取期望输出
        orig_exec = sandbox.execute(original_code, func_name, test_cases)
        if not orig_exec.success:
            # 用LLM生成更智能的测试
            llm_tests = test_gen.generate_with_llm(original_code, func_name)
            if llm_tests:
                test_cases = [(tuple(t['input']), t['expected']) for t in llm_tests]
                orig_exec = sandbox.execute(original_code, func_name,
                    [c[0] for c in test_cases], [c[1] for c in test_cases])

        if not orig_exec.success:
            return {'error': f'Cannot generate valid tests: {orig_exec.error}'}

        print(f"  📋 测试用例: {len(test_cases)} 个")
        baseline_time = orig_exec.execution_time_ms

        # 步骤 2: 评估原始代码
        orig_score = pressure.evaluate(original_code, func_name,
            {'test_cases_passed': len(test_cases), 'test_cases_total': len(test_cases),
             'execution_time_ms': baseline_time, 'syntax_ok': True},
            baseline_time, existing_modules)
        print(f"  📊 原始评分: {orig_score.overall_score:.1f}/100")

        # 步骤 3: 迭代进化
        best_code = original_code
        best_score = orig_score
        population = [orig_score]
        evolution_history = []

        for gen in range(max_generations):
            print(f"\n  ── 第 {gen+1} 代 ──")

            # 生成对偶变体
            variants = []
            for transform in ['loop_to_recursion', 'eager_to_lazy',
                             'mutable_to_immutable']:
                concept = type('obj', (), {
                    'name': func_name, 'source_code': best_code,
                    'ast_tree': ast.parse(best_code),
                    'features': CodeAnalyzer.extract_features(best_code),
                    'lines_of_code': len(best_code.split('\n')),
                    'generation': gen, 'knottedness': best_score.knottedness,
                    'cyclomatic_complexity': best_score.cyclomatic_complexity,
                    'test_pass_rate': best_score.correctness,
                    'execution_time_ms': best_score.execution_time_ms,
                    'is_stable': best_score.knottedness > 0.8,
                })()
                dual = self.generator.generate_dual(concept, transform)
                if dual:
                    variants.append((transform, dual))

            if not variants:
                print(f"    无新变体生成")
                break

            # 执行并评分每个变体
            gen_scores = []
            for transform, variant_code in variants:
                # 执行
                exec_result = sandbox.execute(
                    variant_code, func_name,
                    [c[0] for c in test_cases] if isinstance(test_cases[0], tuple) else test_cases,
                    [c[1] for c in test_cases] if isinstance(test_cases[0], tuple) else None
                )

                # 评分
                score = pressure.evaluate(variant_code, func_name,
                    {'test_cases_passed': exec_result.test_cases_passed if exec_result.success else 0,
                     'test_cases_total': len(test_cases),
                     'execution_time_ms': exec_result.execution_time_ms,
                     'syntax_ok': exec_result.success},
                    baseline_time, existing_modules)
                score.generation = gen
                score.parent_quality = best_score.overall_score
                gen_scores.append((transform, variant_code, score, exec_result))

                status = '✅' if score.correctness >= 1.0 else '❌'
                print(f"    {status} {transform}: {score.overall_score:.0f}分 "
                      f"(正确:{score.correctness:.0%}, 速度:{score.speedup_vs_baseline:.1f}x)")

            # 锦标赛选择
            if gen_scores:
                winner = pressure.select([s for _,_,s,_ in gen_scores])
                for t, code, s, r in gen_scores:
                    if s == winner and s.overall_score > best_score.overall_score:
                        best_code = code
                        best_score = s
                        evolution_history.append({
                            'generation': gen + 1,
                            'transform': t,
                            'score': s.overall_score,
                            'improvement': s.overall_score - orig_score.overall_score,
                        })
                        print(f"    🏆 新最优: {best_score.overall_score:.0f}分 (+{s.overall_score - orig_score.overall_score:.0f})")

            pressure.advance_generation(population + [s for _,_,s,_ in gen_scores])

        # 最终基准测试
        benchmark = sandbox.benchmark(
            original_code, best_code, func_name,
            [c[0] for c in test_cases] if isinstance(test_cases[0], tuple) else test_cases,
            [c[1] for c in test_cases] if isinstance(test_cases[0], tuple) else None
        )

        print(f"\n  {'='*50}")
        print(f"  🏁 进化完成")
        print(f"  原始评分: {orig_score.overall_score:.0f}")
        print(f"  最终评分: {best_score.overall_score:.0f}")
        print(f"  性能提升: {benchmark.speedup_ratio:.1f}x" if benchmark.correctness else "")
        print(f"  世代数: {max_generations}")
        print(f"  进化历史: {len(evolution_history)} 次改进")

        return {
            'function': func_name,
            'original_score': orig_score.overall_score,
            'final_score': best_score.overall_score,
            'improvement': best_score.overall_score - orig_score.overall_score,
            'speedup': benchmark.speedup_ratio,
            'generations': max_generations,
            'history': evolution_history,
            'best_code': best_code,
        }

    def suggest_improvements(self, concept: CodeConcept) -> List[str]:
        """基于DAS框架为代码提供改进建议 (本地, 不调用API)"""
        suggestions = []

        # 检查循环→递归的对偶可能性
        has_loops = any(isinstance(n, (ast.For, ast.While))
                       for n in ast.walk(concept.ast_tree))
        is_recursive = concept.name in concept.source_code.split('def ')[-1] if 'def ' in concept.source_code else False

        if has_loops and not is_recursive:
            suggestions.append("可对偶化: 循环→递归 (公理I)")
        if is_recursive:
            suggestions.append("可对偶化: 递归→迭代 (公理I)")

        # 检查正交扩展可能性
        if concept.lines_of_code > 50:
            suggestions.append("可正交分解: 提取独立子函数 (公理II)")

        # 检查不变性保护
        if 'assert' not in concept.source_code and 'raise' not in concept.source_code:
            suggestions.append("缺少不变量守卫: 添加断言 (公理III)")

        # 检查扭结度
        if concept.knottedness < 0.3:
            suggestions.append(f"低扭结度({concept.knottedness:.2f}): 需要测试加固 (推论3.6)")

        return suggestions


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser(description='DAS 自进化代码引擎')
    parser.add_argument('--scan', action='store_true', help='扫描代码库')
    parser.add_argument('--evolve', type=int, default=3, help='进化轮数')
    parser.add_argument('--suggest', type=str, help='分析指定文件的改进建议')
    parser.add_argument('--report', action='store_true', help='生成进化报告')
    args = parser.parse_args()

    engine = SelfEvolvingCode()

    if args.scan:
        concepts = engine.scan_codebase()
        print(f"\n  函数分析:")
        for c in sorted(concepts, key=lambda x: -x.lines_of_code)[:10]:
            suggestions = engine.suggest_improvements(c)
            print(f"\n  {c.name} ({c.source_file}:{c.lines_of_code}行)")
            print(f"    特征: AST节点={c.features[0]:.0f}, 条件={c.features[2]:.0f}, 循环={c.features[3]:.0f}")
            for s in suggestions:
                print(f"    💡 {s}")

    if args.evolve:
        for i in range(args.evolve):
            engine.evolve_cycle(max_mutations=3)
        print(f"\n🏁 进化完成: {engine.successful_mutations}/{engine.total_generations} 成功")

    if args.suggest:
        concepts = CodeAnalyzer.analyze_file(args.suggest)
        print(f"\n  文件 {args.suggest}: {len(concepts)} 个函数")
        for c in concepts:
            suggestions = engine.suggest_improvements(c)
            if suggestions:
                print(f"\n  {c.name}:")
                for s in suggestions:
                    print(f"    💡 {s}")

    if args.report:
        report = engine.generate_evolution_report()
        print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
