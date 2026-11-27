"""
进化压力引擎 — 多目标代码适应度评分

DAS 公理 III 的延伸: 定义"更好"的多维度标准

评分维度:
  1. 正确性 (刚性不变量): 测试通过 = 基础要求
  2. 性能: 执行时间、内存占用
  3. 简洁性: 圈复杂度、代码行数
  4. 可读性: 注释密度、命名质量
  5. 健壮性: 异常处理、边界检查
  6. 正交性 (公理 II): 与现有模块的耦合度
  7. 扭结度 (推论 3.6): 历史稳定性

进化策略:
  - Pareto前沿: 多目标非支配排序
  - 锦标赛选择: 随机选取k个候选, 最优者胜出
  - 精英保留: 当前最优永远存活
"""

import ast, re, hashlib
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from collections import Counter


@dataclass
class FitnessScore:
    """多维度适应度评分"""
    # 刚性维度 (必须满足)
    correctness: float       # 0-1, 1=全部测试通过
    syntax_valid: bool       # 语法是否正确

    # 性能维度
    execution_time_ms: float
    memory_kb: float
    speedup_vs_baseline: float  # >1 = 更快

    # 质量维度
    cyclomatic_complexity: int   # 圈复杂度
    lines_of_code: int
    comment_ratio: float         # 注释比例
    naming_quality: float        # 命名质量

    # 结构维度 (公理 II: 正交性)
    coupling_depth: int          # 与外部模块的耦合度
    num_dependencies: int        # 依赖数
    orthogonality_score: float   # 正交独立性 (越高越独立)

    # 进化维度 (推论 3.6: 扭结)
    knottedness: float          # 历史稳定性
    generation: int             # 第几代
    parent_quality: float       # 父代质量

    # 综合分
    overall_score: float = 0.0

    def __post_init__(self):
        self.overall_score = self.compute_overall()

    def compute_overall(self) -> float:
        """计算综合适应度 (加权组合)"""
        if not self.syntax_valid:
            return 0.0

        # 刚性维度权重最高
        score = self.correctness * 40.0

        # 性能 (越快越好, 上限15分)
        if self.speedup_vs_baseline > 1.0:
            score += min(15, self.speedup_vs_baseline * 5)

        # 简洁性 (越低越好, 上限15分)
        complexity_penalty = max(0, 15 - self.cyclomatic_complexity * 1.5)
        loc_penalty = max(0, 10 - self.lines_of_code * 0.2)
        score += complexity_penalty + loc_penalty

        # 可读性 (上限10分)
        score += self.comment_ratio * 5 + self.naming_quality * 5

        # 正交性 (上限5分)
        score += self.orthogonality_score * 5

        # 扭结度 (上限5分)
        score += self.knottedness * 5

        return min(100, score)


class CodeQualityAnalyzer:
    """代码质量分析器"""

    @staticmethod
    def cyclomatic_complexity(code: str) -> int:
        """计算圈复杂度 (McCabe)"""
        tree = ast.parse(code)
        complexity = 1  # 基础复杂度
        for node in ast.walk(tree):
            if isinstance(node, (ast.If, ast.While, ast.For, ast.And, ast.Or)):
                complexity += 1
            elif isinstance(node, ast.ExceptHandler):
                complexity += 1
        return complexity

    @staticmethod
    def comment_ratio(code: str) -> float:
        """注释比例"""
        lines = code.split('\n')
        if not lines:
            return 0.0
        comment_lines = sum(1 for l in lines
                          if l.strip().startswith('#') or '"""' in l)
        return min(0.5, comment_lines / len(lines))

    @staticmethod
    def naming_quality(code: str) -> float:
        """命名质量评估"""
        tree = ast.parse(code)
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                names.append(node.id)
            elif isinstance(node, ast.FunctionDef):
                names.append(node.name)
            elif isinstance(node, ast.arg):
                names.append(node.arg)

        if not names:
            return 0.5

        score = 0
        for name in names:
            # 单个字母名 (除了常用迭代变量)
            if len(name) == 1 and name not in 'ijknxy':
                score += 0.2
            elif len(name) >= 3:
                # 检查是否为有意义的词 (包含元音且不是全大写缩写)
                has_vowel = any(c in 'aeiou' for c in name.lower())
                is_mixed = not name.isupper() and not name.islower()
                score += (0.8 if has_vowel else 0.4) + (0.2 if is_mixed else 0)
            else:
                score += 0.5

        return min(1.0, score / len(names))

    @staticmethod
    def orthogonality(code: str, existing_module_names: List[str]) -> float:
        """
        评估代码的正交独立性 (公理 II)

        正交代码:
          - 不引入对已有模块的新依赖
          - 功能独立, 可单独测试
          - 接口清晰, 无副作用
        """
        imports = []
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name.split('.')[0])
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.append(node.module.split('.')[0])

        # 计算与现有模块的耦合度
        couplings = sum(1 for imp in imports
                       if imp in existing_module_names)
        unique_imports = len(set(imports))

        # 正交性 = 1 - 归一化耦合度
        coupling_ratio = couplings / max(1, unique_imports)
        return max(0.0, 1.0 - coupling_ratio)


class EvolutionPressure:
    """
    多目标进化压力引擎

    实现:
      - Pareto非支配排序
      - 多维度适应度评分
      - 锦标赛选择
      - 精英保留
    """

    def __init__(self):
        self.analyzer = CodeQualityAnalyzer()
        self.population: List[FitnessScore] = []
        self.generation_count = 0
        self.best_ever: Optional[FitnessScore] = None

    def evaluate(self, code: str, func_name: str,
                 test_result: Dict,
                 baseline_time_ms: float = 1.0,
                 existing_modules: List[str] = None) -> FitnessScore:
        """对一份代码进行全面的多维度评估"""
        if existing_modules is None:
            existing_modules = []

        return FitnessScore(
            correctness=test_result.get('test_cases_passed', 0) /
                       max(1, test_result.get('test_cases_total', 1)),
            syntax_valid=test_result.get('syntax_ok', True),
            execution_time_ms=test_result.get('execution_time_ms', 0),
            memory_kb=0,
            speedup_vs_baseline=(baseline_time_ms /
                               max(0.001, test_result.get('execution_time_ms', 1))),
            cyclomatic_complexity=self.analyzer.cyclomatic_complexity(code),
            lines_of_code=len(code.split('\n')),
            comment_ratio=self.analyzer.comment_ratio(code),
            naming_quality=self.analyzer.naming_quality(code),
            coupling_depth=0,
            num_dependencies=0,
            orthogonality_score=self.analyzer.orthogonality(
                code, existing_modules),
            knottedness=0.0,
            generation=self.generation_count,
            parent_quality=0.0,
        )

    def select(self, candidates: List[FitnessScore],
               tournament_size: int = 3) -> FitnessScore:
        """锦标赛选择: 随机选k个, 返回最优"""
        if not candidates:
            return None
        indices = np.random.choice(len(candidates),
                                  min(tournament_size, len(candidates)),
                                  replace=False)
        return max((candidates[i] for i in indices),
                  key=lambda x: x.overall_score)

    def advance_generation(self, candidates: List[FitnessScore]):
        """进入下一代, 更新统计"""
        self.generation_count += 1
        self.population = candidates

        if candidates:
            best = max(candidates, key=lambda x: x.overall_score)
            if (self.best_ever is None or
                best.overall_score > self.best_ever.overall_score):
                self.best_ever = best

    def pareto_front(self, candidates: List[FitnessScore],
                     objectives: List[str] = None) -> List[FitnessScore]:
        """
        计算Pareto前沿 (非支配排序)

        一个解支配另一个解, 如果在所有目标上都不差, 且至少一个目标上更好。
        """
        if objectives is None:
            objectives = ['correctness', 'speedup_vs_baseline',
                         'orthogonality_score']

        n = len(candidates)
        dominated = [False] * n

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                # 检查i是否被j支配
                better_in_any = False
                worse_in_any = False
                for obj in objectives:
                    vi = getattr(candidates[i], obj, 0)
                    vj = getattr(candidates[j], obj, 0)
                    if vi < vj:
                        worse_in_any = True
                    elif vi > vj:
                        better_in_any = True
                if not worse_in_any and better_in_any:
                    dominated[i] = True
                    break

        return [candidates[i] for i in range(n) if not dominated[i]]

    def summary(self) -> Dict:
        return {
            'generations': self.generation_count,
            'population_size': len(self.population),
            'best_score': self.best_ever.overall_score if self.best_ever else 0,
            'pareto_front_size': len(self.pareto_front(self.population))
                               if self.population else 0,
        }


# ═══════════════════════════════════════════════════════════════════
# 测试
# ═══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    analyzer = CodeQualityAnalyzer()

    test_code = """
def fibonacci(n):
    '''Calculate the nth Fibonacci number using iteration.'''
    if n <= 1:
        return n
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b
"""
    print(f"圈复杂度: {analyzer.cyclomatic_complexity(test_code)}")
    print(f"注释比例: {analyzer.comment_ratio(test_code):.2f}")
    print(f"命名质量: {analyzer.naming_quality(test_code):.2f}")

    pressure = EvolutionPressure()
    score = pressure.evaluate(test_code, 'fibonacci',
        {'test_cases_passed': 10, 'test_cases_total': 10,
         'execution_time_ms': 0.5, 'syntax_ok': True},
        baseline_time_ms=1.0,
        existing_modules=['das_agi'])
    print(f"\n综合评分: {score.overall_score:.1f}/100")
    print(f"  正确性: {score.correctness:.0%}")
    print(f"  性能: {score.speedup_vs_baseline:.1f}x")
    print(f"  简洁性: CC={score.cyclomatic_complexity}, LOC={score.lines_of_code}")
    print(f"  正交性: {score.orthogonality_score:.2f}")
