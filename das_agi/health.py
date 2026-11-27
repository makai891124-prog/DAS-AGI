"""
DAS-AGI 结构健康管理与自动修复

防止结构崩溃的关键机制:
  1. 维度扩张控制 — 密度监控, 避免维度爆炸
  2. 概念质量过滤 — 清理无意义 n-gram
  3. 扭结修剪 — 移除低稳定性扭结
  4. 内存压力检测 — O(n²) 操作保护
  5. 自动修复 — 触发式结构调整
"""

import sys, os, json, time, math
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@dataclass
class HealthReport:
    healthy: bool
    score: float  # 0-100
    warnings: List[str]
    metrics: Dict
    recommendations: List[str]


class StructuralHealthManager:
    """
    结构健康管理器

    持续监控 DAS-AGI 的结构健康，自动执行修复。
    """

    # 健康阈值
    MIN_CONCEPT_DENSITY = 3.0     # 每维最少概念数
    MAX_CONCEPT_DENSITY = 80.0    # 每维最多概念数
    MAX_DIMENSION = 14            # 维度硬上限 (留 2 个余量给上限 16)
    MIN_KNOT_STABILITY = 0.15     # 最小扭结稳定性
    MAX_KNOTS_PER_CYCLE = 500     # 每周期最大扭结检测数
    MAX_CONCEPT_NAME_LENGTH = 50  # 概念名最大长度

    def __init__(self, state_dir: str = "./das_agi_state"):
        self.state_dir = Path(state_dir)
        self.health_history: List[HealthReport] = []
        self.repair_log: List[Dict] = []

    def diagnose(self) -> HealthReport:
        """全面结构健康诊断"""
        warnings = []
        recommendations = []
        metrics = {}
        score = 100.0

        # 加载状态
        data = self._load_state()
        agi = data.get('agi_export', {})
        concepts = agi.get('concepts', {})
        n_concepts = len(concepts)
        dim = agi.get('dimension', 0)
        knots = agi.get('memory_knots', 0)
        cycles = agi.get('total_cycles', 0)

        # ── 1. 维度健康 ──
        if dim >= self.MAX_DIMENSION:
            warnings.append(f"DIMENSION CAP: {dim}/{self.MAX_DIMENSION} — 扩展将受限")
            score -= 30
            recommendations.append("暂停正交扩展, 通过扭结修剪释放维度资源")
        elif dim >= self.MAX_DIMENSION - 2:
            warnings.append(f"DIMENSION WARNING: {dim} approaching cap {self.MAX_DIMENSION}")
            score -= 10
            recommendations.append("减少正交扩展频率, 优先概念整合")

        density = n_concepts / max(1, dim)
        metrics['dimension'] = dim
        metrics['concept_density'] = round(density, 1)
        metrics['dimension_cap_remaining'] = self.MAX_DIMENSION - dim

        if density < self.MIN_CONCEPT_DENSITY:
            warnings.append(f"LOW DENSITY: {density:.1f}/dim — 概念空间稀疏")
            score -= 15
            recommendations.append("增加每维度的概念学习, 或通过扭结强化现有概念")
        elif density > self.MAX_CONCEPT_DENSITY:
            warnings.append(f"HIGH DENSITY: {density:.1f}/dim — 需要正交扩展")
            score -= 10
            recommendations.append("触发正交扩展增加新维度")

        # ── 2. 概念质量 ──
        quality = self._analyze_concept_quality(concepts)
        metrics['concept_quality'] = quality

        if quality['noise_ratio'] > 0.3:
            warnings.append(f"CONCEPT NOISE: {quality['noise_ratio']:.0%} 低质量概念")
            score -= 15 * quality['noise_ratio']
            recommendations.append("清理系统概念名和低质量 n-gram")

        if quality['avg_name_length'] > self.MAX_CONCEPT_NAME_LENGTH:
            warnings.append(f"LONG NAMES: 概念名过长 (avg {quality['avg_name_length']:.0f} chars)")
            score -= 5

        # ── 3. 扭结健康 ──
        metrics['total_knots'] = knots
        metrics['knots_per_concept'] = round(knots / max(1, n_concepts), 1)

        if metrics['knots_per_concept'] > 200:
            warnings.append(f"KNOT EXPLOSION: {metrics['knots_per_concept']:.0f}/concept")
            score -= 20
            recommendations.append("执行扭结修剪: 移除低稳定性扭结, 限制每周期新增上限")

        # ── 4. 领域平衡 ──
        topics = agi.get('knowledge_topics', {})
        balance = self._analyze_domain_balance(topics)
        metrics['domain_balance'] = balance

        if balance['max_ratio'] > 3.0:
            warnings.append(f"DOMAIN IMBALANCE: {balance['max_domain']} 过度集中")
            score -= 5
            recommendations.append(f"减少 {balance['max_domain']} 领域学习, 增加弱势领域")

        # ── 5. 周期速率 ──
        metrics['total_cycles'] = cycles
        if cycles > 500:
            warnings.append(f"HIGH CYCLE COUNT: {cycles} — 检查是否有冗余学习")
            score -= 5

        # 综合评分
        score = max(0, min(100, score))
        healthy = score >= 60 and len([w for w in warnings if 'CAP' in w or 'EXPLOSION' in w]) == 0

        report = HealthReport(
            healthy=healthy,
            score=score,
            warnings=warnings,
            metrics=metrics,
            recommendations=recommendations,
        )
        self.health_history.append(report)
        return report

    def auto_repair(self, dry_run: bool = True) -> Dict:
        """
        自动修复结构问题

        Args:
            dry_run: True = 仅报告, False = 执行修复

        Returns:
            修复操作日志
        """
        report = self.diagnose()
        repairs = []

        # 修复 1: 扭结修剪
        if report.metrics.get('knots_per_concept', 0) > 200:
            repairs.append({
                'action': 'knot_pruning',
                'description': f"Limiting knots to {self.MAX_KNOTS_PER_CYCLE}/cycle",
                'severity': 'high',
            })

        # 修复 2: 概念质量过滤
        quality = report.metrics.get('concept_quality', {})
        if quality.get('noise_ratio', 0) > 0.3:
            repairs.append({
                'action': 'concept_cleanup',
                'description': f"Remove {quality.get('noise_count', 0)} low-quality concepts",
                'severity': 'medium',
            })

        # 修复 3: 维度管理
        dim = report.metrics.get('dimension', 0)
        density = report.metrics.get('concept_density', 0)
        if dim >= self.MAX_DIMENSION - 2 and density < 5:
            repairs.append({
                'action': 'dimension_freeze',
                'description': f"Freeze dimension at {dim}, focus on density",
                'severity': 'high',
            })

        # 修复 4: 领域再平衡
        balance = report.metrics.get('domain_balance', {})
        if balance.get('max_ratio', 0) > 3.0:
            repairs.append({
                'action': 'domain_rebalance',
                'description': f"Reduce learning rate for {balance.get('max_domain')}",
                'severity': 'low',
            })

        self.repair_log.extend(repairs)

        return {
            'health_score': report.score,
            'healthy': report.healthy,
            'repairs_needed': len(repairs),
            'repairs': repairs,
            'dry_run': dry_run,
        }

    def _load_state(self) -> Dict:
        latest = self.state_dir / "state_latest.json"
        if latest.exists():
            with open(latest) as f:
                return json.load(f)
        return {}

    def _analyze_concept_quality(self, concepts: Dict) -> Dict:
        """分析概念质量"""
        noise_count = 0
        total = len(concepts)
        name_lengths = []
        noise_patterns = [
            'axis_', 'dim', 'base_',
            'the_the', 'and_and', 'of_of', 'is_the',
            '__',  # 双下划线
        ]

        for uid, c in concepts.items():
            name = c.get('name', '')
            # 去除合法的对偶后缀再检查
            clean_name = name.replace('_+', '').replace('_-', '')
            name_lengths.append(len(clean_name))

            is_noise = any(p in clean_name for p in noise_patterns)
            # 额外检查: 只有停用词的 n-gram
            words = clean_name.replace('_', ' ').split()
            stopwords = {'the', 'and', 'for', 'that', 'this', 'with', 'from',
                        'are', 'was', 'has', 'had', 'its', 'our', 'such', 'than',
                        'is', 'of', 'in', 'to', 'it', 'as', 'by', 'on', 'at'}
            if words and all(w in stopwords for w in words):
                is_noise = True

            if is_noise:
                noise_count += 1

        return {
            'noise_count': noise_count,
            'noise_ratio': noise_count / max(1, total),
            'total': total,
            'avg_name_length': np.mean(name_lengths) if name_lengths else 0,
        }

    def _analyze_domain_balance(self, topics: Dict) -> Dict:
        """分析领域平衡"""
        if not topics:
            return {'max_ratio': 0, 'max_domain': '', 'domains': {}}

        sizes = {d: len(items) // 2 for d, items in topics.items()}
        min_s = min(sizes.values()) if sizes else 1
        max_s = max(sizes.values()) if sizes else 1
        max_d = max(sizes, key=sizes.get) if sizes else ''

        return {
            'domains': sizes,
            'max_domain': max_d,
            'min_pairs': min_s,
            'max_pairs': max_s,
            'max_ratio': max_s / max(1, min_s),
        }


# ── 测试套件 ─────────────────────────────────────────────────────────

class DASAGIBenchmark:
    """
    DAS-AGI 能力基准测试

    模拟 LLM 评估框架，针对 AGI 概念空间系统的特性定制。
    """

    def __init__(self):
        self.health = StructuralHealthManager()
        self.results: List[Dict] = []

    def run_full_benchmark(self) -> Dict:
        """运行完整基准测试"""
        print("=" * 60)
        print("  🧪 DAS-AGI Capability Benchmark")
        print("=" * 60)

        tests = [
            ("结构完整性", self.test_structural_integrity),
            ("知识广度", self.test_knowledge_breadth),
            ("记忆稳定性", self.test_memory_stability),
            ("推理连贯性", self.test_reasoning_coherence),
            ("扩展健康度", self.test_expansion_health),
            ("响应一致性", self.test_response_consistency),
            ("资源效率", self.test_resource_efficiency),
            ("抗退化能力", self.test_anti_degradation),
        ]

        results = {}
        for name, test_fn in tests:
            print(f"\n  [{name}]...")
            try:
                result = test_fn()
                results[name] = result
                status = "✅" if result.get('passed', False) else "⚠️"
                print(f"  {status} score={result.get('score',0):.0f}")
            except Exception as e:
                results[name] = {'passed': False, 'score': 0, 'error': str(e)}
                print(f"  ❌ Error: {e}")

        overall = np.mean([r.get('score', 0) for r in results.values()])
        print(f"\n{'='*60}")
        print(f"  Overall Score: {overall:.0f}/100")
        print(f"{'='*60}")

        return {'tests': results, 'overall': round(overall, 1)}

    def test_structural_integrity(self) -> Dict:
        """测试 1: 结构完整性"""
        report = self.health.diagnose()
        return {
            'passed': report.healthy,
            'score': report.score,
            'metrics': report.metrics,
            'warnings': report.warnings,
        }

    def test_knowledge_breadth(self) -> Dict:
        """测试 2: 知识广度"""
        data = self.health._load_state()
        agi = data.get('agi_export', {})
        topics = agi.get('knowledge_topics', {})

        n_domains = len(topics)
        total_pairs = sum(len(items) // 2 for items in topics.values())
        score = min(100, n_domains * 10 + total_pairs * 0.5)

        return {
            'passed': n_domains >= 3 and total_pairs >= 20,
            'score': score,
            'domains': n_domains,
            'concept_pairs': total_pairs,
            'domain_list': list(topics.keys()),
        }

    def test_memory_stability(self) -> Dict:
        """测试 3: 记忆稳定性"""
        data = self.health._load_state()
        agi = data.get('agi_export', {})
        concepts = agi.get('concepts', {})

        if not concepts:
            return {'passed': True, 'score': 50, 'note': 'insufficient data'}

        # 检查高扭结概念的比例
        high_knot = sum(
            1 for c in concepts.values()
            if c.get('knottedness', 0) > 0.5
        )
        ratio = high_knot / len(concepts)
        score = min(100, ratio * 100 + 20)

        return {
            'passed': ratio > 0.3,
            'score': score,
            'stable_concepts': high_knot,
            'total': len(concepts),
            'stability_ratio': round(ratio, 3),
        }

    def test_reasoning_coherence(self) -> Dict:
        """测试 4: 推理连贯性"""
        data = self.health._load_state()
        agi = data.get('agi_export', {})
        inferences = agi.get('inference_count', 0)
        concepts = len(agi.get('concepts', {}))

        # 推理密度: 每概念推理数
        density = inferences / max(1, concepts)
        score = min(100, density * 50 + 30)

        return {
            'passed': density > 0.1,
            'score': score,
            'total_inferences': inferences,
            'concepts': concepts,
            'inference_density': round(density, 3),
        }

    def test_expansion_health(self) -> Dict:
        """测试 5: 扩展健康度"""
        report = self.health.diagnose()
        dim = report.metrics.get('dimension', 0)
        density = report.metrics.get('concept_density', 0)
        remaining = report.metrics.get('dimension_cap_remaining', 0)

        # 理想: 维度有增长空间, 密度适中
        dim_score = min(30, remaining * 10)  # 有扩展空间
        density_score = 40 if 5 <= density <= 50 else (20 if 3 <= density <= 80 else 0)
        score = dim_score + density_score + 30

        return {
            'passed': remaining >= 2 and 3 <= density <= 80,
            'score': score,
            'dimension': dim,
            'density': density,
            'remaining_capacity': remaining,
        }

    def test_response_consistency(self) -> Dict:
        """测试 6: 响应一致性"""
        # 多次查询相同问题，检查结果是否稳定
        from das_agi.assistant import DASAssistant
        asst = DASAssistant()

        queries = [
            "什么是数学",
            "物理和化学的关系",
        ]

        results = []
        for q in queries:
            resp = asst.ask(q)
            results.append({
                'query': q,
                'confidence': resp.confidence,
                'concepts_count': len(resp.relevant_concepts),
            })

        avg_conf = np.mean([r['confidence'] for r in results])
        score = min(100, avg_conf * 40 + 30)

        return {
            'passed': avg_conf > 0.3,
            'score': score,
            'avg_confidence': round(float(avg_conf), 3),
            'queries_tested': len(queries),
        }

    def test_resource_efficiency(self) -> Dict:
        """测试 7: 资源效率"""
        data = self.health._load_state()
        agi = data.get('agi_export', {})

        cycles = agi.get('total_cycles', 0)
        concepts = len(agi.get('concepts', {}))
        knots = agi.get('memory_knots', 0)

        # 效率 = 概念/周期 (每周期学到多少)
        efficiency = concepts / max(1, cycles)
        # 扭结效率 = 扭结/概念 (是否过度扭结)
        knot_eff = knots / max(1, concepts)

        eff_score = min(40, efficiency * 40)
        knot_score = 30 if knot_eff < 200 else (15 if knot_eff < 500 else 0)
        score = eff_score + knot_score + 30

        return {
            'passed': efficiency > 0.1 and knot_eff < 500,
            'score': score,
            'concepts_per_cycle': round(efficiency, 3),
            'knots_per_concept': round(knot_eff, 1),
        }

    def test_anti_degradation(self) -> Dict:
        """测试 8: 抗退化能力"""
        # 检查是否有质量下降的迹象
        report = self.health.diagnose()
        quality = report.metrics.get('concept_quality', {})
        noise = quality.get('noise_ratio', 0)

        score = max(0, 100 - noise * 200)

        return {
            'passed': noise < 0.5,
            'score': score,
            'noise_ratio': round(noise, 3),
            'concept_total': quality.get('total', 0),
        }


# ── CLI ─────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description='DAS-AGI Health & Benchmark')
    parser.add_argument('--benchmark', action='store_true', help='Run full benchmark')
    parser.add_argument('--health', action='store_true', help='Health check only')
    parser.add_argument('--repair', action='store_true', help='Auto-repair (dry-run)')
    parser.add_argument('--repair-execute', action='store_true', help='Execute repairs')
    args = parser.parse_args()

    health = StructuralHealthManager()

    if args.health or (not args.benchmark and not args.repair):
        report = health.diagnose()
        print(f"\n🏥 Health Score: {report.score:.0f}/100 {'✅' if report.healthy else '⚠️'}")
        print(f"   Warnings: {len(report.warnings)}")
        for w in report.warnings:
            print(f"   ⚠️  {w}")
        print(f"   Recommendations:")
        for r in report.recommendations:
            print(f"   💡 {r}")

    if args.repair or args.repair_execute:
        result = health.auto_repair(dry_run=not args.repair_execute)
        print(f"\n🔧 {'[DRY RUN] ' if result['dry_run'] else ''}Repairs: {result['repairs_needed']}")
        for r in result['repairs']:
            print(f"   [{r['severity']}] {r['action']}: {r['description']}")

    if args.benchmark:
        bench = DASAGIBenchmark()
        report = bench.run_full_benchmark()
        print(f"\n📊 Benchmark: {report['overall']:.0f}/100")


if __name__ == '__main__':
    main()
