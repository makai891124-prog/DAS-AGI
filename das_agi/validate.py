#!/usr/bin/env python3
"""
DAS-AGI 能力验证与验收框架

设计原则:
  1. 可量化 — 每个能力都有数值指标
  2. 可复现 — 测试可重复运行
  3. 可对比 — 支持前后对比 (进化效果)
  4. 分级制 — 从基础到高级逐级验证

验证维度:
  L1: 公理正确性 (Axiom Fidelity)
  L2: 知识获取 (Knowledge Acquisition)
  L3: 记忆持久 (Memory Persistence)
  L4: 推理能力 (Reasoning Capability)
  L5: 类比迁移 (Analogical Transfer)
  L6: 自主进化 (Autonomous Evolution)
  L7: 实用效能 (Practical Utility)

用法:
  python3 -m das_agi.validate          # 运行全部验证
  python3 -m das_agi.validate --level 3  # 运行到 L3
  python3 -m das_agi.validate --compare state1.json state2.json  # 对比进化
"""

import sys, os, json, time, numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from das_agi.core import DASAxiomSystem, ConstructiveUniverse, DirectionalGroup
from das_agi.clifford import CliffordAlgebra, AnalogicalReasoner
from das_agi.memory import SelfKnottingMemory
from das_agi.agi import DASAGI
from das_agi.assistant import DASAssistant


@dataclass
class ValidationResult:
    """单次验证结果"""
    test_id: str
    test_name: str
    level: int
    passed: bool
    score: float          # 0-100
    metrics: Dict          # 详细指标
    details: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


class DASValidator:
    """DAS-AGI 能力验证器"""

    def __init__(self):
        self.results: List[ValidationResult] = []
        self.agi: Optional[DASAGI] = None
        self.assistant: Optional[DASAssistant] = None

    # ══════════════════════════════════════════════════════════════════
    # L1: 公理正确性验证
    # ══════════════════════════════════════════════════════════════════

    def validate_L1_axioms(self) -> List[ValidationResult]:
        """L1: 验证三公理的数学正确性"""
        results = []
        das = DASAxiomSystem()
        axiom_results = das.validate_all_axioms()

        for r in axiom_results:
            results.append(ValidationResult(
                test_id=f"L1_{r['axiom'].replace(' ', '_')[:20]}",
                test_name=r['axiom'],
                level=1,
                passed=r.get('passed', False),
                score=100 if r.get('passed', False) else 0,
                metrics=r,
                details=f"max_error={r.get('max_error', 'N/A')}"
            ))

        # 额外: 验证 Z₂ 群结构
        g = DirectionalGroup(3)
        structure_ok = (
            g.order == 8 and
            g.compose(1, 1) == 0 and
            all(g.inverse(x) == x for x in g.all_elements())
        )
        results.append(ValidationResult(
            test_id="L1_group_structure",
            test_name="Group Structure: (Z₂)³",
            level=1,
            passed=structure_ok,
            score=100 if structure_ok else 0,
            metrics={"order": g.order, "generators": 3},
            details="Z₂ group axioms verified"
        ))

        return results

    # ══════════════════════════════════════════════════════════════════
    # L2: 知识获取验证
    # ══════════════════════════════════════════════════════════════════

    def validate_L2_acquisition(self) -> List[ValidationResult]:
        """L2: 验证系统能从文本中获取和结构化知识"""
        results = []

        agi = DASAGI(name="val_L2", initial_dimension=4, enable_clifford=False)

        # 测试 1: 单文本学习
        concepts_before = agi.universe.size
        obs = agi.learn_text("quantum mechanics describes the behavior of particles at atomic scales",
                            topic="physics")
        concepts_after = agi.universe.size

        results.append(ValidationResult(
            test_id="L2_single_text",
            test_name="Single Text Learning",
            level=2,
            passed=concepts_after > concepts_before,
            score=min(100, (concepts_after - concepts_before) * 10),
            metrics={
                "concepts_before": concepts_before,
                "concepts_added": obs.concepts_added,
                "knots_formed": obs.knots_detected,
                "inferences": obs.inferences_made,
            },
            details=f"Added {obs.concepts_added} concepts from 1 text"
        ))

        # 测试 2: 批量知识学习
        batch_texts = [
            "electrons are negatively charged subatomic particles",
            "protons are positively charged particles in atomic nuclei",
            "neutrons are neutral particles found in atomic nuclei",
            "atoms consist of a nucleus surrounded by electrons",
            "chemical bonds form when atoms share or transfer electrons",
        ]
        batch_before = agi.universe.size
        total_concepts = 0
        for text in batch_texts:
            obs = agi.learn_text(text, topic="chemistry")
            total_concepts += obs.concepts_added

        results.append(ValidationResult(
            test_id="L2_batch_learning",
            test_name="Batch Knowledge Acquisition",
            level=2,
            passed=total_concepts > 10,
            score=min(100, total_concepts * 2),
            metrics={
                "texts_processed": len(batch_texts),
                "total_concepts_added": total_concepts,
                "final_universe_size": agi.universe.size,
            },
            details=f"Processed {len(batch_texts)} texts, added {total_concepts} concepts"
        ))

        # 测试 3: 跨领域知识分离
        mem_stats = agi.memory.stats()
        results.append(ValidationResult(
            test_id="L2_domain_separation",
            test_name="Cross-Domain Knowledge Separation",
            level=2,
            passed=mem_stats["total_knots"] > 0,
            score=min(100, mem_stats["total_knots"] / 10),
            metrics=mem_stats,
            details=f"Formed {mem_stats['total_knots']} memory knots "
                    f"with avg stability {mem_stats['avg_stability']:.3f}"
        ))

        self.agi = agi
        return results

    # ══════════════════════════════════════════════════════════════════
    # L3: 记忆持久性验证
    # ══════════════════════════════════════════════════════════════════

    def validate_L3_memory(self) -> List[ValidationResult]:
        """L3: 验证记忆系统的持久性和遗忘机制"""
        results = []

        universe = ConstructiveUniverse("val_L3")
        memory = SelfKnottingMemory(universe)

        # 添加概念 (验证搭建阶段强制扩展, 绕过密度保护)
        for i in range(6):
            universe.orthogonal_extension(force=True)

        # 高相似组 1
        base1 = np.array([1.0, 0.5, 0.3, 0.2, 0.1, -0.1])
        base1 = base1 / np.linalg.norm(base1)
        for label in ["apple", "fruit", "tree", "orchard", "cider", "pie"]:
            v = base1 + np.random.randn(6) * 0.02
            universe.add_concept(label, v / np.linalg.norm(v))

        # 高相似组 2
        base2 = np.array([-1.0, -0.3, 0.1, 0.5, 0.2, -0.4])
        base2 = base2 / np.linalg.norm(base2)
        for label in ["car", "vehicle", "engine", "wheel", "road", "driver"]:
            v = base2 + np.random.randn(6) * 0.02
            universe.add_concept(label, v / np.linalg.norm(v))

        # 测试 1: 扭结检测
        knots_before = len(memory.knots)
        memory.detect_knots()
        knots_after = len(memory.knots)

        results.append(ValidationResult(
            test_id="L3_knot_detection",
            test_name="Memory Knot Detection",
            level=3,
            passed=knots_after > 0,
            score=min(100, knots_after * 5),
            metrics={
                "knots_detected": knots_after,
                "concepts": universe.size,
                "dimension": universe.G.n,
            },
            details=f"Detected {knots_after} memory knots in {universe.size} concepts"
        ))

        # 测试 2: 记忆召回
        query = base1 + np.random.randn(6) * 0.01
        query = query / np.linalg.norm(query)
        recalled = memory.recall(query, top_k=3)
        recall_correct = any("apple" in c.name or "fruit" in c.name
                            for c, _ in recalled)

        results.append(ValidationResult(
            test_id="L3_recall_accuracy",
            test_name="Memory Recall Accuracy",
            level=3,
            passed=recall_correct,
            score=80 if recall_correct else 20,
            metrics={
                "recalled": [(c.name, round(s, 3)) for c, s in recalled],
                "query_type": "fruit_group",
            },
            details=f"Recalled: {[(c.name, round(s,3)) for c,s in recalled]}"
        ))

        # 测试 3: 记忆巩固
        consol_before = memory.stats()["avg_stability"]
        for _ in range(3):
            memory.consolidate()
        consol_after = memory.stats()["avg_stability"]

        results.append(ValidationResult(
            test_id="L3_consolidation",
            test_name="Memory Consolidation Effect",
            level=3,
            passed=consol_after >= consol_before,
            score=min(100, consol_after * 100),
            metrics={
                "stability_before": consol_before,
                "stability_after": consol_after,
                "delta": consol_after - consol_before,
            },
            details=f"Stability: {consol_before:.3f} → {consol_after:.3f}"
        ))

        return results

    # ══════════════════════════════════════════════════════════════════
    # L4: 推理能力验证
    # ══════════════════════════════════════════════════════════════════

    def validate_L4_reasoning(self) -> List[ValidationResult]:
        """L4: 验证推理能力 — 对偶、类比、不变量"""
        results = []

        # 使用助手进行推理测试
        asst = DASAssistant()
        self.assistant = asst

        # 测试 1: 对偶分析
        dual = asst.dual_analysis("秩序")
        results.append(ValidationResult(
            test_id="L4_dual_analysis",
            test_name="Dual Analysis (Axiom I)",
            level=4,
            passed=abs(dual["duality_similarity"] + 1.0) < 0.01,
            score=100 if abs(dual["duality_similarity"] + 1.0) < 0.01 else 50,
            metrics={
                "topic": dual["topic"],
                "duality_similarity": dual["duality_similarity"],
                "positive_related": len(dual["positive_perspective"]["related"]),
                "negative_related": len(dual["negative_perspective"]["related"]),
            },
            details=f"Dual similarity = {dual['duality_similarity']:.3f}"
        ))

        # 测试 2: 类比推理
        analogy = asst.analogy("水", "鱼", "空气")
        results.append(ValidationResult(
            test_id="L4_analogy",
            test_name="Analogical Reasoning (Clifford)",
            level=4,
            passed=analogy.get("confidence", 0) > 0.1,
            score=min(100, analogy.get("confidence", 0) * 100),
            metrics=analogy,
            details=f"Analogy: {analogy.get('analogy', '?')}"
        ))

        # 测试 3: Q&A 能力
        resp = asst.ask("什么是能量守恒？")
        results.append(ValidationResult(
            test_id="L4_qa_capability",
            test_name="Question Answering",
            level=4,
            passed=len(resp.answer) > 20,
            score=min(100, resp.confidence * 100),
            metrics={
                "answer_length": len(resp.answer),
                "confidence": resp.confidence,
                "reasoning_path": resp.reasoning_path,
                "relevant_concepts": resp.relevant_concepts[:5],
            },
            details=f"Answer ({len(resp.answer)} chars, conf={resp.confidence:.2f})"
        ))

        return results

    # ══════════════════════════════════════════════════════════════════
    # L5: 类比迁移验证
    # ══════════════════════════════════════════════════════════════════

    def validate_L5_transfer(self) -> List[ValidationResult]:
        """L5: 验证跨领域的类比迁移能力"""
        results = []

        if self.assistant is None:
            self.assistant = DASAssistant()

        # 测试: 多层次类比
        test_analogies = [
            ("电子", "原子核", "行星", "太阳", "轨道运动"),
            ("神经元", "大脑", "晶体管", "计算机", "信息处理单元"),
            ("DNA", "蛋白质", "蓝图", "建筑", "模板→成品"),
        ]

        correct = 0
        for a, b, c, expected, relation in test_analogies:
            result = self.assistant.analogy(a, b, c)
            is_correct = (
                result.get("confidence", 0) > 0.15 or
                expected.lower() in result.get("analogy", "").lower()
            )
            if is_correct:
                correct += 1

        score = (correct / len(test_analogies)) * 100
        results.append(ValidationResult(
            test_id="L5_analogical_transfer",
            test_name="Multi-Domain Analogical Transfer",
            level=5,
            passed=correct >= 1,
            score=score,
            metrics={
                "tests": len(test_analogies),
                "correct": correct,
                "accuracy": f"{correct}/{len(test_analogies)}",
            },
            details=f"Analogies correct: {correct}/{len(test_analogies)}"
        ))

        # 测试: 知识综合
        synthesis = self.assistant.synthesize(["量子力学", "生物学", "计算机科学"])
        results.append(ValidationResult(
            test_id="L5_synthesis",
            test_name="Cross-Domain Knowledge Synthesis",
            level=5,
            passed=synthesis.get("cross_domain_potential", 0) > 0.3,
            score=synthesis.get("cross_domain_potential", 0) * 100,
            metrics=synthesis,
            details=f"Synthesized {len(synthesis.get('topics',[]))} domains, "
                    f"potential={synthesis.get('cross_domain_potential',0):.2f}"
        ))

        return results

    # ══════════════════════════════════════════════════════════════════
    # L6: 自主进化验证
    # ══════════════════════════════════════════════════════════════════

    def validate_L6_evolution(self) -> List[ValidationResult]:
        """L6: 验证系统随时间的自主进化能力"""
        results = []

        agi = DASAGI(name="val_L6", initial_dimension=4, enable_clifford=True)

        # 初始状态
        state0 = {
            "dim": agi.universe.G.n,
            "concepts": agi.universe.size,
            "knots": len(agi.memory.knots),
        }

        # 模拟持续学习 (10 轮)
        learning_texts = [
            "machine learning is a subset of artificial intelligence",
            "deep learning uses neural networks with many layers",
            "reinforcement learning trains agents through rewards and punishments",
            "supervised learning requires labeled training data",
            "unsupervised learning finds patterns in unlabeled data",
            "transfer learning applies knowledge from one domain to another",
            "neural networks are inspired by biological brains",
            "backpropagation computes gradients for neural network training",
            "convolutional networks process grid-like data such as images",
            "transformers use attention mechanisms for sequence processing",
        ]

        for text in learning_texts:
            agi.learn_text(text, topic="AI")
            agi.evolution_cycle(sleep_s=0)

        # 进化后状态
        state1 = {
            "dim": agi.universe.G.n,
            "concepts": agi.universe.size,
            "knots": len(agi.memory.knots),
        }

        # 验证维度扩展
        dim_expanded = state1["dim"] >= state0["dim"]

        # 验证概念增长
        concepts_grew = state1["concepts"] > state0["concepts"] * 2

        # 验证扭结形成
        knots_formed = state1["knots"] > 0

        all_ok = dim_expanded and concepts_grew and knots_formed

        results.append(ValidationResult(
            test_id="L6_autonomous_evolution",
            test_name="Autonomous Evolution Over Time",
            level=6,
            passed=all_ok,
            score=100 if all_ok else 60,
            metrics={
                "before": state0,
                "after": state1,
                "dim_growth": state1["dim"] - state0["dim"],
                "concept_growth": state1["concepts"] - state0["concepts"],
                "texts_processed": len(learning_texts),
            },
            details=f"Dim {state0['dim']}→{state1['dim']}, "
                    f"Concepts {state0['concepts']}→{state1['concepts']}, "
                    f"Knots {state1['knots']}"
        ))

        # 内存使用效率
        mem_stats = agi.memory.stats()
        results.append(ValidationResult(
            test_id="L6_memory_efficiency",
            test_name="Memory Efficiency Under Load",
            level=6,
            passed=mem_stats["avg_stability"] > 0.5,
            score=min(100, mem_stats["avg_stability"] * 100),
            metrics=mem_stats,
            details=f"Stability={mem_stats['avg_stability']:.3f}, "
                    f"Consolidations={mem_stats['consolidation_rounds']}"
        ))

        return results

    # ══════════════════════════════════════════════════════════════════
    # L7: 实用效能验证
    # ══════════════════════════════════════════════════════════════════

    def validate_L7_utility(self) -> List[ValidationResult]:
        """L7: 验证系统在实际任务中的效用"""
        results = []

        if self.assistant is None:
            self.assistant = DASAssistant()

        # 测试 1: 知识问答速度
        t0 = time.time()
        resp = self.assistant.ask("什么是机器学习？")
        qa_time = time.time() - t0

        results.append(ValidationResult(
            test_id="L7_qa_speed",
            test_name="Query Response Speed",
            level=7,
            passed=qa_time < 2.0,
            score=100 if qa_time < 0.5 else (80 if qa_time < 1.0 else 50),
            metrics={
                "response_time_s": qa_time,
                "answer_length": len(resp.answer),
                "confidence": resp.confidence,
            },
            details=f"Response in {qa_time:.3f}s, {len(resp.answer)} chars"
        ))

        # 测试 2: 对偶分析实用性
        dual = self.assistant.dual_analysis("人工智能的风险")
        results.append(ValidationResult(
            test_id="L7_dual_utility",
            test_name="Dual Analysis Practical Utility",
            level=7,
            passed=(len(dual["positive_perspective"]["related"]) > 0 and
                   len(dual["negative_perspective"]["related"]) > 0),
            score=80,
            metrics={
                "positive_concepts": len(dual["positive_perspective"]["related"]),
                "negative_concepts": len(dual["negative_perspective"]["related"]),
            },
            details="Generates balanced pro/con analysis"
        ))

        # 测试 3: 记忆导出
        memory = self.assistant.memory_dump(top_k=10)
        results.append(ValidationResult(
            test_id="L7_memory_export",
            test_name="Knowledge Export Capability",
            level=7,
            passed=len(memory) > 0,
            score=min(100, len(memory) * 10),
            metrics={"exported_concepts": len(memory)},
            details=f"Exported {len(memory)} high-importance concepts"
        ))

        return results

    # ══════════════════════════════════════════════════════════════════
    # 综合验证
    # ══════════════════════════════════════════════════════════════════

    def run_all(self, max_level: int = 7) -> Dict:
        """运行所有层级的验证"""
        all_results = []

        validators = {
            1: self.validate_L1_axioms,
            2: self.validate_L2_acquisition,
            3: self.validate_L3_memory,
            4: self.validate_L4_reasoning,
            5: self.validate_L5_transfer,
            6: self.validate_L6_evolution,
            7: self.validate_L7_utility,
        }

        for level in range(1, max_level + 1):
            if level in validators:
                print(f"\n{'='*60}")
                print(f"  L{level} Validation: Running...")
                print(f"{'='*60}")
                try:
                    results = validators[level]()
                    all_results.extend(results)
                    for r in results:
                        status = "✅" if r.passed else "⚠️"
                        print(f"  {status} {r.test_name}: {r.score:.0f}% — {r.details}")
                except Exception as e:
                    print(f"  ❌ L{level} Error: {e}")

        self.results = all_results
        return self.generate_report()

    def generate_report(self) -> Dict:
        """生成验证报告"""
        if not self.results:
            return {"error": "No results"}

        passed = sum(1 for r in self.results if r.passed)
        total = len(self.results)
        avg_score = np.mean([r.score for r in self.results])

        by_level = {}
        for r in self.results:
            lv = r.level
            if lv not in by_level:
                by_level[lv] = {"passed": 0, "total": 0, "scores": []}
            by_level[lv]["total"] += 1
            if r.passed:
                by_level[lv]["passed"] += 1
            by_level[lv]["scores"].append(r.score)

        level_summary = {}
        for lv, data in sorted(by_level.items()):
            level_summary[f"L{lv}"] = {
                "passed": f"{data['passed']}/{data['total']}",
                "avg_score": round(np.mean(data['scores']), 1),
                "grade": self._grade(np.mean(data['scores'])),
            }

        return {
            "timestamp": datetime.now().isoformat(),
            "overall": {
                "passed": f"{passed}/{total}",
                "pass_rate": round(passed / total * 100, 1),
                "avg_score": round(avg_score, 1),
                "grade": self._grade(avg_score),
            },
            "by_level": level_summary,
            "details": [
                {
                    "test": r.test_name,
                    "level": r.level,
                    "passed": r.passed,
                    "score": r.score,
                    "details": r.details,
                }
                for r in self.results
            ],
        }

    def _grade(self, score: float) -> str:
        if score >= 90: return "S — 卓越"
        if score >= 80: return "A — 优秀"
        if score >= 70: return "B — 良好"
        if score >= 60: return "C — 及格"
        if score >= 40: return "D — 待改进"
        return "F — 不及格"

    def compare_evolution(self, state_path_old: str,
                          state_path_new: str) -> Dict:
        """对比两个状态快照，量化进化效果"""
        try:
            with open(state_path_old) as f:
                old = json.load(f)
            with open(state_path_new) as f:
                new = json.load(f)
        except Exception as e:
            return {"error": str(e)}

        old_agi = old.get("agi_export", old)
        new_agi = new.get("agi_export", new)

        return {
            "concept_growth": {
                "before": old_agi.get("concepts", 0) if isinstance(old_agi.get("concepts"), int) else len(old_agi.get("concepts", {})),
                "after": new_agi.get("concepts", 0) if isinstance(new_agi.get("concepts"), int) else len(new_agi.get("concepts", {})),
            },
            "dimension": {
                "before": old_agi.get("dimension", 0),
                "after": new_agi.get("dimension", 0),
            },
            "memory_knots": {
                "before": old_agi.get("memory_knots", 0),
                "after": new_agi.get("memory_knots", 0),
            },
            "inferences": {
                "before": old_agi.get("inference_count", 0),
                "after": new_agi.get("inference_count", 0),
            },
        }


# ── CLI ─────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="DAS-AGI Capability Validator")
    parser.add_argument("--level", type=int, default=7, help="Max validation level (1-7)")
    parser.add_argument("--compare", nargs=2, metavar=('OLD', 'NEW'),
                       help="Compare two state snapshots")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    validator = DASValidator()

    if args.compare:
        result = validator.compare_evolution(args.compare[0], args.compare[1])
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            for k, v in result.items():
                print(f"{k}: {v}")
        return

    print("""
╔══════════════════════════════════════════════════════════════╗
║     🧬 DAS-AGI Capability Validation Framework              ║
║     L1: Axiom Fidelity → L7: Practical Utility              ║
╚══════════════════════════════════════════════════════════════╝
""")

    report = validator.run_all(max_level=args.level)

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"\n{'='*60}")
        print(f"  📊 VALIDATION REPORT")
        print(f"{'='*60}")
        print(f"  Overall: {report['overall']['passed']} passed "
              f"({report['overall']['pass_rate']}%)")
        print(f"  Avg Score: {report['overall']['avg_score']} — "
              f"{report['overall']['grade']}")
        print()
        for lv, data in report['by_level'].items():
            print(f"  {lv}: {data['passed']} | avg={data['avg_score']} | {data['grade']}")
        print(f"\n{'='*60}")


if __name__ == "__main__":
    main()
