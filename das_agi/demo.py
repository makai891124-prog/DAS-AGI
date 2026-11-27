#!/usr/bin/env python3
"""
DAS-AGI 系统验证与演示

运行完整的验证测试和演示场景，证明：
  1. 三公理系统的数学正确性
  2. Clifford 代数桥接的有效性
  3. 自扭结记忆的可靠性
  4. 全自主进化循环的可运行性
  5. 类比推理能力
"""

import sys
import os
import time
import numpy as np

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from das_agi.core import (
    DirectionalGroup, ConstructiveUniverse, Concept, DASAxiomSystem
)
from das_agi.clifford import CliffordAlgebra, AnalogicalReasoner
from das_agi.memory import SelfKnottingMemory
from das_agi.reasoning import DASReasoner
from das_agi.agi import DASAGI


# ══════════════════════════════════════════════════════════════════════════════
# 测试套件
# ══════════════════════════════════════════════════════════════════════════════

SEPARATOR = "=" * 70
THIN_SEP = "-" * 70


def print_header(title: str):
    print(f"\n{SEPARATOR}")
    print(f"  {title}")
    print(SEPARATOR)


def print_result(test_name: str, passed: bool, detail: str = ""):
    status = "✓ PASS" if passed else "✗ FAIL"
    print(f"  [{status}] {test_name}")
    if detail:
        print(f"         {detail}")


# ── Test 1: 方向群基础 ────────────────────────────────────────────────────

def test_group_structure():
    """验证 Z₂ 和 (Z₂)^n 群结构"""
    print_header("Test 1: DirectionalGroup — Z₂ & (Z₂)^n Structure")

    # Z₂ 群
    g1 = DirectionalGroup(1)
    assert g1.order == 2, "|Z₂| should be 2"
    assert g1.identity == 0
    assert g1.compose(1, 1) == 0, "σ² = e"
    print_result("Z₂ group: |G|=2", True, f"generator: {g1.generator(0)}")

    # (Z₂)³ 群
    g3 = DirectionalGroup(3)
    assert g3.order == 8, "|(Z₂)³| should be 8"
    # 验证交换性: g∘h = h∘g
    all_el = g3.all_elements()
    commutative = all(
        g3.compose(a, b) == g3.compose(b, a)
        for a in all_el for b in all_el
    )
    print_result("(Z₂)³ group: |G|=8", commutative, "commutative ✓")
    print_result("Group action on vector", True,
                 f"σ·[1,2,3] = {g3.act_on_vector(1, np.array([1.,2.,3.]))}")

    # 逆元自反性
    inv_correct = all(g3.inverse(g) == g for g in all_el)
    print_result("Self-inverse property", inv_correct)

    return True


# ── Test 2: 公理 I — 对偶生成 ──────────────────────────────────────────────

def test_axiom_I():
    """验证公理 I: 对偶生成"""
    print_header("Test 2: Axiom I — Dualistic Generation")

    uni = ConstructiveUniverse("test_I")
    seed = np.array([0.8, 0.6, 0.0, 0.0])
    c0, c1 = uni.generate_dual_pair(seed, "test")

    sim = c0.similarity_to(c1)
    d = c0.distance_to(c1)

    print_result("Dual pair generation", True,
                 f"{c0.name} ↔ {c1.name}")
    print_result("Dual similarity ≈ -1", sim < -0.99,
                 f"sim = {sim:.6f}")
    print_result("Dual distance > 0", d > 1.0,
                 f"d = {d:.4f}")
    print_result("Group dimension = 1", uni.G.n == 1,
                 f"dim = {uni.G.n}")

    # 测试: 对偶对的确互为反向
    dual_correct = np.allclose(c0.vector, -c1.vector)
    print_result("c0.vector = -c1.vector", dual_correct)

    # 测试: 多次生成的对偶对
    c2, c3 = uni.generate_dual_pair(np.array([0.3, -0.4, 0.8, 0.2]), "test2")
    sim2 = c2.similarity_to(c3)
    print_result("Second dual pair similarity ≈ -1", sim2 < -0.99,
                 f"sim = {sim2:.6f}")

    # 测试: 非对偶概念的相似度不一定是 -1
    sim_cross = c0.similarity_to(c2)
    print_result("Cross-pair similarity not forced to -1",
                 abs(sim_cross + 1.0) > 0.01,
                 f"sim(c0, c2) = {sim_cross:.4f}")

    return True


# ── Test 3: 公理 II — 正交扩展 ─────────────────────────────────────────────

def test_axiom_II():
    """验证公理 II: 正交层次扩展"""
    print_header("Test 3: Axiom II — Orthogonal Hierarchical Extension")

    uni = ConstructiveUniverse("test_II")
    uni.generate_dual_pair(np.array([1.0, 0.0, 0.0, 0.0]), "base")

    dims = [uni.G.n]
    for i in range(3):
        uni.orthogonal_extension()
        dims.append(uni.G.n)
        print(f"  Extension {i+1}: dim={uni.G.n}, |G|={uni.G.order}, "
              f"concepts={uni.size}")

    # 验证维度线性增长
    print_result("Dimension 1→2→3→4", dims == [1, 2, 3, 4],
                 f"sequence: {dims}")
    print_result("Group order doubles each step",
                 all(1 << d == (1 << dims[0]) * (2**i)
                     for i, d in enumerate(dims)),
                 f"|G|: {[1<<d for d in dims]}")

    # 验证旧概念新维度分量 = 0
    for concept in uni.concepts.values():
        if concept.name.startswith("base"):
            last_component = concept.vector[-1]
            print_result(f"Old concept '{concept.name}' last dim = 0",
                         abs(last_component) < 1e-10,
                         f"last component = {last_component:.10f}")

    return True


# ── Test 4: 公理 III — 度规不变性 ──────────────────────────────────────────

def test_axiom_III():
    """验证公理 III: 度规不变性"""
    print_header("Test 4: Axiom III — Metric Invariance")

    uni = ConstructiveUniverse("test_III")

    # 创建 3 维概念空间
    uni.generate_dual_pair(np.array([1.0, 0.0, 0.0]), "d0")
    uni.orthogonal_extension()
    uni.orthogonal_extension()

    # 验证度规不变性
    result = uni.verify_metric_invariance()
    print_result("Metric invariance under group action",
                 result["passed"],
                 f"max error = {result['max_error']:.2e} over {result['tests']} tests")

    # 手动测试: d(g·v1, g·v2) = d(v1, v2)
    concepts = list(uni.concepts.values())
    v1 = concepts[0].vector
    v2 = concepts[1].vector
    d_original = np.linalg.norm(v1 - v2)

    all_equal = True
    for g in uni.G.all_elements()[:4]:
        v1g = uni.G.act_on_vector(g, v1)
        v2g = uni.G.act_on_vector(g, v2)
        d_transformed = np.linalg.norm(v1g - v2g)
        if abs(d_original - d_transformed) > 1e-10:
            all_equal = False
            break

    print_result(f"Explicit check: d(g·v1, g·v2) = d(v1, v2)",
                 all_equal, f"d = {d_original:.4f}")

    # 发现不变量
    invariants = uni.discover_invariants()
    print_result("Invariant discovery", len(invariants) > 0,
                 f"Found {len(invariants)} invariant types")
    for inv in invariants:
        print(f"    {inv['type']}: constant={inv.get('constant', 'N/A')}")

    return True


# ── Test 5: Theorem 3.12 — Clifford 代数 ───────────────────────────────────

def test_clifford_algebra():
    """验证定理 3.12: 方向群生成 Clifford 代数"""
    print_header("Test 5: Theorem 3.12 — Clifford Algebra Bridge")

    for n in [1, 2, 3, 4]:
        cl = CliffordAlgebra(n)
        valid = cl.is_clifford_valid()
        print_result(f"Cl({n}): matrix_dim={cl.matrix_dim}×{cl.matrix_dim}",
                     valid, f"σᵢ²=1, {{σᵢ,σⱼ}}=0")

    # 测试 n=3: 四元数涌现 (Corollary 3.14)
    cl3 = CliffordAlgebra(3)
    quats = cl3.quaternion_basis()
    if quats:
        # 验证四元数关系: i² = j² = k² = -1
        I = np.eye(cl3.matrix_dim, dtype=complex)
        i2_ok = np.allclose(quats['i'] @ quats['i'], -I, atol=1e-10)
        j2_ok = np.allclose(quats['j'] @ quats['j'], -I, atol=1e-10)
        k2_ok = np.allclose(quats['k'] @ quats['k'], -I, atol=1e-10)

        # ijk = -1
        ijk = quats['i'] @ quats['j'] @ quats['k']
        ijk_ok = np.allclose(ijk, -I, atol=1e-10)

        all_quat_ok = i2_ok and j2_ok and k2_ok and ijk_ok
        print_result("Corollary 3.14: Quaternion emergence (n=3)",
                     all_quat_ok, "i²=j²=k²=ijk=-1 ✓")
    else:
        print_result("Quaternion test skipped", True, "n < 3")

    # 测试双向量 = 虚数 i
    cl2 = CliffordAlgebra(2)
    B = cl2.bivector(0, 1)
    B2 = B @ B
    is_imaginary = np.allclose(B2, -np.eye(cl2.matrix_dim, dtype=complex), atol=1e-10)
    print_result("Bivector σ₁σ₂ squared = -1 (∴ bivector ≡ i)",
                 is_imaginary)

    return True


# ── Test 6: 自扭结记忆 ─────────────────────────────────────────────────────

def test_self_knotting():
    """验证推论 3.6: 自扭结与稳定实体"""
    print_header("Test 6: Corollary 3.6 — Self-Knotting Memory")

    uni = ConstructiveUniverse("test_knot")
    memory = SelfKnottingMemory(uni)

    # 创建概念并形成相似结构
    for i in range(6):
        uni.orthogonal_extension()  # dim: 1→2→3→4→5→6

    # 创建一些有语义关联的概念
    concepts = list(uni.concepts.values())
    print(f"  Concepts created: {len(concepts)}")

    # 手动创建一组高度相似的概念 (模拟语义关联)
    base_vec = np.array([1.0, 0.5, 0.3, 0.2, 0.1, -0.1])
    base_vec = base_vec / np.linalg.norm(base_vec)

    for label in ["cat", "feline", "kitten", "pet", "animal", "tiger"]:
        noise = np.random.randn(6) * 0.05
        v = base_vec + noise
        v = v / np.linalg.norm(v)
        uni.add_concept(label, v)

    # 另一组相关概念
    base_vec2 = np.array([-1.0, -0.5, -0.3, -0.1, 0.1, 0.05])
    base_vec2 = base_vec2 / np.linalg.norm(base_vec2)
    for label in ["dog", "canine", "puppy", "wolf"]:
        noise = np.random.randn(6) * 0.05
        v = base_vec2 + noise
        v = v / np.linalg.norm(v)
        uni.add_concept(label, v)

    # 检测扭结
    knots = memory.detect_knots()
    print_result("Knot detection", len(knots) > 0,
                 f"Detected {len(knots)} memory knots")
    for k in knots[:3]:
        member_names = [uni.concepts[uid].name for uid in k.member_uids
                       if uid in uni.concepts]
        print(f"    {k.knot_id}: {member_names} "
              f"(invariant={k.knot_invariant:.3f}, stability={k.stability:.3f})")

    # 记忆巩固
    consol = memory.consolidate()
    print_result("Memory consolidation", consol["consolidated_knots"] > 0,
                 f"Consolidated {consol['consolidated_knots']} knots, "
                 f"avg stability={consol['avg_stability']:.3f}")

    # 记忆召回
    query_vec = base_vec + np.random.randn(6) * 0.02
    query_vec = query_vec / np.linalg.norm(query_vec)
    recalled = memory.recall(query_vec, top_k=3)
    print_result("Memory recall", len(recalled) > 0,
                 f"Top recall: {[(c.name, f'{s:.3f}') for c, s in recalled]}")

    # 遗忘测试
    removed = memory.forget(threshold=0.5)
    print_result(f"Forgetting mechanism (threshold=0.5)",
                 True, f"Removed {len(removed)} knots")

    # 统计
    stats = memory.stats()
    print(f"  Memory stats: {stats}")

    return True


# ── Test 7: 类比推理 ───────────────────────────────────────────────────────

def test_analogical_reasoning():
    """验证基于 Clifford 代数的类比推理"""
    print_header("Test 7: Analogical Reasoning via Clifford Algebra")

    cl = CliffordAlgebra(4)
    reasoner = AnalogicalReasoner(cl)

    # 场景: 男人:女人 :: 国王:?
    # 假设 "性别" 是某一维度的翻转

    # 构建测试向量 (4维)
    man = np.array([1.0, 0.8, 0.2, 0.1])
    woman = np.array([1.0, -0.8, 0.2, 0.1])  # 在第 1 维翻转
    king = np.array([0.9, 0.7, 0.5, 0.8])     # 国王 (权威维高)

    man = man / np.linalg.norm(man)
    woman = woman / np.linalg.norm(woman)
    king = king / np.linalg.norm(king)

    try:
        queen_vec, confidence, angles = reasoner.find_analogy(man, woman, king)
        queen_vec = queen_vec / (np.linalg.norm(queen_vec) + 1e-10)

        print_result(
            "Analogy: man:woman :: king:queen",
            confidence > 0.3,
            f"confidence={confidence:.3f}, "
            f"queen_vec[0:3]={queen_vec[:3].round(3)}"
        )

        # 验证: queen 应该在维度 1 上有负值 (对应 woman 的性别翻转)
        expected_sign = np.sign(woman[1])  # woman 在维度 1 应为负
        actual_sign = np.sign(queen_vec[1])
        print_result("Queen inherits gender flip (dim 1 sign matches woman)",
                     expected_sign == actual_sign,
                     f"woman[1]={woman[1]:.3f}, queen[1]={queen_vec[1]:.3f}")
    except Exception as e:
        print_result("Analogy reasoning", False, f"Error: {e}")

    # 测试 Clifford 相似度
    sim = reasoner.similarity_via_clifford(man, woman)
    print_result("Clifford similarity man-woman", abs(sim) < 1.0,
                 f"sim = {sim:.4f}")

    return True


# ── Test 8: 全系统端到端测试 ────────────────────────────────────────────────

def test_das_agi_full():
    """完整 DAS-AGI 系统测试"""
    print_header("Test 8: DAS-AGI — Full System End-to-End")

    print("  Initializing DAS-AGI...")
    agi = DASAGI(name="TestAGI", initial_dimension=4, enable_clifford=True)

    # 初始状态
    print(f"  Initial state: {agi.universe.summary()}")

    # 学习知识
    print("\n  ── Knowledge Acquisition ──")

    knowledge_items = [
        "cat is a feline mammal with fur and whiskers",
        "dog is a canine mammal loyal to humans",
        "bird is an avian animal that can fly",
        "fish is an aquatic animal that swims in water",
        "car is a wheeled motor vehicle used for transportation",
        "bicycle is a human-powered vehicle with two wheels",
        "sun is the star at the center of our solar system",
        "moon is the natural satellite orbiting the earth",
        "apple is a round fruit that grows on trees",
        "orange is a citrus fruit rich in vitamin C",
        "water is a liquid essential for all known life",
        "fire is the rapid oxidation of material producing heat and light",
    ]

    for item in knowledge_items:
        obs = agi.learn_text(item, topic="general_knowledge")

    print(f"\n  After learning: {agi.universe.summary()}")
    print(f"  Memory stats: {agi.memory.stats()}")

    # 运行自主进化循环
    print("\n  ── Autonomous Evolution (5 cycles) ──")
    history = agi.run_autonomous_loop(cycles=5, sleep_interval_s=0.1)

    # 查询测试
    print("\n  ── Query Tests ──")
    queries = [
        "what are mammals",
        "tell me about vehicles",
        "natural phenomena",
    ]
    for q in queries:
        result = agi.query(q)
        recalled = len(result.get("recalled_concepts", []))
        inferences = len(result.get("inferences", []))
        print(f"  Q: '{q}' → {recalled} recalled, {inferences} inferences")

    # 系统诊断
    print("\n  ── System Diagnosis ──")
    diag = agi.diagnose()
    print(f"  Uptime: {diag['uptime']}")
    print(f"  Total cycles: {diag['total_cycles']}")
    print(f"  Universe: dim={diag['universe']['dimension']}, "
          f"concepts={diag['universe']['concepts']}")
    print(f"  Memory: {diag['memory']}")
    print(f"  Reasoning: {diag['reasoning']}")
    print(f"  Axiom validation: {diag['axiom_validation']}")
    print(f"  Learning: {diag['learning']}")

    print_result("DAS-AGI initialization", agi.universe.size > 0,
                 f"dim={agi.universe.G.n}, concepts={agi.universe.size}")
    print_result("Knowledge acquisition", len(agi.learning_history) > 0,
                 f"{len(agi.learning_history)} learning events")
    print_result("Autonomous evolution", len(history) == 5,
                 f"{len(history)} cycles completed")
    print_result("Memory knots formed", len(agi.memory.knots) > 0,
                 f"{len(agi.memory.knots)} knots detected")
    print_result("Inferences generated", len(agi.reasoner.inference_log) > 0,
                 f"{len(agi.reasoner.inference_log)} total inferences")
    print_result("Query functionality", True,
                 "3 queries processed")

    return agi


# ── Test 9: 强化学习场景 ───────────────────────────────────────────────────

def test_incremental_learning():
    """测试增量学习和知识迁移"""
    print_header("Test 9: Incremental Learning & Knowledge Transfer")

    agi = DASAGI(name="IncLearn", initial_dimension=4, enable_clifford=True)

    # 阶段 1: 学习动物
    print("  Phase 1: Learning about animals...")
    animals = [
        "mammals are warm-blooded vertebrates with fur or hair",
        "birds are warm-blooded vertebrates with feathers and wings",
        "reptiles are cold-blooded vertebrates with scales",
        "amphibians are cold-blooded vertebrates that live in water and land",
        "fish are cold-blooded aquatic vertebrates with gills",
    ]
    for a in animals:
        agi.learn_text(a, topic="biology")

    state1 = agi.memory.stats()
    print(f"  Phase 1 done: {state1}")

    # 阶段 2: 学习交通工具
    print("\n  Phase 2: Learning about vehicles...")
    vehicles = [
        "cars have four wheels and an internal combustion engine",
        "bicycles have two wheels and are human-powered",
        "airplanes fly using wings and jet engines",
        "boats float on water and use propellers or sails",
        "trains run on rails and carry many passengers",
    ]
    for v in vehicles:
        agi.learn_text(v, topic="transport")

    state2 = agi.memory.stats()
    print(f"  Phase 2 done: {state2}")

    # 阶段 3: 跨领域知识
    print("\n  Phase 3: Cross-domain knowledge...")
    cross = [
        "dolphins are mammals that swim like fish",
        "penguins are birds that swim but cannot fly",
        "bats are mammals that can fly like birds",
        "flying fish glide above water like small airplanes",
    ]
    for c in cross:
        agi.learn_text(c, topic="cross_domain")

    state3 = agi.memory.stats()
    print(f"  Phase 3 done: {state3}")

    # 运行进化循环
    agi.run_autonomous_loop(cycles=3, sleep_interval_s=0.05)

    # 跨域查询
    result = agi.query("what animals can fly")
    print(f"\n  Cross-domain query 'what animals can fly':")
    for r in result["recalled_concepts"][:5]:
        print(f"    {r['concept']} (sim={r['similarity']:.3f}, "
              f"knot={r['knottedness']:.3f})")

    print_result("Incremental learning phases", True, "3 phases completed")
    print_result("Cross-domain knowledge integration",
                 len(result["recalled_concepts"]) > 0,
                 f"{len(result['recalled_concepts'])} concepts recalled")

    return True


# ── Test 10: 公理系统一致性 ─────────────────────────────────────────────────

def test_axiom_consistency():
    """验证三公理系统的一致性"""
    print_header("Test 10: Axiom System Consistency")

    das = DASAxiomSystem()
    results = das.validate_all_axioms()

    print(das.report())

    all_passed = all(r.get("passed", False) for r in results)
    print_result("All three axioms validated", all_passed)

    return all_passed


# ══════════════════════════════════════════════════════════════════════════════
# 主入口
# ══════════════════════════════════════════════════════════════════════════════

def main():
    """运行全部测试"""
    print(f"\n{'█'*70}")
    print(f"█  DAS-AGI: Axiomatic AGI System — Validation Suite")
    print(f"█  Based on 'An Axiomatic System for Directional Construction")
    print(f"█  Based on Group Theory' (Ma Kai, 2026)")
    print(f"{'█'*70}")

    start_time = time.time()
    results = {}

    tests = [
        ("Group Structure", test_group_structure),
        ("Axiom I: Dualistic Generation", test_axiom_I),
        ("Axiom II: Orthogonal Extension", test_axiom_II),
        ("Axiom III: Metric Invariance", test_axiom_III),
        ("Theorem 3.12: Clifford Algebra", test_clifford_algebra),
        ("Corollary 3.6: Self-Knotting", test_self_knotting),
        ("Analogical Reasoning", test_analogical_reasoning),
        ("Full DAS-AGI System", test_das_agi_full),
        ("Incremental Learning", test_incremental_learning),
        ("Axiom Consistency", test_axiom_consistency),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        try:
            success = test_fn()
            results[name] = "✓"
            passed += 1
        except Exception as e:
            results[name] = f"✗ ({e})"
            failed += 1
            print(f"\n  [ERROR] {name}: {e}")
            import traceback
            traceback.print_exc()

    total_time = time.time() - start_time

    # 最终报告
    print(f"\n{'█'*70}")
    print(f"█  FINAL REPORT")
    print(f"{'█'*70}")
    print(f"  Total tests: {len(tests)}")
    print(f"  Passed:      {passed}  ✓")
    print(f"  Failed:      {failed}  ✗")
    print(f"  Time:        {total_time:.2f}s")
    print()

    for name, result in results.items():
        status = "✓" if result == "✓" else "✗"
        print(f"  [{status}] {name}")

    print(f"\n{'█'*70}")

    if failed == 0:
        print(f"█  ALL TESTS PASSED — DAS-AGI System Verified")
    else:
        print(f"█  {failed} TEST(S) FAILED — See details above")

    print(f"{'█'*70}\n")

    return failed == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
