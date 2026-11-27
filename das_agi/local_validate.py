"""
本地化 AGI 能力验证套件 (完全离线)

运行: python3 -m das_agi.local_validate

验证内容:
  1. 18 项认知能力基准 (感知/注意/记忆/学习/五类推理/规划/工具/元认知/
     动机/交流/创造力/自我进化/DAS整合)
  2. 持久化: 状态保存/恢复与跨会话身份同一性
  3. 确定性: 同种子初始化完全可复现
  4. 本地化: 零云端依赖 (未加载 LLM/维基/sklearn 模块)
"""

import sys
import os
import json
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from das_agi.local_agi import LocalAGI


def main():
    print("=" * 64)
    print("本地化 AGI 能力验证 (完全离线)")
    print("=" * 64)
    agi = LocalAGI(dim=6, seed=42)
    bench = agi.capability_benchmark()
    results = []
    for name, ok, detail in bench["tasks"]:
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] {name}")
        if not ok:
            print(f"       {detail}")
        results.append(ok)

    # 附加 1: 状态保存/恢复
    try:
        tmp = os.path.join(tempfile.gettempdir(), "local_agi_state_test.json")
        agi.save_state(tmp)
        agi2 = LocalAGI(dim=6, seed=42)
        loaded = agi2.load_state(tmp)
        names1 = {c.name for c in agi.universe.concepts.values()}
        names2 = {c.name for c in agi2.universe.concepts.values()}
        ok = (loaded and agi2.universe.G.n == agi.universe.G.n
              and agi2.universe.size == agi.universe.size
              and names1 == names2
              and len(agi2.beliefs.facts) == len(agi.beliefs.facts)
              and agi2.total_steps == agi.total_steps)
        r2 = agi2.step("计算 2+3")
        ok = ok and "5" in r2["response"]
        os.remove(tmp)
    except Exception as e:
        ok = False
        print("       状态恢复异常:", e)
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] 持久化: 状态保存/恢复与跨会话身份同一性")

    # 附加 2: 确定性
    try:
        a = LocalAGI(dim=4, seed=7)
        b = LocalAGI(dim=4, seed=7)
        na = sorted(c.name for c in a.universe.concepts.values())
        nb = sorted(c.name for c in b.universe.concepts.values())
        ok = a.universe.size == b.universe.size and na == nb
    except Exception as e:
        ok = False
        print("       确定性异常:", e)
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] 确定性: 同种子初始化完全可复现")

    # 附加 3: 完全本地化 (未加载外部依赖模块)
    banned = ["das_agi.llm_bridge", "das_agi.local_llm", "das_agi.autonomous",
              "das_agi.embedding", "sklearn", "urllib.request"]
    loaded = [m for m in banned if m in sys.modules]
    ok = not loaded
    if loaded:
        print("       检测到外部模块:", loaded)
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] 本地化: 零云端依赖 (未加载 LLM/维基/sklearn 模块)")

    # 附加 4: 谱完备性定理 (DAS 数学核心的可学习性基础, 3 项)
    try:
        from das_agi.spectral import verify_spectral_theorems
        for name, ok, detail in verify_spectral_theorems():
            results.append(ok)
            print(f"[{'PASS' if ok else 'FAIL'}] {name}")
            if not ok:
                print(f"       {detail}")
    except Exception as e:
        results.append(False)
        print(f"[FAIL] 谱定理验证异常: {e}")

    # 附加 5: 对抗实验 (结构优势的可证伪检验)
    try:
        from das_agi.spectral import run_experiment
        res = run_experiment(10, "parity3", 64, max_degree=3, max_terms=1)
        ok = res["das_omp"] >= 0.99 and res["knn_memory"] <= 0.7
        results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] 对抗实验: 稀疏谱函数上 DAS 谱学习显著优于记忆基线")
        print(f"       DAS OMP={res['das_omp']:.3f} vs 1-NN 记忆={res['knn_memory']:.3f} "
              f"(n=10, m=64, 留出 960 点)")
    except Exception as e:
        results.append(False)
        print(f"[FAIL] 对抗实验异常: {e}")

    # 附加 6: 模式学习工具端到端 (运行时获得新机制)
    try:
        ex = [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
              [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]]
        lab = [0, 1, 0, 1, 1, 0, 1, 0]
        out = agi.use_tool("learn_pattern", {"name": "bm_parity",
                                             "examples": json.dumps(ex),
                                             "labels": json.dumps(lab)})
        ok = (out.get("ok") and "x0 XOR x2" in out.get("output", "")
              and "MDL" in out.get("output", ""))
        results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] 模式学习: MDL 选阶 + 发现 x0 XOR x2 结构")
        if not ok:
            print(f"       {out}")
    except Exception as e:
        results.append(False)
        print(f"[FAIL] 模式学习异常: {e}")

    # 附加 7: 自我行为建模 (从自身情景记忆学习, 留出集评估)
    try:
        for i in range(12):
            if i % 2 == 0:
                agi.step(f"计算 {i}*{i + 1}+1")
            else:
                agi.step(f"回忆: 第{i}号事件")
        r = agi.step("模式发现: 从情景记忆中学习自我行为模式")
        ok = (r["success"] and "自我模型发现完成" in r["response"]
              and "谱熵" in r["response"])
        # 认识驱动闭环 (Friston 重述): 自模型准确率反向驱动动机
        # 注意两步 EMA: 模式发现步自身更新一次, 下一步再更新一次
        agi.step("计算 7*8+1")
        acc = float(agi.patterns["self_model"]["accuracy"])
        e1 = 0.45 + 0.1 * (1.0 - acc)
        expected = 0.9 * e1 + 0.1 * (1.0 - acc)
        got = agi.motivation.values.get("epistemic", -1)
        ok = ok and abs(got - expected) < 0.01
        results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] 自我建模 + 认识驱动闭环: "
              f"自模型驱动自身改进 (奇异环)")
        if not ok:
            print(f"       {r['response'][:120]}")
            print(f"       epistemic={got:.3f}, 期望 {expected:.3f}")
    except Exception as e:
        results.append(False)
        print(f"[FAIL] 自我建模异常: {e}")

    # 附加 8: 对称发现 (Noether 重述: 无关坐标 = 不变性)
    try:
        ex2 = [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
               [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]]
        lab2 = [0, 0, 0, 0, 0, 0, 1, 1]
        out = agi.use_tool("learn_pattern", {"name": "bm_and",
                                             "examples": json.dumps(ex2),
                                             "labels": json.dumps(lab2)})
        ok = (out.get("ok") and "不依赖坐标: [2]" in out.get("output", "")
              and "谱熵" in out.get("output", ""))
        results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] 对称发现: 报告无关坐标 [2] (Noether 重述)")
        if not ok:
            print(f"       {out}")
    except Exception as e:
        results.append(False)
        print(f"[FAIL] 对称发现异常: {e}")

    # 附加 9: 自然任务谱结构两极分化 (可证伪问题 Q-A 的实测回答)
    try:
        from das_agi.spectral_natural import analyze
        r_low = analyze("lfsr_next")
        r_mod = analyze("mod3")
        r_dense = analyze("dense")
        ok = (r_low["omp_acc"] >= 0.9 and r_mod["omp_acc"] <= 0.7
              and r_dense["omp_acc"] <= 0.7)
        results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] 自然任务两极分化: 低谱阶任务 DAS 样本高效, 密集任务无优势")
        print(f"       线性序列 OMP={r_low['omp_acc']:.3f} vs 周期谓词={r_mod['omp_acc']:.3f}, "
              f"随机={r_dense['omp_acc']:.3f} (n=8, m=48)")
    except Exception as e:
        results.append(False)
        print(f"[FAIL] 自然任务探测异常: {e}")

    # 附加 10: 实用助手 CSV 模式学习技能 (端到端)
    try:
        import csv as _csv
        import tempfile as _tf
        tmp = os.path.join(_tf.gettempdir(), "das_assistant_demo.csv")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = _csv.writer(f)
            w.writerow(["x0", "x1", "x2", "label"])
            for a in range(2):
                for b in range(2):
                    for c in range(2):
                        for _ in range(2):
                            w.writerow([a * 10 + 1, b * 10 + 2, c * 10 + 3, a ^ c])
        from das_agi.local_assistant import LocalAssistant
        assistant = LocalAssistant(resume=False, dim=4, seed=42)
        resp = assistant.handle("模式学习 " + tmp)
        ok = "x0 XOR x2" in resp and "留出准确率" in resp
        results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] 实用助手: CSV 模式学习发现 x0 XOR x2 结构")
        if not ok:
            print(f"       {resp[:140]}")
        os.remove(tmp)
    except Exception as e:
        results.append(False)
        print(f"[FAIL] 助手技能异常: {e}")

    total = len(results)
    passed = sum(1 for x in results if x)
    score = 100.0 * passed / total
    grade = "S" if score >= 90 else ("A" if score >= 80 else
            ("B" if score >= 70 else ("C" if score >= 60 else "D")))
    print("=" * 64)
    print(f"LOCAL AGI VALIDATE: {passed}/{total} passed ({score:.1f}%) — Grade {grade}")
    print("=" * 64)
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()

