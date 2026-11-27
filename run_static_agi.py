#!/usr/bin/env python3
"""
静态时间自主进化会话 — 无穷维调度入口
=====================================

用真实语素语料驱动 DAS-AGI, 进化事件由结构状态向量上的关系谓词触发
(非墙钟): 学习(概念稀疏) / 正交扩展(概念饱和) / 能力验证(维度变化) /
记忆巩固(扭结积累) —— 到达结构不动点时"时间停止"。

用法:
  python3 run_static_agi.py --max-steps 40      # 结构步上限
  python3 run_static_agi.py --no-verify         # 跳过能力验证 (加速)

日志: das_agi_logs/static_time.jsonl
"""

import os
import sys
import json
import argparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)


def main():
    parser = argparse.ArgumentParser(description="静态时间自主进化会话")
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    from das_agi.agi import DASAGI
    from das_agi.real_corpus import read_corpus_chunks

    agi = DASAGI(name="StaticTime", initial_dimension=3, enable_clifford=False)
    chunks = read_corpus_chunks(max_chunks=200)
    log_path = os.path.join(BASE_DIR, "das_agi_logs", "static_time.jsonl")

    def state():
        u = agi.universe
        return {"dim": u.G.n, "concepts": u.size,
                "density": u.size / max(u.G.n, 1),
                "knots": len(agi.memory.knots)}

    def relational_events():
        s = state()
        ev = []
        if s["density"] < 3:
            ev.append("learn")
        if s["density"] >= 6 and s["dim"] < 10:
            ev.append("extend")
        if s["dim"] != agi._last_verified_dim:
            ev.append("verify")
        if s["knots"] >= 200:
            ev.append("consolidate")
        return ev, s

    agi._last_verified_dim = 3
    chunk_idx = [0]
    events_log = []
    steps = 0
    fixed_point = False

    print("═" * 72)
    print("  🌀 静态时间自主进化会话 (无穷维关系调度)")
    print("═" * 72)

    while steps < args.max_steps:
        ev, s = relational_events()
        if not ev:
            fixed_point = True
            print(f"  ◼ 结构不动点: {s} — 无关系谓词触发, 时间停止")
            break
        for e in ev:
            if e == "learn" and chunk_idx[0] < len(chunks):
                chunk = chunks[chunk_idx[0]]
                chunk_idx[0] += 1
                obs = agi.learn_text(chunk, topic="real_corpus",
                                     source="papers_md")
                events_log.append({"event": "learn", "state": state(),
                                   "concepts_added": obs.concepts_added,
                                   "knots_added": obs.knots_detected})
                print(f"  ◉ learn  <- 真实语料块 #{chunk_idx[0]} "
                      f"(+{obs.concepts_added} 概念)")
            elif e == "extend":
                agi.universe.orthogonal_extension(force=True)
                events_log.append({"event": "extend", "state": state()})
                print(f"  ◈ extend -> dim={state()['dim']} (公理 II)")
            elif e == "verify" and not args.no_verify:
                from das_agi.capability_system import CapabilitySystem
                cs = CapabilitySystem(enable_llm=False)
                r = cs.verify()
                agi._last_verified_dim = state()["dim"]
                events_log.append({"event": "verify", "state": state(),
                                   "pass": r["total_pass"], "all_ok": r["all_ok"]})
                print(f"  ✔ verify (维度变化): {r['total_pass']} 项能力验证通过")
            elif e == "consolidate":
                for _ in range(2):
                    agi.evolution_cycle(sleep_s=0.01)
                events_log.append({"event": "consolidate", "state": state()})
                print(f"  ≡ consolidate (扭结固化)")
        steps += 1

    if not fixed_point:
        print(f"  … 达到步数上限 {args.max_steps}")

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a") as f:
        f.write(json.dumps({"session": "static_time", "steps": steps,
                            "fixed_point": fixed_point,
                            "final_state": state(),
                            "events": events_log},
                           ensure_ascii=False) + "\n")
    print("─" * 72)
    print(f"  终态: {state()}")
    print(f"  事件: {[e['event'] for e in events_log]}")
    print(f"  日志: {log_path}")
    print("═" * 72)


if __name__ == "__main__":
    main()
