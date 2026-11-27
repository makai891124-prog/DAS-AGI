"""
本地化 AGI 运行入口 (零云端依赖)

用法:
  python3 run_local_agi.py --demo              # 演示会话 (多能力展示)
  python3 run_local_agi.py --benchmark         # 18 项能力基准并保存报告
  python3 run_local_agi.py --session 20        # 自主运行 20 个认知循环
  python3 run_local_agi.py --interactive       # 交互 REPL
  python3 run_local_agi.py --resume            # 从上次状态恢复
  python3 run_local_agi.py --dim 6 --seed 7    # 自定义维度与种子
"""

import sys
import os
import json
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from das_agi.local_agi import LocalAGI, now_iso, LOG_DIR


def run_demo(agi):
    print("=" * 64)
    print("本地化 DAS-AGI 演示: 无云端依赖的通用认知系统")
    print("=" * 64)
    tasks = [
        "你好",
        "记住: 拓扑不变量描述空间在连续形变下的性质",
        "计算 12*34+5",
        "公理一是什么?",
        "回忆: 公理",
        "创意: 时间",
        "改进",
        "状态",
    ]
    for t in tasks:
        r = agi.step(t)
        print(f"[用户] {t}")
        print(f"[AGI 意图={r['intent']} 奖励={r['reward']:.1f}] {r['response']}")
        print("-" * 64)
    agi.save_state()
    print("状态已保存:", agi.save_path)


def run_benchmark(agi, quiet=False):
    bench = agi.capability_benchmark()
    for name, ok, detail in bench["tasks"]:
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] {name}")
        if not quiet or not ok:
            print(f"       {detail}")
    print("-" * 64)
    print(f"本地化 AGI 能力基准: {bench['passed']}/{bench['total']} "
          f"({bench['score']:.1f}%) 评级 {bench['grade']}")
    os.makedirs(LOG_DIR, exist_ok=True)
    report_path = os.path.join(
        LOG_DIR, f"local_benchmark_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"benchmark": bench, "stats": agi.stats()}, f,
                  ensure_ascii=False, indent=2)
    print("报告已保存:", report_path)
    return bench


def run_session(agi, n, quiet=False):
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, "local_agi_log.jsonl")
    with open(log_path, "a", encoding="utf-8") as log:
        for i in range(1, n + 1):
            try:
                r = agi.autonomous_cycle()
                ev = {
                    "t": now_iso(), "step": r["step"], "intent": r["intent"],
                    "input": r.get("input", ""), "reward": r["reward"],
                    "new_concepts": r.get("new_concepts", 0),
                    "concepts": agi.universe.size, "dim": agi.universe.G.n,
                    "valence": round(agi.affect.valence, 3),
                }
                log.write(json.dumps(ev, ensure_ascii=False) + chr(10))
                log.flush()
                if not quiet:
                    print(f"[{i}/{n}] 目标={r['intent']} 奖励={r['reward']:.1f} "
                          f"概念={agi.universe.size} 维度={agi.universe.G.n} "
                          f"| {r['response'][:60]}")
            except KeyboardInterrupt:
                print("收到中断, 保存状态...")
                break
            except Exception as ex:
                print(f"[{i}/{n}] 循环异常: {ex}")
    agi.save_state()
    print("会话结束, 状态已保存:", agi.save_path)
    print("日志:", log_path)


def run_interactive(agi):
    print("本地化 DAS-AGI 交互模式 (输入 exit 退出)")
    while True:
        try:
            text = input("本地AGI> ")
        except (EOFError, KeyboardInterrupt):
            break
        text = text.strip()
        if not text:
            continue
        if text.lower() in ("exit", "quit", "退出"):
            break
        r = agi.step(text)
        print(r["response"])
    agi.save_state()
    print("状态已保存:", agi.save_path)


def main():
    parser = argparse.ArgumentParser(description="本地化 DAS-AGI (零云端依赖)")
    parser.add_argument("--demo", action="store_true", help="演示会话")
    parser.add_argument("--benchmark", action="store_true", help="能力基准")
    parser.add_argument("--session", type=int, default=0, metavar="N",
                        help="自主运行 N 个认知循环")
    parser.add_argument("--interactive", action="store_true", help="交互 REPL")
    parser.add_argument("--resume", action="store_true", help="从上次状态恢复")
    parser.add_argument("--dim", type=int, default=6, help="初始维度 (默认 6)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子 (默认 42)")
    parser.add_argument("--save", default="", help="状态文件路径 (可选)")
    parser.add_argument("--quiet", action="store_true", help="精简输出")
    args = parser.parse_args()

    save_path = args.save or os.path.join("das_agi_state", "local_agi_state.json")
    agi = LocalAGI(dim=args.dim, seed=args.seed, save_path=save_path)
    if args.resume:
        if agi.load_state():
            print("已从状态恢复:", save_path)
        else:
            print("未找到状态文件, 全新启动:", save_path)

    if args.demo:
        run_demo(agi)
    elif args.benchmark:
        bench = run_benchmark(agi, quiet=args.quiet)
        sys.exit(0 if bench["passed"] == bench["total"] else 1)
    elif args.session > 0:
        run_session(agi, args.session, quiet=args.quiet)
    elif args.interactive:
        run_interactive(agi)
    else:
        run_demo(agi)


if __name__ == "__main__":
    main()

