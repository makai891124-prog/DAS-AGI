"""
实用本地 DAS-AGI 助手 · 运行入口

用法:
  python3 run_das_assistant.py --demo          # 演示会话 (技能全展示)
  python3 run_das_assistant.py --interactive   # 交互 REPL
  python3 run_das_assistant.py --cmd "搜索 spectral"   # 单命令模式
  python3 run_das_assistant.py --no-resume     # 全新启动
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from das_agi.local_assistant import LocalAssistant


def make_demo_csv():
    """生成演示用结构化 CSV: 前 3 列特征, 末列 = x0 XOR x2 标签"""
    path = os.path.join("das_agi_state", "demo_pattern.csv")
    rows = [["x0", "x1", "x2", "label"]]
    for a in range(2):
        for b in range(2):
            for c in range(2):
                for _ in range(2):
                    rows.append([str(a * 10 + 1), str(b * 10 + 2), str(c * 10 + 3),
                                 str(a ^ c)])
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    return path


def run_demo(assistant):
    print("═" * 60)
    print("本地 DAS-AGI 助手 · 演示 (全离线, 无云端依赖)")
    print("═" * 60)
    csv_path = make_demo_csv()
    tasks = [
        "状态",
        "计算 23*45+7",
        "记住: 谱完备性定理是 DAS 可学习性的基础",
        "笔记 下午整理自然任务谱探测结论 N1-N3",
        "搜索 谱完备性",
        f"模式学习 {csv_path}",
        "应用模式 demo_pattern 8 3 9",
        "回忆: 谱完备性",
        "报告",
    ]
    for t in tasks:
        print("> " + t)
        resp = assistant.handle(t)
        print(resp)
        print("-" * 60)


def main():
    parser = argparse.ArgumentParser(description="本地 DAS-AGI 助手")
    parser.add_argument("--demo", action="store_true", help="演示会话")
    parser.add_argument("--interactive", action="store_true", help="交互 REPL")
    parser.add_argument("--cmd", default="", help="单命令模式")
    parser.add_argument("--no-resume", action="store_true", help="不恢复状态")
    parser.add_argument("--dim", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    assistant = LocalAssistant(resume=not args.no_resume, dim=args.dim, seed=args.seed)

    if args.cmd:
        print(assistant.handle(args.cmd))
        return
    if args.demo:
        run_demo(assistant)
        return
    if args.interactive or sys.stdin.isatty() is False and not sys.stdin.isatty():
        pass
    print("本地 DAS-AGI 助手交互模式 (输入 帮助 查看菜单, 退出 结束)")
    while True:
        try:
            text = input("助手> ")
        except (EOFError, KeyboardInterrupt):
            break
        text = text.strip()
        if not text:
            continue
        resp = assistant.handle(text)
        if resp == "__EXIT__":
            break
        print(resp)
    assistant.agi.save_state()
    print("状态已保存")


if __name__ == "__main__":
    main()

