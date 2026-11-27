#!/usr/bin/env python3
"""
DAS-AGI 统一全自主进化引擎 — 运行入口

五维进化: 知识 | 代码 | 推理 | 结构 | 论文

用法:
  python3 run_unified_agi.py --test-mode --no-wiki   # 快速全链路验证
  python3 run_unified_agi.py --hours 24              # 完整 24h 进化
  python3 run_unified_agi.py --hours 24 --resume     # 从上次状态恢复
  python3 run_unified_agi.py --hours 24 --no-llm     # 离线模式 (确定性进化)
  python3 run_unified_agi.py --forever               # 永久运行

后台运行:
  nohup python3 run_unified_agi.py --hours 24 > das_agi_unified_run.log 2>&1 &

监控:
  tail -f das_agi_unified_run.log
  tail -f das_agi_logs/evolution_log.jsonl
"""
import sys
import os
import time
import signal
import argparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

LOG_PATH = os.path.join(BASE_DIR, "das_agi_unified_run.log")


class Tee:
    """同时写入 stdout/stderr 和日志文件"""
    def __init__(self, filepath):
        self.file = open(filepath, 'a', buffering=1)
        self.stdout = sys.stdout
        self.stderr = sys.stderr

    def write(self, message):
        self.stdout.write(message)
        self.file.write(message)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def close(self):
        self.file.close()


def main():
    parser = argparse.ArgumentParser(description='DAS-AGI 统一全自主进化引擎')
    parser.add_argument('--hours', type=float, default=24.0,
                        help='运行时长 (小时)')
    parser.add_argument('--forever', action='store_true', help='永久运行')
    parser.add_argument('--test-mode', action='store_true',
                        help='压缩间隔, 快速验证五维进化链路')
    parser.add_argument('--resume', action='store_true', help='从上次状态恢复')
    parser.add_argument('--no-wiki', action='store_true', help='禁用 Wikipedia')
    parser.add_argument('--no-llm', action='store_true', help='强制离线模式')
    parser.add_argument('--organic', action='store_true',
                        help='有机调度模式 (Linux CFS vruntime + 活跃度防冷却 + 合成训练)')
    parser.add_argument('--dim', type=int, default=4, help='初始维度')
    parser.add_argument('--no-tee', action='store_true', help='不写运行日志文件')
    args = parser.parse_args()

    if not args.no_tee:
        tee = Tee(LOG_PATH)
        sys.stdout = tee
        sys.stderr = tee

    from das_agi.unified_evolution import UnifiedEvolutionEngine

    print('=' * 72)
    print('  🧬 DAS-AGI Unified Autonomous Evolution Engine')
    print(f'  Start: {time.strftime("%Y-%m-%d %H:%M:%S")}')
    print(f'  Mode: {"test" if args.test_mode else "standard"}'
          f'{" + resume" if args.resume else ""}'
          f'{" + offline" if args.no_llm else ""}')
    print('=' * 72)

    engine = UnifiedEvolutionEngine(
        initial_dim=args.dim,
        enable_wikipedia=not args.no_wiki,
        enable_llm=False if args.no_llm else None,
        organic=args.organic,
    )
    if args.test_mode:
        engine.set_test_mode()

    def shutdown(sig, frame):
        print('\n[DAS-Unified] Graceful shutdown...', flush=True)
        engine.stop()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    hours = float('inf') if args.forever else args.hours

    try:
        report = engine.run(duration_hours=hours,
                            resume=args.resume,
                            verbose=True)
        print()
        print('=' * 70)
        print('  🏁 UNIFIED EVOLUTION COMPLETE')
        print(f'  Sessions:   {report["session_info"]["total_sessions"]}')
        print(f'  Concepts:   {report["das_agi_state"]["concepts"]} '
              f'(dim={report["das_agi_state"]["dimension"]})')
        ev = report['evolution']
        print(f'  Code:       {ev["code"]["evolutions"]} evolutions, '
              f'{ev["code"]["accepted"]} accepted')
        print(f'  Reasoning:  {ev["reasoning"]["cycles"]} prompt cycles')
        print(f'  Structure:  {ev["structure"]["health_checks"]} health checks')
        print(f'  Papers:     {ev["papers"]["generated"]} generated')
        print('=' * 70)
    except KeyboardInterrupt:
        print('\n[DAS-Unified] Interrupted, state saved.', flush=True)
    except Exception as e:
        print(f'\n[DAS-Unified] ERROR: {e}', flush=True)
        import traceback
        traceback.print_exc()
        try:
            engine._save_state()
        except Exception:
            pass


if __name__ == '__main__':
    main()
