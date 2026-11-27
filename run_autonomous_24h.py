#!/usr/bin/env python3
"""
DAS-AGI 24小时全自主进化 — 直接运行脚本

用法:
    python3 run_autonomous_24h.py
    python3 run_autonomous_24h.py --hours 1  (测试模式)
"""
import sys, os, time, signal, argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Tee: 同时输出到 stdout 和日志文件 ──────────────────────
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "das_agi_24h_run.log")

class Tee:
    """同时写入 stdout/stderr 和日志文件"""
    def __init__(self, filepath):
        self.file = open(filepath, 'a', buffering=1)  # line-buffered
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

tee = Tee(LOG_PATH)
sys.stdout = tee
sys.stderr = tee

from das_agi.autonomous import AutonomousLearner

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hours', type=float, default=24.0)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--no-wiki', action='store_true')
    args = parser.parse_args()

    print(f'[DAS-24h] Initializing {args.hours}h autonomous evolution...', flush=True)

    learner = AutonomousLearner(
        save_dir='./das_agi_state',
        log_dir='./das_agi_logs',
        initial_dim=4,
        enable_wikipedia=not args.no_wiki,
    )

    # 24小时配置
    learner.SESSION_INTERVAL_MIN_S = 120
    learner.SESSION_INTERVAL_MAX_S = 300
    learner.SAVE_INTERVAL_S = 1800
    learner.SLEEP_HOURS_START = 99
    learner.SLEEP_HOURS_END = 99
    learner.EVOLUTION_CYCLES_PER_SESSION = 2

    def shutdown(sig, frame):
        print('\n[DAS-24h] Graceful shutdown...', flush=True)
        learner.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    print(f'[DAS-24h] Starting main loop...', flush=True)

    try:
        report = learner.run(
            duration_hours=args.hours,
            resume=args.resume,
            verbose=True,
        )
        print(f'\n[DAS-24h] COMPLETE: {report["session_info"]["total_sessions"]} sessions, '
              f'{report["das_agi_state"]["concepts"]} concepts, '
              f'{report["das_agi_state"]["total_knots"]} knots', flush=True)
    except KeyboardInterrupt:
        print('\n[DAS-24h] Interrupted, saving state...', flush=True)
        learner._save_state()
    except Exception as e:
        print(f'\n[DAS-24h] ERROR: {e}', flush=True)
        import traceback
        traceback.print_exc()
        learner._save_state()

if __name__ == '__main__':
    main()
