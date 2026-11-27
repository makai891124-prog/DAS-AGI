#!/usr/bin/env python3
"""
DAS-AGI 24小时全自主进化学习 启动脚本

用法:
  # 测试运行 (1 小时)
  python3 run_24h.py --hours 1

  # 完整 24 小时运行
  python3 run_24h.py --hours 24

  # 从上次状态恢复
  python3 run_24h.py --hours 24 --resume

  # 仅用内置知识 (离线)
  python3 run_24h.py --hours 24 --no-wiki

  # 后台运行 + 日志
  nohup python3 run_24h.py --hours 24 > das_agi_24h.log 2>&1 &

  # 监控
  tail -f das_agi_24h.log
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from das_agi.autonomous import AutonomousLearner, main

if __name__ == "__main__":
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║     🧬 DAS-AGI 24h Autonomous Evolution Engine          ║
    ║                                                        ║
    ║  Based on: An Axiomatic System for Directional          ║
    ║  Construction Based on Group Theory (Ma Kai, 2026)      ║
    ║                                                        ║
    ║  Axiom I:   Dualistic Generation (Z₂ symmetry)          ║
    ║  Axiom II:  Orthogonal Hierarchical Extension           ║
    ║  Axiom III: Metric Invariance and Decoupling             ║
    ║  Theorem 3.12: Clifford Algebra Bridge                   ║
    ║  Corollary 3.6:  Self-Knotting Memory                   ║
    ╚══════════════════════════════════════════════════════════╝
    """)
    main()
