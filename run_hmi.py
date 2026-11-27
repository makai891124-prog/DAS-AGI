#!/usr/bin/env python3
"""
DAS-AGI 人机工程交互控制台 — 入口
==================================

用法:
  python3 run_hmi.py            # 交互式控制台 (人类接触界面)
"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

if __name__ == "__main__":
    from das_agi.hmi import HMI
    HMI().interactive()
