#!/usr/bin/env python3
"""Unified Research System entry point for DAS-AGI (7-layer architecture).

Examples:
    python run_das_unified.py inventory
    python run_das_unified.py vertical-chain --seeds 3
    python run_das_unified.py benchmark --seeds 3
    python run_das_unified.py verify-backends
    python run_das_unified.py verify-lean
    python run_das_unified.py research-loop
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from das_agi.unified.cli import main

if __name__ == "__main__":
    sys.exit(main())
