"""
DAS-AGI 统一全自主进化引擎 — 五维进化整合

把分散在各模块中的进化能力统一到一个调度循环:

  1. 知识进化 (knowledge)  — 课程调度 + Wikipedia 联网 + DAS 公理学习
  2. 代码进化 (code)       — 对偶生成 → 沙箱测试 → 裁判 → 采纳
                            (DeepSeek 生成, 离线时确定性回退)
  3. 推理进化 (reasoning)  — Prompt 变异 + 自动评估 (In-Context Learning)
  4. 结构进化 (structure)  — 健康诊断 + 自修复建议 + 能力基准
  5. 论文进化 (paper)      — 自动选题 + 真实分析 + LaTeX 生成/编译

特性:
  - 人类速度节流 (每维度独立间隔)
  - 状态持久化 / 真实恢复 (概念空间 + 课程进度 + 计数器)
  - JSONL 进化日志 (das_agi_logs/evolution_log.jsonl)
  - 优雅停机 (SIGINT/SIGTERM)
  - 测试模式 (压缩间隔, 快速验证全链路)

运行: python3 run_unified_agi.py [--hours 24] [--test-mode] [--resume]
"""

import sys
import os
import json
import time
import random
import re
import signal
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from das_agi.agi import DASAGI
from das_agi.autonomous import (
    CurriculumScheduler, StateManager,
    WikipediaSource, CuratedKnowledgeSource,
)
from das_agi.auto_evolve_core import AutoEvolutionEngine
from das_agi.local_llm import LocalLLM, ModelEvolutionLoop
from das_agi.health import StructuralHealthManager, DASAGIBenchmark
from das_agi.llm_bridge import LLMBridge


class UnifiedEvolutionEngine:
    """
    DAS-AGI 统一全自主进化引擎

    单调度循环驱动五个进化维度, 各维度独立计时,
    互不阻塞 (知识学习不再独占睡眠时间)。
    """

    # 标准模式间隔 (秒) — 24h 长期运行
    DEFAULT_INTERVALS = {
        "learn": 300,        # 5 分钟
        "code": 1800,        # 30 分钟
        "prompt": 900,       # 15 分钟
        "health": 600,       # 10 分钟
        "benchmark": 3600,   # 1 小时
        "paper": 7200,       # 2 小时
        "capability": 7200,  # 2 小时 (形式化能力验证 + 云端分析)
        "save": 1800,        # 30 分钟
        "tick": 10.0,        # 调度步长
    }

    # 测试模式间隔 (秒) — 快速端到端验证
    TEST_INTERVALS = {
        "learn": 10,
        "code": 20,
        "prompt": 25,
        "health": 15,
        "benchmark": 35,
        "paper": 50,
        "capability": 60,
        "save": 40,
        "tick": 3.0,
    }

    def __init__(self,
                 save_dir: str = "./das_agi_state",
                 log_dir: str = "./das_agi_logs",
                 paper_dir: str = "./papers",
                 initial_dim: int = 4,
                 enable_wikipedia: bool = True,
                 enable_llm: Optional[bool] = None,
                 organic: bool = False):
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(paper_dir, exist_ok=True)

        self.save_dir = save_dir
        self.log_dir = log_dir
        self.paper_dir = paper_dir

        # ── 核心大脑 ──
        self.agi = DASAGI(name="UnifiedAGI",
                          initial_dimension=initial_dim,
                          enable_clifford=True)
        self.curriculum = CurriculumScheduler()
        self.state_manager = StateManager(save_dir)

        # ── 知识源 ──
        self.wiki_source = WikipediaSource(min_delay_s=2.0, max_delay_s=6.0)
        self.curated_source = CuratedKnowledgeSource()
        self.enable_wikipedia = enable_wikipedia
        if self.enable_wikipedia:
            print("[Init] Checking Wikipedia connectivity...")
            try:
                self.enable_wikipedia = self.wiki_source.ping()
            except Exception:
                self.enable_wikipedia = False
            print(f"[Init] Wikipedia API: "
                  f"{'✓ Connected' if self.enable_wikipedia else '✗ Unavailable (curated only)'}")

        # ── LLM 可用性 ──
        bridge = LLMBridge()
        self.llm_configured = bridge.available
        if enable_llm is None:
            self.enable_llm = self.llm_configured
        else:
            self.enable_llm = bool(enable_llm) and self.llm_configured
        print(f"[Init] LLM: {'enabled (DeepSeek)' if self.enable_llm else 'disabled (offline mode)'}")

        # ── 代码进化引擎 (手动调度, 不再有失控后台线程) ──
        self.code_engine = AutoEvolutionEngine(enable_llm=self.enable_llm,
                                               auto_start=False)

        # ── 推理进化 (Prompt) ──
        self.local_llm = LocalLLM()
        self.prompt_loop = ModelEvolutionLoop(self.local_llm)

        # ── 结构进化 ──
        self.health_mgr = StructuralHealthManager(state_dir=save_dir)
        self.benchmark = DASAGIBenchmark()

        # ── 论文进化 ──
        from das_agi.paper_writer import DASPaperWriter
        self.paper_writer = DASPaperWriter(output_dir=paper_dir)

        # ── 能力系统 (第 6 维度: 形式化验证 + 云端分析) ──
        from das_agi.capability_system import CapabilitySystem
        self.capability_system = CapabilitySystem(log_dir=log_dir,
                                                  enable_llm=self.enable_llm)

        # ── 有机调度器 (Linux CFS 风格: vruntime 公平 + 活跃度防冷却 + 合成) ──
        self.organic = organic
        self.org_scheduler = None
        if organic:
            from das_agi.organic_scheduler import OrganicScheduler
            self.org_scheduler = OrganicScheduler(
                {"learn": 3, "code": 2, "prompt": 2, "health": 3,
                 "benchmark": 1, "paper": 1, "capability": 2, "save": 3},
                base_interval=60.0)
            print("[Init] ⚙ Organic scheduler: CFS vruntime + activity temperature "
                  "+ synthesis (Linux-style)")

        # ── 运行时状态 ──
        self.intervals = dict(self.DEFAULT_INTERVALS)
        self.last_due = {k: time.time()
                         for k in ("learn", "code", "prompt", "health",
                                   "benchmark", "paper", "capability", "save")}
        self.start_time: Optional[datetime] = None
        self.is_running = False
        self.total_sessions = 0
        self.total_knowledge_items = 0
        self.cycle_count = 0

        # 维度计数器
        self.counters = {
            "knowledge_sessions": 0,
            "knowledge_items": 0,
            "code_evolutions": 0,
            "code_accepted": 0,
            "code_rejected": 0,
            "prompt_evolutions": 0,
            "health_checks": 0,
            "benchmarks": 0,
            "papers_generated": 0,
            "capability_checks": 0,
            "capability_pass": 0,
            "capability_total": 0,
        }

        # 上限 (测试模式防止 API 消耗失控)
        self.caps: Dict[str, Optional[int]] = {
            "code": None, "prompt": None, "paper": None,
        }

        # 进化日志
        self._ev_log_path = os.path.join(log_dir, "evolution_log.jsonl")

        # 最近一次健康评分 / 提示评分 (用于报告)
        self.last_health_score: float = 100.0
        self.last_prompt_score: float = 0.5

        # 信号处理
        self._install_signal_handlers()

    # ═══════════════════════════════════════════════════════════════════
    # 配置
    # ═══════════════════════════════════════════════════════════════════

    def set_test_mode(self):
        """压缩所有间隔, 快速验证五维进化全链路"""
        self.intervals = dict(self.TEST_INTERVALS)
        # 测试模式: 减少 Wikipedia 节流, 限制 LLM 调用次数
        self.wiki_source.min_delay = 0.2
        self.wiki_source.max_delay = 0.6
        self.caps = {"code": 4, "prompt": 3, "paper": 2}
        shown = {k: v for k, v in self.intervals.items() if k != "tick"}
        print(f"[Init] ⚡ Test mode: compressed intervals {shown}")

    def _install_signal_handlers(self):
        def _handler(sig, frame):
            print("\n  🛑 Signal received, graceful shutdown...", flush=True)
            self.is_running = False
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _handler)
            except (ValueError, OSError):
                pass  # 非主线程环境

    # ═══════════════════════════════════════════════════════════════════
    # 主循环
    # ═══════════════════════════════════════════════════════════════════

    def run(self, duration_hours: float = 24.0,
            resume: bool = False,
            verbose: bool = True) -> Dict:
        """运行统一进化引擎"""
        self.is_running = True
        self.start_time = datetime.now()
        end_time = self.start_time + timedelta(hours=duration_hours)

        if resume:
            self._restore_state()

        print(f"\n{'='*72}")
        print(f"  🧬 DAS-AGI Unified Autonomous Evolution Engine")
        print(f"  Duration: {duration_hours}h | Start: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"  Dimensions: knowledge | code | reasoning | structure | paper | capability")
        print(f"  Wikipedia: {'enabled' if self.enable_wikipedia else 'disabled'}")
        print(f"  LLM:       {'enabled' if self.enable_llm else 'offline'}")
        print(f"  Intervals: learn={self.intervals['learn']}s code={self.intervals['code']}s "
              f"prompt={self.intervals['prompt']}s health={self.intervals['health']}s "
              f"paper={self.intervals['paper']}s")
        print(f"  Log: {self._ev_log_path}")
        print(f"{'='*72}\n")

        tick = self.intervals["tick"]
        try:
            while self.is_running and datetime.now() < end_time:
                tick_start = time.time()
                self.cycle_count += 1

                if self.organic:
                    events = self._tick_organic()
                else:
                    events = self._tick()

                for ev in events:
                    if ev is None:
                        continue
                    self._log_event(ev)
                    if verbose:
                        self._print_event(ev)

                # 定期保存
                now_ts = time.time()
                if now_ts - self.last_due["save"] >= self.intervals["save"]:
                    self._save_state()
                    self.last_due["save"] = now_ts

                # 进度行
                if verbose and self.cycle_count % 5 == 0:
                    remaining = max(0.0, (end_time - datetime.now()).total_seconds() / 3600)
                    print(f"  ── tick {self.cycle_count}: dim={self.agi.universe.G.n} "
                          f"concepts={self.agi.universe.size} "
                          f"knots={len(self.agi.memory.knots)} "
                          f"| knowledge={self.counters['knowledge_sessions']} "
                          f"code={self.counters['code_evolutions']}"
                          f"(+{self.counters['code_accepted']}) "
                          f"prompt={self.counters['prompt_evolutions']} "
                          f"papers={self.counters['papers_generated']} "
                          f"cap={self.counters['capability_checks']} "
                          f"| {remaining:.1f}h left ──")

                # 节流到下一个 tick
                elapsed = time.time() - tick_start
                time.sleep(max(0.2, tick - elapsed))

        except KeyboardInterrupt:
            print("\n  ⚠️  Interrupted by user. Saving state...")
        except Exception as e:
            print(f"\n  ❌ Engine error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.is_running = False
            try:
                self._save_state()
            except Exception:
                pass

        report = self._generate_report()
        self._save_report(report)
        return report

    def _tick(self) -> List[Optional[Dict]]:
        """检查各维度是否到期, 执行到期任务"""
        now = time.time()
        events = []

        def due(key):
            return now - self.last_due[key] >= self.intervals[key]

        def under_cap(key):
            cap = self.caps.get(key)
            return cap is None or self.counters.get(key, 0) < cap

        if due("learn"):
            events.append(self._do_knowledge())
            self.last_due["learn"] = now

        if due("code") and under_cap("code"):
            events.append(self._do_code())
            self.last_due["code"] = now

        if due("prompt") and under_cap("prompt") and self.enable_llm:
            events.append(self._do_reasoning())
            self.last_due["prompt"] = now

        if due("health"):
            events.append(self._do_structure())
            self.last_due["health"] = now

        if due("benchmark"):
            events.append(self._do_benchmark())
            self.last_due["benchmark"] = now

        if due("paper") and under_cap("paper"):
            events.append(self._do_paper())
            self.last_due["paper"] = now

        if due("capability"):
            events.append(self._do_capability())
            self.last_due["capability"] = now

        return events

    def _tick_organic(self) -> List[Optional[Dict]]:
        """有机调度 tick: CFS vruntime 选模块; 共到期模块合并为合成事件"""
        group = self.org_scheduler.tick()
        events = []
        for dim in group:
            if dim == "prompt" and not self.enable_llm:
                continue
            if dim in ("code", "paper"):
                cap = self.caps.get(dim)
                counter = self.counters.get(
                    "code_evolutions" if dim == "code" else "papers_generated", 0)
                if cap is not None and counter >= cap:
                    continue
            fn = {
                "learn": self._do_knowledge,
                "code": self._do_code,
                "prompt": self._do_reasoning,
                "health": self._do_structure,
                "benchmark": self._do_benchmark,
                "paper": self._do_paper,
                "capability": self._do_capability,
                "save": lambda: None,
            }[dim]
            ev = fn()
            if dim == "save":
                self._save_state(quiet=True)
                continue
            if ev is not None:
                if len(group) > 1:
                    ev.setdefault("data", {})["organic_synthesis"] = list(group)
                    ev["event"] = "synthesis_" + ev["event"]
                events.append(ev)
        return events

    # ═══════════════════════════════════════════════════════════════════
    # 维度 6: 能力系统 (形式化验证 + 云端分析)
    # ═══════════════════════════════════════════════════════════════════

    def _do_capability(self) -> Optional[Dict]:
        """一次能力验证周期: 本地验证三套形式化套件 → 云端升级建议 → 日志"""
        try:
            result = self.capability_system.cycle(include_human_evolution=False)
            r = result["report"]
            self.counters["capability_checks"] += 1
            self.counters["capability_pass"] += r["total_pass"]
            self.counters["capability_total"] += r["total_pass"] + r["total_fail"] + r["total_error"]
            cloud = result.get("cloud")
            return {
                "dim": "capability", "event": "verified",
                "data": {
                    "pass": r["total_pass"],
                    "fail": r["total_fail"],
                    "all_ok": r["all_ok"],
                    "elapsed_s": r["elapsed_s"],
                    "cloud_proposal": (cloud or {}).get("proposal", "")[:200],
                },
                "ts": datetime.now().isoformat(),
            }
        except Exception as e:
            return {
                "dim": "capability", "event": "error",
                "data": {"error": str(e)}, "ts": datetime.now().isoformat(),
            }

    # ═══════════════════════════════════════════════════════════════════
    # 维度 1: 知识进化
    # ═══════════════════════════════════════════════════════════════════

    def _do_knowledge(self) -> Optional[Dict]:
        """一次学习会话: 选主题 → 取知识 → DAS 学习 → 进化巩固"""
        try:
            topic, category, difficulty = self.curriculum.next_topic()
            items = self._fetch_knowledge(topic, category, difficulty)

            if not items:
                return {
                    "dim": "knowledge", "event": "no_knowledge",
                    "data": {"topic": topic}, "ts": datetime.now().isoformat(),
                }

            # 遥测完整性修复: 课程调度器元数据退化时从条目回填
            if not topic:
                topic = str(items[0].get('title', 'unknown'))[:60]
            if not category:
                category = str(items[0].get('category', 'unknown'))[:40]

            combined = " ".join(
                it.get('snippet', it.get('title', '')) for it in items
            )
            obs = self.agi.learn_text(
                combined, topic=category,
                source="wikipedia" if any(
                    k.get('source') == 'wikipedia' for k in items
                ) else "curated",
            )

            # 进化巩固 (扭结检测/遗忘/不变量)
            for _ in range(2):
                self.agi.evolution_cycle(sleep_s=0.05)

            self.total_sessions += 1
            self.total_knowledge_items += len(items)
            self.counters["knowledge_sessions"] += 1
            self.counters["knowledge_items"] += len(items)

            return {
                "dim": "knowledge", "event": "learned",
                "data": {
                    "topic": topic, "category": category,
                    "items": len(items),
                    "concepts_added": obs.concepts_added,
                    "knots_detected": obs.knots_detected,
                    "inferences": obs.inferences_made,
                    "duration_s": round(obs.cycle_duration_s, 3),
                },
                "ts": datetime.now().isoformat(),
            }
        except Exception as e:
            return {
                "dim": "knowledge", "event": "error",
                "data": {"error": str(e)[:100]}, "ts": datetime.now().isoformat(),
            }

    def _fetch_knowledge(self, topic: str, category: str,
                         difficulty: float) -> List[Dict]:
        """从知识源获取学习材料"""
        count = max(2, min(5, int(3 + difficulty * 2)))
        items: List[Dict] = []

        if self.enable_wikipedia:
            try:
                items.extend(self.wiki_source.fetch(topic, count=count))
            except Exception:
                pass

        if len(items) < 2:
            items.extend(self.curated_source.fetch(topic, count=count))

        if len(items) < 2:
            items.extend(self.curated_source.fetch(category, count=count))

        return items[:count]

    # ═══════════════════════════════════════════════════════════════════
    # 维度 2: 代码进化
    # ═══════════════════════════════════════════════════════════════════

    def _do_code(self) -> Optional[Dict]:
        """一次代码进化: 对偶生成 → 沙箱测试 → 裁判 → 采纳/拒绝"""
        try:
            entry = self.code_engine.evolve_one()
            if entry is None:
                return None

            self.counters["code_evolutions"] += 1
            accepted = bool(entry.get('accepted'))
            if accepted:
                self.counters["code_accepted"] += 1
            elif entry.get('result') != 'gen_failed':
                self.counters["code_rejected"] += 1

            return {
                "dim": "code", "event": "evolved",
                "data": {
                    "func": entry.get('func'),
                    "accepted": accepted,
                    "orig_cc": entry.get('orig_cc'),
                    "dual_cc": entry.get('dual_cc'),
                    "passed": entry.get('passed'),
                    "total": entry.get('total'),
                    "result": entry.get('result', 'judged'),
                    "reason": (entry.get('reason') or '')[:80],
                    "llm": self.code_engine.llm_available,
                    "fallback_used": self.code_engine.fallback_used,
                },
                "ts": datetime.now().isoformat(),
            }
        except Exception as e:
            return {
                "dim": "code", "event": "error",
                "data": {"error": str(e)[:100]}, "ts": datetime.now().isoformat(),
            }

    # ═══════════════════════════════════════════════════════════════════
    # 维度 3: 推理进化 (Prompt)
    # ═══════════════════════════════════════════════════════════════════

    def _do_reasoning(self) -> Optional[Dict]:
        try:
            result = self.prompt_loop.evolve_cycle()
            self.counters["prompt_evolutions"] += 1
            self.last_prompt_score = float(result.get('prompt_score', 0.0))
            return {
                "dim": "reasoning", "event": "prompt_evolved",
                "data": {
                    "version": result.get('prompt_version'),
                    "score": result.get('prompt_score'),
                    "results": result.get('results', []),
                },
                "ts": datetime.now().isoformat(),
            }
        except Exception as e:
            return {
                "dim": "reasoning", "event": "error",
                "data": {"error": str(e)[:100]}, "ts": datetime.now().isoformat(),
            }

    # ═══════════════════════════════════════════════════════════════════
    # 维度 4: 结构进化 (健康 + 基准)
    # ═══════════════════════════════════════════════════════════════════

    def _do_structure(self) -> Optional[Dict]:
        try:
            # 先落盘最新快照, 保证健康诊断反映当前实时状态
            self._save_state(quiet=True)
            health = self.health_mgr.diagnose()
            self.counters["health_checks"] += 1
            self.last_health_score = float(getattr(health, 'score', 100.0))

            data = {
                "score": self.last_health_score,
                "healthy": bool(getattr(health, 'healthy', True)),
                "warnings": list(getattr(health, 'warnings', []))[:5],
            }

            # 不健康时生成修复建议 (保守: 只建议不执行, 由演化自然修复)
            if not getattr(health, 'healthy', True):
                try:
                    repairs = self.health_mgr.auto_repair(dry_run=True)
                    data["repairs_needed"] = repairs.get('repairs_needed', 0)
                except Exception:
                    pass

            return {
                "dim": "structure", "event": "health_check",
                "data": data, "ts": datetime.now().isoformat(),
            }
        except Exception as e:
            return {
                "dim": "structure", "event": "error",
                "data": {"error": str(e)[:100]}, "ts": datetime.now().isoformat(),
            }

    def _do_benchmark(self) -> Optional[Dict]:
        try:
            result = self.benchmark.run_full_benchmark()
            self.counters["benchmarks"] += 1
            return {
                "dim": "structure", "event": "benchmark",
                "data": {
                    "overall": result.get('overall'),
                    "tests": {k: v.get('score', 0)
                              for k, v in result.get('tests', {}).items()},
                },
                "ts": datetime.now().isoformat(),
            }
        except Exception as e:
            return {
                "dim": "structure", "event": "benchmark_error",
                "data": {"error": str(e)[:100]}, "ts": datetime.now().isoformat(),
            }

    # ═══════════════════════════════════════════════════════════════════
    # 维度 5: 论文进化
    # ═══════════════════════════════════════════════════════════════════

    def _do_paper(self) -> Optional[Dict]:
        try:
            # 先保存状态, 让分析师读到最新知识
            self._save_state(quiet=True)
            # 论文多样性门控: 近期重复主题跳过 (抑制模板化与回声)
            title_registry = os.path.join(self.save_dir, "paper_titles.json")
            recent = []
            if os.path.exists(title_registry):
                try:
                    recent = json.load(open(title_registry, encoding="utf-8"))
                except Exception:
                    recent = []
            tex_path, pdf_path = self.paper_writer.generate_paper()
            title = (self.paper_writer.metadata.get('title', '') or '')[:100]
            norm = re.sub(r'\d{6,}', '', title).strip()  # 归一化: 去时间戳
            if norm and norm in recent[-20:]:
                # 近期重复主题: 跳过本轮 (多样性门控)
                return {
                    "dim": "paper", "event": "duplicate_skipped",
                    "data": {"title": title, "reason": "recent_duplicate"},
                    "ts": datetime.now().isoformat(),
                }
            recent.append(norm)
            try:
                json.dump(recent[-100:], open(title_registry, "w",
                                              encoding="utf-8"),
                          ensure_ascii=False)
            except Exception:
                pass
            self.counters["papers_generated"] += 1
            return {
                "dim": "paper", "event": "generated",
                "data": {
                    "title": title,
                    "tex": os.path.basename(tex_path) if tex_path else "",
                    "pdf": os.path.basename(pdf_path) if pdf_path else "",
                },
                "ts": datetime.now().isoformat(),
            }
        except Exception as e:
            return {
                "dim": "paper", "event": "error",
                "data": {"error": str(e)[:120]}, "ts": datetime.now().isoformat(),
            }

    # ═══════════════════════════════════════════════════════════════════
    # 日志 / 持久化
    # ═══════════════════════════════════════════════════════════════════

    def _log_event(self, ev: Dict):
        try:
            with open(self._ev_log_path, 'a') as f:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _print_event(self, ev: Dict):
        dim, event = ev.get('dim', '?'), ev.get('event', '?')
        data = ev.get('data', {})
        if dim == "knowledge" and event == "learned":
            print(f"  📚 [{data.get('category','?')}:{data.get('topic','?')}] "
                  f"+{data.get('concepts_added', 0)} concepts, "
                  f"{data.get('items', 0)} items, {data.get('duration_s', 0)}s")
        elif dim == "code" and event == "evolved":
            mark = "✅" if data.get('accepted') else "❌"
            print(f"  💻 {mark} code evolve {data.get('func','?')}: "
                  f"CC {data.get('orig_cc','?')}→{data.get('dual_cc','?')}, "
                  f"tests {data.get('passed','?')}/{data.get('total','?')}"
                  + (" [fallback]" if data.get('fallback_used') else ""))
        elif dim == "reasoning" and event == "prompt_evolved":
            print(f"  🧠 prompt evolve v{data.get('version','?')} "
                  f"score={data.get('score', 0):.2f}")
        elif dim == "structure" and event == "health_check":
            icon = "✅" if data.get('healthy') else "⚠️"
            print(f"  🏥 {icon} health {data.get('score', 0):.0f}/100"
                  + (f" | repairs suggested: {data.get('repairs_needed')}"
                     if 'repairs_needed' in data else ""))
        elif dim == "structure" and event == "benchmark":
            print(f"  📊 benchmark overall={data.get('overall', 0)}/100")
        elif dim == "paper" and event == "generated":
            pdf = f" → PDF {data.get('pdf')}" if data.get('pdf') else " (no LaTeX compiler)"
            print(f"  📄 paper: {data.get('title', '')[:60]}{pdf}")
        elif event == "error":
            print(f"  ⚠️ {dim} error: {data.get('error', '')[:90]}")
        else:
            print(f"  • {dim}: {event} {str(data)[:100]}")

    def _save_state(self, quiet: bool = False):
        try:
            metadata = {
                "engine": "unified",
                "total_sessions": self.total_sessions,
                "total_knowledge_items": self.total_knowledge_items,
                "counters": self.counters,
                "last_prompt_score": self.last_prompt_score,
                "last_health_score": self.last_health_score,
                "running_time_s": (datetime.now() - self.start_time).total_seconds()
                if self.start_time else 0,
                "wikipedia_available": self.enable_wikipedia,
                "code_evolution": self.code_engine.stats(),
            }
            path = self.state_manager.save(self.agi, self.curriculum, metadata)
            # 状态快照轮转: 保留最近 12 份, 防止永久运行磁盘膨胀
            try:
                snapshots = sorted(
                    (p for p in Path(self.save_dir).glob("state_*.json")
                     if "latest" not in p.name),
                    key=lambda p: p.stat().st_mtime, reverse=True)
                for old in snapshots[12:]:
                    old.unlink(missing_ok=True)
            except Exception:
                pass
            if not quiet:
                print(f"  💾 State saved: {os.path.basename(path)}")
            return path
        except Exception as e:
            if not quiet:
                print(f"  ⚠️  Save failed: {e}")
            return None

    def _restore_state(self):
        state = self.state_manager.load_latest()
        if not state:
            print("  📂 No previous state found, starting fresh")
            return

        print(f"  📂 Restoring state from {state.get('timestamp', 'unknown')}")

        agi_export = state.get('agi_export')
        if agi_export:
            self.agi.import_state(agi_export)

        curriculum = state.get('curriculum', {})
        for key, info in curriculum.items():
            if key in self.curriculum.items and isinstance(info, dict):
                item = self.curriculum.items[key]
                item.study_count = int(info.get('study_count', 0) or 0)
                item.mastery = float(info.get('mastery', 0.0) or 0.0)
                last = info.get('last_studied')
                item.last_studied = datetime.fromisoformat(last) if last else None

        meta = state.get('metadata', {})
        self.total_sessions = int(meta.get('total_sessions', 0) or 0)
        self.total_knowledge_items = int(meta.get('total_knowledge_items', 0) or 0)
        self.last_prompt_score = float(meta.get('last_prompt_score', 0.5) or 0.5)
        self.last_health_score = float(meta.get('last_health_score', 100.0) or 100.0)
        for k, v in (meta.get('counters') or {}).items():
            if k in self.counters:
                self.counters[k] = int(v or 0)

    # ═══════════════════════════════════════════════════════════════════
    # 报告
    # ═══════════════════════════════════════════════════════════════════

    def _generate_report(self) -> Dict:
        now = datetime.now()
        elapsed = (now - self.start_time) if self.start_time else timedelta(0)
        diagnosis = self.agi.diagnose()
        return {
            "engine": "DAS-AGI Unified Evolution",
            "session_info": {
                "start_time": self.start_time.isoformat() if self.start_time else None,
                "end_time": now.isoformat(),
                "duration_hours": round(elapsed.total_seconds() / 3600, 3),
                "tick_cycles": self.cycle_count,
                "total_sessions": self.total_sessions,
                "total_knowledge_items": self.total_knowledge_items,
            },
            "das_agi_state": {
                "dimension": self.agi.universe.G.n,
                "group_order": self.agi.universe.G.order,
                "concepts": self.agi.universe.size,
                "total_knots": len(self.agi.memory.knots),
                "total_inferences": len(self.agi.reasoner.inference_log),
                "axioms": diagnosis.get("axiom_validation", []),
            },
            "evolution": {
                "knowledge": {
                    "sessions": self.counters["knowledge_sessions"],
                    "items": self.counters["knowledge_items"],
                },
                "code": {
                    "evolutions": self.counters["code_evolutions"],
                    "accepted": self.counters["code_accepted"],
                    "rejected": self.counters["code_rejected"],
                    "fallback_generations": self.code_engine.fallback_used,
                    "llm_used": self.code_engine.llm_available,
                },
                "reasoning": {
                    "cycles": self.counters["prompt_evolutions"],
                    "final_prompt_score": self.last_prompt_score,
                },
                "structure": {
                    "health_checks": self.counters["health_checks"],
                    "final_health_score": self.last_health_score,
                    "benchmarks": self.counters["benchmarks"],
                },
                "papers": {"generated": self.counters["papers_generated"]},
                "capability": {
                    "checks": self.counters["capability_checks"],
                    "pass": self.counters["capability_pass"],
                    "total": self.counters["capability_total"],
                },
            },
            "memory": self.agi.memory.stats(),
            "curriculum": self.curriculum.stats(),
            "wikipedia_used": self.enable_wikipedia,
            "llm_configured": self.llm_configured,
            "llm_enabled": self.enable_llm,
        }

    def _save_report(self, report: Dict):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = os.path.join(self.log_dir, f"unified_report_{timestamp}.json")
        txt_path = os.path.join(self.log_dir, f"unified_report_{timestamp}.txt")
        with open(json_path, 'w') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        with open(txt_path, 'w') as f:
            f.write(self._format_report(report))
        print(f"\n  📊 Reports: {json_path}")
        print(f"  📄 Readable: {txt_path}")

    def _format_report(self, r: Dict) -> str:
        ev = r["evolution"]
        lines = [
            "=" * 70,
            "  DAS-AGI Unified Autonomous Evolution — Final Report",
            "=" * 70,
            "",
            "─ Session ─",
            f"  Duration:      {r['session_info']['duration_hours']} h",
            f"  Tick cycles:   {r['session_info']['tick_cycles']}",
            f"  Knowledge:     {r['session_info']['total_knowledge_items']} items "
            f"in {r['session_info']['total_sessions']} sessions",
            "",
            "─ DAS-AGI State ─",
            f"  Dimension:     {r['das_agi_state']['dimension']} "
            f"(|G|={r['das_agi_state']['group_order']})",
            f"  Concepts:      {r['das_agi_state']['concepts']}",
            f"  Memory knots:  {r['das_agi_state']['total_knots']}",
            f"  Inferences:    {r['das_agi_state']['total_inferences']}",
            "",
            "─ Five-Dimension Evolution ─",
            f"  Knowledge:     {ev['knowledge']['sessions']} sessions",
            f"  Code:          {ev['code']['evolutions']} evolutions "
            f"(accepted {ev['code']['accepted']}, rejected {ev['code']['rejected']}, "
            f"offline-fallback {ev['code']['fallback_generations']})",
            f"  Reasoning:     {ev['reasoning']['cycles']} prompt cycles, "
            f"final score {ev['reasoning']['final_prompt_score']:.2f}",
            f"  Structure:     {ev['structure']['health_checks']} health checks, "
            f"final {ev['structure']['final_health_score']:.0f}/100, "
            f"{ev['structure']['benchmarks']} benchmarks",
            f"  Papers:        {ev['papers']['generated']} generated",
            "",
            "─ Memory ─",
            f"  Avg stability: {r['memory'].get('avg_stability', 0):.3f}",
            f"  Consolidations:{r['memory'].get('consolidation_rounds', 0)}",
            "",
            "─ Curriculum ─",
            f"  Topics studied:{r['curriculum'].get('studied_topics', 0)}"
            f"/{r['curriculum'].get('total_topics', 0)}",
            f"  Avg mastery:   {r['curriculum'].get('avg_mastery', 0):.2%}",
            "",
            "─ Connectivity ─",
            f"  Wikipedia:     {r['wikipedia_used']}",
            f"  LLM:           configured={r['llm_configured']} enabled={r['llm_enabled']}",
            "",
            "=" * 70,
        ]
        return "\n".join(lines)

    def stop(self):
        self.is_running = False


def main():
    import argparse
    parser = argparse.ArgumentParser(description="DAS-AGI 统一全自主进化引擎")
    parser.add_argument('--hours', type=float, default=1.0)
    parser.add_argument('--test-mode', action='store_true',
                        help='压缩间隔快速验证五维进化链路')
    parser.add_argument('--resume', action='store_true', help='从上次状态恢复')
    parser.add_argument('--no-wiki', action='store_true', help='禁用 Wikipedia')
    parser.add_argument('--no-llm', action='store_true', help='强制离线模式')
    parser.add_argument('--dim', type=int, default=4, help='初始维度')
    args = parser.parse_args()

    engine = UnifiedEvolutionEngine(
        initial_dim=args.dim,
        enable_wikipedia=not args.no_wiki,
        enable_llm=False if args.no_llm else None,
    )
    if args.test_mode:
        engine.set_test_mode()

    report = engine.run(duration_hours=args.hours, resume=args.resume)

    print(f"\n  ✅ Unified run complete: "
          f"{report['session_info']['total_sessions']} sessions, "
          f"{report['das_agi_state']['concepts']} concepts, "
          f"{report['evolution']['code']['accepted']} code evolutions accepted, "
          f"{report['evolution']['papers']['generated']} papers")


if __name__ == "__main__":
    main()
