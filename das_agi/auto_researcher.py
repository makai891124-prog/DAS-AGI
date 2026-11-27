#!/usr/bin/env python3
"""
DAS-AGI 自主研究引擎 — 持久化论文生产

能力:
  1. 定期分析 AGI 知识库，发现研究兴趣方向
  2. 自主选题、撰写 LaTeX 论文、编译 PDF
  3. 持久化运行，持续产出
  4. 追踪已写主题，避免重复
  5. 论文质量随知识增长而提升

集成: 可作为独立调度器或嵌入进化循环
"""

import sys, os, json, time, random, hashlib
import subprocess
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Set
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from das_agi.assistant import DASAssistant
from das_agi.paper_writer import DASPaperWriter


class ResearchInterestTracker:
    """追踪 AGI 的研究兴趣和已产出论文"""

    def __init__(self, state_path: str = "./das_agi_state/research_state.json"):
        self.state_path = Path(state_path)
        self.written_topics: Set[str] = set()
        self.topic_history: List[Dict] = []
        self.interest_scores: Dict[str, float] = {}
        self.total_papers = 0
        self._load()

    def _load(self):
        if self.state_path.exists():
            try:
                with open(self.state_path) as f:
                    data = json.load(f)
                self.written_topics = set(data.get('written_topics', []))
                self.topic_history = data.get('topic_history', [])
                self.interest_scores = data.get('interest_scores', {})
                self.total_papers = data.get('total_papers', 0)
            except Exception:
                pass

    def save(self):
        self.state_path.parent.mkdir(exist_ok=True)
        with open(self.state_path, 'w') as f:
            json.dump({
                'written_topics': list(self.written_topics),
                'topic_history': self.topic_history[-50:],
                'interest_scores': self.interest_scores,
                'total_papers': self.total_papers,
                'last_updated': datetime.now().isoformat(),
            }, f, indent=2)

    def is_new_topic(self, topic: str) -> bool:
        """检查是否为新主题"""
        topic_key = topic.lower().strip()
        # 检查精确匹配
        if topic_key in self.written_topics:
            return False
        # 检查子串匹配 (避免写几乎相同的主题)
        for written in self.written_topics:
            if topic_key in written or written in topic_key:
                if len(topic_key) > 5 and len(written) > 5:
                    return False
        return True

    def mark_written(self, topic: str, paper_path: str, quality: float):
        self.written_topics.add(topic.lower().strip())
        self.topic_history.append({
            'topic': topic,
            'path': paper_path,
            'quality': quality,
            'timestamp': datetime.now().isoformat(),
        })
        self.total_papers += 1
        self.save()

    def update_interest(self, topic: str, score_delta: float):
        key = topic.lower().strip()
        self.interest_scores[key] = self.interest_scores.get(key, 0.5) + score_delta
        self.interest_scores[key] = max(0.0, min(1.0, self.interest_scores[key]))

    def get_top_interests(self, n: int = 5) -> List[tuple]:
        return sorted(self.interest_scores.items(), key=lambda x: x[1], reverse=True)[:n]


class AutonomousResearcher:
    """
    DAS-AGI 自主研究员

    持续运行，定期产出研究论文。
    """

    def __init__(self, output_dir: str = "./papers",
                 state_dir: str = "./das_agi_state"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.state_dir = Path(state_dir)

        self.tracker = ResearchInterestTracker(
            str(self.state_dir / "research_state.json")
        )
        self.writer = DASPaperWriter(output_dir=str(output_dir))
        self.brain = self.writer.brain  # 复用助手实例

        # 配置
        self.MIN_INTERVAL_MINUTES = 30     # 最少间隔
        self.MAX_INTERVAL_MINUTES = 120    # 最多间隔
        self.MIN_CONCEPTS_FOR_PAPER = 50   # 至少需要这么多概念
        self.PAPERS_PER_DAY_TARGET = 3     # 每天目标产出

    def research_cycle(self) -> Optional[Dict]:
        """
        执行一次研究循环

        1. 分析知识库，发现研究兴趣
        2. 选择新主题
        3. 撰写论文
        4. 编译 PDF
        5. 记录产出

        Returns:
            论文信息 dict 或 None (无新主题可写)
        """
        concepts_count = self.brain.agi.universe.size

        if concepts_count < self.MIN_CONCEPTS_FOR_PAPER:
            print(f"  [Research] Not enough concepts ({concepts_count} < "
                  f"{self.MIN_CONCEPTS_FOR_PAPER}), waiting...")
            return None

        # 分析当前知识
        memory = self.brain.agi.memory.stats()
        diagnosis = self.brain.status()

        # 发现研究主题
        discovered = self.writer.discover_topics(top_k=10)

        # 过滤已写主题，选出新主题
        candidates = []
        for d in discovered:
            topic = d['word']
            if self.tracker.is_new_topic(topic) and d['score'] > 0.5:
                candidates.append((topic, d))

        if not candidates:
            # 所有主题都写过了，用综合主题
            if self.tracker.total_papers > 0:
                topic = (f"DAS-AGI Evolution Report #{self.tracker.total_papers + 1}: "
                        f"State After {concepts_count} Concepts")
            else:
                topic = "Initial Knowledge Structure in DAS-AGI"
        else:
            # 选得分最高的
            candidates.sort(key=lambda x: x[1]['score'], reverse=True)
            topic = candidates[0][0]

            # 增强主题描述
            if candidates[0][1]['score'] > 3:
                topic = f"{topic} in Autonomous Learning Systems"

        print(f"\n{'='*60}")
        print(f"  🔬 Research Topic: {topic}")
        print(f"  📊 Knowledge state: {concepts_count} concepts, "
              f"dim={diagnosis['universe']['dimension']}, "
              f"knots={memory['total_knots']}")
        print(f"  📝 Papers so far: {self.tracker.total_papers}")
        print(f"{'='*60}")

        # 写论文 (使用真实分析引擎)
        try:
            tex_path, pdf_path = self.writer.generate_paper(
                topic=topic,
                # 新参数: 基于真实分析的论文
            )

            # 评估质量 (基于概念数、扭结数、维度)
            quality = min(1.0,
                0.3 * min(1.0, concepts_count / 500) +
                0.3 * memory.get('avg_stability', 0) +
                0.2 * min(1.0, diagnosis['universe']['dimension'] / 10) +
                0.2 * min(1.0, memory['total_knots'] / 10000)
            )

            # 记录
            self.tracker.mark_written(topic, tex_path, quality)
            self.tracker.update_interest(topic, 0.1)

            result = {
                'topic': topic,
                'tex_path': tex_path,
                'pdf_path': pdf_path,
                'quality': round(quality, 3),
                'concepts_at_time': concepts_count,
                'timestamp': datetime.now().isoformat(),
            }
            print(f"  ✅ Paper #{self.tracker.total_papers}: quality={quality:.2f}")
            return result

        except Exception as e:
            print(f"  ❌ Paper generation failed: {e}")
            import traceback
            traceback.print_exc()
            return None

    def run_forever(self, papers_per_day: int = 3):
        """
        持久化运行 — 持续产出论文

        每天目标产出 papers_per_day 篇。
        """
        print(f"\n{'='*60}")
        print(f"  🧬 DAS-AGI Autonomous Researcher")
        print(f"  Papers/day target: {papers_per_day}")
        print(f"  Total papers: {self.tracker.total_papers}")
        print(f"  Output: {self.output_dir}")
        print(f"{'='*60}\n")

        target_interval = (24 * 60) / max(1, papers_per_day)  # 分钟
        papers_today = 0
        last_day = datetime.now().day

        while True:
            now = datetime.now()

            # 重置每日计数
            if now.day != last_day:
                papers_today = 0
                last_day = now.day

            # 如果今天已经达到目标，等久一点
            if papers_today >= papers_per_day:
                sleep_min = 60
                print(f"  ⏰ Daily target reached ({papers_per_day}). "
                      f"Next check in {sleep_min}min...")
                time.sleep(sleep_min * 60)
                continue

            # 执行研究
            result = self.research_cycle()

            if result:
                papers_today += 1

            # 计算间隔
            base_interval = target_interval / max(1, papers_today + 1)
            jitter = random.uniform(0.7, 1.3)
            sleep_min = base_interval * jitter
            sleep_min = max(self.MIN_INTERVAL_MINUTES,
                          min(self.MAX_INTERVAL_MINUTES, sleep_min))

            print(f"  ⏳ Next paper in {sleep_min:.0f}min "
                  f"(today: {papers_today}/{papers_per_day}, "
                  f"total: {self.tracker.total_papers})")

            time.sleep(sleep_min * 60)


# ── ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser(description='DAS-AGI Autonomous Researcher')
    parser.add_argument('--papers-per-day', type=int, default=3,
                       help='Target papers per day (default: 3)')
    parser.add_argument('--once', action='store_true',
                       help='Generate one paper and exit')
    parser.add_argument('--output', type=str, default='./papers')
    parser.add_argument('--force-topic', type=str, default=None,
                       help='Force a specific topic')
    args = parser.parse_args()

    researcher = AutonomousResearcher(output_dir=args.output)

    if args.once:
        if args.force_topic:
            topic = args.force_topic
        else:
            writer = DASPaperWriter(output_dir=args.output)
            discovered = writer.discover_topics(top_k=5)
            topics = [d['word'] for d in discovered if researcher.tracker.is_new_topic(d['word'])]
            topic = topics[0] if topics else "DAS-AGI System Analysis"

        result = researcher.research_cycle()
        if not result:
            # Force a paper anyway
            tex_path, pdf_path = researcher.writer.generate_paper(topic=topic)
            researcher.tracker.mark_written(topic, tex_path, 0.5)
            print(f"\n  📄 Forced paper: {tex_path}")
        return

    # 持久化运行
    try:
        researcher.run_forever(papers_per_day=args.papers_per_day)
    except KeyboardInterrupt:
        print("\n  👋 Researcher signing off...")
        researcher.tracker.save()


if __name__ == '__main__':
    main()
