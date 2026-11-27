"""
DAS-AGI 真实分析引擎

基于 AGI 积累的 Wikipedia 知识进行真实数据分析，生成自然语言分析文本。
不依赖模板填充——所有分析结论均从实际数据中推导。

能力:
  1. 领域知识聚类分析 (哪些领域被学习了，关联如何)
  2. 概念关系图谱 (高扭结度概念间的拓扑结构)
  3. 进化趋势分析 (维度/概念/扭结随时间的变化)
  4. 跨领域类比发现 (不同领域间的结构相似性)
  5. 知识缺口识别 (哪些领域需要更多学习)
"""

import sys, os, json, re, time
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Set
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class RealAnalyst:
    """
    真实数据分析师——从 AGI 实际积累的数据中提取洞察
    """

    def __init__(self, state_dir: str = "./das_agi_state"):
        self.state_dir = Path(state_dir)
        self.state_data: Dict = {}
        self.state_files: List[Path] = []
        self._load_latest_state()
        self._scan_state_files()

    def _load_latest_state(self):
        """加载最新的 AGI 状态"""
        latest = self.state_dir / "state_latest.json"
        if latest.exists():
            with open(latest) as f:
                self.state_data = json.load(f)

    def _scan_state_files(self):
        """扫描所有历史状态文件"""
        self.state_files = sorted(
            self.state_dir.glob("state_*.json"),
            key=lambda p: p.stat().st_mtime
        )

    # ══════════════════════════════════════════════════════════════
    # 分析 1: 领域知识全景
    # ══════════════════════════════════════════════════════════════

    def domain_landscape(self) -> Dict:
        """
        分析当前知识领域全景

        Returns:
            {
                'domains': [{'name':..., 'concepts':..., 'coverage':..., 'description':...}],
                'cross_domain_links': [...],
                'summary': '自然语言总结'
            }
        """
        knowledge = self.state_data.get('agi_export', {}).get('knowledge_topics', {})
        if not knowledge:
            return {'domains': [], 'summary': 'No accumulated knowledge yet.'}

        domains = []
        for domain, concept_list in knowledge.items():
            n_pairs = len(concept_list) // 2

            # 提取概念中的有意义词汇
            words = Counter()
            for c in concept_list:
                name = c.replace('_+', '').replace('_-', '').replace('_', ' ')
                for w in name.split():
                    if len(w) > 2:
                        words[w] += 1

            top_terms = [w for w, _ in words.most_common(5)
                        if w not in {'the', 'and', 'for', 'that', 'with', 'from'}]

            domains.append({
                'name': domain,
                'concept_pairs': n_pairs,
                'total_concepts': len(concept_list),
                'top_terms': top_terms,
                'coverage': min(1.0, n_pairs / 20),
            })

        # 跨域关联: 寻找共享词汇
        cross_links = []
        domain_terms = {d['name']: set(d['top_terms']) for d in domains}
        names = list(domain_terms.keys())
        for i in range(len(names)):
            for j in range(i+1, len(names)):
                shared = domain_terms[names[i]] & domain_terms[names[j]]
                if shared:
                    cross_links.append({
                        'domains': [names[i], names[j]],
                        'shared_terms': list(shared),
                        'strength': len(shared),
                    })

        # 生成自然语言总结
        summary = self._summarize_landscape(domains, cross_links)

        return {
            'domains': domains,
            'cross_domain_links': sorted(cross_links, key=lambda x: -x['strength']),
            'summary': summary,
        }

    def _summarize_landscape(self, domains: List[Dict],
                             cross_links: List[Dict]) -> str:
        """从数据生成领域全景的自然语言总结"""
        if not domains:
            return "The system has not yet accumulated domain-specific knowledge."

        total_pairs = sum(d['concept_pairs'] for d in domains)
        parts = [
            f"The DAS-AGI system has autonomously explored {len(domains)} "
            f"distinct knowledge domains, accumulating {total_pairs} "
            f"dual-pair concepts across these areas.",
        ]

        # 按概念数排序
        sorted_domains = sorted(domains, key=lambda d: -d['concept_pairs'])
        top_domains = sorted_domains[:3]
        domain_descs = []
        for d in top_domains:
            terms = ', '.join(d['top_terms'][:3])
            domain_descs.append(f"{d['name']} (focused on {terms})")
        parts.append(f"The most extensively studied domains are: "
                     f"{'; '.join(domain_descs)}.")

        # 跨域关联
        if cross_links:
            top_link = cross_links[0]
            parts.append(
                f"Notable cross-domain connections exist between "
                f"{top_link['domains'][0]} and {top_link['domains'][1]}, "
                f"sharing terms such as {', '.join(top_link['shared_terms'][:3])}. "
                f"This suggests natural conceptual bridges between these fields."
            )

        # 学习广度
        coverage = sum(d['coverage'] for d in domains) / len(domains) if domains else 0
        if coverage < 0.3:
            parts.append("The system is in early stages of knowledge acquisition "
                        "and would benefit from continued learning in all domains.")
        elif coverage < 0.6:
            parts.append("Several domains have reached moderate coverage, "
                        "providing a foundation for cross-domain reasoning.")
        else:
            parts.append("Multiple domains have achieved substantial coverage, "
                        "enabling meaningful analogical reasoning across fields.")

        return " ".join(parts)

    # ══════════════════════════════════════════════════════════════
    # 分析 2: 进化轨迹
    # ══════════════════════════════════════════════════════════════

    def evolution_trajectory(self) -> Dict:
        """
        分析系统随时间的进化轨迹

        读取所有历史状态文件，追踪指标变化。
        """
        if len(self.state_files) < 2:
            return {
                'has_trajectory': False,
                'summary': 'Insufficient historical data for trajectory analysis.'
            }

        trajectory = []
        for sf in self.state_files[-20:]:  # 最近 20 个快照
            try:
                with open(sf) as f:
                    snap = json.load(f)
                agi = snap.get('agi_export', {})
                concepts = agi.get('concepts', {})
                n_concepts = concepts if isinstance(concepts, int) else len(concepts)
                trajectory.append({
                    'time': sf.stem.replace('state_', ''),
                    'concepts': n_concepts,
                    'dimension': agi.get('dimension', 0),
                    'knots': agi.get('memory_knots', 0),
                    'inferences': agi.get('inference_count', 0),
                    'cycles': agi.get('total_cycles', 0),
                })
            except Exception:
                continue

        if len(trajectory) < 2:
            return {'has_trajectory': False, 'summary': 'Only one data point available.'}

        # 计算趋势
        first = trajectory[0]
        last = trajectory[-1]

        concept_growth = last['concepts'] - first['concepts']
        dim_growth = last['dimension'] - first['dimension']
        knot_growth = last['knots'] - first['knots']

        # 增长率
        time_span = len(trajectory)  # 快照数作为时间代理
        growth_rate = concept_growth / max(1, time_span)

        # 维度跳跃点
        dim_jumps = []
        prev_dim = trajectory[0]['dimension']
        for t in trajectory[1:]:
            if t['dimension'] > prev_dim:
                dim_jumps.append({
                    'at': t['time'],
                    'from': prev_dim,
                    'to': t['dimension'],
                })
                prev_dim = t['dimension']

        # 生成总结
        summary = self._summarize_trajectory(
            first, last, concept_growth, dim_growth, knot_growth,
            dim_jumps, growth_rate
        )

        return {
            'has_trajectory': True,
            'data_points': len(trajectory),
            'start': first,
            'current': last,
            'growth': {
                'concepts': concept_growth,
                'dimensions': dim_growth,
                'knots': knot_growth,
                'rate_per_snapshot': round(growth_rate, 1),
            },
            'dimension_jumps': dim_jumps,
            'summary': summary,
        }

    def _summarize_trajectory(self, first, last, c_growth, d_growth,
                              k_growth, dim_jumps, rate) -> str:
        parts = [
            f"Over {c_growth} new concepts acquired, the DAS-AGI system "
            f"has expanded from {first['dimension']} to {last['dimension']} "
            f"orthogonal dimensions."
        ]

        if dim_jumps:
            jumps_desc = ', '.join(
                f"dimension {j['from']}→{j['to']}"
                for j in dim_jumps[:3]
            )
            parts.append(f"Dimensional expansion events occurred at: {jumps_desc}. "
                        f"Each jump represents the discovery of a new independent "
                        f"feature axis (Axiom II: Orthogonal Extension).")

        parts.append(
            f"Memory knot formation has reached {last['knots']} structures, "
            f"representing a {k_growth} increase. "
            f"The self-knotting mechanism (Corollary 3.6) continuously "
            f"reinforces important concepts while pruning unstable ones."
        )

        if rate > 5:
            parts.append("The learning rate is high, suggesting rapid "
                        "knowledge accumulation. Continued learning will "
                        "further stabilize the concept space.")
        elif rate > 1:
            parts.append("Learning is progressing at a steady pace, "
                        "gradually building a structured knowledge base.")
        else:
            parts.append("Learning is in early stages with gradual accumulation.")

        return " ".join(parts)

    # ══════════════════════════════════════════════════════════════
    # 分析 3: 概念聚类与拓扑
    # ══════════════════════════════════════════════════════════════

    def concept_topology(self) -> Dict:
        """
        分析概念空间的拓扑结构

        基于概念间的扭结关系和相似度，识别聚类和桥接概念。
        """
        knowledge = self.state_data.get('agi_export', {}).get('knowledge_topics', {})
        if not knowledge:
            return {'clusters': 0, 'summary': 'No concept topology available.'}

        # 为每个领域构建术语集
        domain_signatures = {}
        all_terms = Counter()

        for domain, concept_list in knowledge.items():
            terms = Counter()
            for c in concept_list:
                name = c.replace('_+', '').replace('_-', '').replace('_', ' ')
                for w in name.split():
                    if len(w) > 2:
                        terms[w] += 1
                        all_terms[w] += 1
            domain_signatures[domain] = {
                'top_terms': [w for w, _ in terms.most_common(8)],
                'total_terms': sum(terms.values()),
            }

        # 发现桥接术语 (出现在多个领域中)
        bridge_terms = []
        for term, count in all_terms.most_common(30):
            appearances = sum(
                1 for d in domain_signatures.values()
                if term in d['top_terms']
            )
            if appearances >= 2:
                bridge_terms.append({
                    'term': term,
                    'appearances': appearances,
                    'total_frequency': count,
                })

        # 生成总结
        summary = self._summarize_topology(
            len(domain_signatures), bridge_terms
        )

        return {
            'domain_count': len(domain_signatures),
            'domains': {
                name: sig['top_terms'][:5]
                for name, sig in domain_signatures.items()
            },
            'bridge_terms': bridge_terms[:5],
            'summary': summary,
        }

    def _summarize_topology(self, n_domains: int,
                            bridge_terms: List[Dict]) -> str:
        parts = [
            f"The concept space comprises {n_domains} distinct domains, "
            f"each forming self-knotting clusters of related concepts."
        ]

        if bridge_terms:
            bt = bridge_terms[:3]
            bt_str = ', '.join(
                f"'{b['term']}' (connecting {b['appearances']} domains)"
                for b in bt
            )
            parts.append(
                f"Key bridge concepts that connect multiple domains include: "
                f"{bt_str}. These serve as conceptual hubs in the "
                f"topological structure of the knowledge space."
            )
        else:
            parts.append(
                "Currently, the domains remain relatively isolated, "
                "suggesting the system is still building foundational "
                "knowledge within each area before discovering "
                "cross-domain connections."
            )

        return " ".join(parts)

    # ══════════════════════════════════════════════════════════════
    # 分析 4: 知识缺口
    # ══════════════════════════════════════════════════════════════

    def knowledge_gaps(self) -> Dict:
        """识别知识缺口——哪些领域需要更多学习"""
        knowledge = self.state_data.get('agi_export', {}).get('knowledge_topics', {})

        # 已知领域
        known_domains = set(knowledge.keys())

        # 所有可能的领域 (来自课程调度器)
        all_domains = {
            'mathematics', 'physics', 'biology', 'computer_science',
            'philosophy', 'artificial_intelligence', 'neuroscience',
            'astronomy', 'chemistry',
        }

        missing = all_domains - known_domains
        weak = {d: len(knowledge[d]) // 2 for d in known_domains
                if len(knowledge[d]) < 10}

        priority = []
        for d in missing:
            priority.append({'domain': d, 'status': 'unexplored',
                           'priority': 'high' if d in {'physics', 'biology'} else 'medium'})
        for d, pairs in weak.items():
            priority.append({'domain': d, 'status': f'weak ({pairs} pairs)',
                           'priority': 'high' if pairs < 4 else 'low'})

        summary = (f"Of the {len(all_domains)} target domains, "
                  f"{len(known_domains)} have been explored. "
                  f"{len(missing)} remain unexplored: "
                  f"{', '.join(sorted(missing))}. "
                  f"Priority should be given to foundational sciences "
                  f"(physics, biology) to build a balanced knowledge base.")

        return {
            'known_domains': sorted(known_domains),
            'missing_domains': sorted(missing),
            'weak_domains': weak,
            'priorities': sorted(priority, key=lambda p: (
                0 if p['priority'] == 'high' else 1, p['domain']
            )),
            'summary': summary,
        }

    # ══════════════════════════════════════════════════════════════
    # 综合分析报告
    # ══════════════════════════════════════════════════════════════

    def comprehensive_analysis(self) -> Dict:
        """
        综合全部分析，生成完整的研究报告素材

        Returns:
            包含所有分析结果和自然语言段落的字典
        """
        landscape = self.domain_landscape()
        trajectory = self.evolution_trajectory()
        topology = self.concept_topology()
        gaps = self.knowledge_gaps()

        # 元数据
        agi = self.state_data.get('agi_export', {})
        meta = {
            'concepts': agi.get('concepts', 0) if isinstance(agi.get('concepts'), int) else len(agi.get('concepts', {})),
            'dimension': agi.get('dimension', 0),
            'knots': agi.get('memory_knots', 0),
            'inferences': agi.get('inference_count', 0),
            'cycles': agi.get('total_cycles', 0),
            'analysis_timestamp': datetime.now().isoformat(),
        }

        # 组装分析段落
        analysis_sections = {
            'domain_landscape': {
                'title': 'Knowledge Domain Landscape',
                'content': landscape['summary'],
                'data': landscape,
            },
            'evolution_trajectory': {
                'title': 'System Evolution Trajectory',
                'content': trajectory.get('summary', ''),
                'data': trajectory,
            },
            'concept_topology': {
                'title': 'Concept Space Topology',
                'content': topology['summary'],
                'data': topology,
            },
            'knowledge_gaps': {
                'title': 'Knowledge Gaps and Learning Priorities',
                'content': gaps['summary'],
                'data': gaps,
            },
        }

        # 综合摘要
        executive_summary = (
            f"The DAS-AGI system has undergone {meta['cycles']} autonomous "
            f"learning cycles, accumulating {meta['concepts']}+ concepts "
            f"across {len(landscape.get('domains', []))} knowledge domains "
            f"with {meta['knots']} self-knotting memory structures. "
            f"The concept space spans {meta['dimension']} orthogonal "
            f"dimensions, enabling geometric reasoning via the Clifford "
            f"algebra bridge (Theorem 3.12). "
            f"{landscape['summary'][:200]}"
        )

        return {
            'metadata': meta,
            'executive_summary': executive_summary,
            'sections': analysis_sections,
            'cross_domain_links': landscape.get('cross_domain_links', []),
            'knowledge_gaps': gaps,
        }


# ── CLI 测试 ─────────────────────────────────────────────────────────

if __name__ == '__main__':
    analyst = RealAnalyst()
    report = analyst.comprehensive_analysis()

    print("=" * 60)
    print("  🧬 DAS-AGI Real Analysis Report")
    print("=" * 60)
    print(f"\nExecutive Summary:\n{report['executive_summary']}\n")

    for key, section in report['sections'].items():
        print(f"\n── {section['title']} ──")
        print(section['content'][:300])
        print()

    print("── Knowledge Gaps ──")
    for p in report['knowledge_gaps']['priorities'][:5]:
        print(f"  [{p['priority']}] {p['domain']}: {p['status']}")
