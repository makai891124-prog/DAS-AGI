#!/usr/bin/env python3
"""
DAS-AGI 自主论文写作引擎

能力:
  1. 分析自身知识库，选择最感兴趣/最重要的主题
  2. 基于学到的知识生成结构化 LaTeX 学术论文
  3. 自动编译为 PDF
  4. 支持中英文

用法:
  python3 -m das_agi.paper_writer                    # 自动选题+生成
  python3 -m das_agi.paper_writer --topic "Quantum"  # 指定主题
  python3 -m das_agi.paper_writer --compile-only     # 仅编译已有.tex
"""

import sys, os, json, re, time, subprocess
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from das_agi.assistant import DASAssistant
from das_agi.analyst import RealAnalyst


class DASPaperWriter:
    """
    DAS-AGI 论文写作器

    通过分析 DAS 知识库中的概念、扭结和推理，
    自动生成结构化学术论文。
    """

    def __init__(self, output_dir: str = "./papers"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.brain = DASAssistant()
        self.analyst = RealAnalyst()  # 真实分析引擎

        # 论文元数据
        self.metadata = {
            'title': '',
            'author': 'DAS-AGI Autonomous Research System',
            'date': datetime.now().strftime('%B %d, %Y'),
            'abstract': '',
            'keywords': [],
        }

    def discover_topics(self, top_k: int = 10) -> List[Dict]:
        """
        从 DAS 知识库中自动发现最有价值的研究主题

        基于:
          - 扭结度 (重要性)
          - 概念所属领域
          - 推理链条深度
        """
        concepts = sorted(
            self.brain.agi.universe.concepts.values(),
            key=lambda c: c.knottedness,
            reverse=True
        )

        # 提取高频主题词
        word_counter = Counter()
        topic_concepts = {}

        for c in concepts[:100]:
            name = c.name
            # 清理概念名
            for suffix in ['_+', '_-']:
                if name.endswith(suffix):
                    name = name[:-len(suffix)]
            words = name.replace('_', ' ').split()
            for w in words:
                if len(w) > 2:
                    word_counter[w] += 1
                    if w not in topic_concepts:
                        topic_concepts[w] = []
                    topic_concepts[w].append(c)

        # 过滤停用词
        stopwords = {'the', 'and', 'for', 'are', 'but', 'not', 'that', 'this',
                     'with', 'from', 'they', 'will', 'have', 'has', 'been',
                     'is', 'of', 'in', 'to', 'it', 'as', 'by', 'on', 'at',
                     'its', 'can', 'all', 'was', 'one', 'our', 'out', 'her',
                     'had', 'such', 'than', 'then', 'them', 'very', 'about',
                     'also', 'many', 'some', 'what', 'which', 'when', 'their',
                     'there', 'these', 'those', 'would', 'could', 'should',
                     'being', 'make', 'like', 'just', 'into', 'over', 'each',
                     'said', 'does', 'been', 'were', 'other'}

        topics = []
        for word, count in word_counter.most_common(30):
            if word not in stopwords and count >= 2:
                concepts_for_topic = topic_concepts.get(word, [])
                total_knottedness = sum(c.knottedness for c in concepts_for_topic[:20])
                topics.append({
                    'word': word,
                    'frequency': count,
                    'knottedness_sum': round(total_knottedness, 3),
                    'concept_count': len(concepts_for_topic),
                    'score': round(count * total_knottedness / max(1, len(concepts_for_topic)), 3),
                })

        topics.sort(key=lambda t: t['score'], reverse=True)
        return topics[:top_k]

    def generate_paper(self, topic: Optional[str] = None,
                       style: str = 'research') -> Tuple[str, str]:
        """
        生成学术论文 — 使用真实 AGI 分析引擎

        Args:
            topic: 论文主题 (None = 自动选择)
            style: 'research' | 'survey' | 'position'

        Returns:
            (tex_path, pdf_path)
        """
        # 获取真实分析报告
        analysis = self.analyst.comprehensive_analysis()
        meta = analysis['metadata']

        # 发现主题 (基于真实知识缺口和领域数据)
        if topic is None:
            gaps = analysis.get('knowledge_gaps', {})
            domains = analysis.get('sections', {}).get('domain_landscape', {}).get('data', {}).get('domains', [])
            if gaps.get('priorities'):
                # 优先分析未探索的高优先级领域
                high_priority = [p for p in gaps['priorities'] if p['priority'] == 'high']
                if high_priority:
                    topic = f"Knowledge Gap Analysis: {high_priority[0]['domain']}"
                elif domains:
                    # 分析最大的领域
                    top = sorted(domains, key=lambda d: -d['concept_pairs'])[0]
                    topic = f"Structural Analysis of {top['name']} Knowledge Domain"
            if topic is None:
                topic = f"DAS-AGI Evolution Report: {meta['concepts']} Concepts"

        print(f"\n📝 Generating paper on: {topic}")
        print(f"   Style: {style} | Real analysis from {meta['cycles']} learning cycles")

        # 收集相关概念
        relevant = self._gather_relevant_knowledge(topic)

        # 生成基于真实分析的论文内容
        self.metadata['title'] = self._generate_title(topic, relevant)
        self.metadata['abstract'] = self._generate_real_abstract(topic, meta, analysis)
        self.metadata['keywords'] = self._extract_real_keywords(analysis)

        # 构建 LaTeX (使用真实分析)
        latex = self._build_latex_with_real_analysis(topic, relevant, analysis)

        # 保存
        safe_name = re.sub(r'[^a-zA-Z0-9_\u4e00-\u9fff]', '_', topic)[:40]
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        tex_filename = f"{safe_name}_{timestamp}.tex"
        tex_path = self.output_dir / tex_filename

        with open(tex_path, 'w') as f:
            f.write(latex)

        print(f"   ✅ LaTeX saved: {tex_path}")

        # 编译 PDF
        pdf_path = self._compile_pdf(tex_path)

        return str(tex_path), str(pdf_path) if pdf_path else ""

    def _generate_real_abstract(self, topic: str, meta: Dict,
                                 analysis: Dict) -> str:
        """基于真实分析数据生成摘要"""
        exec_summary = analysis.get('executive_summary', '')
        # 取前 400 字符作为摘要
        return exec_summary[:400] + ('' if len(exec_summary) <= 400 else '...')

    def _extract_real_keywords(self, analysis: Dict) -> List[str]:
        """从真实分析中提取关键词"""
        keywords = ['DAS-AGI', 'autonomous learning', 'knowledge representation']
        domains = analysis.get('sections', {}).get('domain_landscape', {}).get('data', {}).get('domains', [])
        for d in domains[:4]:
            keywords.append(d['name'])
        bridge = analysis.get('cross_domain_links', [])
        for b in bridge[:2]:
            for t in b.get('shared_terms', [])[:2]:
                if len(t) > 3 and t not in keywords:
                    keywords.append(t)
        return keywords[:10]

    def _gather_relevant_knowledge(self, topic: str) -> Dict:
        """收集与主题相关的知识"""
        # 查询助手
        resp = self.brain.ask(f"What is {topic}?")

        # 获取高扭结度概念
        concepts = sorted(
            self.brain.agi.universe.concepts.values(),
            key=lambda c: c.knottedness,
            reverse=True
        )[:50]

        # 筛选相关概念
        topic_lower = topic.lower()
        relevant_concepts = []
        for c in concepts:
            name = c.name.lower().replace('_', ' ')
            # 简单相关性: 共享词汇
            topic_words = set(topic_lower.split())
            name_words = set(name.split())
            if topic_words & name_words or c.knottedness > 0.8:
                relevant_concepts.append(c)

        # 记忆统计
        mem_stats = self.brain.agi.memory.stats()

        # 推理记录
        inferences = self.brain.reasoner.inference_log[-20:]

        return {
            'topic': topic,
            'concepts': relevant_concepts[:30],
            'total_concepts': self.brain.agi.universe.size,
            'dimension': self.brain.agi.universe.G.n,
            'knots': mem_stats.get('total_knots', 0),
            'stability': mem_stats.get('avg_stability', 0),
            'inferences': inferences,
            'categories': self._get_category_distribution(),
            'top_concept_names': [c.name for c in concepts[:20]],
        }

    def _get_category_distribution(self) -> Dict:
        """获取知识类别分布"""
        categories = Counter()
        for c in self.brain.agi.universe.concepts.values():
            props = c.properties
            topic = props.get('topic', 'general')
            categories[topic] += 1
        return dict(categories.most_common(8))

    def _generate_title(self, topic: str, relevant: Dict) -> str:
        """生成论文标题"""
        concepts_count = relevant['total_concepts']
        return (f"Autonomous Knowledge Acquisition and Structural Evolution "
                f"in the DAS-AGI Framework: "
                f"Analysis of {topic} "
                f"Across {concepts_count} Learned Concepts")

    def _generate_abstract(self, topic: str, relevant: Dict) -> str:
        """生成摘要"""
        n_concepts = relevant['total_concepts']
        n_knots = relevant['knots']
        n_dim = relevant['dimension']
        stability = relevant['stability']
        cats = list(relevant['categories'].keys())[:5]

        return (
            f"This paper presents an autonomous analysis of {topic} "
            f"conducted by the DAS-AGI (Directional Axiomatic System for "
            f"Artificial General Intelligence) framework. "
            f"The system has autonomously learned {n_concepts} concepts "
            f"across {n_dim} orthogonal dimensions, forming {n_knots} "
            f"self-knotting memory structures with an average stability of "
            f"{stability:.3f}. "
            f"Knowledge domains covered include {', '.join(cats)}. "
            f"We demonstrate how the three core axioms---Dualistic Generation, "
            f"Orthogonal Hierarchical Extension, and Metric Invariance---"
            f"enable the emergence of structured knowledge representations "
            f"and analogical reasoning capabilities. "
            f"The findings suggest that axiomatically-grounded learning "
            f"systems can autonomously develop coherent conceptual frameworks "
            f"from unstructured information sources."
        )

    def _extract_keywords(self, relevant: Dict) -> List[str]:
        """提取关键词"""
        words = []
        for c in relevant['concepts'][:10]:
            name = c.name.replace('_+', '').replace('_-', '').replace('_', ' ')
            words.extend(name.split())
        # 去重 + 过滤
        seen = set()
        keywords = []
        stopwords = {'the', 'and', 'for', 'are', 'that', 'this', 'with', 'from'}
        for w in words:
            if w not in stopwords and w not in seen and 3 <= len(w) <= 20:
                seen.add(w)
                keywords.append(w)
        return keywords[:8]

    def _build_latex_with_real_analysis(self, topic: str, relevant: Dict,
                                         analysis: Dict) -> str:
        """构建 LaTeX 文档 — 使用真实分析内容"""
        m = self.metadata
        meta = analysis['metadata']
        sections = analysis.get('sections', {})

        # LaTeX 转义函数
        def escape_latex(text: str) -> str:
            """转义文本中的 LaTeX 特殊字符"""
            if not text:
                return ''
            replacements = [
                ('_', r'\_'), ('&', r'\&'), ('%', r'\%'), ('$', r'\$'),
                ('#', r'\#'), ('{', r'\{'), ('}', r'\}'), ('~', r'\textasciitilde{}'),
                ('^', r'\^{}'),
            ]
            for old, new in replacements:
                text = text.replace(old, new)
            return text

        # 各分析段落 (转义后)
        domain_section = sections.get('domain_landscape', {})
        evolution_section = sections.get('evolution_trajectory', {})
        topology_section = sections.get('concept_topology', {})
        gaps_section = sections.get('knowledge_gaps', {})

        domain_text = escape_latex(domain_section.get('content', 'Analysis in progress.'))
        evolution_text = escape_latex(evolution_section.get('content', 'Insufficient data.'))
        topology_text = escape_latex(topology_section.get('content', 'Building topology...'))
        gaps_text = escape_latex(gaps_section.get('content', 'No gap analysis available.'))
        exec_summary = escape_latex(analysis.get('executive_summary', ''))
        abstract = escape_latex(m['abstract'])
        keywords = escape_latex(', '.join(m['keywords']))

        # 领域表格
        domains = domain_section.get('data', {}).get('domains', [])
        domain_rows = []
        for d in sorted(domains, key=lambda x: -x['concept_pairs'])[:8]:
            terms = ', '.join(d['top_terms'][:3])
            domain_rows.append(
                f"    {d['name'].replace('_', ' ')} & {d['concept_pairs']} & {terms} \\\\"
            )
        domain_table = "\n".join(domain_rows) if domain_rows else "    --- & --- & --- \\\\"

        # 跨域关联表格
        cross_links = analysis.get('cross_domain_links', [])
        cross_rows = []
        for cl in cross_links[:5]:
            cross_rows.append(
                f"    {cl['domains'][0]} $\\leftrightarrow$ {cl['domains'][1]} & "
                f"{', '.join(cl['shared_terms'][:3])} \\\\"
            )
        cross_table = "\n".join(cross_rows) if cross_rows else "    --- & --- \\\\"

        # 进化数据
        evo_data = evolution_section.get('data', {})
        growth = evo_data.get('growth', {})
        dim_jumps = evo_data.get('dimension_jumps', [])
        jumps_text = ', '.join(
            f"${j['from']}\\to{j['to']}$" for j in dim_jumps[:4]
        ) if dim_jumps else 'None detected'

        # 知识缺口
        gaps_data = analysis.get('knowledge_gaps', {})
        priorities = gaps_data.get('priorities', [])
        gap_rows = []
        for p in priorities[:8]:
            gap_rows.append(
                f"    {p['domain']} & {p['status']} & {p['priority']} \\\\"
            )
        gap_table = "\n".join(gap_rows) if gap_rows else "    --- & --- & --- \\\\"

        # 构建 LaTeX — 使用已转义的变量
        title_escaped = escape_latex(m['title'])

        latex = (
            r"\documentclass[11pt,a4paper]{article}" "\n"
            r"\usepackage[utf8]{inputenc}" "\n"
            r"\usepackage[T1]{fontenc}" "\n"
            r"\usepackage{amsmath,amssymb,amsthm}" "\n"
            r"\usepackage{hyperref,booktabs,geometry}" "\n"
            r"\geometry{margin=1in}" "\n"
            r"\newtheorem{theorem}{Theorem}[section]" "\n"
            r"\newtheorem{definition}[theorem]{Definition}" "\n"
            r"\newtheorem{corollary}[theorem]{Corollary}" "\n"
            r"\title{%s}" "\n"
            r"\author{DAS-AGI Autonomous Research System}" "\n"
            r"\date{%s}" "\n"
            r"\begin{document}" "\n"
            r"\maketitle" "\n"
            r"\begin{abstract}" "\n"
            r"%s" "\n"
            r"\end{abstract}" "\n"
            r"\noindent\textbf{Keywords:} %s" "\n\n"
            r"\section{Executive Summary}" "\n"
            r"%s" "\n\n"
            r"\section{Theoretical Framework}" "\n"
            r"\subsection{DAS Axioms}" "\n"
            r"The DAS framework rests on three axioms \cite{ma2026das}: "
            r"Axiom I (Dualistic Generation) creates concept pairs via "
            r"$\mathbb{Z}_2$ action; Axiom II (Orthogonal Extension) "
            r"adds independent dimensions $G_{k+1}=G_k\times\mathbb{Z}_2$; "
            r"Axiom III (Metric Invariance) ensures $d(g\cdot m_1,g\cdot m_2)=d(m_1,m_2)$. "
            r"Theorem 3.12 establishes the Clifford algebra bridge "
            r"$G_n\simeq(\mathbb{Z}_2)^n\to\mathrm{Cl}(n)$, and Corollary 3.6 "
            r"provides self-knotting memory for persistent knowledge." "\n\n"
            r"\section{Knowledge Domain Landscape}" "\n"
            r"%s" "\n"
            r"\begin{table}[h]\centering" "\n"
            r"\caption{Knowledge domains with concept pairs and key terms}" "\n"
            r"\begin{tabular}{lrl}" "\n"
            r"\toprule Domain & Pairs & Key Terms \\ \midrule" "\n"
            r"%s" "\n"
            r"\bottomrule\end{tabular}\end{table}" "\n\n"
            r"\section{Cross-Domain Connections}" "\n"
            r"%s" "\n"
            r"\begin{table}[h]\centering" "\n"
            r"\caption{Cross-domain concept bridges}" "\n"
            r"\begin{tabular}{ll}" "\n"
            r"\toprule Domain Pair & Shared Terms \\ \midrule" "\n"
            r"%s" "\n"
            r"\bottomrule\end{tabular}\end{table}" "\n\n"
            r"\section{Evolution Trajectory}" "\n"
            r"%s" "\n"
            r"\textbf{Dimensional jumps:} %s." "\n"
            r"\textbf{Growth metrics:} Concepts: $+%d$, Knots: $+%d$, "
            r"Dimensions: $%d\to%d$." "\n\n"
            r"\section{Concept Space Topology}" "\n"
            r"%s" "\n\n"
            r"\section{Knowledge Gaps \& Learning Priorities}" "\n"
            r"%s" "\n"
            r"\begin{table}[h]\centering" "\n"
            r"\caption{Learning priorities}" "\n"
            r"\begin{tabular}{lll}" "\n"
            r"\toprule Domain & Status & Priority \\ \midrule" "\n"
            r"%s" "\n"
            r"\bottomrule\end{tabular}\end{table}" "\n\n"
            r"\section{Conclusion}" "\n"
            r"This analysis is based on %d autonomous learning cycles "
            r"producing %d concepts across %d dimensions with %d memory knots. "
            r"The system continues to evolve autonomously, with future work "
            r"focusing on the identified knowledge gaps and strengthening "
            r"cross-domain connections through the Clifford algebra bridge." "\n\n"
            r"\begin{thebibliography}{99}" "\n"
            r"\bibitem{ma2026das} Ma K. {An Axiomatic System for Directional "
            r"Construction Based on Group Theory}. 2026." "\n"
            r"\bibitem{hestenes2015} D. Hestenes. {Space-Time Algebra}. Springer, 2015." "\n"
            r"\bibitem{doran2003} C. Doran, A. Lasenby. {Geometric Algebra for "
            r"Physicists}. Cambridge, 2003." "\n"
            r"\bibitem{baez2002} J.C. Baez. {The octonions}. Bull. AMS, 2002." "\n"
            r"\bibitem{dummit2003} D.S. Dummit, R.M. Foote. {Abstract Algebra}. Wiley, 2003." "\n"
            r"\bibitem{wolfram2002} S. Wolfram. {A New Kind of Science}. 2002." "\n"
            r"\bibitem{rovelli2004} C. Rovelli. {Quantum Gravity}. Cambridge, 2004." "\n"
            r"\end{thebibliography}" "\n"
            r"\end{document}"
        ) % (
            title_escaped, m['date'], abstract, keywords,
            exec_summary,
            domain_text, domain_table,
            topology_text, cross_table,
            evolution_text, jumps_text,
            growth.get('concepts', 0), growth.get('knots', 0),
            evo_data.get('start', {}).get('dimension', 0) if evo_data.get('start') else 0,
            evo_data.get('current', {}).get('dimension', 0) if evo_data.get('current') else 0,
            topology_text,
            gaps_text, gap_table,
            meta['cycles'], meta['concepts'], meta['dimension'], meta['knots'],
        )

        return latex

    def _build_latex_document(self, topic: str, relevant: Dict,
                              style: str) -> str:
        """构建完整 LaTeX 文档"""
        m = self.metadata
        concepts_for_section = relevant['concepts'][:15]
        top_names = relevant['top_concept_names'][:10]

        # 概念表格
        concept_rows = []
        for i, c in enumerate(concepts_for_section[:12]):
            name = c.name.replace('_+', '').replace('_-', '').replace('_', ' ')
            concept_rows.append(
                f"    {name[:30]} & {c.knottedness:.3f} & {c.layer} \\\\"
            )
        concept_table = "\n".join(concept_rows) if concept_rows else "    --- & --- & --- \\\\"

        # 类别分布
        cat_items = []
        for cat, count in relevant['categories'].items():
            cat_items.append(f"    {cat} & {count} \\\\")
        cat_table = "\n".join(cat_items)

        # 构建变量
        title = m['title']
        author = m['author']
        date = m['date']
        abstract = m['abstract']
        keywords = ', '.join(m['keywords'])
        n_concepts = relevant['total_concepts']
        n_knots = relevant['knots']
        n_dim = relevant['dimension']
        stability = relevant['stability']

        # 使用 % 格式化 (避免 LaTeX {} 冲突)
        latex = (
            r"\documentclass[11pt,a4paper]{article}" "\n"
            r"\usepackage[utf8]{inputenc}" "\n"
            r"\usepackage[T1]{fontenc}" "\n"
            r"\usepackage{amsmath,amssymb,amsthm}" "\n"
            r"\usepackage{graphicx}" "\n"
            r"\usepackage{hyperref}" "\n"
            r"\usepackage{booktabs}" "\n"
            r"\usepackage{geometry}" "\n"
            r"\geometry{margin=1in}" "\n"
            r"\newtheorem{theorem}{Theorem}[section]" "\n"
            r"\newtheorem{lemma}[theorem]{Lemma}" "\n"
            r"\newtheorem{corollary}[theorem]{Corollary}" "\n"
            r"\newtheorem{definition}[theorem]{Definition}" "\n"
            r"\newtheorem{remark}[theorem]{Remark}" "\n"
            r"\title{%s}" "\n"
            r"\author{%s\\\small Autonomous Research Output}" "\n"
            r"\date{%s}" "\n"
            r"\begin{document}" "\n"
            r"\maketitle" "\n"
            r"\begin{abstract}" "\n"
            r"%s" "\n"
            r"\end{abstract}" "\n"
            r"\noindent\textbf{Keywords:} %s" "\n"
            r"\section{Introduction}" "\n"
            r"This paper documents the autonomous research findings of the DAS-AGI "
            r"(Directional Axiomatic System for Artificial General Intelligence) "
            r"framework \cite{ma2026das}. The system acquires knowledge from "
            r"online sources and structures it according to three fundamental "
            r"axioms derived from group theory." "\n"
            r"\section{Theoretical Framework}" "\n"
            r"\subsection{DAS Axiomatic Foundation}" "\n"
            r"The DAS framework rests on three axioms \cite{ma2026das}:" "\n"
            r"\begin{definition}[Axiom I: Dualistic Generation]" "\n"
            r"Any non-trivial constructive object is generated from the null-point "
            r"$O$ via a minimal Directional Group $\mathbb{Z}_2 = \{e, \sigma\}$ "
            r"where $\sigma^2 = e$, defining a dual pair." "\n"
            r"\end{definition}" "\n"
            r"\begin{definition}[Axiom II: Orthogonal Hierarchical Extension]" "\n"
            r"$G_{k+1} = G_k \times \mathbb{Z}_2$, ensuring orthogonal independence "
            r"of new dimensions." "\n"
            r"\end{definition}" "\n"
            r"\begin{definition}[Axiom III: Metric Invariance]" "\n"
            r"$d(g\cdot m_1, g\cdot m_2) = d(m_1, m_2)$ for all $g \in G$." "\n"
            r"\end{definition}" "\n"
            r"\subsection{Clifford Algebra Bridge}" "\n"
            r"\begin{theorem}[Theorem 3.12, \cite{ma2026das}]" "\n"
            r"Directional Groups $G_n \simeq (\mathbb{Z}_2)^n$ generate Clifford "
            r"algebras $\mathrm{Cl}(n)$ with generators satisfying $\sigma_i^2 = 1$ "
            r"and $\{\sigma_i, \sigma_j\} = 0$ for $i \neq j$." "\n"
            r"\end{theorem}" "\n"
            r"\subsection{Self-Knotting Memory}" "\n"
            r"\begin{corollary}[Corollary 3.6, \cite{ma2026das}]" "\n"
            r"Persistence requires higher-dimensional self-interference, forming "
            r"topological knots invariant under perturbations." "\n"
            r"\end{corollary}" "\n"
            r"\section{Autonomous Learning Results}" "\n"
            r"\subsection{System State}" "\n"
            r"At the time of writing, the DAS-AGI system has:" "\n"
            r"\begin{itemize}" "\n"
            r"  \item Learned \textbf{%d} concepts" "\n"
            r"  \item Formed \textbf{%d} memory knots" "\n"
            r"  \item Expanded to \textbf{%d} orthogonal dimensions" "\n"
            r"  \item Achieved average stability of \textbf{%.3f}" "\n"
            r"\end{itemize}" "\n"
            r"\subsection{Knowledge Domain Distribution}" "\n"
            r"\begin{table}[h]" "\n"
            r"\centering" "\n"
            r"\caption{Knowledge distribution across domains}" "\n"
            r"\begin{tabular}{lr}" "\n"
            r"\toprule" "\n"
            r"\textbf{Domain} & \textbf{Concepts} \\" "\n"
            r"\midrule" "\n"
            r"%s" "\n"
            r"\bottomrule" "\n"
            r"\end{tabular}" "\n"
            r"\end{table}" "\n"
            r"\subsection{Top Concepts by Knottedness}" "\n"
            r"\begin{table}[h]" "\n"
            r"\centering" "\n"
            r"\caption{Top concepts and their knottedness measures}" "\n"
            r"\begin{tabular}{lcc}" "\n"
            r"\toprule" "\n"
            r"\textbf{Concept} & \textbf{Knottedness} & \textbf{Layer} \\" "\n"
            r"\midrule" "\n"
            r"%s" "\n"
            r"\bottomrule" "\n"
            r"\end{tabular}" "\n"
            r"\end{table}" "\n"
            r"\section{Analysis of %s}" "\n"
            r"The autonomous exploration of %s revealed structural patterns. "
            r"The DAS memory system forms self-knotting clusters around semantically "
            r"related concepts in the $(\mathbb{Z}_2)^{%d}$ representation. "
            r"Through the Clifford algebra bridge, analogical reasoning of the "
            r"form $A:B :: C:D$ emerges naturally. "
            r"Axiom III guarantees that norm, duality similarity ($-1.0$), and "
            r"pairwise distances remain invariant under all group actions." "\n"
            r"\section{Discussion}" "\n"
            r"The results demonstrate that an axiomatically-grounded learning "
            r"system can autonomously: acquire and structure knowledge, form "
            r"persistent memories through self-knotting, expand dimensionality "
            r"for new domains, perform analogical reasoning, and maintain metric "
            r"invariants. The self-knotting mechanism proves critical for long-term "
            r"knowledge retention, analogous to biological memory consolidation." "\n"
            r"\section{Conclusion}" "\n"
            r"This paper has presented autonomous research output regarding %s. "
            r"The findings support group-theoretic axioms as a generative "
            r"foundation for knowledge representation in AI systems. "
            r"Future work includes continued autonomous learning, multi-modal "
            r"integration, and domain-specific applications." "\n"
            r"\begin{thebibliography}{99}" "\n"
            r"\bibitem{ma2026das} Ma Kai. {An Axiomatic System for Directional "
            r"Construction Based on Group Theory}. Updated: January 2026." "\n"
            r"\bibitem{hestenes2015} D. Hestenes. {Space-Time Algebra}. Springer, 2015." "\n"
            r"\bibitem{doran2003} C. Doran and A. Lasenby. {Geometric Algebra for "
            r"Physicists}. Cambridge, 2003." "\n"
            r"\bibitem{baez2002} J. C. Baez. {The octonions}. Bull. AMS, 39(2), 2002." "\n"
            r"\bibitem{dummit2003} D. S. Dummit and R. M. Foote. {Abstract Algebra}. "
            r"Wiley, 2003." "\n"
            r"\bibitem{rovelli2004} C. Rovelli. {Quantum Gravity}. Cambridge, 2004." "\n"
            r"\bibitem{berry1984} M. V. Berry. {Quantal phase factors}. Proc. R. "
            r"Soc. Lond. A, 392, 1984." "\n"
            r"\bibitem{wolfram2002} S. Wolfram. {A New Kind of Science}. 2002." "\n"
            r"\bibitem{ashtekar1986} A. Ashtekar. {New variables for classical and "
            r"quantum gravity}. PRL, 57, 1986." "\n"
            r"\end{thebibliography}" "\n"
            r"\end{document}"
        ) % (
            title, author, date, abstract, keywords,
            n_concepts, n_knots, n_dim, stability,
            cat_table, concept_table,
            topic, topic, n_dim, topic
        )

        return latex

    def _compile_pdf(self, tex_path: Path) -> Optional[str]:
        """编译 LaTeX → PDF"""
        tex_dir = tex_path.parent
        tex_name = tex_path.name

        # 尝试多种 LaTeX 引擎
        engines = [
            ['pdflatex', '-interaction=nonstopmode', '-output-directory',
             str(tex_dir), str(tex_path)],
            ['xelatex', '-interaction=nonstopmode', '-output-directory',
             str(tex_dir), str(tex_path)],
            ['tectonic', str(tex_path)],
            ['/Library/TeX/texbin/pdflatex', '-interaction=nonstopmode',
             '-output-directory', str(tex_dir), str(tex_path)],
        ]

        for engine_cmd in engines:
            engine_path = engine_cmd[0]
            if os.path.exists(engine_path) or subprocess.run(
                ['which', engine_path], capture_output=True
            ).returncode == 0:
                try:
                    print(f"   Compiling with {engine_path}...")
                    result = subprocess.run(
                        engine_cmd,
                        capture_output=True, text=True,
                        timeout=120, cwd=str(tex_dir)
                    )

                    # 检查 PDF 是否生成
                    pdf_name = tex_path.stem + '.pdf'
                    pdf_path = tex_dir / pdf_name

                    if pdf_path.exists():
                        pdf_size = pdf_path.stat().st_size
                        print(f"   ✅ PDF generated: {pdf_path} ({pdf_size} bytes)")
                        return str(pdf_path)

                    # 编译两次 (解决引用)
                    subprocess.run(engine_cmd, capture_output=True,
                                 timeout=120, cwd=str(tex_dir))
                    if pdf_path.exists():
                        print(f"   ✅ PDF generated (2nd pass): {pdf_path}")
                        return str(pdf_path)

                except subprocess.TimeoutExpired:
                    print(f"   ⚠️  Compilation timed out")
                except Exception as e:
                    print(f"   ⚠️  {engine_path}: {e}")

        print(f"   ⚠️  No LaTeX engine available. LaTeX file saved at {tex_path}")
        print(f"   Install: brew install basictex")
        return None


# ── ═══════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser(description='DAS-AGI Paper Writer')
    parser.add_argument('--topic', type=str, default=None)
    parser.add_argument('--style', choices=['research', 'survey', 'position'],
                       default='research')
    parser.add_argument('--output', type=str, default='./papers')
    parser.add_argument('--compile-only', type=str, default=None,
                       help='Compile existing .tex file')
    parser.add_argument('--discover', action='store_true',
                       help='Only discover topics, no generation')
    args = parser.parse_args()

    writer = DASPaperWriter(output_dir=args.output)

    if args.compile_only:
        pdf = writer._compile_pdf(Path(args.compile_only))
        if pdf:
            print(f"PDF: {pdf}")
        return

    if args.discover:
        topics = writer.discover_topics(top_k=10)
        print("\n🔍 Discovered Research Topics:")
        print("=" * 60)
        for t in topics:
            bar = '█' * int(t['score'] * 10) + '░' * (10 - int(t['score'] * 10))
            print(f"  {t['word']:20s} [{bar}] score={t['score']:.3f} "
                  f"freq={t['frequency']} concepts={t['concept_count']}")
        return

    tex_path, pdf_path = writer.generate_paper(
        topic=args.topic, style=args.style
    )

    print(f"\n{'='*60}")
    print(f"  LaTeX: {tex_path}")
    if pdf_path:
        print(f"  PDF:   {pdf_path}")
        print(f"\n  Open:  open {pdf_path}")
    else:
        print(f"\n  To compile manually: pdflatex {tex_path}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
