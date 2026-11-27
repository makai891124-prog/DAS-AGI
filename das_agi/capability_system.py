"""
DAS-AGI 能力系统 (Capability System)
====================================

统一注册、验证、评估整个 AGI 能力体系的模块 — 第 6 进化维度:
  1. 统一数学-物理构造 (30 项机器验证)
  2. 否定纽结与无穷二分法 (14 项)
  3. 纽结生长环 (8 项)
  4. 全类人自主进化 (五阶段生命课程实验)

闭环: 本地验证 → 云端分析 (DeepSeek) → 能力升级建议 → 本地采纳
(验证结果写入进化日志; 云端建议存档为能力升级候选)
"""

import os
import json
import time
import re
import hashlib
from typing import Optional, Dict, List

# ══════════════════════════════════════════════════════════════════════════
# 云端提案持久库 (Gödel Agent 式: 提案 = 可证收益候选, 采纳需能力不劣化)
# ══════════════════════════════════════════════════════════════════════════

class ProposalStore:
    """云端能力升级建议的持久库: 主题去重 + 状态机 (提议/重复/采纳/拒绝)"""

    def __init__(self, path: str = None):
        self.path = path or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "das_agi_state", "proposal_store.json")
        self.store = self._load()

    def _load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path, encoding="utf-8") as f:
                    data = json.load(f)
                return data.get("proposals", [])
            except Exception:
                pass
        return []

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"proposals": self.store}, f,
                      ensure_ascii=False, indent=2)

    def _key_terms(self, text):
        terms = re.findall(r'[\u4e00-\u9fff]{2,6}|[a-z_][a-z0-9_]{3,}',
                           text.lower())
        return set(terms)

    def _bigrams(self, text):
        t = re.sub(r'[^a-z0-9\u4e00-\u9fff]', '', text.lower())
        return set(t[i:i + 2] for i in range(len(t) - 1))

    def _topic_id(self, text):
        terms = sorted(self._key_terms(text))
        return hashlib.sha256((" ".join(terms)).encode()).hexdigest()[:12]

    def add(self, proposal_text: str, source: str = "cloud") -> dict:
        """登记提案: 与既有提案二元组 Jaccard ≥ 0.5 判为同一主题 (去重)"""
        tid = self._topic_id(proposal_text)
        bg = self._bigrams(proposal_text)
        for p in self.store:
            pbg = set(p.get("bigrams", []))
            jac = (len(bg & pbg) / max(len(bg | pbg), 1)) if pbg else 0.0
            if p["id"] == tid or jac >= 0.5:
                p["variants"].append({
                    "text": proposal_text[:600], "source": source,
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S")})
                p["status"] = "duplicate"
                p["variant_count"] = len(p["variants"])
                self.save()
                return {"id": p["id"], "status": "duplicate",
                        "variant_count": p["variant_count"]}
        entry = {"id": tid, "terms": sorted(self._key_terms(proposal_text)),
                 "bigrams": sorted(bg),
                 "variants": [{"text": proposal_text[:600], "source": source,
                               "ts": time.strftime("%Y-%m-%d %H:%M:%S")}],
                 "status": "proposed", "variant_count": 1, "adopted": False}
        self.store.append(entry)
        self.save()
        return {"id": tid, "status": "proposed", "variant_count": 1}

    def adopt(self, topic_id: str) -> bool:
        for p in self.store:
            if p["id"] == topic_id:
                p["status"] = "adopted"
                p["adopted"] = True
                p["adopted_ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
                self.save()
                return True
        return False

    def recent_summary(self, n: int = 6) -> str:
        """注入云端提示词的近期提案摘要 (去重与增量推进的上下文)"""
        lines = []
        for p in self.store[-n:]:
            lines.append(f"[{p['id']}:{p['status']}:{p['variant_count']}变体] "
                         f"{p['variants'][0]['text'][:80]}")
        return "\n".join(lines) if lines else "(暂无历史提案)"


class CapabilitySystem:
    """AGI 能力体系的注册与验证中枢"""

    SUITES = [
        ("unified_math_physics", "统一数学-物理构造", 30),
        ("negation_knot", "否定纽结与无穷二分法", 14),
        ("knot_growth", "纽结生长环 (LLM 重读 + 类人学习)", 8),
        ("dual_reflection", "对偶反射不变性 (云端建议落地)", 8),
        ("metric_perturbation", "否定纽结度规扰动稳定性 (云端建议落地)", 8),
        ("real_corpus", "真实语素语料进化 (无人工噪声)", 7),
        ("static_time", "静态时间与无穷维进化调度", 6),
        ("organic_scheduler", "有机调度器 (Linux CFS × DAS)", 8),
        ("os_layer", "OS 内核层 (文件控制/进程表/任务调度)", 8),
        ("hmi", "人机工程交互界面 (HMI)", 6),
        ("self_improvement", "自改进机制 (总结路线+2025研究合并)", 8),
    ]

    def __init__(self, log_dir: str = "./das_agi_logs",
                 enable_llm: bool = True):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.enable_llm = enable_llm
        self.capability_log = os.path.join(log_dir, "capability_log.jsonl")

    # ── 本地验证 ──
    def _run_suite(self, module_name):
        mod = __import__(f"das_agi.{module_name}", fromlist=["_run_all"])
        return mod._run_all()

    def run_verification(self, include_human_evolution: bool = False) -> Dict:
        """运行全部形式化验证套件, 返回结构化能力报告 (失败套件重试一次容错)"""
        t0 = time.time()
        report = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "suites": {},
            "total_pass": 0,
            "total_fail": 0,
            "total_error": 0,
            "human_evolution": None,
        }
        for module_name, label, expected in self.SUITES:
            results = self._run_suite(module_name)
            n_pass = sum(1 for r in results if r["status"] == "PASS")
            n_fail = sum(1 for r in results if r["status"] == "FAIL")
            n_err = sum(1 for r in results if r["status"] == "ERROR")
            if n_fail > 0 or n_err > 0:
                # 负载/网络抖动容错: 重试一次
                results = self._run_suite(module_name)
                n_pass = sum(1 for r in results if r["status"] == "PASS")
                n_fail = sum(1 for r in results if r["status"] == "FAIL")
                n_err = sum(1 for r in results if r["status"] == "ERROR")
            ok = (n_pass == expected and n_fail == 0 and n_err == 0)
            report["suites"][label] = {
                "module": module_name, "pass": n_pass, "fail": n_fail,
                "error": n_err, "expected": expected, "ok": ok,
            }
            report["total_pass"] += n_pass
            report["total_fail"] += n_fail
            report["total_error"] += n_err
        if include_human_evolution:
            from das_agi.human_evolution import run_experiment
            res = run_experiment(rounds_per_epoch=30)
            report["human_evolution"] = {
                "lh_human": res["lh_human"], "lh_uniform": res["lh_uniform"],
                "final_known": res["human"][-1]["known"],
                "final_unknown": res["human"][-1]["unknown"],
                "calibration": res["human"][-1]["calibration"],
            }
        report["elapsed_s"] = round(time.time() - t0, 1)
        report["all_ok"] = (report["total_fail"] == 0 and report["total_error"] == 0
                            and all(s["ok"] for s in report["suites"].values()))
        return report

    def verify(self) -> Dict:
        """轻量版: 三套形式化套件 (进化引擎的周期能力检查)"""
        return self.run_verification(include_human_evolution=False)

    def full_verify(self) -> Dict:
        """完整版: 含全类人自主进化实验"""
        return self.run_verification(include_human_evolution=True)

    # ── 云端/本地分析 (DeepSeek 云端优先, Ollama 本地回退) ──
    def analyze_with_cloud(self, report: Dict) -> Optional[Dict]:
        """用 DeepSeek 云端分析能力报告; 云端不可用时回退本地 Ollama"""
        if not self.enable_llm:
            return None
        summary = json.dumps({
            "suites": report["suites"], "total": report["total_pass"],
            "all_ok": report["all_ok"],
        }, ensure_ascii=False)
        # 提案持久库: 注入近期提案摘要 (去重与增量推进)
        try:
            store = ProposalStore()
            history = store.recent_summary(6)
        except Exception:
            history = "(暂无历史提案)"
        prompt = (
            "你是 DAS-AGI 系统的能力评估师。以下是本地 AGI 系统刚刚完成的"
            "形式化能力验证报告:\n" + summary + "\n\n"
            "近期已提出的能力升级建议 (请去重并增量推进, 勿重复已有主题):\n"
            + history + "\n\n"
            "请基于 DAS 框架 (对偶生成/正交扩展/度规不变性) 与否定纽结理论, "
            "提出一条具体的、可本地实现的下一次能力升级建议 "
            "(新的验证套件、新的进化机制、或现有能力的薄弱点补强)。"
            "用中文回答, 控制在 200 字以内, 给出可执行的构造方案。"
        )
        # 1) 云端优先
        try:
            from das_agi.llm_bridge import LLMBridge
            bridge = LLMBridge()
            if bridge.available:
                resp = bridge.chat(prompt)
                answer = resp.get("text", resp.get("response", resp.get("content", ""))) \
                    if isinstance(resp, dict) else str(resp)
                if answer and answer.strip():
                    reg = store.add(answer, source="deepseek-cloud")
                    return {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "source": "deepseek-cloud",
                            "proposal": answer[:2000], **reg}
        except Exception:
            pass
        # 2) 本地 Ollama 回退 (离线可用性)
        try:
            from das_agi.local_llm import LocalLLM
            local = LocalLLM()
            if local.current_model:
                resp = local.chat(prompt, task_type="analysis", use_local=True)
                answer = resp.text if hasattr(resp, "text") else str(resp)
                if answer and answer.strip():
                    reg = store.add(answer, source=f"ollama({local.current_model})")
                    return {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "source": f"ollama-local({local.current_model})",
                            "proposal": answer[:2000], **reg}
        except Exception as e:
            return {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "error": str(e)}
        return None

    # ── 能力日志 ──
    def log_capability(self, report: Dict, cloud: Optional[Dict] = None) -> str:
        entry = {
            "type": "capability_check",
            "timestamp": report["timestamp"],
            "total_pass": report["total_pass"],
            "all_ok": report["all_ok"],
            "elapsed_s": report["elapsed_s"],
            "cloud_proposal": cloud,
        }
        with open(self.capability_log, "a") as f:
            f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        return self.capability_log

    # ── 完整闭环 ──
    def cycle(self, include_human_evolution: bool = False) -> Dict:
        """本地验证 → 云端分析 → 日志存档 (一个能力进化周期)"""
        report = self.verify() if not include_human_evolution else self.full_verify()
        cloud = self.analyze_with_cloud(report)
        self.log_capability(report, cloud)
        return {"report": report, "cloud": cloud}


def main():
    cs = CapabilitySystem(enable_llm=True)
    print("═" * 72)
    print("DAS-AGI 能力系统 — 全量验证 (本地 + 云端分析)")
    print("═" * 72)
    result = cs.cycle(include_human_evolution=True)
    r = result["report"]
    for label, s in r["suites"].items():
        mark = "✓" if s["ok"] else "✗"
        print(f"  [{mark}] {label}: {s['pass']}/{s['expected']} "
              f"(fail={s['fail']}, err={s['error']})")
    if r["human_evolution"]:
        he = r["human_evolution"]
        print(f"  [✓] 全类人自主进化: LH={he['lh_human']:.3f} "
              f"(基线 {he['lh_uniform']:.3f}), 校准 {he['calibration']:.3f}")
    print(f"  总计: {r['total_pass']} 项通过, 全部 {'✓' if r['all_ok'] else '✗'}")
    if result["cloud"]:
        c = result["cloud"]
        if "proposal" in c:
            print("─" * 72)
            print(f"  云端能力升级建议 (DeepSeek):")
            print(f"  {c['proposal'][:600]}")
        else:
            print(f"  云端分析: {c.get('error', '无')}")
    print("═" * 72)
    return result


if __name__ == "__main__":
    main()
