"""
实用本地 DAS-AGI 助手 (Local Assistant)
=======================================

分工设计 (依据自然任务谱探测结论 N1-N3):
  - 本地确定性内核 (LocalAGI): 持久记忆 · 结构化模式学习 · 可验证推理 · 自诊断
    —— 承担 DAS 占优的低谱阶/结构化任务与可验证层;
  - 实用技能: 本地文件检索 · 笔记 · CSV 模式学习 · 安全计算 · 会话报告;
  - 算术与开放语义按分工留给外部 LLM (可选接入), 本程序不假装会。
"""
import csv
import json
import os
import time

import numpy as np

from das_agi.local_agi import LocalAGI, now_iso, NL
from das_agi.spectral import SpectralLearner

STATE_PATH = os.path.join("das_agi_state", "local_agi_state.json")
NOTES_PATH = os.path.join("das_agi_state", "assistant_notes.txt")
LOG_PATH = os.path.join("das_agi_logs", "assistant_log.jsonl")
SEARCH_EXTS = {".py", ".md", ".json", ".tex", ".txt", ".sh", ".csv"}
SKIP_DIRS = {"__pycache__", ".git", "node_modules", "figures", "__MACOSX"}
MAX_SEARCH_BYTES = 300 * 1024


class LocalAssistant:
    """实用本地 AGI 助手: LocalAGI 认知内核 + 本地文件/笔记/模式技能"""

    def __init__(self, resume=True, dim=6, seed=42):
        self.agi = LocalAGI(dim=dim, seed=seed, save_path=STATE_PATH)
        os.makedirs("das_agi_state", exist_ok=True)
        os.makedirs("das_agi_logs", exist_ok=True)
        if resume:
            if self.agi.load_state():
                print("[助手] 已恢复持久状态:", STATE_PATH)
        self.handled = 0
        self.fallback = 0

    # ── 主入口 ──────────────────────────────────────────────────────────

    COMMAND_PREFIXES = ("/", "状态", "统计", "搜索 ", "读文件 ", "笔记", "模式学习 ",
                        "应用模式 ", "报告", "帮助", "菜单", "退出", "help", "exit", "quit", "?")

    def handle(self, text):
        t = text.strip()
        if not t:
            return ""
        low = t.lower()
        if any(t.startswith(p) or low.startswith(p) for p in self.COMMAND_PREFIXES):
            self.handled += 1
        if low in ("/exit", "exit", "quit", "退出"):
            return "__EXIT__"
        if low in ("/help", "help", "帮助", "菜单", "?"):
            return self._help()
        if t == "/status" or t == "状态" or t == "/stats" or t == "统计":
            return self.agi.stats_text()
        if t.startswith("/search ") or t.startswith("搜索 "):
            return self._search(t.split(None, 1)[1])
        if t.startswith("/read ") or t.startswith("读文件 "):
            return self._read(t.split(None, 1)[1])
        if t.startswith("/note") or t.startswith("笔记"):
            return self._note(t)
        if t.startswith("/pattern ") or t.startswith("模式学习 "):
            return self._pattern(t.split(None, 1)[1])
        if t.startswith("/apply ") or t.startswith("应用模式 "):
            return self._apply(t.split(None, 1)[1])
        if t.startswith("/report") or t == "报告":
            return self._report()
        r = self.agi.step(text)
        self._log(text, r)
        self.fallback += 1
        return r["response"]

    # ── 帮助 ────────────────────────────────────────────────────────────

    def _help(self):
        return (NL + "本地 DAS-AGI 助手 · 命令菜单" + NL
                + "─" * 44 + NL
                + "状态/统计        系统自诊断与状态报告" + NL
                + "计算 <表达式>     安全计算 (AST 白名单)" + NL
                + "记住 <内容>       写入持久语义记忆" + NL
                + "回忆 <线索>       检索语义与情景记忆" + NL
                + "<任意问题>        本地知识库 + DAS 推理问答" + NL
                + "搜索 <关键词>     本地项目文件内容检索" + NL
                + "读文件 <路径>     读取文件开头" + NL
                + "笔记 [内容]       查看或追加一条笔记" + NL
                + "模式学习 <csv路径> [目标列]   从 CSV 学习结构化模式" + NL
                + "应用模式 <名称> <数值...>    应用已学模式预测" + NL
                + "创意 <主题>       创造力生成" + NL
                + "自我改进          元认知驱动的改进动作" + NL
                + "报告              生成会话报告并保存状态" + NL
                + "退出              保存状态并退出")

    # ── 文件检索 ────────────────────────────────────────────────────────

    def _search(self, kw):
        kw_low = kw.lower()
        hits = []
        for root, dirs, files in os.walk("."):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for name in files:
                ext = os.path.splitext(name)[1].lower()
                if ext not in SEARCH_EXTS:
                    continue
                path = os.path.join(root, name)
                if kw_low in name.lower():
                    hits.append((path, 0, "(文件名匹配)"))
                    continue
                try:
                    size = os.path.getsize(path)
                    if size > MAX_SEARCH_BYTES:
                        continue
                    with open(path, encoding="utf-8", errors="ignore") as f:
                        for ln, line in enumerate(f, 1):
                            if kw_low in line.lower():
                                hits.append((path, ln, line.strip()[:90]))
                                break
                except Exception:
                    continue
                if len(hits) >= 10:
                    break
            if len(hits) >= 10:
                break
        if not hits:
            return f"未找到与「{kw}」相关的本地文件"
        out = [f"检索「{kw}」命中 {len(hits)} 处 (最多显示 10):"]
        for path, ln, snippet in hits[:10]:
            out.append(f"  {path}" + (f":{ln}" if ln else "") + "  " + snippet)
        return NL.join(out)

    def _read(self, path):
        if not os.path.exists(path):
            return f"文件不存在: {path}"
        try:
            with open(path, encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
            head = "".join(lines[:40])
            total = len(lines)
            return f"文件 {path} (共 {total} 行, 显示前 40 行):" + NL + head
        except Exception as e:
            return f"读取失败: {e}"

    # ── 笔记 ────────────────────────────────────────────────────────────

    def _note(self, text):
        parts = text.split(None, 1)
        if len(parts) < 2:
            if not os.path.exists(NOTES_PATH):
                return "笔记为空"
            with open(NOTES_PATH, encoding="utf-8") as f:
                lines = f.read().strip().split(chr(10))
            return "笔记 (" + str(len(lines)) + " 条):" + NL + NL.join(lines[-20:])
        content = parts[1].strip()
        with open(NOTES_PATH, "a", encoding="utf-8") as f:
            f.write(now_iso() + "  " + content + chr(10))
        self.agi.beliefs.assert_fact("note 记录 " + content[:40])
        return "已记录笔记: " + content[:80]

    # ── CSV 模式学习 ────────────────────────────────────────────────────

    def _pattern(self, args):
        parts = args.split()
        path = parts[0]
        if not os.path.exists(path):
            return f"CSV 文件不存在: {path}"
        target = int(parts[1]) if len(parts) > 1 else -1
        try:
            with open(path, encoding="utf-8", errors="ignore") as f:
                rows = list(csv.reader(f))
            header = rows[0] if rows else []
            data = rows[1:] if header else rows
            data = [r for r in data if len(r) >= 2]
            if len(data) < 8:
                return "数据不足 (至少 8 行)"
            ncols = len(data[0])
            target = target % ncols
            X, y = [], []
            for r in data:
                try:
                    feats = [float(v) for i, v in enumerate(r) if i != target]
                    label = float(r[target])
                except ValueError:
                    continue
                X.append(feats)
                y.append(label)
            if len(X) < 8:
                return "数值化后样本不足 (至少 8 行)"
            Xa = np.array(X)
            ya = np.array(y)
            med = np.median(Xa, axis=0)
            bits = (Xa > med).astype(int)
            ybin = (ya > np.median(ya)).astype(float)
            name = os.path.splitext(os.path.basename(path))[0]
            learner = SpectralLearner(max_degree=3, max_terms=8)
            split = int(len(bits) * 0.7)
            learner.fit(bits[:split], ybin[:split])
            pred = learner.predict(bits[split:])
            acc = float(np.mean((pred >= 0.5) == ybin[split:]))
            self.agi.patterns[name] = {
                "weights": {str(k): float(v) for k, v in learner.weights.items()},
                "bias": float(learner.bias), "n": int(learner.n),
                "accuracy": acc, "explain": learner.explain(),
            }
            colnames = header if header else [f"c{i}" for i in range(ncols)]
            feats = [colnames[i] for i in range(ncols) if i != target]
            return (f"模式 {name} 已学习 (n={learner.n} 特征, 训练 {split} 行): "
                    f"留出准确率 {acc:.2f}; 结构: " + learner.explain(feats))
        except Exception as e:
            return f"模式学习失败: {e}"

    def _apply(self, args):
        parts = args.split()
        name = parts[0]
        pat = self.agi.patterns.get(name)
        if not pat:
            return f"未找到模式 {name} (可用: {list(self.agi.patterns.keys())})"
        vals = [float(v) for v in parts[1:]]
        if len(vals) != int(pat["n"]):
            return f"需要 {pat['n']} 个输入值, 收到 {len(vals)} 个"
        from das_agi.spectral import SpectralLearner as SL
        learner = SL()
        learner.n = int(pat["n"])
        learner.bias = float(pat["bias"])
        learner.weights = {int(k): float(v) for k, v in pat["weights"].items()}
        score = float(learner.predict(np.array([vals], dtype=int))[0])
        label = 1 if score >= 0.5 else 0
        return (f"模式 {name} 预测: {label} (得分 {score:.3f}, "
                f"该模式留出准确率 {pat.get('accuracy', 0):.2f})")

    # ── 报告与日志 ──────────────────────────────────────────────────────

    def _log(self, text, r):
        ev = {"t": now_iso(), "input": text[:120], "intent": r.get("intent"),
              "success": r.get("success"), "reward": r.get("reward")}
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(ev, ensure_ascii=False) + chr(10))

    def _report(self):
        s = self.agi.stats()
        notes = 0
        if os.path.exists(NOTES_PATH):
            with open(NOTES_PATH, encoding="utf-8") as f:
                notes = len(f.read().strip().split(chr(10)))
        self.agi.save_state()
        ts = time.strftime("%Y%m%d_%H%M%S")
        path = os.path.join("das_agi_logs", f"assistant_report_{ts}.txt")
        lines = [
            "本地 DAS-AGI 助手 · 会话报告 " + now_iso(),
            "─" * 48,
            "认知状态: 维度 " + str(s["dimension"]) + ", 概念 " + str(s["concepts"])
            + ", 事实 " + str(s["facts"]) + ", 规则 " + str(s["rules"]),
            "技能数: " + str(s["skills"]) + "  模式数: " + str(len(self.agi.patterns))
            + "  笔记数: " + str(notes),
            "情景记忆: " + str(s["episodes"]) + " 条  总步数: " + str(s["total_steps"]),
            "元认知信心: " + str(s["metacognition_confidence"])
            + "  最弱域: " + str(s["weakest_domain"]),
            "自模型留出准确率: " + str(s["self_model_accuracy"]),
            "驱动力: " + json.dumps(s["drives"], ensure_ascii=False),
            "公理三度规不变性: " + ("成立" if s["axiom_iii_invariant"] else "失败"),
            "─" * 48,
            "助手统计: 命令直达 " + str(self.handled) + " 次, 认知循环 " + str(self.fallback) + " 次",
        ]
        with open(path, "w", encoding="utf-8") as f:
            f.write(NL.join(lines) + NL)
        return "会话报告已保存: " + path + NL + NL.join(lines)

