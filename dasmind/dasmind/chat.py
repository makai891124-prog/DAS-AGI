"""Chat service: sessions, prompt assembly, long-term memory, streaming."""
from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import asdict, fields
from pathlib import Path

from . import models
from .engine import Engine
from .generate import Request, SamplingParams, Scheduler
from .memory import Store
from .tokenizer import Tokenizer, render_chat

DEFAULT_SYSTEM = (
    "你是 DASMind，一个完全运行在用户本地电脑上的 AI 助手（模型：Ternary-Bonsai，三值权重）。"
    "回答准确、简洁、友好；不确定时直接说明，不要编造。"
    "用户消息中如果附带【长期记忆】，那是你过去和用户交流时记下的内容，相关时请直接利用。"
)

FACT_TRIGGER = re.compile(
    r"(记住|记一下|记下|请记得|别忘了|不要忘|我叫|我的名字|我是一[名个位]|我住在|我在.{0,8}工作|我喜欢|我不喜欢|我讨厌|"
    r"我的生日|我的爱好|我的.{1,8}是|remember|don't forget|do not forget|my name is|i live in|i work|i like|i love|"
    r"i hate|i prefer|my favou?rite|my birthday)", re.I)

DEFAULT_SETTINGS = {
    "temperature": 0.5, "top_k": 20, "top_p": 0.85, "min_p": 0.0, "repetition_penalty": 1.0,
    "presence_penalty": 0.0, "max_new_tokens": 768, "speculative": True, "max_draft": 3,
    "memory_enabled": True, "memory_k": 4, "auto_memory": True, "kv_history_think": True,
}
_SP_FIELDS = {f.name for f in fields(SamplingParams)}


def _memory_block(mems: list[dict]) -> str:
    label = {"fact": "事实", "summary": "总结", "episode": "对话", "note": "笔记"}
    lines = []
    for m in mems:
        day = time.strftime("%Y-%m-%d", time.localtime(m["created"]))
        text = " ".join(m["text"].split())
        lines.append(f"- [{label.get(m['kind'], m['kind'])} {day}] {text[:400]}")
    return "【长期记忆（可能相关）】\n" + "\n".join(lines)


class ChatService:
    def __init__(self, model: str = models.DEFAULT_MODEL, n_slots: int = 4, ctx: int = 4096, threads: int = 0,
                 db_path: str | Path | None = None, progress=None, prune: str | None = None,
                 draft_model: str | None = None):
        self.prune = prune if prune and prune != "dense" else None
        self.draft_model = draft_model or None
        self.draft = None
        if self.prune and any(p.split(":")[0] == "vocab" for p in self.prune.removeprefix("combo:").split("+")):
            raise ValueError("vocabulary trimming changes the sampled distribution; it is only for speculative drafts")
        self.prune_info = None
        self.store = Store(db_path or models.home() / "data" / "dasmind.db")
        self.n_slots, self.ctx, self.threads = n_slots, ctx, threads
        self.running: dict[str, Request] = {}
        self.lock = threading.RLock()
        self.engine = self.sched = None
        self.load_model(model, progress)

    # ------------------------------------------------------------ model
    def load_model(self, model: str, progress=None):
        gguf, tok = models.ensure(model, progress)
        with self.lock:
            if self.running:
                raise RuntimeError("cannot switch models while generating")
            if self.sched:
                self.sched.shutdown()
            if self.engine:
                self.engine.close()
            if self.draft:
                self.draft.close()
                self.draft = None
            t0 = time.time()
            self.engine = Engine(gguf, n_threads=self.threads, n_seq=self.n_slots, ctx=self.ctx)
            self.tok = Tokenizer(tok)
            if self.draft_model and self.draft_model != model:
                self.draft = self._load_draft(progress)
            self.load_s = time.time() - t0
            self.prune_info = self._apply_prune() if self.prune else None
            self.sched = Scheduler(self.engine, self.tok.stop_ids, lambda ids: self.tok.decode(ids, True),
                                   draft=self.draft)
            self.store.lib = self.engine.lib
            self.model_name = model if model in models.MODELS else Path(gguf).name

    def _load_draft(self, progress=None) -> Engine:
        """Small model of the same family that drafts tokens for speculative decoding (lossless: the main
        model verifies every token, so outputs follow the main model's distribution exactly)."""
        dgguf, dtok = models.ensure(self.draft_model, progress)
        D = Engine(dgguf, n_threads=self.threads, n_seq=1, ctx=self.ctx)
        if D.n_vocab != self.engine.n_vocab or Tokenizer(dtok).stop_ids != self.tok.stop_ids:
            D.close()
            raise ValueError(f"draft model {self.draft_model} does not share the main model's tokenizer")
        return D

    def _apply_prune(self) -> dict:
        """Install the pruning plan ``self.prune`` (see dasmind.prune.plan_from_spec) on the main profile.

        Calibration statistics and greedy depth searches are cached under ~/.dasmind/calib."""
        from .prune import calib as pcal
        from .prune.plan import apply_plan, plan_from_spec

        cal = pcal.calibrate(self.engine, self.tok)
        gpath = pcal.calib_dir() / f"{self.engine.path.stem}_greedy.json"
        cache = json.loads(gpath.read_text()) if gpath.exists() else {}
        plan = plan_from_spec(self.prune, cal, self.engine, self.tok, cache)
        gpath.write_text(json.dumps(cache))
        apply_plan(self.engine, plan, cal)
        return {"spec": self.prune, "skip_attn": plan.skip_attn, "skip_ffn": plan.skip_ffn,
                "ffn_mode": plan.ffn_mode, "ffn_drop": plan.ffn_drop}

    def close(self):
        if self.sched:
            self.sched.shutdown()
        if self.engine:
            self.engine.close()
        if self.draft:
            self.draft.close()
        self.store.close()

    # ------------------------------------------------------------ settings
    def settings(self) -> dict:
        s = dict(DEFAULT_SETTINGS)
        s.update(self.store.get_setting("defaults", {}))
        return s

    def update_settings(self, values: dict) -> dict:
        cur = self.settings()
        for k, v in values.items():
            if k in DEFAULT_SETTINGS:
                cur[k] = type(DEFAULT_SETTINGS[k])(v)
        self.store.set_setting("defaults", cur)
        return cur

    def status(self) -> dict:
        e = self.engine
        return {
            "model": self.model_name, "attribution": models.ATTRIBUTION, "layers": e.n_layer, "dim": e.dim,
            "weights_mb": round(e.weight_bytes / 1e6, 1), "threads": e.n_threads, "slots": e.n_seq, "ctx": e.ctx,
            "kv_mb": round(e.kv_bytes() / 1e6, 1), "load_s": round(self.load_s, 2), "memories": self.store.count_memories(),
            "busy": self.sched.busy(), "totals": dict(self.sched.totals), "models": models.list_models(),
            "prune": self.prune_info, "draft": self.draft_model if self.draft else None,
        }

    # ------------------------------------------------------------ prompts
    def _messages(self, sid: str, model_user: str, system: str | None):
        hist = [m for m in self.store.messages(sid) if m["role"] in ("user", "assistant")]
        msgs = [{"role": m["role"], "content": m["model_content"] or m["content"]} for m in hist]
        return [{"role": "system", "content": system or DEFAULT_SYSTEM}], msgs, [{"role": "user", "content": model_user}]

    def build_prompt(self, sid: str, user_text: str, mems: list[dict], max_new: int, history_think: bool = True):
        sess = self.store.get_session(sid)
        model_user = (_memory_block(mems) + "\n\n【用户】\n" + user_text) if mems else user_text
        head, hist, tail = self._messages(sid, model_user, sess and sess["system"])
        budget = self.engine.ctx - max_new - 8
        dropped = 0
        while True:
            ids = self.tok.encode(render_chat(head + hist + tail, history_think=history_think))
            if len(ids) <= budget or not hist:
                break
            cut = 2 if len(hist) >= 2 else 1  # drop the oldest user/assistant pair
            hist = hist[cut:]
            dropped += cut
        if len(ids) > budget:
            raise ValueError(f"message too long ({len(ids)} tokens, budget {budget})")
        return ids, model_user, dropped

    # ------------------------------------------------------------ chat
    def chat(self, sid: str, text: str, overrides: dict | None = None):
        """Generator of streaming events for one user turn."""
        text = text.strip()
        if not text:
            yield {"type": "error", "error": "empty message"}
            return
        if not self.store.get_session(sid):
            yield {"type": "error", "error": "unknown session"}
            return
        cfg = self.settings()
        cfg.update({k: v for k, v in (overrides or {}).items() if k in DEFAULT_SETTINGS})
        with self.lock:
            if sid in self.running:
                yield {"type": "error", "error": "this session is already generating"}
                return
            self.running[sid] = None
        try:
            t0 = time.perf_counter()
            mems = []
            if cfg["memory_enabled"]:
                # memories from this session are redundant while its history still fits in the context
                n_hist = len(self.store.messages(sid))
                mems = self.store.search(text, k=int(cfg["memory_k"]), exclude_session=sid if n_hist < 24 else None)
            mem_ms = (time.perf_counter() - t0) * 1e3
            yield {"type": "memories", "items": mems, "search_ms": round(mem_ms, 2)}
            ids, model_user, dropped = self.build_prompt(sid, text, mems, int(cfg["max_new_tokens"]),
                                                         bool(cfg["kv_history_think"]))
            sp = SamplingParams(**{k: cfg[k] for k in cfg if k in _SP_FIELDS})
            req = Request(prompt=ids, params=sp, session=sid)
            with self.lock:
                self.running[sid] = req
            self.sched.submit(req)
            while True:
                ev = req.events.get()
                if ev["type"] == "token":
                    yield ev
                    continue
                if ev["type"] == "error":
                    yield ev
                    return
                break
            reply = ev["text"].strip()
            stats = dict(ev["stats"], memory_search_ms=round(mem_ms, 2), memories_used=len(mems),
                         history_dropped=dropped)
            self.store.add_message(sid, "user", text, model_content=model_user)
            mid = self.store.add_message(sid, "assistant", reply, stats=stats)
            if len(self.store.messages(sid)) <= 2:
                self.store.update_session(sid, title=" ".join(text.split())[:24])
            saved = []
            if cfg["auto_memory"] and stats.get("finish_reason") != "cancelled":
                saved = self.remember_turn(sid, text, reply)
            yield {"type": "done", "text": reply, "stats": stats, "message_id": mid, "saved_memories": saved}
        except Exception as e:
            yield {"type": "error", "error": str(e)}
        finally:
            with self.lock:
                self.running.pop(sid, None)

    def stop(self, sid: str) -> bool:
        req = self.running.get(sid)
        if req is None:
            return False
        req.cancel.set()
        return True

    def remember_turn(self, sid: str, user: str, reply: str) -> list[int]:
        if FACT_TRIGGER.search(user):
            return [self.store.add_memory(user, kind="fact", session=sid, importance=0.9)]
        saved = []
        episode = f"用户：{user}\n助手：{reply}"
        if len(episode) > 900:
            episode = episode[:900] + "…"
        saved.append(self.store.add_memory(episode, kind="episode", session=sid, importance=0.3))
        return saved

    def complete(self, prompt_messages: list[dict], max_new: int = 256) -> tuple[str, dict]:
        """Blocking greedy completion (used for summaries and evaluation)."""
        ids = self.tok.encode(render_chat(prompt_messages))
        req = self.sched.submit(Request(prompt=ids, params=SamplingParams(temperature=0, max_new_tokens=max_new,
                                                                            speculative=True)))
        while True:
            ev = req.events.get()
            if ev["type"] == "done":
                return ev["text"].strip(), ev["stats"]
            if ev["type"] == "error":
                raise RuntimeError(ev["error"])

    def summarize_session(self, sid: str) -> list[dict]:
        msgs = self.store.messages(sid)
        convo = "\n".join(f"{'用户' if m['role'] == 'user' else '助手'}：{m['content']}" for m in msgs)[-6000:]
        if not convo:
            return []
        text, _ = self.complete([
            {"role": "system", "content": "你负责整理长期记忆。"},
            {"role": "user", "content": "从下面的对话中提取关于用户的重要事实、偏好、计划和结论，"
                                        "最多 5 条，每行一条，以“- ”开头，不要输出其他内容。\n\n" + convo},
        ], max_new=200)
        items = []
        for line in text.splitlines():
            line = line.strip().lstrip("-•*0123456789.、) ").strip()
            if len(line) >= 4:
                mid = self.store.add_memory(line, kind="summary", session=sid, importance=0.7)
                items.append({"id": mid, "text": line})
        return items


def sampling_from(cfg: dict) -> SamplingParams:
    return SamplingParams(**{k: cfg[k] for k in cfg if k in _SP_FIELDS})


__all__ = ["ChatService", "DEFAULT_SETTINGS", "DEFAULT_SYSTEM", "asdict"]
