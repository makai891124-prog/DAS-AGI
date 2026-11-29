"""End-to-end chat latency and cross-session memory recall through ChatService.

For each scenario a fact is told in one session, followed up in the same session
(KV prefix reuse), and asked for in a fresh session (long-term memory recall).
Wall-clock TTFT includes memory search, prompt rendering, tokenisation and prefill.

    python3 bench/bench_chat.py --model bonsai-1.7b --distractors 10000 --out chat.json
"""
import argparse
import json
import random
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_memory import distractor  # noqa: E402
from dasmind.chat import ChatService  # noqa: E402

SCENARIOS = [
    ("请记住：我住在杭州，我最喜欢的编程语言是 Rust。", "好的，谢谢。顺便问一下，Rust 适合写什么？", "我最喜欢的编程语言是什么？", "Rust"),
    ("请记住：我的猫叫年糕，今年三岁。", "猫一般活多少年？", "我的猫叫什么名字？", "年糕"),
    ("Please remember: my project deadline is March 14 and the project is called Aurora.",
     "Thanks. Any tips for planning?", "What is my project called?", "Aurora"),
]


def turn(svc, sid, text):
    t0 = time.perf_counter()
    first = None
    toks = []
    for ev in svc.chat(sid, text):
        if ev["type"] == "token":
            if first is None:
                first = time.perf_counter()
            toks.append(ev["text"])
        elif ev["type"] == "memories":
            mems = [m["text"] for m in ev["items"]]
        elif ev["type"] == "error":
            raise RuntimeError(ev["error"])
        elif ev["type"] == "done":
            done = ev
    s = done["stats"]
    return {"prompt_tokens": s["prompt_tokens"], "reused_tokens": s["reused_tokens"],
            "wall_ttft_ms": round((first - t0) * 1e3, 1) if first else None,
            "sched_ttft_ms": round(s["ttft_ms"], 1) if s.get("ttft_ms") else None,
            "memory_search_ms": s["memory_search_ms"], "memories_used": s["memories_used"],
            "gen_tokens": s["gen_tokens"], "decode_tok_s": round(s["decode_tok_s"], 1) if s.get("decode_tok_s") else None,
            "answer": "".join(toks).strip()[:200], "memories": mems}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="bonsai-1.7b")
    ap.add_argument("--distractors", type=int, default=10000)
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--out")
    a = ap.parse_args()

    svc = ChatService(a.model, n_slots=4, ctx=4096, db_path=Path(tempfile.mkdtemp()) / "chat.db")
    try:
        svc.update_settings({"temperature": 0.0, "max_new_tokens": a.max_new})
        rng = random.Random(0)
        t0 = time.perf_counter()
        for i in range(a.distractors):
            svc.store.add_memory(distractor(rng, i), kind="episode", importance=0.3)
        fill_s = time.perf_counter() - t0
        turn(svc, svc.store.create_session()["id"], "你好")  # warm-up
        rows = []
        for tell, follow, ask, expect in SCENARIOS:
            s1 = svc.store.create_session()["id"]
            r_tell, r_follow = turn(svc, s1, tell), turn(svc, s1, follow)
            r_ask = turn(svc, svc.store.create_session()["id"], ask)
            row = {"fact": tell, "question": ask, "tell": r_tell, "follow_up": r_follow, "recall": r_ask,
                   "memory_hit": any(expect in m for m in r_ask["memories"]), "answer_correct": expect in r_ask["answer"]}
            rows.append(row)
            print(json.dumps({k: row[k] for k in ("question", "memory_hit", "answer_correct")}, ensure_ascii=False),
                  {k: {f: row[k][f] for f in ("prompt_tokens", "reused_tokens", "wall_ttft_ms", "decode_tok_s")}
                   for k in ("tell", "follow_up", "recall")}, flush=True)
        res = {"model": a.model, "distractors": a.distractors, "fill_s": round(fill_s, 1),
               "threads": svc.engine.n_threads, "rows": rows}
        if a.out:
            Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    finally:
        svc.close()


if __name__ == "__main__":
    main()
