"""End-to-end checks against the real kernel and the default model (skipped if not downloaded)."""
import pytest

from conftest import needs_model


@pytest.fixture(scope="module")
def stack():
    from dasmind import models
    from dasmind.engine import Engine
    from dasmind.generate import Scheduler
    from dasmind.tokenizer import Tokenizer
    gguf, tokp = models.ensure(models.DEFAULT_MODEL)
    tok = Tokenizer(tokp)
    eng = Engine(gguf, n_seq=2, ctx=1024)
    sched = Scheduler(eng, tok.stop_ids, lambda ids: tok.decode(ids, True))
    yield tok, eng, sched
    sched.shutdown()
    eng.close()


def _plain_greedy(eng, tok, ids, n, slot=1):
    _, am = eng.prefill(slot, ids, 0)
    t, pos, out = int(am[0]), len(ids), []
    while len(out) < n and t not in tok.stop_ids:
        out.append(t)
        _, a = eng.decode([slot], [t], [pos], [0], want_logits=False)
        t, pos = int(a[0]), pos + 1
    return out


@needs_model
@pytest.mark.parametrize("speculative", [False, True])
def test_scheduler_greedy_matches_plain_decode(stack, speculative):
    from dasmind.generate import Request, SamplingParams
    from dasmind.tokenizer import render_chat
    tok, eng, sched = stack
    ids = tok.encode(render_chat([{"role": "user", "content": "请把这句话原样重复两遍：今天天气很好，我们去公园散步吧。"}]))
    ref = _plain_greedy(eng, tok, ids, 48)
    r = sched.submit(Request(prompt=ids, params=SamplingParams(temperature=0, max_new_tokens=48, speculative=speculative)))
    while (ev := r.events.get())["type"] not in ("done", "error"):
        pass
    assert ev["type"] == "done" and r.generated == ref


@needs_model
def test_scheduler_with_draft_model_is_lossless(stack):
    """A disagreeing draft engine (the same model with five attention sublayers skipped) may change speed but
    never the greedy output; prompts longer than ``draft_catchup`` exercise the chunked draft catch-up."""
    from dasmind import models
    from dasmind.engine import Engine
    from dasmind.generate import Request, SamplingParams, Scheduler
    from dasmind.tokenizer import render_chat
    tok, eng, _ = stack
    D = Engine(models.ensure(models.DEFAULT_MODEL)[0], n_seq=1, ctx=1024)
    for layer in (4, 9, 14, 19, 24):
        D.cfg_skip(layer, attn=True, profile=0)
    sched = Scheduler(eng, tok.stop_ids, lambda ids: tok.decode(ids, True), draft=D, draft_catchup=16)
    sched._model_draft_len = lambda r, room: min(2, room)  # a same-size draft never pays; force drafting
    try:
        for text in ("请把这句话原样重复两遍：今天天气很好，我们去公园散步吧。", "Explain in two sentences why the sky is blue."):
            ids = tok.encode(render_chat([{"role": "user", "content": text}]))
            ref = _plain_greedy(eng, tok, ids, 40)
            r = sched.submit(Request(prompt=ids, params=SamplingParams(temperature=0, max_new_tokens=40)))
            while (ev := r.events.get())["type"] not in ("done", "error"):
                pass
            assert ev["type"] == "done" and r.generated == ref
        t = sched.totals
        assert t["spec_calls"] > 0 and 0 < t["spec_accepted"] < t["spec_drafted"] and t["draft_tokens_fed"] > 0
    finally:
        sched.shutdown()
        D.close()


@needs_model
def test_draft_model_untouched_while_drafting_does_not_pay(stack):
    """When the draft length policy says 0 the draft engine must not be fed at all (no catch-up cost)."""
    from dasmind import models
    from dasmind.engine import Engine
    from dasmind.generate import Request, SamplingParams, Scheduler
    from dasmind.tokenizer import render_chat
    tok, eng, _ = stack
    D = Engine(models.ensure(models.DEFAULT_MODEL)[0], n_seq=1, ctx=1024)
    sched = Scheduler(eng, tok.stop_ids, lambda ids: tok.decode(ids, True), draft=D, draft_catchup=16)
    sched._model_draft_len = lambda r, room: 0
    try:
        ids = tok.encode(render_chat([{"role": "user", "content": "Explain in two sentences why the sky is blue."}]))
        ref = _plain_greedy(eng, tok, ids, 24)
        r = sched.submit(Request(prompt=ids, params=SamplingParams(temperature=0, max_new_tokens=24)))
        while (ev := r.events.get())["type"] not in ("done", "error"):
            pass
        assert ev["type"] == "done" and r.generated == ref
        assert sched.totals["draft_tokens_fed"] == 0 and sched.totals["spec_calls"] == 0
    finally:
        sched.shutdown()
        D.close()


@needs_model
def test_chat_service_remembers_across_sessions(tmp_path):
    from dasmind.chat import ChatService
    svc = ChatService(n_slots=1, ctx=2048, db_path=tmp_path / "c.db")
    try:
        svc.update_settings({"temperature": 0.0, "max_new_tokens": 48})

        def say(sid, text):
            evs = list(svc.chat(sid, text))
            assert evs[-1]["type"] == "done", evs[-1]
            mems = [m["text"] for e in evs if e["type"] == "memories" for m in e["items"]]
            return "".join(e["text"] for e in evs if e["type"] == "token"), mems, evs[-1]

        s1 = svc.store.create_session()["id"]
        _, _, done = say(s1, "请记住：我住在杭州，我最喜欢的编程语言是 Rust。")
        assert done["saved_memories"]
        _, _, done2 = say(s1, "好的，谢谢。")
        assert done2["stats"]["reused_tokens"] > done["stats"]["prompt_tokens"]  # whole first turn reused from KV
        s2 = svc.store.create_session()["id"]
        answer, mems, _ = say(s2, "我最喜欢的编程语言是什么？")
        assert any("Rust" in m for m in mems) and "Rust" in answer
    finally:
        svc.close()
