"""Pruning / sparsity / scoring: exactness of the fast paths against their references."""
import struct

import numpy as np
import pytest

from conftest import needs_model


def _f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def test_hist_threshold_drops_requested_fraction():
    from dasmind.prune.calib import hist_threshold
    h = np.zeros(512)
    h[100:300] = 1.0
    thr = hist_threshold(h, 0.25)
    # 25% of the mass lies below bin 150; values are kept if v > thr (bin start = (k + 1648) << 19)
    assert _f32((149 + 1648) << 19) < thr <= _f32((151 + 1648) << 19)
    assert hist_threshold(h, 0.0) <= _f32((100 + 1648) << 19)


def test_vocab_subset_keeps_control_tokens():
    from dasmind.prune.plan import vocab_subset
    ids = vocab_subset(151669, 1000, "rank")
    assert ids[0] == 0 and np.all(np.diff(ids) > 0)
    assert {151643, 151645, 151668} <= set(ids.tolist()) and len(ids) == 1000 + 151669 - 151643
    cnt = np.zeros(151669)
    cnt[[5, 7, 9]] = [3, 2, 1]
    assert set(vocab_subset(151669, 2, "freq", cnt).tolist()) >= {5, 7}


@pytest.fixture(scope="module")
def eng():
    from dasmind import models
    from dasmind.engine import Engine
    from dasmind.tokenizer import Tokenizer
    gguf, tokp = models.ensure(models.DEFAULT_MODEL)
    tok = Tokenizer(tokp)
    E = Engine(gguf, n_seq=4, ctx=512)
    text = ("The Roman Empire lasted in the west until 476 AD. The derivative of x squared is two x. "
            "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n") * 3
    ids = tok.encode(text)[:160]
    E.stats_begin(4)
    E.prefill(0, ids, want_logits=False)
    st = E.stats_get()
    E.stats_end()
    yield E, tok, st
    E.close()


def _decode(E, prompt, steps, sparse):
    E.sparse_exec(sparse)
    lg, am = E.prefill(1, prompt)
    t, logits, out = int(am[-1]), [lg[-1].copy()], []
    for s in range(steps):
        lg, am = E.decode([1], [t], [len(prompt) + s], [0])
        logits.append(lg[0].copy())
        out.append(t)
        t = int(am[0])
    return np.array(logits), out


@needs_model
@pytest.mark.parametrize("mode", ["up", "gate", "h", "static"])
def test_sparse_kernels_equal_masked_dense(eng, mode):
    from dasmind.prune.calib import hist_threshold
    E, tok, st = eng
    E.cfg_reset(0)
    kind = {"up": 0, "gate": 1, "h": 2}
    for l in range(E.n_layer):
        if mode == "static":
            E.cfg_ffn(l, "static", idx=np.sort(np.argsort(-st["neuron"][l, 2])[:E.ffn // 2]).astype(np.int32))
        else:
            E.cfg_ffn(l, mode, thr=hist_threshold(st["hist"][l, kind[mode]], 0.5))
    E.cfg_bias(3, 1, np.full(E.dim, 0.01, np.float32))
    prompt = tok.encode("Question: What is the capital of France? Answer:")
    try:
        sim, so = _decode(E, prompt, 8, sparse=False)
        fast, fo = _decode(E, prompt, 8, sparse=True)
        cnt = E.sparse_counts(reset=True)
    finally:
        E.cfg_reset(0)
        E.sparse_exec(True)
    assert np.array_equal(sim, fast) and so == fo
    assert (cnt[:, 0] <= cnt[:, 1]).all() and cnt[:, 1].sum() > 0


@needs_model
def test_score_matches_full_logits(eng):
    E, tok, _ = eng
    ids = tok.encode("Mathematics is the study of numbers, shapes and patterns, and of the rules that link them.")
    lg, am = E.prefill(0, ids, all_logits=True)
    x = lg.astype(np.float64)
    lse = x.max(1) + np.log(np.exp(x - x.max(1, keepdims=True)).sum(1))
    ref = x[np.arange(len(ids) - 1), ids[1:]] - lse[:-1]
    lp, am2 = E.score([0] * len(ids), ids, list(range(len(ids))), list(range(len(ids) - 1)), ids[1:])
    assert np.abs(lp - ref).max() < 1e-4 and (am2 == am[:-1]).all()


@needs_model
def test_multiple_choice_prefix_sharing_matches_naive(eng):
    from dasmind.evals.data import MCItem
    from dasmind.evals.harness import multiple_choice
    E, tok, _ = eng
    items = [MCItem("t", "The capital of France is", [" Rome.", " Paris.", " a small village in Peru."], 1),
             MCItem("t", "Water freezes at", [" 100 degrees Celsius.", " 0 degrees Celsius."], 1),
             MCItem("t", "", [" too.", " also."], 0, contexts=["I like tea, and she likes it", "I like tea, and he does"])]
    r = multiple_choice(E, tok, items)
    for i, it in enumerate(items):
        lls, nb = [], []
        for j, c in enumerate(it.choices):
            ctx = it.contexts[j] if it.contexts else it.context
            n_ctx, whole = len(tok.encode(ctx)), tok.encode(ctx + c)
            whole = tok.encode(ctx) + whole[n_ctx:]
            lp, _ = E.score([0] * len(whole), whole, list(range(len(whole))), list(range(n_ctx - 1, len(whole) - 1)),
                            whole[n_ctx:])
            lls.append(float(lp.astype(np.float64).sum()))
            nb.append(len(c.encode()))
        assert r["pred"][i] == int(np.argmax(lls))
        assert r["pred_norm"][i] == int(np.argmax(np.array(lls) / np.array(nb)))


@needs_model
def test_skip_with_bias_and_lossless_selfspec(eng):
    from dasmind.prune.selfspec import greedy, selfspec
    from dasmind.tokenizer import render_chat
    E, tok, st = eng
    prompt = tok.encode(render_chat([{"role": "user", "content": "List three primary colours."}]))
    base = greedy(E, prompt, 24, tok.stop_ids, 0)
    E.cfg_reset(1)
    for l in (5, 9, 13, 20):
        E.cfg_skip(l, attn=True, profile=1)
        E.cfg_bias(l, 0, (st["sum_sub"][l, 0] / max(st["tokens"], 1)).astype(np.float32), profile=1)
    E.cfg_ffn(10, "up", thr=1e-3, profile=1)
    for k in (1, 3):
        r = selfspec(E, prompt, 24, k, tok.stop_ids, draft=1)
        assert r["tokens"] == base["tokens"] and r["calls"] > 0
    E.cfg_reset(1)


@needs_model
def test_chat_service_installs_prune_plan(tmp_path, monkeypatch):
    from dasmind.chat import ChatService
    from dasmind.prune import calib as pcal

    def fake_calibrate(E, tok, *a, **k):  # small stand-in for the cached WikiText/GSM8K calibration
        E.stats_begin(4)
        E.prefill(0, tok.encode("The quick brown fox jumps over the lazy dog. " * 8), want_logits=False)
        st = E.stats_get()
        E.stats_end()
        T = max(st["tokens"], 1)
        return {"cos_sub": st["cos_sub"] / T, "mean_sub": st["sum_sub"] / T}

    monkeypatch.setattr(pcal, "calibrate", fake_calibrate)
    monkeypatch.setattr(pcal, "calib_dir", lambda: tmp_path)
    with pytest.raises(ValueError, match="vocabulary"):
        ChatService(n_slots=1, ctx=512, db_path=tmp_path / "v.db", prune="combo:attn:2+vocab:32768")
    svc = ChatService(n_slots=1, ctx=512, db_path=tmp_path / "c.db", prune="depth:attn:3")
    try:
        info = svc.status()["prune"]
        assert info["spec"] == "depth:attn:3" and len(info["skip_attn"]) == 3 and not info["skip_ffn"]
        ids = svc.tok.encode("Pruned models still answer questions.")
        pruned, _ = svc.engine.prefill(0, ids)
        svc.engine.cfg_reset(0)
        dense, _ = svc.engine.prefill(0, ids)
        assert not np.allclose(pruned[-1], dense[-1], atol=1e-3)
    finally:
        svc.close()
