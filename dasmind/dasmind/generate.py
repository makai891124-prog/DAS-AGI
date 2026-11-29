"""Generation scheduler: continuous batching, KV prefix reuse, prompt-lookup
speculative decoding.

One background thread owns the (non-thread-safe) native engine.  Every
scheduler step builds a single forward batch containing

* one token for every stream that is currently decoding, and
* at most one prefill chunk of a newly admitted prompt,

so concurrent chats share each pass over the ternary weights (decode is
memory-bandwidth bound, so extra rows are cheap).  Each engine KV slot
remembers which tokens it holds; a new prompt reuses the longest common prefix
(system prompt, earlier turns) and only prefills the rest.

When exactly one stream is decoding, prompt-lookup decoding drafts tokens by
matching the last n-gram against the stream's own history (prompt incl.
retrieved memories + generated text) and verifies them in one batched call.
Greedy decoding stays bit-identical; with sampling the standard speculative
acceptance rule (point-mass draft) keeps the output distribution unchanged.
"""
from __future__ import annotations

import ctypes as C
import queue
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .engine import Engine


@dataclass
class SamplingParams:
    temperature: float = 0.5
    top_k: int = 20
    top_p: float = 0.85
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    max_new_tokens: int = 512
    seed: int = 0
    speculative: bool = True
    max_draft: int = 3
    penalty_window: int = 64

    @property
    def greedy(self) -> bool:
        return self.temperature <= 0

    def needs_logits(self) -> bool:
        return not self.greedy or self.repetition_penalty != 1.0 or self.presence_penalty != 0.0


def token_distribution(logits: np.ndarray, sp: SamplingParams, recent) -> tuple[np.ndarray, np.ndarray]:
    """(token ids, probabilities) of the truncated sampling distribution.

    Mirrors ``dm_sample`` in the kernel (penalties, temperature, top-k, min-p,
    top-p) so speculative and plain sampling target the same distribution.
    """
    lg = logits.astype(np.float64, copy=True)
    if recent:
        r = np.fromiter(set(recent), dtype=np.int64)
        v = lg[r]
        if sp.repetition_penalty != 1.0:
            v = np.where(v > 0, v / sp.repetition_penalty, v * sp.repetition_penalty)
        lg[r] = v - sp.presence_penalty
    if sp.greedy:
        i = int(lg.argmax())
        return np.array([i]), np.array([1.0])
    k = min(sp.top_k if sp.top_k > 0 else 1024, lg.shape[0])
    idx = np.argpartition(-lg, k - 1)[:k]
    idx = idx[np.argsort(-lg[idx], kind="stable")]
    p = np.exp((lg[idx] - lg[idx[0]]) / sp.temperature)
    p /= p.sum()
    keep = k
    if sp.min_p > 0:
        below = np.nonzero(p < p[0] * sp.min_p)[0]
        if len(below):
            keep = max(1, int(below[0]))
    if 0 < sp.top_p < 1:
        c = np.cumsum(p[:keep])
        hit = np.nonzero(c >= sp.top_p)[0]
        if len(hit):
            keep = int(hit[0]) + 1
    p = p[:keep]
    return idx[:keep], p / p.sum()


def find_draft(history: list[int], max_draft: int, n_max: int = 4, n_min: int = 2) -> list[int]:
    """Prompt-lookup draft: continuation of the most recent earlier occurrence
    of the longest matching suffix n-gram."""
    L = len(history)
    if max_draft <= 0 or L < n_min + 1:
        return []
    for n in range(min(n_max, L - 1), n_min - 1, -1):
        tail = history[L - n:]
        first = tail[0]
        for s in range(L - n - 1, -1, -1):
            if history[s] == first and history[s:s + n] == tail:
                cont = history[s + n:s + n + max_draft]
                if cont:
                    return cont
    return []


@dataclass
class Request:
    prompt: list[int]
    params: SamplingParams = field(default_factory=SamplingParams)
    session: str | None = None
    events: "queue.Queue[dict]" = field(default_factory=queue.Queue)
    cancel: threading.Event = field(default_factory=threading.Event)
    # runtime state (scheduler thread only)
    slot: int = -1
    pending: list[int] = field(default_factory=list)
    n_past: int = 0
    next_tok: int = -1
    generated: list[int] = field(default_factory=list)
    text: str = ""
    rng: object = None
    np_rng: object = None
    acc_ema: float = 0.6
    d_seeded: bool = False
    done: bool = False
    stats: dict = field(default_factory=dict)
    t_submit: float = 0.0
    t_first: float = 0.0
    t_decode0: float = 0.0


class Slot:
    def __init__(self, idx: int):
        self.idx = idx
        self.tokens: list[int] = []
        self.owner: str | None = None
        self.busy = False
        self.last_used = 0.0


def _lcp(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    if n == 0:
        return 0
    x = np.asarray(a[:n], dtype=np.int64) != np.asarray(b[:n], dtype=np.int64)
    nz = np.flatnonzero(x)
    return int(nz[0]) if len(nz) else n


class Scheduler:
    def __init__(self, engine: Engine, stop_ids, detok, prefill_chunk: int = 256, draft: Engine | None = None,
                 draft_catchup: int = 64):
        self.eng = engine
        self.stop_ids = set(stop_ids)
        self.detok = detok
        self.prefill_chunk = prefill_chunk
        self.slots = [Slot(i) for i in range(engine.n_seq)]
        self.waiting: list[Request] = []
        self.active: list[Request] = []
        self.cv = threading.Condition()
        self.totals = {"steps": 0, "tokens_out": 0, "batched_rows": 0, "spec_calls": 0, "spec_drafted": 0,
                       "spec_accepted": 0, "prefill_tokens": 0, "reused_tokens": 0, "draft_tokens_fed": 0}
        # relative cost of verifying n tokens in one call (calibrated online)
        self.step_ms = {1: None, 2: None, 3: None, 4: None}
        self.cost_prior = {1: 1.0, 2: 1.27, 3: 1.68, 4: 2.08}
        # optional small draft model (same tokenizer) for speculative decoding of a single stream; its
        # sequence 0 holds the KV of ``d_tokens``, re-synchronised by longest common prefix every round
        self.draft = draft
        self.draft_catchup = draft_catchup
        self.d_tokens: list[int] = []
        self.d_ms: float | None = None
        self.d_cost_prior = draft.weight_bytes / engine.weight_bytes if draft is not None else 0.0
        # acceptance of the draft model, kept across requests (a property of the model pair, unlike the
        # per-request n-gram lookup); seeds each request's estimate
        self.d_acc = 0.75
        self._stop = False
        self.thread = threading.Thread(target=self._loop, name="dasmind-scheduler", daemon=True)
        self.thread.start()

    # ------------------------------------------------------------ public API
    def submit(self, req: Request) -> Request:
        if len(req.prompt) >= self.eng.ctx:
            raise ValueError(f"prompt has {len(req.prompt)} tokens, context is {self.eng.ctx}")
        req.t_submit = time.perf_counter()
        req.rng = (C.c_uint64 * 1)((req.params.seed or int(time.time_ns())) | 1)
        req.np_rng = np.random.default_rng(req.params.seed or None)
        with self.cv:
            self.waiting.append(req)
            self.cv.notify()
        return req

    def shutdown(self):
        with self.cv:
            self._stop = True
            self.cv.notify()
        self.thread.join(timeout=5)

    def busy(self) -> bool:
        return bool(self.waiting or self.active)

    # ------------------------------------------------------------ internals
    def _admit(self):
        free = [s for s in self.slots if not s.busy]
        while self.waiting and free:
            req = self.waiting.pop(0)
            best, best_key = None, None
            for s in free:
                key = (s.owner == req.session and req.session is not None, _lcp(s.tokens, req.prompt), -s.last_used)
                if best_key is None or key > best_key:
                    best, best_key = s, key
            free.remove(best)
            reuse = min(_lcp(best.tokens, req.prompt), len(req.prompt) - 1)
            best.busy = True
            best.owner = req.session
            best.tokens = req.prompt[:reuse]
            req.slot = best.idx
            req.n_past = reuse
            req.pending = req.prompt[reuse:]
            req.stats.update(prompt_tokens=len(req.prompt), reused_tokens=reuse, prefill_ms=0.0)
            self.totals["reused_tokens"] += reuse
            self.active.append(req)

    def _finish(self, req: Request, reason: str):
        req.done = True
        slot = self.slots[req.slot]
        slot.busy = False
        slot.last_used = time.perf_counter()
        now = time.perf_counter()
        n_gen = len(req.generated)
        dec_s = now - req.t_decode0 if req.t_decode0 else 0.0
        req.stats.update(
            finish_reason=reason,
            gen_tokens=n_gen,
            ttft_ms=(req.t_first - req.t_submit) * 1e3 if req.t_first else None,
            decode_tok_s=(n_gen - 1) / dec_s if n_gen > 1 and dec_s > 0 else None,
            total_ms=(now - req.t_submit) * 1e3,
        )
        req.events.put({"type": "done", "text": req.text, "stats": dict(req.stats)})

    def _emit(self, req: Request, tok: int) -> bool:
        """Append a sampled token; returns False when the stream must stop."""
        if req.t_first == 0.0:
            req.t_first = time.perf_counter()
            req.t_decode0 = req.t_first
        if tok in self.stop_ids:
            self._finish(req, "stop")
            return False
        req.generated.append(tok)
        full = self.detok(req.generated)
        if not full.endswith("\ufffd") and len(full) > len(req.text) and full.startswith(req.text):
            req.events.put({"type": "token", "text": full[len(req.text):]})
            req.text = full
        elif not full.endswith("\ufffd") and not full.startswith(req.text):
            req.text = full
        self.totals["tokens_out"] += 1
        if req.cancel.is_set():
            self._finish(req, "cancelled")
            return False
        if len(req.generated) >= req.params.max_new_tokens:
            self._finish(req, "length")
            return False
        if req.n_past + 1 >= self.eng.ctx:
            self._finish(req, "context")
            return False
        req.next_tok = tok
        return True

    def _recent(self, req: Request) -> list[int]:
        w = req.params.penalty_window
        return (req.prompt + req.generated)[-w:] if w > 0 else []

    def _sample(self, req: Request, logits, argmax: int) -> int:
        sp = req.params
        if logits is None:
            return int(argmax)
        recent = list(dict.fromkeys(self._recent(req))) if sp.repetition_penalty != 1.0 or sp.presence_penalty else []
        return self.eng.sample(logits, temp=sp.temperature, top_k=sp.top_k, top_p=sp.top_p, min_p=sp.min_p,
                               rng_state=req.rng, recent=recent, rep_penalty=sp.repetition_penalty,
                               presence_penalty=sp.presence_penalty)

    def _step(self):
        dec = [r for r in self.active if not r.pending and not r.done]
        pre = next((r for r in self.active if r.pending and not r.done), None)
        for r in list(dec) + ([pre] if pre else []):
            if r.cancel.is_set():
                self._finish(r, "cancelled")
        dec = [r for r in dec if not r.done]
        if pre is not None and pre.done:
            pre = None
        if not dec and pre is None:
            return
        if len(dec) == 1 and pre is None and dec[0].params.speculative:
            self._spec_step(dec[0])
            return
        seq, tok, pos, rows, owners = [], [], [], [], []
        for r in dec:
            rows.append(len(tok))
            owners.append(r)
            seq.append(r.slot)
            tok.append(r.next_tok)
            pos.append(r.n_past)
        chunk = []
        if pre is not None:
            limit = self.prefill_chunk if not dec else max(32, self.prefill_chunk // 2)
            chunk = pre.pending[:limit]
            base = len(tok)
            seq += [pre.slot] * len(chunk)
            tok += chunk
            pos += list(range(pre.n_past, pre.n_past + len(chunk)))
            if len(chunk) == len(pre.pending):
                rows.append(base + len(chunk) - 1)
                owners.append(pre)
        want = any(r.params.needs_logits() for r in owners)
        t0 = time.perf_counter()
        logits, am = self.eng.decode(seq, tok, pos, rows, want_logits=want)
        dt = (time.perf_counter() - t0) * 1e3
        self.totals["steps"] += 1
        self.totals["batched_rows"] += len(dec)
        for r in dec:
            self.slots[r.slot].tokens.append(r.next_tok)
            r.n_past += 1
        if pre is not None:
            self.slots[pre.slot].tokens.extend(chunk)
            pre.n_past += len(chunk)
            pre.pending = pre.pending[len(chunk):]
            pre.stats["prefill_ms"] += dt
            self.totals["prefill_tokens"] += len(chunk)
            if not pre.pending:
                pre.stats["prefill_tok_s"] = (pre.stats["prompt_tokens"] - pre.stats["reused_tokens"]) / max(
                    pre.stats["prefill_ms"], 1e-6) * 1e3
        for i, r in enumerate(owners):
            lg = logits[i] if (logits is not None and r.params.needs_logits()) else None
            self._emit(r, self._sample(r, lg, am[i]))

    def _cost(self, n: int) -> float:
        t1, tn, t2 = self.step_ms[1], self.step_ms.get(n), self.step_ms[2]
        if t1 and tn:
            return tn / t1
        if t1 and t2 and n > 2:  # not tried yet: extrapolate the measured 2-token cost (corrected once tried)
            return max(1.0, 1.0 + (n - 1) * (t2 / t1 - 1.0))
        return self.cost_prior[n]

    def _choose_draft(self, r: Request, draft: list[int]) -> list[int]:
        """Pick 0, 1 or 3 draft tokens maximising expected tokens per unit cost.

        With per-token acceptance a, verifying d drafts yields 1 + a + ... + a^d
        tokens (accepted prefix + one corrected/bonus token)."""
        a = r.acc_ema
        best_d, best_v = 0, 1.0
        for d, n in ((1, 2), (3, 4)):
            if len(draft) < d:
                break
            v = sum(a ** i for i in range(d + 1)) / self._cost(n)
            if v > best_v:
                best_d, best_v = d, v
        if best_d == 0:
            r.acc_ema += 0.03 * (0.5 - a)  # slowly re-probe after a bad stretch
        return draft[:best_d]

    def _model_draft_len(self, r: Request, room: int) -> int:
        """Draft length 0..max_draft maximising expected tokens per unit time, counting the draft model's
        own decode steps (cost relative to one target step, measured online)."""
        if not r.d_seeded:
            r.acc_ema, r.d_seeded = self.d_acc, True
        a = r.acc_ema
        t1 = self.step_ms[1]
        c = self.d_ms / t1 if (self.d_ms and t1) else self.d_cost_prior
        best_d, best_v = 0, 1.0
        for d in range(1, min(r.params.max_draft, 3, room) + 1):
            v = sum(a ** i for i in range(d + 1)) / (self._cost(d + 1) + d * c)
            if v > best_v:
                best_d, best_v = d, v
        if best_d == 0:
            r.acc_ema += 0.05 * (max(self.d_acc, 0.8) - a)  # re-probe: costs one draft step now and then
        return best_d

    def _model_draft(self, r: Request) -> list[int]:
        """Greedy draft tokens from the draft engine, or [] when drafting does not pay or the draft is still
        catching up (fed up to ``draft_catchup`` tokens per round between ordinary steps).  The draft cache is
        only advanced when a draft is wanted: while drafting does not pay it costs nothing, and the backlog is
        later fed in a few batched calls instead of one call per generated token."""
        D = self.draft
        h = r.prompt + r.generated  # ends with r.next_tok, which is not in either cache yet
        room = min(self.eng.ctx - r.n_past - 2, D.ctx - len(h) - 1)
        if room <= 0:
            return []
        k = self._model_draft_len(r, room)
        if k == 0:
            return []
        m = min(_lcp(self.d_tokens, h), len(h) - 1)
        tail = h[m:]
        if len(tail) > 4:  # catch up first, so the drafting call (and d_ms) only covers a short tail
            part = tail[:min(len(tail) - 1, self.draft_catchup)]
            D.decode([0] * len(part), part, list(range(m, m + len(part))), [], want_logits=False)
            self.d_tokens = h[:m + len(part)]
            self.totals["draft_tokens_fed"] += len(part)
            return []
        t0 = time.perf_counter()
        _, am = D.decode([0] * len(tail), tail, list(range(m, len(h))), [len(tail) - 1], want_logits=False)
        self.totals["draft_tokens_fed"] += len(tail)
        self.d_tokens = list(h)
        d = [int(am[0])]
        while len(d) < k and d[-1] not in self.stop_ids:
            _, am = D.decode([0], [d[-1]], [len(self.d_tokens)], [0], want_logits=False)
            self.d_tokens.append(d[-1])
            d.append(int(am[0]))
        ms = (time.perf_counter() - t0) * 1e3 / len(d)
        self.d_ms = ms if self.d_ms is None else 0.9 * self.d_ms + 0.1 * ms
        return d

    def _spec_step(self, r: Request):
        sp = r.params
        if self.draft is not None:
            draft = self._model_draft(r)
        else:
            history = r.prompt + r.generated
            draft = find_draft(history, sp.max_draft)
            draft = draft[: max(0, self.eng.ctx - r.n_past - 2)]
            draft = self._choose_draft(r, draft) if draft else []
        toks = [r.next_tok] + draft
        n = len(toks)
        want = sp.needs_logits()
        t0 = time.perf_counter()
        logits, am = self.eng.decode([r.slot] * n, toks, list(range(r.n_past, r.n_past + n)), list(range(n)),
                                     want_logits=want)
        dt = (time.perf_counter() - t0) * 1e3
        if n in self.step_ms:
            old = self.step_ms[n]
            self.step_ms[n] = dt if old is None else 0.9 * old + 0.1 * dt
        self.totals["steps"] += 1
        self.totals["batched_rows"] += 1
        slot = self.slots[r.slot]
        if draft:
            self.totals["spec_calls"] += 1
            self.totals["spec_drafted"] += len(draft)
            r.stats["spec_drafted"] = r.stats.get("spec_drafted", 0) + len(draft)
        # position i's output predicts the token after toks[i]
        slot.tokens.append(r.next_tok)
        r.n_past += 1
        for i in range(n):
            if not draft or i == n - 1:
                lg = logits[i] if logits is not None else None
                self._emit(r, self._sample(r, lg, am[i]))
                return
            d = draft[i]
            if logits is None:
                ok = int(am[i]) == d
                nxt = int(am[i])
            else:
                ids, p = token_distribution(logits[i], sp, self._recent(r) if (
                    sp.repetition_penalty != 1.0 or sp.presence_penalty) else [])
                hit = np.nonzero(ids == d)[0]
                pd = float(p[hit[0]]) if len(hit) else 0.0
                ok = r.np_rng.random() < pd
                if not ok:
                    if len(hit):
                        p = p.copy()
                        p[hit[0]] = 0.0
                        p /= p.sum()
                    nxt = int(ids[r.np_rng.choice(len(ids), p=p)])
            r.acc_ema = 0.85 * r.acc_ema + 0.15 * float(ok)
            if self.draft is not None:
                self.d_acc = 0.97 * self.d_acc + 0.03 * float(ok)
            if not ok:
                self._emit(r, nxt)
                return
            self.totals["spec_accepted"] += 1
            r.stats["spec_accepted"] = r.stats.get("spec_accepted", 0) + 1
            if not self._emit(r, d):
                return
            slot.tokens.append(d)
            r.n_past += 1

    def _loop(self):
        while True:
            with self.cv:
                while not self._stop and not self.waiting and not self.active:
                    self.cv.wait()
                if self._stop:
                    return
                self._admit()
            try:
                self._step()
            except Exception as e:  # surface kernel errors to every waiting client
                self.d_tokens = []
                for r in self.active:
                    if not r.done:
                        r.done = True
                        self.slots[r.slot].busy = False
                        self.slots[r.slot].tokens = []
                        r.events.put({"type": "error", "error": str(e)})
            self.active = [r for r in self.active if not r.done]
