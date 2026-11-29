"""Persistent long-term memory: SQLite + binary hypervector (SimHash) index.

Every memory is encoded as a 1024-bit code: each lexical feature (CJK character
bigrams/trigrams, lower-cased latin words and word bigrams, digits) is mapped
to a pseudo-random +/-1 hypervector, the weighted vectors are bundled (summed)
and the sign is kept.  Similar texts share features, so their codes have small
Hamming distance.  Candidates come from a NEON ``CNT`` popcount scan in the
native kernel (numpy ``bitwise_count`` fallback) plus a BM25 lookup of the hashed
features in an SQLite FTS5 index (which also supplies IDF weights); they are
reranked by IDF-weighted feature cosine, Hamming similarity, importance and
recency.  The codes also drive near-duplicate merging.  Everything is stored in
one SQLite file, so memories, sessions and messages survive restarts.

This is lexical retrieval: it finds memories that share words/characters with
the query, not paraphrases with no overlap.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path

import numpy as np

BITS = 1024
WORDS = BITS // 64

_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]+")
_LATIN = re.compile(r"[a-z0-9_][a-z0-9_\-\.']*")
_STOP = frozenset(
    "a an the of to in on at for and or but is are was were be been being am i you he she it we they me my your "
    "his her its our their this that these those with as by from do does did have has had not no yes so if then "
    "than too very can could would should will just what which who whom how when where why please".split())


def _norm(w: str) -> str:
    """Light English normalisation: drop possessives/contractions and plural -s."""
    w = w.strip(".-'")
    for suf in ("'s", "n't", "'re", "'ve", "'ll", "'d", "'m"):
        if w.endswith(suf):
            w = w[: -len(suf)]
            break
    if len(w) > 3 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    return w


def features(text: str) -> dict[str, float]:
    """Weighted lexical features of ``text``."""
    t = text.lower()
    f: dict[str, float] = {}

    def add(k, w=1.0):
        f[k] = f.get(k, 0.0) + w

    for run in _CJK.findall(t):
        if len(run) == 1:
            add("c1:" + run, 0.5)
        for i in range(len(run) - 1):
            add("c2:" + run[i:i + 2])
        for i in range(len(run) - 2):
            add("c3:" + run[i:i + 3], 0.7)
    words = [_norm(w) for w in _LATIN.findall(t.replace("\u2019", "'"))]
    words = [w for w in words if w]
    content = [w for w in words if w not in _STOP]
    for w in content:
        add("w:" + w, 1.5 if any(ch.isdigit() for ch in w) else 1.0)
    for a, b in zip(content, content[1:]):
        add("b:" + a + " " + b, 0.7)
    return {k: 1.0 + math.log(v) if v > 1 else v for k, v in f.items()}


@lru_cache(maxsize=200_000)
def _feature_bits(feat: str) -> bytes:
    """Pseudo-random hypervector of a feature, cached packed (128 bytes) to keep RAM small."""
    seed = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
    return np.packbits(np.random.default_rng(seed).integers(0, 2, BITS, dtype=np.int8)).tobytes()


def encode(feats: dict[str, float]) -> np.ndarray:
    """Bundle feature hypervectors (+/-1) and binarise -> uint64[WORDS]."""
    if not feats:
        return np.zeros(WORDS, dtype=np.uint64)
    bits = np.unpackbits(np.frombuffer(b"".join(_feature_bits(k) for k in feats), dtype=np.uint8)).reshape(len(feats), BITS)
    w = np.fromiter(feats.values(), dtype=np.float32, count=len(feats))
    acc = w @ (bits.astype(np.float32) * 2.0 - 1.0)
    return np.packbits(acc > 0, bitorder="little").view(np.uint64).copy()


@lru_cache(maxsize=8192)
def cached_features(text: str) -> dict[str, float]:
    return features(text)


def fts_token(feat: str) -> str:
    """Feature -> ASCII token for the SQLite FTS5 index (48-bit hash)."""
    return "f" + hashlib.blake2b(feat.encode(), digest_size=6).hexdigest()


def fts_tokens(feats) -> str:
    return " ".join(sorted({fts_token(k) for k in feats}))


def overlap(q: dict[str, float], d: dict[str, float]) -> float:
    """Cosine similarity of the sparse feature vectors."""
    if not q or not d:
        return 0.0
    dot = sum(w * d[k] for k, w in q.items() if k in d)
    nq = math.sqrt(sum(w * w for w in q.values()))
    nd = math.sqrt(sum(w * w for w in d.values()))
    return dot / (nq * nd)


SCHEMA = """
CREATE TABLE IF NOT EXISTS memories(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  kind TEXT NOT NULL,
  text TEXT NOT NULL,
  session TEXT,
  importance REAL NOT NULL DEFAULT 0.5,
  created REAL NOT NULL,
  last_access REAL NOT NULL,
  hits INTEGER NOT NULL DEFAULT 0,
  code BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions(
  id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  system TEXT,
  created REAL NOT NULL,
  updated REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  role TEXT NOT NULL,
  content TEXT NOT NULL,
  model_content TEXT,
  stats TEXT,
  created REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_session ON messages(session, id);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""
FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(tokens, tokenize='ascii');
CREATE VIRTUAL TABLE IF NOT EXISTS memory_vocab USING fts5vocab(memory_fts, row);
"""


class Store:
    """SQLite-backed sessions, messages, settings and long-term memories."""

    def __init__(self, path: str | Path, hamming_lib=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)
        try:
            self.db.executescript(FTS_SCHEMA)
            self.fts = True
        except sqlite3.OperationalError:  # SQLite built without FTS5: Hamming candidates only
            self.fts = False
        self.lock = threading.RLock()
        self.lib = hamming_lib
        self._load_index()

    # ------------------------------------------------------------ index
    def _load_index(self):
        rows = self.db.execute("SELECT id, code FROM memories ORDER BY id").fetchall()
        self.n = len(rows)
        cap = max(64, self.n)
        self._ids = np.zeros(cap, dtype=np.int64)
        self._codes = np.zeros((cap, WORDS), dtype=np.uint64)
        if rows:
            self._ids[:self.n] = [r["id"] for r in rows]
            self._codes[:self.n] = np.frombuffer(b"".join(r["code"] for r in rows), dtype=np.uint64).reshape(-1, WORDS)
        if self.fts and self.db.execute("SELECT COUNT(*) FROM memory_fts").fetchone()[0] != self.n:
            self.db.execute("BEGIN")
            self.db.execute("DELETE FROM memory_fts")
            self.db.executemany("INSERT INTO memory_fts(rowid, tokens) VALUES(?, ?)",
                                ((r["id"], fts_tokens(features(r["text"])))
                                 for r in self.db.execute("SELECT id, text FROM memories")))
            self.db.execute("COMMIT")

    @property
    def ids(self) -> np.ndarray:
        return self._ids[:self.n]

    @property
    def codes(self) -> np.ndarray:
        return self._codes[:self.n]

    def _row(self, mid: int) -> int | None:
        i = int(np.searchsorted(self.ids, mid))  # ids are strictly increasing
        return i if i < self.n and self._ids[i] == mid else None

    def _append(self, mid: int, code: np.ndarray):
        if self.n == len(self._ids):  # amortised O(1) growth
            cap = 2 * len(self._ids)
            ids, codes = np.zeros(cap, dtype=np.int64), np.zeros((cap, WORDS), dtype=np.uint64)
            ids[:self.n], codes[:self.n] = self.ids, self.codes
            self._ids, self._codes = ids, codes
        self._ids[self.n] = mid
        self._codes[self.n] = code
        self.n += 1

    def _hamming_topk(self, q: np.ndarray, k: int):
        if self.n == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int32)
        if self.lib is not None:
            from .engine import hamming_topk
            idx, dist = hamming_topk(self.lib, self.codes, q, k)
            return idx.astype(np.int64), dist
        d = np.bitwise_count(self.codes ^ q).sum(1)
        k = min(k, len(d))
        idx = np.argpartition(d, k - 1)[:k]
        idx = idx[np.argsort(d[idx], kind="stable")]
        return idx, d[idx].astype(np.int32)

    def _idf(self, feats) -> dict[str, float]:
        """BM25 inverse document frequency of each query feature (1.0 everywhere without FTS5)."""
        if not self.fts or not feats:
            return {k: 1.0 for k in feats}
        tok = {k: fts_token(k) for k in feats}
        terms = list(set(tok.values()))
        df = dict(self.db.execute(f"SELECT term, doc FROM memory_vocab WHERE term IN ({','.join('?' * len(terms))})",
                                  terms).fetchall())
        n = max(self.n, 1)
        return {k: math.log(1.0 + (n - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5)) for k, t in tok.items()}

    # ------------------------------------------------------------ memories
    def add_memory(self, text: str, kind: str = "note", session: str | None = None, importance: float = 0.5,
                   dedupe: float = 0.92) -> int:
        text = text.strip()
        if not text:
            raise ValueError("empty memory")
        f = features(text)
        code = encode(f)
        now = time.time()
        with self.lock:
            if dedupe and self.n:
                idx, _ = self._hamming_topk(code, 4)
                mids = [int(self.ids[i]) for i in idx]
                texts = dict(self.db.execute(
                    f"SELECT id, text FROM memories WHERE id IN ({','.join('?' * len(mids))})", mids).fetchall())
                for i, mid in zip(idx, mids):
                    if mid in texts and overlap(f, cached_features(texts[mid])) >= dedupe:
                        self.db.execute(
                            "UPDATE memories SET text=?, importance=MAX(importance, ?), last_access=?, kind=?, code=? "
                            "WHERE id=?", (text, importance, now, kind, code.tobytes(), mid))
                        if self.fts:
                            self.db.execute("UPDATE memory_fts SET tokens=? WHERE rowid=?", (fts_tokens(f), mid))
                        self._codes[i] = code
                        return mid
            cur = self.db.execute(
                "INSERT INTO memories(kind, text, session, importance, created, last_access, code) "
                "VALUES(?,?,?,?,?,?,?)", (kind, text, session, importance, now, now, code.tobytes()))
            mid = int(cur.lastrowid)
            if self.fts:
                self.db.execute("INSERT INTO memory_fts(rowid, tokens) VALUES(?, ?)", (mid, fts_tokens(f)))
            self._append(mid, code)
            return mid

    def search(self, query: str, k: int = 5, candidates: int = 64, min_score: float = 0.12,
               exclude_session: str | None = None, touch: bool = True) -> list[dict]:
        """Top-k memories for ``query``.

        Candidates are the union of the Hamming nearest codes and the best BM25
        matches of the hashed features (FTS5); they are reranked by an
        IDF-weighted feature cosine, the Hamming similarity, importance and recency.
        """
        qf = features(query)
        if not qf or self.n == 0:
            return []
        q = encode(qf)
        now = time.time()
        with self.lock:
            idx, dist = self._hamming_topk(q, candidates)
            cand = {int(self.ids[i]): int(d) for i, d in zip(idx, dist)}
            if self.fts:
                match = " OR ".join(sorted({fts_token(f) for f in qf}))
                for (mid,) in self.db.execute("SELECT rowid FROM memory_fts WHERE memory_fts MATCH ? ORDER BY rank "
                                              "LIMIT ?", (match, candidates)):
                    if mid not in cand and (i := self._row(mid)) is not None:
                        cand[mid] = int(np.bitwise_count(self._codes[i] ^ q).sum())
            if not cand:
                return []
            idf = self._idf(qf)
            qw = {f: w * idf[f] for f, w in qf.items()}
            rows = {r["id"]: r for r in self.db.execute(
                f"SELECT * FROM memories WHERE id IN ({','.join('?' * len(cand))})", list(cand))}
            out = []
            for mid, dh in cand.items():
                r = rows.get(mid)
                if r is None or (exclude_session and r["session"] == exclude_session):
                    continue
                lex = overlap(qw, cached_features(r["text"]))
                ham = max(0.0, 1.0 - 2.0 * float(dh) / BITS)
                age_days = (now - r["created"]) / 86400.0
                score = 0.7 * lex + 0.2 * ham + 0.08 * r["importance"] + 0.02 * math.exp(-age_days / 30.0)
                if lex <= 0.0 or score < min_score:
                    continue
                out.append({"id": mid, "kind": r["kind"], "text": r["text"], "score": round(score, 4),
                            "lexical": round(lex, 4), "hamming": int(dh), "importance": r["importance"],
                            "created": r["created"], "session": r["session"]})
            out.sort(key=lambda m: -m["score"])
            out = out[:k]
            if touch and out:
                self.db.executemany("UPDATE memories SET hits=hits+1, last_access=? WHERE id=?",
                                    [(now, m["id"]) for m in out])
            return out

    def list_memories(self, limit: int = 200, offset: int = 0, kind: str | None = None) -> list[dict]:
        q = "SELECT id, kind, text, session, importance, created, last_access, hits FROM memories"
        args: list = []
        if kind:
            q += " WHERE kind=?"
            args.append(kind)
        q += " ORDER BY id DESC LIMIT ? OFFSET ?"
        args += [limit, offset]
        return [dict(r) for r in self.db.execute(q, args)]

    def count_memories(self) -> int:
        return int(self.db.execute("SELECT COUNT(*) FROM memories").fetchone()[0])

    def delete_memory(self, mid: int) -> bool:
        with self.lock:
            n = self.db.execute("DELETE FROM memories WHERE id=?", (mid,)).rowcount
            if n:
                if self.fts:
                    self.db.execute("DELETE FROM memory_fts WHERE rowid=?", (mid,))
                i = self._row(mid)
                if i is not None:
                    self._ids[i:self.n - 1] = self._ids[i + 1:self.n]
                    self._codes[i:self.n - 1] = self._codes[i + 1:self.n]
                    self.n -= 1
            return bool(n)

    # ------------------------------------------------------------ sessions
    def create_session(self, title: str = "新对话", system: str | None = None) -> dict:
        sid = uuid.uuid4().hex[:12]
        now = time.time()
        self.db.execute("INSERT INTO sessions(id, title, system, created, updated) VALUES(?,?,?,?,?)",
                        (sid, title, system, now, now))
        return self.get_session(sid)

    def get_session(self, sid: str) -> dict | None:
        r = self.db.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
        return dict(r) if r else None

    def list_sessions(self) -> list[dict]:
        return [dict(r) for r in self.db.execute(
            "SELECT s.*, (SELECT COUNT(*) FROM messages m WHERE m.session=s.id) AS n_messages "
            "FROM sessions s ORDER BY updated DESC")]

    def update_session(self, sid: str, **kw) -> dict | None:
        allowed = {k: v for k, v in kw.items() if k in ("title", "system")}
        if allowed:
            sets = ", ".join(f"{k}=?" for k in allowed)
            self.db.execute(f"UPDATE sessions SET {sets}, updated=? WHERE id=?", (*allowed.values(), time.time(), sid))
        return self.get_session(sid)

    def delete_session(self, sid: str) -> bool:
        return bool(self.db.execute("DELETE FROM sessions WHERE id=?", (sid,)).rowcount)

    def add_message(self, sid: str, role: str, content: str, model_content: str | None = None,
                    stats: dict | None = None) -> int:
        now = time.time()
        cur = self.db.execute(
            "INSERT INTO messages(session, role, content, model_content, stats, created) VALUES(?,?,?,?,?,?)",
            (sid, role, content, model_content, json.dumps(stats, ensure_ascii=False) if stats else None, now))
        self.db.execute("UPDATE sessions SET updated=? WHERE id=?", (now, sid))
        return int(cur.lastrowid)

    def messages(self, sid: str) -> list[dict]:
        out = []
        for r in self.db.execute("SELECT * FROM messages WHERE session=? ORDER BY id", (sid,)):
            d = dict(r)
            d["stats"] = json.loads(d["stats"]) if d["stats"] else None
            out.append(d)
        return out

    # ------------------------------------------------------------ settings
    def get_setting(self, key: str, default=None):
        r = self.db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return json.loads(r["value"]) if r else default

    def set_setting(self, key: str, value):
        self.db.execute("INSERT INTO settings(key, value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (key, json.dumps(value, ensure_ascii=False)))

    def close(self):
        self.db.close()
