"""Local web server for DASMind (stdlib only).

Binds to 127.0.0.1 by default.  Requests whose Host header is not a loopback
name are rejected (DNS-rebinding protection), state-changing requests must be
``application/json`` with a same-origin ``Origin`` (blocks cross-site form
posts), and chat replies are streamed as server-sent events.
"""
from __future__ import annotations

import json
import re
import threading
import time
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import models
from .chat import ChatService

STATIC = Path(__file__).with_name("static")
LOOPBACK = {"127.0.0.1", "localhost", "[::1]", "::1"}
MAX_BODY = 1 << 20


class Downloads:
    """Background model downloads with progress for the UI."""

    def __init__(self):
        self.state: dict[str, dict] = {}
        self.lock = threading.Lock()

    def start(self, name: str) -> dict:
        if name not in models.MODELS:
            raise KeyError(name)
        with self.lock:
            cur = self.state.get(name)
            if cur and cur["status"] == "running":
                return cur
            st = self.state[name] = {"status": "running", "done": 0, "total": models.MODELS[name].size,
                                     "rate_mb_s": 0.0, "error": None}

        def progress(done, total, secs):
            st.update(done=done, total=total, rate_mb_s=round(done / max(secs, 1e-6) / 1e6, 1))

        def run():
            try:
                models.ensure(name, progress)
                st["status"] = "done"
                st["done"] = st["total"]
            except Exception as e:
                st.update(status="error", error=str(e))

        threading.Thread(target=run, daemon=True, name=f"download-{name}").start()
        return st


class Handler(BaseHTTPRequestHandler):
    server_version = "DASMind/0.1"
    protocol_version = "HTTP/1.1"
    svc: ChatService = None  # set by serve()
    downloads: Downloads = None
    quiet = True

    # ------------------------------------------------------------ helpers
    def log_message(self, fmt, *args):
        if not self.quiet:
            super().log_message(fmt, *args)

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        name = host.rsplit(":", 1)[0] if not host.startswith("[") else host.split("]")[0] + "]"
        return name in LOOPBACK or (self.server.allow_remote if hasattr(self.server, "allow_remote") else False)

    def _origin_ok(self) -> bool:
        origin = self.headers.get("Origin")
        if not origin:
            return True
        o = urlparse(origin)
        return o.netloc.lower() == (self.headers.get("Host") or "").lower()

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _error(self, code: int, msg: str):
        self._json({"error": msg}, code)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            raise ValueError("request too large")
        raw = self.rfile.read(n) if n else b"{}"
        data = json.loads(raw or b"{}")
        if not isinstance(data, dict):
            raise ValueError("JSON object expected")
        return data

    def _guard(self, write: bool) -> bool:
        if not self._host_ok():
            self._error(403, "forbidden host")
            return False
        if write:
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json" or not self._origin_ok():
                self._error(403, "JSON same-origin requests only")
                return False
        return True

    # ------------------------------------------------------------ routing
    def do_GET(self):
        if not self._guard(False):
            return
        try:
            self._get()
        except Exception as e:
            traceback.print_exc()
            self._error(500, str(e))

    def do_POST(self):
        if not self._guard(True):
            return
        try:
            self._post(self._body())
        except (ValueError, KeyError) as e:
            self._error(400, str(e))
        except Exception as e:
            traceback.print_exc()
            self._error(500, str(e))

    def do_DELETE(self):
        if not self._guard(True):
            return
        try:
            self._delete()
        except Exception as e:
            self._error(500, str(e))

    def _get(self):
        u = urlparse(self.path)
        p, q = u.path, parse_qs(u.query)
        svc = self.svc
        if p in ("/", "/index.html"):
            body = (STATIC / "index.html").read_bytes()
            return self._send(200, body, "text/html; charset=utf-8", {
                "Content-Security-Policy": "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                                           "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                                           "connect-src 'self'; frame-ancestors 'none'"})
        if p == "/api/status":
            st = svc.status()
            st["downloads"] = self.downloads.state
            return self._json(st)
        if p == "/api/settings":
            return self._json(svc.settings())
        if p == "/api/sessions":
            return self._json(svc.store.list_sessions())
        m = re.fullmatch(r"/api/sessions/([0-9a-f]{1,32})", p)
        if m:
            sess = svc.store.get_session(m[1])
            if not sess:
                return self._error(404, "no such session")
            return self._json({"session": sess, "messages": svc.store.messages(m[1])})
        if p == "/api/memories":
            query = (q.get("q") or [""])[0].strip()
            limit = min(int((q.get("limit") or ["200"])[0]), 1000)
            if query:
                t0 = time.perf_counter()
                items = svc.store.search(query, k=min(limit, 50), touch=False, min_score=0.0)
                return self._json({"items": items, "total": svc.store.count_memories(),
                                   "search_ms": round((time.perf_counter() - t0) * 1e3, 3)})
            kind = (q.get("kind") or [None])[0]
            return self._json({"items": svc.store.list_memories(limit, kind=kind), "total": svc.store.count_memories()})
        if p == "/favicon.ico":
            return self._send(204, b"", "image/x-icon")
        self._error(404, "not found")

    def _post(self, b: dict):
        svc = self.svc
        p = urlparse(self.path).path
        if p == "/api/chat":
            return self._chat(b)
        if p == "/api/chat/stop":
            return self._json({"stopped": svc.stop(str(b.get("session", "")))})
        if p == "/api/sessions":
            return self._json(svc.store.create_session(str(b.get("title") or "新对话")[:100], b.get("system") or None))
        m = re.fullmatch(r"/api/sessions/([0-9a-f]{1,32})", p)
        if m:
            kw = {k: (str(v)[:4000] if v else None) for k, v in b.items() if k in ("title", "system")}
            return self._json(svc.store.update_session(m[1], **kw))
        m = re.fullmatch(r"/api/sessions/([0-9a-f]{1,32})/summarize", p)
        if m:
            return self._json({"items": svc.summarize_session(m[1])})
        if p == "/api/memories":
            text = str(b.get("text", "")).strip()[:4000]
            if not text:
                raise ValueError("empty memory")
            imp = min(max(float(b.get("importance", 0.8)), 0.0), 1.0)
            kind = b.get("kind") if b.get("kind") in ("fact", "note", "summary", "episode") else "note"
            return self._json({"id": svc.store.add_memory(text, kind=kind, importance=imp)})
        if p == "/api/settings":
            return self._json(svc.update_settings(b))
        if p == "/api/model":
            name = str(b.get("name", ""))
            if name not in models.MODELS:
                raise ValueError("unknown model")
            if not models.is_installed(models.MODELS[name]):
                return self._json({"download": self.downloads.start(name)}, 202)
            svc.load_model(name)
            return self._json(svc.status())
        if p == "/api/models/download":
            return self._json(self.downloads.start(str(b.get("name", ""))))
        if p == "/api/shutdown":
            self._json({"ok": True})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return None
        self._error(404, "not found")

    def _delete(self):
        svc = self.svc
        p = urlparse(self.path).path
        m = re.fullmatch(r"/api/sessions/([0-9a-f]{1,32})", p)
        if m:
            return self._json({"deleted": svc.store.delete_session(m[1])})
        m = re.fullmatch(r"/api/memories/(\d+)", p)
        if m:
            return self._json({"deleted": svc.store.delete_memory(int(m[1]))})
        self._error(404, "not found")

    def _chat(self, b: dict):
        sid = str(b.get("session", ""))
        text = str(b.get("message", ""))[:32000]
        overrides = b.get("settings") if isinstance(b.get("settings"), dict) else None
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        gen = self.svc.chat(sid, text, overrides)
        try:
            for ev in gen:
                data = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode()
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
            self.svc.stop(sid)
            for _ in gen:  # drain so the turn is still persisted
                pass


def serve(svc: ChatService, host: str = "127.0.0.1", port: int = 8765, quiet: bool = True):
    handler = type("BoundHandler", (Handler,), {"svc": svc, "downloads": Downloads(), "quiet": quiet})
    httpd = ThreadingHTTPServer((host, port), handler)
    httpd.daemon_threads = True
    httpd.allow_remote = host not in ("127.0.0.1", "localhost", "::1")
    return httpd
