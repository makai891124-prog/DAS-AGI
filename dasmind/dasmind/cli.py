"""Command line entry point: ``dasmind serve|chat|download|models|bench|verify``."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

from . import __version__, models

ROOT = Path(__file__).resolve().parent.parent


def _service(a):
    from .chat import ChatService
    return ChatService(a.model, n_slots=a.slots, ctx=a.ctx, threads=a.threads, progress=models.cli_progress,
                       prune=a.prune, draft_model=a.draft)


def cmd_serve(a):
    from .server import serve
    svc = _service(a)
    httpd = serve(svc, a.host, a.port, quiet=not a.verbose)
    url = f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '::') else a.host}:{httpd.server_address[1]}/"
    print(f"DASMind {svc.model_name}: {svc.engine.n_layer} layers, {svc.engine.weight_bytes / 1e6:.0f} MB ternary weights, "
          f"{svc.engine.n_threads} threads, {svc.engine.n_seq}x{svc.engine.ctx} KV")
    if svc.prune_info:
        print(f"pruning plan {svc.prune}: skip attn {svc.prune_info['skip_attn']} ffn {svc.prune_info['skip_ffn']}, "
              f"ffn {svc.prune_info['ffn_mode']}:{svc.prune_info['ffn_drop']}")
    if svc.draft:
        print(f"speculative drafts from {svc.draft_model} (outputs are still sampled from {svc.model_name})")
    print(f"data: {svc.store.path}")
    print(f"open {url}  (Ctrl+C to quit)")
    print(models.ATTRIBUTION)
    if a.open:
        threading.Timer(0.6, webbrowser.open, args=(url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        svc.close()


def cmd_chat(a):
    svc = _service(a)
    sid = a.session or svc.store.create_session("终端对话")["id"]
    print(f"session {sid}. Commands: /new  /mem <query>  /sum  /quit")
    try:
        while True:
            try:
                text = input("\n你> ").strip()
            except EOFError:
                break
            if not text:
                continue
            if text in ("/quit", "/exit"):
                break
            if text == "/new":
                sid = svc.store.create_session("终端对话")["id"]
                print(f"new session {sid}")
                continue
            if text.startswith("/mem"):
                for m in svc.store.search(text[4:].strip() or "我", k=10, touch=False, min_score=0.0):
                    print(f"  #{m['id']} [{m['kind']}] {m['score']:.3f} {m['text'][:100]}")
                continue
            if text == "/sum":
                for m in svc.summarize_session(sid):
                    print("  +", m["text"])
                continue
            sys.stdout.write("AI> ")
            for ev in svc.chat(sid, text):
                if ev["type"] == "token":
                    sys.stdout.write(ev["text"])
                    sys.stdout.flush()
                elif ev["type"] == "memories" and ev["items"]:
                    sys.stdout.write(f"[记忆 {len(ev['items'])} 条] ")
                elif ev["type"] == "done":
                    st = ev["stats"]
                    print(f"\n   ({st['gen_tokens']} tok, {st.get('decode_tok_s') or 0:.1f} tok/s, "
                          f"ttft {st.get('ttft_ms') or 0:.0f} ms, KV reuse {st['reused_tokens']}/{st['prompt_tokens']})")
                elif ev["type"] == "error":
                    print("\n[error]", ev["error"])
    except KeyboardInterrupt:
        pass
    finally:
        svc.close()


def cmd_download(a):
    for rf in models.TOKENIZER_FILES:
        models.download(rf, models.cli_progress)
    for name in a.names or [models.DEFAULT_MODEL]:
        if name not in models.MODELS:
            sys.exit(f"unknown model {name!r}; choose from {', '.join(models.MODELS)}")
        rf = models.MODELS[name]
        print(f"{name}: {rf.repo}@{rf.revision[:10]} ({rf.size / 1e6:.0f} MB)")
        print("  ->", models.download(rf, models.cli_progress))


def cmd_models(a):
    for m in models.list_models():
        print(f"{'*' if m['installed'] else ' '} {m['name']:12s} {m['size'] / 1e6:8.0f} MB  {m['repo']}@{m['revision'][:10]}")
    print(f"home: {models.home()}")


def cmd_stop(a):
    import json
    import urllib.request
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/api/shutdown", data=b"{}", method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # loopback: never via a proxy
        print(json.load(opener.open(req, timeout=5)))
    except OSError as e:
        sys.exit(f"no DASMind server on port {a.port} ({e})")


def _script(rel, extra):
    if not (ROOT / rel).exists():
        sys.exit(f"{rel} is only available in a source checkout (pip install -e .)")
    gguf, _ = models.ensure(os.environ.get("DASMIND_MODEL", models.DEFAULT_MODEL))
    return subprocess.call([sys.executable, str(ROOT / rel), str(gguf), *extra])


def cmd_bench(a):
    sys.exit(_script("bench/bench_engine.py", a.rest))


def cmd_verify(a):
    sys.exit(_script("tools/verify_kernel.py", a.rest))


def cmd_prune(a):
    script = ROOT / "bench" / "prune_eval.py"
    if not script.exists():
        sys.exit("bench/prune_eval.py is only available in a source checkout (pip install -e .)")
    sys.exit(subprocess.call([sys.executable, str(script), *a.rest]))


def main(argv=None):
    p = argparse.ArgumentParser(prog="dasmind", description="DASMind: local ternary LLM with long-term memory")
    p.add_argument("--version", action="version", version=f"dasmind {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_engine(sp):
        sp.add_argument("--model", default=os.environ.get("DASMIND_MODEL", models.DEFAULT_MODEL),
                        help="bonsai-1.7b | bonsai-4b | bonsai-8b | path to PQ2_0 .gguf")
        sp.add_argument("--threads", type=int, default=0, help="0 = auto (all P-cores + up to 4 E-cores, leaving 2 E-cores free; 8 on M4)")
        sp.add_argument("--slots", type=int, default=4, help="parallel KV slots (concurrent chats)")
        sp.add_argument("--ctx", type=int, default=4096, help="context length per slot")
        sp.add_argument("--prune", default=os.environ.get("DASMIND_PRUNE"),
                        help="pruning plan, e.g. depth:attn:4 or ffn:up:0.5 (see reports/dasmind_prune_20261129)")
        sp.add_argument("--draft", default=os.environ.get("DASMIND_DRAFT"),
                        help="smaller model that drafts tokens for lossless speculative decoding, e.g. bonsai-1.7b")

    s = sub.add_parser("serve", help="start the local web app")
    add_engine(s)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--open", action="store_true", help="open the browser")
    s.add_argument("--verbose", action="store_true")
    s.set_defaults(fn=cmd_serve)
    c = sub.add_parser("chat", help="terminal chat")
    add_engine(c)
    c.add_argument("--session")
    c.set_defaults(fn=cmd_chat, slots=1)
    d = sub.add_parser("download", help="download model files (SHA-256 verified)")
    d.add_argument("names", nargs="*", metavar="MODEL", help=", ".join(models.MODELS))
    d.set_defaults(fn=cmd_download)
    sub.add_parser("models", help="list models").set_defaults(fn=cmd_models)
    st = sub.add_parser("stop", help="stop a running server")
    st.add_argument("--port", type=int, default=8765)
    st.set_defaults(fn=cmd_stop)
    for name, fn in (("bench", cmd_bench), ("verify", cmd_verify), ("prune", cmd_prune)):
        b = sub.add_parser(name, help=f"run {name} script (extra args are passed through)")
        b.add_argument("rest", nargs=argparse.REMAINDER)
        b.set_defaults(fn=fn)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
