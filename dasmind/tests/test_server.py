import http.client
import json
import threading

import pytest

from dasmind.memory import Store
from dasmind.server import serve


class FakeService:
    """Stands in for ChatService so the HTTP layer can be tested without a model."""

    def __init__(self, path):
        self.store = Store(path)
        self.stopped = []

    def status(self):
        return {"model": "fake", "models": [], "attribution": ""}

    def settings(self):
        return {"temperature": 0.5}

    def update_settings(self, b):
        return {**self.settings(), **b}

    def stop(self, sid):
        self.stopped.append(sid)
        return True

    def chat(self, sid, text, overrides=None):
        for w in ("你好", "，", text):
            yield {"type": "token", "text": w}
        self.store.add_message(sid, "user", text)
        yield {"type": "done", "stats": {"gen_tokens": 3}, "saved_memories": []}


@pytest.fixture()
def server(tmp_path):
    svc = FakeService(tmp_path / "t.db")
    httpd = serve(svc, "127.0.0.1", 0)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    yield svc, httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def req(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    h = {"Content-Type": "application/json"} if body is not None else {}
    h.update(headers or {})
    c.request(method, path, body=None if body is None else json.dumps(body), headers=h)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, r.getheader("Content-Type", ""), data


def test_rejects_cross_site_and_dns_rebinding(server):
    _, port = server
    assert req(port, "GET", "/api/status", headers={"Host": "evil.example:80"})[0] == 403
    assert req(port, "POST", "/api/sessions", {"title": "x"}, {"Origin": "http://evil.example"})[0] == 403
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("POST", "/api/sessions", body="title=x", headers={"Content-Type": "application/x-www-form-urlencoded"})
    assert c.getresponse().status == 403
    c.close()
    st, _, body = req(port, "GET", "/")
    assert st == 200 and b"DASMind" in body


def test_sessions_memories_and_streaming_chat(server):
    svc, port = server
    st, _, body = req(port, "POST", "/api/sessions", {"title": "测试"}, {"Origin": f"http://127.0.0.1:{port}"})
    sid = json.loads(body)["id"]
    assert st == 200 and json.loads(req(port, "GET", "/api/sessions")[2])[0]["title"] == "测试"

    st, ctype, body = req(port, "POST", "/api/chat", {"session": sid, "message": "世界"})
    events = [json.loads(line[6:]) for line in body.decode().split("\n") if line.startswith("data: ")]
    assert st == 200 and ctype.startswith("text/event-stream")
    assert "".join(e["text"] for e in events if e["type"] == "token") == "你好，世界" and events[-1]["type"] == "done"
    assert json.loads(req(port, "GET", f"/api/sessions/{sid}")[2])["messages"][0]["content"] == "世界"

    mid = json.loads(req(port, "POST", "/api/memories", {"text": "我的生日是五月一日", "kind": "fact"})[2])["id"]
    hits = json.loads(req(port, "GET", "/api/memories?q=%E7%94%9F%E6%97%A5")[2])["items"]
    assert hits and hits[0]["id"] == mid
    assert json.loads(req(port, "DELETE", f"/api/memories/{mid}", {})[2])["deleted"]
    assert json.loads(req(port, "DELETE", f"/api/sessions/{sid}", {})[2])["deleted"]
    assert req(port, "GET", "/api/nope")[0] == 404
