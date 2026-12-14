import asyncio
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from waybe_neuralcache import NeuralCache
from waybe_neuralcache.cli import main
from waybe_neuralcache.providers import local

r = dict(model="m", prompt="pay 10")
s = dict(r, prompt="send 10")
t = dict(r, prompt="send 11")


@pytest.mark.parametrize(
    "field",
    "version system messages context temperature top_p seed max_tokens response_format tools extra".split(),
)
def test_key(field):
    c = NeuralCache()
    assert c.key(r) == c.key(dict(reversed(list(r.items()))))
    assert c.key(r) != c.key(dict(r, **{field: 1}))
    with pytest.raises(TypeError):
        c.key(dict(r, x={1: "x"}))


def test_semantic():
    c = NeuralCache(embed=lambda x: [1, 0], embedding_id="test")
    c.set(r, "ok")
    assert c.get(s) == "ok"
    for q in [
        t,
        dict(r, prompt="do not pay 10"),
        dict(r, system="x"),
        dict(r, context="x"),
    ]:
        assert c.get(q) is None
    assert not c.set(dict(r, tools=[1]), "ok")
    assert not c.set(dict(r, nested={"password": "x"}), "ok")
    assert not c.set(r, {"tool_calls": [1]})


@pytest.mark.parametrize("policy", ["lru", "lfu"])
def test_policy(policy):
    c = NeuralCache(max_entries=2, policy=policy)
    c.set(r, 1)
    c.get(r)
    c.get(r)
    c.set(s, 2)
    time.sleep(0.002)
    c.get(s)
    c.set(t, 3)
    assert c.get(r if policy == "lru" else s) is None
    assert c.stats()["evictions"] == 1
    assert not NeuralCache(max_bytes=10).set(r, 1)


def test_ttl():
    c = NeuralCache(ttl=0.01)
    c.set(r, 0)
    time.sleep(0.025)
    assert c.get(r) is None


def test_sync():
    c = NeuralCache(unit_cost=0.1)
    calls = []

    def fn(q):
        calls.append(1)
        time.sleep(0.04)
        return 0

    with ThreadPoolExecutor(6) as pool:
        assert list(pool.map(lambda _: c.get_or_compute(r, fn), range(6))) == [0] * 6
    assert calls == [1] and c.stats()["estimated_savings"] == 0.5
    with pytest.raises(ZeroDivisionError):
        c.get_or_compute(s, lambda q: 1 / 0)
    assert c.get(s) is None
    assert c.delete(r)


def test_async():
    async def check():
        c = NeuralCache()

        async def fn(q):
            await asyncio.sleep(0.03)
            return 1

        a, b = [asyncio.create_task(c.aget_or_compute(r, fn)) for _ in range(2)]
        await asyncio.sleep(0.005)
        a.cancel()
        with pytest.raises(asyncio.CancelledError):
            await a
        assert await b == 1
        assert c.stats()["deduplicated"] == 1

        async def fail(q):
            raise RuntimeError()

        with pytest.raises(RuntimeError):
            await c.aget_or_compute(s, fail)
        assert c.get(s) is None

    asyncio.run(check())


def test_integration(tmp_path, monkeypatch):
    path = str(tmp_path / "x.db")

    def make(**kw):
        return NeuralCache("sqlite", path=path, **kw)

    c = make()
    c.set(r, "yes")
    c.close()
    for other in [make(user="u"), make(namespace="n")]:
        assert other.get(r) is None
        other.close()
    c = make()
    assert c.get(r) == "yes"
    assert c.clear("m") == 1
    c.close()
    for cmd in ("stats", "inspect", "clear"):
        monkeypatch.setattr(sys, "argv", ["nc", cmd, "--path", path, "--yes"])
        main()
    monkeypatch.setattr(sys, "argv", ["nc", "clear"])
    with pytest.raises(SystemExit):
        main()


@pytest.mark.parametrize("provider", ["openai", "llama.cpp", "ollama"])
def test_loopback(provider):
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == (
                "/api/chat" if provider == "ollama" else "/v1/chat/completions"
            )
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.handle_request, daemon=True)
        thread.start()
        assert local(r, provider, server.server_port)["ok"]
        thread.join()
