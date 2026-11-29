"""The process's one async LLM client serves several event loops at once.

The harness runs each sample's agentic search in an ``asyncio.run`` of its
own, and with queries in flight several such loops send through the shared
gated client together. Its single httpx pool kept loop-bound locks, and a
Self-RAG-style run stalled with nothing on the wire. Each loop now has a pool
of its own.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


class _Slow(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers.get("content-length") or 0))
        time.sleep(0.02)
        body = json.dumps({"ok": True}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Slow)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_many_loops_share_the_async_client_without_stalling(server, monkeypatch):
    from lasagna.core import llm_transport

    monkeypatch.setenv("RAG_EVAL_LLM_MAX_INFLIGHT", "4")
    _, client = llm_transport.http_clients(10.0)
    transport = client._transport
    pools = set()
    done = []

    def one_loop(n):
        async def go():
            async def call(i):
                r = await client.post(server, json={"model": "m", "i": i})
                return r.json()["ok"]

            results = await asyncio.gather(*(call(i) for i in range(5)))
            pools.add(id(transport._inner()))
            return results

        done.append(asyncio.run(go()))

    threads = [threading.Thread(target=one_loop, args=(n,)) for n in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in threads), "a loop stalled"
    assert len(done) == 6 and all(all(r) for r in done)
    assert len(pools) == 6  # a pool per loop
