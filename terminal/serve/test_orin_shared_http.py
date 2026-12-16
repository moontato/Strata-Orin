"""Loopback coverage for the opt-in Orin HTTP handler."""
import http.client
import json
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

from server_parts.orin_shared_http import create_handler
from server_parts.orin_shared_lifecycle import Lifecycle
from server_parts.orin_shared_wire import Event, Refused


class FakeWire:
    def __init__(self):
        self.live = set()
        self.next = 0
        self.active = 0
        self.overlap = False
        self.lock = threading.Lock()
        self.max_active = 0
        self.seen = []
        self.tokens = [11, 12]

    def new(self, timeout):
        self.next += 1
        self.live.add(self.next)
        return self.next

    def drop(self, lease, timeout):
        self.live.remove(lease)

    def run(self, lease, prompt, max_new, timeout):
        if lease not in self.live:
            raise Refused("stale")
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.overlap |= self.active > 1
        self.seen.append(tuple(prompt))
        return FakeRun(self, lease, min(max_new, len(self.tokens)))

    def quit(self, timeout):
        pass

    def close(self):
        pass


class FakeRun:
    def __init__(self, wire, lease, count):
        self.wire, self.lease, self.count = wire, lease, count
        self.i = 0
        self.initial = True

    def event(self, timeout):
        return Event("poll")

    def respond(self, action, timeout):
        if action == "cancel":
            self.wire.live.discard(self.lease)
            with self.wire.lock:
                self.wire.active -= 1
            return Event("cancelled")
        if action == "finish":
            with self.wire.lock:
                self.wire.active -= 1
            return Event("done", generated=self.i)
        if self.i >= self.count:
            with self.wire.lock:
                self.wire.active -= 1
            return Event("done", generated=self.i)
        token = self.wire.tokens[self.i]
        self.i += 1
        return Event("token", token=token)


@pytest.fixture
def serving():
    wire = FakeWire()
    lifecycle = Lifecycle(wire, io_timeout=.5)
    handler = create_handler(lifecycle, model="test-model", render_prompt=lambda m: [1, 2],
                             token_bytes=lambda t: {11: b"hello", 12: b"!"}[t], eos_ids={12},
                             api_key="secret", request_timeout=2, body_limit=2048)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, wire
    server.shutdown()
    server.server_close()
    lifecycle.close()
    thread.join()


def request(server, method, path, value=None, auth=True):
    conn = http.client.HTTPConnection(*server.server_address, timeout=4)
    body = json.dumps(value).encode() if value is not None else None
    headers = {"Content-Type": "application/json"}
    if body is not None:
        headers["Content-Length"] = str(len(body))
    if auth:
        headers["Authorization"] = "Bearer secret"
    conn.request(method, path, body, headers)
    response = conn.getresponse()
    raw = response.read()
    status, headers = response.status, response.headers
    conn.close()
    return status, headers, raw


def payload(**extra):
    return {"messages": [{"role": "user", "content": "hi"}], **extra}


def test_sse_first_delta_before_final_eos_and_finish(serving):
    server, wire = serving
    conn = http.client.HTTPConnection(*server.server_address, timeout=4)
    body = json.dumps(payload(stream=True)).encode()
    conn.request("POST", "/v1/chat/completions", body,
                 {"Authorization": "Bearer secret", "Content-Type": "application/json",
                  "Content-Length": str(len(body))})
    response = conn.getresponse()
    assert response.status == 200
    first = response.readline() + response.readline()
    assert b'"content":"hello"' in first
    assert b"[DONE]" in response.read()
    conn.close()
    assert wire.seen == [(1, 2)]


def test_reject_before_output_models_and_leases_reset(serving):
    server, wire = serving
    status, _, _ = request(server, "POST", "/v1/chat/completions", payload(tools=[]))
    assert status == 400 and wire.seen == []
    status, _, raw = request(server, "GET", "/v1/models")
    assert status == 200 and json.loads(raw)["data"][0]["id"] == "test-model"
    status, _, raw = request(server, "POST", "/v1/orin/leases", {})
    lease = json.loads(raw)["lease"]
    status, _, raw = request(server, "POST", "/v1/orin/leases/reset", {"lease": lease})
    fresh = json.loads(raw)["lease"]
    assert status == 200 and fresh != lease and lease not in wire.live
    status, _, _ = request(server, "POST", "/v1/orin/leases/drop", {"lease": fresh})
    assert status == 200 and not wire.live


def test_auth_header_bounds_and_unsupported_sampling(serving):
    server, _ = serving
    assert request(server, "POST", "/v1/chat/completions", payload(), auth=False)[0] == 401
    for fields in ({"temperature": .2}, {"top_p": .5}, {"messages": [{"role": "user", "content": [{"type": "image"}]}]}):
        assert request(server, "POST", "/v1/chat/completions", payload(**fields))[0] == 400
    conn = http.client.HTTPConnection(*server.server_address, timeout=4)
    conn.request("POST", "/v1/chat/completions", "{}", {"Authorization": "Bearer secret", "Content-Length": "9999999"})
    response = conn.getresponse()
    assert response.status == 413
    response.read(); conn.close()


def test_parallel_clients_are_serialized_by_lifecycle(serving):
    server, wire = serving
    results = []
    def call():
        results.append(request(server, "POST", "/v1/chat/completions", payload())[0])
    threads = [threading.Thread(target=call) for _ in range(4)]
    for t in threads: t.start()
    for t in threads: t.join(5)
    assert results == [200] * 4
    assert not wire.overlap and wire.max_active == 1
