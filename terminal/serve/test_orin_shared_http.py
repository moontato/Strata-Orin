"""Loopback coverage for the opt-in Orin HTTP handler."""
import http.client
import json
import socket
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
        self.history = {}
        self.capacity_refusal = False
        self.next_gate = None
        self.entered = threading.Event()
        self.cancelled = threading.Event()

    def new(self, timeout):
        self.next += 1
        self.live.add(self.next)
        return self.next

    def drop(self, lease, timeout):
        self.live.remove(lease)
        self.history.pop(lease, None)

    def run(self, lease, prompt, max_new, timeout):
        if lease not in self.live:
            raise Refused("stale")
        if self.capacity_refusal:
            raise Refused('capacity')
        old = self.history.get(lease, [])
        if prompt[:len(old)] != old:
            raise Refused('prefix')
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.overlap |= self.active > 1
        self.seen.append(tuple(prompt))
        return FakeRun(self, lease, prompt, min(max_new, len(self.tokens)))

    def quit(self, timeout):
        pass

    def close(self):
        pass


class FakeRun:
    def __init__(self, wire, lease, prompt, count):
        self.wire, self.lease, self.prompt, self.count = wire, lease, list(prompt), count
        self.i = 0

    def done(self):
        self.wire.history[self.lease] = self.prompt + self.wire.tokens[:self.i]
        with self.wire.lock:
            self.wire.active -= 1
        return Event('done', prompt=len(self.prompt), generated=self.i)

    def event(self, timeout):
        return Event("poll")

    def respond(self, action, timeout):
        if action == "cancel":
            self.wire.drop(self.lease, timeout)
            with self.wire.lock:
                self.wire.active -= 1
            self.wire.cancelled.set()
            return Event('cancelled')
        if action == 'finish' or self.i >= self.count:
            return self.done()
        if self.wire.next_gate is not None and self.i == 1:
            self.wire.entered.set()
            assert self.wire.next_gate.wait(timeout=2)
        token = self.wire.tokens[self.i]
        self.i += 1
        return Event("token", token=token)


@pytest.fixture
def serving():
    wire = FakeWire()
    lifecycle = Lifecycle(wire, io_timeout=.5)
    handler = create_handler(lifecycle, model="test-model",
                             render_prompt=lambda m: [1, 2, 11, 12, 3] if m[-1]['content'] == 'continued' else [1, 2],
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


@pytest.mark.parametrize('pictures_enabled', [False, True])
def test_malformed_messages_return_http_400(pictures_enabled):
    wire = FakeWire()
    lifecycle = Lifecycle(wire, io_timeout=.5)
    staged = []
    def stage(messages):
        staged.append(messages)
        raise AssertionError('malformed messages must not reach the picture stager')
    handler = create_handler(lifecycle, model='test-model', render_prompt=lambda m: [1, 2],
                             token_bytes=lambda t: b'hello', api_key='secret', request_timeout=2,
                             picture_stager=stage if pictures_enabled else None)
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        malformed = ({}, {'messages': None}, {'messages': 7}, {'messages': []},
                     {'messages': [None]}, {'messages': [{'role': 'invalid', 'content': 'hi'}]},
                     {'messages': [{'role': 'user', 'content': [{'type': []}]}]})
        for value in malformed:
            for path, body in (('/v1/chat/completions', value), ('/v1/orin/batch', {'requests': [value]})):
                status, headers, raw = request(server, 'POST', path, body)
                assert status == 400, (pictures_enabled, path, value, raw)
                assert headers['Content-Type'] == 'application/json'
                assert json.loads(raw)['error']['type'] == 'invalid_request_error'
        assert wire.seen == [] and not staged
        assert request(server, 'POST', '/v1/chat/completions', payload())[0] == 200
    finally:
        server.shutdown()
        server.server_close()
        lifecycle.close()
        thread.join()


def test_sse_first_delta_before_final_eos_and_finish(serving):
    server, wire = serving
    wire.next_gate = threading.Event()
    conn = http.client.HTTPConnection(*server.server_address, timeout=4)
    try:
        conn.request('POST', '/v1/chat/completions', json.dumps(payload(stream=True)),
                     {'Authorization': 'Bearer secret'})
        response = conn.getresponse()
        assert response.status == 200
        assert b'"role":"assistant"' in response.readline()
        assert response.readline() == b'\n'
        assert b'"content":"hello"' in response.readline()
        assert response.readline() == b'\n'
        assert wire.entered.wait(1) and wire.active == 1
        wire.next_gate.set()
        rest = response.read()
        assert b'"finish_reason":"stop"' in rest and b'data: [DONE]\n\n' in rest and b'!' not in rest
    finally:
        wire.next_gate.set()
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


def test_retained_continuation_and_refusal_before_sse(serving):
    server, wire = serving
    _, _, raw = request(server, 'POST', '/v1/orin/leases', {})
    lease = json.loads(raw)['lease']
    status, _, reply = request(server, 'POST', '/v1/chat/completions', payload(strata_lease=lease))
    assert status == 200 and json.loads(reply)['usage'] == {
        'prompt_tokens': 2, 'completion_tokens': 2, 'total_tokens': 4}
    status, headers, _ = request(server, 'POST', '/v1/chat/completions', payload(stream=True, strata_lease=lease))
    assert status == 409 and headers['Content-Type'] == 'application/json'
    continued = {'messages': [{'role': 'user', 'content': 'continued'}], 'strata_lease': lease}
    assert request(server, 'POST', '/v1/chat/completions', continued)[0] == 200
    assert wire.seen == [(1, 2), (1, 2, 11, 12, 3)]
    assert request(server, 'POST', '/v1/chat/completions', payload(strata_lease='forged'))[0] == 404
    wire.capacity_refusal = True
    status, headers, _ = request(server, 'POST', '/v1/chat/completions', payload(stream=True))
    assert status == 413 and headers['Content-Type'] == 'application/json'
    assert len(wire.live) == 1


def test_disconnect_cancels_before_reuse(serving):
    server, wire = serving
    wire.next_gate = threading.Event()
    conn = http.client.HTTPConnection(*server.server_address, timeout=4)
    try:
        conn.request('POST', '/v1/chat/completions', json.dumps(payload(stream=True)),
                     {'Authorization': 'Bearer secret'})
        reply = conn.getresponse()
        assert reply.status == 200 and wire.entered.wait(1)
        # A fenced token will arrive after disconnect; it cannot be committed to
        # a different owner. The watcher and next boundary drain cancellation.
        sock = reply.fp.raw._sock
        sock.shutdown(socket.SHUT_RDWR)
        reply.close()
        time.sleep(.12)  # allow the bounded 50 ms watcher to see TCP EOF
        wire.next_gate.set()
        assert wire.cancelled.wait(1) and not wire.live
        assert request(server, 'POST', '/v1/chat/completions', payload())[0] == 200
        assert not wire.overlap
    finally:
        wire.next_gate.set()
        conn.close()


def test_extra_bytes_after_the_body_end_that_connection(serving):
    server, wire = serving
    wire.next_gate = threading.Event()
    conn = http.client.HTTPConnection(*server.server_address, timeout=4)
    try:
        conn.request('POST', '/v1/chat/completions', json.dumps(payload(stream=True)),
                     {'Authorization': 'Bearer secret'})
        reply = conn.getresponse()
        assert reply.status == 200 and wire.entered.wait(1)
        # Content-Length was already satisfied: a pipelined request is not ours to serve.
        reply.fp.raw._sock.sendall(b'GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n')
        time.sleep(.12)  # allow the bounded 50 ms watcher to see the unexpected byte
        wire.next_gate.set()
        assert wire.cancelled.wait(1) and not wire.live
        assert request(server, 'POST', '/v1/chat/completions', payload())[0] == 200
        assert not wire.overlap
    finally:
        wire.next_gate.set()
        conn.close()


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
