"""Host-only shared-KV logit-bias protocol, lifecycle, and HTTP coverage."""
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer

import pytest

from server_parts.orin_shared_wire import Client, Refused, WireError, bias_clause
from server_parts.orin_shared_lifecycle import Lifecycle
from server_parts.orin_shared_mtp_wire import Client as MtpBatchClient
from server_parts.orin_shared_http import create_handler
from test_orin_shared_http import FakeWire, payload, request
from test_orin_shared_lifecycle import ContinuationClient


PEER = r'''
import sys
mode = sys.argv[1]
def send(s): print(s, flush=True)
def expect(s):
    actual = sys.stdin.readline().rstrip('\n')
    if actual != s: raise RuntimeError((actual, s))
send('S_READY 1 4 1048576 262144')
expect('S_NEW 0'); send('S_NEW 0 1')
if mode in ('sampled', 'sampled_invalid'):
    expect('S_CFG 0 1 0 0.7 20 1 0 1 0 1 0 0'); send('S_CFG 0 1')
if mode not in ('empty_dict', 'empty_list'):
    expect('S_BIAS 0 1 1:2.5,3:-100')
    if mode in ('stale', 'invalid_request', 'sampled_invalid'):
        send('S_ERR ' + ('invalid_request' if mode == 'sampled_invalid' else mode))
        if mode == 'sampled_invalid':
            expect('S_DROP 0 1'); send('S_DROP 0 1')
        expect('S_QUIT'); send('S_BYE'); sys.exit()
    if mode == 'malformed':
        send('S_BIAS 0 2'); sys.exit()
    send('S_BIAS 0 1')
expect('S_RUN 0 1 1 1,2')
if mode == 'prefix':
    send('S_ERR prefix'); expect('S_DROP 0 1'); send('S_DROP 0 1')
    expect('S_QUIT'); send('S_BYE'); sys.exit()
send('S_ACCEPT 0 1'); send('S_POLL 0 1')
expect('S_NEXT 0 1'); send('S_T 0 1 3')
expect('S_FINISH 0 1'); send('S_DONE 0 1 2 2 1 3')
expect('S_QUIT'); send('S_BYE')
'''


def peer(mode):
    return Client(subprocess.Popen([sys.executable, '-u', '-c', PEER, mode],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL), vocab_size=4)


@pytest.mark.parametrize('mode,bias,sampling', [
    ('greedy', {'3': -100, '1': 2.5}, None),
    ('sampled', [[1, 2.5], [3, False]], {'temperature': .7}),
    ('empty_dict', {}, None), ('empty_list', [], None),
])
def test_wire_frames(mode, bias, sampling):
    with peer(mode) as client:
        client.ready(2)
        owner = client.new(2)
        run = client.run(owner, [1, 2], 1, 2, sampling=sampling, logit_bias=bias)
        assert run.event(2).kind == 'poll'
        assert run.respond('next', 2).token == 3
        assert run.respond('finish', 2).kind == 'done'
        client.quit(2)


@pytest.mark.parametrize('mode', ['stale', 'invalid_request', 'malformed'])
def test_wire_refusal_and_malformed_reply(mode):
    with peer(mode) as client:
        client.ready(2); owner = client.new(2)
        with pytest.raises(WireError if mode == 'malformed' else Refused) as error:
            client.run(owner, [1, 2], 1, 2, logit_bias={1: 2.5, 3: -100})
        if mode != 'malformed':
            assert error.value.reason == mode
            client.quit(2)


def test_explicit_bias_call_and_invalid_input_before_writing():
    with peer('greedy') as client:
        client.ready(2); owner = client.new(2)
        with pytest.raises(ValueError):
            client.run(owner, [1, 2], 1, 2, sampling={'temperature': .7}, logit_bias={4: 1})
        client.bias(owner, {1: 2.5, 3: -100}, 2)
        run = client.run(owner, [1, 2], 1, 2)
        run.event(2); run.respond('next', 2); run.respond('finish', 2)
        client.quit(2)


def test_refused_bias_does_not_leak_an_accepted_sampling_frame():
    with peer('sampled_invalid') as client:
        client.ready(2); owner = client.new(2)
        with pytest.raises(Refused, match='invalid_request'):
            client.run(owner, [1, 2], 1, 2, sampling={'temperature': .7}, logit_bias={1: 2.5, 3: -100})
        with pytest.raises(Refused, match='invalid_request'):
            client.run(owner, [1, 2], 1, 2, logit_bias={1: 2})
        client.drop(owner, 2); client.quit(2)


def test_wire_refused_run_cannot_leak_bias():
    with peer('prefix') as client:
        client.ready(2); owner = client.new(2)
        with pytest.raises(Refused, match='prefix'):
            client.run(owner, [1, 2], 1, 2, logit_bias={1: 2.5, 3: -100})
        with pytest.raises(Refused, match='invalid_request'):
            client.run(owner, [1, 2], 1, 2)
        client.drop(owner, 2)
        client.quit(2)


def test_bias_clause_validation():
    assert bias_clause([[3, False], ['1', 2.5]], 4) == '1:2.5,3:-100'
    assert bias_clause(None, 4) == bias_clause([], 4) == ''
    for value in ({'4': 1}, [[1, 1], ['1', 2]], {'0': True}, {'1': float('nan')},
                  {'1': 101}, {'1': -101}, [[0, False], [1, False], [2, False], [3, False]]):
        with pytest.raises(ValueError):
            bias_clause(value, 4)


class BiasContinuation(ContinuationClient):
    def run(self, owner, prompt, max_new, timeout, sampling=None, logit_bias=None):
        if logit_bias is not None:
            self.frames.append(('bias', owner, dict(logit_bias)))
        return super().run(owner, prompt, max_new, timeout, sampling=sampling)


def test_lifecycle_continuation_repeats_snapshot():
    client = BiasContinuation()
    bias = {1: 2.5, 3: -100}
    with Lifecycle(client, io_timeout=1) as lifecycle:
        with lifecycle.run(None, [1, 2], 5, sampling={'temperature': .7}, logit_bias=bias) as session:
            bias[1] = 99
            assert session.event().kind == 'poll'
            assert session.respond('next').token == 7
            _, started = session.continue_run([4], 2)
            assert started
            frames = [item for item in client.frames if item[0] == 'bias']
            assert len(frames) == 2 and frames[0][1] is frames[1][1]
            assert frames[0][2] == frames[1][2] == {1: 2.5, 3: -100.0}
            session.event(); session.respond('next'); session.respond('finish')


class RetryClient(BiasContinuation):
    def __init__(self):
        super().__init__()
        self.reject = False
        self.attempts = []

    def run(self, owner, prompt, max_new, timeout, sampling=None, logit_bias=None):
        self.attempts.append((owner, list(prompt), dict(logit_bias) if logit_bias else None))
        if self.reject:
            self.reject = False
            raise Refused('prefix')
        return super().run(owner, prompt, max_new, timeout, sampling=sampling, logit_bias=logit_bias)


def test_cached_prefix_retry_resends_bias_on_fresh_owner():
    client = RetryClient()
    with Lifecycle(client, io_timeout=1, prefix_cache=True, prefix_min_cells=1) as lifecycle:
        with lifecycle.run(None, [1, 2], 5, logit_bias={1: 2}) as session:
            session.event(); session.respond('next'); session.respond('finish')
        client.reject = True
        with lifecycle.run(None, [1, 2, 7], 5, logit_bias={1: 2}) as session:
            session.event(); session.respond('next'); session.respond('finish')
        first, rejected, retried = client.attempts
        assert first[0] is rejected[0] and retried[0] is not first[0]
        assert rejected[1:] == retried[1:] == ([1, 2, 7], {1: 2.0})


class BareMtp(MtpBatchClient):
    def __init__(self):
        self.created = False
    def new(self, timeout):
        self.created = True
        raise AssertionError('must refuse before admission')
    def quit(self, timeout):
        pass
    def close(self):
        pass


def test_mtp_rejected_before_admission():
    client = BareMtp()
    with Lifecycle(client, io_timeout=1) as lifecycle:
        with pytest.raises(Refused, match='invalid_request'):
            lifecycle.run(None, [1], 1, logit_bias={1: 1})
        assert not client.created


class HttpBiasWire(FakeWire):
    _vocab_size = 4
    def __init__(self):
        super().__init__()
        self.biases = []
    def run(self, lease, prompt, max_new, timeout, sampling=None, logit_bias=None):
        self.biases.append(logit_bias)
        return super().run(lease, prompt, max_new, timeout, sampling=sampling)


@pytest.fixture(params=[True, False], ids=['open', 'closed'])
def http_server(request):
    wire = HttpBiasWire()
    lifecycle = Lifecycle(wire, io_timeout=1)
    handler = create_handler(lifecycle, model='test-model', render_prompt=lambda _: [1, 2],
                             token_bytes=lambda token: wire.token_data[token], eos_ids={12},
                             sampling=request.param, api_key='secret')
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    yield server, wire, request.param
    server.shutdown(); server.server_close(); lifecycle.close(); thread.join()


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('bias,expected', [({'1': 2.5}, {1: 2.5}), ([[1, False]], {1: -100.0})])
def test_http_bias_greedy_and_streaming(http_server, stream, bias, expected):
    server, wire, opened = http_server
    status, _, raw = request(server, 'POST', '/v1/chat/completions',
                             payload(logit_bias=bias, stream=stream, temperature=0, max_tokens=1))
    if opened:
        assert status == 200, raw
        assert wire.biases == [expected] and wire.samplings == [None]
        if stream: assert b'data: [DONE]' in raw
    else:
        assert status == 400 and b'--orin-shared-sampling' in raw and not wire.seen


def test_http_sampled_and_empty(http_server):
    server, wire, opened = http_server
    for bias in ({}, [], None):
        assert request(server, 'POST', '/v1/chat/completions', payload(logit_bias=bias, max_tokens=1))[0] == 200
    assert wire.biases == [None, None, None]
    status, _, _ = request(server, 'POST', '/v1/chat/completions',
                           payload(logit_bias={'1': 1}, temperature=.7, max_tokens=1))
    assert status == (200 if opened else 400)
    if opened:
        assert wire.biases[-1] == {1: 1.0} and wire.samplings[-1]['temperature'] == .7


def test_http_unsupported_lane_rejected_before_admission():
    wire = FakeWire()
    lifecycle = Lifecycle(wire, io_timeout=1)
    handler = create_handler(lifecycle, model='test-model', render_prompt=lambda _: [1, 2],
                             token_bytes=lambda token: wire.token_data[token], sampling=True, api_key='secret',
                             vocab_size=4)
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    try:
        status, _, raw = request(server, 'POST', '/v1/chat/completions', payload(logit_bias={'1': 1}))
        assert status == 400 and b'--orin-shared-sampling' in raw
        assert not wire.live and not wire.seen
    finally:
        server.shutdown(); server.server_close(); lifecycle.close(); thread.join()


@pytest.mark.parametrize('bias', [
    {'4': 1}, [[1, 1], ['1', 2]], {'1': 101}, {'1': -101}, {'1': True},
    {'1': float('nan')}, [[0, False], [1, False], [2, False], [3, False]],
    {'-1': 1}, 'bad',
])
def test_http_validation_before_admission(http_server, bias):
    server, wire, _ = http_server
    assert request(server, 'POST', '/v1/chat/completions', payload(logit_bias=bias))[0] == 400
    assert not wire.seen and not wire.live
