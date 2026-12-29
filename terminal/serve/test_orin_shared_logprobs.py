"""Bounded host tests for Orin shared-KV per-token logprobs."""
import json
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

from server_parts.orin_shared_wire import Client, Event, Refused, WireError
from server_parts.orin_shared_lifecycle import Lifecycle
from server_parts.orin_shared_mtp_wire import Client as MtpClient
from server_parts.orin_shared_http import create_handler, _LogprobText
from serve.server_parts.base import REASONING_WRAP_UP
from test_orin_shared_http import request
from test_orin_shared_lifecycle import ContinuationClient

PEER = r'''
import sys
mode = sys.argv[1]
def send(s): print(s, flush=True)
def get(s):
    v = sys.stdin.readline().rstrip('\n')
    if v != s: raise RuntimeError((v, s))
send('S_READY 1 4 1048576 262144')
get('S_NEW 0'); send('S_NEW 0 1')
if mode == 'all':
    get('S_CFG 0 1 0 0.7 20 1 0 1 0 1 0 0'); send('S_CFG 0 1')
    get('S_BIAS 0 1 1:2'); send('S_BIAS 0 1')
k = 20 if mode == 'large' else 0
if mode != 'off':
    get('S_LP 0 1 ' + str(k))
    if mode in ('stale', 'invalid_request'):
        send('S_ERR ' + mode); get('S_QUIT'); send('S_BYE'); sys.exit()
    send('S_LP 0 1')
get('S_RUN 0 1 1 1,2')
if mode == 'prefix':
    send('S_ERR prefix'); get('S_DROP 0 1'); send('S_DROP 0 1'); get('S_QUIT'); send('S_BYE'); sys.exit()
send('S_ACCEPT 0 1'); send('S_POLL 0 1'); get('S_NEXT 0 1'); send('S_T 0 1 3')
if mode == 'missing': sys.exit()
if mode == 'mismatch': send('S_LP 0 2 -0.1'); sys.exit()
if mode == 'bad': send('S_LP 0 1 -0.1 3:nan'); sys.exit()
if mode == 'too_many': send('S_LP 0 1 -0.1 1:-0.2'); sys.exit()
if mode == 'nonfinite': send('S_LP 0 1 inf'); sys.exit()
if mode == 'oversized': send('S_LP 0 1 ' + '1' * 1025); sys.exit()
if mode == 'nan': send('S_LP 0 1 nan')
if mode == 'large': send('S_LP 0 1 -0.100000' + ''.join(' %d:-1.234567' % i for i in range(20)))
elif mode not in ('off', 'nan'): send('S_LP 0 1 -0.100000')
get('S_FINISH 0 1'); send('S_DONE 0 1 2 2 1 3'); get('S_QUIT'); send('S_BYE')
'''


def peer(mode):
    return Client(subprocess.Popen([sys.executable, '-u', '-c', PEER, mode], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL), vocab_size=32)


@pytest.mark.parametrize('mode,k', [('off', None), ('greedy', 0), ('large', 20), ('all', 0), ('nan', 0)])
def test_wire_paired_frames(mode, k):
    with peer(mode) as client:
        client.ready(2); owner = client.new(2)
        args = {'sampling': {'temperature': .7}, 'logit_bias': {1: 2}} if mode == 'all' else {}
        run = client.run(owner, [1, 2], 1, 2, logprobs=k, **args)
        assert run.event(2).kind == 'poll'
        event = run.respond('next', 2)
        assert event.token == 3
        assert (event.logprob is None) == (k is None)
        if mode == 'large': assert len(event.logprob) > 128 and len(event.logprob.split()) == 21
        assert run.respond('finish', 2).kind == 'done'
        client.quit(2)


@pytest.mark.parametrize('mode', ['missing', 'mismatch', 'bad', 'too_many', 'nonfinite', 'oversized'])
def test_wire_bad_pair_fails_closed(mode):
    with peer(mode) as client:
        client.ready(2); owner = client.new(2)
        run = client.run(owner, [1, 2], 1, 2, logprobs=0)
        run.event(2)
        with pytest.raises(WireError): run.respond('next', 2)


@pytest.mark.parametrize('reason', ['stale', 'invalid_request'])
def test_wire_lp_refusal(reason):
    with peer(reason) as client:
        client.ready(2); owner = client.new(2)
        with pytest.raises(Refused, match=reason): client.run(owner, [1, 2], 1, 2, logprobs=0)
        client.quit(2)


def test_wire_failed_preflight_does_not_reuse_lp():
    with peer('prefix') as client:
        client.ready(2); owner = client.new(2)
        with pytest.raises(Refused, match='prefix'): client.run(owner, [1, 2], 1, 2, logprobs=0)
        with pytest.raises(Refused, match='invalid_request'): client.run(owner, [1, 2], 1, 2)
        client.drop(owner, 2); client.quit(2)


class ContinuationLP(ContinuationClient):
    def __init__(self):
        super().__init__(); self.attempts = []; self.reject = False
    def run(self, owner, prompt, max_new, timeout, sampling=None, logprobs=None):
        self.attempts.append((owner, list(prompt), logprobs))
        if self.reject:
            self.reject = False
            raise Refused('prefix')
        return super().run(owner, prompt, max_new, timeout, sampling=sampling)


def test_continuation_and_cache_retry():
    wire = ContinuationLP()
    with Lifecycle(wire, io_timeout=1, prefix_cache=True, prefix_min_cells=1) as life:
        with life.run(None, [1, 2], 5, logprobs=3) as session:
            session.event(); session.respond('next')
            _, started = session.continue_run([4], 2)
            assert started
            session.event(); session.respond('next'); session.respond('finish')
        assert [x[2] for x in wire.attempts] == [3, 3]
        assert wire.attempts[0][0] is wire.attempts[1][0]
        wire.reject = True
        with life.run(None, [1, 2, 7, 4, 8], 4, logprobs=3) as session:
            session.event(); session.respond('next'); session.respond('finish')
        assert wire.attempts[-2][0] is wire.attempts[0][0]
        assert wire.attempts[-1][0] is not wire.attempts[0][0]
        assert wire.attempts[-2][1:] == wire.attempts[-1][1:]


class BareMtp(MtpClient):
    def __init__(self): self.created = False
    def new(self, timeout): self.created = True; raise AssertionError('admission')
    def quit(self, timeout): pass
    def close(self): pass


def test_mtp_refuses_before_admission():
    wire = BareMtp()
    with Lifecycle(wire, io_timeout=1) as life:
        with pytest.raises(Refused, match='invalid_request'): life.run(None, [1], 1, logprobs=0)
        assert not wire.created


class ScriptWire:
    def __init__(self, scripts, data):
        self.scripts, self.data = scripts, data
        self.live, self.runs, self.history = set(), [], {}
    def new(self, timeout):
        owner = object(); self.live.add(owner); return owner
    def drop(self, owner, timeout): self.live.remove(owner)
    def run(self, owner, prompt, maximum, timeout, sampling=None, logprobs=None):
        self.runs.append((owner, list(prompt), logprobs))
        return ScriptCursor(self, owner, list(prompt), self.scripts[min(len(self.runs)-1, len(self.scripts)-1)], maximum, logprobs)
    def quit(self, timeout): pass
    def close(self): pass


class ScriptCursor:
    def __init__(self, wire, owner, prompt, tokens, maximum, lp):
        self.wire, self.owner, self.prompt = wire, owner, prompt
        self.tokens, self.lp, self.used = tokens[:maximum], lp, []
        self.started = time.perf_counter()
    def event(self, timeout): return Event('poll')
    def respond(self, action, timeout):
        if action == 'cancel': self.wire.live.remove(self.owner); return Event('cancelled')
        if action == 'finish' or len(self.used) == len(self.tokens):
            self.wire.history[self.owner] = self.prompt + self.used
            return Event('done', prompt=len(self.prompt), reused=0, generated=len(self.used), occupied=len(self.prompt)+len(self.used))
        token = self.tokens[len(self.used)]; self.used.append(token)
        clause = f'-{token / 100:.6f}' + (' 1:-0.500000 2:-1.000000 3:-2.000000' if self.lp else '')
        return Event('token', token=token, logprob=clause if self.lp is not None else None)


@pytest.fixture
def service():
    resources = []
    def start(scripts, data, *, thinking=False, encode=None, sampling=False, supported=True):
        wire = ScriptWire(scripts, data)
        if not supported:
            class NoLP(ScriptWire):
                def run(self, owner, prompt, maximum, timeout, sampling=None):
                    return super().run(owner, prompt, maximum, timeout, sampling=sampling)
            wire = NoLP(scripts, data)
        life = Lifecycle(wire, io_timeout=2)
        def render(messages, *, enable_thinking=False, tools=None): return [1, 2]
        handler = create_handler(life, model='test-model', render_prompt=render,
            token_bytes=lambda token: wire.data[token], eos_ids={99}, api_key='secret', sampling=sampling,
            encode_text=encode, request_timeout=4)
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        resources.append((server, life, thread, handler))
        return server, wire
    yield start
    for server, life, thread, handler in resources:
        server.shutdown(); server.server_close(); life.close(); thread.join(); handler.metrics.close()


def chat(server, **kw):
    body = {'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 20, **kw}
    status, _, raw = request(server, 'POST', '/v1/chat/completions', body)
    return status, raw


def parts(raw, stream):
    if not stream:
        choice = json.loads(raw)['choices'][0]
        return choice['message'], choice.get('logprobs') or {}
    events = [json.loads(line[6:]) for line in raw.decode().splitlines() if line.startswith('data: {')]
    msg, lp = {'content': '', 'reasoning_content': ''}, {}
    for event in events:
        for choice in event.get('choices', []):
            delta = choice.get('delta', {})
            for key in msg: msg[key] += delta.get(key) or ''
            for key, entries in (choice.get('logprobs') or {}).items():
                if isinstance(entries, list): lp.setdefault(key, []).extend(entries)
    return msg, lp


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('top', [None, 3])
def test_http_greedy_logprobs(service, stream, top):
    server, wire = service([[11, 12, 99]], {1:b'A', 2:b'B', 3:b'C', 11:b'hello', 12:b'!', 99:b''})
    args = {'logprobs': True, 'stream': stream}
    if top is not None: args['top_logprobs'] = top
    status, raw = chat(server, **args)
    assert status == 200, raw
    msg, lp = parts(raw, stream)
    assert msg['content'] == 'hello!'
    assert [e['token'] for e in lp['content']] == ['hello', '!']
    assert len(lp['content'][0]['top_logprobs']) == (top or 0)
    assert wire.runs[0][2] == (top or 0)


@pytest.mark.parametrize('stream', [False, True])
def test_http_reasoning_and_stop_cut(service, stream):
    data = {1:b'A', 2:b'B', 3:b'C', 11:b'thought', 12:b'</think>', 13:b'answer', 14:b'STOP', 99:b''}
    server, _ = service([[11,12,13,14,99]], data)
    status, raw = chat(server, logprobs=True, reasoning_effort='low', stop='STOP', stream=stream)
    assert status == 200, raw
    msg, lp = parts(raw, stream)
    assert msg['reasoning_content'] == 'thought' and msg['content'] == 'answer'
    assert ''.join(x['token'] for x in lp['reasoning_content']) == 'thought'
    assert ''.join(x['token'] for x in lp['content']) == 'answer'


@pytest.mark.parametrize('stream', [False, True])
def test_http_budget_continuation_scores_not_shifted(service, stream):
    data = {1:b'A', 2:b'B', 3:b'C', 11:b'thought', 15:b'answer', 99:b'',
            21:REASONING_WRAP_UP.split('</think>')[0].encode(), 22:b'</think>\n\n'}
    server, wire = service([[11,99], [15,99]], data, encode=lambda _: [21,22])
    status, raw = chat(server, logprobs=True, reasoning_budget_tokens=1, stream=stream)
    assert status == 200, raw
    msg, lp = parts(raw, stream)
    assert msg['content'] == 'answer'
    assert [(x['token'], x['logprob']) for x in lp['content']] == [('answer', -.15)]
    assert [run[2] for run in wire.runs] == [0, 0]


@pytest.mark.parametrize('stream', [False, True])
def test_http_structured_logprobs(service, stream):
    data = {1:b'A', 2:b'B', 3:b'C', 11:b'{"x":', 12:b'1}', 99:b''}
    server, _ = service([[11,12,99]], data)
    status, raw = chat(server, logprobs=True, stream=stream, response_format={'type':'json_object'})
    assert status == 200, raw
    msg, lp = parts(raw, stream)
    assert json.loads(msg['content']) == {'x': 1}
    assert ''.join(x['token'] for x in lp['content']) == msg['content']


@pytest.mark.parametrize('bad', [{'top_logprobs': -1, 'logprobs': True}, {'top_logprobs': 21, 'logprobs': True},
    {'top_logprobs': True, 'logprobs': True}, {'top_logprobs': '3', 'logprobs': True}, {'top_logprobs': 0},
    {'logprobs': 1}, {'logprobs': 'yes'}])
def test_http_invalid_before_admission(service, bad):
    server, wire = service([[99]], {99:b''})
    assert chat(server, **bad)[0] == 400 and not wire.runs and not wire.live


def test_token_alignment_utf8_nan_and_partial_cut():
    raw = {1: b'\xc3', 2: b'\xa9', 3: b'plain', 4: b'abSTOP', 5: b'after'}
    entries = _LogprobText(raw.__getitem__)
    entries.add(1, '-0.1'); entries.add(2, '-0.2')
    assert [x['bytes'] for x in entries.take('é')] == [[195], [169]]
    entries.add(3, 'nan'); entries.add(4, '-0.4')
    assert entries.take('plainab') == []  # no score for nan or a token cut by the stop
    entries.add(5, '-0.5')
    assert [x['token'] for x in entries.take('after')] == ['after']


def test_http_default_shape_and_sampled_request(service):
    server, wire = service([[11, 99]], {1:b'A', 2:b'B', 3:b'C', 11:b'ok', 99:b''}, sampling=True)
    status, raw = chat(server)
    assert status == 200 and 'logprobs' not in json.loads(raw)['choices'][0]
    status, raw = chat(server, logprobs=True, top_logprobs=3, temperature=.7)
    assert status == 200 and len(json.loads(raw)['choices'][0]['logprobs']['content'][0]['top_logprobs']) == 3
    assert [r[2] for r in wire.runs] == [None, 3]


def test_http_unsupported_lane(service):
    server, wire = service([[99]], {99:b''}, supported=False)
    assert chat(server, logprobs=True)[0] == 400 and not wire.runs
