"""Loopback hard-budget tests with a scripted lifecycle wire; no engine is launched."""
import json
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

from serve.server_parts.base import REASONING_WRAP_UP
from server_parts.orin_shared_http import create_handler
from server_parts.orin_shared_lifecycle import Lifecycle
from server_parts.orin_shared_wire import Event
from serve.test_orin_shared_http import request


class Wire:
    def __init__(self, natural=False):
        self.live = set()
        self.runs = []
        self.finishes = []
        self.hist = {}
        self.natural = natural
        self.data = {11: b'X\xf0\x9f', 13: b'\x98\x80', 14: b'natural</think>answer',
                     15: b'answer', 12: b'', 21: REASONING_WRAP_UP.split('</think>')[0].encode(),
                     22: b'</think>\n\n'}

    def new(self, timeout):
        owner = object()
        self.live.add(owner)
        return owner

    def drop(self, owner, timeout):
        self.live.remove(owner)

    def run(self, owner, prompt, maximum, timeout, sampling=None):
        assert owner in self.live
        if self.runs:
            assert owner is self.runs[0][0]
            assert prompt[:len(self.hist[owner])] == self.hist[owner]
        self.runs.append((owner, list(prompt), maximum))
        tokens = ([14, 12] if self.natural else [11, 13, 12]) if len(self.runs) == 1 else [15, 12]
        return Cursor(self, owner, list(prompt), tokens[:maximum], 1 if len(self.runs) == 1 else len(self.hist[owner]))

    def quit(self, timeout):
        pass

    def close(self):
        pass


class Cursor:
    def __init__(self, wire, owner, prompt, tokens, reused):
        self.wire, self.owner, self.prompt, self.tokens, self.reused = wire, owner, prompt, tokens, reused
        self.generated = []
        self.started = time.perf_counter()

    def event(self, timeout):
        return Event('poll')

    def respond(self, action, timeout):
        if action == 'cancel':
            self.wire.live.remove(self.owner)
            return Event('cancelled')
        if action == 'finish' or len(self.generated) == len(self.tokens):
            self.wire.finishes.append(action)
            self.wire.hist[self.owner] = self.prompt + self.generated
            return Event('done', prompt=len(self.prompt), reused=self.reused,
                         generated=len(self.generated), occupied=len(self.prompt) + len(self.generated))
        token = self.tokens[len(self.generated)]
        self.generated.append(token)
        return Event('token', token=token)


@pytest.fixture
def service():
    resources = []
    def start(natural=False, encoder=True, answer=b'answer'):
        wire = Wire(natural)
        wire.data[15] = answer
        lifecycle = Lifecycle(wire, io_timeout=1)
        def render(messages, *, enable_thinking=False, tools=None):
            return [1, 2, 3]
        encoded = []
        def encode(text):
            encoded.append(text)
            assert text == REASONING_WRAP_UP
            return [21, 22]
        handler = create_handler(lifecycle, model='test-model', render_prompt=render,
                                 token_bytes=lambda token: wire.data[token], eos_ids={12},
                                 api_key='secret', request_timeout=3, body_limit=4096,
                                 encode_text=encode if encoder else None)
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        resources.append((server, lifecycle, thread, handler))
        return server, wire, encoded, handler.metrics
    yield start
    for server, lifecycle, thread, handler in resources:
        server.shutdown(); server.server_close(); lifecycle.close(); thread.join(); handler.metrics.close()


def body_for(route, stream=False, cap=12, budget=1):
    if route == 'chat':
        return '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': cap,
                                        'reasoning_budget_tokens': budget, 'stream': stream,
                                        'stream_options': {'include_usage': True} if stream else {}}
    if route == 'messages':
        return '/v1/messages', {'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': cap,
                                'thinking': {'type': 'enabled', 'budget_tokens': budget}, 'stream': stream}
    return '/v1/responses', {'input': 'hi', 'max_output_tokens': cap,
                             'reasoning_budget_tokens': budget, 'stream': stream}


def result_for(server, route, stream=False, cap=12, budget=1, **extra):
    path, body = body_for(route, stream, cap, budget)
    body.update(extra)
    status, _, raw = request(server, 'POST', path, body)
    assert status == 200, raw
    if not stream:
        return json.loads(raw)
    events = []
    for frame in raw.decode().split('\n\n'):
        for line in frame.splitlines():
            if line.startswith('data: ') and line[6:] != '[DONE]':
                events.append(json.loads(line[6:]))
    return events


def output(route, stream, result):
    if route == 'chat':
        if not stream:
            return result['choices'][0]['message']['reasoning_content'], result['choices'][0]['message']['content'], result['usage']
        chunks = [e['choices'][0]['delta'] for e in result if e.get('choices') and 'delta' in e['choices'][0]]
        return (''.join(d.get('reasoning_content', '') for d in chunks), ''.join(d.get('content', '') for d in chunks),
                next(e['usage'] for e in result if not e.get('choices') and e.get('usage')))
    if route == 'messages':
        if not stream:
            return (''.join(x.get('thinking', '') for x in result['content']),
                    ''.join(x.get('text', '') for x in result['content']), result['usage'])
        deltas = [e['delta'] for e in result if e.get('type') == 'content_block_delta']
        return (''.join(d.get('thinking', '') for d in deltas), ''.join(d.get('text', '') for d in deltas),
                next(e['usage'] for e in result if e.get('type') == 'message_delta'))
    if stream:
        result = next(e['response'] for e in result if e['type'] in ('response.completed', 'response.incomplete'))
    return (''.join(c.get('text', '') for x in result['output'] if x['type'] == 'reasoning' for c in x['content']),
            ''.join(c.get('text', '') for x in result['output'] if x['type'] == 'message' for c in x['content']),
            result['usage'])


@pytest.mark.parametrize('route', ['chat', 'messages', 'responses'])
@pytest.mark.parametrize('stream', [False, True])
def test_budget_wraps_after_utf8_boundary_and_keeps_first_pass_usage(service, route, stream):
    server, wire, encoded, metrics = service()
    result = result_for(server, route, stream)
    thought, answer, usage = output(route, stream, result)
    assert thought == 'X😀' + REASONING_WRAP_UP.split('</think>')[0]
    assert answer == 'answer'  # OutputParser drops the separator after </think>.
    assert encoded == [REASONING_WRAP_UP] and len(wire.runs) == 2
    assert wire.runs[0][0] is wire.runs[1][0]
    assert wire.runs[1][1] == [1, 2, 3, 11, 13, 21, 22]
    assert wire.runs[1][2] == 8
    row = metrics.metrics()['requests'][0]
    assert (row['prompt_tokens'], row['reused'], row['output_tokens'], row['reasoning_tokens']) == (3, 1, 6, 4)
    if route == 'chat':
        assert (usage['prompt_tokens'], usage['prompt_tokens_details']['cached_tokens'], usage['completion_tokens']) == (3, 1, 6)
    elif route == 'messages':
        assert (usage['input_tokens'], usage['cache_creation_input_tokens'],
                usage['cache_read_input_tokens'], usage['output_tokens']) == (1, 1, 1, 6)
    else:
        assert (usage['input_tokens'], usage['input_tokens_details']['cached_tokens'], usage['output_tokens']) == (3, 1, 6)


@pytest.mark.parametrize('route', ['chat', 'messages', 'responses'])
@pytest.mark.parametrize('budget', [1, 20])
def test_natural_thinking_close_before_budget_does_not_wrap(service, route, budget):
    server, wire, encoded, _ = service(natural=True)
    thought, answer, _ = output(route, False, result_for(server, route, budget=budget))
    assert thought == 'natural' and answer == 'answer'
    assert not encoded and len(wire.runs) == 1


@pytest.mark.parametrize('route', ['chat', 'messages', 'responses'])
@pytest.mark.parametrize('stream', [False, True])
def test_no_room_finishes_without_wrap(service, route, stream):
    server, wire, encoded, metrics = service()
    result = result_for(server, route, stream=stream, cap=4)
    thought, answer, _ = output(route, stream, result)
    assert thought == 'X😀' and not answer
    assert encoded == [REASONING_WRAP_UP] and len(wire.runs) == 1
    assert wire.finishes == ['finish']
    row = metrics.metrics()['requests'][0]
    assert row['finish'] == 'length' and row['output_tokens'] == 2


@pytest.mark.parametrize('route', ['chat', 'messages', 'responses'])
def test_missing_encoder_leaves_single_pass_unchanged(service, route):
    server, wire, encoded, _ = service(encoder=False)
    result_for(server, route)
    assert not encoded and len(wire.runs) == 1


@pytest.mark.parametrize('route', ['chat', 'messages'])
@pytest.mark.parametrize('stream', [False, True])
def test_stop_in_wrap_text_finishes_first_pass_without_continuation(service, route, stream):
    server, wire, encoded, metrics = service()
    stop = {'stop': 'thought about'} if route == 'chat' else {'stop_sequences': ['thought about']}
    result = result_for(server, route, stream=stream, **stop)
    thought, answer, _ = output(route, stream, result)
    assert thought.endswith('I have ') and not answer
    assert len(wire.runs) == 1 and encoded == [REASONING_WRAP_UP]
    assert wire.finishes == ['finish']
    row = metrics.metrics()['requests'][0]
    assert row['finish'] == 'stop' and row['output_tokens'] == 3


@pytest.mark.parametrize('route', ['chat', 'messages', 'responses'])
def test_declined_continuation_finishes_length(service, monkeypatch, route):
    from server_parts.orin_shared_lifecycle import _Session
    monkeypatch.setattr(_Session, 'continue_run', lambda session, extra, maximum: (session.respond('finish'), False))
    server, wire, _, metrics = service()
    result = result_for(server, route)
    thought, answer, _ = output(route, False, result)
    assert 'time to give my answer' in thought and not answer and len(wire.runs) == 1
    row = metrics.metrics()['requests'][0]
    assert (row['prompt_tokens'], row['reused'], row['output_tokens'], row['finish']) == (3, 1, 4, 'length')


def test_zero_budget_does_not_cut_off_explicit_thinking(service):
    server, wire, encoded, _ = service()
    result_for(server, 'chat', budget=0, reasoning_effort='high')
    assert not encoded and len(wire.runs) == 1


@pytest.mark.parametrize('route', ['chat', 'messages', 'responses'])
def test_sampled_mtp_batch_rejects_hard_budget_before_admission(route):
    # Its asynchronous cursor's finish consumes a queued event, not an S_FINISH fence.
    from server_parts.orin_shared_mtp_wire import Client as MtpClient
    class BatchLifecycle:
        _client = object.__new__(MtpClient)
        def run(self, *args, **kwargs):
            raise AssertionError('must refuse before admission')
    def render(messages, *, enable_thinking=False, tools=None):
        return [1, 2, 3]
    handler = create_handler(BatchLifecycle(), model='test-model', render_prompt=render,
                             token_bytes=lambda token: b'', api_key='secret', encode_text=lambda text: [21])
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        path, body = body_for(route)
        status, _, raw = request(server, 'POST', path, body)
        assert status == 400 and b'sampled-MTP batch lane' in raw
    finally:
        server.shutdown(); server.server_close(); thread.join(); handler.metrics.close()


def test_chat_structured_stream_buffers_until_validation(service):
    server, wire, _, _ = service(answer=b'{"ok":true}')
    result = result_for(server, 'chat', stream=True, response_format={'type': 'json_object'})
    thought, answer, usage = output('chat', True, result)
    assert 'time to give my answer' in thought and json.loads(answer) == {'ok': True}
    assert usage['completion_tokens'] == 6 and len(wire.runs) == 2
