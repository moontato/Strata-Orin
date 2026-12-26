"""Host stand-in coverage for the Orin shared Responses route."""
import http.client
import json
import socket
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

from server_parts.orin_shared_http import create_handler
from server_parts.orin_shared_wire import Refused
from serve.test_orin_shared_http import _serve, request, _long_turns


@pytest.fixture
def server():
    listener, wire, lifecycle, thread = _serve(False)
    yield listener, wire
    listener.shutdown(); listener.server_close(); lifecycle.close(); thread.join()


def post(listener, **body):
    status, headers, raw = request(listener, 'POST', '/v1/responses', body)
    return status, headers, json.loads(raw)


def stream_request(listener, **body):
    status, headers, raw = request(listener, 'POST', '/v1/responses', {**body, 'stream': True})
    events = []
    if headers['Content-Type'] == 'text/event-stream':
        for frame in raw.decode().split('\n\n'):
            if not frame or frame.startswith(':'):
                continue
            lines = frame.splitlines()
            assert len(lines) == 2 and lines[0].startswith('event: ') and lines[1].startswith('data: ')
            name, payload = lines[0][7:], json.loads(lines[1][6:])
            assert name == payload['type']
            events.append(payload)
    return status, headers, raw, events


def test_stream_plain_text(server):
    listener, _ = server
    status, headers, raw, events = stream_request(listener, input='hello', max_output_tokens=8)
    assert status == 200 and headers['Content-Type'] == 'text/event-stream', raw
    assert headers['Cache-Control'] == 'no-cache'
    kinds = [event['type'] for event in events]
    assert kinds[:2] == ['response.created', 'response.in_progress']
    assert kinds.index('response.output_text.delta') > 1 and kinds[-1] == 'response.completed'
    assert next(event for event in events if event['type'] == 'response.output_text.delta')['delta'] == 'hello'
    assert events[-1]['response']['usage']['input_tokens_details']['cached_tokens'] == 0
    assert [event['sequence_number'] for event in events] == list(range(len(events)))


def test_stream_reasoning_and_function_call(server):
    listener, wire = server
    wire.tokens = [11, 13, 12]
    wire.token_data.update({11: b'private</think>answer', 13: b''})
    status, _, raw, events = stream_request(listener, input='hi', max_output_tokens=8, reasoning={'effort': 'high'})
    assert status == 200, raw
    assert next(e['delta'] for e in events if e['type'] == 'response.reasoning_text.delta') == 'private'
    assert next(e['delta'] for e in events if e['type'] == 'response.output_text.delta') == 'answer'
    assert [item['type'] for item in events[-1]['response']['output']] == ['reasoning', 'message']

    wire.tokens = [11, 13, 14, 12]
    wire.token_data.update({11: b'<tool_ca', 13: b'll>\n<function=weather>\n<parameter=city>\n',
                            14: b'Paris\n</parameter>\n</function>\n</tool_call>'})
    tools = [{'type': 'function', 'name': 'weather', 'parameters': {
        'type': 'object', 'properties': {'city': {'type': 'string'}}}}]
    status, _, raw, events = stream_request(listener, input='weather?', tools=tools, max_output_tokens=8)
    assert status == 200, raw
    arguments = ''.join(e['delta'] for e in events if e['type'] == 'response.function_call_arguments.delta')
    assert json.loads(arguments) == {'city': 'Paris'}
    call = next(item for item in events[-1]['response']['output'] if item['type'] == 'function_call')
    assert call['status'] == 'completed' and json.loads(call['arguments']) == {'city': 'Paris'}
    assert any(e['type'] == 'response.output_item.done' and e['item']['type'] == 'function_call' for e in events)


def test_stream_keepalive(server, monkeypatch):
    from server_parts import orin_shared_responses
    original = orin_shared_responses._iter_response_events
    def with_ping(**kwargs):
        yield None
        yield from original(**kwargs)
    monkeypatch.setattr(orin_shared_responses, '_iter_response_events', with_ping)
    listener, _ = server
    status, _, raw, events = stream_request(listener, input='hi', max_output_tokens=2)
    assert status == 200 and raw.startswith(b': keep-alive\n\n')
    assert events[-1]['type'] == 'response.completed'


def test_string_input_and_output_limit(server):
    listener, wire = server
    status, _, result = post(listener, input='hello', max_output_tokens=1)
    assert status == 200 and result['object'] == 'response' and result['status'] == 'incomplete'
    assert result['incomplete_details'] == {'reason': 'max_output_tokens'}
    assert result['output'][0]['content'][0]['text'] == 'hello'
    assert result['usage']['input_tokens_details']['cached_tokens'] == 0
    assert wire.max_new_asked == [1]
    status, _, result = post(listener, input='hi', max_output_tokens=0)
    assert status == 200 and result['status'] == 'completed'
    assert wire.max_new_asked[-1] > 1


def test_instructions_message_list_and_reasoning(server):
    listener, wire = server
    wire.tokens = [11, 13, 12]
    wire.token_data.update({11: b'private</think>answer', 13: b''})
    status, _, result = post(listener, instructions='system text', input=[{'role': 'user', 'content': 'hello'}],
                             reasoning={'effort': 'high'}, max_output_tokens=8)
    assert status == 200, result
    assert wire.render_modes[-1] is True
    assert wire.rendered_messages[-1][0] == {'role': 'system', 'content': 'system text'}
    assert [item['type'] for item in result['output']] == ['reasoning', 'message']
    assert result['output'][0]['content'][0]['text'] == 'private'
    assert result['output'][1]['content'][0]['text'] == 'answer'
    assert result['usage']['output_tokens_details']['reasoning_tokens'] > 0


def test_function_call_and_followup(server):
    listener, wire = server
    wire.tokens = [11, 13, 14, 12]
    wire.token_data.update({11: b'<tool_ca', 13: b'll>\n<function=weather>\n<parameter=city>\n',
                            14: b'Paris\n</parameter>\n</function>\n</tool_call>'})
    tools = [{'type': 'function', 'name': 'weather', 'parameters': {
        'type': 'object', 'properties': {'city': {'type': 'string'}}}}]
    status, _, result = post(listener, input='weather?', tools=tools, max_output_tokens=8)
    assert status == 200, result
    call = next(item for item in result['output'] if item['type'] == 'function_call')
    assert call['name'] == 'weather' and json.loads(call['arguments']) == {'city': 'Paris'}
    status, _, result = post(listener, tools=tools, max_output_tokens=8, input=[
        {'role': 'user', 'content': 'weather?'}, call,
        {'type': 'function_call_output', 'call_id': call['call_id'], 'output': 'sunny'}])
    assert status == 200, result
    assert any(m['role'] == 'tool' and m['content'] == 'sunny' for m in wire.rendered_messages[-1])


def test_sampling_is_forwarded():
    listener, wire, lifecycle, thread = _serve(True)
    try:
        status, _, result = post(listener, input='hi', max_output_tokens=2, temperature=.7, top_p=.8)
        assert status == 200, result
        assert wire.samplings[-1]['temperature'] == .7 and wire.samplings[-1]['top_p'] == .8
    finally:
        listener.shutdown(); listener.server_close(); lifecycle.close(); thread.join()


def test_picture_stager():
    from serve.test_orin_shared_picture_lane import _serve as picture_serve, StubStager
    stager = StubStager()
    listener, wire, lifecycle, thread = picture_serve(stager)
    try:
        status, _, result = post(listener, max_output_tokens=2, input=[{'role': 'user', 'content': [
            {'type': 'input_image', 'image_url': 'data:image/png;base64,AA=='}]}])
        assert status == 200, result
        assert stager.seen[0][0]['content'][0] == {
            'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA=='}}
        assert any(call[0] == 'attach' for call in wire.calls)
        status, _, result = post(listener, max_output_tokens=2, input=[{'role': 'user', 'content': [
            {'type': 'input_image', 'image_url': '/etc/passwd'}]}])
        assert status == 400 and result['error']['param'] == 'input'
        assert len(stager.seen) == 1
    finally:
        listener.shutdown(); listener.server_close(); lifecycle.close(); thread.join()


def test_stateless_prefix_cache_reused():
    listener, wire, lifecycle, thread = _serve(False, prompt_of=_long_turns, prefix_cache=True)
    try:
        status, _, first = post(listener, input='a', max_output_tokens=2)
        assert status == 200 and first['usage']['input_tokens_details']['cached_tokens'] == 0
        status, _, second = post(listener, max_output_tokens=2, input=[
            {'role': 'user', 'content': 'a'}, {'role': 'assistant', 'content': 'hello'},
            {'role': 'user', 'content': 'b'}])
        assert status == 200, second
        assert second['usage']['input_tokens'] == 73
        assert second['usage']['input_tokens_details']['cached_tokens'] == 72
        assert wire.next == 1
    finally:
        listener.shutdown(); listener.server_close(); lifecycle.close(); thread.join()


def test_stream_prefix_cache_reuse():
    listener, wire, lifecycle, thread = _serve(False, prompt_of=_long_turns, prefix_cache=True)
    try:
        status, _, raw, first = stream_request(listener, input='a', max_output_tokens=2)
        assert status == 200, raw
        assert first[-1]['response']['usage']['input_tokens_details']['cached_tokens'] == 0
        status, _, raw, second = stream_request(listener, max_output_tokens=2, input=[
            {'role': 'user', 'content': 'a'}, {'role': 'assistant', 'content': 'hello'},
            {'role': 'user', 'content': 'b'}])
        assert status == 200, raw
        usage = second[-1]['response']['usage']
        assert second[-1]['type'] == 'response.completed'
        assert usage['input_tokens'] == 73 and usage['input_tokens_details']['cached_tokens'] == 72
        assert wire.next == 1
    finally:
        listener.shutdown(); listener.server_close(); lifecycle.close(); thread.join()


def test_stream_capacity_preflight(server):
    listener, wire = server
    wire.capacity_refusal = True
    status, headers, raw, events = stream_request(listener, input='hi', max_output_tokens=2)
    assert status == 413 and headers['Content-Type'] == 'application/json' and not events
    assert set(json.loads(raw)['error']) == {'message', 'type', 'param', 'code'}
    assert not listener.RequestHandlerClass.metrics.live


def test_stream_midflight_wire_error(server):
    from server_parts.orin_shared_wire import WireError
    listener, wire = server
    run = wire.run
    def broken(*args, **kwargs):
        cursor = run(*args, **kwargs)
        respond = cursor.respond
        def fail_after_token(action, timeout):
            if cursor.i:
                raise WireError('test wire failure')
            return respond(action, timeout)
        cursor.respond = fail_after_token
        return cursor
    wire.run = broken
    status, headers, raw, events = stream_request(listener, input='hi', max_output_tokens=8)
    assert status == 200 and headers['Content-Type'] == 'text/event-stream', raw
    assert any(e['type'] == 'response.output_text.delta' for e in events)
    assert events[-1]['type'] == 'response.failed'
    assert events[-1]['response']['status'] == 'failed'
    assert events[-1]['response']['error'] == {'code': 'server_error', 'message': 'Generation failed'}
    assert events[-1]['response']['output'][0]['status'] == 'incomplete'
    assert not any(e['type'] == 'response.completed' for e in events)
    metrics = listener.RequestHandlerClass.metrics
    assert not metrics.live and metrics.totals['errors'] == 1


def test_stream_disconnect_cancels(server):
    listener, wire = server
    wire.next_gate = threading.Event()
    conn = http.client.HTTPConnection(*listener.server_address, timeout=4)
    try:
        conn.request('POST', '/v1/responses', json.dumps({'input': 'hi', 'stream': True, 'max_output_tokens': 8}),
                     {'Authorization': 'Bearer secret'})
        reply = conn.getresponse()
        assert reply.status == 200 and wire.entered.wait(1)
        reply.fp.raw._sock.shutdown(socket.SHUT_RDWR)
        reply.close()
        time.sleep(.12)
        wire.next_gate.set()
        assert wire.cancelled.wait(1)
        metrics = listener.RequestHandlerClass.metrics
        deadline = time.monotonic() + 1
        while metrics.live and time.monotonic() < deadline:
            time.sleep(.01)
        assert not metrics.live and metrics.totals['cancels'] == 1
    finally:
        wire.next_gate.set()
        conn.close()


@pytest.mark.parametrize('body', [
    {}, {'input': 42}, {'input': 42, 'stream': True}, {'input': 'hi', 'stream': 'yes'},
    {'input': 'hi', 'model': 'other'}, {'input': 'hi', 'text': {'format': {'type': 'json_object'}}},
    {'input': 'hi', 'stream': True, 'text': {'format': {'type': 'json_object'}}},
    {'input': 'hi', 'max_output_tokens': -2}, {'input': 'hi', 'temperature': .7},
    {'input': [{'role': 'user', 'content': [{'type': 'input_image', 'image_url': 'data:image/png;base64,AA=='}]}]},
])
def test_bad_requests_use_responses_error_body(server, body):
    listener, wire = server
    status, headers, raw = request(listener, 'POST', '/v1/responses', body)
    error = json.loads(raw)['error']
    assert status == 400 and headers['Content-Type'] == 'application/json'
    assert set(error) == {'message', 'type', 'param', 'code'}
    assert error['type'] == 'invalid_request_error' and not wire.seen


@pytest.mark.parametrize('stream', [False, True])
def test_auth_error_body(server, stream):
    listener, wire = server
    status, _, raw = request(listener, 'POST', '/v1/responses', {'input': 'hi', 'stream': stream}, auth=False)
    assert status == 401
    assert json.loads(raw) == {'error': {'message': 'Unauthorized', 'type': 'authentication_error',
                                         'param': None, 'code': None}}
    assert not wire.seen


@pytest.mark.parametrize('method', ['GET', 'POST', 'DELETE'])
def test_stateless_subroutes_never_query_lifecycle(method):
    def not_ready():
        raise AssertionError('stateless route must not query engine readiness')
    handler = create_handler(object(), model='test-model', render_prompt=lambda m: [1],
                             token_bytes=lambda t: b'', api_key='secret', ready=not_ready)
    listener = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=listener.serve_forever, daemon=True); thread.start()
    try:
        status, _, raw = request(listener, method, '/v1/responses/resp_123', {} if method == 'POST' else None)
        assert status == 404
        assert json.loads(raw) == {'error': {'message': 'this server keeps no responses (stateless); send the whole '
                                                        'conversation to POST /v1/responses',
                                             'type': 'invalid_request_error', 'param': None, 'code': 'not_found'}}
    finally:
        listener.shutdown(); listener.server_close(); thread.join(); handler.metrics.close()


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize(('exception', 'status'), [(Refused('capacity'), 413), (Refused('prefix'), 400),
                                                    (RuntimeError('closed'), 503), (TimeoutError(), 504)])
def test_preflight_errors(exception, status, stream):
    class Failed:
        def run(self, *args, **kwargs):
            raise exception
    handler = create_handler(Failed(), model='test-model', render_prompt=lambda m: [1], token_bytes=lambda t: b'',
                             api_key='secret')
    listener = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=listener.serve_forever, daemon=True); thread.start()
    try:
        actual, headers, result = post(listener, input='hi', stream=stream)
        assert actual == status and headers['Content-Type'] == 'application/json'
        assert set(result['error']) == {'message', 'type', 'param', 'code'}
        assert not handler.metrics.live
    finally:
        listener.shutdown(); listener.server_close(); thread.join(); handler.metrics.close()


@pytest.mark.parametrize('stream', [False, True])
def test_unready_error(stream):
    handler = create_handler(object(), model='test-model', render_prompt=lambda m: [1], token_bytes=lambda t: b'',
                             api_key='secret', ready=lambda: False)
    listener = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=listener.serve_forever, daemon=True); thread.start()
    try:
        status, headers, result = post(listener, input='hi', stream=stream)
        assert status == 503 and headers['Content-Type'] == 'application/json'
        assert result['error']['type'] == 'server_error'
        assert set(result['error']) == {'message', 'type', 'param', 'code'}
    finally:
        listener.shutdown(); listener.server_close(); thread.join(); handler.metrics.close()
