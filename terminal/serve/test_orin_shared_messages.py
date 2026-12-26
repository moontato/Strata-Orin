"""Anthropic Messages, token counting and error envelopes on the shared route."""
import http.client
import json
import threading
from http.server import ThreadingHTTPServer

import pytest

from serve.server_parts.orin_shared_http import create_handler
from serve.test_orin_shared_http import _serve, request


@pytest.fixture
def server():
    server, wire, lifecycle, thread = _serve(False)
    yield server, wire
    server.shutdown()
    server.server_close()
    lifecycle.close()
    thread.join()


@pytest.mark.parametrize('path', [
    '/v1/messages', '/v1/v1/messages',
    '/v1/messages/count_tokens', '/v1/v1/messages/count_tokens',
])
def test_anthropic_errors_before_route_dispatch(server, path):
    listener, wire = server
    status, _, raw = request(listener, 'POST', path, {}, auth=False)
    assert status == 401
    assert json.loads(raw) == {'type': 'error', 'error': {
        'type': 'authentication_error', 'message': 'Unauthorized'}}

    status, _, raw = request(listener, 'POST', path, {'data': 'x' * 2048}, auth=False,
                             headers={'x-api-key': 'secret'})
    assert status == 413
    assert json.loads(raw)['error']['type'] == 'request_too_large'

    status, _, raw = request(listener, 'POST', path, {}, auth=False,
                             headers={'x-api-key': 'secret'})
    assert status == 400
    assert json.loads(raw)['type'] == 'error'
    assert json.loads(raw)['error']['type'] == 'invalid_request_error'
    conn = http.client.HTTPConnection(*listener.server_address, timeout=4)
    conn.request('POST', path, '{', {'Content-Type': 'application/json', 'x-api-key': 'secret'})
    response = conn.getresponse()
    assert response.status == 400
    assert json.loads(response.read())['error']['type'] == 'invalid_request_error'
    conn.close()
    assert not wire.seen


@pytest.mark.parametrize('path', ['/v1/messages', '/v1/v1/messages'])
def test_messages_plain_and_stream_refusal(server, path):
    listener, wire = server
    body = {'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 8,
            'thinking': {'type': 'disabled'}}
    status, _, raw = request(listener, 'POST', path, body, auth=False, headers={'x-api-key': 'secret'})
    assert status == 200, raw
    result = json.loads(raw)
    assert result['type'] == 'message' and result['content'] == [{'type': 'text', 'text': 'hello'}]
    assert result['stop_reason'] == 'end_turn'
    assert result['usage']['cache_read_input_tokens'] == 0
    assert len(wire.seen) == 1
    status, _, raw = request(listener, 'POST', path, {**body, 'stream': True})
    assert status == 400 and json.loads(raw)['error']['message'] == 'Streaming on /v1/messages is not yet enabled'


def test_messages_thinking_and_tool_roundtrip(server):
    listener, wire = server
    wire.tokens = [11, 13, 12]
    wire.token_data.update({11: b'private</think>answer', 13: b''})
    body = {'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 8,
            'thinking': {'type': 'enabled'}}
    status, _, raw = request(listener, 'POST', '/v1/messages', body)
    assert status == 200, raw
    assert json.loads(raw)['content'] == [{'type': 'thinking', 'thinking': 'private', 'signature': ''},
                                          {'type': 'text', 'text': 'answer'}]
    wire.tokens = [11, 13, 14, 12]
    wire.token_data.update({11: b'<tool_ca', 13: b'll>\n<function=weather>\n<parameter=city>\n',
                            14: b'Paris\n</parameter>\n</function>\n</tool_call>'})
    tools = [{'name': 'weather', 'input_schema': {'type': 'object', 'properties': {'city': {'type': 'string'}}}}]
    body = {'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 8,
            'thinking': {'type': 'disabled'}, 'tools': tools}
    status, _, raw = request(listener, 'POST', '/v1/messages', body)
    assert status == 200, raw
    result = json.loads(raw)
    call = next(block for block in result['content'] if block['type'] == 'tool_use')
    assert result['stop_reason'] == 'tool_use' and call['input'] == {'city': 'Paris'}
    body['messages'] += [{'role': 'assistant', 'content': [call]}, {'role': 'user', 'content': [
        {'type': 'tool_result', 'tool_use_id': call['id'], 'content': 'sunny'}]}]
    status, _, raw = request(listener, 'POST', '/v1/messages', body)
    assert status == 200, raw
    assert any(m.get('role') == 'tool' and m['content'] == 'sunny' for m in wire.rendered_messages[-1])


def test_messages_prefix_cache_reuse():
    from serve.test_orin_shared_http import _long_turns
    listener, wire, lifecycle, thread = _serve(False, prompt_of=_long_turns, prefix_cache=True)
    try:
        first = {'messages': [{'role': 'user', 'content': 'a'}], 'max_tokens': 2,
                 'thinking': {'type': 'disabled'}}
        status, _, raw = request(listener, 'POST', '/v1/messages', first)
        assert status == 200, raw
        assert json.loads(raw)['usage']['cache_read_input_tokens'] == 0
        second = {**first, 'messages': first['messages'] + [
            {'role': 'assistant', 'content': 'hello'}, {'role': 'user', 'content': 'b'}]}
        status, _, raw = request(listener, 'POST', '/v1/messages', second)
        assert status == 200, raw
        usage = json.loads(raw)['usage']
        assert usage['cache_read_input_tokens'] == 72
        assert usage['cache_creation_input_tokens'] == 0 and wire.next == 1
    finally:
        listener.shutdown(); listener.server_close(); lifecycle.close(); thread.join()


def test_messages_sampling():
    listener, wire, lifecycle, thread = _serve(True)
    try:
        body = {'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 2,
                'thinking': {'type': 'disabled'}, 'temperature': .7, 'top_p': .8, 'top_k': 20}
        status, _, raw = request(listener, 'POST', '/v1/messages', body)
        assert status == 200, raw
        assert wire.samplings[-1]['temperature'] == .7 and wire.samplings[-1]['top_k'] == 20
    finally:
        listener.shutdown(); listener.server_close(); lifecycle.close(); thread.join()


def test_messages_image():
    from serve.test_orin_shared_picture_lane import _serve as picture_serve, StubStager
    stager = StubStager()
    listener, wire, lifecycle, thread = picture_serve(stager)
    try:
        body = {'messages': [{'role': 'user', 'content': [{'type': 'image', 'source': {
            'type': 'base64', 'media_type': 'image/png', 'data': 'AA=='}}]}], 'max_tokens': 2,
                'thinking': {'type': 'disabled'}}
        status, _, raw = request(listener, 'POST', '/v1/messages', body)
        assert status == 200, raw
        assert stager.seen and any(call[0] == 'attach' for call in wire.calls)
    finally:
        listener.shutdown(); listener.server_close(); lifecycle.close(); thread.join()


@pytest.mark.parametrize('extra', [
    {'max_tokens': 0}, {'stream': 'true'}, {'stop_sequences': ['']},
    {'thinking': {'type': 'enabled', 'budget_tokens': 10}}, {'top_p': .5}, {'tool_choice': {'type': 'any'}},
])
def test_messages_unsupported_or_invalid_controls(server, extra):
    listener, wire = server
    body = {'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 2, **extra}
    status, _, raw = request(listener, 'POST', '/v1/messages', body)
    assert status == 400 and json.loads(raw)['error']['type'] == 'invalid_request_error'
    assert wire.seen == []


@pytest.mark.parametrize(('reason', 'expected'), [('capacity', 413), ('prefix', 409), ('invalid_request', 400),
                                                 ('closed', 503)])
def test_messages_preflight_errors_do_not_leave_metrics_live(reason, expected):
    from serve.server_parts.orin_shared_wire import Refused
    class FailedLifecycle:
        def run(self, *args, **kwargs):
            if reason == 'closed':
                raise RuntimeError('engine closed')
            raise Refused(reason)
    handler = create_handler(FailedLifecycle(), model='test-model', render_prompt=lambda m: [1],
                             token_bytes=lambda t: b'', api_key='secret')
    listener = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=listener.serve_forever, daemon=True); thread.start()
    try:
        body = {'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 1}
        status, _, raw = request(listener, 'POST', '/v1/messages', body)
        assert status == expected and json.loads(raw)['type'] == 'error'
        assert not handler.metrics.live
    finally:
        listener.shutdown(); listener.server_close(); thread.join(); handler.metrics.close()


def test_messages_prompt_capacity_refused_without_engine():
    from serve.server_parts.orin_shared_lifecycle import OWNER_CELLS
    handler = create_handler(object(), model='test-model', render_prompt=lambda m: [1] * OWNER_CELLS,
                             token_bytes=lambda t: b'', api_key='secret')
    listener = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=listener.serve_forever, daemon=True); thread.start()
    try:
        status, _, raw = request(listener, 'POST', '/v1/messages', {
            'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 1})
        assert status == 413 and json.loads(raw)['type'] == 'error'
        assert not handler.metrics.live
    finally:
        listener.shutdown(); listener.server_close(); thread.join(); handler.metrics.close()


def test_messages_stop_sequence(server):
    listener, _ = server
    body = {'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 8,
            'thinking': {'type': 'disabled'}, 'stop_sequences': ['ll']}
    status, _, raw = request(listener, 'POST', '/v1/messages', body)
    assert status == 200, raw
    result = json.loads(raw)
    assert result['content'] == [{'type': 'text', 'text': 'he'}]
    assert result['stop_reason'] == 'stop_sequence' and result['stop_sequence'] == 'll'


@pytest.mark.parametrize('path', ['/v1/messages/count_tokens', '/v1/v1/messages/count_tokens'])
def test_count_tokens_without_engine_run(server, path):
    listener, wire = server
    body = {'model': 'test-model', 'messages': [{'role': 'user', 'content': 'hi'}]}
    status, _, raw = request(listener, 'POST', path, body, auth=False, headers={'x-api-key': 'secret'})
    assert status == 200 and json.loads(raw) == {'input_tokens': 2}
    assert wire.render_modes[-1] is True
    assert wire.seen == [] and wire.live == set() and wire.next == 0

    body.update(system='system instruction', thinking={'type': 'disabled'}, tools=[{
        'name': 'lookup', 'description': 'look up',
        'input_schema': {'type': 'object', 'properties': {}}}])
    status, _, raw = request(listener, 'POST', path, body)
    assert status == 200 and json.loads(raw) == {'input_tokens': 2}
    assert wire.render_modes[-1] is False
    assert wire.rendered_messages[-1][0] == {'role': 'system', 'content': 'system instruction'}
    assert wire.rendered_tools[-1] == [{'name': 'lookup', 'description': 'look up',
                                        'parameters': {'type': 'object', 'properties': {}}}]
    assert wire.seen == [] and wire.live == set() and wire.next == 0


def test_count_tokens_with_picture_stager():
    seen = []

    def stage(messages, *, enable_thinking=False, tools=None):
        seen.append((messages, enable_thinking, tools))
        return [1, 2, 3, 4], [('picture', 2, 2)]

    # object() has no lifecycle methods: any attempt to use a slot makes the request fail.
    def engine_ready():
        raise AssertionError('token counting must not query engine readiness')

    handler = create_handler(object(), model='test-model', render_prompt=lambda messages: [1],
                             token_bytes=lambda token: b'', picture_stager=stage, api_key='secret',
                             ready=engine_ready)
    listener = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=listener.serve_forever, daemon=True)
    thread.start()
    try:
        body = {'messages': [{'role': 'user', 'content': [
            {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': 'AA=='}}]}]}
        status, _, raw = request(listener, 'POST', '/v1/messages/count_tokens', body)
        assert status == 200 and json.loads(raw) == {'input_tokens': 4}
        assert seen[0][1] is True
        assert seen[0][0][0]['content'][0] == {
            'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA=='}}
    finally:
        listener.shutdown()
        listener.server_close()
        thread.join()


def test_count_tokens_with_real_staging_adapter(tmp_path):
    from serve.test_orin_shared_picture_lane import _stager

    stage, _root, vision = _stager(tmp_path, grids=((2, 2),))
    handler = create_handler(object(), model='test-model', render_prompt=lambda messages: [1],
                             token_bytes=lambda token: b'', picture_stager=stage, api_key='secret')
    listener = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=listener.serve_forever, daemon=True)
    thread.start()
    try:
        body = {'messages': [{'role': 'user', 'content': [
            {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': 'AA=='}}]}]}
        status, _, raw = request(listener, 'POST', '/v1/messages/count_tokens', body)
        assert status == 200 and json.loads(raw)['input_tokens'] > 4
        assert vision.calls == [['data:image/png;base64,AA==']]
    finally:
        listener.shutdown()
        listener.server_close()
        thread.join()


@pytest.mark.parametrize('body', [
    {}, {'messages': []}, {'messages': 'no'}, {'messages': [{}]},
    {'messages': [{'role': 'user', 'content': 42}]}, {'messages': [{'role': 'user', 'content': None}]},
    {'model': 'other', 'messages': [{'role': 'user', 'content': 'hi'}]},
    {'messages': [{'role': 'user', 'content': [{'type': 'image', 'source': {
        'type': 'base64', 'media_type': 'image/png', 'data': 'AA=='}}]}]},
])
def test_count_tokens_invalid_is_anthropic_error(server, body):
    listener, wire = server
    status, _, raw = request(listener, 'POST', '/v1/messages/count_tokens', body)
    assert status == 400
    assert json.loads(raw)['type'] == 'error'
    assert json.loads(raw)['error']['type'] == 'invalid_request_error'
    assert wire.seen == [] and wire.live == set() and wire.next == 0


@pytest.mark.parametrize('path', ['/v1/messages', '/v1/v1/messages'])
def test_unavailable_has_anthropic_error(path):
    handler = create_handler(object(), model='test-model', render_prompt=lambda m: [1],
                             token_bytes=lambda t: b'', api_key='secret', ready=lambda: False)
    listener = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=listener.serve_forever, daemon=True)
    thread.start()
    try:
        status, _, raw = request(listener, 'POST', path, {}, auth=False, headers={'x-api-key': 'secret'})
        assert status == 503
        assert json.loads(raw) == {'type': 'error', 'error': {
            'type': 'server_error', 'message': 'Engine unavailable'}}
    finally:
        listener.shutdown()
        listener.server_close()
        thread.join()
