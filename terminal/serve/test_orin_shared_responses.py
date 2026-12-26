"""Host stand-in coverage for the Orin shared Responses route."""
import json
import threading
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


@pytest.mark.parametrize('body', [
    {}, {'input': 42}, {'input': 'hi', 'stream': True}, {'input': 'hi', 'stream': 'yes'},
    {'input': 'hi', 'model': 'other'}, {'input': 'hi', 'text': {'format': {'type': 'json_object'}}},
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


def test_auth_error_body(server):
    listener, wire = server
    status, _, raw = request(listener, 'POST', '/v1/responses', {'input': 'hi'}, auth=False)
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


@pytest.mark.parametrize(('exception', 'status'), [(Refused('capacity'), 413), (Refused('prefix'), 400),
                                                    (RuntimeError('closed'), 503), (TimeoutError(), 504)])
def test_preflight_errors(exception, status):
    class Failed:
        def run(self, *args, **kwargs):
            raise exception
    handler = create_handler(Failed(), model='test-model', render_prompt=lambda m: [1], token_bytes=lambda t: b'',
                             api_key='secret')
    listener = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=listener.serve_forever, daemon=True); thread.start()
    try:
        actual, _, result = post(listener, input='hi')
        assert actual == status and set(result['error']) == {'message', 'type', 'param', 'code'}
        assert not handler.metrics.live
    finally:
        listener.shutdown(); listener.server_close(); thread.join(); handler.metrics.close()


def test_unready_error():
    handler = create_handler(object(), model='test-model', render_prompt=lambda m: [1], token_bytes=lambda t: b'',
                             api_key='secret', ready=lambda: False)
    listener = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=listener.serve_forever, daemon=True); thread.start()
    try:
        status, _, result = post(listener, input='hi')
        assert status == 503 and result['error']['type'] == 'server_error'
        assert set(result['error']) == {'message', 'type', 'param', 'code'}
    finally:
        listener.shutdown(); listener.server_close(); thread.join(); handler.metrics.close()
