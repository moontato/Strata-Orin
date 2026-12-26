"""Anthropic error envelopes on the shared route; Messages generation is not yet implemented."""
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

    # Generation stays unimplemented; the count route validates its body.
    status, _, raw = request(listener, 'POST', path, {}, auth=False,
                             headers={'x-api-key': 'secret'})
    assert status == (400 if path.endswith('/count_tokens') else 404)
    assert json.loads(raw)['type'] == 'error'
    assert json.loads(raw)['error']['type'] == (
        'invalid_request_error' if path.endswith('/count_tokens') else 'not_found_error')
    conn = http.client.HTTPConnection(*listener.server_address, timeout=4)
    conn.request('POST', path, '{', {'Content-Type': 'application/json', 'x-api-key': 'secret'})
    response = conn.getresponse()
    assert response.status == 400
    assert json.loads(response.read())['error']['type'] == 'invalid_request_error'
    conn.close()
    assert not wire.seen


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
