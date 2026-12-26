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

    # A valid request remains explicitly not implemented, and must not run the model.
    status, _, raw = request(listener, 'POST', path, {}, auth=False,
                             headers={'x-api-key': 'secret'})
    assert status == 404
    assert json.loads(raw)['type'] == 'error'
    assert json.loads(raw)['error']['type'] == 'not_found_error'
    conn = http.client.HTTPConnection(*listener.server_address, timeout=4)
    conn.request('POST', path, '{', {'Content-Type': 'application/json', 'x-api-key': 'secret'})
    response = conn.getresponse()
    assert response.status == 400
    assert json.loads(response.read())['error']['type'] == 'invalid_request_error'
    conn.close()
    assert not wire.seen


@pytest.mark.parametrize('path', ['/v1/messages', '/v1/v1/messages/count_tokens'])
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
