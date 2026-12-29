"""Public Monitor files and read-only capability metadata on the shared HTTP listener."""
import json
from pathlib import Path

import pytest

from serve.test_orin_shared_http import _serve, request


WEB = Path(__file__).resolve().parent / 'web'
DIALECTS = ['/v1/chat/completions', '/v1/messages', '/v1/responses']
STRUCTURED = {'formats': ['json_object', 'json_schema'], 'method': 'prompt_and_validate',
              'constrained_decoding': False, 'stream_buffered': True,
              'schema_validation': 'jsonschema_if_available_else_object_only'}


@pytest.fixture(scope='module')
def server():
    listener, wire, lifecycle, thread = _serve(False)
    yield listener
    listener.shutdown(); listener.server_close(); lifecycle.close(); thread.join()


def get(server, path, auth=False):
    return request(server, 'GET', path, auth=auth)


def test_root_is_upstream_html_public_with_api_key(server):
    status, headers, raw = get(server, '/?v=1')
    assert status == 200 and headers['Content-Type'] == 'text/html; charset=utf-8'
    assert headers['Content-Security-Policy'] == "frame-src 'none'"
    assert 'Cache-Control' not in headers
    assert int(headers['Content-Length']) == len(raw)
    assert raw == (WEB / 'index.html').read_bytes()


@pytest.mark.parametrize(('pattern', 'prefix', 'mime', 'cache'), [
    ('*.js', '/web/', 'text/javascript; charset=utf-8', 'no-cache'),
    ('*.css', '/web/', 'text/css; charset=utf-8', 'no-cache'),
    ('*.svg', '/web/', 'image/svg+xml', 'no-cache'),
    ('locales/*.json', '/web/', 'application/json; charset=utf-8', 'no-cache'),
    ('vendor/katex/dist/*.js', '/web/', 'text/javascript; charset=utf-8', 'no-cache'),
    ('vendor/katex/dist/*.css', '/web/', 'text/css; charset=utf-8', 'no-cache'),
    ('vendor/katex/dist/fonts/*.woff2', '/web/', 'font/woff2', 'no-cache'),
    ('fonts/*.woff2', '/', 'font/woff2', 'max-age=86400'),
])
def test_static_assets_are_public_with_upstream_types_and_cache(server, pattern, prefix, mime, cache):
    files = sorted(WEB.glob(pattern))
    assert files, pattern
    file = files[0]
    path = prefix + file.relative_to(WEB).as_posix()
    status, headers, raw = get(server, path + '?cache-bust=1')
    assert status == 200 and headers['Content-Type'] == mime
    assert headers['Cache-Control'] == cache and raw == file.read_bytes()
    assert int(headers['Content-Length']) == len(raw)


@pytest.mark.parametrize('path', [
    '/web/../server.py', '/web/../index.html', '/web/locales/../../server.py',
    '/fonts/../index.html', '/web/%2e%2e/server.py', '/web/locales/%2e%2e/server.py',
    '/web/locales/en.json/../en.json', '/web/vendor/katex/../../server.py',
    '/web/vendor/katex/%2e%2e/dist/katex.min.js', '/web/vendor/katex/PROVENANCE.json',
    '/web/index.html', '/web/fonts/outfit-latin-wght.woff2', '/fonts/OFL.txt',
    '/web/locales/en.js', '/web/app.js/extra', '/web/no-such-file.js', '/fonts/no-such-file.woff2',
    '/web/..%2fserver.py', '/web/%5cserver.js', '/web/a:b.js', '/web/', '/fonts/',
])
def test_missing_traversal_and_disallowed_types_return_json_404_without_auth(server, path):
    status, headers, raw = get(server, path)
    assert status == 404, (path, status, raw)
    assert headers['Content-Type'] == 'application/json'
    assert 'error' in json.loads(raw)


def test_static_symlinks_cannot_escape_their_public_subtree(server, tmp_path, monkeypatch):
    from server_parts import orin_shared_web
    web = tmp_path / 'web'
    for folder in (web, web / 'fonts', web / 'locales', web / 'vendor' / 'katex'):
        folder.mkdir(parents=True, exist_ok=True)
    for filename in ('secret.js', 'secret.woff2', 'secret.json'):
        (tmp_path / filename).write_text('outside')
    (web / 'app.js').symlink_to(tmp_path / 'secret.js')
    (web / 'fonts' / 'font.woff2').symlink_to(tmp_path / 'secret.woff2')
    (web / 'locales' / 'en.json').symlink_to(tmp_path / 'secret.json')
    monkeypatch.setattr(orin_shared_web, 'WEB', web)
    for path in ('/web/app.js', '/fonts/font.woff2', '/web/locales/en.json'):
        status, headers, raw = get(server, path)
        assert status == 404 and headers['Content-Type'] == 'application/json', (path, raw)


@pytest.mark.parametrize('path', ['/v1/status', '/metrics', '/props'])
def test_capabilities_are_consistent_and_api_still_requires_auth(server, path):
    assert get(server, path)[0] == 401
    status, _, raw = get(server, path, auth=True)
    assert status == 200
    body = json.loads(raw)
    assert body['dialects'] == DIALECTS
    assert body['structured_output'] == STRUCTURED


def test_unknown_api_paths_still_require_credentials(server):
    assert get(server, '/v1/no-such-path')[0] == 401
    assert get(server, '/v1/no-such-path', auth=True)[0] == 404
