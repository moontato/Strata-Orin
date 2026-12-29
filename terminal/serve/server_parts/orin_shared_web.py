"""Public, read-only Monitor assets for the Orin shared HTTP listener."""
from pathlib import Path

from serve.webfiles import subtree_file as web_subtree_file

# The same ROOT / 'serve' / 'web' tree used by serve.server.
ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / 'serve' / 'web'
_TYPES = {'.css': 'text/css; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.svg': 'image/svg+xml'}


def _inside(file, directory):
    """Resolve symlinks as well as names: an asset must remain in its own served directory."""
    try:
        resolved = file.resolve(strict=True)
        return resolved if resolved.is_relative_to(directory.resolve()) and resolved.is_file() else None
    except (OSError, RuntimeError, ValueError):
        return None


def serve_static(handler, path):
    """Serve an upstream static route without API credentials; return False for non-static routes."""
    headers = []
    if path == '/':
        from serve.server_parts.engines import PAGE_CSP
        file, directory, mime = WEB / 'index.html', WEB, 'text/html; charset=utf-8'
        headers.append(('Content-Security-Policy', PAGE_CSP))
    elif path.startswith('/fonts/'):
        name = path[len('/fonts/'):]
        if any(c in name for c in ('/', '\\', '%', ':', '\0')) or '..' in name or not name.endswith('.woff2'):
            handler._error(404, 'Not found')
            return True
        directory = WEB / 'fonts'
        file, mime = directory / name, 'font/woff2'
        headers.append(('Cache-Control', 'max-age=86400'))
    elif path.startswith(('/web/locales/', '/web/vendor/')):
        sub = web_subtree_file(path, WEB)
        if sub is None:
            handler._error(404, 'Not found')
            return True
        file, mime = sub
        directory = WEB / 'locales' if path.startswith('/web/locales/') else WEB / 'vendor' / 'katex'
        headers.append(('Cache-Control', 'no-cache'))
    elif path.startswith('/web/'):
        name = path[len('/web/'):]
        mime = _TYPES.get(Path(name).suffix)
        if any(c in name for c in ('/', '\\', '%', ':', '\0')) or '..' in name or mime is None:
            handler._error(404, 'Not found')
            return True
        file, directory = WEB / name, WEB
        headers.append(('Cache-Control', 'no-cache'))
    else:
        return False
    file = _inside(file, directory)
    try:
        if file is None:
            raise OSError('not a public asset')
        body = file.read_bytes()
    except OSError:
        handler._error(404, 'Not found')
        return True
    handler._start(200, mime, [*headers, ('Content-Length', str(len(body)))])
    handler.wfile.write(body)
    return True
