"""Opt-in stdlib HTTP adapter for an already-ready Orin Lifecycle."""
import codecs
import json
import secrets
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler

from server_parts.orin_shared_lifecycle import Closed
from server_parts.orin_shared_wire import Refused, WireError


_ALLOWED = {"model", "messages", "stream", "temperature", "max_tokens"}


def create_handler(lifecycle, *, model, render_prompt, token_bytes, eos_ids=(), api_key=None,
                   decoder_factory=None, request_timeout=30.0, body_limit=1024 * 1024):
    """Return a BaseHTTPRequestHandler class; caller owns the listener/lifecycle.

    render_prompt(messages) returns lifecycle prompt tokens. token_bytes(token_id)
    returns bytes and eos_ids identifies ordinary stop tokens. A fresh incremental
    decoder is created per request. Leases are opt-in via /v1/orin/leases.
    """
    if not isinstance(model, str) or not model:
        raise ValueError("model required")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "OrinSharedHTTP/1"

        def log_message(self, fmt, *args):
            # Never log headers, request bodies, or lease credentials.
            return

        def _json(self, status, value, headers=None):
            data = json.dumps(value, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            for key, val in (headers or {}).items():
                self.send_header(key, val)
            self.end_headers()
            self.wfile.write(data)
            self.close_connection = True

        def _error(self, status, message, kind="invalid_request_error"):
            self._json(status, {"error": {"message": message, "type": kind}})

        def _body(self):
            length = self.headers.get("Content-Length")
            if length is None or not length.isascii() or not length.isdigit() or len(length) > 10:
                raise ValueError("invalid Content-Length")
            n = int(length)
            if n > body_limit:
                raise OverflowError
            raw = self.rfile.read(n)
            if len(raw) != n:
                raise ValueError("incomplete request body")
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError("JSON object required")
            return value

        def _authorized(self):
            if api_key is None:
                return True
            return secrets.compare_digest(self.headers.get("Authorization", ""), "Bearer " + api_key)

        def do_GET(self):
            if self.path == "/v1/models":
                self._json(200, {"object": "list", "data": [{"id": model, "object": "model", "owned_by": "strata"}]})
            elif self.path in ("/health", "/ready", "/v1/health"):
                self._json(200, {"status": "ready", "model": model})
            else:
                self._error(404, "Not found", "not_found_error")

        def do_POST(self):
            if not self._authorized():
                return self._error(401, "Unauthorized", "authentication_error")
            try:
                body = self._body()
            except OverflowError:
                return self._error(413, "Request body too large")
            except Exception:
                return self._error(400, "Invalid JSON request")
            if self.path in ("/v1/orin/leases", "/v1/orin/leases/reset", "/v1/orin/leases/drop"):
                return self._lease_route(body)
            if self.path != "/v1/chat/completions":
                return self._error(404, "Not found", "not_found_error")
            self._chat(body)

        def _lease_route(self, body):
            if self.path == "/v1/orin/leases":
                if body:
                    return self._error(400, "Unexpected fields")
                try:
                    lease = lifecycle.create(timeout=request_timeout)
                except Exception:
                    return self._error(503, "Lease creation failed", "server_error")
                return self._json(201, {"lease": lease})
            lease = body.get("lease")
            if not isinstance(lease, str) or not lease or len(body) != 1:
                return self._error(400, "Invalid lease request")
            try:
                if self.path.endswith("/reset"):
                    fresh = lifecycle.reset(lease, timeout=request_timeout)
                    return self._json(200, {"lease": fresh})
                lifecycle.drop(lease, timeout=request_timeout)
                return self._json(200, {"deleted": True})
            except ValueError:
                return self._error(404, "Invalid lease", "not_found_error")
            except Exception:
                return self._error(503, "Lease operation failed", "server_error")

        def _chat(self, body):
            if set(body) - _ALLOWED:
                return self._error(400, "Unsupported chat request field")
            if body.get("model", model) != model:
                return self._error(404, "Unknown model", "not_found_error")
            if body.get("stream", False) not in (True, False):
                return self._error(400, "stream must be boolean")
            if body.get("temperature", 0) not in (0, 0.0):
                return self._error(400, "Only temperature 0 is supported")
            msgs = body.get("messages")
            if not isinstance(msgs, list) or not msgs:
                return self._error(400, "messages must be a non-empty array")
            for msg in msgs:
                if (not isinstance(msg, dict) or set(msg) != {"role", "content"}
                        or msg.get("role") not in ("system", "user", "assistant")
                        or not isinstance(msg.get("content"), str)):
                    return self._error(400, "Only text chat messages are supported")
            max_new = body.get("max_tokens", 256)
            if type(max_new) is not int or not 1 <= max_new <= 8192:
                return self._error(400, "Invalid max_tokens")
            try:
                prompt = render_prompt(msgs)
                if not isinstance(prompt, (list, tuple)) or not prompt:
                    raise ValueError
            except Exception:
                return self._error(400, "Could not render prompt")
            cancel = threading.Event()
            try:
                session = lifecycle.run(None, prompt, max_new, timeout=request_timeout, cancel=cancel)
            except Refused:
                return self._error(400, "Request refused by engine")
            except (TimeoutError, RuntimeError, Closed, WireError):
                return self._error(503, "Engine unavailable", "server_error")
            stream = body.get("stream", False)
            ident, created = "chatcmpl-" + uuid.uuid4().hex, int(time.time())
            content = []
            try:
                decoder = (decoder_factory or (lambda: codecs.getincrementaldecoder("utf-8")(errors="replace")))()
                with session:
                    event = session.event()
                    while True:
                        if event.kind == "poll":
                            event = session.respond("next")
                            continue
                        if event.kind == "token":
                            eos = event.token in eos_ids
                            raw = token_bytes(event.token)
                            if not isinstance(raw, bytes):
                                raise ValueError("token_bytes must return bytes")
                            text = decoder.decode(raw, final=eos)
                            if text:
                                if stream:
                                    if not self._sse(ident, created, text):
                                        cancel.set()
                                        return
                                else:
                                    content.append(text)
                            event = session.respond("finish" if eos else "next")
                            if event.kind == "done":
                                break
                            continue
                        if event.kind == "done":
                            break
                        raise RuntimeError("unexpected lifecycle event")
                if stream:
                    self.wfile.write(b"data: [DONE]\\n\\n")
                    self.wfile.flush()
                    self.close_connection = True
                else:
                    self._json(200, {"id": ident, "object": "chat.completion", "created": created,
                                     "model": model, "choices": [{"index": 0,
                                     "message": {"role": "assistant", "content": "".join(content)},
                                     "finish_reason": "stop"}],
                                     "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(content),
                                               "total_tokens": len(prompt) + len(content)}})
            except (BrokenPipeError, ConnectionResetError, OSError):
                cancel.set()
            except Exception:
                cancel.set()
                if not stream:
                    self._error(500, "Generation failed", "server_error")

        def _sse(self, ident, created, text):
            try:
                if not getattr(self, "_sse_started", False):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self._sse_started = True
                chunk = {"id": ident, "object": "chat.completion.chunk", "created": created,
                         "model": model, "choices": [{"index": 0, "delta": {"content": text},
                         "finish_reason": None}]}
                self.wfile.write(("data: " + json.dumps(chunk, separators=(",", ":")) + "\n\n").encode())
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

    return Handler
