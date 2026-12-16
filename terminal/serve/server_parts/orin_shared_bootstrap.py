"""Closed launch inputs for the opt-in Orin shared-KV HTTP server."""
import argparse
from dataclasses import dataclass
from http.server import ThreadingHTTPServer
from pathlib import Path
import os
import signal
import subprocess
import sys
import threading

from .orin_shared_http import create_handler
from .orin_shared_lifecycle import Lifecycle
from .orin_shared_wire import Client, WireError


@dataclass(frozen=True)
class Assets:
    engine: Path
    pack: Path
    native: Path
    ple: Path
    expert_profile: Path
    chat_template: Path

    def command(self):
        if not os.access(self.engine, os.X_OK) or not self.engine.is_file():
            raise ValueError('the Orin engine must be an existing executable')
        if not self.pack.is_dir():
            raise ValueError('the Orin pack must be an existing directory')
        if not all(x.is_file() for x in (self.native, self.ple, self.expert_profile, self.chat_template)):
            raise ValueError('the native model, PLE, expert profile and chat template must be existing files')
        engine, pack, native, ple, expert = (str(p.resolve(strict=True)) for p in
                                              (self.engine, self.pack, self.native, self.ple, self.expert_profile))
        return [engine, '--serve', '--orin-shared-kv', '--pack', pack, '--native', native,
                '--native-dense-gguf', native, '--ple-gguf', ple, '--expert-profile', expert,
                '--expert-cache-zero', '--no-prefill-borrow', '--max-context', '262144', '--kv', 'int8',
                '--spec', '2', '--prefill', '1024', '--temperature', '0', '--pcie-mode', 'direct',
                '--pcie-frac', '1', '--adapt-swaps', '0', '--suffix-draft', '0', '--lookup-chain', '0',
                '--vram-reserve-mib', '8192', '--prompt-cache', '0', '--conversation-cache-mib', '0',
                '--conversation-cache-slots', '0']


def engine_environment(home: Path, library_dirs=()):
    # No implicit STRATA_*, CUDA_, allocator, loader-preload, or API key overrides.
    env = {'PATH': '/usr/bin:/bin', 'LC_ALL': 'C', 'HOME': str(home.resolve(strict=True)),
           'STRATA_MEM_ADMIT': 'strict', 'STRATA_PREFILL_CPU_SHARE': '0', 'STRATA_MEM_RESERVE_GIB': '8'}
    paths = [str(p.resolve(strict=True)) for p in library_dirs]
    if any(':' in p or not Path(p).is_dir() for p in paths):
        raise ValueError('invalid engine library directory')
    if paths:
        env['LD_LIBRARY_PATH'] = ':'.join(paths)
    return env


def text_binding(assets):
    # Always take vocabulary and merges from the local native GGUF used by the
    # engine, not from another tokenizer with the same number of tokens.
    from strata_tokenizer import Tokenizer
    from serve.frontend import ChatTemplate, literal_tags, mark_think_literals, unmark_think_literals
    from serve.server_parts.end_tokens import end_token_ids

    tokenizer = Tokenizer.from_gguf(assets.native)
    tokenizer.PIECE_CACHE_MAX = 0  # no cross-request text piece retention in this mode
    template = ChatTemplate(assets.chat_template)
    tags = literal_tags(tokenizer.control_tokens)
    end_ids = end_token_ids(tokenizer)
    model_end = tokenizer.special_ids.get('tokenizer.ggml.eos_token_id')
    if model_end is not None:
        end_ids.add(model_end)
    end_ids = frozenset(end_ids)
    if not end_ids or any(not 0 <= token < len(tokenizer.tokens) for token in end_ids):
        raise ValueError('could not identify the loaded tokenizer end tokens')

    def render_prompt(messages):
        marked, _, changed = mark_think_literals(messages, None, tags)
        rendered = template.render(marked, enable_thinking=False)
        if changed:
            rendered, plain = unmark_think_literals(rendered, tags)
            return tokenizer.encode(rendered, parse_special=True, plain=plain)
        return tokenizer.encode(rendered, parse_special=True)

    return len(tokenizer.tokens), render_prompt, tokenizer.token_bytes, end_ids


class OrinListener(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 16
    allow_reuse_address = False

    def __init__(self, port, handler):
        self._requests = threading.BoundedSemaphore(16)
        super().__init__(('127.0.0.1', port), handler)
        self.timeout = .2

    def process_request(self, request, client_address):
        if not self._requests.acquire(blocking=False):
            try:
                request.settimeout(.1)
                request.sendall(b'HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 0\r\n\r\n')
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._requests.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._requests.release()


def main(argv, *, lifecycle_event=None, interrupt_exit_code=0):
    parser = argparse.ArgumentParser(description='Run the opt-in, loopback-only Orin shared-KV OpenAI chat server.',
                                     allow_abbrev=False)
    for name in ('engine', 'pack', 'native', 'ple', 'expert-profile', 'chat-template', 'home'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--library-dir', type=Path, action='append', default=[])
    parser.add_argument('--model', required=True)
    parser.add_argument('--port', type=int, default=8095)
    parser.add_argument('--api-key', default=os.environ.get('STRATA_API_KEY', ''))
    args = parser.parse_args(argv)
    if sys.platform != 'linux' or not 0 <= args.port <= 65535 or not args.model or not args.api_key.isascii():
        parser.error('Orin serving requires Linux, a valid port and model name, and an ASCII API key if supplied')
    assets = Assets(args.engine, args.pack, args.native, args.ple, args.expert_profile, args.chat_template)
    stop = threading.Event()
    previous = {}
    process = client = lifecycle = None
    result = 1

    def terminate(_sig, _frame):
        stop.set()
        if lifecycle is None and client is not None:
            client.abort()  # unblock startup negotiation; no accepted sessions exist

    try:
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous[sig] = signal.signal(sig, terminate)
        command = assets.command()
        env = engine_environment(args.home, args.library_dir)
        vocab, render, token_bytes, end_ids = text_binding(assets)
        if stop.is_set():
            raise InterruptedError
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, cwd=args.home)
        client = Client(process, vocab_size=vocab)
        if stop.is_set():
            raise InterruptedError
        client.ready(timeout=1200.)
        if stop.is_set():
            raise InterruptedError
        lifecycle = Lifecycle(client, queue_limit=16, io_timeout=120.)

        def ready():
            return process.poll() is None and lifecycle.available()

        handler = create_handler(lifecycle, model=args.model, render_prompt=render,
                                 token_bytes=token_bytes, eos_ids=end_ids, api_key=args.api_key, ready=ready)
        with OrinListener(args.port, handler) as listener:
            port = listener.server_address[1]
            print(f'[strata] Orin shared serving ready at http://127.0.0.1:{port}', flush=True)
            if lifecycle_event is not None:
                try:
                    lifecycle_event('ready', {'host': '127.0.0.1', 'port': port, 'model': args.model})
                except (OSError, ValueError):
                    pass
            while not stop.is_set() and ready():
                listener.handle_request()
            if not stop.is_set():
                raise WireError('shared engine exited; no automatic restart')
        result = interrupt_exit_code
    except (OSError, RuntimeError, ValueError) as exc:
        if stop.is_set() and lifecycle is None:
            result = interrupt_exit_code
        else:
            print(f'[strata] Orin shared serving: {exc}', file=sys.stderr, flush=True)
    finally:
        try:
            if lifecycle is not None:
                lifecycle.close()
            elif client is not None:
                client.close()
            elif process is not None:
                process.kill()
                process.wait(timeout=2.)
        except (OSError, RuntimeError, subprocess.TimeoutExpired):
            result = 1
            print('[strata] Orin shared client cleanup was not confirmed', file=sys.stderr, flush=True)
        finally:
            for sig, old in previous.items():
                signal.signal(sig, old)
    return result
