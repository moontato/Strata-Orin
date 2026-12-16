"""Bootstrap through real HTTP and binary pipes, with a fake engine and tokenizer."""
import http.client
import json
from pathlib import Path
import select
import subprocess
import sys

from server_parts.orin_shared_bootstrap import Assets, engine_environment


PEER = '''#!/usr/bin/python3
import os
from pathlib import Path
import sys
assert sys.argv[1:3] == ['--serve', '--orin-shared-kv']
assert os.environ['STRATA_MEM_ADMIT'] == 'strict'
assert os.environ['STRATA_PREFILL_CPU_SHARE'] == '0'
assert 'STRATA_API_KEY' not in os.environ

def send(value):
    print(value, flush=True)

def need(value):
    actual = sys.stdin.readline().rstrip('\\n')
    if actual != value:
        raise RuntimeError(repr((actual, value)))

send('S_READY 1 4 524288 262144')
need('S_NEW 0'); send('S_NEW 0 1')
need('S_RUN 0 1 2 4,5'); send('S_ACCEPT 0 1')
for _ in range(3):
    send('S_POLL 0 1'); need('S_NEXT 0 1')
send('S_T 0 1 6'); need('S_NEXT 0 1')
send('S_T 0 1 7'); need('S_FINISH 0 1')
send('S_DONE 0 1 2 0 2 4')
need('S_DROP 0 1'); send('S_DROP 0 1')
need('S_QUIT')
Path(os.environ['HOME'], 'quit-confirmed').write_text('quit')
send('S_BYE')
'''

BOOT = '''
import sys
from serve.server_parts import orin_shared_bootstrap as boot
boot.text_binding = lambda assets: (8, lambda messages: [4, 5], lambda token: b"hello", {7}, None)
raise SystemExit(boot.main(sys.argv[1:]))
'''


def test_bootstrap_owned_child_and_loopback_http(tmp_path, monkeypatch):
    monkeypatch.setenv('STRATA_API_KEY', 'test-only')
    monkeypatch.setenv('STRATA_PREFILL_CPU_SHARE', '1')
    engine = tmp_path / 'engine'
    engine.write_text(PEER)
    engine.chmod(0o755)
    pack = tmp_path / 'pack'
    pack.mkdir()
    names = ['native', 'ple', 'expert-profile', 'chat-template']
    for name in names:
        (tmp_path / name).touch()
    assets = Assets(engine, pack, *(tmp_path / name for name in names))
    assert assets.command()[:3] == [str(engine), '--serve', '--orin-shared-kv']
    assert 'STRATA_API_KEY' not in engine_environment(tmp_path)
    terminal = Path(__file__).resolve().parents[1]
    command = [sys.executable, '-c', BOOT, '--engine', str(engine), '--pack', str(pack),
               '--home', str(tmp_path), '--model', 'fake', '--port', '0',
               *(part for name in names for part in ('--' + name, str(tmp_path / name)))]
    with subprocess.Popen(command, cwd=terminal, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as server:
        try:
            poll = select.poll()
            poll.register(server.stdout, select.POLLIN)
            assert poll.poll(5000), 'bootstrap did not return readiness'
            ready = server.stdout.readline()
            assert 'ready at http://127.0.0.1:' in ready
            port = int(ready.rsplit(':', 1)[1])
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=3.)
            try:
                body = json.dumps({'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 2, 'stream': True})
                conn.request('POST', '/v1/chat/completions', body, {'Authorization': 'Bearer test-only'})
                response = conn.getresponse()
                output = response.read()
                assert (response.status, response.headers['Content-Type']) == (200, 'text/event-stream')
                assert b'"content":"hello"' in output and output.endswith(b'data: [DONE]\n\n')
            finally:
                conn.close()
            server.terminate()  # send only to the owned server, not the child/group
            _, error = server.communicate(timeout=5.)
            assert server.returncode == 0, error
            assert (tmp_path / 'quit-confirmed').read_text() == 'quit'
        finally:
            if server.poll() is None:
                server.kill()
                server.wait(timeout=3.)
