"""Bootstrap through real HTTP and binary pipes, with a fake engine and tokenizer."""
import http.client
import json
from dataclasses import replace
from pathlib import Path
import select
import subprocess
import sys

import pytest

from server_parts import orin_shared_bootstrap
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

send('S_READY 1 4 1048576 262144')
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


def _assets(tmp_path):
    engine = tmp_path / 'engine'
    engine.write_text('#!/bin/sh\n')
    engine.chmod(0o755)
    pack = tmp_path / 'pack'
    pack.mkdir()
    names = ['native', 'ple', 'expert-profile', 'chat-template']
    for name in names:
        (tmp_path / name).touch()
    return Assets(engine, pack, *(tmp_path / name for name in names))


def test_bootstrap_checkpoint_command(tmp_path):
    base = _assets(tmp_path)
    closed = base.command()
    assert '--orin-shared-checkpoints' not in closed
    assert '--orin-checkpoint-slots' not in closed
    opened = Assets(base.engine, base.pack, base.native, base.ple, base.expert_profile, base.chat_template,
                    True, 1024, 2, 16).command()
    for part in ('--orin-shared-checkpoints', '--checkpoint-policy', 'adaptive',
                 '--orin-checkpoint-interval', '1024', '--orin-checkpoint-slots', '2',
                 '--orin-checkpoint-min-target', '16'):
        assert part in opened
    idx = opened.index('--orin-checkpoint-slots')
    assert opened[idx + 1] == '2'
    with pytest.raises(ValueError):
        Assets(base.engine, base.pack, base.native, base.ple, base.expert_profile, base.chat_template,
               True, 1024, 1, 16)


def test_sampling_switch_is_opt_in_and_reaches_the_engine_command(tmp_path):
    base = _assets(tmp_path)
    greedy = base.command()
    assert '--orin-shared-sampling' not in greedy
    opened = replace(base, sampling=True).command()
    assert opened == greedy + ['--orin-shared-sampling']
    # The order the engine reads is the order the profile appends: checkpoints, pictures, then the sampling switch.
    both = replace(base, picture_dir=str(tmp_path / 'pictures'), sampling=True).command()
    assert both.index('--orin-shared-sampling') > both.index('--orin-shared-picture-dir')
    with pytest.raises(ValueError, match='invalid Orin serving configuration'):
        replace(base, sampling=1)
    with pytest.raises(ValueError, match='S_BATCH'):
        replace(base, sampling=True, mtp_batch=True)


def test_sampling_switch_alongside_sampled_mtp_batch_is_refused_before_the_engine(tmp_path):
    base = _assets(tmp_path)
    argv = ['--engine', str(base.engine), '--pack', str(base.pack), '--native', str(base.native),
            '--ple', str(base.ple), '--expert-profile', str(base.expert_profile),
            '--chat-template', str(base.chat_template), '--home', str(tmp_path), '--model', 'fake',
            '--port', '0', '--api-key', 'test-only', '--orin-shared-mtp-batch',
            '--mtp-runtime', str(tmp_path / 'mtp'), '--orin-shared-sampling']
    with pytest.raises(SystemExit) as exit_info:
        orin_shared_bootstrap.main(argv)
    assert exit_info.value.code == 2


def test_picture_directory_checks_raw_spelling_before_path_conversion(tmp_path):
    base = _assets(tmp_path)
    raw = str(tmp_path / 'pictures')
    assert replace(base, picture_dir=raw).picture_dir == Path(raw)
    assert replace(base, picture_dir=Path(raw)).picture_dir == Path(raw)
    for invalid in (raw + '/', 'relative', raw + '/' * 513):
        with pytest.raises(ValueError, match='picture directory'):
            replace(base, picture_dir=invalid)

    # Exercise argparse too: converting to Path in the parser would discard the slash first.
    argv = ['--engine', str(base.engine), '--pack', str(base.pack), '--native', str(base.native),
            '--ple', str(base.ple), '--expert-profile', str(base.expert_profile),
            '--chat-template', str(base.chat_template), '--home', str(tmp_path), '--model', 'fake',
            '--port', '0', '--orin-shared-picture-dir', raw + '/',
            '--vision-exe', str(tmp_path / 'reader'), '--vision-mmproj', str(tmp_path / 'mmproj')]
    with pytest.raises(ValueError, match='picture directory'):
        orin_shared_bootstrap.main(argv)


def test_bootstrap_rejects_checkpoint_bounds_without_the_switch(tmp_path):
    argv = ['--engine', str(tmp_path / 'engine'), '--pack', str(tmp_path), '--native', str(tmp_path / 'native'),
            '--ple', str(tmp_path / 'ple'), '--expert-profile', str(tmp_path / 'expert'),
            '--chat-template', str(tmp_path / 'template'), '--home', str(tmp_path), '--model', 'fake',
            '--port', '0', '--api-key', 'test-only', '--orin-checkpoint-slots', '3']
    with pytest.raises(SystemExit) as exit_info:
        orin_shared_bootstrap.main(argv)
    assert exit_info.value.code == 2


@pytest.mark.parametrize('host', ['100.64.0.1', '0.0.0.0', '127.0.0.2', 'localhost'])
def test_nondefault_host_requires_api_key_before_engine_start(tmp_path, monkeypatch, capsys, host):
    monkeypatch.delenv('STRATA_API_KEY', raising=False)
    base = _assets(tmp_path)
    argv = ['--engine', str(base.engine), '--pack', str(base.pack), '--native', str(base.native),
            '--ple', str(base.ple), '--expert-profile', str(base.expert_profile),
            '--chat-template', str(base.chat_template), '--home', str(tmp_path), '--model', 'fake',
            '--host', host]
    with pytest.raises(SystemExit) as exit_info:
        orin_shared_bootstrap.main(argv)
    assert exit_info.value.code == 2
    assert 'requires an API key' in capsys.readouterr().err


def test_listener_passes_explicit_tailscale_ipv4_to_bind(monkeypatch):
    seen = []
    monkeypatch.setattr(orin_shared_bootstrap.ThreadingHTTPServer, '__init__',
                        lambda self, address, handler: seen.append(address))
    orin_shared_bootstrap.OrinListener(11436, object(), host='100.64.0.1')
    assert seen == [('100.64.0.1', 11436)]


@pytest.mark.parametrize('host,with_key', [(None, False), (None, True), ('127.0.0.2', True)])
def test_bootstrap_owned_child_and_loopback_http(tmp_path, monkeypatch, host, with_key):
    if with_key:
        monkeypatch.setenv('STRATA_API_KEY', 'test-only')
    else:
        monkeypatch.delenv('STRATA_API_KEY', raising=False)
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
               *(('--host', host) if host is not None else ()),
               *(part for name in names for part in ('--' + name, str(tmp_path / name)))]
    expected_host = host or '127.0.0.1'
    with subprocess.Popen(command, cwd=terminal, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as server:
        try:
            poll = select.poll()
            poll.register(server.stdout, select.POLLIN)
            assert poll.poll(5000), 'bootstrap did not return readiness'
            ready = server.stdout.readline()
            assert f'ready at http://{expected_host}:' in ready
            port = int(ready.rsplit(':', 1)[1])
            unauthorized = http.client.HTTPConnection(expected_host, port, timeout=3.)
            unauthorized.request('GET', '/v1/models')
            response = unauthorized.getresponse()
            assert response.status == (401 if with_key else 200)
            response.read()
            unauthorized.close()
            conn = http.client.HTTPConnection(expected_host, port, timeout=3.)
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


PEER_SAMPLING = '''#!/usr/bin/python3
import os
from pathlib import Path
import sys
assert sys.argv[1:3] == ['--serve', '--orin-shared-kv']
assert '--orin-shared-sampling' in sys.argv, sys.argv

def send(value):
    print(value, flush=True)

def need(value):
    actual = sys.stdin.readline().rstrip('\\n')
    if actual != value:
        raise RuntimeError(repr((actual, value)))

def run(slot, generation):
    need('S_RUN %d %d 2 4,5' % (slot, generation)); send('S_ACCEPT %d %d' % (slot, generation))
    for _ in range(3):
        send('S_POLL %d %d' % (slot, generation)); need('S_NEXT %d %d' % (slot, generation))
    send('S_T %d %d 6' % (slot, generation)); need('S_NEXT %d %d' % (slot, generation))
    send('S_T %d %d 7' % (slot, generation)); need('S_FINISH %d %d' % (slot, generation))
    send('S_DONE %d %d 2 0 2 4' % (slot, generation))

send('S_READY 1 4 1048576 262144')
# A request that names temperature and a seed: the frame names them in the engine's own order, before that run.
need('S_NEW 0'); send('S_NEW 0 1')
need('S_CFG 0 1 7 0.7 0 1 0 1 0 1 0 0'); send('S_CFG 0 1')
run(0, 1)
need('S_DROP 0 1'); send('S_DROP 0 1')
# A request that names nothing on the same lane: the wire is byte-for-byte the greedy wire it always was, with no
# S_CFG in front of it and nothing sampled for the lease that asked for nothing.
need('S_NEW 0'); send('S_NEW 0 2')
run(0, 2)
need('S_DROP 0 2'); send('S_DROP 0 2')
need('S_QUIT')
Path(os.environ['HOME'], 'quit-confirmed').write_text('quit')
send('S_BYE')
'''


def test_sampling_switch_reaches_the_engine_and_a_named_request_reaches_it_on_the_frame(tmp_path, monkeypatch):
    """HTTP body -> lifecycle -> wire frame, with only the engine stood in."""
    monkeypatch.delenv('STRATA_API_KEY', raising=False)
    monkeypatch.setenv('STRATA_PREFILL_CPU_SHARE', '1')
    engine = tmp_path / 'engine'
    engine.write_text(PEER_SAMPLING)
    engine.chmod(0o755)
    pack = tmp_path / 'pack'
    pack.mkdir()
    names = ['native', 'ple', 'expert-profile', 'chat-template']
    for name in names:
        (tmp_path / name).touch()
    command = [sys.executable, '-c', BOOT, '--engine', str(engine), '--pack', str(pack),
               '--home', str(tmp_path), '--model', 'fake', '--port', '0', '--orin-shared-sampling',
               *(part for name in names for part in ('--' + name, str(tmp_path / name)))]
    terminal = Path(__file__).resolve().parents[1]
    with subprocess.Popen(command, cwd=terminal, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as server:
        try:
            poll = select.poll()
            poll.register(server.stdout, select.POLLIN)
            assert poll.poll(5000), 'bootstrap did not return readiness'
            ready = server.stdout.readline()
            assert 'ready at http://127.0.0.1:' in ready
            port = int(ready.rsplit(':', 1)[1])
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5.)
            try:
                named = json.dumps({'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 2,
                                    'temperature': 0.7, 'seed': 7})
                conn.request('POST', '/v1/chat/completions', named, {'Content-Type': 'application/json'})
                response = conn.getresponse()
                assert response.status == 200, response.read()
                response.read()
                plain = json.dumps({'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 2})
                conn.request('POST', '/v1/chat/completions', plain, {'Content-Type': 'application/json'})
                response = conn.getresponse()
                assert response.status == 200, response.read()
                response.read()
            finally:
                conn.close()
            server.terminate()
            _, error = server.communicate(timeout=8.)
            assert server.returncode == 0, error
            # The peer stopped only after it saw the S_CFG frame it expected, in the order it expected it.
            assert (tmp_path / 'quit-confirmed').read_text() == 'quit'
        finally:
            if server.poll() is None:
                server.kill()
                server.wait(timeout=3.)
