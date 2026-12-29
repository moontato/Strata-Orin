"""Bootstrap through real HTTP and binary pipes, with a fake engine and tokenizer."""
import http.client
import json
from dataclasses import replace
import io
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


def test_server_entrypoint_forwards_serial_mtp_arguments(monkeypatch):
    from serve import server
    from serve.server_parts import orin_shared_bootstrap as routed_bootstrap
    seen = []
    def fake_main(argv, **kwargs):
        seen.append((argv, kwargs))
        return 17
    monkeypatch.setattr(routed_bootstrap, 'main', fake_main)
    assert server._main(['--orin-shared-kv', '--mtp-runtime', '/model/mtp', '--spec', '4']) == 17
    assert seen[0][0] == ['--mtp-runtime', '/model/mtp', '--spec', '4']


def test_no_mtp_argv_matches_original_closed_profile(tmp_path):
    base = _assets(tmp_path)
    assert base.command() == [
        str(base.engine.resolve()), '--serve', '--orin-shared-kv', '--pack', str(base.pack.resolve()),
        '--native', str(base.native.resolve()), '--native-dense-gguf', str(base.native.resolve()),
        '--ple-gguf', str(base.ple.resolve()), '--expert-profile', str(base.expert_profile.resolve()),
        '--expert-cache-zero', '--no-prefill-borrow', '--max-context', '262144', '--kv', 'int8',
        '--spec', '2', '--prefill', '1024', '--temperature', '0', '--pcie-mode', 'direct',
        '--pcie-frac', '1', '--adapt-swaps', '0', '--suffix-draft', '0', '--lookup-chain', '0',
        '--vram-reserve-mib', '8192', '--prompt-cache', '0', '--conversation-cache-mib', '0',
        '--conversation-cache-slots', '0', '--ple-io', 'direct']
    assert replace(base, mtp_runtime=None, spec=2).command() == base.command()
    configured = replace(base, checkpoints=True, picture_dir=str(tmp_path / 'pictures'),
                         sampling=True, prefix_cache=True)
    assert configured.command() == base.command() + [
        '--orin-shared-checkpoints', '--checkpoint-policy', 'adaptive',
        '--orin-checkpoint-interval', '4096', '--orin-checkpoint-slots', '3',
        '--orin-checkpoint-min-target', '2048',
        '--orin-shared-picture-dir', str(tmp_path / 'pictures'), '--orin-shared-sampling']


@pytest.mark.parametrize('spec', [2, 3, 4])
def test_serial_mtp_command_with_all_shared_features(tmp_path, spec):
    base = _assets(tmp_path)
    runtime = tmp_path / 'mtp'
    runtime.mkdir()
    kwargs = dict(checkpoints=True, picture_dir=str(tmp_path / 'pictures'), sampling=True, prefix_cache=True)
    original = replace(base, **kwargs).command()
    command = replace(base, mtp_runtime=runtime, spec=spec, **kwargs).command()
    expected = original.copy()
    expected[expected.index('--spec') + 1] = str(spec)
    expected += ['--mtp', str(runtime.resolve())]
    assert command == expected
    assert '--orin-shared-mtp-batch' not in command
    assert '--stop-eos' not in command
    assert replace(base, prefix_cache=True).command() == base.command()


@pytest.mark.parametrize('spec', [1, 5, True, False, 2.0, '2', None])
def test_serial_mtp_rejects_invalid_width(tmp_path, spec):
    base = _assets(tmp_path)
    runtime = tmp_path / 'mtp'
    runtime.mkdir()
    with pytest.raises(ValueError, match='spec width'):
        replace(base, mtp_runtime=runtime, spec=spec)


def test_mtp_runtime_directory_and_batch_contract(tmp_path):
    base = _assets(tmp_path)
    runtime = tmp_path / 'mtp'
    for bad in (runtime, base.native):
        with pytest.raises(ValueError, match='MTP runtime'):
            replace(base, mtp_runtime=bad)
    runtime.mkdir()
    for options in (dict(mtp_runtime=runtime, mtp_batch=True, spec=3),
                    dict(mtp_runtime=runtime, mtp_batch=True, checkpoints=True),
                    dict(mtp_runtime=runtime, mtp_batch=True, picture_dir=str(tmp_path / 'pictures')),
                    dict(mtp_runtime=runtime, mtp_batch=True, sampling=True),
                    dict(mtp_batch=True), dict(spec=3)):
        with pytest.raises(ValueError):
            replace(base, **options)
    batch = replace(base, mtp_batch=True, mtp_runtime=runtime)
    assert batch.command([7, 3, 7]) == base.command() + [
        '--orin-shared-mtp-batch', '--mtp', str(runtime.resolve()), '--stop-eos', '--eos-ids', '3,7']
    with pytest.raises(ValueError, match='end-token'):
        batch.command([])


@pytest.mark.parametrize('extra', [
    ['--spec', '1'], ['--spec', '5'], ['--spec', '3'], ['--spec', 'true'],
    ['--orin-shared-mtp-batch'], ['--mtp-runtime', 'missing'],
])
def test_mtp_cli_refuses_bad_inputs_before_launch(tmp_path, extra):
    base = _assets(tmp_path)
    argv = ['--engine', str(base.engine), '--pack', str(base.pack), '--native', str(base.native),
            '--ple', str(base.ple), '--expert-profile', str(base.expert_profile),
            '--chat-template', str(base.chat_template), '--home', str(tmp_path), '--model', 'fake', *extra]
    with pytest.raises(SystemExit) as result:
        orin_shared_bootstrap.main(argv)
    assert result.value.code == 2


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


def test_turn_token_travels_to_the_engine_command_only_with_the_chain(tmp_path):
    base = _assets(tmp_path)
    # Unset: the command says nothing about it and the engine reads its own default (248045).
    quiet = Assets(base.engine, base.pack, base.native, base.ple, base.expert_profile, base.chat_template,
                   True, 1024, 3, 64).command()
    assert '--orin-turn-token' not in quiet
    with pytest.raises(ValueError, match='engine does not support a turn-token override'):
        replace(base, checkpoints=True, checkpoint_interval=1024, checkpoint_slots=3,
                checkpoint_min_target=64, turn_token=-1)
    # A turn token is a checkpoint-chain rule: with no chain there is no boundary to save a record at.
    with pytest.raises(ValueError, match='turn token needs the adaptive checkpoint chain'):
        replace(base, turn_token=248045)
    for invalid in (True, '248045', -2, 1_000_001):
        with pytest.raises(ValueError, match='invalid Orin serving configuration'):
            replace(base, checkpoints=True, turn_token=invalid)
    # The CLI refuses it the way it refuses the other checkpoint bounds: before any engine is started.
    argv = ['--engine', str(base.engine), '--pack', str(base.pack), '--native', str(base.native),
            '--ple', str(base.ple), '--expert-profile', str(base.expert_profile),
            '--chat-template', str(base.chat_template), '--home', str(tmp_path), '--model', 'fake',
            '--port', '0', '--api-key', 'test-only', '--orin-shared-checkpoints', '--orin-turn-token', '248045']
    with pytest.raises(SystemExit) as exit_info:
        orin_shared_bootstrap.main(argv)
    assert exit_info.value.code == 2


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


@pytest.mark.parametrize('host,with_key,serial_mtp', [
    (None, False, False), (None, True, False), ('127.0.0.2', True, False), (None, False, True)])
def test_bootstrap_owned_child_and_loopback_http(tmp_path, monkeypatch, host, with_key, serial_mtp):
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
    runtime = tmp_path / 'mtp'
    if serial_mtp:
        runtime.mkdir()
    command = [sys.executable, '-c', BOOT, '--engine', str(engine), '--pack', str(pack),
               '--home', str(tmp_path), '--model', 'fake', '--port', '0',
               *(('--mtp-runtime', str(runtime), '--spec', '4') if serial_mtp else ()),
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
            if serial_mtp:
                mtp_ready = server.stdout.readline()
                assert f'Orin shared serving serial MTP on: runtime={runtime.resolve()} spec=4' in mtp_ready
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
            # the read routes a dashboard needs, on the same listener, answered by this start's own record
            # (the route's JSON is compact, separators=(',',':'), and these markers are read from that shape)
            for path, marker in (('/metrics', b'"requests":1'), ('/metrics/prometheus', b'llamacpp:'),
                                 ('/status', b'"busy"'), ('/props', b'"default_generation_settings"'),
                                 ('/slots', b'"n_ctx"'), ('/api/health', b'"status":"ok"'),
                                 ('/v1/status', b'"concurrency"'), ('/v1/telemetry', b'"orin-shared-v1"')):
                probe = http.client.HTTPConnection(expected_host, port, timeout=3.)
                probe.request('GET', path, None, {'Authorization': 'Bearer test-only'})
                reply = probe.getresponse()
                body = reply.read()
                probe.close()
                assert reply.status == 200, (path, reply.status, body[:200])
                assert marker in body, (path, body[:200])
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
need('S_CFG 0 1 7 0.7 20 1 0 1 0 1 0 0'); send('S_CFG 0 1')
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


# The engine's stderr, moved through this process: one repeated line kept out, everything else written out as it is.

_COMMIT_NOISE = ('strata: Orin serving commit 128 tokens\n'
                 'strata: Orin serving commit 1 tokens\n'
                 'strata: residency: 2 owners, 1,048,576 cells, --ple-io direct\n'
                 'strata: Orin serving committed 4 tokens\n')      # a look-alike that is not the filtered line


def _stderr_peer(text):
    """A stand-in engine that writes the given text to its stderr, in a pipe this process owns, and exits.  The text
    comes through stdin: a megabyte of it would not fit in an argument list."""
    process = subprocess.Popen([sys.executable, '-c', 'import sys\nsys.stderr.buffer.write(sys.stdin.buffer.read())'],
                               stdin=subprocess.PIPE, stderr=subprocess.PIPE)   # binary pipes, as the engine's are
    process.stdin.write(text.encode())
    process.stdin.close()
    return process


def test_engine_commit_lines_stay_out_of_the_service_log():
    process = _stderr_peer(_COMMIT_NOISE)
    out = io.StringIO()
    drain = orin_shared_bootstrap.forward_engine_stderr(process, log_commits=False, sink=out)
    process.wait(timeout=20)
    drain.join(timeout=20)
    assert not drain.is_alive() and process.returncode == 0
    assert out.getvalue().splitlines() == ['strata: residency: 2 owners, 1,048,576 cells, --ple-io direct',
                                           'strata: Orin serving committed 4 tokens']


def test_engine_commit_lines_are_kept_when_the_operator_asks():
    process = _stderr_peer(_COMMIT_NOISE)
    out = io.StringIO()
    drain = orin_shared_bootstrap.forward_engine_stderr(process, log_commits=True, sink=out)
    process.wait(timeout=20)
    drain.join(timeout=20)
    assert out.getvalue().splitlines() == _COMMIT_NOISE.splitlines()


def test_the_drain_reads_a_chatty_engine_so_the_engine_never_blocks():
    # 60,000 lines is ~2 MB: more than a pipe holds.  Nothing but a reader on the other end lets the engine finish.
    noise = 'strata: Orin serving commit 1 tokens\n' * 60000 + 'strata: last word before exit\n'
    process = _stderr_peer(noise)
    out = io.StringIO()
    drain = orin_shared_bootstrap.forward_engine_stderr(process, log_commits=False, sink=out)
    process.wait(timeout=30)
    drain.join(timeout=30)
    assert process.returncode == 0 and not drain.is_alive()
    assert out.getvalue().splitlines() == ['strata: last word before exit']


def test_commit_logging_is_opt_in_and_stays_out_of_the_engine_environment(monkeypatch):
    for value, expected in (({}, False), ({'STRATA_ORIN_LOG_COMMITS': ''}, False),
                            ({'STRATA_ORIN_LOG_COMMITS': '0'}, False),
                            ({'STRATA_ORIN_LOG_COMMITS': 'no'}, False),
                            ({'STRATA_ORIN_LOG_COMMITS': '1'}, True),
                            ({'STRATA_ORIN_LOG_COMMITS': 'true'}, True),
                            ({'STRATA_ORIN_LOG_COMMITS': ' YES '}, True)):
        assert orin_shared_bootstrap.engine_log_commits(value) is expected
    monkeypatch.setenv('STRATA_ORIN_LOG_COMMITS', '1')
    assert orin_shared_bootstrap.engine_log_commits() is True          # read from the server's own environment
    assert 'STRATA_ORIN_LOG_COMMITS' not in engine_environment(Path.cwd())   # the engine's env stays the closed one


def test_the_serving_start_owns_the_engine_stderr_pipe():
    # Inherited stderr is what buried the service log: the start must take the pipe and drain it, and wait for the
    # last lines on the way out.
    src = (Path(__file__).resolve().parent / 'server_parts' / 'orin_shared_bootstrap.py').read_text()
    assert 'stderr=subprocess.PIPE' in src
    # the drain both keeps the per-commit lines out of the log and hands them to this process's record, which is
    # where a live GET /metrics reads a prompt-read position from (S_POLL carries none)
    assert 'forward_engine_stderr(process, log_commits=engine_log_commits(os.environ),' in src
    assert 'on_commit=record.prefill_commit)' in src
    assert 'metrics=record' in src
    assert 'stderr_drain.join(timeout=2.)' in src

def test_hardware_telemetry_and_cors_are_opt_in_and_stay_out_of_the_engine_environment(monkeypatch):
    for value, expected in (({}, False), ({'STRATA_ORIN_TELEMETRY': ''}, False),
                            ({'STRATA_ORIN_TELEMETRY': '0'}, False),
                            ({'STRATA_ORIN_TELEMETRY': 'no'}, False),
                            ({'STRATA_ORIN_TELEMETRY': '1'}, True),
                            ({'STRATA_ORIN_TELEMETRY': 'true'}, True),
                            ({'STRATA_ORIN_TELEMETRY': ' ON '}, True)):
        assert orin_shared_bootstrap.serving_telemetry(value) is expected
    monkeypatch.setenv('STRATA_ORIN_TELEMETRY', '1')
    assert orin_shared_bootstrap.serving_telemetry() is True              # the server's own environment
    assert 'STRATA_ORIN_TELEMETRY' not in engine_environment(Path.cwd())  # the engine's env stays the closed one

    assert orin_shared_bootstrap.serving_cors_origins({}) == ()           # nothing listed: no CORS header, ever
    assert orin_shared_bootstrap.serving_cors_origins({'STRATA_ORIN_CORS_ORIGINS': ''}) == ()
    assert orin_shared_bootstrap.serving_cors_origins(
        {'STRATA_ORIN_CORS_ORIGINS': ' https://a.example ,https://b.example '}) == ('https://a.example',
                                                                                     'https://b.example')
    assert orin_shared_bootstrap.serving_cors_origins({'STRATA_ORIN_CORS_ORIGINS': '*'}) == ('*',)
    assert 'STRATA_ORIN_CORS_ORIGINS' not in engine_environment(Path.cwd())


def test_the_serving_start_builds_its_own_record_and_stops_it_on_the_way_out():
    # The read routes answer from a record this start owns; a sampler thread left running keeps the process alive.
    src = (Path(__file__).resolve().parent / 'server_parts' / 'orin_shared_bootstrap.py').read_text()
    assert 'telemetry=serving_telemetry(os.environ)' in src
    assert 'cors_origins=serving_cors_origins(os.environ)' in src
    assert "chat_template=getattr(template, 'source', None)" in src
    assert "family='qwen4' if getattr(template, '_is_qwen4', False) else None" in src
    http = (Path(__file__).resolve().parent / 'server_parts' / 'orin_shared_http.py').read_text()
    assert 'metrics=None, cors_origins=(), chat_template=None, chat_template_caps=None,' in http
    assert 'Handler.metrics = metrics' in http
    assert "record = getattr(handler, 'metrics', None)" in src
    assert 'record.close()' in src
    assert 'process = client = lifecycle = vision = stderr_drain = handler = None' in src


_PREFILL_NOISE = ('strata: residency: 2 owners, 1,048,576 cells, --ple-io direct\n'
                  'strata: Orin serving commit slot=0 generation=3 old_cells=0 cells=1024 nonidentity_new=0 '
                  'assigned_pages=1 dispatch=prefill cpu_entries=0 gpu_expert_groups=0\n'
                  'strata: Orin serving commit slot=0 generation=3 old_cells=1024 cells=2048 nonidentity_new=0 '
                  'assigned_pages=2 dispatch=prefill cpu_entries=0 gpu_expert_groups=0\n'
                  # the verify commit is the draft arm's work, not this run's prompt read
                  'strata: Orin serving commit slot=0 generation=3 old_cells=2048 cells=2049 nonidentity_new=0 '
                  'assigned_pages=2 dispatch=verify cpu_entries=0 gpu_expert_groups=1\n'
                  # the same sentence with fields missing, and with none at all: not a commit this code can read
                  'strata: Orin serving commit slot=0 generation=3 old_cells=2048 cells=3000 dispatch=prefill\n'
                  'strata: Orin serving commit\n'
                  'strata: last word before exit\n')


def _empty_metrics():
    from server_parts.orin_shared_metrics import OrinMetrics
    return OrinMetrics(model='test-model', context=262144, output_cap=262144, clock=lambda: 100.0)


def test_prefill_progress_comes_from_the_engines_commit_line_and_nothing_else():
    # The exact sentence engine/src/program/generate.cpp:14840 writes for every block the serving loop commits.  A
    # line is prefill progress when it names all four counts and says dispatch=prefill; nothing else on this engine's
    # stderr says where a prompt read got to.
    parse = orin_shared_bootstrap.engine_commit_progress
    good = ('strata: Orin serving commit slot=0 generation=3 old_cells=0 cells=1024 nonidentity_new=0 '
            'assigned_pages=1 dispatch=prefill cpu_entries=0 gpu_expert_groups=0')
    assert parse(good) == {'slot': 0, 'generation': 3, 'old_cells': 0, 'cells': 1024}
    assert parse(good.replace('dispatch=prefill', 'dispatch=verify')) is None
    assert parse(good.replace('dispatch=prefill', 'dispatch=decode')) is None
    assert parse('strata: Orin serving commit slot=0 generation=3 old_cells=0 cells=1024 dispatch=prefill') is None
    assert parse('strata: Orin serving commit') is None
    assert parse('') is None and parse(None) is None
    assert parse('strata: Orin serving committed 4 tokens') is None        # the look-alike the log opt-in guards
    assert parse('PP 1024 3000 120 8000') is None                          # this engine has no PP line to read
    assert parse('strata: Orin serving commit 128 tokens') is None         # the pre-correction spelling
    # a commit that adds no cell parses cleanly and is refused by the record, which is the one that knows a read
    # cannot stand still (orin_shared_metrics.prefill_commit)
    stalled = ('strata: Orin serving commit slot=0 generation=3 old_cells=1024 cells=1024 nonidentity_new=0 '
               'assigned_pages=1 dispatch=prefill cpu_entries=0 gpu_expert_groups=0')
    assert parse(stalled) == {'slot': 0, 'generation': 3, 'old_cells': 1024, 'cells': 1024}
    # a read that stands still parses cleanly and is refused by the record, which is the one that knows a prompt
    # read cannot go backwards or hold its place (orin_shared_metrics.prefill_commit)
    m = _empty_metrics()
    m.begin(prompt_tokens=3000, max_new=64)
    assert m.prefill_commit(**parse(stalled)) is True
    assert m.prefill_commit(**parse(stalled)) is False


def test_a_prefill_commit_reaches_the_record_and_still_stays_out_of_the_log():
    metrics = _empty_metrics()
    row = metrics.begin(prompt_tokens=3000, max_new=64)
    seen = []
    process = _stderr_peer(_PREFILL_NOISE)
    out = io.StringIO()
    drain = orin_shared_bootstrap.forward_engine_stderr(
        process, log_commits=False, sink=out,
        on_commit=lambda **fields: (seen.append(fields), metrics.prefill_commit(**fields)))
    process.wait(timeout=20)
    drain.join(timeout=20)
    assert not drain.is_alive() and process.returncode == 0
    # the two prefill commits are kept out of the log as before; the rest of the engine's words come through
    # the bare 'strata: Orin serving commit' is written out because the log filter matches the line the serving loop
    # actually writes, with its fields; a fragment that is not that line is not filtered, and it carries nothing
    assert out.getvalue().splitlines() == ['strata: residency: 2 owners, 1,048,576 cells, --ple-io direct',
                                           'strata: Orin serving commit', 'strata: last word before exit']
    # only the prefill commits: the verify commit, the line with fields missing, and the empty one are not read progress
    assert seen == [{'slot': 0, 'generation': 3, 'old_cells': 0, 'cells': 1024},
                    {'slot': 0, 'generation': 3, 'old_cells': 1024, 'cells': 2048}]
    live = metrics.metrics()['live']
    assert live['state'] == 'reading' and live['prompt_read'] == 2048 and live['prompt_total'] == 3000
    assert live['reused'] == 0                                   # the first commit named an owner holding nothing
    assert live['prefill_tok_s_mean'] is None                    # a frozen clock measures no span
    metrics.close()


def test_a_kept_commit_line_is_understood_the_same_way():
    # STRATA_ORIN_LOG_COMMITS writes the line out as well; recording it is not what the opt-in switches.
    metrics = _empty_metrics()
    row = metrics.begin(prompt_tokens=3000, max_new=64)
    process = _stderr_peer(_PREFILL_NOISE)
    out = io.StringIO()
    drain = orin_shared_bootstrap.forward_engine_stderr(process, log_commits=True, sink=out,
                                                        on_commit=metrics.prefill_commit)
    process.wait(timeout=20)
    drain.join(timeout=20)
    assert out.getvalue().splitlines() == _PREFILL_NOISE.splitlines()
    assert metrics.metrics()['live']['prompt_read'] == 2048
    metrics.close()


def test_a_progress_callback_that_raises_does_not_stop_the_drain():
    # The engine must never be left writing into a pipe nobody reads, whatever this process does with the lines.
    def boom(**fields):
        raise RuntimeError('this process has a bug in its own bookkeeping')
    process = _stderr_peer(_PREFILL_NOISE)
    out = io.StringIO()
    drain = orin_shared_bootstrap.forward_engine_stderr(process, log_commits=False, sink=out, on_commit=boom)
    process.wait(timeout=20)
    drain.join(timeout=20)
    assert not drain.is_alive() and process.returncode == 0
    assert out.getvalue().splitlines() == ['strata: residency: 2 owners, 1,048,576 cells, --ple-io direct',
                                           'strata: Orin serving commit', 'strata: last word before exit']


# --orin-shared-prefix-cache: a Python-side choice about which engine owner a request that names no lease is offered.
# The engine is shown the frames it has always been shown, in the same order; only which owner those frames go to
# has changed, and the engine's own prefix rule still decides whether reusing it was possible.

PEER_PREFIX = '''#!/usr/bin/python3
import os
from pathlib import Path
import sys
assert sys.argv[1:3] == ['--serve', '--orin-shared-kv']
# The switch is this server's own bookkeeping: the engine is started with the command it was always started with.
assert '--orin-shared-prefix-cache' not in sys.argv, sys.argv

def send(value):
    print(value, flush=True)

def read():
    return sys.stdin.readline().rstrip('\\n')

def need(value):
    actual = read()
    if actual != value:
        raise RuntimeError(repr((actual, value)))

BASE = [1000 + i for i in range(1, 71)]

def new(generation):
    # The engine answers S_NEW with the slot it chose; this is what its answer was, whatever slot that was.
    line = read()
    parts = line.split(' ')
    if parts[0] != 'S_NEW' or len(parts) != 2:
        raise RuntimeError(line)
    send(line + ' %d' % generation)
    return int(parts[1])

def run(slot, generation, prompt, committed, max_new, tokens):
    need('S_RUN %d %d %d %s' % (slot, generation, max_new, ','.join(map(str, prompt))))
    if prompt[:len(committed)] != committed:
        send('S_ERR prefix')
        return None
    reused = len(committed)
    send('S_ACCEPT %d %d' % (slot, generation))
    for _ in range(1 if reused == len(prompt) else 2):
        send('S_POLL %d %d' % (slot, generation)); need('S_NEXT %d %d' % (slot, generation))
    for token in tokens:
        send('S_T %d %d %d' % (slot, generation, token)); need('S_NEXT %d %d' % (slot, generation))
    send('S_DONE %d %d %d %d %d %d' % (slot, generation, len(prompt), reused, len(tokens),
                                       len(prompt) + len(tokens)))
    return prompt + tokens

send('S_READY 1 4 1048576 262144')
# A stateless turn: 70 cells read, 2 written, and no S_DROP after it - this server kept the owner it made.
first = new(1)
held = run(first, 1, BASE, [], 2, [11, 12])
# The next turn of that conversation arrives on the same slot and the same generation, and the engine says it already
# holds every cell of it but the last one.  Nothing was dropped to make that happen.
held = run(first, 1, held + [5], held, 1, [11])
# A turn whose history stops short of what that owner committed: the engine refuses it.  The client is expected to take
# that owner back and run the same prompt once more on a fresh one, without the client ever seeing the refusal.
trimmed = BASE + [21, 22]
assert run(first, 1, trimmed, held, 2, [11, 12]) is None
need('S_DROP %d 1' % first); send('S_DROP %d 1' % first)
again = new(2)
if run(again, 2, trimmed, [], 2, [11, 12]) != trimmed + [11, 12]:
    raise RuntimeError('the retry did not run the refused prompt, unchanged')
need('S_QUIT')
Path(os.environ['HOME'], 'prefix-confirmed').write_text('prefix')
send('S_BYE')
'''

BOOT_PREFIX = """
import sys
from serve.server_parts import orin_shared_bootstrap as boot
_BASE = [1000 + i for i in range(1, 71)]


def render(messages, **kwargs):
    last = messages[-1]['content']
    if last == 'b':
        return _BASE + [11, 12, 5]
    if last == 'c':
        return _BASE + [21, 22]
    return list(_BASE)


boot.text_binding = lambda assets: (4096, render, lambda token: b"x", set(), None)
raise SystemExit(boot.main(sys.argv[1:]))
"""


def test_the_prefix_cache_is_opt_in_and_changes_nothing_the_engine_is_told(tmp_path):
    base = _assets(tmp_path)
    assert base.prefix_cache is False
    greedy = base.command()
    assert greedy == replace(base, prefix_cache=True).command()        # no engine flag for a Python-side choice
    assert '--orin-shared-prefix-cache' not in greedy and '--orin-shared-checkpoints' not in greedy
    with pytest.raises(ValueError):
        replace(base, prefix_cache='yes')


def test_a_cached_owner_serves_the_next_stateless_turn_and_a_refusal_never_reaches_the_client(tmp_path, monkeypatch):
    """Three stateless HTTP turns, the exact frames the engine sees, and a refusal the client never learns about."""
    monkeypatch.delenv('STRATA_API_KEY', raising=False)
    engine = tmp_path / 'engine'
    engine.write_text(PEER_PREFIX)
    engine.chmod(0o755)
    pack = tmp_path / 'pack'
    pack.mkdir()
    names = ['native', 'ple', 'expert-profile', 'chat-template']
    for name in names:
        (tmp_path / name).touch()
    command = [sys.executable, '-c', BOOT_PREFIX, '--engine', str(engine), '--pack', str(pack),
               '--home', str(tmp_path), '--model', 'fake', '--port', '0', '--orin-shared-prefix-cache',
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
            said = server.stdout.readline()
            assert 'prefix cache on' in said, said
            assert 'no checkpoint chain' in server.stdout.readline()   # and it says what that means for reuse
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5.)

            def chat(messages, max_tokens):
                body = json.dumps({'messages': messages, 'max_tokens': max_tokens})
                conn.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
                response = conn.getresponse()
                answer = json.loads(response.read())
                assert response.status == 200, answer
                return answer

            first = chat([{'role': 'user', 'content': 'a'}], 2)
            assert first['usage']['prompt_tokens'] == 70
            assert first['usage']['prompt_tokens_details']['cached_tokens'] == 0
            second = chat([{'role': 'user', 'content': 'a'}, {'role': 'assistant', 'content': 'hello!'},
                           {'role': 'user', 'content': 'b'}], 1)
            # S_DONE's reused field, read straight through to the client: the cells that owner already held.
            assert second['usage']['prompt_tokens'] == 73
            assert second['usage']['prompt_tokens_details']['cached_tokens'] == 72
            third = chat([{'role': 'user', 'content': 'a'}, {'role': 'assistant', 'content': 'edited'},
                          {'role': 'user', 'content': 'c'}], 2)
            assert third['usage']['prompt_tokens'] == 72
            assert third['usage']['prompt_tokens_details']['cached_tokens'] == 0      # answered on a fresh owner
            conn.close()
            server.terminate()
            _, error = server.communicate(timeout=8.)
            assert server.returncode == 0, error
            # The peer stopped only after it saw the order it expected: an owner kept, that owner reused with nothing
            # dropped in between, a refusal, that owner's S_DROP, and the refused prompt run again on a fresh owner.
            assert (tmp_path / 'prefix-confirmed').read_text() == 'prefix'
        finally:
            if server.poll() is None:
                server.kill()
                server.wait(timeout=3.)
