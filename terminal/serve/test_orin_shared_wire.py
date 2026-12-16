"""Subprocess-only tests of the private Orin wire, without an engine or network."""
import subprocess
import sys
import time

import pytest

from server_parts.orin_shared_wire import Client, Refused, WireError


# Each script checks its own incoming controls; an unexpected frame exits nonzero.
PEER = r'''
import sys, time
mode = sys.argv[1]
def send(s):
    print(s, flush=True)
def get(expected):
    line = sys.stdin.readline().rstrip('\n')
    if line != expected:
        raise RuntimeError('expected %r got %r' % (expected, line))
if mode == 'ready_timeout':
    time.sleep(5); sys.exit()
if mode == 'ready_eof': sys.exit()
if mode == 'bad_ready':
    send('S_READY 1 4 524288 0262144'); sys.exit()
send('S_READY 1 4 524288 262144')
get('S_NEW 0')
if mode == 'bad_new':
    send('S_NEW 0 01'); sys.exit()
send('S_NEW 0 9')
if mode == 'write_timeout':
    time.sleep(5); sys.exit()
if mode in ('drop', 'bad_exit', 'stuck_exit', 'extra_exit'):
    get('S_DROP 0 9'); send('S_DROP 0 9'); get('S_QUIT'); send('S_BYE')
    if mode == 'bad_exit': sys.exit(1)
    if mode == 'stuck_exit': time.sleep(5)
    if mode == 'extra_exit': send('unexpected after bye')
    sys.exit()
get('S_RUN 0 9 2 10,11')
if mode == 'refuse':
    send('S_ERR prefix'); get('S_QUIT'); send('S_BYE'); sys.exit()
if mode == 'bad_accept':
    send('S_ACCEPT 0 10'); sys.exit()
send('S_ACCEPT 0 9')
if mode == 'eof': sys.exit()
if mode == 'oversize':
    send('x' * 200); sys.exit()
if mode == 'mismatch':
    send('S_POLL 0 8'); sys.exit()
if mode == 'unsolicited_cancel':
    send('S_CANCELLED 0 9'); sys.exit()
if mode == 'no_event':
    time.sleep(5); sys.exit()
send('S_POLL 0 9')
if mode == 'cancel_prefill':
    get('S_CANCEL 0 9'); send('S_CANCELLED 0 9')
    get('S_NEW 0'); send('S_NEW 0 10'); get('S_DROP 0 10'); send('S_DROP 0 10')
    get('S_QUIT'); send('S_BYE'); sys.exit()
get('S_NEXT 0 9')
if mode == 'extra_poll':
    for i in range(3):
        send('S_POLL 0 9'); get('S_NEXT 0 9')
    sys.exit()
if mode == 'cancel_decode':
    send('S_POLL 0 9'); get('S_CANCEL 0 9'); send('S_CANCELLED 0 9')
    get('S_QUIT'); send('S_BYE'); sys.exit()
send('S_T 0 9 42')
if mode == 'finish':
    get('S_FINISH 0 9'); send('S_DONE 0 9 2 2 1 3')
elif mode == 'bad_counter':
    get('S_FINISH 0 9'); send('S_DONE 0 9 2 2 1 4'); sys.exit()
elif mode == 'cancel_token':
    get('S_CANCEL 0 9'); send('S_CANCELLED 0 9')
elif mode == 'extra_terminal':
    get('S_CANCEL 0 9'); send('S_CANCELLED 0 9'); send('S_DONE 0 9 2 2 1 3')
    get('S_QUIT'); send('S_BYE'); sys.exit()
else:
    get('S_NEXT 0 9'); send('S_T 0 9 43'); get('S_NEXT 0 9'); send('S_DONE 0 9 2 2 2 4')
get('S_QUIT'); send('S_BYE')
'''


def client(mode):
    return Client(subprocess.Popen([sys.executable, '-u', '-c', PEER, mode],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL), vocab_size=248320)


def setup(c):
    c.ready(1)
    return c.new(1)


def accepted(c):
    return c.run(setup(c), [10, 11], 2, 1)


def quit_ok(c):
    c.quit(1)
    assert c._process.wait(timeout=1) == 0


@pytest.mark.parametrize('mode', ['ready_timeout', 'ready_eof', 'bad_ready'])
def test_ready_failstop(mode):
    with client(mode) as c:
        start = time.monotonic()
        with pytest.raises(WireError):
            c.ready(.15)
        assert time.monotonic() - start < 1
        with pytest.raises(RuntimeError):
            c.new(1)


def test_drop_and_shutdown():
    with client('drop') as c:
        lease = setup(c)
        c.drop(lease, 1)
        with pytest.raises(ValueError):
            c.drop(lease, 1)
        quit_ok(c)


@pytest.mark.parametrize('mode', ['bad_exit', 'stuck_exit', 'extra_exit'])
def test_bye_alone_does_not_certify_shutdown(mode):
    with client(mode) as c:
        c.drop(setup(c), 1)
        with pytest.raises(WireError):
            c.quit(.35)


def test_logical_limit_and_vocab_are_independent_and_local():
    with client('drop') as c:
        lease = setup(c)
        with pytest.raises(Refused, match='capacity'):
            c.run(lease, [10], 262144, 1)
        with pytest.raises(ValueError, match='token'):
            c.run(lease, [248320], 1, 1)
        c.drop(lease, 1)
        quit_ok(c)


def test_refusal_is_preflight_not_stream():
    with client('refuse') as c:
        lease = setup(c)
        with pytest.raises(Refused) as e:
            c.run(lease, [10, 11], 2, 1)
        assert e.value.reason == 'prefix'
        quit_ok(c)


def test_stream_control_and_terminal():
    with client('normal') as c:
        run = accepted(c)
        with pytest.raises(RuntimeError):
            c.new(1)
        assert run.event(1).kind == 'poll'
        with pytest.raises(RuntimeError):
            run.respond('finish', 1)
        with pytest.raises(RuntimeError):
            run.event(1)
        assert run.respond('next', 1).token == 42
        assert run.respond('next', 1).token == 43
        done = run.respond('next', 1)
        assert (done.kind, done.prompt, done.reused, done.generated, done.occupied) == ('done', 2, 2, 2, 4)
        with pytest.raises(RuntimeError):
            run.event(1)
        quit_ok(c)


def test_early_finish_only_after_token():
    with client('finish') as c:
        run = accepted(c)
        assert run.event(1).kind == 'poll'
        assert run.respond('next', 1).token == 42
        assert run.respond('finish', 1).generated == 1
        quit_ok(c)


@pytest.mark.parametrize('mode', ['cancel_prefill', 'cancel_decode', 'cancel_token'])
def test_cancel_drains_before_reuse(mode):
    with client(mode) as c:
        run = accepted(c)
        assert run.event(1).kind == 'poll'
        if mode != 'cancel_prefill':
            event = run.respond('next', 1)
            assert event.kind == ('poll' if mode == 'cancel_decode' else 'token')
        assert run.respond('cancel', 1).kind == 'cancelled'
        if mode == 'cancel_prefill':
            lease = c.new(1)
            c.drop(lease, 1)
        quit_ok(c)


def test_extra_terminal_cannot_be_reused():
    with client('extra_terminal') as c:
        run = accepted(c)
        run.event(1)
        run.respond('next', 1)
        assert run.respond('cancel', 1).kind == 'cancelled'
        with pytest.raises(WireError):
            c.quit(1)


@pytest.mark.parametrize('mode', ['eof', 'oversize', 'mismatch', 'unsolicited_cancel', 'no_event'])
def test_bad_event_failstop(mode):
    with client(mode) as c:
        run = accepted(c)
        with pytest.raises(WireError):
            run.event(.2)
        with pytest.raises(RuntimeError):
            c.quit(1)


def test_bad_done_and_poll_count():
    with client('bad_counter') as c:
        run = accepted(c)
        run.event(1)
        run.respond('next', 1)
        with pytest.raises(WireError):
            run.respond('finish', 1)
    with client('extra_poll') as c:
        run = accepted(c)
        run.event(1)
        run.respond('next', 1)
        run.respond('next', 1)
        with pytest.raises(WireError):
            run.respond('next', 1)


@pytest.mark.parametrize('mode', ['bad_new', 'bad_accept'])
def test_bad_handshake(mode):
    with client(mode) as c:
        c.ready(1)
        if mode == 'bad_new':
            with pytest.raises(WireError): c.new(1)
        else:
            lease = c.new(1)
            with pytest.raises(WireError): c.run(lease, [10, 11], 2, 1)


def test_large_write_timeout():
    with client('write_timeout') as c:
        lease = setup(c)
        start = time.monotonic()
        with pytest.raises(WireError):
            c.run(lease, [248319] * 100000, 1, .2)
        assert time.monotonic() - start < 1
