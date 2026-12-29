"""Subprocess-only tests of the private Orin wire, without an engine or network."""
import subprocess
import sys
import time

import pytest

from server_parts.orin_shared_wire import (Client, Refused, SAMPLING_DEFAULTS, SAMPLING_FIELDS,
                                           WireError, sampling_clause)
from server_parts.orin_shared_wire import _MAX_FRAME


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
    send('S_READY 1 4 1048576 0262144'); sys.exit()
send('S_READY 1 4 1048576 262144')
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
if mode.startswith('cfg'):
    # A sampled run names its lease first.  The clause below is what this test's sampling argument spells; the
    # strict get() is the guard: a client that sent S_RUN here, or spelled a field differently, fails this peer.
    get('S_CFG 0 9 7 0.7 40 0.9 0.05 2 64 1.1 -0.2 0.3')
    if mode == 'cfg_refuse':
        send('S_ERR invalid_request'); get('S_QUIT'); send('S_BYE'); sys.exit()
    if mode == 'cfg_stale':
        send('S_ERR stale'); get('S_QUIT'); send('S_BYE'); sys.exit()
    if mode == 'cfg_bad':
        send('S_CFG 0 10'); sys.exit()
    send('S_CFG 0 9')
    if mode == 'cfg':
        get('S_QUIT'); send('S_BYE'); sys.exit()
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
if mode.startswith('done:'):
    get('S_FINISH 0 9'); send('S_DONE 0 9 2 2 1 3' + mode[5:])
elif mode == 'finish':
    get('S_FINISH 0 9'); send('S_DONE 0 9 2 2 1 3')
elif mode.startswith('cfg'):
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


@pytest.mark.parametrize(('suffix', 'expected'), [('', (None, None)), (' 0 0', (0, 0)), (' 3 0', (3, 0))])
def test_done_draft_counters(suffix, expected):
    with client('done:' + suffix) as c:
        run = accepted(c)
        run.event(1)
        run.respond('next', 1)
        event = run.respond('finish', 1)
        assert (event.drafts_offered, event.drafts_accepted) == expected
        quit_ok(c)


@pytest.mark.parametrize('suffix', [' 0', ' 0 0 0', ' -1 0', ' 0 -1', ' 0 1', ' 1 1', ' 4 0'])
def test_bad_draft_counters(suffix):
    with client('done:' + suffix) as c:
        run = accepted(c)
        run.event(1)
        run.respond('next', 1)
        with pytest.raises(WireError):
            run.respond('finish', 1)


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


# ---------------------------------------------------------------- S_CFG: what a lease's next run draws with

SAMPLED = {'seed': 7, 'temperature': 0.7, 'top_k': 40, 'top_p': 0.9, 'min_p': 0.05, 'min_keep': 2,
           'penalty_last_n': 64, 'penalty_repeat': 1.1, 'penalty_freq': -0.2, 'penalty_present': 0.3}


def test_sampling_clause_is_the_text_the_engine_parses():
    assert sampling_clause(SAMPLED) == '7 0.7 40 0.9 0.05 2 64 1.1 -0.2 0.3'
    # What a field the caller left out spells: greedy-neutral, in the engine's order (temperature 0 is the argmax).
    assert sampling_clause({}) == '0 0 0 1 0 1 0 1 0 0'
    assert sampling_clause(dict(SAMPLING_DEFAULTS)) == sampling_clause({})
    assert tuple(SAMPLING_FIELDS) == ('seed', 'temperature', 'top_k', 'top_p', 'min_p', 'min_keep',
                                      'penalty_last_n', 'penalty_repeat', 'penalty_freq', 'penalty_present')
    assert sampling_clause({'temperature': 0.8}) == '0 0.8 20 1 0 1 0 1 0 0'
    assert sampling_clause({'temperature': 0.8, 'top_k': 0}) == '0 0.8 0 1 0 1 0 1 0 0'
    assert sampling_clause({'temperature': 0.8, 'top_k': 40}) == '0 0.8 40 1 0 1 0 1 0 0'
    assert sampling_clause({'temperature': 0, 'penalty_last_n': 64}) == '0 0 0 1 0 1 64 1 0 0'
    assert sampling_clause({'temperature': 1, 'top_p': 0.333333333333}) == '0 1 20 0.333333333 0 1 0 1 0 0'
    assert sampling_clause({'seed': 2**64 - 1, 'penalty_freq': -100, 'penalty_present': 100}) == \
        '18446744073709551615 0 0 1 0 1 0 1 -100 100'


def test_sampling_clause_refuses_what_the_engine_would_refuse():
    bad = [{'temperature': -0.1}, {'temperature': 101}, {'temperature': '0.7'}, {'temperature': True},
           {'temperature': float('nan')}, {'temperature': float('inf')},
           {'top_k': 65}, {'top_k': -1}, {'top_k': None}, {'top_k': 4.0}, {'top_k': True},
           {'min_keep': 0}, {'min_keep': 65}, {'penalty_last_n': 4097}, {'penalty_last_n': -1},
           {'penalty_repeat': 0.009}, {'penalty_freq': 101}, {'penalty_present': -101},
           {'top_p': 1.1}, {'min_p': -0.5}, {'seed': -1}, {'seed': 2**64}, {'seed': True}, {'seed': 1.0},
           {'top_p': 1, 'oops': 0}, 'temperature', {'sampling': 'off'}]
    for case in bad:
        with pytest.raises(ValueError):
            sampling_clause(case)


def test_a_wide_sampling_frame_stays_inside_the_wire_frame_ceiling():
    # Every field at its widest legal spelling.  The engine reads a request with a bound of its own (the lane's
    # line limit scales with the pool), and its S_CFG reply is one short frame; what this guards is that the
    # request frame itself cannot grow past the ceiling this client uses for the frames it reads, so neither side
    # has to guess how long a sampling frame can be.
    clause = sampling_clause({'seed': 2**64 - 1, 'temperature': 100, 'top_k': 64, 'top_p': 1, 'min_p': 1,
                              'min_keep': 64, 'penalty_last_n': 4096, 'penalty_repeat': 100,
                              'penalty_freq': -100, 'penalty_present': -100})
    frame = f'S_CFG 3 18446744073709551615 {clause}'
    assert len(frame) <= _MAX_FRAME, len(frame)


def test_sampling_frame_is_its_own_transaction():
    with client('cfg') as c:
        lease = setup(c)
        c.configure(lease, SAMPLED, 1)
        quit_ok(c)


def test_sampling_frame_precedes_the_run_frame():
    # The peer names every frame it expects, in order: S_CFG before S_RUN, and a client that sent S_RUN first
    # (or spelled a field differently) stops this peer instead of passing this test.
    with client('cfg_run') as c:
        run = c.run(setup(c), [10, 11], 2, 1, sampling=SAMPLED)
        assert run.event(1).kind == 'poll'
        assert run.respond('next', 1).token == 42
        assert run.respond('finish', 1).generated == 1
        quit_ok(c)


@pytest.mark.parametrize('mode,reason', [('cfg_refuse', 'invalid_request'), ('cfg_stale', 'stale')])
def test_sampling_refusal_is_a_refusal_not_a_dead_connection(mode, reason):
    with client(mode) as c:
        lease = setup(c)
        with pytest.raises(Refused) as caught:
            c.configure(lease, SAMPLED, 1)
        assert caught.value.reason == reason
        quit_ok(c)


def test_sampling_reply_that_names_another_lease_is_fatal():
    with client('cfg_bad') as c:
        lease = setup(c)
        with pytest.raises(WireError):
            c.configure(lease, SAMPLED, 1)
        with pytest.raises(RuntimeError):
            c.quit(1)


def test_a_bad_sampling_field_raises_before_anything_is_written():
    with client('cfg') as c:
        lease = setup(c)
        with pytest.raises(ValueError):
            c.configure(lease, {'temperature': 500}, 1)
        with pytest.raises(ValueError):
            c.run(lease, [10, 11], 2, 1, sampling={'top_k': 65})
        # Nothing reached the peer, so the lease and the connection are intact: the same frame order as a clean run.
        c.configure(lease, SAMPLED, 1)
        quit_ok(c)


def test_a_run_without_sampling_writes_no_configuration_frame():
    # 'finish' expects S_RUN directly after S_NEW: an S_CFG here would stop the peer.  Greedy wire bytes are the
    # bytes they were before this frame existed.
    with client('finish') as c:
        run = accepted(c)
        assert run.event(1).kind == 'poll'
        assert run.respond('next', 1).token == 42
        assert run.respond('finish', 1).generated == 1
        quit_ok(c)
