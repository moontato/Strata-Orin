"""Host-only lifecycle tests; the fake is not an engine or wire integration test."""
import threading
import time

import pytest

from server_parts.orin_shared_lifecycle import Lifecycle, Closed
from server_parts.orin_shared_wire import Event, Refused, WireError


class Fake:
    def __init__(self):
        self.slots = set()
        self.calls = []
        self.next_id = 0
        self.refuse = False
        self.fail = False
        self.closed = False

    def record(self, name):
        self.calls.append((name, threading.get_ident()))
        if self.fail:
            raise WireError('failed')

    def new(self, timeout):
        self.record('new')
        self.next_id += 1
        self.slots.add(self.next_id)
        return self.next_id

    def drop(self, lease, timeout):
        self.record('drop')
        self.slots.remove(lease)

    def run(self, lease, prompt, max_new, timeout):
        self.record('run')
        if self.refuse:
            raise Refused('prefix')
        return FakeRun(self, lease)

    def close(self):
        self.closed = True
        self.calls.append(('close', threading.get_ident()))


class FakeRun:
    def __init__(self, client, lease):
        self.client, self.lease = client, lease

    def event(self, timeout):
        self.client.record('event')
        return Event('poll')

    def respond(self, action, timeout):
        self.client.record(action)
        if action == 'cancel':
            self.client.slots.remove(self.lease)
            return Event('cancelled')
        if action == 'finish':
            return Event('done')
        return Event('token', token=7)


def test_owners_reset_refusal_and_ephemeral_cleanup():
    f = Fake()
    with Lifecycle(f, io_timeout=.5) as lifecycle:
        owners = [lifecycle.create() for _ in range(4)]
        assert len(set(owners)) == 4
        with pytest.raises(RuntimeError): lifecycle.create()
        with pytest.raises(ValueError): lifecycle.drop('forged')
        fresh = lifecycle.reset(owners[0])
        with pytest.raises(ValueError): lifecycle.drop(owners[0])
        lifecycle.drop(fresh)
        f.refuse = True
        with pytest.raises(Refused): lifecycle.run(None, [1], 1)
        assert len(f.slots) == 3
        f.refuse = False
        with lifecycle.run(None, [1], 1) as run:
            assert run.event().kind == 'poll'
            assert run.respond('next').kind == 'token'
            assert run.respond('finish').kind == 'done'
        assert len(f.slots) == 3
    assert f.closed


def test_finish_retains_and_exception_cancels_before_reuse():
    f = Fake()
    with Lifecycle(f, io_timeout=.5) as lifecycle:
        owner = lifecycle.create()
        with lifecycle.run(owner, [1], 1) as run:
            run.event(); run.respond('next'); run.respond('finish')
        with pytest.raises(RuntimeError):
            with lifecycle.run(owner, [1], 1) as run:
                run.event()
                raise RuntimeError('disconnect')
        with pytest.raises(ValueError): lifecycle.drop(owner)
        lifecycle.create()
        names = [n for n, _ in f.calls]
        assert names.index('cancel') < len(names) - 1


def test_fifo_queue_timeout_cancellation_and_serial_worker():
    f = Fake()
    with Lifecycle(f, io_timeout=1) as lifecycle:
        owner = lifecycle.create()
        with lifecycle.run(owner, [1], 1) as run:
            run.event()
            results = []
            def create():
                try: results.append(lifecycle.create(timeout=.1))
                except Exception as e: results.append(e)
            t = threading.Thread(target=create); t.start(); t.join()
            assert isinstance(results[0], TimeoutError)
            cancel = threading.Event(); cancel.set()
            with pytest.raises(TimeoutError): lifecycle.create(cancel=cancel)
            assert len(f.slots) == 1
            run.respond('cancel')
        threads = [threading.Thread(target=lambda: results.append(lifecycle.create())) for _ in range(4)]
        for t in threads: t.start()
        for t in threads: t.join()
        assert len(f.slots) == 4
        assert len({tid for _, tid in f.calls}) == 1


def test_transport_failure_closes_and_invalidates():
    f = Fake()
    lifecycle = Lifecycle(f, io_timeout=.2)
    lifecycle.create()
    f.fail = True
    with pytest.raises(WireError): lifecycle.create()
    lifecycle.close()
    with pytest.raises(Closed): lifecycle.create()
    assert f.closed


def test_close_cancels_active_run_and_rejects_new_work():
    f = Fake()
    lifecycle = Lifecycle(f, io_timeout=.2)
    owner = lifecycle.create()
    run = lifecycle.run(owner, [1], 1)
    assert run.event().kind == 'poll'
    lifecycle.close()
    assert [name for name, _ in f.calls][-2:] == ['cancel', 'close']
    assert not f.slots
    with pytest.raises(Closed): lifecycle.create()


def test_fifo_does_not_interleave_transactions():
    f = Fake()
    with Lifecycle(f, io_timeout=2) as lifecycle:
        owner = lifecycle.create()
        run = lifecycle.run(owner, [1], 1)
        run.event()
        results = []
        first = threading.Thread(target=lambda: results.append(('first', lifecycle.create())))
        second = threading.Thread(target=lambda: results.append(('second', lifecycle.create())))
        first.start()
        while True:
            with lifecycle._condition:
                if len(lifecycle._queue) == 1: break
            time.sleep(.001)
        second.start()
        while True:
            with lifecycle._condition:
                if len(lifecycle._queue) == 2: break
            time.sleep(.001)
        run.respond('cancel')
        first.join(); second.join()
        # Results can be observed in either thread order; wire allocation is FIFO.
        assert len(results) == 2
        assert len({lease for _, lease in results}) == 2
        assert [name for name, _ in f.calls][:5] == ['new', 'run', 'event', 'cancel', 'new']
