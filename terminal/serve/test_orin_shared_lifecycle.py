"""Host-only lifecycle tests; the fake is not an engine or wire integration test."""
from array import array
import threading
import time

import pytest

from server_parts.orin_shared_lifecycle import Lifecycle, Closed
from server_parts.orin_shared_wire import Event, MAX_OUTPUT_TOKENS, OWNER_CELLS, Refused, WireError


class Fake:
    def __init__(self):
        self.slots = set()
        self.calls = []
        self.next_id = 0
        self.refuse = False
        self.fail = False
        self.fail_run = False
        self.closed = False
        self.quit_called = False
        self.cancelled = threading.Event()
        self.event_read = threading.Event()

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
        if self.fail_run:
            self.calls.append(('run', threading.get_ident()))
            raise WireError('failed')
        self.record('run')
        if self.refuse:
            raise Refused('prefix')
        return FakeRun(self, lease)

    def quit(self, timeout):
        self.calls.append(('quit', threading.get_ident()))
        self.quit_called = True

    def close(self):
        self.closed = True
        self.calls.append(('close', threading.get_ident()))


class FakeRun:
    def __init__(self, client, lease):
        self.client, self.lease = client, lease
        self.started = time.perf_counter()   # orin_shared_wire.Run stamps the same thing at S_ACCEPT

    def event(self, timeout):
        self.client.record('event')
        self.client.event_read.set()
        return Event('poll')

    def respond(self, action, timeout):
        self.client.record(action)
        if action == 'cancel':
            self.client.slots.remove(self.lease)
            self.client.cancelled.set()
            return Event('cancelled')
        if action == 'finish':
            return Event('done')
        return Event('token', token=7)


def test_queue_timeout_does_not_abandon_started_owner_creation():
    entered, release = threading.Event(), threading.Event()

    class SlowCreate(Fake):
        def new(self, timeout):
            entered.set()
            assert release.wait(timeout=timeout)
            return super().new(timeout)

    f = SlowCreate()
    with Lifecycle(f, io_timeout=2) as lifecycle:
        results = []

        def create():
            try:
                results.append(lifecycle.create(timeout=.1))
            except Exception as exc:
                results.append(exc)

        caller = threading.Thread(target=create)
        caller.start()
        try:
            assert entered.wait(timeout=1)
            caller.join(.15)
            assert caller.is_alive() and not results
        finally:
            release.set()
            caller.join(1)
        assert len(results) == 1 and isinstance(results[0], str)
        lifecycle.drop(results[0])
        assert not f.slots


def test_failed_ephemeral_drop_does_not_publish_done():
    class FailDrop(Fake):
        def drop(self, lease, timeout):
            raise WireError('drop unconfirmed')

    f = FailDrop()
    with Lifecycle(f, io_timeout=.5) as lifecycle:
        with pytest.raises(WireError, match='drop unconfirmed'):
            with lifecycle.run(None, [1], 1) as run:
                run.event()
                run.respond('next')
                run.respond('finish')
        with pytest.raises(Closed):
            lifecycle.create()
    assert f.closed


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
    assert f.quit_called


def test_idle_session_cancels_and_releases_ephemeral_owner():
    f = Fake()
    lifecycle = Lifecycle(f, io_timeout=.1)
    session = lifecycle.run(None, [1], 1)
    assert f.event_read.wait(1)
    assert f.cancelled.wait(1)
    assert session._terminal
    assert not f.slots
    lifecycle.close()


def test_wire_failure_during_ephemeral_preflight_does_not_drop():
    f = Fake()
    lifecycle = Lifecycle(f)
    f.fail_run = True
    with pytest.raises(WireError, match='failed'):
        lifecycle.run(None, [1], 1)
    assert [name for name, _ in f.calls] == ['new', 'run', 'close']
    with pytest.raises(Closed):
        lifecycle.create()


def test_bounded_queue_rejects_without_helper_submission():
    f = Fake()
    lifecycle = Lifecycle(f, queue_limit=1, io_timeout=.5)
    owner = lifecycle.create()
    session = lifecycle.run(owner, [1], 1)
    assert session.event().kind == 'poll'
    results = []
    waiting = threading.Thread(target=lambda: _capture(results, lifecycle.create))
    waiting.start()
    with lifecycle._condition:
        assert lifecycle._condition.wait_for(lambda: len(lifecycle._queue) == 1, timeout=1)
    with pytest.raises(RuntimeError, match='queue full'):
        lifecycle.create()
    session.respond('cancel')
    waiting.join(1)
    assert len(results) == 1 and isinstance(results[0], str)
    lifecycle.close()


def _capture(results, operation):
    try:
        results.append(operation())
    except Exception as exc:
        results.append(exc)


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
    names = [name for name, _ in f.calls]
    assert names.index('cancel') < names.index('quit') < names.index('close')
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


def test_retain_replacement_budget_and_run_invalidation(monkeypatch):
    from array import array
    import server_parts.orin_shared_lifecycle as module

    monkeypatch.setattr(module, '_RETAINED_IDS', 5)
    f = Fake()
    with Lifecycle(f, io_timeout=1) as lifecycle:
        a, b = lifecycle.create(), lifecycle.create()

        def finish(lease):
            with lifecycle.run(lease, [1], 1) as run:
                run.event(); run.respond('next'); run.respond('finish')
            return run.epoch

        def retain(lease, epoch, ids):
            return lifecycle.retain(lease, epoch=epoch, ids=array('i', ids),
                                    prev_count=1, prev_sha='digest', answer='answer')

        ea, eb = finish(a), finish(b)
        assert retain(a, ea, [1, 2, 3])
        assert retain(b, eb, [4, 5])
        assert retain(a, ea, [1, 2, 6])  # replacement does not double-count
        assert not retain(a, ea, [1, 2, 3, 4])
        assert lifecycle.retained_ids(a) == [1, 2, 6]
        f.refuse = True
        with pytest.raises(Refused):
            lifecycle.run(a, [1], 1)
        assert lifecycle.retained_ids(a) == [1, 2, 6]
        f.refuse = False
        with lifecycle.run(a, [1], 1) as run:
            assert lifecycle.retained_ids(a) is None
            run.event(); run.respond('next'); run.respond('finish')
        assert not retain(a, ea, [1])
        assert retain(a, run.epoch, [1])
        fresh = lifecycle.reset(a)
        with pytest.raises(ValueError):
            retain(a, run.epoch, [1])
        with lifecycle.run(fresh, [1], 1) as cancelled:
            cancelled.event(); cancelled.respond('cancel')
        with pytest.raises(ValueError):
            retain(fresh, cancelled.epoch, [1])
        lifecycle.drop(b)
        with pytest.raises(ValueError):
            retain(b, eb, [1])


def test_a_run_can_be_given_its_own_sampling():
    seen = []

    class Sampling(Fake):
        def run(self, lease, prompt, max_new, timeout, sampling=None):
            self.record('run')
            seen.append(sampling)
            return FakeRun(self, lease)

    f = Sampling()
    with Lifecycle(f, io_timeout=.5) as lifecycle:
        with lifecycle.run(None, [1], 1, sampling={'temperature': 0.7, 'top_k': 40}) as run:
            assert run.event().kind == 'poll'
            assert run.respond('next').kind == 'token'
            assert run.respond('finish').kind == 'done'
        with lifecycle.run(None, [1], 1) as run:
            assert run.event().kind == 'poll'
            assert run.respond('next').kind == 'token'
            assert run.respond('finish').kind == 'done'
    # The sampling belongs to the run it was named on; the next run of the same lease names nothing.
    assert seen[0] == {'temperature': 0.7, 'top_k': 40}
    assert seen[1] is None

    # A client whose run has no sampling - the sampled-MTP batch client, for one - is still called the way it has
    # always been called, and asking it for a sampling is said out loud rather than dropped on the floor.
    plain = Fake()
    with Lifecycle(plain, io_timeout=.5) as lifecycle:
        with lifecycle.run(None, [1], 1) as run:
            assert run.event().kind == 'poll'
            assert run.respond('next').kind == 'token'
            assert run.respond('finish').kind == 'done'
        with pytest.raises(TypeError):
            lifecycle.run(None, [1], 1, sampling={'temperature': 0.7})


def test_session_carries_the_run_start_stamp_the_http_route_times_from():
    """The serial route's timings are measured from the acceptance frame; the session is what carries that stamp."""
    with Lifecycle(Fake(), io_timeout=.5) as lifecycle:
        began = time.perf_counter()
        session = lifecycle.run(None, [1, 2], 1, timeout=.5)
        assert began <= session.started_at <= time.perf_counter()
        assert session.event().kind == 'poll'
        assert session.respond('finish').kind == 'done'


def test_a_run_that_keeps_no_clock_leaves_the_session_without_one():
    """Nothing is invented for a run that does not report a start: the route falls back to its own clock."""
    class NoClock(Fake):
        def run(self, lease, prompt, max_new, timeout):
            self.record('run')

            class Bare:
                def event(self, timeout):
                    return Event('poll')

                def respond(self, action, timeout):
                    return Event('done')

            return Bare()

    with Lifecycle(NoClock(), io_timeout=.5) as lifecycle:
        session = lifecycle.run(None, [1, 2], 1, timeout=.5)
        assert session.started_at is None
        assert session.event().kind == 'poll'


def test_the_batch_output_limit_is_the_shared_ceiling_and_refuses_before_the_wire():
    """The sampled-MTP batch path and the serial route stop at the same number, and a run past it is refused by the
    lifecycle rather than sent to the engine and thrown away there."""
    class Cursor:
        def __init__(self, prompt):
            self._prompt, self._terminal = prompt, False

        def event(self, io_timeout):
            return Event('poll')

        def respond(self, action, io_timeout):
            self._terminal = True
            if action == 'cancel':
                return Event('cancelled')
            return Event('done', prompt=len(self._prompt), reused=0, generated=0, occupied=len(self._prompt))

    class Batch(Fake):
        def __init__(self):
            super().__init__()
            self.asked = 0

        def run_batch(self, requests, io_timeout):
            self.asked += 1
            return {request['lease']: Cursor(request['prompt']) for request in requests}

    # The ceiling is the owner's whole capacity (MAX_OUTPUT_TOKENS == OWNER_CELLS), and this guard is a bound, not
    # the fit: the HTTP route shortens a cap to the room its prompt leaves (_fit_output) before a run reaches here,
    # so the largest max_new that arrives with a one-token prompt is the capacity minus that token.
    assert MAX_OUTPUT_TOKENS == OWNER_CELLS == 262144
    f = Batch()
    with Lifecycle(f, io_timeout=.5) as lifecycle:
        for maximum in (MAX_OUTPUT_TOKENS + 1, 0, -1, '262144', None):
            with pytest.raises(ValueError):
                lifecycle.run_batch([{'prompt': [1], 'max_new': maximum}], timeout=.5)
        assert f.asked == 0                      # every one of them was refused before the wire was asked
        results = lifecycle.run_batch([{'prompt': [1], 'max_new': MAX_OUTPUT_TOKENS - 1}], timeout=.5)
        assert f.asked == 1 and results[0]['prompt'] == 1 and results[0]['generated'] == 0


def test_the_output_limit_is_fitted_to_the_prompt_the_engine_reads():
    """A lease re-sends its owner's committed ids, and that prompt is longer than the one the route rendered.  The
    room is measured where the length the engine will read is known: a cap wider than it is shortened, and only a
    prompt that leaves no room at all is refused - never truncated, and never sent wide just to be thrown away."""
    from array import array

    class Fit(Fake):
        def __init__(self):
            super().__init__()
            self.given = []                    # (cells the engine was asked to read, cap it was given)

        def run(self, lease, prompt, max_new, timeout):
            self.record('run')
            self.given.append((len(prompt), max_new))
            return FakeRun(self, lease)

    f = Fit()
    with Lifecycle(f, io_timeout=1) as lifecycle:
        owner = lifecycle.create()

        def finish(lease, prompt, max_new, prepare=None):
            with lifecycle.run(lease, prompt, max_new, prepare=prepare) as run:
                run.event(); run.respond('next'); run.respond('finish')
            return run.epoch

        epoch = finish(owner, [1], 8)
        assert lifecycle.retain(owner, epoch=epoch, ids=array('i', [1, 2, 3, 4, 5, 6, 7, 8]),
                                prev_count=1, prev_sha='digest', answer='answer')
        composed = lambda record: None if record is None else list(record.ids) + [9]

        # The widest cap this lane knows, asked for on a lease whose own ids make the prompt 9 cells.
        f.given.clear()
        epoch = finish(owner, [9], MAX_OUTPUT_TOKENS, prepare=composed)
        assert f.given == [(9, OWNER_CELLS - 9)]
        assert lifecycle.retained_ids(owner) is None            # a run takes its owner's record with it, as always

        # A cap that already fits is sent exactly as it was written: nothing here invents a shorter answer.
        assert lifecycle.retain(owner, epoch=epoch, ids=array('i', [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
                                prev_count=1, prev_sha='digest', answer='answer')
        f.given.clear()
        finish(owner, [11], 4096, prepare=composed)     # 10 retained ids + the 1 cell this turn adds
        assert f.given == [(11, 4096)]                  # a cap that fits its room is sent as written

        # A prompt that fills its owner is refused, and no run is asked for.
        f.given.clear()
        full = list(range(OWNER_CELLS))
        with pytest.raises(Refused) as caught:
            lifecycle.run(owner, [1], 8, prepare=lambda record: full)
        assert caught.value.reason == 'capacity' and f.given == []


def test_the_sampled_mtp_batch_lane_applies_the_same_room_to_every_item():
    from array import array

    class Cursor:
        def __init__(self, prompt):
            self._prompt, self._terminal = prompt, False

        def event(self, io_timeout):
            return Event('poll')

        def respond(self, action, io_timeout):
            self._terminal = True
            if action == 'cancel':
                return Event('cancelled')
            return Event('done', prompt=len(self._prompt), reused=0, generated=0, occupied=len(self._prompt))

    class Batch(Fake):
        def __init__(self):
            super().__init__()
            self.asked = []

        def run_batch(self, requests, io_timeout):
            self.asked.append([(len(request['prompt']), request['max_new']) for request in requests])
            return {request['lease']: Cursor(request['prompt']) for request in requests}

    f = Batch()
    with Lifecycle(f, io_timeout=1) as lifecycle:
        owner = lifecycle.create()
        with lifecycle.run(owner, [1], 1) as run:
            run.event(); run.respond('next'); run.respond('finish')
        assert lifecycle.retain(owner, epoch=run.epoch, ids=array('i', [1] + list(range(2, 500))),
                                prev_count=1, prev_sha='digest', answer='answer')
        composed = lambda record: None if record is None else list(record.ids) + [9]

        results = lifecycle.run_batch([{'lease': owner, 'prompt': [9], 'max_new': MAX_OUTPUT_TOKENS,
                                        'prepare': composed},
                                       {'lease': None, 'prompt': [1], 'max_new': 4096}], timeout=1)
        # The leased item's prompt is its owner's 499 committed ids plus the one cell this turn adds; its cap is
        # fitted to the room that leaves.  The lease-less item is its own owner and keeps the cap it asked for.
        assert f.asked == [[(500, OWNER_CELLS - 500), (1, 4096)]]
        assert results[0]['prompt'] == 500 and results[1]['prompt'] == 1

        f.asked.clear()
        with pytest.raises(Refused) as caught:
            lifecycle.run_batch([{'lease': owner, 'prompt': [1], 'max_new': 8,
                                  'prepare': lambda record: list(range(OWNER_CELLS))}], timeout=1)
        assert caught.value.reason == 'capacity' and f.asked == []



# The opt-in prefix cache for requests that name no lease.  The stand-in below names its slot and generation the way
# orin_shared_wire._Lease does, so the cache's owners show up in the same views a live engine's do.

_IMAGE_ID = '0123456789abcdef'          # orin_shared_wire.IMAGE_ID_LENGTH hex characters, as an image id must be


class StandIn:
    def __init__(self, slot, generation):
        self.slot, self.generation, self._live = slot, generation, True


class CachedRun(FakeRun):
    def respond(self, action, timeout):
        if action == 'cancel':
            self.lease._live = False        # S_CANCELLED takes the lease back (orin_shared_wire.py:497-500)
        return super().respond(action, timeout)


class Cached(Fake):
    def __init__(self):
        super().__init__()
        self.runs = []                      # (owner, prompt) for every run this lifecycle asked for
        self.attachments = []               # what each run named on the wire in front of itself
        self.refuse = []                    # prompts this engine refuses as `prefix`, each refused once

    def new(self, timeout):
        self.record('new')
        self.next_id += 1
        wire = StandIn(self.next_id, self.next_id)
        self.slots.add(wire)
        return wire

    def drop(self, lease, timeout):
        self.record('drop')
        lease._live = False
        self.slots.remove(lease)

    def attach(self, lease, images, timeout):
        self.record('attach')
        self.attachments.append((lease, list(images)))

    def run(self, lease, prompt, max_new, timeout):
        self.record('run')
        self.runs.append((lease, tuple(prompt)))
        if tuple(prompt) in self.refuse:
            self.refuse.remove(tuple(prompt))
            raise Refused('prefix')
        return CachedRun(self, lease)


def _turn(lifecycle, prompt, max_new=1, images=None):
    with lifecycle.run(None, prompt, max_new, images=images) as run:
        run.event()
        run.respond('next')        # one generated token: the stand-in's 7
        run.respond('finish')      # S_DONE
    return run


def test_without_the_prefix_cache_a_stateless_run_holds_a_slot_only_for_its_own_length():
    f = Cached()
    with Lifecycle(f, io_timeout=1) as lifecycle:
        _turn(lifecycle, [1, 2, 3])
        assert [name for name, _ in f.calls] == ['new', 'run', 'event', 'next', 'finish', 'drop']
        assert not f.slots and lifecycle.queue_view()['owners'] == 0 and not lifecycle.slot_view()


def test_the_prefix_cache_hands_the_next_turn_to_the_owner_that_already_holds_that_conversation():
    f = Cached()
    with Lifecycle(f, io_timeout=1, prefix_cache=True) as lifecycle:
        first = _turn(lifecycle, list(range(1, 71)))
        owner = f.runs[0][0]                                  # the engine's owner, not this run's lease
        assert len(f.slots) == 1 and 'drop' not in [name for name, _ in f.calls]
        assert lifecycle.queue_view()['owners'] == 1
        assert lifecycle.slot_view() == {1: {'held': True, 'generation': 1, 'committed_cells': 71}}
        assert lifecycle.slot_of(first.lease) == 1

        _turn(lifecycle, list(range(1, 71)) + [7, 8])       # the next turn of the same conversation
        assert f.runs[1][0] is owner                        # the same engine owner, no drop between the turns
        assert lifecycle.slot_of(first.lease) == owner.slot
        assert f.runs[1][1] == tuple(range(1, 71)) + (7, 8)  # the prompt this caller rendered, unchanged
        assert lifecycle.slot_view() == {1: {'held': True, 'generation': 1, 'committed_cells': 73}}  # 72 read, 1 written

        # The cache's key is not a lease: it is never a lease-facing handle, and no lease call reaches into it.
        assert first.lease is not None and first.lease not in f.slots   # the lease is this process's, not a slot
        assert lifecycle.retained_ids(first.lease) is None
        with pytest.raises(ValueError):
            lifecycle.drop(first.lease)
        with pytest.raises(ValueError):
            lifecycle.retain(first.lease, epoch=first.epoch, ids=array('i', [1]), prev_count=1, prev_sha='x',
                             answer='')
        with pytest.raises(ValueError):
            lifecycle.run(first.lease, [1], 1)


def test_the_cache_offers_a_prompt_to_the_owner_sharing_the_most_cells_with_it():
    f = Cached()
    with Lifecycle(f, io_timeout=1, prefix_cache=True) as lifecycle:
        _turn(lifecycle, [1] * 80)                     # conversation A: 81 committed cells
        _turn(lifecycle, [2] * 80)                     # conversation B
        _turn(lifecycle, [3] * 80)                     # conversation C
        owners = [lease for lease, _ in f.runs]
        _turn(lifecycle, [2] * 80 + [7] + [9] * 10)    # extends B's own committed cells
        assert f.runs[-1][0] is owners[1] and len(f.slots) == 3
        _turn(lifecycle, [1] * 80 + [7, 8])            # extends A's
        assert f.runs[-1][0] is owners[0]
        _turn(lifecycle, [3] * 80 + [7, 7, 7])         # ... and C's
        assert f.runs[-1][0] is owners[2]


def test_a_shared_run_below_the_floor_starts_a_fresh_owner_and_the_floor_is_configurable():
    f = Cached()
    with Lifecycle(f, io_timeout=1, prefix_cache=True) as lifecycle:
        first = _turn(lifecycle, [1] * 80)
        _turn(lifecycle, [1] * 20 + [5] * 20)          # 20 shared cells: under the 64-cell floor
        assert f.runs[-1][0] is not f.runs[0][0] and len(f.slots) == 2
        _turn(lifecycle, [3, 4])                       # 4 committed cells
        _turn(lifecycle, [3, 4, 7, 9])                 # ... extended outright: its own owner, whatever its length
        assert f.runs[-1][0] is f.runs[2][0] and len(f.slots) == 3

    g = Cached()
    with Lifecycle(g, io_timeout=1, prefix_cache=True, prefix_min_cells=8) as shallow:
        _turn(shallow, [1] * 80)
        _turn(shallow, [1] * 20 + [5] * 20)            # the same 20-cell share, on a shallower floor
        assert g.runs[1][0] is g.runs[0][0] and len(g.slots) == 1


def test_the_fifth_conversation_takes_back_the_oldest_cached_owner_and_a_named_lease_beats_any_of_them():
    f = Cached()
    with Lifecycle(f, io_timeout=1, prefix_cache=True) as lifecycle:
        _turn(lifecycle, [1] * 70)
        for token in (2, 3, 4):
            _turn(lifecycle, [token] * 70)
        owners = [lease for lease, _ in f.runs]
        assert len(owners) == 4 and len(f.slots) == 4 and len(lifecycle._cache) == 4
        _turn(lifecycle, [5] * 70)                     # no match among them: the LRU conversation gives its owner back
        assert 'drop' in [name for name, _ in f.calls] and len(f.slots) == 4
        assert owners[0] not in f.slots and owners[1] in f.slots    # the oldest conversation gave its owner back

        lease = lifecycle.create()                     # an explicit lease never waits behind a cached conversation
        assert len(f.slots) == 4
        lifecycle.drop(lease)
        assert len(f.slots) == 3


def test_a_named_lease_also_makes_room_on_reset_and_never_fails_while_a_cached_owner_is_idle():
    f = Cached()
    with Lifecycle(f, io_timeout=1, prefix_cache=True) as lifecycle:
        _turn(lifecycle, [1] * 70)
        for token in (2, 3, 4):
            _turn(lifecycle, [token] * 70)
        oldest = f.runs[0][0]
        held = lifecycle.create()                      # would be 'no free slots' with the cache off
        assert oldest not in f.slots and len(f.slots) == 4
        replaced = lifecycle.reset(held)
        assert len(f.slots) == 4 and replaced != held
        lifecycle.drop(replaced)
        assert len(f.slots) == 3


def test_a_cancelled_stateless_run_leaves_nothing_cached():
    f = Cached()
    with Lifecycle(f, io_timeout=1, prefix_cache=True) as lifecycle:
        session = lifecycle.run(None, [1] * 70, 1)
        session.event()
        session.respond('cancel')
        assert not lifecycle._cache and len(f.slots) == 0 and lifecycle.queue_view()['owners'] == 0
        assert 'drop' not in [name for name, _ in f.calls]    # S_CANCELLED already took the slot back
        _turn(lifecycle, [1] * 70)
        assert f.runs[-1][0] in f.slots and len(f.slots) == 1


def test_a_cached_owner_cannot_serve_a_prompt_that_stops_short_of_its_cells_and_the_client_never_sees_that():
    f = Cached()
    divergence = [1] * 70 + [4242, 4243]
    f.refuse = [tuple(divergence)]                     # the engine: no committed prefix and no checkpoint covers this
    with Lifecycle(f, io_timeout=1, prefix_cache=True) as lifecycle:
        _turn(lifecycle, [1] * 70)
        cached = f.runs[0][0]
        before = len(f.calls)
        run = _turn(lifecycle, divergence)
        assert [name for name, _ in f.calls[before:]] == ['run', 'drop', 'new', 'run', 'event', 'next', 'finish']
        assert f.runs[-1][0] is not cached and f.runs[-1][0] in f.slots   # a fresh owner, and the run was accepted
        assert cached not in f.slots and len(f.slots) == 1          # the owner that could not serve it is gone
        assert f.runs[-1][1] == tuple(divergence)                    # retried with the same prompt, unchanged


def test_a_refusal_that_is_not_about_the_prefix_keeps_the_cached_owner_and_its_cells():
    f = Cached()
    with Lifecycle(f, io_timeout=1, prefix_cache=True) as lifecycle:
        _turn(lifecycle, [1] * 70)
        cached = f.runs[0][0]
        cells = lifecycle.slot_view()[cached.slot]['committed_cells']
        with pytest.raises(Refused) as caught:
            lifecycle.run(None, list(range(OWNER_CELLS)), 1)        # a prompt that fills its owner
        assert caught.value.reason == 'capacity'
        assert cached in f.slots and lifecycle.slot_view()[cached.slot]['committed_cells'] == cells
        _turn(lifecycle, [1] * 70 + [9])                             # and that owner is still there to be reused
        assert f.runs[-1][0] is cached


def test_a_cached_run_that_carries_pictures_names_them_again_on_the_owner_it_retries_on():
    f = Cached()
    prompt = [1] * 70 + [2] * 10
    f.refuse = [tuple(prompt)]
    with Lifecycle(f, io_timeout=1, prefix_cache=True) as lifecycle:
        _turn(lifecycle, [1] * 70, images=[(_IMAGE_ID, 4, 4)])
        assert f.attachments[0][1] == [(_IMAGE_ID, 4, 4)]
        run = _turn(lifecycle, prompt, images=[(_IMAGE_ID, 4, 4)])
        # Named on the owner it was offered, named again on the refused one, named again on the fresh one it ran on.
        assert [attachment[0] for attachment in f.attachments] == [f.runs[0][0], f.runs[1][0], f.runs[2][0]]
        assert f.runs[1][0] is f.runs[0][0] and f.runs[2][0] is not f.runs[0][0]
        assert all(attachment[1] == [(_IMAGE_ID, 4, 4)] for attachment in f.attachments)



class ContinuationClient(Fake):
    """Frame-level stand-in: records owner identity, prompt, attachment and per-run configuration."""
    def __init__(self):
        super().__init__()
        self.frames = []
        self.prompts = []
        self.finish_hook = None
        self.fail_second_event = False

    def new(self, timeout):
        self.record('new')
        self.next_id += 1
        owner = StandIn(self.next_id - 1, 100 + self.next_id)
        self.slots.add(owner)
        self.frames.append(('new', owner))
        return owner

    def drop(self, owner, timeout):
        self.record('drop')
        self.frames.append(('drop', owner))
        owner._live = False
        self.slots.remove(owner)

    def attach(self, owner, images, timeout):
        self.record('attach')
        self.frames.append(('img', owner, list(images)))

    def run(self, owner, prompt, max_new, timeout, sampling=None):
        self.record('run')
        if sampling is not None:
            self.frames.append(('cfg', owner, sampling))
        self.frames.append(('run', owner, list(prompt), max_new))
        self.prompts.append(list(prompt))
        return ContinuationCursor(self, owner, list(prompt), len(self.prompts))


class ContinuationCursor:
    def __init__(self, client, owner, prompt, number):
        self.client, self.owner, self.prompt, self.number = client, owner, prompt, number
        self.tokens = []
        self.started = time.perf_counter()

    def event(self, timeout):
        if self.number == 2 and self.client.fail_second_event:
            raise WireError('pass 2 failed')
        self.client.frames.append(('poll', self.owner))
        return Event('poll')

    def respond(self, action, timeout):
        self.client.frames.append((action, self.owner))
        if action == 'cancel':
            self.owner._live = False
            self.client.slots.remove(self.owner)
            return Event('cancelled')
        if action == 'finish':
            if self.client.finish_hook:
                self.client.finish_hook()
            return Event('done', prompt=len(self.prompt), reused=0 if self.number == 1 else len(self.prompt) - 1,
                         generated=len(self.tokens), occupied=len(self.prompt) + len(self.tokens))
        token = 7 if self.number == 1 else 8
        self.tokens.append(token)
        return Event('token', token=token)


def _start_continuation(lifecycle, **kwargs):
    session = lifecycle.run(None, [1, 2], 10, **kwargs)
    assert session.event().kind == 'poll'
    assert session.respond('next').token == 7
    return session


def test_continue_pins_ephemeral_owner_and_drops_only_after_second_pass():
    f = ContinuationClient()
    with Lifecycle(f, io_timeout=1) as lifecycle:
        with _start_continuation(lifecycle) as session:
            owner = f.frames[0][1]
            first, started = session.continue_run([3, 4], 10)
            assert started and (first.prompt, first.generated, session.submitted_cells) == (2, 1, 2)
            assert f.frames[-2:] == [('finish', owner), ('run', owner, [1, 2, 7, 3, 4], 10)]
            assert owner in f.slots and not any(frame[0] == 'drop' for frame in f.frames)
            assert session.event().kind == 'poll'
            assert session.respond('next').token == 8
            assert session.respond('finish').kind == 'done'
            assert f.frames[-1] == ('drop', owner) and not f.slots


def test_continue_repeats_images_and_sampling_before_run():
    f = ContinuationClient()
    images = [(_IMAGE_ID, 4, 4)]
    sampling = {'temperature': .7, 'top_k': 40}
    with Lifecycle(f, io_timeout=1) as lifecycle:
        with _start_continuation(lifecycle, images=images, sampling=sampling) as session:
            owner = f.frames[0][1]
            done, started = session.continue_run([3], 2)
            assert started and done.kind == 'done'
            assert f.frames[-4:] == [('finish', owner), ('img', owner, images), ('cfg', owner, sampling),
                                     ('run', owner, [1, 2, 7, 3], 2)]
            session.event(); session.respond('next'); session.respond('finish')


def test_continue_repeats_explicit_empty_images_and_sampling():
    f = ContinuationClient()
    with Lifecycle(f, io_timeout=1) as lifecycle:
        with _start_continuation(lifecycle, images=[], sampling={}) as session:
            owner = f.frames[0][1]
            assert session.continue_run([], 2)[1]
            assert f.frames[-4:] == [('finish', owner), ('img', owner, []), ('cfg', owner, {}),
                                     ('run', owner, [1, 2, 7], 2)]
            session.event(); session.respond('next'); session.respond('finish')


def test_continue_collects_full_sequence_on_named_lease_and_multiple_passes():
    f = ContinuationClient()
    with Lifecycle(f, io_timeout=1) as lifecycle:
        lease = lifecycle.create()
        with lifecycle.run(lease, [90], 10, collect=True, prepare=lambda _: [1, 2]) as session:
            session.event(); session.respond('next')
            assert session.continue_run([3, 4], 10)[1]
            session.event(); session.respond('next')
            assert session.continue_run([5], 10)[1]
            session.event(); session.respond('next'); session.respond('finish')
            assert session.committed() == [7, 3, 4, 8, 5, 8]
            assert session.submitted_cells == 2
            assert f.prompts == [[1, 2], [1, 2, 7, 3, 4], [1, 2, 7, 3, 4, 8, 5]]
        lifecycle.drop(lease)


def test_continue_cached_owner_remains_busy_and_records_exact_ids():
    f = ContinuationClient()
    with Lifecycle(f, io_timeout=1, prefix_cache=True) as lifecycle:
        with _start_continuation(lifecycle) as session:
            key, owner = session.lease, f.frames[0][1]
            assert lifecycle._cache[key].busy
            assert session.continue_run([3, 4], 10)[1]
            assert lifecycle._cache[key].busy and owner in f.slots
            assert lifecycle._cache_match([1, 2, 7, 3, 4], None) is None
            session.event(); session.respond('next'); session.respond('finish')
        assert not lifecycle._cache[key].busy
        assert lifecycle._cache[key].ids == [1, 2, 7, 3, 4, 8]
        with lifecycle.run(None, [1, 2, 7, 3, 4, 8, 9], 1) as next_session:
            assert next_session.lease == key and f.frames[-1][1] is owner
            next_session.event(); next_session.respond('next'); next_session.respond('finish')


@pytest.mark.parametrize('extra,maximum', [([], 0), ([9] * (OWNER_CELLS - 3), 1)])
@pytest.mark.parametrize('cached', [False, True])
def test_continue_without_room_finishes_first_pass_only(extra, maximum, cached):
    f = ContinuationClient()
    with Lifecycle(f, io_timeout=1, prefix_cache=cached) as lifecycle:
        session = _start_continuation(lifecycle)
        key, owner = session.lease, f.frames[0][1]
        done, started = session.continue_run(extra, maximum)
        assert not started and (done.prompt, done.generated, done.occupied) == (2, 1, 3)
        assert len(f.prompts) == 1
        if cached:
            assert owner in f.slots and not lifecycle._cache[key].busy
            assert lifecycle._cache[key].ids == [1, 2, 7]
        else:
            assert owner not in f.slots and f.frames[-1] == ('drop', owner)
        with pytest.raises(RuntimeError, match='run ended'):
            session.event()


def test_cancel_during_second_pass_forgets_cached_owner():
    f = ContinuationClient()
    with Lifecycle(f, io_timeout=1, prefix_cache=True) as lifecycle:
        session = _start_continuation(lifecycle)
        owner = f.frames[0][1]
        assert session.continue_run([3], 5)[1]
        session.event()
        assert session.respond('cancel').kind == 'cancelled'
        assert not f.slots and not lifecycle._cache and not lifecycle._records and not lifecycle._epochs
        assert lifecycle.queue_view()['owners'] == 0 and not owner._live
        assert not any(frame[0] == 'drop' for frame in f.frames)  # S_CANCELLED took the slot


def test_cancellation_set_while_finishing_does_not_start_second_pass():
    f = ContinuationClient()
    cancel = threading.Event()
    f.finish_hook = cancel.set
    with Lifecycle(f, io_timeout=1, prefix_cache=True) as lifecycle:
        session = _start_continuation(lifecycle, cancel=cancel)
        key = session.lease
        done, started = session.continue_run([3], 5)
        assert done.kind == 'done' and not started and len(f.prompts) == 1
        assert lifecycle._cache[key].ids == [1, 2, 7] and not lifecycle._cache[key].busy


def test_continue_requires_token_and_keeps_cursor_usable_on_caller_error():
    f = ContinuationClient()
    with Lifecycle(f, io_timeout=1) as lifecycle:
        session = lifecycle.run(None, [1, 2], 5)
        assert session.event().kind == 'poll'
        with pytest.raises(RuntimeError, match='pending token'):
            session.continue_run([3], 5)
        assert lifecycle.available()
        assert session.respond('next').kind == 'token'
        assert session.respond('cancel').kind == 'cancelled'


def test_second_pass_wire_error_fails_closed_and_clears_cached_state():
    f = ContinuationClient()
    f.fail_second_event = True
    lifecycle = Lifecycle(f, io_timeout=1, prefix_cache=True)
    session = _start_continuation(lifecycle)
    assert session.continue_run([3], 5)[1]
    with pytest.raises(WireError, match='pass 2 failed'):
        session.event()
    lifecycle.close()
    assert f.closed and not lifecycle.available()
    assert not lifecycle._owners and not lifecycle._cache and not lifecycle._records


def test_continue_snapshots_prompt_images_and_sampling_and_clamps_room(monkeypatch):
    import server_parts.orin_shared_lifecycle as module
    monkeypatch.setattr(module, 'OWNER_CELLS', 8)
    f = ContinuationClient()
    prompt, images, sampling = [1, 2], [(_IMAGE_ID, 4, 4)], {'temperature': .7}
    with Lifecycle(f, io_timeout=1, prefix_min_cells=1) as lifecycle:
        with lifecycle.run(None, prompt, 5, images=images, sampling=sampling) as session:
            prompt.append(99)
            images.clear()
            sampling['temperature'] = .1
            session.event(); session.respond('next')
            done, started = session.continue_run([3, 4], 100)
            assert started and done.prompt == 2
            owner = f.frames[0][1]
            assert f.frames[-4:] == [('finish', owner), ('img', owner, [(_IMAGE_ID, 4, 4)]),
                                     ('cfg', owner, {'temperature': .7}),
                                     ('run', owner, [1, 2, 7, 3, 4], 3)]
            session.event(); session.respond('next'); session.respond('finish')


def test_continuation_second_preflight_failure_is_fail_closed():
    class RefuseSecond(ContinuationClient):
        def run(self, owner, prompt, max_new, timeout, sampling=None):
            if self.prompts:
                raise Refused('prefix')
            return super().run(owner, prompt, max_new, timeout, sampling=sampling)

    f = RefuseSecond()
    lifecycle = Lifecycle(f, io_timeout=1, prefix_cache=True)
    session = _start_continuation(lifecycle)
    with pytest.raises(Refused, match='prefix'):
        session.continue_run([3], 5)
    lifecycle.close()
    assert f.closed and not lifecycle.available()
    assert not lifecycle._owners and not lifecycle._cache and not lifecycle._records
