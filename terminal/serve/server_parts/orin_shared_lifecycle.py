"""Private FIFO lifecycle for one already-ready Orin wire client.

Construct after Client.ready(), and always close (or use as a context manager).
All wire calls happen on one worker. `timeout` bounds waiting in the FIFO;
`io_timeout` bounds each wire call and idle accepted sessions. Accepted runs
must be used as context managers. Closing rejects queued work and cooperatively
cancels an active run. It waits at most `4 * io_timeout + 3` seconds.
"""
from array import array
import math
import queue
import secrets
import threading
import time
from collections import deque

from .orin_shared_wire import MAX_OUTPUT_TOKENS, OWNER_CELLS, Refused, WireError, image_clause


class Closed(RuntimeError):
    pass


_RETAINED_IDS = 4 * OWNER_CELLS  # four logical owners, four bytes per committed id
_RETAINED_TEXT = 65536


class _Record:
    """One lease's committed token ids, kept host-side for faithful continuation."""

    __slots__ = ('ids', 'prev_count', 'prev_sha', 'answer')

    def __init__(self, ids, prev_count, prev_sha, answer):
        self.ids, self.prev_count, self.prev_sha, self.answer = ids, prev_count, prev_sha, answer


class _Task:
    def __init__(self, operation, deadline, cancel, handoff=False):
        self.operation, self.deadline, self.cancel = operation, deadline, cancel
        self.reply = queue.Queue(maxsize=1)
        self.handoff = handoff


class Lifecycle:
    def __init__(self, client, *, queue_limit=32, io_timeout=1.0):
        if type(queue_limit) is not int or queue_limit < 1:
            raise ValueError('invalid queue limit')
        if not isinstance(io_timeout, (int, float)) or not math.isfinite(io_timeout) or io_timeout <= 0:
            raise ValueError('invalid io timeout')
        self._client, self._io = client, io_timeout
        self._limit = queue_limit
        self._condition = threading.Condition()
        self._queue = deque()
        self._owners = {}
        self._records = {}
        self._epochs = {}
        self._closing = False
        self._failed = False
        self._close_error = None
        self._active = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _submit(self, operation, timeout, cancel=None, *, handoff=False):
        if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('invalid timeout')
        task = _Task(operation, time.monotonic() + timeout, cancel, handoff)
        with self._condition:
            if cancel is not None and cancel.is_set():
                raise TimeoutError('queue cancelled')
            if self._closing or self._failed:
                raise Closed('lifecycle closed')
            if len(self._queue) >= self._limit:
                raise RuntimeError('queue full')
            self._queue.append(task)
            self._condition.notify()
            while task in self._queue:
                if cancel is not None and cancel.is_set():
                    self._queue.remove(task)
                    self._condition.notify_all()
                    raise TimeoutError('queue cancelled')
                remaining = task.deadline - time.monotonic()
                if remaining <= 0:
                    self._queue.remove(task)
                    self._condition.notify_all()
                    raise TimeoutError('queue timeout')
                self._condition.wait(min(remaining, .05))
        # Once dequeued, wait for the wire operation's own bound. Abandoning
        # create/reset here could orphan a live owner whose secret never arrived.
        ok, value = task.reply.get()
        if not ok:
            raise value
        return value

    def _worker(self):
        try:
            while True:
                with self._condition:
                    while not self._queue and not self._closing:
                        self._condition.wait()
                    if self._closing:
                        break
                    task = self._queue.popleft()
                    self._condition.notify_all()
                    self._active = task
                try:
                    if task.cancel is not None and task.cancel.is_set():
                        raise TimeoutError('queue cancelled')
                    if time.monotonic() >= task.deadline:
                        raise TimeoutError('queue timeout')
                    value = task.operation(task) if task.handoff else task.operation()
                    if not task.handoff:
                        task.reply.put((True, value))
                except Exception as exc:
                    if isinstance(exc, WireError):
                        self._failed = True
                    try:
                        task.reply.put_nowait((False, exc))
                    except queue.Full:
                        pass
                    if self._failed:
                        break
                finally:
                    with self._condition:
                        self._active = None
                        self._condition.notify_all()
        finally:
            with self._condition:
                self._closing = True
                while self._queue:
                    task = self._queue.popleft()
                    task.reply.put((False, Closed('lifecycle closed')))
                self._condition.notify_all()
            self._owners.clear()
            self._records.clear()
            self._epochs.clear()
            try:
                if not self._failed:
                    self._client.quit(self._io)
            except Exception as exc:
                self._failed = True
                self._close_error = exc
            try:
                self._client.close()
            except Exception as exc:
                self._failed = True
                if self._close_error is None:
                    self._close_error = exc

    def _owner(self, lease):
        try:
            return self._owners[lease]
        except (KeyError, TypeError):
            raise ValueError('invalid lease') from None

    def retained_ids(self, lease):
        """This lease's own committed ids, or None. A diagnostic view, never another lease's."""
        with self._condition:
            record = self._records.get(lease)
            return None if record is None else list(record.ids)

    def queue_view(self):
        """A read-only look at what this lifecycle is doing, for this process's own reporting (GET /metrics, GET /slots
        in server_parts/orin_shared_metrics.py): how many calls wait their turn, whether the worker is on one, and how
        many conversation owners are held against the four the engine has.  It starts nothing and changes nothing.
        """
        with self._condition:
            return {'waiting': len(self._queue), 'worker_busy': self._active is not None,
                    'owners': len(self._owners), 'owner_limit': 4,
                    'closed': bool(self._closing or self._failed)}

    def slot_view(self):
        """One row per engine slot that holds a conversation owner: the engine's generation number for it and how many
        cells this lifecycle has recorded for it (None mid-run, because acceptance drops the old record and the new
        one arrives with the run's DONE).  A lease whose client names no slot - a host stand-in - is left out rather
        than guessed at; an empty slot is simply absent from the mapping.
        """
        with self._condition:
            rows = {}
            for lease, wire in self._owners.items():
                slot = getattr(wire, 'slot', None)
                if type(slot) is not int or not 0 <= slot < 4:
                    continue
                record = self._records.get(lease)
                rows[slot] = {'held': True, 'generation': getattr(wire, 'generation', None),
                              'committed_cells': None if record is None else len(record.ids)}
            return rows

    def slot_of(self, lease):
        """Which of the engine's four slots this lease's conversation sits on, or None.  The lease itself is a
        capability this process keeps to itself; only the slot number leaves it."""
        with self._condition:
            wire = self._owners.get(lease)
            slot = getattr(wire, 'slot', None) if wire is not None else None
            return slot if type(slot) is int else None

    def _remember(self, lease, record):
        with self._condition:
            self._records[lease] = record

    def _forget(self, lease):
        with self._condition:
            self._records.pop(lease, None)

    def _create(self):
        if len(self._owners) >= 4:
            raise RuntimeError('no free slots')
        lease = secrets.token_urlsafe(32)
        while lease in self._owners:
            lease = secrets.token_urlsafe(32)
        self._owners[lease] = self._client.new(self._io)
        return lease

    def create(self, *, timeout=5, cancel=None):
        return self._submit(self._create, timeout, cancel)

    def drop(self, lease, *, timeout=5, cancel=None):
        def op():
            wire = self._owner(lease)
            self._client.drop(wire, self._io)
            del self._owners[lease]
            self._forget(lease)
            self._epochs.pop(lease, None)
        return self._submit(op, timeout, cancel)

    def reset(self, lease, *, timeout=5, cancel=None):
        def op():
            wire = self._owner(lease)
            self._client.drop(wire, self._io)
            del self._owners[lease]
            self._forget(lease)
            self._epochs.pop(lease, None)
            return self._create()
        return self._submit(op, timeout, cancel)

    def retain(self, lease, *, epoch, ids, prev_count, prev_sha, answer, timeout=5):
        """Record what this lease committed, on the worker, after a validated DONE."""
        if not isinstance(ids, array) or ids.typecode not in 'ih':
            raise ValueError('committed ids must be an integer array')
        if type(prev_count) is not int or prev_count < 1 or not isinstance(prev_sha, str) or not prev_sha:
            raise ValueError('invalid continuation bookkeeping')
        if not isinstance(answer, str) or len(answer.encode()) > _RETAINED_TEXT:
            raise ValueError('retained answer is too large')

        def op():
            self._owner(lease)
            if self._epochs.get(lease) is not epoch or epoch is None:
                return False
            if not len(ids) or len(ids) > OWNER_CELLS or any(
                    type(token) is not int or not 0 <= token < (1 << 31) for token in ids):
                raise ValueError('invalid committed ids')
            used = sum(len(record.ids) for key, record in self._records.items() if key != lease)
            if used + len(ids) > _RETAINED_IDS:
                return False  # host bookkeeping budget spent; continuation falls back to the plain render
            self._remember(lease, _Record(array(ids.typecode, ids), prev_count, prev_sha, answer))
            return True
        return self._submit(op, timeout)

    def run(self, lease, prompt, max_new, *, timeout=5, cancel=None, prepare=None, collect=False, images=None,
            sampling=None):
        """Preflight a run on the worker and return once accepted.

        `prepare(record)` runs on the worker with this lease's retained history (or
        None) and returns the token ids to submit. A previous run's HTTP bookkeeping
        may still be pending, so absent history falls back to the plain prompt.

        `images` is the list of (image id, columns, rows) this run carries; it is named on the wire before the
        run, and the engine's preflight is what matches it against the prompt. None - the text-only path - sends
        no picture frame at all.

        `sampling` is this run's sampling (the ten S_CFG fields, or a mapping that leaves them at their greedy
        defaults); None - the path every request took before that frame existed - sends no sampling frame at all.
        Like the picture frame it is written on this worker, on the same held lock as the run itself, so no other
        owner's frame lands between them, and it configures this run and nothing after it.
        """
        session = _Session(self)

        def op(task):
            key = lease
            ephemeral = key is None
            try:
                if ephemeral:
                    key = self._create()
                wire = self._owner(key)
                if task.cancel is not None and task.cancel.is_set():
                    raise TimeoutError('request cancelled before preflight')
                chosen = prompt
                if prepare is not None and not ephemeral:
                    composed = prepare(self._records.get(key))
                    if composed is not None:
                        chosen = composed
                if not isinstance(chosen, (list, tuple)) or not chosen:
                    raise ValueError('invalid prompt token list')
                # The prompt the engine reads is not always the one the request rendered: a lease re-sends its
                # owner's committed ids, and that is longer.  Here is where its real length is known, so this is
                # where the cap is shortened to the room that prompt leaves its owner - the same rule the route
                # applies to what it rendered (`fit_max_tokens`, serve server.py:6195-6205).  A prompt that leaves no
                # room is refused like one that fills its owner, never truncated.  The engine's own
                # `prompt + max_new <= capacity` check stays the last word: this only keeps a cap that would fit an
                # owner from being refused because a committed prefix was longer than the route could see.
                room = OWNER_CELLS - len(chosen)
                if room <= 0:
                    raise Refused('capacity')
                limit = max_new if max_new <= room else room
                if images is not None:
                    # Checked here, before anything reaches the wire: a malformed record is this process's mistake,
                    # not something to hand to the engine and read back as a refusal.
                    clause = image_clause(images)
                    # Named before the run, on the same worker, so no other owner's frame lands between them.
                    self._client.attach(wire, list(images), self._io)
                if sampling is None:
                    # The call every request has always made, spelled exactly as it was: a client whose run takes no
                    # sampling - the sampled-MTP batch client, for one - is not asked for one it does not have.
                    cursor = self._client.run(wire, chosen, limit, self._io)
                else:
                    cursor = self._client.run(wire, chosen, limit, self._io, sampling=sampling)
            except Refused as exc:
                if exc.reason == 'stale':
                    raise WireError('engine rejected a live lease') from exc
                if ephemeral and key in self._owners:
                    self._client.drop(self._owners[key], self._io)
                    del self._owners[key]
                raise
            except WireError:
                raise
            except Exception:
                if ephemeral and key in self._owners:
                    self._client.drop(self._owners[key], self._io)
                    del self._owners[key]
                raise
            if not ephemeral:
                # Acceptance supersedes the old record even if its HTTP thread has
                # not yet published it. Refused preflight leaves it intact.
                session.epoch = object()
                self._epochs[key] = session.epoch
                self._forget(key)
            session._accepted = True
            session._key = key
            # When this run's engine work began, as the wire saw it.  Read before the HTTP thread is handed the
            # session, so a caller can time the run without adding a round trip of its own.
            session.started_at = getattr(cursor, "started", None)
            task.reply.put((True, session))
            session._serve(cursor, key, ephemeral, task.cancel, collect and not ephemeral)

        return self._submit(op, timeout, cancel, handoff=True)

    def run_batch(self, requests, *, timeout=5, cancel=None):
        """Run one explicit 1-4 owner sampled-MTP batch and return owner-local results.

        This endpoint is intentionally a bounded non-streaming aggregate operation;
        standard per-request streaming remains on `run()`.
        """
        def op():
            if self._closing:
                raise Closed('lifecycle closed')
            batch_client = getattr(self._client, 'run_batch', None)
            if batch_client is None:
                raise RuntimeError('sampled-MTP batch endpoint is not enabled')
            if not isinstance(requests, (list, tuple)) or not 1 <= len(requests) <= 4:
                raise ValueError('sampled-MTP batch requires one to four requests')
            prepared, wire_requests, ephemeral = [], [], []
            cursors = {}
            try:
                for item in requests:
                    if not isinstance(item, dict) or set(item) - {'lease', 'prompt', 'max_new', 'sampling', 'prepare'}:
                        raise ValueError('invalid sampled-MTP batch request')
                    key = item.get('lease')
                    is_ephemeral = key is None
                    if is_ephemeral:
                        key = self._create()
                        ephemeral.append(key)
                    wire = self._owner(key)
                    if cancel is not None and cancel.is_set():
                        raise TimeoutError('batch request cancelled before preflight')
                    prompt = item.get('prompt')
                    prepare = item.get('prepare')
                    chosen = prompt
                    if prepare is not None and not is_ephemeral:
                        composed = prepare(self._records.get(key))
                        if composed is not None:
                            chosen = composed
                    if not isinstance(chosen, (list, tuple)) or not chosen:
                        raise ValueError('invalid prompt token list')
                    maximum = item.get('max_new')
                    if type(maximum) is not int or not 1 <= maximum <= MAX_OUTPUT_TOKENS:
                        raise ValueError('invalid batch output limit')
                    # The same room rule as the serial lane, decided per item against the prompt this batch will
                    # actually submit: a committed prefix can be longer than the prompt the route rendered, and a cap
                    # that would fit its owner is shortened rather than refused.  What the engine's own sampled-MTP
                    # charge windows then make of the run is the engine's decision, unchanged here.
                    room = OWNER_CELLS - len(chosen)
                    if room <= 0:
                        raise Refused('capacity')
                    if maximum > room:
                        maximum = room
                    sampling = item.get('sampling') or {}
                    prepared.append({'key': key, 'wire': wire, 'prompt': chosen, 'max_new': maximum,
                                     'sampling': sampling, 'ephemeral': is_ephemeral,
                                     'previous_prompt': prompt})
                    wire_requests.append({'lease': wire, 'prompt': chosen, 'max_new': maximum,
                                          'sampling': sampling})
                cursors = batch_client(wire_requests, self._io)
            except Refused as exc:
                for key in ephemeral:
                    if key in self._owners:
                        try:
                            self._client.drop(self._owners[key], self._io)
                        except Exception as cleanup_error:
                            self._failed = True
                            raise WireError('sampled-MTP rejected batch cleanup failed') from cleanup_error
                        del self._owners[key]
                if exc.reason == 'stale':
                    raise WireError('engine rejected a live sampled-MTP lease') from exc
                raise
            except Exception:
                for key in ephemeral:
                    if key in self._owners:
                        try:
                            self._client.drop(self._owners[key], self._io)
                        except Exception:
                            self._failed = True
                        self._owners.pop(key, None)
                raise

            prepared_by_wire = {item['wire']: item for item in prepared}
            def forget_cancelled(item):
                key = item['key']
                self._owners.pop(key, None)
                self._records.pop(key, None)
                self._epochs.pop(key, None)

            for item in prepared:
                if not item['ephemeral']:
                    epoch = object()
                    item['epoch'] = epoch
                    self._epochs[item['key']] = epoch
                    self._forget(item['key'])
                else:
                    item['epoch'] = None
            results = []
            try:
                for item in prepared:
                    cursor = cursors[item['wire']]
                    tokens = []
                    event = cursor.event(self._io)
                    while event.kind not in ('done', 'cancelled'):
                        if self._closing or (cancel is not None and cancel.is_set()):
                            event = cursor.respond('cancel', self._io)
                            continue
                        if event.kind in ('poll', 'token'):
                            if event.kind == 'token':
                                tokens.append(event.token)
                            event = cursor.respond('next', self._io)
                        else:
                            raise WireError('unexpected sampled-MTP batch event')
                    if event.kind == 'cancelled':
                        forget_cancelled(item)
                        raise TimeoutError('sampled-MTP batch request cancelled')
                    result = {'lease': item['key'], 'epoch': item['epoch'], 'prompt': event.prompt,
                              'reused': event.reused, 'generated': event.generated, 'occupied': event.occupied,
                              'tokens': tokens, 'submitted_prompt': list(item['prompt'])}
                    results.append(result)
                # The wire only accepts drops after the whole batch becomes idle.
                for item in prepared:
                    if item['ephemeral']:
                        self._client.drop(item['wire'], self._io)
                        del self._owners[item['key']]
                        self._records.pop(item['key'], None)
                        self._epochs.pop(item['key'], None)
                return results
            except Exception:
                for wire, cursor in cursors.items():
                    try:
                        if not cursor._terminal:
                            event = cursor.respond('cancel', self._io)
                            if event.kind == 'cancelled':
                                forget_cancelled(prepared_by_wire[wire])
                    except Exception:
                        self._failed = True
                for key in ephemeral:
                    if key in self._owners:
                        try:
                            self._client.drop(self._owners[key], self._io)
                        except Exception:
                            self._failed = True
                        self._owners.pop(key, None)
                raise
        return self._submit(op, timeout, cancel)

    def available(self):
        with self._condition:
            return not (self._closing or self._failed)

    def close(self):
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        self._thread.join(4 * self._io + 3)
        if self._thread.is_alive():
            self._failed = True
            abort = getattr(self._client, 'abort', None)
            if abort is not None:
                try:
                    abort()
                except Exception:
                    pass
            raise RuntimeError('worker did not stop; child state unknown')
        if self._close_error is not None:
            raise RuntimeError('client cleanup failed; child state unknown') from self._close_error

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class _Session:
    def __init__(self, lifecycle):
        self._lifecycle = lifecycle
        self._commands = queue.Queue(maxsize=1)
        self._replies = queue.Queue(maxsize=1)
        self._call_lock = threading.Lock()
        self._terminal = False
        self._accepted = False
        self._key = None
        self.epoch = None
        self.started_at = None      # perf_counter of this run's acceptance frame, or None on a stand-in run
        self._tokens = []

    def committed(self):
        """The token ids this run committed, or None when they were not collected."""
        return self._tokens if self._accepted else None

    @property
    def lease(self):
        """The lease this run is on - the caller's, or this run's own temporary owner - or None before acceptance.
        Read-only, for this process's own reporting; it is never put in a response body."""
        return self._key

    def _serve(self, cursor, key, ephemeral, cancel, collect=False):
        pending = False
        deadline = time.monotonic() + self._lifecycle._io
        try:
            while True:
                try:
                    command = self._commands.get(timeout=min(.05, max(.001, deadline - time.monotonic())))
                except queue.Empty:
                    if (not self._lifecycle._closing and time.monotonic() < deadline
                            and not (cancel is not None and cancel.is_set())):
                        continue
                    command = 'cancel'
                if self._lifecycle._closing or (cancel is not None and cancel.is_set()):
                    command = 'cancel'
                if command == 'event':
                    if pending:
                        raise RuntimeError('response required')
                    event = cursor.event(self._lifecycle._io)
                elif command == 'cancel':
                    if pending:
                        event = cursor.respond('cancel', self._lifecycle._io)
                    else:
                        event = cursor.event(self._lifecycle._io)
                        if event.kind in ('poll', 'token'):
                            event = cursor.respond('cancel', self._lifecycle._io)
                elif command in ('next', 'finish'):
                    if not pending:
                        raise RuntimeError('no response pending')
                    event = cursor.respond(command, self._lifecycle._io)
                else:
                    raise ValueError('invalid action')
                pending = event.kind in ('poll', 'token')
                if event.kind == 'token' and collect:
                    if self._tokens is not None and len(self._tokens) < OWNER_CELLS:
                        self._tokens.append(event.token)
                    else:
                        self._tokens = None  # this lease's host bookkeeping budget is spent
                if event.kind == 'cancelled':
                    self._lifecycle._owners.pop(key, None)
                    self._lifecycle._forget(key)
                    self._lifecycle._epochs.pop(key, None)
                    self._tokens = None
                terminal = event.kind in ('done', 'cancelled')
                if terminal and ephemeral and key in self._lifecycle._owners:
                    # No successful HTTP terminal until the temporary owner has
                    # actually been dropped. A failed drop poisons the lifecycle.
                    self._lifecycle._client.drop(self._lifecycle._owners[key], self._lifecycle._io)
                    del self._lifecycle._owners[key]
                deadline = time.monotonic() + self._lifecycle._io
                if not self._replies.full():
                    self._replies.put((True, event))
                if terminal:
                    return
        except Exception as exc:
            self._lifecycle._failed = True
            if not self._replies.full():
                self._replies.put((False, exc))
            raise
        finally:
            self._terminal = True

    def _call(self, command):
        with self._call_lock:
            if self._terminal:
                raise RuntimeError('run ended')
            try:
                self._commands.put(command, timeout=self._lifecycle._io)
            except queue.Full:
                raise TimeoutError('session command queue full') from None
            while True:
                try:
                    ok, result = self._replies.get(timeout=.05)
                    break
                except queue.Empty:
                    if self._terminal or not self._lifecycle._thread.is_alive():
                        raise Closed('run ended')
            if not ok:
                self._terminal = True
                raise result
            if result.kind in ('done', 'cancelled'):
                self._terminal = True
            return result

    def event(self):
        return self._call('event')

    def respond(self, action):
        if action not in ('next', 'finish', 'cancel'):
            raise ValueError('invalid action')
        return self._call(action)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if not self._terminal:
            self._call('cancel')
