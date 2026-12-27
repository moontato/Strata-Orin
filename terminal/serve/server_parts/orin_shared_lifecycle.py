"""Private FIFO lifecycle for one already-ready Orin wire client.

Construct after Client.ready(), and always close (or use as a context manager).
All wire calls happen on one worker. `timeout` bounds waiting in the FIFO;
`io_timeout` bounds each wire call and idle accepted sessions. Accepted runs
must be used as context managers. Closing rejects queued work and cooperatively
cancels an active run. It waits at most `4 * io_timeout + 3` seconds.
"""
from array import array
import inspect
import math
import queue
import secrets
import threading
import time
from collections import OrderedDict, deque

from serve.logit_bias import normalize as normalize_logit_bias

from .orin_shared_wire import MAX_OUTPUT_TOKENS, OWNER_CELLS, Refused, WireError, image_clause


class Closed(RuntimeError):
    pass


class _ContinuationStateError(RuntimeError):
    pass


_RETAINED_IDS = 4 * OWNER_CELLS  # four logical owners, four bytes per committed id
_RETAINED_TEXT = 65536

# The prefix cache's floor for "this prompt and this idle owner share enough cells to be worth trying": a number of
# cells, not a number of turns, because what the engine reuses is cells.  The engine reads a prompt in 1024-cell
# units (program/generate.cpp's --prefill 1024, and the adapter's chunk prefill at orin_shared_serve_cuda.hpp:146),
# so a shared run shorter than that is a fraction of one read unit and the comparison is not worth its cost.  A run
# whose committed cells the new prompt extends outright is always worth its owner, whatever its length.
_PREFIX_MIN_CELLS = 64

# A cell-by-cell comparison walks in blocks of the size the engine itself reads: two equal blocks are one C-level
# compare, and a divergence is found inside the first block that differs, so the Python-level walk is bounded.
_COMPARE_BLOCK = 1024


def _common_prefix(a, b):
    """How many cells `a` and `b` share from their first cell.  Neither list is read past the divergence."""
    n = len(a) if len(a) < len(b) else len(b)
    i = 0
    while i + _COMPARE_BLOCK <= n and a[i:i + _COMPARE_BLOCK] == b[i:i + _COMPARE_BLOCK]:
        i += _COMPARE_BLOCK
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _same_images(a, b):
    """Whether two runs claim the same pictures: the same ids with the same grid, in the same order."""
    if a is None or b is None:
        return a is None and b is None
    return len(a) == len(b) and all(tuple(x) == tuple(y) for x, y in zip(a, b))


class _Record:
    """One lease's committed token ids, kept host-side for faithful continuation."""

    __slots__ = ('ids', 'prev_count', 'prev_sha', 'answer')

    def __init__(self, ids, prev_count, prev_sha, answer):
        self.ids, self.prev_count, self.prev_sha, self.answer = ids, prev_count, prev_sha, answer


class _CacheEntry:
    """One stateless conversation this process keeps an engine owner for, and what it committed.

    `ids` are the cells the engine confirmed for that owner (the prompt it read plus the tokens it wrote, the
    `occupied` count its DONE frame named); `images` are the pictures that run claimed; `busy` is set while a run of
    that owner is on the wire, so an owner in the middle of a request is never evicted from under it.
    """

    __slots__ = ('ids', 'images', 'busy')

    def __init__(self, ids, images, busy):
        self.ids, self.images, self.busy = ids, images, busy


class _Task:
    def __init__(self, operation, deadline, cancel, handoff=False):
        self.operation, self.deadline, self.cancel = operation, deadline, cancel
        self.reply = queue.Queue(maxsize=1)
        self.handoff = handoff


class Lifecycle:
    def __init__(self, client, *, queue_limit=32, io_timeout=1.0, prefix_cache=False, prefix_min_cells=_PREFIX_MIN_CELLS):
        """One wire client's owners, and the one worker every frame of theirs goes through.

        `prefix_cache` (off, and the default is what every request has always been) lets a request that names no
        `strata_lease` land on an engine owner this process kept for that conversation instead of on an owner created
        for it and dropped the moment it ends.  It is bookkeeping on this side of the wire only: which idle owner a
        stateless prompt is offered to.  Whether that owner can serve the prompt is the engine's own decision, made
        by the same exact-prefix and checkpoint rules a named lease is judged by
        (program/orin_shared_serve_cuda.hpp:695-720), and this class never invents, reorders or searches token ids to
        make an owner fit - see `run`.
        """
        if type(queue_limit) is not int or queue_limit < 1:
            raise ValueError('invalid queue limit')
        if not isinstance(io_timeout, (int, float)) or not math.isfinite(io_timeout) or io_timeout <= 0:
            raise ValueError('invalid io timeout')
        if type(prefix_cache) is not bool:
            raise ValueError('invalid prefix cache')
        if type(prefix_min_cells) is not int or not 1 <= prefix_min_cells <= OWNER_CELLS:
            raise ValueError('invalid prefix cache floor')
        self._client, self._io = client, io_timeout
        try:
            parameter = inspect.signature(client.run).parameters.get('logit_bias')
            self.supports_logit_bias = parameter is not None and parameter.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        except (TypeError, ValueError, AttributeError):
            self.supports_logit_bias = False
        try:
            parameter = inspect.signature(client.run).parameters.get('logprobs')
            self.supports_logprobs = parameter is not None and parameter.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        except (TypeError, ValueError, AttributeError):
            self.supports_logprobs = False
        self._limit = queue_limit
        self._prefix = prefix_cache
        self._prefix_min = prefix_min_cells
        self._condition = threading.Condition()
        self._queue = deque()
        self._owners = {}
        self._records = {}
        self._epochs = {}
        self._cache = OrderedDict()      # LRU: oldest first, an idle owner this process may take back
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
            self._cache.clear()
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

    def _explicit(self, lease):
        """A lease this lifecycle handed to a caller, never one of the prefix cache's own owners.

        The cache's keys are unguessable random tokens no caller ever sees, and they are not leases: they name an
        owner this process chose for itself.  Every caller-facing entry point (create, reset, drop, retain,
        retained_ids, and a `run` that names a lease) goes through here, so a cache key cannot be used as a lease,
        and no lease-facing call can reach into the cache.  It answers the lease back, not the owner it names.
        """
        if self._prefix and lease in self._cache:
            raise ValueError('invalid lease')
        self._owner(lease)
        return lease

    def retained_ids(self, lease):
        """This lease's own committed ids, or None. A diagnostic view, never another lease's, and never a cached
        stateless owner's: those are this process's bookkeeping, not a lease's history."""
        with self._condition:
            if self._prefix and lease in self._cache:
                return None
            record = self._records.get(lease)
            return None if record is None else list(record.ids)

    def queue_view(self):
        """A read-only look at what this lifecycle is doing, for this process's own reporting (GET /metrics, GET /slots
        in server_parts/orin_shared_metrics.py): how many calls wait their turn, whether the worker is on one, and how
        many conversation owners are held against the four the engine has.  It starts nothing and changes nothing.

        With the prefix cache on, `owners` counts the idle stateless owners too - they really do hold engine slots -
        and nothing here names them: a count and a slot number are all that leaves this class.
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

    # The prefix cache's own bookkeeping.  Every one of these runs on the worker, inside an operation, exactly where
    # the same thread already mutates _owners, _records and _epochs - so no owner is chosen, evicted or dropped while
    # another frame of the same client is in flight.

    def _cache_mark(self, key, busy):
        entry = self._cache.get(key)
        if entry is not None:
            entry.busy = busy

    def _cache_match(self, prompt, images):
        """The idle cached owner this prompt should be offered to, or None when none of them shares enough cells.

        The choice is the deepest shared prefix, which is the most the engine could ever be asked to reuse; a tie
        goes to the owner used most recently, and within that to one whose pictures this request claims identically.
        An owner whose committed cells this prompt extends outright is always a candidate, however short it is.
        Choosing an owner is not reuse: the engine's own prefix and checkpoint rules still decide, and a refusal
        costs this process one fresh owner and one preflight, never a 409 to the client.
        """
        best, best_score = None, None
        for key in reversed(tuple(self._cache)):
            entry = self._cache[key]
            if entry.busy or not entry.ids:
                continue
            shared = _common_prefix(entry.ids, prompt)
            if shared < len(entry.ids) and shared < self._prefix_min:
                continue
            score = (shared, 1 if _same_images(entry.images, images) else 0)
            if best_score is None or score > best_score:
                best, best_score = key, score
        return best

    def _cache_obtain(self):
        """A fresh owner for a stateless run: an engine slot if one is free, otherwise the one this cache's own
        least-recently-used conversation gives back.  Owners held by a named lease are never taken for that: when all
        four slots belong to leases, a stateless request is the 503 it has always been."""
        while len(self._owners) >= 4:
            if not self._cache_evict():
                raise RuntimeError('no free slots')
        key = self._create()
        self._cache[key] = _CacheEntry(None, None, True)
        return key

    def _cache_evict(self):
        """Take back the oldest idle cached owner.  True when one was taken, False when every cached owner is running
        a request or the cache holds nothing."""
        for key, entry in tuple(self._cache.items()):
            if entry.busy:
                continue
            self._cache_release(key)
            return True
        return False

    def _cache_release(self, key, *, dropped=False):
        """Give an owner back: the engine slot first (unless the engine already took it back, which S_CANCELLED and
        S_DONE's own cleanup do), then this process's bookkeeping for it."""
        self._cache.pop(key, None)
        wire = self._owners.get(key)
        if wire is not None:
            if dropped or getattr(wire, '_live', True):
                self._client.drop(wire, self._io)
            del self._owners[key]
        self._records.pop(key, None)
        self._epochs.pop(key, None)

    def _cache_forget(self, key):
        """An owner whose state this process cannot vouch for - a cancelled run, a run it never accepted - is not a
        cache entry any more.  The engine freed the slot itself, so nothing is dropped on its behalf."""
        self._cache.pop(key, None)
        self._records.pop(key, None)
        self._epochs.pop(key, None)

    def _cache_finish(self, key, prompt_ids, images, event, tokens):
        """A stateless run ended cleanly on this owner: remember what the engine committed there, so the next turn of
        the same conversation can be offered the same owner.  An owner whose cells this process cannot name - the run
        collected nothing, or committed something other than what this run saw - is given back instead."""
        entry = self._cache.get(key)
        if entry is None:
            return
        entry.busy = False
        ids = None if prompt_ids is None or tokens is None else list(prompt_ids) + list(tokens)
        occupied = getattr(event, 'occupied', None)
        if ids is not None and occupied is not None and occupied != len(ids):
            ids = None
        if (ids is None or not ids or len(ids) > OWNER_CELLS
                or min(ids) < 0 or max(ids) >= (1 << 31)):
            self._cache_release(key)
            return
        used = sum(len(record.ids) for other, record in self._records.items() if other != key)
        if used + len(ids) > _RETAINED_IDS:
            self._cache_release(key)          # this host's bookkeeping budget is spent: the next turn starts fresh
            return
        entry.ids, entry.images = ids, list(images) if images is not None else None
        self._cache.move_to_end(key)
        self._records[key] = _Record(array('i', ids), 1, '', '')   # a prefix cache entry carries no answer text

    def _create(self, *, make_room=False):
        if len(self._owners) >= 4:
            if not make_room or not self._prefix or not self._cache_evict():
                raise RuntimeError('no free slots')
        lease = secrets.token_urlsafe(32)
        while lease in self._owners:
            lease = secrets.token_urlsafe(32)
        self._owners[lease] = self._client.new(self._io)
        return lease

    def create(self, *, timeout=5, cancel=None):
        """A lease a caller holds.  A named lease always gets one of the four slots: an idle owner the prefix cache
        was keeping is taken back before this ever answers `no free slots`.
        """
        return self._submit(lambda: self._create(make_room=True), timeout, cancel)

    def drop(self, lease, *, timeout=5, cancel=None):
        def op():
            key = self._explicit(lease)
            wire = self._owner(key)
            self._client.drop(wire, self._io)
            del self._owners[key]
            self._forget(key)
            self._epochs.pop(key, None)
        return self._submit(op, timeout, cancel)

    def reset(self, lease, *, timeout=5, cancel=None):
        def op():
            key = self._explicit(lease)
            wire = self._owner(key)
            self._client.drop(wire, self._io)
            del self._owners[key]
            self._forget(key)
            self._epochs.pop(key, None)
            return self._create(make_room=True)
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
            self._explicit(lease)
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
            sampling=None, logit_bias=None, logprobs=None):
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

        `lease is None` is the stateless path every OpenAI client takes (no `strata_lease`, as `pi` and Open WebUI
        send it).  With the prefix cache off - the default, and the path every request has always taken - the run owns
        an engine slot for its own length and gives it back at its last event.  With the cache on it is offered an
        idle owner this process kept for that conversation, or a fresh one when none of them shares enough cells.
        What is submitted is the prompt this caller rendered: this class never composes a stateless prompt from a
        cached owner's ids, searches for a tail that matches, or copies cells from another owner - re-sending a
        cached owner's committed cells as this request's own prefix would be this process guessing at a conversation
        the client never named, and the exact-prefix rule that makes reuse safe (orin_shared_serve_cuda.hpp:695-701)
        is the engine's, not a guess here.  A cached owner is therefore only ever handed a prompt unchanged, and the
        engine says whether its cells extend it - wholly, or from the deepest checkpoint that does when
        `--orin-shared-checkpoints` is on (705-712).  When nothing extends it (an edited or trimmed history, thinking
        stripped from the previous turn, a picture whose bytes changed, or checkpoints off) the owner is taken back,
        a fresh one created, and the same prompt preflighted once more: a request that named no lease is never
        answered 409 because of this process's own choice of owner.  A stateless run that ends cleanly is kept; one
        that is cancelled is not.
        """
        if logprobs is not None and (type(logprobs) is not int or not 0 <= logprobs <= 20):
            raise ValueError('invalid logprobs top_k')
        if logprobs is not None and not self.supports_logprobs:
            raise Refused('invalid_request')
        run_bias = normalize_logit_bias(logit_bias, getattr(self._client, '_vocab_size', None))
        if run_bias and not self.supports_logit_bias:
            raise Refused('invalid_request')
        session = _Session(self)

        def op(task):
            key = lease
            cached = key is None and self._prefix
            ephemeral = key is None and not cached
            attempts = 0
            while True:
                attempts += 1
                try:
                    if key is None:
                        if cached:
                            key = self._cache_match(prompt, images)
                            if key is None:
                                key = self._cache_obtain()
                            else:
                                # Claimed for this run: an owner with a run on the wire is not this cache's to evict.
                                self._cache_mark(key, True)
                        else:
                            key = self._create()
                    else:
                        key = self._explicit(key)
                    wire = self._owner(key)
                    if task.cancel is not None and task.cancel.is_set():
                        raise TimeoutError('request cancelled before preflight')
                    chosen = prompt
                    if prepare is not None and key == lease:
                        composed = prepare(self._records.get(key))
                        if composed is not None:
                            chosen = composed
                    if not isinstance(chosen, (list, tuple)) or not chosen:
                        raise ValueError('invalid prompt token list')
                    # Freeze the values sent on this pass before handing the session to its caller.
                    chosen = list(chosen)
                    run_images = None
                    run_sampling = dict(sampling) if isinstance(sampling, dict) else sampling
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
                        run_images = list(images)
                        # Named before the run, on the same worker, so no other owner's frame lands between them.
                        self._client.attach(wire, run_images, self._io)
                    kwargs = {}
                    if run_sampling is not None:
                        kwargs['sampling'] = run_sampling
                    if run_bias:
                        kwargs['logit_bias'] = run_bias
                    if logprobs is not None:
                        kwargs['logprobs'] = logprobs
                    cursor = self._client.run(wire, chosen, limit, self._io, **kwargs)
                except Refused as exc:
                    if exc.reason == 'stale':
                        raise WireError('engine rejected a live lease') from exc
                    if cached and exc.reason == 'prefix' and attempts == 1:
                        # This cached owner cannot serve this prompt - its committed cells do not extend it, and no
                        # checkpoint of it does, or this lane has no checkpoints at all.  That is this process having
                        # chosen the wrong owner for a prompt that named no lease, not the client holding a wrong
                        # history: take this owner back and offer the same prompt once more on one that holds nothing.
                        self._cache_release(key)
                        key = None
                        continue
                    if ephemeral and key in self._owners:
                        self._client.drop(self._owners[key], self._io)
                        del self._owners[key]
                    elif cached:
                        self._cache_mark(key, False)   # refused preflight leaves that owner and its cells intact
                    raise
                except WireError:
                    raise
                except Exception:
                    if ephemeral and key in self._owners:
                        self._client.drop(self._owners[key], self._io)
                        del self._owners[key]
                    elif cached:
                        self._cache_mark(key, False)
                    raise
                break
            if cached:
                session._cache_prompt = list(chosen)
                session._cache_images = run_images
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
            # How many cells the engine was asked to read: what this request rendered, or, on a named lease, the
            # prompt that lease's committed ids composed.  The route reports this length, so "reading the prompt"
            # never names a position in a prompt the engine was not given.
            session.submitted_cells = len(chosen)
            task.reply.put((True, session))
            session._serve(cursor, key, ephemeral, task.cancel, (collect or cached) and not ephemeral, cached,
                           chosen, run_images, run_sampling, run_bias, logprobs)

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
                    if not is_ephemeral:
                        key = self._explicit(key)
                    if is_ephemeral:
                        # A batch item that names no lease owns a slot for the length of the batch.  With the prefix
                        # cache on, an idle cached conversation gives that slot back first: a batch is the caller's
                        # explicit work and cached stateless owners are this process's own convenience.
                        key = self._create(make_room=True)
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
        self.submitted_cells = None  # how many cells this run asked the engine to read
        self._cache_prompt = None    # the ids a cached stateless run submitted, for the cache's own record
        self._cache_images = None
        self._tokens = []

    def committed(self):
        """The token ids this run committed, or None when they were not collected."""
        return self._tokens if self._accepted else None

    @property
    def lease(self):
        """The lease this run is on - the caller's, or this run's own temporary owner - or None before acceptance.
        Read-only, for this process's own reporting; it is never put in a response body."""
        return self._key

    def _serve(self, cursor, key, ephemeral, cancel, collect=False, cached=False, prompt=None, images=None,
               sampling=None, logit_bias=None, logprobs=None):
        current_prompt = list(prompt)
        pass_tokens = []             # even ephemeral runs need their exact generated prefix for continuation
        if cached:
            self._cache_prompt = list(self._cache_prompt or [])
        pending = None               # None, 'poll', or 'token'; S_FINISH requires a token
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
                continuing = isinstance(command, tuple) and command[0] == 'continue'
                if not continuing and (self._lifecycle._closing or (cancel is not None and cancel.is_set())):
                    command = 'cancel'
                if continuing:
                    if pending != 'token':
                        # This is a caller error, not a wire failure: leave the run usable for cancellation.
                        self._replies.put((False, _ContinuationStateError('continuation requires a pending token')))
                        continue
                    extra, maximum = command[1], command[2]
                    event = cursor.respond('finish', self._lifecycle._io)
                    if event.kind != 'done':
                        raise WireError('continuation finish did not return done')
                    next_prompt = current_prompt + pass_tokens + extra
                    room = OWNER_CELLS - len(next_prompt)
                    if (room > 0 and maximum > 0 and not self._lifecycle._closing
                            and not (cancel is not None and cancel.is_set())):
                        wire = self._lifecycle._owners[key]
                        if images is not None:
                            self._lifecycle._client.attach(wire, list(images), self._lifecycle._io)
                        limit = min(maximum, room)
                        kwargs = {}
                        if sampling is not None:
                            kwargs['sampling'] = sampling
                        if logit_bias:
                            kwargs['logit_bias'] = logit_bias
                        if logprobs is not None:
                            kwargs['logprobs'] = logprobs
                        cursor = self._lifecycle._client.run(wire, next_prompt, limit, self._lifecycle._io, **kwargs)
                        current_prompt, pass_tokens = next_prompt, []
                        if collect and self._tokens is not None:
                            if len(self._tokens) + len(extra) <= OWNER_CELLS:
                                self._tokens.extend(extra)
                            else:
                                self._tokens = None
                        if cached:
                            self._cache_prompt = list(next_prompt)
                        pending = None
                        deadline = time.monotonic() + self._lifecycle._io
                        self._replies.put((True, (event, True)))
                        continue
                    # This pass is committed but the inserted tokens are not. Use normal terminal cleanup.
                elif command == 'event':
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
                pending = event.kind if event.kind in ('poll', 'token') else None
                if event.kind == 'token':
                    pass_tokens.append(event.token)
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
                    if cached:
                        # A cancelled run committed an unknown amount: the engine took its slot back with S_CANCELLED
                        # (orin_shared_wire.py:497-500), and what it wrote is not a prefix this cache could vouch for.
                        self._lifecycle._cache_forget(key)
                terminal = event.kind in ('done', 'cancelled')
                if terminal and ephemeral and key in self._lifecycle._owners:
                    # No successful HTTP terminal until the temporary owner has
                    # actually been dropped. A failed drop poisons the lifecycle.
                    self._lifecycle._client.drop(self._lifecycle._owners[key], self._lifecycle._io)
                    del self._lifecycle._owners[key]
                if terminal and cached and event.kind == 'done':
                    # _cache_prompt includes earlier passes and injected tokens; only append this pass's tokens.
                    self._lifecycle._cache_finish(key, self._cache_prompt, self._cache_images, event, pass_tokens)
                deadline = time.monotonic() + self._lifecycle._io
                if not self._replies.full():
                    self._replies.put((True, (event, False) if continuing else event))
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
                if not isinstance(result, _ContinuationStateError):
                    self._terminal = True
                raise result
            if isinstance(result, tuple):
                if not result[1]:
                    self._terminal = True
            elif result.kind in ('done', 'cancelled'):
                self._terminal = True
            return result

    def event(self):
        return self._call('event')

    def continue_run(self, extra_tokens, max_new):
        """Finish the pending token and continue on the pinned owner; return (done, started)."""
        return self._call(('continue', list(extra_tokens), int(max_new)))

    def respond(self, action):
        if action not in ('next', 'finish', 'cancel'):
            raise ValueError('invalid action')
        return self._call(action)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if not self._terminal:
            self._call('cancel')
