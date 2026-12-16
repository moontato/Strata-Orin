"""Private FIFO lifecycle for one already-ready Orin wire client.

Construct after Client.ready(), and always close (or use as a context manager).
All wire calls happen on one worker. `timeout` bounds waiting in the FIFO, not
wire execution; `io_timeout` bounds each wire call and idle accepted sessions.
Accepted runs must be used as context managers. A caller must consume events and
respond to poll/token events; exiting early cancels and fences the owner. Closing
rejects queued work and cooperatively cancels an active run. It waits at most
`2 * io_timeout + 2` seconds; failure to finish is reported, never restarted.
"""
import math
import queue
import secrets
import threading
import time
from collections import deque

from server_parts.orin_shared_wire import WireError


class Closed(RuntimeError):
    pass


class _Task:
    def __init__(self, operation, deadline):
        self.operation, self.deadline = operation, deadline
        self.reply = queue.Queue()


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
        self._closing = False
        self._failed = False
        self._close_error = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _submit(self, operation, timeout, cancel=None):
        if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('invalid timeout')
        task = _Task(operation, time.monotonic() + timeout)
        with self._condition:
            if self._closing or self._failed:
                raise Closed('lifecycle closed')
            if len(self._queue) >= self._limit:
                raise RuntimeError('queue full')
            self._queue.append(task)
            self._condition.notify()
            while task in self._queue:
                if cancel is not None and cancel.is_set():
                    self._queue.remove(task)
                    raise TimeoutError('queue cancelled')
                remaining = task.deadline - time.monotonic()
                if remaining <= 0:
                    self._queue.remove(task)
                    raise TimeoutError('queue timeout')
                self._condition.wait(min(remaining, .05))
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
                try:
                    if time.monotonic() >= task.deadline:
                        raise TimeoutError('queue timeout')
                    value = task.operation()
                    task.reply.put((True, value))
                except Exception as exc:
                    task.reply.put((False, exc))
                    if isinstance(exc, WireError):
                        self._failed = True
                        break
        finally:
            self._owners.clear()
            with self._condition:
                self._closing = True
                while self._queue:
                    self._queue.popleft().reply.put((False, Closed('lifecycle closed')))
                self._condition.notify_all()
            try:
                self._client.close()
            except Exception as exc:
                self._failed = True
                self._close_error = exc

    def _owner(self, lease):
        try:
            return self._owners[lease]
        except (KeyError, TypeError):
            raise ValueError('invalid lease') from None

    def _create(self):
        if len(self._owners) >= 4:
            raise RuntimeError('no free slots')
        wire = self._client.new(self._io)
        lease = secrets.token_urlsafe(32)
        while lease in self._owners:
            lease = secrets.token_urlsafe(32)
        self._owners[lease] = wire
        return lease

    def create(self, *, timeout=5, cancel=None):
        return self._submit(self._create, timeout, cancel)

    def drop(self, lease, *, timeout=5, cancel=None):
        def op():
            wire = self._owner(lease)
            self._client.drop(wire, self._io)
            del self._owners[lease]
        return self._submit(op, timeout, cancel)

    def reset(self, lease, *, timeout=5, cancel=None):
        def op():
            wire = self._owner(lease)
            self._client.drop(wire, self._io)
            del self._owners[lease]
            return self._create()
        return self._submit(op, timeout, cancel)

    def run(self, lease, prompt, max_new, *, timeout=5, cancel=None):
        """Accept a run before returning its context manager; None means ephemeral."""
        session = _Session(self)
        def op():
            ephemeral = lease is None
            key = self._create() if ephemeral else lease
            try:
                wire = self._owner(key)
                cursor = self._client.run(wire, prompt, max_new, self._io)
            except Exception:
                if ephemeral and key in self._owners:
                    self._client.drop(self._owners.pop(key), self._io)
                raise
            # The submitter receives acceptance before this worker serves events.
            session._accepted.put((True, None))
            try:
                session._serve(cursor, key)
            finally:
                if ephemeral and key in self._owners:
                    self._client.drop(self._owners.pop(key), self._io)
        # Acceptance must be returned while the worker remains in the transaction.
        def start():
            try:
                op()
            except Exception as exc:
                session._accepted.put((False, exc))
                raise
        task = _Task(start, time.monotonic() + timeout)
        # Reuse FIFO submission on a short-lived helper: it waits for transaction end.
        def submit():
            try:
                self._submit(start, timeout, cancel)
            except Exception as exc:
                session._accepted.put((False, exc))
        threading.Thread(target=submit, daemon=True).start()
        ok, value = session._accepted.get()
        if not ok:
            raise value
        return session

    def close(self):
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        self._thread.join(2 * self._io + 2)
        if self._thread.is_alive():
            raise RuntimeError('worker did not stop; child state unknown')
        if self._close_error is not None:
            raise RuntimeError('client close failed') from self._close_error

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class _Session:
    def __init__(self, lifecycle):
        self._lifecycle = lifecycle
        self._accepted = queue.Queue()
        self._commands = queue.Queue()
        self._replies = queue.Queue()
        self._terminal = False

    def _serve(self, cursor, key):
        pending = False
        try:
            while True:
                try:
                    command = self._commands.get(timeout=min(.05, self._lifecycle._io))
                except queue.Empty:
                    if not self._lifecycle._closing and time.monotonic() < deadline:
                        continue
                    command = 'cancel'
                try:
                    if command == 'cancel' and not pending:
                        event = cursor.event(self._lifecycle._io)
                        pending = event.kind in ('poll', 'token')
                        if not pending:
                            self._replies.put((True, event))
                            return
                    event = cursor.event(self._lifecycle._io) if command == 'event' else cursor.respond(command, self._lifecycle._io)
                    pending = event.kind in ('poll', 'token')
                    if event.kind == 'cancelled':
                        self._lifecycle._owners.pop(key, None)
                    self._replies.put((True, event))
                    if event.kind in ('done', 'cancelled'):
                        return
                    deadline = time.monotonic() + self._lifecycle._io
                except Exception as exc:
                    self._replies.put((False, exc))
                    raise
        finally:
            self._terminal = True

    def _call(self, command):
        if self._terminal:
            raise RuntimeError('run ended')
        self._commands.put(command)
        while True:
            try:
                ok, result = self._replies.get(timeout=.05)
                break
            except queue.Empty:
                if self._terminal or not self._lifecycle._thread.is_alive():
                    raise Closed('run ended')
        if not ok:
            raise result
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
