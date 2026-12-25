"""Serialized transport for the explicit four-owner sampled-MTP wire protocol."""
import math
import os
import queue
import select
import subprocess
import threading
import time
from dataclasses import dataclass

from .orin_shared_wire import MAX_OUTPUT_TOKENS, OWNER_CELLS, PHYSICAL_CELLS, Refused, WireError

_MAX_FRAME = 128
_MAX_INPUT = 4 * OWNER_CELLS * 12 + 4096
_ERRORS = frozenset(("stale", "prefix", "capacity", "invalid_request"))


@dataclass(frozen=True)
class Event:
    kind: str
    token: int | None = None
    prompt: int | None = None
    reused: int | None = None
    generated: int | None = None
    occupied: int | None = None


class _Lease:
    def __init__(self, owner, slot, generation):
        self._owner, self._slot, self._generation = owner, slot, generation
        self._live = True

    @property
    def slot(self):
        """Which of the engine's four slots this batch lease holds (read-only, for this process's own reporting)."""
        return self._slot

    @property
    def generation(self):
        """The engine's generation number for this lease."""
        return self._generation


class _Cursor:
    def __init__(self, run, slot, generation):
        self._run, self._slot, self._generation = run, slot, generation
        # One slot for every token this run may write, plus two: a full reply from one owner cannot block another
        # owner's event stream.  The ceiling is MAX_OUTPUT_TOKENS (orin_shared_wire), now the owner's whole capacity,
        # so the bound is the owner's whole capacity in entries - a bound, not an allocation: the queue holds what a
        # run actually writes.
        self._events = queue.Queue(maxsize=MAX_OUTPUT_TOKENS + 2)
        self._cancel = threading.Event()
        self._terminal = False
        self._call_lock = threading.Lock()
        self._events.put((True, Event('poll')))

    def _get(self, timeout):
        try:
            ok, value = self._events.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError('sampled-MTP batch event timeout') from None
        if not ok:
            self._terminal = True
            raise value
        if value.kind in ('done', 'cancelled'):
            self._terminal = True
        return value

    def event(self, timeout):
        with self._call_lock:
            if self._terminal:
                raise RuntimeError('run ended')
            return self._get(timeout)

    def respond(self, action, timeout):
        if action not in ('next', 'finish', 'cancel'):
            raise ValueError('invalid action')
        with self._call_lock:
            if self._terminal:
                raise RuntimeError('run ended')
            if action == 'cancel':
                if self._slot in self._run.done:
                    return self._get(timeout)
                self._cancel.set()
                # A disconnected client does not need already queued tokens. Free
                # bounded queue space so the batch driver can reach its fence.
                while True:
                    try:
                        self._events.get_nowait()
                    except queue.Empty:
                        break
                deadline = time.monotonic() + timeout
                while True:
                    try:
                        ok, value = self._events.get(timeout=max(.001, min(.05, deadline - time.monotonic())))
                    except queue.Empty:
                        if time.monotonic() >= deadline:
                            raise TimeoutError('sampled-MTP cancellation timeout')
                        continue
                    if not ok:
                        self._terminal = True
                        raise value
                    if value.kind in ('done', 'cancelled'):
                        self._terminal = True
                        return value
                    # Discard stale tokens produced before the cancellation fence.
            return self._get(timeout)


class _BatchRun:
    def __init__(self, client, requests, accepted):
        self.client = client
        self.requests = {r['lease']._slot: r for r in requests}
        self.cursors = {slot: _Cursor(self, slot, request['lease']._generation)
                        for slot, request in self.requests.items()}
        self.active = set(self.cursors)
        self.seen = {slot: 0 for slot in self.cursors}
        self.done = set()
        self.accepted = accepted
        self.prefilled = False      # set when the engine reports every owner's prompt prefilled
        self.thread = None


class Client:
    """Own one child process; a batch driver is the only reader while S_BATCH is active."""

    def __init__(self, process, *, vocab_size):
        if type(vocab_size) is not int or not 1 <= vocab_size <= (1 << 31):
            raise ValueError('invalid tokenizer vocabulary size')
        if process.stdin is None or process.stdout is None:
            raise ValueError('binary stdin and stdout pipes required')
        self._process = process
        self._vocab_size = vocab_size
        self._in, self._out = process.stdin.fileno(), process.stdout.fileno()
        os.set_blocking(self._in, False)
        os.set_blocking(self._out, False)
        self._buffer = b''
        self._lock = threading.Lock()
        self._state = 'starting'
        self._slots = [None] * 4
        self._run = None
        self._reaped = True      # False when the child survived both kills in close()
        self._reap_seconds = 0.0  # how long close() waited to reap the child, whether or not it succeeded
        self._prefill_completions = 0   # batches the engine reported as fully prefilled

    def _enter(self, timeout):
        if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('timeout must be finite and positive')
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('concurrent wire operation')
        return time.monotonic() + timeout

    def _fail(self, message):
        self._state = 'failed'
        for lease in self._slots:
            if lease is not None:
                lease._live = False
        run = self._run
        if run is not None:
            for cursor in run.cursors.values():
                while True:
                    try:
                        cursor._events.get_nowait()
                    except queue.Empty:
                        break
                try:
                    cursor._events.put_nowait((False, WireError(message)))
                except queue.Full:
                    pass
        try:
            self._process.kill()
        except ProcessLookupError:
            pass
        raise WireError(message)

    def _wait(self, fd, writing, deadline):
        poll = select.poll()
        poll.register(fd, select.POLLOUT if writing else select.POLLIN)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._fail('wire timeout')
            try:
                if poll.poll(math.ceil(min(remaining, 3600) * 1000)):
                    return
            except InterruptedError:
                continue
            except (OSError, ValueError):
                self._fail('wire poll failed')

    def _write(self, frame, deadline):
        if len(frame) > _MAX_INPUT:
            self._fail('oversized request frame')
        try:
            data = memoryview(frame.encode('ascii') + b'\n')
        except UnicodeEncodeError:
            self._fail('non-ASCII request frame')
        while data:
            self._wait(self._in, True, deadline)
            try:
                count = os.write(self._in, data)
            except (BlockingIOError, InterruptedError):
                continue
            except OSError:
                self._fail('wire write failed')
            if not count:
                self._fail('wire write failed')
            data = data[count:]

    def _read(self, deadline):
        while b'\n' not in self._buffer:
            if len(self._buffer) > _MAX_FRAME:
                self._fail('oversized wire frame')
            self._wait(self._out, False, deadline)
            try:
                chunk = os.read(self._out, _MAX_FRAME + 1 - len(self._buffer))
            except (BlockingIOError, InterruptedError):
                continue
            except OSError:
                self._fail('wire read failed')
            if not chunk:
                self._fail('wire EOF')
            self._buffer += chunk
        line, self._buffer = self._buffer.split(b'\n', 1)
        if len(line) > _MAX_FRAME:
            self._fail('oversized wire frame')
        try:
            return line.decode('ascii')
        except UnicodeDecodeError:
            self._fail('non-ASCII wire frame')

    def _idle(self, deadline):
        run = self._run
        if run is not None and not run.active and run.thread is not None:
            run.thread.join(max(0.0, deadline - time.monotonic()))
        if self._state != 'idle' or self._run is not None:
            raise RuntimeError('client not idle')

    def _lease(self, lease):
        if (not isinstance(lease, _Lease) or lease._owner is not self or not lease._live or
                self._slots[lease._slot] is not lease):
            raise ValueError('invalid lease')

    @property
    def prefill_completions(self):
        """How many batches the engine reported as fully prefilled (S_PREFILLED_BATCH seen)."""
        return self._prefill_completions

    @property
    def reap_seconds(self):
        """How long close() waited for the child, so a slow exit is not reported as a surviving one."""
        return self._reap_seconds

    def ready(self, timeout):
        deadline = self._enter(timeout)
        try:
            if self._state != 'starting':
                raise RuntimeError('ready already attempted')
            if self._read(deadline) != f'S_READY 2 4 {PHYSICAL_CELLS} {OWNER_CELLS}':
                self._fail('invalid sampled-MTP ready frame')
            self._state = 'idle'
        finally:
            self._lock.release()

    @staticmethod
    def _number(text, low, high):
        if not text.isascii() or not text.isdigit() or len(text) > 20 or (len(text) > 1 and text[0] == '0'):
            raise ValueError('invalid wire number')
        value = int(text)
        if not low <= value <= high:
            raise ValueError('wire number out of range')
        return value

    def new(self, timeout):
        deadline = self._enter(timeout)
        try:
            self._idle(deadline)
            try:
                slot = self._slots.index(None)
            except ValueError:
                raise RuntimeError('no free slots') from None
            self._write(f'S_NEW {slot}', deadline)
            fields = self._read(deadline).split(' ')
            if len(fields) != 3 or fields[:2] != ['S_NEW', str(slot)]:
                self._fail('invalid sampled-MTP new frame')
            generation = self._number(fields[2], 1, (1 << 64) - 1)
            lease = _Lease(self, slot, generation)
            self._slots[slot] = lease
            return lease
        finally:
            self._lock.release()

    def drop(self, lease, timeout):
        deadline = self._enter(timeout)
        try:
            self._idle(deadline)
            self._lease(lease)
            suffix = f'{lease._slot} {lease._generation}'
            self._write('S_DROP ' + suffix, deadline)
            if self._read(deadline) != 'S_DROP ' + suffix:
                self._fail('invalid sampled-MTP drop frame')
            lease._live = False
            self._slots[lease._slot] = None
        finally:
            self._lock.release()

    @staticmethod
    def _float(value, low, high, name):
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError('invalid ' + name)
        return format(float(value), '.9g')

    def _normalize(self, request):
        if not isinstance(request, dict) or set(request) - {'lease', 'prompt', 'max_new', 'sampling'}:
            raise ValueError('invalid sampled-MTP request')
        lease, prompt, maximum = request.get('lease'), request.get('prompt'), request.get('max_new')
        self._lease(lease)
        if not isinstance(prompt, (list, tuple)) or not prompt or len(prompt) > OWNER_CELLS:
            raise ValueError('invalid prompt length')
        if type(maximum) is not int or maximum < 1 or len(prompt) + maximum > OWNER_CELLS:
            raise Refused('capacity')
        if any(type(token) is not int or not 0 <= token < self._vocab_size for token in prompt):
            raise ValueError('invalid prompt token')
        p = request.get('sampling') or {}
        if not isinstance(p, dict) or set(p) - {'seed', 'temperature', 'top_k', 'top_p', 'min_p', 'min_keep',
                                                 'penalty_last_n', 'penalty_repeat', 'penalty_freq', 'penalty_present'}:
            raise ValueError('invalid sampling parameters')
        seed = p.get('seed', 0)
        top_k = p.get('top_k', 0)
        min_keep = p.get('min_keep', 1)
        last_n = p.get('penalty_last_n', 0)
        if type(seed) is not int or not 0 <= seed < (1 << 64):
            raise ValueError('invalid seed')
        if type(top_k) is not int or not 0 <= top_k <= 64:
            raise ValueError('invalid top_k')
        if type(min_keep) is not int or not 1 <= min_keep <= 64:
            raise ValueError('invalid min_keep')
        if type(last_n) is not int or not 0 <= last_n <= 4096:
            raise ValueError('invalid penalty_last_n')
        fields = [str(lease._slot), str(lease._generation), str(maximum), str(seed),
                  self._float(p.get('temperature', 0.0), 0.0, 100.0, 'temperature'), str(top_k),
                  self._float(p.get('top_p', 1.0), 0.0, 1.0, 'top_p'),
                  self._float(p.get('min_p', 0.0), 0.0, 1.0, 'min_p'), str(min_keep), str(last_n),
                  self._float(p.get('penalty_repeat', 1.0), 0.01, 100.0, 'penalty_repeat'),
                  self._float(p.get('penalty_freq', 0.0), -100.0, 100.0, 'penalty_freq'),
                  self._float(p.get('penalty_present', 0.0), -100.0, 100.0, 'penalty_present'),
                  ','.join(map(str, prompt))]
        return {'lease': lease, 'prompt': prompt, 'max_new': maximum, 'clause': ':'.join(fields),
                'prompt_tokens': len(prompt), 'sampling': p}

    def run_batch(self, requests, timeout):
        deadline = self._enter(timeout)
        try:
            self._idle(deadline)
            if not isinstance(requests, (list, tuple)) or not 1 <= len(requests) <= 4:
                raise ValueError('sampled-MTP batches contain one to four requests')
            normalized = [self._normalize(item) for item in requests]
            slots = [r['lease']._slot for r in normalized]
            if len(set(slots)) != len(slots):
                raise ValueError('duplicate owner in sampled-MTP batch')
            frame = 'S_BATCH ' + str(len(normalized)) + ' ' + ' '.join(r['clause'] for r in normalized)
            self._write(frame, deadline)
            reply = self._read(deadline)
            if reply.startswith('S_ERR ') and reply[6:] in _ERRORS:
                raise Refused(reply[6:])
            fields = reply.split(' ')
            if len(fields) != len(normalized) + 2 or fields[:2] != ['S_ACCEPT_BATCH', str(len(normalized))]:
                self._fail('invalid sampled-MTP batch acceptance')
            accepted = {}
            for item in fields[2:]:
                parts = item.split(':')
                if len(parts) != 4:
                    self._fail('invalid sampled-MTP accepted owner')
                try:
                    slot = self._number(parts[0], 0, 3)
                    generation = self._number(parts[1], 1, (1 << 64) - 1)
                    prompt = self._number(parts[2], 1, OWNER_CELLS)
                    reused = self._number(parts[3], 0, prompt)
                except ValueError:
                    self._fail('invalid sampled-MTP accepted owner')
                accepted[slot] = (generation, prompt, reused)
            for request in normalized:
                lease = request['lease']
                if accepted.get(lease._slot, (None, None, None))[:2] != (lease._generation, request['prompt_tokens']):
                    self._fail('sampled-MTP acceptance changed owner identity')
            if self._read(deadline) != 'S_POLL_BATCH':
                self._fail('missing sampled-MTP batch poll')
            run = _BatchRun(self, normalized, accepted)
            self._run = run
            for slot, cursor in run.cursors.items():
                cursor._accepted_reused = accepted[slot][2]
            run.thread = threading.Thread(target=self._drive, args=(run,), daemon=True)
            run.thread.start()
            return {self._slots[slot]: cursor for slot, cursor in run.cursors.items()}
        finally:
            self._lock.release()

    def run(self, lease, prompt, max_new, timeout):
        cursors = self.run_batch([{'lease': lease, 'prompt': prompt, 'max_new': max_new}], timeout)
        return next(iter(cursors.values()))

    def _push(self, run, slot, event):
        cursor = run.cursors[slot]
        while True:
            if cursor._cancel.is_set() and event.kind not in ('done', 'cancelled'):
                return True
            try:
                cursor._events.put((True, event), timeout=.05)
                return True
            except queue.Full:
                if self._state == 'failed':
                    return False

    def _cancel_one(self, run, slot):
        request = run.requests[slot]
        lease = request['lease']
        deadline = time.monotonic() + 120.0
        suffix = f'{slot} {lease._generation}'
        self._write('S_CANCEL ' + suffix, deadline)
        if self._read(deadline) != 'S_CANCELLED ' + suffix:
            self._fail('invalid sampled-MTP cancel acknowledgement')
        run.active.remove(slot)
        lease._live = False
        self._slots[slot] = None
        self._push(run, slot, Event('cancelled'))
        if run.active and self._read(deadline) != 'S_POLL_BATCH':
            self._fail('missing sampled-MTP poll after cancellation')

    def _drive(self, run):
        try:
            while run.active:
                for slot in tuple(run.active):
                    if run.cursors[slot]._cancel.is_set():
                        self._cancel_one(run, slot)
                        if not run.active:
                            break
                if not run.active:
                    break
                deadline = time.monotonic() + 120.0
                self._write('S_NEXT_BATCH', deadline)
                saw_poll = False
                while True:
                    line = self._read(deadline)
                    if line == 'S_POLL_BATCH':
                        saw_poll = True
                        break
                    if line == 'S_PREFILLED_BATCH':
                        # The lane finished every owner's prompt. It is not a poll: the poll that follows it is what
                        # the driver waits for before asking for the next wave.
                        run.prefilled = True
                        continue
                    fields = line.split(' ')
                    if fields and fields[0] == 'S_T' and len(fields) == 4:
                        try:
                            slot = self._number(fields[1], 0, 3)
                            generation = self._number(fields[2], 1, (1 << 64) - 1)
                            token = self._number(fields[3], 0, self._vocab_size - 1)
                        except ValueError:
                            self._fail('invalid sampled-MTP token frame')
                        if slot not in run.active or generation != run.requests[slot]['lease']._generation:
                            self._fail('sampled-MTP token owner mismatch')
                        run.seen[slot] += 1
                        if run.seen[slot] > run.requests[slot]['max_new']:
                            self._fail('sampled-MTP owner exceeded output limit')
                        if not self._push(run, slot, Event('token', token=token)):
                            self._fail('sampled-MTP token queue failed')
                        continue
                    if fields and fields[0] == 'S_DONE' and len(fields) == 7:
                        try:
                            slot = self._number(fields[1], 0, 3)
                            generation = self._number(fields[2], 1, (1 << 64) - 1)
                            prompt = self._number(fields[3], 1, OWNER_CELLS)
                            reused = self._number(fields[4], 0, prompt)
                            generated = self._number(fields[5], 1, OWNER_CELLS)
                            occupied = self._number(fields[6], 1, OWNER_CELLS)
                        except ValueError:
                            self._fail('invalid sampled-MTP done frame')
                        if (slot not in run.active or generation != run.requests[slot]['lease']._generation or
                                prompt != run.requests[slot]['prompt_tokens'] or reused != run.accepted[slot][2] or
                                generated != run.seen[slot] or generated > run.requests[slot]['max_new'] or
                                occupied != prompt + generated):
                            self._fail('sampled-MTP done accounting mismatch')
                        run.active.remove(slot)
                        run.done.add(slot)
                        if not self._push(run, slot, Event('done', prompt=prompt, reused=reused,
                                                           generated=generated, occupied=occupied)):
                            self._fail('sampled-MTP done queue failed')
                        if not run.active:
                            break
                        continue
                    self._fail('unexpected sampled-MTP batch frame')
                if run.active and not saw_poll:
                    self._fail('sampled-MTP batch omitted its poll frame')
            if run.prefilled:
                self._prefill_completions += 1
            self._state = 'idle'
        except Exception as exc:
            if not isinstance(exc, WireError):
                try:
                    self._fail('sampled-MTP batch driver failed: ' + str(exc))
                except WireError as failure:
                    exc = failure
            for cursor in run.cursors.values():
                try:
                    cursor._events.put_nowait((False, exc))
                except queue.Full:
                    pass
        finally:
            self._run = None

    def quit(self, timeout):
        deadline = self._enter(timeout)
        try:
            self._idle(deadline)
            self._write('S_QUIT', deadline)
            if self._read(deadline) != 'S_BYE':
                self._fail('invalid sampled-MTP bye frame')
            try:
                rc = self._process.wait(timeout=max(0, deadline - time.monotonic()))
                if rc != 0 or self._buffer or os.read(self._out, 1):
                    self._fail('unclean sampled-MTP shutdown')
            except (OSError, subprocess.TimeoutExpired):
                self._fail('sampled-MTP shutdown failed')
            self._state = 'closed'
            for lease in self._slots:
                if lease is not None:
                    lease._live = False
        finally:
            self._lock.release()

    def abort(self):
        try:
            self._process.kill()
        except ProcessLookupError:
            pass

    def close(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('concurrent wire operation')
        try:
            if self._state not in ('closed', 'failed'):
                try:
                    self._process.kill()
                except ProcessLookupError:
                    pass
                self._state = 'failed'
            run = self._run
            if run is not None:
                for cursor in run.cursors.values():
                    cursor._cancel.set()
            reaped_from = time.monotonic()
            try:
                try:
                    self._process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    try:
                        self._process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        # An engine that fail-stopped can spend longer than a second releasing device memory.  The reap
                        # is a teardown detail: it is reported on the client and must not replace the error the caller
                        # is already reporting.
                        self._reaped = False
            finally:
                self._process.stdin.close()
                self._process.stdout.close()
            self._reap_seconds = time.monotonic() - reaped_from
        finally:
            self._lock.release()
