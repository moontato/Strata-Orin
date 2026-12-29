"""Private, serialized Orin wire transport; not an HTTP scheduler.

The caller owns scheduling and slot leases: it must serialize complete transactions
(including a run through its terminal event), without waiting indefinitely for this
client. Concurrent/interleaved calls are rejected, not queued. A run is accepted
before its first event is read, so a caller can withhold headers until preflight.
Use binary subprocess pipes, with stderr separately drained or redirected by the
caller. On any wire error the child is killed and this client cannot be reused.
"""

import math
import os
import re
import select
import subprocess
import threading
import time
from dataclasses import dataclass

from serve.logit_bias import normalize as normalize_logit_bias


# The geometry the engine names in its S_READY frame and the ledger behind it are built from: four owners of
# 262,144 cells each over a pool of 1,048,576 physical cells, nothing shared between the owners.
PHYSICAL_CELLS = 1048576
OWNER_CELLS = 262144
# The longest reply this serving stack asks one owner to write: the whole capacity of one owner, which is what
# upstream advertises for a context-bounded route (Service.output_cap, server.py:5057-5066 - "the room the context
# itself leaves"), because the prompt's own cells are taken off per request by the route's clamp
# (orin_shared_http._fit_output) rather than by advertising a smaller cap.  The hard invariant stays the wire's own:
# Client.run below refuses prompt + max_new > OWNER_CELLS, and the engine checks the same rule
# (program/orin_shared_serve.hpp:308; program/orin_shared_mtp_batch.hpp:248, whose handshake refuses a capacity
# above 262144), so no max_new here can ever ask an owner for more cells than it has.  Upstream also keeps
# CTX_SLACK = 8 on its engine's context (server_parts/base.py:221: `strata --serve` rejects prompt + max_new + 8 >
# context); this lane's engine has no such margin - it checks prompt + max_new <= capacity exactly - so no slack is
# taken here, and a prompt of OWNER_CELLS - 1 keeps the one token of room it is owed.
MAX_OUTPUT_TOKENS = OWNER_CELLS
_MAX_FRAME = 128
_MAX_LP_FRAME = 1024
_ERRORS = frozenset(("stale", "prefix", "capacity", "invalid_request"))
_LP_NUMBER = re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z')


class WireError(RuntimeError):
    """The transport failed permanently; its child must not be reused."""


class Refused(RuntimeError):
    """A preflight refusal, before acceptance and without any stream events."""

    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


# Pictures a lease may name for one run: at most 8 per owner, each a 16-hex image id with its grid, and no
# picture over 4096x4096 or 16384 cells - the same limits the engine's parser and reader enforce.
IMAGE_ID_LENGTH = 16
MAX_IMAGES_PER_OWNER = 8
MAX_IMAGE_SIDE = 4096
MAX_IMAGE_CELLS = 16384


def bias_clause(logit_bias, vocab_size=None):
    """Validate a request's token biases and spell the engine's S_BIAS clause."""
    normalized = normalize_logit_bias(logit_bias, vocab_size)
    return ','.join(f'{token}:{bias:g}' for token, bias in sorted(normalized.items()))


def image_clause(images):
    """`id:columns:rows` per picture, joined the way the engine's S_IMG parser reads them ('' for no picture)."""
    if isinstance(images, (str, bytes)):
        raise ValueError("images must be a list of (image id, columns, rows)")
    records = list(images)
    if len(records) > MAX_IMAGES_PER_OWNER:
        raise ValueError("too many pictures for one owner")
    parts = []
    for record in records:
        if not isinstance(record, tuple) or len(record) != 3:
            raise ValueError("invalid image record")
        key, columns, rows = record
        if (not isinstance(key, str) or len(key) != IMAGE_ID_LENGTH or
                any(c not in "0123456789abcdef" for c in key) or
                type(columns) is not int or not 1 <= columns <= MAX_IMAGE_SIDE or
                type(rows) is not int or not 1 <= rows <= MAX_IMAGE_SIDE or columns * rows > MAX_IMAGE_CELLS):
            raise ValueError("invalid image record")
        parts.append(f"{key}:{columns}:{rows}")
    return ";".join(parts)


@dataclass(frozen=True)
class Event:
    kind: str  # poll, token, done, cancelled
    token: int | None = None
    prompt: int | None = None
    reused: int | None = None
    generated: int | None = None
    occupied: int | None = None
    logprob: str | None = None
    drafts_offered: int | None = None
    drafts_accepted: int | None = None


# Sampling one lease's next run draws with: the same ten numbers, in the same order and with the same ranges, as the
# sampled-MTP batch clause and the engine's S_CFG parser
# (engine/include/strata/program/orin_shared_serve.hpp; the ranges match orin_shared_mtp_batch.hpp).  A value this
# function would accept, the engine accepts too - and one it rejects never reaches the wire.
SAMPLING_FIELDS = ("seed", "temperature", "top_k", "top_p", "min_p", "min_keep",
                   "penalty_last_n", "penalty_repeat", "penalty_freq", "penalty_present")
# What an absent field means on the wire.  Together these are the greedy-neutral shape: temperature 0 is the argmax
# path (strata/kernels/sampler.hpp), penalty_last_n 0 asks for no penalty window.  The HTTP route decides its own
# defaults before it gets here; this table only says what a field the caller left out spells on the wire.
SAMPLED_DEFAULT_TOP_K = 20  # upstream GEN default when top_k is omitted
SAMPLING_DEFAULTS = {"seed": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "min_keep": 1,
                     "penalty_last_n": 0, "penalty_repeat": 1.0, "penalty_freq": 0.0, "penalty_present": 0.0}
_SAMPLING_INT = {"seed": (0, 2**64 - 1), "top_k": (0, 64), "min_keep": (1, 64), "penalty_last_n": (0, 4096)}
_SAMPLING_FLOAT = {"temperature": (0.0, 100.0), "top_p": (0.0, 1.0), "min_p": (0.0, 1.0),
                   "penalty_repeat": (0.01, 100.0), "penalty_freq": (-100.0, 100.0),
                   "penalty_present": (-100.0, 100.0)}


def sampling_clause(sampling):
    """The ten sampling numbers in the order the engine's S_CFG parser reads them.

    `sampling` is a mapping; an omitted top_k is 20 for a sampled draw and the greedy-neutral 0 otherwise.
    Other omitted fields use SAMPLING_DEFAULTS. Integers are written as integers, floats with nine significant
    digits (the spelling the sampled-MTP lane writes and `parse_float` reads).
    A wrong type, a bool where a number is expected, a nan or inf, or a value outside the engine's range raises
    ValueError before any frame is written.
    """
    if not isinstance(sampling, dict):
        raise ValueError("sampling must be a mapping of the S_CFG fields")
    unknown = sorted(str(k) for k in sampling if k not in SAMPLING_FIELDS)
    if unknown:
        raise ValueError("unknown sampling field: " + ", ".join(unknown))
    parts = []
    for name in SAMPLING_FIELDS:
        value = sampling[name] if name in sampling else SAMPLING_DEFAULTS[name]
        if name == 'top_k' and name not in sampling and sampling.get('temperature', 0) > 0:
            value = SAMPLED_DEFAULT_TOP_K
        if name in _SAMPLING_INT:
            low, high = _SAMPLING_INT[name]
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"invalid {name}")
            parts.append(str(value))
            continue
        low, high = _SAMPLING_FLOAT[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or isinstance(value, complex):
            raise ValueError(f"invalid {name}")
        number = float(value)
        if not math.isfinite(number) or not low <= number <= high:
            raise ValueError(f"invalid {name}")
        parts.append(format(number, ".9g"))
    return " ".join(parts)


class _Lease:
    def __init__(self, owner, slot, generation):
        self._owner, self._slot, self._generation = owner, slot, generation
        self._live = True
        self._bias_pending = False
        self._bias_tainted = False
        self._sampling_pending = False
        self._sampling_tainted = False
        self._lp_pending = False
        self._lp_tainted = False

    @property
    def slot(self):
        """Which of the engine's four slots this conversation owns.  Read-only, for this process's own reporting
        (server_parts/orin_shared_lifecycle.slot_view); the frames keep using the private fields."""
        return self._slot

    @property
    def generation(self):
        """The engine's generation number for this lease - the one its S_RUN, S_DONE and S_DROP frames carry."""
        return self._generation


class Client:
    """Own a Popen with binary stdin/stdout pipes. Close it even on abandonment."""

    def __init__(self, process, *, vocab_size):
        if type(vocab_size) is not int or not 1 <= vocab_size <= (1 << 31):
            raise ValueError("invalid tokenizer vocabulary size")
        self._vocab_size = vocab_size
        if process.stdin is None or process.stdout is None:
            raise ValueError("binary stdin and stdout pipes required")
        self._process = process
        self._in = process.stdin.fileno()
        self._out = process.stdout.fileno()
        os.set_blocking(self._in, False)
        os.set_blocking(self._out, False)
        self._buffer = b""
        self._lock = threading.Lock()
        self._state = "starting"
        self._slots = [None] * 4
        self._run = None

    def _enter(self, timeout):
        if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("concurrent wire operation")
        return time.monotonic() + timeout

    def _fail(self, message):
        self._state = "failed"
        for lease in self._slots:
            if lease is not None:
                lease._live = False
        try:
            self._process.kill()
        except ProcessLookupError:
            pass
        raise WireError(message)

    def _wait(self, fd, writing, deadline):
        poll = select.poll()  # Linux pipes; unlike select(), no FD_SETSIZE ceiling.
        poll.register(fd, select.POLLOUT if writing else select.POLLIN)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._fail("wire timeout")
            try:
                if poll.poll(math.ceil(min(remaining, 3600) * 1000)):
                    return  # HUP/ERR also wake the I/O, which checks EOF and errors.
            except InterruptedError:
                continue
            except (OSError, ValueError):
                self._fail("wire poll failed")

    def _write(self, frame, deadline):
        data = memoryview(frame.encode("ascii") + b"\n")
        while data:
            self._wait(self._in, True, deadline)
            try:
                count = os.write(self._in, data)
            except (BlockingIOError, InterruptedError):
                continue
            except OSError:
                self._fail("wire write failed")
            if not count:
                self._fail("wire write failed")
            data = data[count:]

    def _read(self, deadline, limit=_MAX_FRAME):
        while b"\n" not in self._buffer:
            if len(self._buffer) > limit:
                self._fail("oversized wire frame")
            self._wait(self._out, False, deadline)
            try:
                chunk = os.read(self._out, limit + 1 - len(self._buffer))
            except (BlockingIOError, InterruptedError):
                continue
            except OSError:
                self._fail("wire read failed")
            if not chunk:
                self._fail("wire EOF")
            self._buffer += chunk
        line, self._buffer = self._buffer.split(b"\n", 1)
        if len(line) > limit:
            self._fail("oversized wire frame")
        try:
            return line.decode("ascii")
        except UnicodeDecodeError:
            self._fail("non-ASCII wire frame")

    def _expect_idle(self):
        if self._state != "idle" or self._run is not None:
            raise RuntimeError("client not idle")

    def _lease(self, lease):
        if not isinstance(lease, _Lease) or lease._owner is not self or not lease._live or self._slots[lease._slot] is not lease:
            raise ValueError("invalid lease")

    def ready(self, timeout):
        deadline = self._enter(timeout)
        try:
            if self._state != "starting":
                raise RuntimeError("ready already attempted")
            if self._read(deadline) != f"S_READY 1 4 {PHYSICAL_CELLS} {OWNER_CELLS}":
                self._fail("invalid ready frame")
            self._state = "idle"
        finally:
            self._lock.release()

    def new(self, timeout):
        deadline = self._enter(timeout)
        try:
            self._expect_idle()
            try:
                slot = self._slots.index(None)
            except ValueError:
                raise RuntimeError("no free slots") from None
            self._write(f"S_NEW {slot}", deadline)
            fields = self._read(deadline).split(" ")
            if len(fields) != 3 or fields[:2] != ["S_NEW", str(slot)]:
                self._fail("invalid new frame")
            gen = self._number(fields[2], 1, (1 << 64) - 1)
            lease = _Lease(self, slot, gen)
            self._slots[slot] = lease
            return lease
        finally:
            self._lock.release()

    def _number(self, text, low, high):
        if not text.isascii() or not text.isdigit() or len(text) > 20 or (len(text) > 1 and text[0] == "0"):
            self._fail("invalid wire number")
        value = int(text)
        if not low <= value <= high:
            self._fail("wire number out of range")
        return value

    def drop(self, lease, timeout):
        deadline = self._enter(timeout)
        try:
            self._expect_idle()
            self._lease(lease)
            suffix = f"{lease._slot} {lease._generation}"
            self._write("S_DROP " + suffix, deadline)
            if self._read(deadline) != "S_DROP " + suffix:
                self._fail("invalid drop frame")
            lease._live = False
            self._slots[lease._slot] = None
        finally:
            self._lock.release()

    def attach(self, lease, images, timeout):
        """Name the pictures this lease's next run carries, or take the names back with an empty list.

        `images` is a sequence of (image id, columns, rows); the id names the file <id>.sve1 in the picture
        directory the engine was started with.  The engine matches these claims against the prompt's
        <|image_pad|> cells at preflight, so this call never decides on its own what a run holds.
        """
        deadline = self._enter(timeout)
        try:
            self._expect_idle()
            self._lease(lease)
            clause = image_clause(images)
            suffix = f"{lease._slot} {lease._generation}"
            self._write(f"S_IMG {suffix} {len(list(images))}" + (f" {clause}" if clause else ""), deadline)
            reply = self._read(deadline)
            if reply.startswith("S_ERR ") and reply[6:] in _ERRORS:
                raise Refused(reply[6:])
            if reply != f"S_IMG {suffix} {len(list(images))}":
                self._fail("invalid picture frame")
        finally:
            self._lock.release()

    def configure(self, lease, sampling, timeout):
        """Name the sampling this lease's next run draws with.

        The frame is not sticky: it configures the next run of this lease, and a run that receives no S_CFG draws
        greedily, exactly as it did before this frame existed.  A lease that is not live is refused as `stale`.
        """
        deadline = self._enter(timeout)
        try:
            self._expect_idle()
            self._lease(lease)
            self._send_sampling(lease, sampling, deadline)
        finally:
            self._lock.release()

    def _send_sampling(self, lease, sampling, deadline):
        clause = sampling_clause(sampling)
        suffix = f"{lease._slot} {lease._generation}"
        self._write(f"S_CFG {suffix} {clause}", deadline)
        reply = self._read(deadline)
        if reply.startswith("S_ERR ") and reply[6:] in _ERRORS:
            if lease._bias_pending:
                lease._bias_tainted = True
                lease._sampling_tainted = lease._sampling_pending
            raise Refused(reply[6:])
        if reply != f"S_CFG {suffix}":
            self._fail("invalid sampling frame")
        lease._sampling_pending = True
        lease._sampling_tainted = False

    def bias(self, lease, logit_bias, timeout):
        """Name the next run's bias; an empty value writes no frame."""
        deadline = self._enter(timeout)
        try:
            self._expect_idle()
            self._lease(lease)
            self._send_logit_bias(lease, logit_bias, deadline)
        finally:
            self._lock.release()

    def _send_logit_bias(self, lease, logit_bias, deadline, *, clause=None):
        if clause is None:
            clause = bias_clause(logit_bias, self._vocab_size)
        if not clause:
            return
        suffix = f'{lease._slot} {lease._generation}'
        self._write(f'S_BIAS {suffix} {clause}', deadline)
        reply = self._read(deadline)
        if reply.startswith('S_ERR ') and reply[6:] in _ERRORS:
            lease._bias_tainted = lease._bias_pending
            lease._sampling_tainted = lease._sampling_pending
            raise Refused(reply[6:])
        if reply != f'S_BIAS {suffix}':
            self._fail('invalid logit bias frame')
        lease._bias_pending = True
        lease._bias_tainted = False

    def _send_logprobs(self, lease, top_k, deadline):
        if type(top_k) is not int or not 0 <= top_k <= 20:
            raise ValueError('invalid logprobs top_k')
        suffix = f'{lease._slot} {lease._generation}'
        self._write(f'S_LP {suffix} {top_k}', deadline)
        reply = self._read(deadline)
        if reply.startswith('S_ERR ') and reply[6:] in _ERRORS:
            raise Refused(reply[6:])
        if reply != f'S_LP {suffix}':
            self._fail('invalid logprobs configuration frame')
        lease._lp_pending = True
        lease._lp_tainted = False

    def run(self, lease, prompt, max_new, timeout, sampling=None, logit_bias=None, logprobs=None):
        deadline = self._enter(timeout)
        try:
            self._expect_idle()
            self._lease(lease)
            if not isinstance(prompt, (list, tuple)) or not prompt:
                raise ValueError("invalid prompt length")
            if type(max_new) is not int or max_new < 1:
                raise ValueError("invalid max_new")
            if len(prompt) + max_new > OWNER_CELLS:
                raise Refused("capacity")
            if any(type(t) is not int or not 0 <= t < self._vocab_size for t in prompt):
                raise ValueError("invalid prompt token")
            clause = bias_clause(logit_bias, self._vocab_size)
            if logprobs is not None and (type(logprobs) is not int or not 0 <= logprobs <= 20):
                raise ValueError('invalid logprobs top_k')
            if ((not clause and lease._bias_tainted) or (sampling is None and lease._sampling_tainted)
                    or (logprobs is None and lease._lp_tainted)):
                # Refused preflight does not consume frames already installed on the owner.
                raise Refused('invalid_request')
            try:
                if sampling is not None:
                    self._send_sampling(lease, sampling, deadline)
                if clause:
                    self._send_logit_bias(lease, logit_bias, deadline, clause=clause)
                if logprobs is not None:
                    self._send_logprobs(lease, logprobs, deadline)
                suffix = f"{lease._slot} {lease._generation}"
                self._write(f"S_RUN {suffix} {max_new} " + ",".join(map(str, prompt)), deadline)
                reply = self._read(deadline)
                if reply.startswith("S_ERR ") and reply[6:] in _ERRORS:
                    lease._bias_tainted = lease._bias_pending
                    if lease._bias_pending:
                        lease._sampling_tainted = lease._sampling_pending
                    raise Refused(reply[6:])
            except Refused:
                if logprobs is not None or lease._lp_pending:
                    lease._lp_tainted = lease._lp_pending
                    lease._bias_tainted = lease._bias_pending
                    lease._sampling_tainted = lease._sampling_pending
                raise
            if reply != "S_ACCEPT " + suffix:
                self._fail("invalid acceptance frame")
            lease._bias_pending = False
            lease._bias_tainted = False
            lease._sampling_pending = False
            lease._sampling_tainted = False
            lease._lp_pending = False
            lease._lp_tainted = False
            cursor = Run(self, lease, len(prompt), max_new, logprobs)
            self._run = cursor
            return cursor
        finally:
            self._lock.release()

    def quit(self, timeout):
        deadline = self._enter(timeout)
        try:
            self._expect_idle()
            self._write("S_QUIT", deadline)
            if self._read(deadline) != "S_BYE":
                self._fail("invalid bye frame")
            try:
                rc = self._process.wait(timeout=max(0, deadline - time.monotonic()))
                if rc != 0 or self._buffer or os.read(self._out, 1):
                    self._fail("unclean wire shutdown")
            except (OSError, subprocess.TimeoutExpired):
                self._fail("wire shutdown failed")
            self._state = "closed"
            for lease in self._slots:
                if lease is not None:
                    lease._live = False
        finally:
            self._lock.release()

    def abort(self):
        """Immediately kill the child without waiting for or taking the wire lock."""
        try:
            self._process.kill()
        except ProcessLookupError:
            pass

    def close(self):
        """Fail-stop an abandoned client, then reap its child."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("concurrent wire operation")
        try:
            if self._state not in ("closed", "failed"):
                try:
                    self._process.kill()
                except ProcessLookupError:
                    pass
                self._state = "failed"
            try:
                self._process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=1)
            finally:
                self._process.stdin.close()
                self._process.stdout.close()
        finally:
            self._lock.release()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class Run:
    """Read one event, then respond exactly once to each poll/token.

    respond('cancel', timeout) drains the matching acknowledgment before reuse. If a
    disconnect happens while waiting for an event, first read it with a deadline;
    on timeout the transport fails closed. Never abandon an active cursor.
    """

    def __init__(self, client, lease, prompt, max_new, logprobs=None):
        self._client, self._lease = client, lease
        self._prompt, self._max_new = prompt, max_new
        self._logprobs = logprobs
        # This run's clock, started the moment S_ACCEPT came back: the engine reads the prompt's fresh cells from
        # here on, and it is the only start point the serving route can see.  Every timing this lane reports -
        # prefill up to the first generated token, decode from that token to S_DONE - is measured from this instant.
        self.started = time.perf_counter()
        self._generated = self._polls = 0
        self._pending = None
        self._started_tokens = False
        self._terminal = False

    def event(self, timeout):
        c = self._client
        deadline = c._enter(timeout)
        try:
            self._check()
            if self._pending is not None:
                raise RuntimeError("event requires a response")
            return self._read_event(deadline, None)
        finally:
            c._lock.release()

    def respond(self, action, timeout):
        c = self._client
        deadline = c._enter(timeout)
        try:
            self._check()
            if self._pending is None or action not in ("next", "cancel", "finish"):
                raise RuntimeError("invalid event response")
            if action == "finish" and self._pending != "token":
                raise RuntimeError("finish requires a token")
            suffix = f"{self._lease._slot} {self._lease._generation}"
            c._write(f"S_{action.upper()} {suffix}", deadline)
            previous = self._pending
            self._pending = None
            return self._read_event(deadline, (action, previous))
        finally:
            c._lock.release()

    def _check(self):
        if self._terminal or self._client._run is not self or self._client._state != "idle":
            raise RuntimeError("run not active")

    def _read_event(self, deadline, response):
        c = self._client
        fields = c._read(deadline).split(" ")
        suffix = [str(self._lease._slot), str(self._lease._generation)]
        if len(fields) < 3 or fields[1:3] != suffix:
            c._fail("mismatched event frame")
        kind = fields[0]
        action, previous = response if response else (None, None)
        if kind == "S_CANCELLED" and len(fields) == 3 and action == "cancel":
            self._lease._live = False
            c._slots[self._lease._slot] = None
            return self._end(Event("cancelled"))
        if kind == "S_POLL" and len(fields) == 3 and not self._started_tokens and action in (None, "next"):
            self._polls += 1
            if self._polls > self._prompt + 1:
                c._fail("too many polls")
            self._pending = "poll"
            return Event("poll")
        if kind == "S_T" and len(fields) == 4 and action == "next" and previous in ("poll", "token") and self._generated < self._max_new:
            token = c._number(fields[3], 0, c._vocab_size - 1)
            self._started_tokens = True
            self._generated += 1
            self._pending = "token"
            clause = None
            if self._logprobs is not None:
                line = c._read(deadline, _MAX_LP_FRAME)
                prefix = 'S_LP ' + ' '.join(suffix) + ' '
                if not line.startswith(prefix):
                    c._fail('mismatched logprobs frame')
                clause = line[len(prefix):]
                fields_lp = clause.split(' ')
                try:
                    if clause != 'nan':
                        if (not _LP_NUMBER.fullmatch(fields_lp[0]) or not math.isfinite(float(fields_lp[0]))
                                or len(fields_lp) - 1 > self._logprobs):
                            raise ValueError
                        for pair in fields_lp[1:]:
                            ident, separator, number = pair.partition(':')
                            if (not separator or not ident.isascii() or not ident.isdigit() or len(ident) > 10 or
                                    int(ident) >= c._vocab_size or not _LP_NUMBER.fullmatch(number) or
                                    not math.isfinite(float(number))):
                                raise ValueError
                except (ValueError, OverflowError):
                    c._fail('invalid logprobs clause')
            return Event("token", token=token, logprob=clause)
        if kind == "S_DONE" and len(fields) in (7, 9) and previous == "token" and (action == "finish" or (action == "next" and self._generated == self._max_new)):
            prompt, reused, generated, occupied = [c._number(x, 0, OWNER_CELLS) for x in fields[3:7]]
            offered = accepted = None
            if len(fields) == 9:
                offered = c._number(fields[7], 0, 3 * OWNER_CELLS)
                accepted = c._number(fields[8], 0, OWNER_CELLS)
                if accepted > offered or accepted >= generated or offered > 3 * generated:
                    c._fail("incoherent draft counters")
            min_polls = 2 if reused < prompt else 1
            if (prompt != self._prompt or reused > prompt or not min_polls <= self._polls <= prompt - reused + 1
                    or generated != self._generated or occupied != prompt + generated):
                c._fail("incoherent done counters")
            return self._end(Event("done", prompt=prompt, reused=reused, generated=generated, occupied=occupied,
                                   drafts_offered=offered, drafts_accepted=accepted))
        c._fail("unexpected event frame")

    def _end(self, event):
        self._terminal = True
        self._client._run = None
        return event
