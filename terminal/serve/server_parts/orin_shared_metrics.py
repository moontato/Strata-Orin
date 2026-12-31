"""What the Orin shared-serving route knows about its own runs, in the shapes serve's dashboard reads.

One record serves every read route: GET /metrics (JSON, or vLLM's Prometheus text when the scraper asks for it),
GET /metrics/prometheus (llama.cpp's metric names), GET /status, GET /v1/status, GET /v1/telemetry, GET /props,
GET /slots and GET /api/health.  The keys and the wording follow serve (serve/server.py: Service.metrics at 5775,
Service.prometheus at 5842, Service.v1_status at 5894, and the routes at 8026-8049, 8266, 8285, 8301-8364), and the
Prometheus text comes from serve/prometheus.py unchanged, so a Monitor tab or a Grafana panel written for
`strata --serve` reads this server with the same names.

What this lane cannot measure stays null, and is named, never guessed:

  * no position while the prompt is read *on the wire* - S_POLL carries no numbers, only that a chunk landed
    (orin_shared_wire.py:490-496).  The position comes from the engine's stderr instead, on the per-commit line the
    serving loop writes for every block it commits (generate.cpp:14840: `slot=.. generation=.. old_cells=.. cells=..
    dispatch=prefill`), which the bootstrap reads out of the pipe (`forward_engine_stderr(..., on_commit=...)`) and
    hands to `prefill_commit` below.  Until the first such line for a run reaches this record, live.prompt_read,
    live.prompt_total and live.reused are null, and S_DONE's reused is the only reused figure there is;
  * serial MTP runs report draft counters on S_DONE; non-MTP and sampled-MTP batch runs do not report them,
    so those records retain null rather than claiming a zero-count run;
  * no engine clock and no engine prefill rate - every millisecond recorded here is this process's own, from the
    acceptance frame the wire stamped (orin_shared_wire.Run.started, carried as _Session.started_at) to the done
    frame, which is the same fallback serve uses for an engine that sends no DONE.

The four slots are reported as the lane really has them: four owners, at most one run in flight on the lifecycle's
single worker, each owner's cells its own (orin_shared_kv_pool: 4 x 262,144).  Nothing kept here holds a prompt, an
answer, a tool argument or a key - ids, counts and durations only.
"""
import collections
import threading
import time

from serve.server_parts.base import RATE_MIN_SPAN_S, RATE_WINDOW_S


HISTORY_KEEP = 500          # serve's own bound on finished requests (server.py:4675)
SHOWN = 12                  # /metrics shows the last 12; ?requests=all shows every one kept (server.py:8048)
SLOT_LIMIT = 4              # the engine's four slots (orin_shared_wire.Client._slots, orin_shared_kv_pool slot_count)
DIALECTS = ('/v1/chat/completions', '/v1/messages', '/v1/responses')


def _structured_output():
    # JSON schema uses optional jsonschema; without it only the root JSON-object condition is checked.
    return {'formats': ['json_object', 'json_schema'], 'method': 'prompt_and_validate',
            'constrained_decoding': False, 'stream_buffered': True,
            'schema_validation': 'jsonschema_if_available_else_object_only'}


def _num(value, default=None):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else default


def _conversation_cache_view(engine, hist, totals):
    """The Monitor's Conversation cache card, in the keys serve builds at server_parts/engines.py:402.

    Served from what this lane knows: its KV is each owner's own session, preallocated at start and never parked,
    so `enabled` is False, `budget_mib` and `slots` are null and there is no parked/disk state to report.  What the
    engine did report - the cells a run's owner already held - is in reused_tokens, requests_reused and last_reused.
    """
    last = hist[-1] if hist else None
    return {'enabled': False, 'budget_mib': None, 'slots': None, 'requests': len(hist),
            'requests_reused': sum(1 for r in hist if (r.get('reused') or 0) > 0),
            'reused_tokens': totals.get('reused', 0), 'prompt_tokens': totals.get('prompt_tokens', 0),
            'last_reused': last.get('reused') if last else None,
            'last_prompt': last.get('prompt_tokens') if last else None}


class OrinMetrics:
    """The live state, the finished requests and the running totals of one shared-serving process.

    `ready()` says the engine is still there, `vision()` whether a picture lane is wired, and `queue_view()` is the
    lifecycle's own read-only look at its FIFO (how many calls wait their turn, whether one is running, how many
    owners are held); without it `live.queued` reports 0 and the slots report no held owners rather than guessing.
    `telemetry=True` samples the machine with serve's own sampler (serve/telemetry.py) - see `hardware()`.
    """

    def __init__(self, *, model, context, output_cap, ready=lambda: True, vision=lambda: False,
                 queue_view=None, slot_view=None, started=None, telemetry=False, family=None,
                 chat_template=None, chat_template_caps=None,
                 history_keep=HISTORY_KEEP, shown=SHOWN, clock=None):
        self.model, self.context, self.output_cap = model, context, output_cap
        self.family = family
        self.chat_template, self.chat_template_caps = chat_template, chat_template_caps
        self._shown = shown
        self.api_key = None        # set by the handler: whether this server asks for a key at all
        self._ready, self._vision = ready, vision
        self._queue_view, self._slot_view = queue_view, slot_view
        self._clock = clock or time.time
        self.started_at = self._clock() if started is None else started
        self.lock = threading.Lock()
        self.status = {'busy': False, 'queued': 0}          # what the lane is doing right now (GET /status)
        self.live = {}                                      # row id -> the running request's own row
        self.history = collections.deque(maxlen=history_keep)
        self.totals = {'since': self.started_at, 'requests': 0, 'prompt_tokens': 0, 'reused': 0,
                       'output_tokens': 0, 'prompt_ms': 0.0, 'decode_ms': 0.0,
                       'drafts_offered': 0, 'drafts_accepted': 0,
                       'cancels': 0, 'refusals': 0, 'errors': 0,
                       'tool_calls_unread': 0, 'tool_args_repaired': 0, 'tool_markup_retries': 0}
        self.last_timings = None
        self.last_request_at = None
        # The two llama.cpp throughput gauges are averages over the window between two scrapes, so an idle server
        # reports 0 rather than its lifetime average (serve/server.py:5849-5856); the same bucket is kept here.
        self.scrape_bucket = (0, 0.0, 0, 0.0)
        self.telemetry_on = bool(telemetry)
        self._prefill_seen = False           # set by the first prefill commit the engine named
        self._telemetry = None
        self._latencies = None                              # serve.prometheus.Latencies, made on first use

    # ---------------------------------------------------------------- the running request

    def begin(self, *, prompt_tokens, max_new, request_id=None):
        """Start the live record of a run this process has just asked the engine for.  The row is what the request's
        own progress lines and every read route share - one row, one truth, as serve's status row is (server.py:6687)."""
        row = {'id': request_id, 'busy': True, 'phase': 'reading the prompt', 'prompt_tokens': prompt_tokens,
               'prompt_total': prompt_tokens, 'prompt_read': None, 'generated': 0, 'started': self._clock(),
               'first_token': None, 'max_tokens': max_new, 'reused': None, 'prefill': None,
               'prefill_tok_s_mean': None, 'slot': None, 'rate': [], 'done': False}
        with self.lock:
            self.live[id(row)] = row
            self.status = {**self.status, 'busy': True, 'queued': self._waiting(), 'phase': row['phase'],
                           'prompt_tokens': prompt_tokens, 'prompt_total': prompt_tokens, 'prompt_read': None,
                           'generated': 0, 'started': row['started'], 'first_token': None, 'max_tokens': max_new,
                           'reused': None, 'prefill_tok_s_mean': None}
            self.last_request_at = row['started']
        return row

    def first_token(self, row):
        if row['first_token'] is None:
            row['first_token'] = self._clock()
            if self.live.get(id(row)) is row:
                self.status['first_token'] = row['first_token']

    def step(self, row, *, phase, generated):
        """One wire step: a prefill chunk (S_POLL) or a generated token (S_T).  The phase and count are kept current
        on every step; the rate sample is kept to one per 50 ms, which is finer than any reader of it, so a 262 Ki-token
        run carries thousands of samples and not hundreds of thousands."""
        row['phase'], row['generated'] = phase, generated
        now = self._clock()
        if not row['rate'] or now - row['rate'][-1][0] >= 0.05:
            row['rate'].append((now, generated))
            if len(row['rate']) > 4096:                 # a bounded sample list, not a run-length one
                del row['rate'][:len(row['rate']) - 4096]
        if self.live.get(id(row)) is row:
            self.status.update(phase=phase, generated=generated)

    def note_prompt_total(self, row, cells):
        """The prompt this run actually carries, when it is longer than the one the request rendered: a lease's
        continuation composes the previous turn's committed tokens on the lifecycle worker (orin_shared_http's
        `prepare`), and that is what the engine reads chunk by chunk.  Without this a position read past the rendered
        prompt looks like it overran its own prompt."""
        if type(cells) is int and cells > row['prompt_total']:
            row['prompt_total'] = cells

    def prompt_progress(self, row):
        """(cells read, cells in the prompt) while this run reads its prompt, or None until the engine names one -
        serve's own shape for it, `engine.progress` (server.py:915, read at 6417-6418 and 5806-5807)."""
        read, total = row.get('prompt_read'), row.get('prompt_total')
        return (read, total) if read is not None and total else None

    def _slot_map(self):
        try:
            view = (self._slot_view() or {}) if self._slot_view is not None else {}
        except Exception:
            return {}
        return view if isinstance(view, dict) else {}

    def _reading_row(self, slot, generation, slots):
        """The run an engine commit belongs to, or None when that cannot be said.  A commit lands only on a request
        still reading its prompt: on the slot the commit names when the run knows its slot, or - while the lease has
        not been named back to this thread yet - when this process has exactly one request reading.  If the owner on
        that slot carries a different generation from the one the commit names, the line is from a run that has
        already ended and is dropped rather than applied to the wrong request."""
        reading = [row for row in self.live.values()
                   if row.get('busy') and not row.get('done') and row.get('first_token') is None]
        if not reading:
            return None
        if slot is None:
            return reading[0] if len(reading) == 1 else None
        named = [row for row in reading if row.get('slot') == slot]
        if named:
            row = named[0]
        elif len(reading) == 1 and reading[0].get('slot') is None:
            row = reading[0]
        else:
            return None
        held = (slots.get(row.get('slot')) or {}).get('generation')
        if isinstance(held, int) and isinstance(generation, int) and held != generation:
            return None
        return row

    def prefill_commit(self, *, slot=None, generation=None, old_cells=None, cells=None):
        """One commit of a prompt being read, named by the engine on its stderr: the conversation owner held
        `old_cells` before it and holds `cells` after (generate.cpp:14840's witness line with dispatch=prefill, which
        is what the bootstrap parses it out of).  This is the only prompt position this lane has: the wire's S_POLL
        says only that a chunk landed.

        The first commit for a run names the cells that owner already held - the reused prefix, the same number the
        run's S_DONE reports at the end - and starts the clock.  Every later commit moves the read position and gives
        the mean: cells read *after* that first commit over the time since it, so the first chunk - already read when
        that clock started - is in neither number and nothing is counted that was not measured over the span it took.
        Before a second commit there is no span, so the mean is null rather than a division by zero.

        True when a running request took the commit, False when it was dropped: a commit that is not one of reading
        the prompt, a slot no reading request of this process is on, an owner whose generation has moved on, a read
        that stands still a second time, or numbers that do not add up.
        """
        if type(old_cells) is not int or type(cells) is not int or old_cells < 0 or cells < old_cells:
            return False                            # the engine's own counters, or a read going backwards
        if cells > self.context:
            return False                    # more cells committed than this context has room for
        for value in (slot, generation):
            # The engine always names both; None is a caller that does not know them, and matching then falls back
            # to the one request this record has reading its prompt.
            if value is not None and (type(value) is not int or value < 0):
                return False
        slots = self._slot_map()          # read before this record's lock, as the slot rows do
        with self.lock:
            row = self._reading_row(slot, generation, slots)
            if row is None:
                return False
            # A commit that adds no cell names no new reading position, so a second one says nothing.  The first one
            # is still worth taking: the serving loop can complete a prompt read with nothing to write, when the
            # whole prompt was this owner's prefix already, and that line is the only place this lane gets to say so.
            if cells == old_cells and row['prefill'] is not None:
                return False
            now = self._clock()
            base = row['prefill']
            if base is None:
                row['prefill'] = {'baseline': old_cells, 'anchor_cells': cells, 'at': now, 'commits': 1}
                row['reused'] = old_cells
            else:
                base['commits'] += 1
                span, read = now - base['at'], cells - base['anchor_cells']
                row['prefill_tok_s_mean'] = read / span if span > 0 and read > 0 else None
            row['prompt_read'] = min(cells, row['prompt_total'])
            row['prefill_cells'] = cells
            self._prefill_seen = True
            if self.live.get(id(row)) is row:
                self.status.update(prompt_read=row['prompt_read'], prompt_total=row['prompt_total'],
                                   reused=row['reused'], prefill_tok_s_mean=row['prefill_tok_s_mean'])
            return True

    def finish(self, row, *, finish, prompt_tokens=None, reused=None, generated=None, reasoning_tokens=None,
               prompt_ms=None, decode_ms=None, first_engine_token_s=None, timings=None, unread=0, args_repaired=0,
               counted=True, drafts_offered=None, drafts_accepted=None):
        """The run is over (answered, capped, stopped at a sequence, cancelled, or lost).  Its record goes into the
        history and, when it did engine work, into the totals - a request the engine never accepted is not a run
        (abandon() covers those).

        `prompt_ms` and `decode_ms` are spans this route measured on its own clock - acceptance to the first
        generated token, and that token to the DONE frame - not numbers the engine sent: this wire carries no clock.
        `decode_tok_s` follows serve's rule for them (server.py:7101-7102: the tokens after the first, over the span
        between the first and the last, so a one-token answer reports no rate), and the `[strata] done:` log line
        keeps serve's further floor of RATE_MIN_SPAN_S on the same span, so a reply too short to time says "no speed"
        out loud rather than a large number.
        """
        row['done'] = True
        if row.get('recorded'):
            return None                      # one record per run, whichever path gets here first
        row['recorded'] = True
        now = self._clock()
        prompt = prompt_tokens if prompt_tokens is not None else row['prompt_tokens']
        out = generated if generated is not None else row['generated']
        record = {'id': row['id'], 'time': row['started'], 'duration_s': round(now - row['started'], 1),
                  'finish': finish, 'prompt_tokens': prompt, 'prompt_total': row['prompt_total'], 'reused': reused,
                  # the position the engine's commit lines measured, or what S_DONE's reused says about it when no
                  # commit line reached this record (serve reads the engine's own position here, server.py:7097)
                  'prompt_read': row['prompt_read'] if row.get('prompt_read') is not None
                  else (None if reused is None else max(0, prompt - reused)),
                  'prefill_tok_s_mean': row.get('prefill_tok_s_mean'),
                  'output_tokens': out, 'engine_generated': out if generated is not None else None,
                  'first_engine_token_s': first_engine_token_s,
                  'reasoning_tokens': reasoning_tokens,
                  'prompt_ms': None if prompt_ms is None else round(prompt_ms, 1),
                  'decode_ms': None if decode_ms is None else round(decode_ms, 1),
                  # serve's rule for this number (server.py:7101-7102): the tokens the engine generated over the
                  # decode span, null for a one-token answer - there is no first-to-last span to divide by (a 1-token
                  # probe once printed 1,250 tok/s upstream).  The span is this process's clock from the first
                  # generated token to the DONE frame, because this wire carries no engine clock.
                  'decode_tok_s': (round(out / (decode_ms / 1000), 1) if out and out >= 2 and decode_ms and
                                   decode_ms > 0 else None),
                  'drafts_offered': drafts_offered, 'drafts_accepted': drafts_accepted}
        with self.lock:
            self.live.pop(id(row), None)
            if not self.live:
                self.status = {'busy': False, 'queued': self._waiting()}
            self.history.append(record)
            self.last_request_at = now
            if finish == 'cancel':
                self.totals['cancels'] += 1
            elif finish in ('error', 'timeout'):
                self.totals['errors'] += 1
            if counted:
                t = self.totals
                t['requests'] += 1
                t['prompt_tokens'] += prompt or 0
                t['reused'] += reused or 0
                t['output_tokens'] += out or 0
                t['prompt_ms'] += prompt_ms or 0.0
                t['decode_ms'] += decode_ms or 0.0
                if drafts_offered is not None:
                    t['drafts_offered'] += drafts_offered
                if drafts_accepted is not None:
                    t['drafts_accepted'] += drafts_accepted
                t['tool_calls_unread'] += unread or 0
                t['tool_args_repaired'] += args_repaired or 0
            if timings:
                self.last_timings = dict(timings, at=int(now))
            self._observe(row, out, decode_ms, now)
        return record

    def abandon(self, row):
        """The engine never accepted this run (a refusal, a timeout in the queue, a disconnect before preflight):
        it is not a finished request and it is not in the totals."""
        row['done'] = True
        row['recorded'] = True
        with self.lock:
            self.live.pop(id(row), None)
            if not self.live:
                self.status = {'busy': False, 'queued': self._waiting()}
            self.totals['refusals'] += 1

    # ---------------------------------------------------------------- the rates

    def _rate_of(self, row, now):
        """tok/s over the last RATE_WINDOW_S seconds, serve's own formula (server.py:5704-5713): the span between
        two samples when there is one wide enough, otherwise the whole-request mean with the span floored at
        RATE_MIN_SPAN_S."""
        if not row.get('busy') or not row.get('first_token') or row.get('done'):
            return 0.0
        rate = row.get('rate') or []
        newest = rate[-1] if rate else None
        oldest = next(((t, g) for t, g in rate if now - t <= RATE_WINDOW_S), None)
        if newest and oldest and newest[0] - oldest[0] >= RATE_MIN_SPAN_S:
            return max(0.0, (newest[1] - oldest[1]) / (newest[0] - oldest[0]))
        return row['generated'] / max(RATE_MIN_SPAN_S, now - row['first_token'])

    def _tok_s(self, now):
        with self.lock:
            rows = list(self.live.values())
        return sum(self._rate_of(row, now) for row in rows)

    def _tok_s_mean(self, now):
        with self.lock:
            rows = list(self.live.values())
        return sum(row['generated'] / max(1e-6, now - row['first_token']) for row in rows
                   if row.get('busy') and row.get('first_token') and not row.get('done'))

    def _observe(self, row, out, decode_ms, now):
        """The latency histograms behind the vLLM histogram names (serve.prometheus.Latencies)."""
        if self._latencies is None:
            from serve.prometheus import Latencies
            self._latencies = Latencies()
        ttft = (row['first_token'] - row['started']) if row.get('first_token') else None
        self._latencies.observe(ttft, out, (decode_ms or 0.0) / 1000, now - row['started'])

    def latencies(self):
        if self._latencies is None:
            from serve.prometheus import Latencies
            self._latencies = Latencies()
        return self._latencies.snapshot()

    # ---------------------------------------------------------------- the machine

    def hardware(self):
        """GET /metrics' hardware fields.  serve samples them with serve/telemetry.py; this lane keeps the same
        sampler and the same empty shape when it is not asked for it, so a dashboard gets null rather than a
        number nobody measured.  The sampler runs on its own thread once it is created and stops in close()."""
        if not self.telemetry_on:
            return {'now': {}, 'history': {}, 'static': {}}
        if self._telemetry is None:
            try:
                from serve.telemetry import Telemetry
                self._telemetry = Telemetry(extra=lambda: {'tok_s': self._tok_s(self._clock()),
                                                            'tok_s_mean': self._tok_s_mean(self._clock())})
            except Exception:                               # a machine this process cannot read is reported as such
                self.telemetry_on = False
                return {'now': {}, 'history': {}, 'static': {}}
        try:
            return self._telemetry.snapshot()
        except Exception:
            return {'now': {}, 'history': {}, 'static': {}}

    def close(self):
        """Stop anything this record keeps running (the machine sampler)."""
        telemetry, self._telemetry = self._telemetry, None
        if telemetry is not None:
            try:
                telemetry.close()
            except Exception:
                pass

    # ---------------------------------------------------------------- the reads

    def _waiting(self):
        """How many calls wait their turn on the lifecycle's single worker.  Unknown is 0, not a guess."""
        if self._queue_view is None:
            return 0
        try:
            view = self._queue_view() or {}
        except Exception:
            return 0
        return int(_num(view.get('waiting'), 0) or 0)

    def _owners_held(self):
        if self._queue_view is None:
            return None
        try:
            view = self._queue_view() or {}
        except Exception:
            return None
        held = _num(view.get('owners'))
        return None if held is None else int(held)

    def slot_rows(self):
        """The engine-shaped slot view GET /metrics' live.slots carries, in the keys strata_cli reads
        (strata_cli/client.py:422): slot, group, replica, request_id, state, held_tokens, prompt_tokens, prompt_read,
        generated, elapsed_s, tok_s.  This lane has no slot groups and no replicas, so those two are null; `state`
        stays in llama.cpp's vocabulary - a slot that holds an owner but runs nothing is idle, and `held` is the key
        that says its cells are still there.  `generation` is the engine's number for the owner on that slot.

        `held_tokens` is what this lifecycle has recorded for that owner; mid-run that is nothing yet (acceptance
        drops the old record and the new one arrives with the run's DONE), so a running slot reports the prompt
        cells its request brought in `prompt_tokens` and 0 in `held_tokens` rather than pretending to know.
        """
        rows = None
        if self._slot_view is not None:
            try:
                rows = self._slot_view()
            except Exception:
                rows = None
        rows = rows if isinstance(rows, dict) else {}
        with self.lock:
            live = list(self.live.values())
        running = live[0] if live else None        # the serial lane runs one request at a time
        running_slot = (running or {}).get('slot')
        now = self._clock()
        out = []
        for i in range(SLOT_LIMIT):
            known = rows.get(i) or {}
            busy = running is not None and running_slot == i
            reading = busy and not running.get('first_token')
            prefill_rate = running.get('prefill_tok_s_mean') if reading else None
            out.append({'slot': i, 'group': None, 'replica': None,
                        'request_id': running.get('id') if busy else None,
                        'state': ('generating' if running.get('first_token') else 'reading') if busy else 'idle',
                        'held': bool(known.get('held')), 'generation': known.get('generation'),
                        'held_tokens': int(_num(known.get('committed_cells'), 0) or 0),
                        'prompt_tokens': int(running.get('prompt_tokens') or 0) if busy
                        else int(_num(known.get('committed_cells'), 0) or 0),
                        'prompt_read': running.get('prompt_read') if busy else None,   # what the commit lines said
                        'prompt_total': running.get('prompt_total') if reading else None,
                        'generated': int(running.get('generated') or 0) if busy else 0,
                        'elapsed_s': round(now - running['started'], 1) if busy and running.get('started') else None,
                        'tok_s': round(self._rate_of(running, now), 1) if (busy and running.get('first_token'))
                        else None,
                        'prefill_tok_s_mean': round(prefill_rate, 1) if prefill_rate is not None else None})
        return out

    def slots(self):
        """GET /slots (server.py:8345-8360): llama.cpp's names for the same four rows - `n_ctx` for the owner's cells
        and `n_prompt_tokens` for what the slot's context holds, which a front-end divides by n_ctx for its context
        meter (#562) - plus this lane's own two keys, `held` and `generation`.
        """
        return [{'id': row['slot'], 'n_ctx': self.context, 'is_processing': row['state'] != 'idle',
                 'n_prompt_tokens': int(row.get('prompt_tokens') or 0), 'held': row['held'],
                 'generation': row['generation'], 'state': row['state'],
                 'n_generated': int(row.get('generated') or 0)} for row in self.slot_rows()]

    def engine_view(self):
        return {'model': self.model, 'max_context': self.context, 'images': bool(self._vision()),
                'loaded': bool(self._ready()), 'gen': None,                    # the lane has no engine process generation
                # whether this process has been told where a prompt read got to: False until the engine's first
                # per-commit line arrives, since S_POLL itself carries no position
                'prefill_position': bool(self._prefill_seen),
                'output_cap': self.output_cap,
                'owners_held': self._owners_held(), 'owners_limit': SLOT_LIMIT}

    def metrics(self, all_requests=False) -> dict:
        """GET /metrics: the same keys the Monitor tab reads (serve/server.py:5775-5840)."""
        now = self._clock()
        with self.lock:
            live_rows = list(self.live.values())
            status = dict(self.status)
            hist = list(self.history)
            totals = dict(self.totals)
        busy = bool(live_rows) and bool(status.get('busy'))
        row = live_rows[-1] if live_rows else None           # the serial lane runs one at a time
        state = ('reading' if (row or {}).get('first_token') is None else 'generating') if busy \
            else ('unloaded' if not self._ready() else 'idle')
        queued = self._waiting()
        live = {'state': state, 'queued': queued,
                'phase': row['phase'] if busy else None,
                'prompt_tokens': row['prompt_tokens'] if busy else None,
                # serve fills these two only while the request reads its prompt (server.py:5806-5807)
                'prompt_read': row.get('prompt_read') if busy and state == 'reading' else None,
                'prompt_total': row['prompt_total'] if busy and state == 'reading' else None,
                'generated': row['generated'] if busy else None,
                'max_tokens': row['max_tokens'] if busy else None,
                'elapsed_s': round(now - row['started'], 1) if busy and row.get('started') else None,
                'tok_s': round(self._tok_s(now), 1) if state == 'generating' else None,
                'tok_s_mean': round(self._tok_s_mean(now), 1) if state == 'generating' else None,
                'prefill_tok_s_mean': (round(row['prefill_tok_s_mean'], 1)
                                       if busy and row.get('prefill_tok_s_mean') else None),
                'reused': row.get('reused') if busy else None,                # the first commit, then S_DONE
                'tok_s_window_s': RATE_WINDOW_S if state == 'generating' else None}
        if busy:
            live['running'] = 1
            live['slots'] = self.slot_rows()
            live['outside_slots'] = 0
        engine = self.engine_view()
        tel = self.hardware()
        return {'engine': engine, 'live': live, 'dialects': list(DIALECTS), 'structured_output': _structured_output(),
                'requests': hist[::-1][:None if all_requests else self._shown],
                'conversation_cache': _conversation_cache_view(engine, hist, totals),
                'requests_kept': len(hist), 'totals': totals, 'hardware': tel['now'],
                'hardware_static': tel['static'], 'history': tel['history'], 'time': now}

    def prometheus(self) -> str:
        """GET /metrics/prometheus: the totals and what is running under llama.cpp's names, as serve renders them
        (server.py:5842-5893).  The conversation-cache rows serve adds from its engine's cache log are absent here:
        this lane has no cache log to poll, and 0 would read as a measurement."""
        with self.lock:
            totals = dict(self.totals)
            running = bool(self.live) or bool(self.status.get('busy'))
            queued = self._waiting()
        prompt_n = totals['prompt_tokens'] - totals['reused']                # what was read, as llama.cpp counts it
        prompt_s, decode_s = totals['prompt_ms'] / 1000, totals['decode_ms'] / 1000
        was_prompt_n, was_prompt_s, was_predicted_n, was_decode_s = self.scrape_bucket
        self.scrape_bucket = (prompt_n, prompt_s, totals['output_tokens'], decode_s)
        d_prompt_n, d_prompt_s = prompt_n - was_prompt_n, prompt_s - was_prompt_s
        d_predicted_n, d_decode_s = totals['output_tokens'] - was_predicted_n, decode_s - was_decode_s
        rows = [
            ('llamacpp:prompt_tokens_total', 'counter', 'Prompt tokens read', prompt_n),
            ('llamacpp:prompt_tokens_cached_total', 'counter', 'Prompt tokens the owner already held',
             totals['reused']),
            ('llamacpp:prompt_seconds_total', 'counter', 'Prompt read time', prompt_s),
            ('llamacpp:tokens_predicted_total', 'counter', 'Tokens generated', totals['output_tokens']),
            ('llamacpp:tokens_predicted_seconds_total', 'counter', 'Generation time', decode_s),
            ('llamacpp:prompt_tokens_seconds', 'gauge',
             'Average prompt read throughput in tokens/s, since the last scrape',
             d_prompt_n / d_prompt_s if d_prompt_s > 0 else 0),
            ('llamacpp:predicted_tokens_seconds', 'gauge',
             'Average generation throughput in tokens/s, since the last scrape',
             d_predicted_n / d_decode_s if d_decode_s > 0 else 0),
            ('llamacpp:requests_processing', 'gauge', 'Requests running', int(running)),
            ('llamacpp:requests_deferred', 'gauge', 'Requests waiting their turn', queued),
            ('strata:requests_total', 'counter', 'Requests finished', totals['requests']),
            ('strata:drafts_offered_total', 'counter', 'Speculative draft tokens offered',
             totals['drafts_offered']),
            ('strata:drafts_accepted_total', 'counter', 'Speculative draft tokens accepted', totals['drafts_accepted']),
            ('strata:tool_calls_unread_total', 'counter',
             '<tool_call> blocks returned as text (an undeclared name or a form the template does not use)',
             totals.get('tool_calls_unread', 0)),
            ('strata:tool_markup_retries_total', 'counter',
             'Replies rewritten because they ended in tool-call markup that is no call (this lane rewrites none)',
             totals.get('tool_markup_retries', 0)),
            ('strata:tool_args_repaired_total', 'counter',
             'Tool call arguments (a JSON array or object) that were damaged and read as written',
             totals.get('tool_args_repaired', 0)),
            ('strata:model_loaded', 'gauge', '1 while the engine is up', int(bool(self._ready()))),
        ]
        return ''.join(f'# HELP {name} {help_}\n# TYPE {name} {kind}\n{name} {value}\n'
                       for name, kind, help_, value in rows)

    def status_view(self):
        """GET /status (server.py:8285-8300): what the lane is doing, with its clock fields dropped."""
        now = self._clock()
        with self.lock:
            live_rows = list(self.live.values())
            s = dict(self.status)
            if not live_rows:
                s['queued'] = self._waiting()
        if s.get('busy'):
            s['elapsed_s'] = round(now - s['started'], 1)
            if s.get('first_token'):
                s['tokens_per_s'] = round(self._tok_s(now), 1)
                s['tokens_per_s_mean'] = round(self._tok_s_mean(now), 1)
        # serve drops the clock fields from the answer and reports elapsed instead (server.py:5766-5772)
        for key in ('started', 'first_token'):
            s.pop(key, None)
        return s

    def v1_status(self) -> dict:
        """GET /v1/status (server.py:5894-5960): what this server is, in the names a front-end polls an
        OpenAI-compatible server for. Structured responses use prompt-and-validate, not constrained decoding;
        a shared engine that exits is not automatically restarted."""
        now = self._clock()
        with self.lock:
            totals = dict(self.totals)
            live_rows = list(self.live.values())
            last_t, last_at = (dict(self.last_timings) if self.last_timings else None), self.last_request_at
        running = len(live_rows)
        tel = self.hardware()
        hw, static = tel.get('now') or {}, tel.get('static') or {}

        def scaled(value, unit, digits=0):
            return round(value / unit, digits) if isinstance(value, (int, float)) else None

        held = self._owners_held()
        return {'service': 'strata', 'model': self.model,
                'loaded': bool(self._ready()), 'auto_load': False,        # no automatic restart on this lane
                'structured_output': _structured_output(),
                'engine': None,
                'started': int(self.started_at), 'uptime_s': int(now - self.started_at),
                'cache_max_tokens': self.context,
                'context': {'native': self.context, 'max_positions': self.context},
                # one run at a time on the lifecycle's single worker; the four slots hold conversation owners
                'concurrency': {'serving': 1, 'requested': 1, 'owners': SLOT_LIMIT, 'owners_held': held},
                'dialects': list(DIALECTS),
                'vision': {'enabled': bool(self._vision()), 'available': bool(self._vision()), 'error': None},
                'image_generation': {'enabled': False},
                'activity': {'requests': totals['requests'] + running, 'in_flight': running + self._waiting(),
                             'last_request_at': int(last_at) if last_at else None},
                'last_timings': last_t,
                'vram': {'elastic': False},        # the pool is preallocated at start and never grows
                'machine': {'at': int(now),
                            'gpu': ({'name': static.get('gpu_name'),
                                     'used_mib': scaled(hw.get('gpu_mem_used'), 2 ** 20),
                                     'total_mib': scaled(hw.get('gpu_mem_total'), 2 ** 20),
                                     'util_pct': hw.get('gpu_util'), 'temp_c': hw.get('gpu_temp'),
                                     'power_w': hw.get('gpu_power')} if static.get('gpu_name') else None),
                            'ram': ({'used_gib': scaled(hw.get('ram_used'), 2 ** 30, 1),
                                     'total_gib': scaled(hw.get('ram_total'), 2 ** 30, 1)}
                                    if hw.get('ram_total') else None)}}

    def telemetry_view(self):
        """GET /v1/telemetry: the versioned contract serve hands its client (strata_cli.normalize_legacy over
        /metrics and /v1/status), with this lane named as the source."""
        from strata_cli.client import normalize_legacy
        snapshot = normalize_legacy(self.metrics(), self.v1_status())
        snapshot['source'] = 'orin-shared-v1'
        snapshot['work']['slots_requested'] = SLOT_LIMIT
        snapshot['work']['max_queue'] = None
        return snapshot

    def props(self, asked=None):
        """GET /props (server.py:8622-8644): what a llama.cpp-style front-end asks before it draws its controls.
        The sampling defaults are the lane's own (orin_shared_wire.SAMPLING_DEFAULTS); the template's text is not
        held here, so no chat_template key is invented."""
        from .orin_shared_wire import SAMPLING_DEFAULTS
        if asked is not None and asked != self.model:
            return None
        # named as this route accepts them (orin_shared_http._SAMPLING_MAP, line 371), not as llama.cpp names them
        params = {'temperature': SAMPLING_DEFAULTS['temperature'], 'top_p': SAMPLING_DEFAULTS['top_p'],
                  'top_k': SAMPLING_DEFAULTS['top_k'], 'min_p': SAMPLING_DEFAULTS['min_p'],
                  'min_keep': SAMPLING_DEFAULTS['min_keep'], 'seed': SAMPLING_DEFAULTS['seed'],
                  'penalty_last_n': SAMPLING_DEFAULTS['penalty_last_n'],
                  'repeat_penalty': SAMPLING_DEFAULTS['penalty_repeat'],
                  'presence_penalty': SAMPLING_DEFAULTS['penalty_present'],
                  'frequency_penalty': SAMPLING_DEFAULTS['penalty_freq'], 'n_predict': self.output_cap}
        props = {'default_generation_settings': {'n_ctx': self.context, 'params': params},
                 'total_slots': SLOT_LIMIT, 'model_alias': self.model,
                 'modalities': {'vision': bool(self._vision())}, 'models_autoload': False,
                 'dialects': list(DIALECTS), 'structured_output': _structured_output(),
                 'is_sleeping': not bool(self._ready())}
        # serve reports the template it loaded (server.py:8641-8642); this route reports only the one it was handed
        if self.chat_template is not None:
            props['chat_template'] = self.chat_template
        if self.chat_template_caps is not None:
            props['chat_template_caps'] = self.chat_template_caps
        return props

    def models(self):
        """GET /v1/models, /models: one entry, under the names clients look for (server.py:8301-8341): OpenAI's
        max_model_len, vLLM's, llama-swap's meta, and the answer cap under limit.output."""
        created = int(self.started_at)
        return [{'id': self.model, 'object': 'model', 'created': created, 'owned_by': 'strata',
                 'status': {'value': 'loaded' if self._ready() else 'unloaded'},
                 'max_model_len': self.context, 'context_length': self.context, 'max_context_length': self.context,
                 'limit': {'context': self.context, 'output': self.output_cap},
                 'meta': {'n_ctx': self.context, 'llamaswap': {'max_output_tokens': self.output_cap}},
                 'architecture': {'input_modalities': ['text', 'image'] if self._vision() else ['text'],
                                  'output_modalities': ['text']}}]

    def health(self):
        """GET /api/health (server.py:8266-8273), with this lane's truth: no image generation, and the key question
        the same way serve answers it."""
        # serve answers api_key as whether this server asks for a key (server.py:8272)
        return {'status': 'ok', 'max_context': self.context, 'model': self.model, 'family': self.family,
                'images': bool(self._vision()), 'api_key': bool(self.api_key), 'image_generation': False,
                'loaded': bool(self._ready()), 'service': 'strata'}
