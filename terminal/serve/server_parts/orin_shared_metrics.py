"""What the Orin shared-serving route knows about its own runs, in the shapes serve's dashboard reads.

One record serves every read route: GET /metrics (JSON, or vLLM's Prometheus text when the scraper asks for it),
GET /metrics/prometheus (llama.cpp's metric names), GET /status, GET /v1/status, GET /v1/telemetry, GET /props,
GET /slots and GET /api/health.  The keys and the wording follow serve (serve/server.py: Service.metrics at 5775,
Service.prometheus at 5842, Service.v1_status at 5894, and the routes at 8026-8049, 8266, 8285, 8301-8364), and the
Prometheus text comes from serve/prometheus.py unchanged, so a Monitor tab or a Grafana panel written for
`strata --serve` reads this server with the same names.

What this lane cannot measure stays null, and is named, never guessed:

  * no position while the prompt is read - S_POLL carries no numbers, only that a chunk landed
    (orin_shared_wire.py:490-496) - so live.prompt_read and live.prompt_total are null, and live.reused is null
    until the run's S_DONE reports it;
  * no speculative drafts on this wire - the serial lane's protocol has no draft counters, so the totals'
    drafts_offered and drafts_accepted are 0 (this lane offers none) and each record's are null; the sampled-MTP
    batch lane counts its drafts in its own evidence, not here;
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
                       'drafts_offered': 0, 'drafts_accepted': 0,      # this lane offers none
                       'cancels': 0, 'refusals': 0, 'errors': 0,
                       'tool_calls_unread': 0, 'tool_args_repaired': 0, 'tool_markup_retries': 0}
        self.last_timings = None
        self.last_request_at = None
        # The two llama.cpp throughput gauges are averages over the window between two scrapes, so an idle server
        # reports 0 rather than its lifetime average (serve/server.py:5849-5856); the same bucket is kept here.
        self.scrape_bucket = (0, 0.0, 0, 0.0)
        self.telemetry_on = bool(telemetry)
        self._telemetry = None
        self._latencies = None                              # serve.prometheus.Latencies, made on first use

    # ---------------------------------------------------------------- the running request

    def begin(self, *, prompt_tokens, max_new, request_id=None):
        """Start the live record of a run this process has just asked the engine for.  The row is what the request's
        own progress lines and every read route share - one row, one truth, as serve's status row is (server.py:6687)."""
        row = {'id': request_id, 'busy': True, 'phase': 'reading the prompt', 'prompt_tokens': prompt_tokens,
               'generated': 0, 'started': self._clock(), 'first_token': None, 'max_tokens': max_new,
               'reused': None, 'rate': [], 'done': False}
        with self.lock:
            self.live[id(row)] = row
            self.status = {**self.status, 'busy': True, 'queued': self._waiting(), 'phase': row['phase'],
                           'prompt_tokens': prompt_tokens, 'generated': 0, 'started': row['started'],
                           'first_token': None, 'max_tokens': max_new, 'reused': None}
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

    def finish(self, row, *, finish, prompt_tokens=None, reused=None, generated=None, reasoning_tokens=None,
               prompt_ms=None, decode_ms=None, first_engine_token_s=None, timings=None, unread=0, args_repaired=0,
               counted=True):
        """The run is over (answered, capped, stopped at a sequence, cancelled, or lost).  Its record goes into the
        history and, when it did engine work, into the totals - a request the engine never accepted is not a run
        (abandon() covers those)."""
        row['done'] = True
        if row.get('recorded'):
            return None                      # one record per run, whichever path gets here first
        row['recorded'] = True
        now = self._clock()
        prompt = prompt_tokens if prompt_tokens is not None else row['prompt_tokens']
        out = generated if generated is not None else row['generated']
        record = {'id': row['id'], 'time': row['started'], 'duration_s': round(now - row['started'], 1),
                  'finish': finish, 'prompt_tokens': prompt, 'prompt_total': prompt, 'reused': reused,
                  'prompt_read': None if reused is None else max(0, prompt - reused),
                  'output_tokens': out, 'engine_generated': out if generated is not None else None,
                  'first_engine_token_s': first_engine_token_s,
                  'reasoning_tokens': reasoning_tokens,
                  'prompt_ms': None if prompt_ms is None else round(prompt_ms, 1),
                  'decode_ms': None if decode_ms is None else round(decode_ms, 1),
                  'decode_tok_s': (round(out / (decode_ms / 1000), 1) if out and decode_ms and decode_ms > 0
                                   else None),
                  # the serial lane's wire has no draft counters: null in the record, 0 in the totals
                  'drafts_offered': None, 'drafts_accepted': None}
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
            out.append({'slot': i, 'group': None, 'replica': None,
                        'request_id': running.get('id') if busy else None,
                        'state': ('generating' if running.get('first_token') else 'reading') if busy else 'idle',
                        'held': bool(known.get('held')), 'generation': known.get('generation'),
                        'held_tokens': int(_num(known.get('committed_cells'), 0) or 0),
                        'prompt_tokens': int(running.get('prompt_tokens') or 0) if busy
                        else int(_num(known.get('committed_cells'), 0) or 0),
                        'prompt_read': None,                            # the wire reports no position
                        'generated': int(running.get('generated') or 0) if busy else 0,
                        'elapsed_s': round(now - running['started'], 1) if busy and running.get('started') else None,
                        'tok_s': round(self._rate_of(running, now), 1) if (busy and running.get('first_token'))
                        else None})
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
                'prefill_position': False,                                    # S_POLL carries no position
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
                'prompt_read': None, 'prompt_total': None,                    # no position on this wire
                'generated': row['generated'] if busy else None,
                'max_tokens': row['max_tokens'] if busy else None,
                'elapsed_s': round(now - row['started'], 1) if busy and row.get('started') else None,
                'tok_s': round(self._tok_s(now), 1) if state == 'generating' else None,
                'tok_s_mean': round(self._tok_s_mean(now), 1) if state == 'generating' else None,
                'prefill_tok_s_mean': None,                                   # the lane's engine reports none
                'reused': row.get('reused') if busy else None,                # known only from S_DONE
                'tok_s_window_s': RATE_WINDOW_S if state == 'generating' else None}
        if busy:
            live['running'] = 1
            live['slots'] = self.slot_rows()
            live['outside_slots'] = 0
        engine = self.engine_view()
        tel = self.hardware()
        return {'engine': engine, 'live': live, 'requests': hist[::-1][:None if all_requests else self._shown],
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
            ('strata:drafts_offered_total', 'counter', 'Speculative draft tokens offered (this lane offers none)',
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
        OpenAI-compatible server for.  Only what this lane does is claimed: one dialect, no JSON-mode it honours,
        no automatic restart (a shared engine that exits is not restarted)."""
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
                'structured_output': {'formats': [], 'method': 'none', 'constrained_decoding': False,
                                      'stream_buffered': True},           # response_format is refused by name here
                'engine': None,
                'started': int(self.started_at), 'uptime_s': int(now - self.started_at),
                'cache_max_tokens': self.context,
                'context': {'native': self.context, 'max_positions': self.context},
                # one run at a time on the lifecycle's single worker; the four slots hold conversation owners
                'concurrency': {'serving': 1, 'requested': 1, 'owners': SLOT_LIMIT, 'owners_held': held},
                'dialects': ['/v1/chat/completions'],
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
