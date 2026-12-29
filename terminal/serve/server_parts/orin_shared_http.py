"""Opt-in OpenAI chat handler for one already-ready Orin Lifecycle."""
import codecs
from contextlib import contextmanager
from array import array
import hashlib
import inspect
import json
import math
import secrets
import select
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, unquote, urlsplit

from serve.logit_bias import normalize as normalize_logit_bias

from .core import RATE_MIN_SPAN_S, answer_speed, request_timings
from .orin_shared_metrics import OrinMetrics
from .orin_shared_wire import MAX_OUTPUT_TOKENS, OWNER_CELLS, SAMPLING_DEFAULTS, SAMPLED_DEFAULT_TOP_K, Refused
from .orin_shared_reasoning import (BUDGET_FIELDS, ThinkingBudget, budget_of, in_reasoning,
                                    reasoning as resolve_reasoning, require_continuation_support)


_ALLOWED = {'model', 'messages', 'stream', 'temperature', 'max_tokens', 'max_completion_tokens', 'strata_lease',
            'stream_options', 'user', 'top_p', 'top_k', 'min_p', 'presence_penalty', 'frequency_penalty',
            'repeat_penalty', 'repetition_penalty', 'min_keep', 'penalty_last_n', 'repeat_last_n', 'seed', 'stop', 'n',
            'reasoning_effort', 'metadata', 'options', 'chat_id',
            'session_id', 'message_id', 'tools', 'tool_choice', 'parallel_tool_calls',
            'store', 'service_tier', 'prompt_cache_key', 'prompt_cache_retention', 'safety_identifier',
            'verbosity', 'response_format', 'logit_bias', 'logprobs', 'top_logprobs'} | set(BUDGET_FIELDS)
_BATCH_ALLOWED = {'model', 'requests'}
_BATCH_ITEM_ALLOWED = {'messages', 'max_tokens', 'max_completion_tokens', 'strata_lease', 'seed', 'temperature',
                       'top_k', 'top_p', 'min_p', 'min_keep', 'penalty_last_n', 'repetition_penalty',
                       'frequency_penalty', 'presence_penalty'}
_MAX_OUTPUT = MAX_OUTPUT_TOKENS        # the owner's whole capacity; the prompt's cells come off per request below


class _LogprobText:
    """Match token-backed text to parser output without attributing a partial token to a stop cut."""
    def __init__(self, token_bytes):
        self.raw = token_bytes
        self.decoder = codecs.getincrementaldecoder('utf-8')('replace')
        self.pending = []

    def add(self, token, clause):
        raw = self.raw(token)
        text = self.decoder.decode(raw, final=False)
        entry = None
        if clause is not None and clause != 'nan':
            parts = clause.split(' ')
            entry = {'token': text, 'logprob': float(parts[0]), 'bytes': list(raw), 'top_logprobs': []}
            for pair in parts[1:]:
                ident, value = pair.split(':')
                alt = self.raw(int(ident))
                entry['top_logprobs'].append({'token': alt.decode('utf-8', 'replace'),
                                              'logprob': float(value), 'bytes': list(alt)})
        self.pending.append((text, entry))

    def take(self, text):
        if not text:
            return []
        joined = ''.join(piece for piece, _ in self.pending)
        start = joined.find(text)
        if start < 0:
            return []
        end = start + len(text)
        result, rest, offset = [], [], 0
        for piece, entry in self.pending:
            stop = offset + len(piece)
            if entry is not None and offset >= start and stop <= end and (stop > start or not piece):
                result.append(entry)
            if stop > end:
                if offset < end:
                    rest.append((piece[end - offset:], None))
                else:
                    rest.append((piece, entry))
            offset = stop
        self.pending = rest
        return result


def _fit_output(prompt_tokens, max_new):
    """Upstream's `fit_max_tokens` rule on this lane's exact invariant (serve.server.py:6195-6205, on by default;
    `--no-fit-max-tokens` is what brings back the strict refusal): a prompt that fits is not refused because the
    client asked for more output than the owner has left - the ask is shortened to the room (`elif max_new > room`,
    server.py:6205).  A prompt that leaves no room for even one token is refused, never truncated, which is the rule
    upstream applies at `room < 1` (server.py:6196-6204).  Upstream subtracts CTX_SLACK first because its engine
    rejects prompt + max_new + 8 > context (server_parts/base.py:221); this engine checks prompt + max_new <= capacity
    exactly (program/orin_shared_serve.hpp:308), so nothing is taken off the room here and a prompt of
    OWNER_CELLS - 1 keeps the one token it is owed.  Returns the max_new to send, or None when the request is refused.
    """
    room = OWNER_CELLS - prompt_tokens
    return min(max_new, room) if room >= 1 else None


_PROGRESS_EVERY_S = 1.0        # serve's own cadence: Service._progress(last_print, every=1.0), server.py:6407


class _Progress:
    """The `[strata]` progress and completion lines a log dashboard reads, in serve's exact wording and shapes
    (Service._progress at server.py:6407-6425 and the done line at server.py:7136-7138), built from what this lane's
    wire reports: prompt cells from the render, one event per prefill chunk (S_POLL, orin_shared_wire.py:490-496) and
    one per generated token (S_T), and the parser's view of what the model is writing.

    Two things here come from a stand-in for the engine's own report rather than the wire.  S_POLL carries no
    numbers, only that a chunk landed, so the prompt read position comes from the engine's per-commit lines
    (`orin_shared_metrics.prefill_commit`, fed by `orin_shared_bootstrap.forward_engine_stderr`): once a run has one,
    the reading line is serve's "N of M" form (`{pr[0]:,} of {pr[1]:,}`, server.py:6417-6418); before the first one
    arrives it is serve's fallback form, the prompt as read (`{prompt_tokens:,}`, the `else` of the same line).  And
    this wire carries no decode milliseconds, so the rate on every line is the route's own clock from the first
    generated token, floored at RATE_MIN_SPAN_S exactly as serve floors it (server_parts/base.py:246).  Never a word
    of the prompt, the reply, or a key appears in these lines: numbers and phase names only.
    """

    def __init__(self, prompt_tokens, max_new, *, every=_PROGRESS_EVERY_S, out=None, clock=time.time,
                 row=None, metrics=None):
        self.prompt_tokens, self.max_new, self.every, self.clock = prompt_tokens, max_new, every, clock
        # `out` is called with one finished line at a time; left alone it prints to stdout as serve does.
        self.out = out if out is not None else (lambda line: print(line, flush=True))
        # `row`/`metrics` keep this run's live record (server_parts/orin_shared_metrics.py) in step with the lines:
        # one row is what the lines, GET /metrics and the finished-request history all read, so they cannot drift.
        self.row, self.metrics = row, metrics
        self.started = self.clock()
        self.last_print = self.started
        self.first_token = None
        self.phase = 'reading the prompt'
        self.phase_from_events = False

    def event(self, kind, name=None):
        """serve's mapping of parser events to the phase a line names (_note, server.py:6394-6404)."""
        if kind == 'reasoning':
            self.phase = 'thinking'
        elif kind == 'content':
            self.phase = 'answering'
        elif kind == 'tool_start':
            self.phase = f'writing a tool call: {name}'
        elif kind == 'tool_call':
            self.phase = 'tool call complete'
        else:
            return
        self.phase_from_events = True

    def state(self, state):
        """Fallback until an event names the phase; stream_tools supplies the name on tool_start."""
        if self.phase_from_events:
            return
        if state in ('reasoning', 'rcall'):
            self.phase = 'thinking'
        elif state == 'content':
            self.phase = 'answering'
        elif state in ('call', 'json', 'invoke'):
            self.phase = 'writing a tool call'

    def first(self):
        if self.first_token is None:
            self.first_token = self.clock()
            if self.metrics is not None and self.row is not None:
                self.metrics.first_token(self.row)

    def tick(self, generated):
        # The row and its rate sample move on every step; only the printed line obeys the 1 s cadence.
        if self.metrics is not None and self.row is not None:
            self.metrics.step(self.row, phase=self.phase, generated=generated)
        now = self.clock()
        if now - self.last_print < self.every:
            return
        el = now - self.started
        if self.first_token is None:
            # serve's own two shapes for this line (server.py:6416-6418): the position the engine named, or the
            # prompt as this route counted it while no position has been named yet.
            progress = (self.metrics.prompt_progress(self.row)
                        if self.metrics is not None and self.row is not None else None)
            done = f'{progress[0]:,} of {progress[1]:,}' if progress else f'{self.prompt_tokens:,}'
            self.out(f'[strata] reading the prompt: {done} tokens, {el:.0f} s so far')
        else:
            rate = generated / max(RATE_MIN_SPAN_S, now - self.first_token)
            self.out(f'[strata] {self.phase}: {generated} of max {self.max_new} tokens, {rate:.1f} tok/s, '
                     f'{el:.0f} s')
        self.last_print = now

    def done(self, generated, finish, cancelled):
        now = self.clock()
        el = now - self.started
        # The engine's clock is not on this wire: answer_speed is handed no decode_ms, so it uses the route's span
        # from the first token, and a span younger than RATE_MIN_SPAN_S says nothing ("no speed"), as serve says it.
        rate = answer_speed({'generated': generated}, generated,
                            (now - self.first_token) if self.first_token is not None else None)
        rate_txt = f'{rate:.1f} tok/s' if rate is not None else 'no speed'
        self.out(f'[strata] done: {generated} tokens in {el:.0f} s ({rate_txt}) ({finish}, cancel={cancelled})')


# The content parts that carry a picture, in the three request shapes this server reads (OpenAI chat,
# Responses-style, Anthropic).  A message whose content is a list may hold these and text parts.
_IMAGE_PARTS = {'image_url', 'input_image', 'image'}
_TEXT_PARTS = {'text', 'input_text', 'output_text'}


def _has_pictures(messages) -> bool:
    return any(isinstance(m.get('content'), list) and
               any(isinstance(part, dict) and part.get('type') in _IMAGE_PARTS for part in m['content'])
               for m in messages if isinstance(m, dict))


# Only metadata known not to alter the rendered conversation is dropped. Message-level images are refused;
# assistant tool calls and tool-result identifiers are preserved for the template.
_MESSAGE_EXTRAS = {'name', 'images', 'reasoning_content', 'reasoning', 'refusal', 'annotations', 'tool_calls',
                   'tool_call_id',
                   'id', 'parentId', 'childrenIds', 'timestamp', 'model', 'modelName', 'done', 'status',
                   'usage', 'metadata'}


def _normalize_messages(messages):
    """Return (canonical messages, None), or (None, a text-free structural reason)."""
    def reject(reason, index=None, part_index=None, value=None):
        detail = {'reason': reason}
        if index is not None:
            detail['message_index'] = index
        if part_index is not None:
            detail['part_index'] = part_index
        if value is not None:
            detail['value_type'] = type(value).__name__
        return None, detail

    if not isinstance(messages, list):
        return reject('messages_not_list', value=messages)
    if not messages:
        return reject('messages_empty')
    normalized = []
    pictures = False
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            return reject('message_not_object', index, value=message)
        if ('role' not in message or ('content' not in message and not (
                message.get('role') == 'assistant' and isinstance(message.get('tool_calls'), list)
                and message['tool_calls']))):
            return reject('missing_role_or_content', index)
        if set(message) - {'role', 'content'} - _MESSAGE_EXTRAS:
            return reject('unsupported_message_keys', index)
        role = message['role']
        if not isinstance(role, str) or role not in ('system', 'developer', 'user', 'assistant', 'tool'):
            return reject('unsupported_role', index, value=role)
        if message.get('images') is not None and message['images'] != []:
            return reject('unsupported_message_images', index)
        calls = message.get('tool_calls')
        if calls is not None and (not isinstance(calls, list) or (calls and role != 'assistant')):
            return reject('unsupported_message_tool_calls', index)
        normalized_calls = []
        for call in calls or []:
            if (not isinstance(call, dict) or call.get('type', 'function') != 'function' or
                    not isinstance(call.get('function'), dict)):
                return reject('invalid_tool_call', index)
            function = call['function']
            name, arguments = function.get('name'), function.get('arguments')
            if not isinstance(name, str) or not name:
                return reject('invalid_tool_call_name', index)
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments) if arguments.strip() else {}
                except (ValueError, RecursionError):
                    return reject('invalid_tool_call_arguments', index)
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                return reject('invalid_tool_call_arguments', index)
            try:
                # The lease digest sorts keys, while Qwen templates render arguments in insertion order.
                # Canonicalize recursively so equal digests cannot hide a different rendered history.
                arguments = json.loads(json.dumps(arguments, sort_keys=True, allow_nan=False))
            except (TypeError, ValueError, RecursionError):
                return reject('invalid_tool_call_arguments', index)
            call_id = call.get('id')
            if call_id is not None and (not isinstance(call_id, str) or not call_id):
                return reject('invalid_tool_call_id', index)
            canonical_call = {'type': 'function', 'function': {'name': name, 'arguments': arguments}}
            if call_id is not None:
                canonical_call['id'] = call_id
            normalized_calls.append(canonical_call)
        tool_id = message.get('tool_call_id')
        if role == 'tool':
            if not isinstance(tool_id, str) or not tool_id:
                return reject('invalid_tool_result_id', index)
            if message.get('name') is not None and not isinstance(message['name'], str):
                return reject('invalid_tool_result_name', index)
        elif tool_id is not None:
            return reject('unexpected_tool_result_id', index)
        content = message.get('content')
        if content is None and role not in ('user', 'tool'):
            content = ''
        elif isinstance(content, list):
            if not content:
                return reject('content_parts_empty', index)
            for part_index, part in enumerate(content):
                if not isinstance(part, dict):
                    return reject('part_not_object', index, part_index, value=part)
                kind = part.get('type')
                if not isinstance(kind, str) or kind not in _IMAGE_PARTS | _TEXT_PARTS:
                    return reject('unsupported_part_type', index, part_index, value=kind)
                if kind in _TEXT_PARTS:
                    if not isinstance(part.get('text'), str):
                        return reject('text_part_not_string', index, part_index, value=part.get('text'))
                    if set(part) - {'type', 'text', 'annotations'}:
                        return reject('unsupported_text_part_keys', index, part_index)
                else:
                    if role == 'tool':
                        return reject('unsupported_tool_result_part', index, part_index)
                    pictures = True
        elif not isinstance(content, str):
            return reject('unsupported_content_type', index, value=content)
        canonical = {'role': 'system' if role == 'developer' else role, 'content': content}
        if normalized_calls:
            canonical['tool_calls'] = normalized_calls
        if role == 'tool':
            canonical['tool_call_id'] = tool_id
            if message.get('name') is not None:
                canonical['name'] = message['name']
        normalized.append(canonical)
    for message in normalized:
        if isinstance(message['content'], list) and (not pictures or message['role'] == 'tool'):
            message['content'] = ''.join(part['text'] for part in message['content'])
    return normalized, None


# The sampling controls this route understands.  With the engine started --orin-shared-sampling, a request that names
# one the draw would actually use is mapped onto the engine's S_CFG fields (serial_sampling below).  With it closed -
# the default - every one of them is validated and then ignored, exactly as it was before that frame existed, and no
# frame is written.  `repeat_penalty` and `repetition_penalty` are the same control under the two spellings clients
# use; `min_keep` and `penalty_last_n` are the two names the sampled-MTP batch lane already took.
_SAMPLING = {'top_p', 'top_k', 'min_p', 'presence_penalty', 'frequency_penalty', 'repeat_penalty',
             'repetition_penalty', 'min_keep', 'penalty_last_n', 'repeat_last_n'}
_OPTION_FIELDS = _SAMPLING | {'temperature', 'seed', 'num_predict', 'stop'}


def _valid_stop(value):
    return value is None or (isinstance(value, str) and bool(value)) or (
        isinstance(value, list) and all(isinstance(item, str) and bool(item) for item in value))


# The fields a modern OpenAI SDK or coding agent puts on every request and this route can honour by doing nothing.
# They label or group a request for the provider's own cache, routing and policy machinery.  The route reads each one
# as far as its type and then drops it - it does not act on any of them - exactly as it already drops `user`,
# `chat_id`, `session_id`, `message_id` and `metadata`.  They are type-checked because a value that means something
# somewhere else (`store: "false"`, `verbosity: 3`) has to be refused rather than read as something else. Structured
# `response_format`, `logit_bias` and chat logprobs are supported; names outside _ALLOWED stay refused.
_BOOL_OR_NONE = ('store',)
_STR_OR_NONE = ('service_tier', 'prompt_cache_key', 'prompt_cache_retention', 'safety_identifier', 'verbosity')
# `include_obfuscation` is the SDK-side scrambling of the final usage chunk; this lane's usage chunk has never been
# obfuscated and is not now, so the field is accepted and ignored.  `include_usage` keeps the meaning it has here.
_STREAM_OPTIONS = {'include_usage', 'include_obfuscation'}


def _unsupported_chat_fields(body):
    bad = set(body) - _ALLOWED

    def check_controls(values, prefix=''):
        for name in (_SAMPLING - {'repeat_last_n'}) | {'temperature'}:
            value = values.get(name)
            if value is None:
                continue
            if (type(value) not in (int, float) or (type(value) is float and not math.isfinite(value)) or
                    (name == 'top_k' and (type(value) is not int or value < 0)) or
                    (name in ('top_p', 'min_p') and not 0 <= value <= 1) or
                    (name in ('presence_penalty', 'frequency_penalty') and not -2 <= value <= 2) or
                    (name == 'repeat_penalty' and value <= 0) or
                    (name == 'repetition_penalty' and value <= 0) or
                    (name == 'min_keep' and (type(value) is not int or not 1 <= value <= 64)) or
                    (name == 'penalty_last_n' and (type(value) is not int or not 0 <= value <= 4096)) or
                    (name == 'temperature' and not 0 <= value <= 2)):
                bad.add(prefix + name)
        if not _valid_stop(values.get('stop')):
            bad.add(prefix + 'stop')
        if 'seed' in values and values['seed'] is not None:
            seed = values['seed']
            if type(seed) is not int or not -1 <= seed < (1 << 64):
                bad.add(prefix + 'seed')

    check_controls(body)
    for name in ('user', 'chat_id', 'session_id', 'message_id'):
        if name in body and body[name] is not None and not isinstance(body[name], str):
            bad.add(name)
    for name in _BOOL_OR_NONE:
        if name in body and body[name] is not None and type(body[name]) is not bool:
            bad.add(name)
    for name in _STR_OR_NONE:
        if name in body and body[name] is not None and not isinstance(body[name], str):
            bad.add(name)
    if body.get('metadata') is not None and not isinstance(body['metadata'], dict):
        bad.add('metadata')
    if body.get('n') is not None and (type(body['n']) is not int or body['n'] != 1):
        bad.add('n')
    if body.get('reasoning_effort') not in (None, 'none', 'off', 'minimal', 'low', 'medium', 'high', 'xhigh',
                                             'max', 'maximum', 'default'):
        bad.add('reasoning_effort')
    try:
        budget_of(body)
    except ValueError:
        bad.add('reasoning_budget_tokens')
    if body.get('tools') is not None and (not isinstance(body['tools'], list) or any(
            not isinstance(t, dict) or t.get('type') != 'function' or not isinstance(t.get('function'), dict) or
            not isinstance(t['function'].get('name'), str) or not t['function']['name'] for t in body['tools'])):
        bad.add('tools')
    choice = body.get('tool_choice')
    if choice is not None and not isinstance(choice, (str, dict)) and choice != []:
        bad.add('tool_choice')
    if body.get('parallel_tool_calls') is not None and type(body['parallel_tool_calls']) is not bool:
        bad.add('parallel_tool_calls')
    stream_options = body.get('stream_options')
    if stream_options is not None:
        if not isinstance(stream_options, dict):
            bad.add('stream_options')
        else:
            bad.update('stream_options.' + name for name in set(stream_options) - _STREAM_OPTIONS)
            if ('include_usage' in stream_options and type(stream_options['include_usage']) is not bool) or (
                    stream_options.get('include_usage') is True and body.get('stream') is not True):
                bad.add('stream_options.include_usage')
            if ('include_obfuscation' in stream_options and stream_options['include_obfuscation'] is not None and
                    type(stream_options['include_obfuscation']) is not bool):
                bad.add('stream_options.include_obfuscation')
    options = body.get('options')
    if options is not None:
        if not isinstance(options, dict):
            bad.add('options')
        else:
            bad.update('options.' + name for name in set(options) - _OPTION_FIELDS)
            check_controls(options, 'options.')
            if 'num_predict' in options and options['num_predict'] is not None:
                maximum = options['num_predict']
                if (type(maximum) is not int or not 1 <= maximum <= _MAX_OUTPUT or
                        body.get('max_tokens') is not None or body.get('max_completion_tokens') is not None):
                    bad.add('options.num_predict')
    return bad


# The request's name -> the engine's S_CFG field (program/orin_shared_serve.hpp), in the order the wire writes them.
_SAMPLING_MAP = {'temperature': 'temperature', 'top_k': 'top_k', 'top_p': 'top_p', 'min_p': 'min_p',
                 'min_keep': 'min_keep', 'seed': 'seed', 'penalty_last_n': 'penalty_last_n',
                 'repeat_penalty': 'penalty_repeat', 'repetition_penalty': 'penalty_repeat',
                 'frequency_penalty': 'penalty_freq', 'presence_penalty': 'penalty_present'}
_NEUTRAL = {'temperature': 0.0, 'top_k': 0, 'top_p': 1.0, 'min_p': 0.0, 'min_keep': 1,
            'penalty_last_n': 0, 'penalty_repeat': 1.0, 'penalty_freq': 0.0, 'penalty_present': 0.0}


def serial_sampling(body, *, lane_open):
    """What this request asks the serial route's draw to change, or None when it asks nothing.

    `lane_open` is whether the engine was started with --orin-shared-sampling.  With it closed this returns None for
    every request: the controls have already been validated by _unsupported_chat_fields and are then ignored, exactly
    as they were before the S_CFG frame existed, and no frame is written.  With it open, a request that names a field
    the argmax path would use is mapped onto the engine's ten sampling fields, and a request that names nothing - or
    names only a seed, which the argmax path does not read - gets no frame at all, so its run is the run it would
    have had anyway.

    A penalty named without a window gets a window of 64 tokens, the default serve's own request path uses
    (terminal/serve/server.py:1541).  That window counts this run's own reply (issue #4590), and it applies on the
    argmax path too: sampler_greedy_kernel takes the history and penalty_last_n.  A temperature-0 request that names
    a penalty therefore changes what the run writes on an engine started with the switch, where the same request is
    ignored without it.

    `bad` names a field whose value could not be given to this engine's sampler: the wire bounds (a negative or
    non-integer top_k, penalty_last_n past 4096, a repeat penalty outside 0.01..100, a seed outside 0..2^64-1) and the
    two spellings of one control named twice with different values.  With the lane closed those are not enforced,
    because nothing is sent.

    Two values are answered rather than refused, because the engine has an unambiguous reading for them.  A `top_k`
    above 64 is clamped to 64: the sampler's shortlist is 64 wide (`kSelMax`, engine/src/kernels/cuda/sampler.cu), so
    a request asking for a wider one is asking for the widest draw it can be given.  A frame that is being emitted
    without a seed - the request named `seed: -1`, or named no seed at all - is given a fresh 64-bit seed, so two
    identical sampled requests are two draws.  Neither applies to a request that names nothing: it gets no frame and
    draws greedy, whatever these rules say.
    """
    options = body.get('options')
    values = {}
    for name in _SAMPLING_MAP:
        value = body.get(name)
        if value is None and isinstance(options, dict):
            value = options.get(name)
        if value is not None:
            values[name] = value
    # Upstream ignores non-positive and non-integer alias values; canonical wins when present.
    alias = body.get('repeat_last_n')
    if alias is None and isinstance(options, dict):
        alias = options.get('repeat_last_n')
    if 'penalty_last_n' not in values and type(alias) is int and alias > 0:
        values['penalty_last_n'] = alias
    bad = set()
    if ('repeat_penalty' in values and 'repetition_penalty' in values and
            values['repeat_penalty'] != values['repetition_penalty']):
        return None, {'repeat_penalty', 'repetition_penalty'}
    if not lane_open:
        return None, bad
    sampling = {}
    for name, field in _SAMPLING_MAP.items():
        if name in values:
            sampling[field] = values[name]
    top_k = sampling.get('top_k', 0)
    if type(top_k) is not int or top_k < 0:
        bad.add('top_k')
    elif top_k > 64:
        sampling['top_k'] = 64   # kSelMax: 64 is the widest shortlist this sampler has
    if not 0 <= sampling.get('penalty_last_n', 0) <= 4096:
        bad.add('penalty_last_n')
    if not 0.01 <= sampling.get('penalty_repeat', 1.0) <= 100:
        bad.add('repetition_penalty' if 'repetition_penalty' in values else 'repeat_penalty')
    for name in ('penalty_freq', 'penalty_present'):
        if not -100 <= sampling.get(name, 0.0) <= 100:
            bad.add('frequency_penalty' if name == 'penalty_freq' else 'presence_penalty')
    if bad:
        return None, bad
    penalties = [name for name in ('penalty_repeat', 'penalty_freq', 'penalty_present')
                 if sampling.get(name, _NEUTRAL[name]) != _NEUTRAL[name]]
    if penalties and not sampling.get('penalty_last_n'):
        sampling['penalty_last_n'] = 64   # the window serve's own request path gives a penalty it was not given one for
    # What the argmax path actually reads.  A run that changes none of these draws the token it always drew, so it
    # gets no frame: the greedy wire bytes and the engine's log stay exactly what they were.
    changes = any(sampling.get(name, _NEUTRAL[name]) != _NEUTRAL[name]
                  for name in ('temperature', 'top_k', 'top_p', 'min_p', 'min_keep', 'penalty_last_n'))
    if not changes:
        return None, bad
    seed = sampling.get('seed')
    if seed is not None and seed != -1 and (type(seed) is not int or not 0 <= seed < (1 << 64)):
        bad.add('seed')
    if bad:
        return None, bad
    # Upstream GEN uses 20 when top_k is absent; explicit 0 asks for the widest shortlist.
    # Keep the greedy-neutral frame unchanged, including when it carries penalties.
    if sampling.get('temperature', 0) > 0:
        sampling.setdefault('top_k', SAMPLED_DEFAULT_TOP_K)
    if seed is None or seed == -1 or (seed == 0 and sampling.get('temperature', 0) > 0):
        # This request is being sampled, and it did not say which draw to take.  Draw one here - the same reading an
        # unset seed gets on every other route this server answers - instead of sending the fixed 0 the frame's
        # default carries, which would make every unseeded sampled request the same draw.
        sampling['seed'] = secrets.randbits(64) or 1
    return {name: sampling.get(name, default) for name, default in SAMPLING_DEFAULTS.items()}, set()


def _turn_digest(messages):
    # surrogatepass: a client may send an unpaired surrogate, and a bookkeeping digest
    # must not be the thing that breaks an otherwise completed turn.
    return hashlib.sha256(
        json.dumps(messages, ensure_ascii=False, sort_keys=True).encode('utf-8', 'surrogatepass')).hexdigest()


def create_handler(lifecycle, *, model, render_prompt, token_bytes, eos_ids=(), api_key=None,
                   decoder_factory=None, request_timeout=30., body_limit=1024 * 1024, ready=lambda: True,
                   continuation=None, picture_stager=None, sampling=False, progress_every_s=_PROGRESS_EVERY_S,
                   progress_out=None, metrics=None, cors_origins=(), chat_template=None, chat_template_caps=None,
                   telemetry=False, family=None, encode_text=None, vocab_size=None):   # progress_out(line): where the [strata] progress lines go (stdout by default)
    """The caller owns a bounded listener, the resident Lifecycle, and readiness.

    `picture_stager(messages) -> (token ids, [(image id, columns, rows), ...])` is the picture lane: it renders a
    conversation that carries pictures, encodes them, and stages what the engine reads.  With no stager the route
    is text-only and a request carrying a picture is refused by name, exactly as before.

    `encode_text` encodes forced tool openings and thinking-budget wrap-ups. Without it forced calls are refused before
    admission, and budgets only steer reasoning effort. Forced tool calls still skip thinking for that turn.

    `sampling` says the engine was started with --orin-shared-sampling, so a run may be given its own S_CFG frame.
    Left False (the default), every sampling control in a request is validated and then ignored and no frame is sent:
    the greedy route the board measured.

    `metrics` is this process's own record of its runs (server_parts/orin_shared_metrics.py); left alone one is built
    from this route's own facts - the model, the owner's capacity and answer cap, whether a picture lane is wired,
    whether the engine is up, and the lifecycle's read-only queue and slot views.  It is what GET /metrics,
    /metrics/prometheus, /status, /v1/status, /v1/telemetry, /props, /slots and /api/health answer from, and every
    chat run writes its row into it.  `telemetry=True` additionally samples the machine with serve's own sampler
    (serve/telemetry.py) on its own thread - off by default, so a route that was never asked for hardware reports
    nothing about the machine.  `cors_origins` behaves as serve's does (server.py:7880-7893): headers only for a /v1/*
    path and an origin on the list, nothing otherwise.  `chat_template` and `chat_template_caps` are the loaded
    template's own text and capability flags, reported by /props when the caller has them; they are not invented here.
    `family` is the model family as the caller knows it (the bootstrap reads it from the template it loaded) and
    /api/health reports it; unknown is null.
    """
    if not isinstance(model, str) or not model:
        raise ValueError('model required')
    secret = api_key.encode('ascii') if api_key else None
    origins = tuple(cors_origins or ())
    end = frozenset(eos_ids)
    metrics = metrics or OrinMetrics(
        model=model, context=OWNER_CELLS, output_cap=_MAX_OUTPUT, ready=ready,
        vision=lambda: picture_stager is not None,
        queue_view=getattr(lifecycle, 'queue_view', None), slot_view=getattr(lifecycle, 'slot_view', None),
        chat_template=chat_template, chat_template_caps=chat_template_caps, telemetry=telemetry, family=family)
    metrics.api_key = bool(api_key)

    def accepts_keyword(callback, keyword):
        if callback is None:
            return False
        try:
            inspect.signature(callback).bind([], **{keyword: True})
            return True
        except (TypeError, ValueError):
            return False

    render_thinking = accepts_keyword(render_prompt, 'enable_thinking')
    picture_thinking = accepts_keyword(picture_stager, 'enable_thinking')
    render_tools = accepts_keyword(render_prompt, 'tools')
    picture_tools = accepts_keyword(picture_stager, 'tools')
    render_effort = accepts_keyword(render_prompt, 'reasoning_effort')
    picture_effort = accepts_keyword(picture_stager, 'reasoning_effort')

    sampling_open = bool(sampling)
    if vocab_size is None:
        vocab_size = getattr(getattr(lifecycle, '_client', None), '_vocab_size', None)
    bias_supported = getattr(lifecycle, 'supports_logit_bias', None)
    if bias_supported is None:
        try:
            parameter = inspect.signature(lifecycle.run).parameters.get('logit_bias')
            bias_supported = parameter is not None and parameter.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        except (TypeError, ValueError, AttributeError):
            bias_supported = False

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        server_version = 'OrinSharedHTTP/1'
        _started = False

        def setup(self):
            self.request.settimeout(min(10., request_timeout))
            super().setup()

        def log_message(self, fmt, *args):
            pass  # never record credentials or request bodies

        def _start(self, status, mime, headers=()):
            self._started = self.close_connection = True
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Connection', 'close')
            self._cors()
            for key, val in headers:
                self.send_header(key, val)
            self.end_headers()

        def _cors(self):
            """serve's rule, unchanged (server.py:7880-7887): CORS headers only for an API path (/v1/*) and only for an
            origin the config lists - nothing otherwise, so a browser keeps every other page away from the API.
            """
            if not origins or not urlsplit(self.path).path.startswith('/v1/'):
                return
            origin = (self.headers.get('Origin') or '').rstrip('/')
            if '*' in origins:
                allow = '*'
            elif origin and origin in origins:
                allow = origin
                self.send_header('Vary', 'Origin')
            else:
                return
            self.send_header('Access-Control-Allow-Origin', allow)
            self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
            asked = self.headers.get('Access-Control-Request-Headers')
            self.send_header('Access-Control-Allow-Headers',
                             asked or 'Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta')
            self.send_header('Access-Control-Max-Age', '600')

        def _text(self, status, body: str):
            data = body.encode()
            from serve.prometheus import CONTENT_TYPE
            self._start(status, CONTENT_TYPE, [('Content-Length', str(len(data)))])
            self.wfile.write(data)

        def _json(self, status, value):
            data = json.dumps(value, separators=(',', ':')).encode()
            self._start(status, 'application/json', [('Content-Length', str(len(data)))])
            self.wfile.write(data)

        def _error(self, status, message, kind='invalid_request_error'):
            from serve.server_parts.base import V1_V1_ALIASES
            path = urlsplit(self.path).path.rstrip('/')
            if path == '/v1/responses' or path.startswith('/v1/responses/'):
                from serve.responses import error_body
                return self._json(status, error_body(message, kind))
            if V1_V1_ALIASES.get(path, path) in ('/v1/messages', '/v1/messages/count_tokens'):
                from serve.server_parts.http_api import anthropic_error_type
                return self._json(status, {'type': 'error', 'error': {
                    'type': anthropic_error_type(status, kind), 'message': message}})
            self._json(status, {'error': {'message': message, 'type': kind}})

        def _sse(self, data):
            self.wfile.write(b'data: ' + data + b'\n\n')
            self.wfile.flush()

        def _sse_json(self, value):
            self._sse(json.dumps(value, separators=(',', ':')).encode())

        def _body(self):
            lengths = self.headers.get_all('Content-Length') or []
            if self.headers.get_all('Transfer-Encoding') or len(lengths) != 1:
                raise ValueError('expected exactly one Content-Length and no Transfer-Encoding')
            length = lengths[0]
            if not length.isascii() or not length.isdigit() or len(length) > 10:
                raise ValueError('invalid Content-Length')
            n = int(length)
            if n > body_limit:
                raise OverflowError
            raw = self.rfile.read(n)
            if len(raw) != n:
                raise ValueError('incomplete request body')
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError('JSON object required')
            return value

        def _authorized(self):
            if secret is None:
                return True
            headers = self.headers.get_all('Authorization') or []
            keys = self.headers.get_all('x-api-key') or []
            # As upstream, a Bearer credential takes precedence over x-api-key.  Reject duplicate
            # credential headers rather than letting an intermediary choose a different value.
            if len(headers) <= 1 and len(keys) <= 1:
                auth = headers[0] if headers else ''
                given = auth[7:].strip() if auth.lower().startswith('bearer ') else (keys[0] if keys else '')
                if secrets.compare_digest(given.encode('latin1'), secret):
                    return True
            self._error(401, 'Unauthorized', 'authentication_error')
            return False

        def do_OPTIONS(self):
            # a CORS preflight: no credentials come with it, so no API key, and it carries no data (server.py:7888)
            self._started = self.close_connection = True
            self.send_response(204)
            self._cors()
            self.send_header('Content-Length', '0')
            self.end_headers()

        def do_GET(self):
            try:
                from .orin_shared_web import serve_static
                raw_path = urlsplit(self.path).path
                if serve_static(self, raw_path):
                    return
                path = raw_path.rstrip('/') or '/'
                if path in ('/health', '/ready', '/v1/health'):
                    if not self._authorized():
                        return
                    available = ready()
                    self._json(200 if available else 503, {'status': 'ready' if available else 'unavailable'})
                    return
                # Every read route below is gated on the key, including /api/health: serve answers /health to anyone
                # (server.py:8266), this lane answers nothing to an unauthenticated reader, and says so here rather
                # than quietly following serve.
                if not self._authorized():
                    return
                if path.startswith('/v1/responses/'):
                    from .orin_shared_responses import stateless_not_found
                    return stateless_not_found(self)
                if path == '/api/health':
                    self._json(200, metrics.health())
                elif path == '/metrics':
                    from serve import prometheus
                    if prometheus.wants_prometheus(self.headers.get('Accept', ''), urlsplit(self.path).query):
                        self._text(200, prometheus.render(metrics.metrics(), metrics.latencies()))
                    else:
                        # the last 12 finished requests; `?requests=all` every one kept (serve.py:8047-8048, #35)
                        self._json(200, metrics.metrics(all_requests='requests=all' in self.path))
                elif path == '/metrics/prometheus':
                    self._text(200, metrics.prometheus())
                elif path == '/status':
                    self._json(200, metrics.status_view())
                elif path == '/v1/status':
                    self._json(200, metrics.v1_status())
                elif path == '/v1/telemetry':
                    self._json(200, metrics.telemetry_view())
                elif path == '/props':
                    asked = (parse_qs(urlsplit(self.path).query).get('model') or [model])[0]
                    props = metrics.props(asked)
                    if props is None:
                        self._error(404, 'model not found')
                    else:
                        self._json(200, props)
                elif path == '/slots':
                    self._json(200, metrics.slots() if ready() else [])
                elif path in ('/v1/models', '/models') or path.startswith(('/v1/models/', '/models/')):
                    data = metrics.models() if ready() else []
                    if path in ('/v1/models', '/models'):
                        self._json(200, {'object': 'list', 'data': data})
                    else:                   # OpenAI's model retrieve (serve.py:8330-8341, #5460)
                        head = '/v1/models/' if path.startswith('/v1/models/') else '/models/'
                        want = unquote(path[len(head):])
                        item = next((m for m in data if m['id'] == want), None)
                        if item is None:
                            self._json(404, {'error': {'message': f"The model '{want}' does not exist",
                                                       'type': 'invalid_request_error', 'param': 'model',
                                                       'code': 'model_not_found'}})
                        else:
                            self._json(200, item)
                else:
                    self._error(404, 'Not found')
            except OSError:
                self.close_connection = True

        def do_DELETE(self):
            path = urlsplit(self.path).path.rstrip('/')
            if not path.startswith('/v1/responses/'):
                return self.send_error(501, "Unsupported method ('DELETE')")
            try:
                if self._authorized():
                    from .orin_shared_responses import stateless_not_found
                    return stateless_not_found(self)
            except OSError:
                self.close_connection = True

        @contextmanager
        def _watch(self):
            # The listener bounds handler count, so the disconnect watchers are
            # bounded as well. Peek only after the request body has been read.
            cancel, done = threading.Event(), threading.Event()

            def watch():
                poll = select.poll()
                poll.register(self.connection, select.POLLIN)
                while not done.wait(.05):
                    try:
                        if not poll.poll(0):
                            continue
                        if self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT):
                            # Bytes after the declared body are a protocol violation on a
                            # close-framed connection: stop serving this socket.
                            cancel.set()
                            return
                    except (BlockingIOError, InterruptedError):
                        continue
                    except OSError:
                        pass
                    cancel.set()
                    return

            thread = threading.Thread(target=watch, daemon=True)
            thread.start()
            try:
                yield cancel
            finally:
                done.set()
                thread.join()

        def do_POST(self):
            try:
                if not self._authorized():
                    return
                from serve.server_parts.base import V1_V1_ALIASES
                path = urlsplit(self.path).path.rstrip('/')
                path = V1_V1_ALIASES.get(path, path)
                if path.startswith('/v1/responses/'):
                    from .orin_shared_responses import stateless_not_found
                    return stateless_not_found(self)
                # Counting needs only the loaded renderer, not a ready engine or a lifecycle owner.
                if path != '/v1/messages/count_tokens' and not ready():
                    return self._error(503, 'Engine unavailable', 'server_error')
                try:
                    body = self._body()
                except OverflowError:
                    return self._error(413, 'Request body too large')
                except (ValueError, RecursionError):
                    return self._error(400, 'Invalid JSON request')
                if path == '/v1/messages/count_tokens':
                    from .orin_shared_messages import handle_count_tokens
                    return handle_count_tokens(self, body, model=model, render_prompt=render_prompt,
                                               render_thinking=render_thinking, render_tools=render_tools,
                                               render_effort=render_effort, picture_stager=picture_stager,
                                               picture_thinking=picture_thinking, picture_tools=picture_tools,
                                               picture_effort=picture_effort)
                with self._watch() as cancel:
                    if path == '/v1/responses':
                        from .orin_shared_responses import handle_responses
                        return handle_responses(self, body, lifecycle=lifecycle, ready=ready, cancel=cancel, model=model,
                                                render_prompt=render_prompt, render_thinking=render_thinking,
                                                render_tools=render_tools, render_effort=render_effort,
                                                picture_stager=picture_stager, picture_thinking=picture_thinking,
                                                picture_tools=picture_tools, picture_effort=picture_effort,
                                                sampling_enabled=sampling_open, decoder_factory=decoder_factory,
                                                token_bytes=token_bytes, end_tokens=end, metrics=metrics,
                                                encode_text=encode_text,
                                                progress_every_s=progress_every_s, progress_out=progress_out,
                                                request_timeout=request_timeout)
                    if path == '/v1/messages':
                        from .orin_shared_messages import handle_messages
                        return handle_messages(self, body, lifecycle=lifecycle, ready=ready, cancel=cancel, model=model,
                                               render_prompt=render_prompt, render_thinking=render_thinking,
                                               render_tools=render_tools, render_effort=render_effort,
                                               picture_stager=picture_stager, picture_thinking=picture_thinking,
                                               picture_tools=picture_tools, picture_effort=picture_effort,
                                               sampling_enabled=sampling_open, decoder_factory=decoder_factory,
                                               token_bytes=token_bytes, end_tokens=end, metrics=metrics,
                                               encode_text=encode_text,
                                               progress_every_s=progress_every_s, progress_out=progress_out,
                                               request_timeout=request_timeout)
                    if path in ('/v1/orin/leases', '/v1/orin/leases/reset', '/v1/orin/leases/drop'):
                        self._lease_route(body, cancel, path)
                    elif path == '/v1/chat/completions':
                        self._chat(body, cancel)
                    elif path == '/v1/orin/batch':
                        self._batch(body, cancel)
                    else:
                        self._error(404, 'Not found')
            except OSError:
                self.close_connection = True

        def _lease_route(self, body, cancel, path):
            lease = body.get('lease')
            create = path == '/v1/orin/leases'
            if (create and body) or (not create and (set(body) != {'lease'} or not self._lease_id(lease))):
                return self._error(400, 'Invalid lease request')
            fresh = None
            try:
                if create:
                    fresh = lifecycle.create(timeout=request_timeout, cancel=cancel)
                elif path.endswith('/reset'):
                    fresh = lifecycle.reset(lease, timeout=request_timeout, cancel=cancel)
                else:
                    lifecycle.drop(lease, timeout=request_timeout, cancel=cancel)
            except ValueError:
                return self._error(404, 'Invalid lease')
            except (RuntimeError, TimeoutError):
                return self._error(503, 'Lease operation unavailable', 'server_error')
            if fresh is None:
                return self._json(200, {'deleted': True})
            try:
                if cancel.is_set():
                    raise ConnectionError('lease reply abandoned')
                self._json(201 if create else 200, {'lease': fresh})
            except OSError:
                # An unacknowledged lease must not consume one of the four slots.
                try:
                    lifecycle.drop(fresh, timeout=request_timeout)
                except (RuntimeError, TimeoutError, ValueError):
                    lifecycle.close()
                raise

        @staticmethod
        def _lease_id(value):
            return isinstance(value, str) and 0 < len(value) <= 128 and value.isascii()

        def _message_error(self, detail, *, batch_index=None):
            record = dict(detail)
            if batch_index is not None:
                record['batch_index'] = batch_index
            # Only fixed reason labels, indices, and JSON value types; no message text, keys, or media data.
            print('Orin shared HTTP rejected messages: ' + json.dumps(record, ensure_ascii=True, sort_keys=True),
                  file=sys.stderr, flush=True)
            return self._error(400, 'Only text chat messages are supported')

        def _batch(self, body, cancel):
            if set(body) - _BATCH_ALLOWED or body.get('model', model) != model:
                return self._error(400, 'Invalid sampled-MTP batch request')
            requests = body.get('requests')
            if not isinstance(requests, list) or not 1 <= len(requests) <= 4:
                return self._error(400, 'A sampled-MTP batch must contain one to four requests')
            work = []
            messages_by_index = []
            for batch_index, item in enumerate(requests):
                if not isinstance(item, dict) or set(item) - _BATCH_ITEM_ALLOWED:
                    return self._error(400, 'Unsupported sampled-MTP batch field')
                lease = item.get('strata_lease')
                if 'strata_lease' in item and not self._lease_id(lease):
                    return self._error(400, 'Invalid lease')
                messages, message_error = _normalize_messages(item.get('messages'))
                if message_error is not None:
                    return self._message_error(message_error, batch_index=batch_index)
                if _has_pictures(messages):
                    # The sampled-MTP batch profile does not support S_IMG.
                    return self._error(400, 'Images are not supported in a batch request on this route')
                # The sampled-MTP batch items are fitted the same way: an item that names no cap is given the
                # owner's whole capacity and shortened to its own room below.
                maximum = item.get('max_completion_tokens', item.get('max_tokens', _MAX_OUTPUT))
                if (type(maximum) is not int or not 1 <= maximum <= _MAX_OUTPUT or
                        ('max_completion_tokens' in item and 'max_tokens' in item)):
                    return self._error(400, 'Invalid output token limit')
                try:
                    prompt = render_prompt(messages)
                    if not isinstance(prompt, (list, tuple)) or not prompt:
                        raise ValueError
                except (ValueError, RecursionError):
                    return self._error(400, 'Could not render prompt')
                fitted = _fit_output(len(prompt), maximum)
                if fitted is None:
                    # The prompt alone fills the owner: refused, never truncated.
                    return self._error(413, 'Request exceeds available context capacity')
                maximum = fitted      # the batch lane shortens a cap the same way the serial route does
                temperature = item.get('temperature', 0.0)
                top_k = item.get('top_k', 0)
                min_keep = item.get('min_keep', 1)
                last_n = item.get('penalty_last_n', 0)
                seed = item.get('seed', secrets.randbits(64))
                sampling = {
                    'seed': seed, 'temperature': temperature, 'top_k': top_k,
                    'top_p': item.get('top_p', 1.0), 'min_p': item.get('min_p', 0.0), 'min_keep': min_keep,
                    'penalty_last_n': last_n, 'penalty_repeat': item.get('repetition_penalty', 1.0),
                    'penalty_freq': item.get('frequency_penalty', 0.0),
                    'penalty_present': item.get('presence_penalty', 0.0),
                }
                if (type(seed) is not int or not 0 <= seed < (1 << 64) or
                        type(top_k) is not int or not 0 <= top_k <= 64 or
                        type(min_keep) is not int or not 1 <= min_keep <= 64 or
                        type(last_n) is not int or not 0 <= last_n <= 4096 or
                        type(temperature) not in (int, float) or not 0 <= temperature <= 100 or
                        type(sampling['top_p']) not in (int, float) or not 0 <= sampling['top_p'] <= 1 or
                        type(sampling['min_p']) not in (int, float) or not 0 <= sampling['min_p'] <= 1 or
                        type(sampling['penalty_repeat']) not in (int, float) or not 0.01 <= sampling['penalty_repeat'] <= 100 or
                        type(sampling['penalty_freq']) not in (int, float) or not -100 <= sampling['penalty_freq'] <= 100 or
                        type(sampling['penalty_present']) not in (int, float) or not -100 <= sampling['penalty_present'] <= 100):
                    return self._error(400, 'Invalid sampled-MTP sampling parameters')
                def prepare(record, _messages=messages):
                    if record is None or continuation is None:
                        return None
                    composed = continuation(_messages, record)
                    if composed is None:
                        return None
                    if not isinstance(composed, (list, tuple)) or not composed:
                        raise Refused('invalid_request')
                    return composed
                work.append({'lease': lease, 'prompt': prompt, 'max_new': maximum, 'sampling': sampling,
                             'prepare': prepare if lease is not None and continuation is not None else None})
                messages_by_index.append(messages)
            try:
                results = lifecycle.run_batch(work, timeout=request_timeout, cancel=cancel)
            except Refused as exc:
                if exc.reason == 'capacity':
                    return self._error(413, 'Request exceeds available context capacity')
                if exc.reason == 'prefix':
                    return self._error(409, 'Prompt does not extend the committed lease history')
                return self._error(400, 'Request refused by engine')
            except ValueError:
                return self._error(404, 'Invalid lease')
            except (RuntimeError, TimeoutError):
                return self._error(503, 'Engine unavailable', 'server_error')
            if cancel.is_set():
                return
            choices, usage_prompt, usage_completion = [], 0, 0
            for index, result in enumerate(results):
                decoder = (decoder_factory or (lambda: codecs.getincrementaldecoder('utf-8')('replace')))()
                emitted = []
                stopped = False
                for token in result['tokens']:
                    if token in end:
                        stopped = True
                        continue
                    emitted.append(decoder.decode(token_bytes(token), final=False))
                emitted.append(decoder.decode(b'', final=True))
                content = ''.join(emitted)
                if result['lease'] is not None and continuation is not None and result['epoch'] is not None:
                    ids = array('i', result['submitted_prompt'])
                    ids.extend(result['tokens'])
                    if len(result['tokens']) == result['generated']:
                        try:
                            lifecycle.retain(result['lease'], epoch=result['epoch'], ids=ids,
                                             prev_count=len(messages_by_index[index]),
                                             prev_sha=_turn_digest(messages_by_index[index]), answer=content)
                        except (ValueError, RuntimeError, TimeoutError, OverflowError):
                            pass
                choices.append({'index': index, 'message': {'role': 'assistant', 'content': content},
                                'finish_reason': 'stop' if stopped else 'length'})
                usage_prompt += result['prompt']
                usage_completion += result['generated']
            self._json(200, {'id': 'chatcmpl-' + uuid.uuid4().hex, 'created': int(time.time()), 'model': model,
                             'object': 'chat.completion', 'choices': choices,
                             'usage': {'prompt_tokens': usage_prompt, 'completion_tokens': usage_completion,
                                       'total_tokens': usage_prompt + usage_completion}})

        def _chat(self, body, cancel):
            rejected = _unsupported_chat_fields(body)
            if rejected:
                # Names only: JSON escaping prevents log-line injection; never log field values or request bodies.
                print('Orin shared HTTP rejected chat fields: ' + json.dumps(sorted(rejected), ensure_ascii=True),
                      file=sys.stderr, flush=True)
                return self._error(400, 'Unsupported chat request field')
            if body.get('model', model) != model:
                return self._error(404, 'Unknown model')
            stream = body.get('stream', False)
            if type(stream) is not bool:
                return self._error(400, 'Expected boolean stream')
            lease = body.get('strata_lease')
            if 'strata_lease' in body and not self._lease_id(lease):
                return self._error(400, 'Invalid lease')
            messages, message_error = _normalize_messages(body.get('messages'))
            if message_error is not None:
                return self._message_error(message_error)
            pictures = _has_pictures(messages)
            if pictures and picture_stager is None:
                return self._error(400, 'Images are not enabled on this serving route')
            options = body.get('options') or {}
            completion_max = body.get('max_completion_tokens')
            legacy_max = body.get('max_tokens')
            option_max = options.get('num_predict')
            # A request that names no cap gets the room the context itself leaves, as serve gives it
            # (`output_cap`, server.py:5056-5064: "a request with no max_tokens gets exactly that"), and the fit
            # below takes the prompt's cells off it per request (`fit_max_tokens`, server.py:6195-6205).  It used to
            # be a fixed 256 here, which quietly capped every Open WebUI turn at 256 tokens out of 262,144.
            max_new = next((value for value in (completion_max, legacy_max, option_max) if value is not None),
                           _MAX_OUTPUT)
            if (type(max_new) is not int or not 1 <= max_new <= _MAX_OUTPUT
                    or (completion_max is not None and legacy_max is not None)):
                return self._error(400, 'Invalid output token limit')
            # Checked before any picture is encoded: a request the engine could not sample with is refused here, not
            # after the work.  With the lane closed this always returns None, so no frame is sent and the run is the
            # greedy run it has always been.
            wanted, sampling_bad = serial_sampling(body, lane_open=sampling_open)
            if sampling_bad:
                # Names only, as above: never a field's value and never the request body.
                print('Orin shared HTTP rejected sampling fields: '
                      + json.dumps(sorted(sampling_bad), ensure_ascii=True), file=sys.stderr, flush=True)
                return self._error(400, 'Unsupported chat request field')
            try:
                bias = normalize_logit_bias(body.get('logit_bias'), vocab_size)
            except (ValueError, TypeError, OverflowError) as exc:
                return self._error(400, str(exc))
            if bias and (not sampling_open or not bias_supported):
                return self._error(400, 'logit_bias requires --orin-shared-sampling and a supporting shared-KV lane')
            requested_lp = body.get('logprobs')
            top_lp = body.get('top_logprobs')
            if requested_lp is not None and type(requested_lp) is not bool:
                return self._error(400, 'logprobs must be a boolean')
            if top_lp is not None and (type(top_lp) is not int or not 0 <= top_lp <= 20 or requested_lp is not True):
                return self._error(400, 'top_logprobs requires logprobs=true and must be an integer from 0 to 20')
            lp_k = (top_lp if top_lp is not None else 0) if requested_lp is True else None
            if lp_k is not None and not getattr(lifecycle, 'supports_logprobs', False):
                return self._error(400, 'logprobs is unavailable on this serving lane')
            # The shared wire cannot inject an opening after thinking; forced calls skip thinking for this turn.
            from .orin_shared_tools import select_tools, append_force
            budget = budget_of(body)
            thinking, effort = resolve_reasoning(body.get('reasoning_effort'), budget)
            tools = body.get('tools') or []
            schemas = [tool['function'] for tool in tools]
            schemas, _, force = select_tools(body.get('tool_choice'), schemas)
            if schemas is None:
                tools = []
                schemas = []
            if force:
                thinking, effort = False, None
            from serve.structured import StructuredOutputError, prepare_format, validated_json
            try:
                messages, validator = prepare_format(body.get('response_format'), messages, with_tools=bool(tools))
            except (ValueError, TypeError, RecursionError) as exc:
                return self._error(400, str(exc))
            stop = body.get('stop') if body.get('stop') is not None else options.get('stop')
            stops = [stop] if isinstance(stop, str) else (stop or [])
            if tools and not (picture_tools if pictures else render_tools):
                return self._error(400, 'Tool definitions are not supported by this renderer')
            images = None
            try:
                if pictures:
                    # The stager renders the conversation, encodes its pictures, and stages the embedding files the
                    # engine reads by name; the ids it returns carry one <|image_pad|> per image token.
                    kwargs = {}
                    if thinking and picture_thinking:
                        kwargs['enable_thinking'] = True
                        if effort is not None and picture_effort:
                            kwargs['reasoning_effort'] = effort
                    if tools:
                        kwargs['tools'] = tools
                    prompt, images = picture_stager(messages, **kwargs)
                    if not isinstance(prompt, (list, tuple)) or not prompt or not isinstance(images, list) or not images:
                        raise ValueError('prompt and its pictures do not match')
                else:
                    kwargs = {}
                    if thinking and render_thinking:
                        kwargs['enable_thinking'] = True
                        if effort is not None and render_effort:
                            kwargs['reasoning_effort'] = effort
                    if tools:
                        kwargs['tools'] = tools
                    prompt = render_prompt(messages, **kwargs)
                if not isinstance(prompt, (list, tuple)) or not prompt:
                    raise ValueError
                prompt = append_force(prompt, force, encode_text)
                decoder = (decoder_factory or (lambda: codecs.getincrementaldecoder('utf-8')('replace')))()
            except (ValueError, RecursionError):
                return self._error(400, 'Could not render prompt' if not pictures else
                                   'Could not read this request\'s prompt or its image')
            try:
                require_continuation_support(lifecycle, thinking and (picture_thinking if pictures else render_thinking),
                                             budget, encode_text)
            except ValueError as exc:
                return self._error(400, str(exc))
            # The room is what this render left, in the owner's cells: text and picture prompts are both counted here
            # because the picture tokens are cells too.  A lease's continuation can compose a longer prompt on the
            # worker (below), and the wire's own `prompt + max_new <= OWNER_CELLS` check with it stays the last word -
            # a composed prompt that no longer fits is still the 413 it has always been.
            fitted = _fit_output(len(prompt), max_new)
            if fitted is None:
                return self._error(413, 'Request exceeds available context capacity')
            max_new = fitted
            submitted = prompt
            prepare = None
            if (lease is not None and continuation is not None and not pictures and not thinking and not tools
                    and not stops and validator is None):
                def prepare(record, _prompt=prompt):
                    # Runs on the lifecycle worker, after this lease's previous run has
                    # reached its terminal event, and only for this lease's own history.
                    nonlocal submitted
                    if record is None:
                        return None
                    composed = continuation(messages, record)
                    if composed is None:
                        return None
                    if not isinstance(composed, (list, tuple)) or not composed:
                        raise Refused('invalid_request')  # internal guard: a composed prompt is a token list
                    submitted = composed
                    # The engine reads this prompt, not the shorter one the request rendered, and the engine's
                    # per-commit lines report positions in it: the record has to know its real length or "1,024 of
                    # 613 tokens" is what a dashboard would read.
                    metrics.note_prompt_total(row, len(composed))
                    return composed
            # serve's [strata] progress lines for this run: the clock starts here, where serve starts its status row
            # (server.py:6683), one step before the engine call, so the queue and the prompt read are both in it.  The
            # row is the same record GET /metrics reads live and later reads as one finished request.
            row = metrics.begin(prompt_tokens=len(prompt), max_new=max_new)
            progress = _Progress(len(prompt), max_new, every=progress_every_s, out=progress_out,
                                 row=row, metrics=metrics)
            try:
                run_options = {'timeout': request_timeout, 'cancel': cancel, 'prepare': prepare,
                               'collect': lease is not None, 'images': images, 'sampling': wanted}
                if bias:
                    run_options['logit_bias'] = bias
                if lp_k is not None:
                    run_options['logprobs'] = lp_k
                session = lifecycle.run(lease, prompt, max_new, **run_options)
            except Refused as exc:
                # A run the engine never accepted: not a finished request, and not in the totals.
                metrics.abandon(row)
                if exc.reason == 'capacity':
                    return self._error(413, 'Request exceeds available context capacity')
                if exc.reason == 'prefix':
                    return self._error(409, 'Prompt does not extend the committed lease history')
                return self._error(400, 'Request refused by engine')
            except ValueError:
                metrics.abandon(row)
                return self._error(404, 'Invalid lease')
            except (RuntimeError, TimeoutError):
                metrics.abandon(row)
                return self._error(503, 'Engine unavailable', 'server_error')
            ident, created = 'chatcmpl-' + uuid.uuid4().hex, int(time.time())
            row['id'] = ident
            # Which of the engine's four slots this run is on (the lease itself never leaves this process, and a host
            # stand-in whose leases name no slot reports nothing).
            row['slot'] = lifecycle.slot_of(session.lease) if hasattr(lifecycle, 'slot_of') else None
            # How many cells the engine was asked to read: what this request rendered, or the longer prompt a named
            # lease's committed ids composed on the worker.  "reading the prompt: N of M" and GET /metrics' prompt
            # total are only honest against the length the engine was given.
            if getattr(session, 'submitted_cells', None):
                metrics.note_prompt_total(row, session.submitted_cells)
            common = {'id': ident, 'created': created, 'model': model}
            from serve.frontend import OutputParser
            # recover=True matches serve's own default ("tool_call_recovery" is on since 0.2.8, see
            # server_parts.http_api.tool_call_recovery_setting): the Qwen4 rescues of #10174 (a call written right
            # behind prose in the reasoning) and #10203 (a call whose parameters have no </parameter> closer)
            # are both gated on it.
            parser = (OutputParser(thinking=thinking and (picture_thinking if pictures else render_thinking),
                                   tools=schemas, declared_only=True, recover=True, stream_tools=True)
                      if thinking or tools else None)
            budget_control = ThinkingBudget(budget, thinking and (picture_thinking if pictures else render_thinking),
                                            parser, encode_text, session)
            # A named lease may have submitted a longer prompt than the route rendered.
            submitted_cells = getattr(session, 'submitted_cells', None)
            effective_max = min(max_new, OWNER_CELLS - submitted_cells) if submitted_cells else max_new
            first_done = None
            wrapped = False
            answer, reasoning, calls = [], [], []
            lp_text = _LogprobText(token_bytes) if lp_k is not None else None
            lp_entries = {'content': [], 'reasoning_content': []}
            streamed_calls = {}
            tool_seen = False
            finish = 'length'
            # Generated tokens the parser was inside the thinking block for.  This is serve's rule for thinking_n
            # (server.py:6766): the parser's state as the token arrives, not the text it happens to turn into, so a
            # piece the stop-string hold keeps back shifts the count by that piece and no token is counted twice.
            reasoning_tokens = 0
            stop_buffer = ''
            stop_hit = False
            # A few models emit an opening tag even when the prompt already prefills it.
            lead = '' if thinking and (picture_thinking if pictures else render_thinking) else None

            include_usage = (body.get('stream_options') or {}).get('include_usage', False)
            buffered = []
            buffering = stream and validator is not None

            def chunk(delta, reason=None, logprobs=None):
                choice = {'index': 0, 'delta': delta, 'finish_reason': reason}
                if logprobs:
                    choice['logprobs'] = logprobs
                payload = {**common, 'object': 'chat.completion.chunk', 'choices': [choice]}
                if include_usage:
                    payload['usage'] = None
                if buffering:
                    buffered.append(payload)
                else:
                    self._sse_json(payload)

            def emit_events(events):
                nonlocal finish, buffering, tool_seen
                for parsed in events:
                    progress.event(parsed.kind, getattr(parsed.call, 'name', None))
                    if parsed.kind in ('content', 'reasoning') and parsed.text:
                        field = 'content' if parsed.kind == 'content' else 'reasoning_content'
                        (answer if parsed.kind == 'content' else reasoning).append(parsed.text)
                        entries = lp_text.take(parsed.text) if lp_text else []
                        lp_entries[field].extend(entries)
                        if stream:
                            chunk({field: parsed.text}, logprobs={field: entries} if entries else None)
                    elif parsed.kind == 'tool_start':
                        tool_seen = True
                        index = len(streamed_calls)
                        streamed_calls[parsed.call.id] = index
                        if stream:
                            if buffering:
                                buffering = False
                                for item in buffered:
                                    self._sse_json(item)
                                buffered.clear()
                            chunk({'tool_calls': [{'index': index, 'id': parsed.call.id, 'type': 'function',
                                                   'function': {'name': parsed.call.name, 'arguments': ''}}]})
                    elif parsed.kind == 'tool_args':
                        if stream and parsed.call.id in streamed_calls:
                            chunk({'tool_calls': [{'index': streamed_calls[parsed.call.id],
                                                   'function': {'arguments': parsed.text}}]})
                    elif parsed.kind == 'tool_call':
                        tool_seen = True
                        call = {'id': parsed.call.id, 'type': 'function',
                                'function': {'name': parsed.call.name,
                                             'arguments': json.dumps(parsed.call.arguments, ensure_ascii=True)}}
                        calls.append(call)
                        finish = 'tool_calls'
                        if stream and parsed.call.id not in streamed_calls:
                            if buffering:
                                buffering = False
                                for item in buffered:
                                    self._sse_json(item)
                                buffered.clear()
                            index = len(streamed_calls)
                            streamed_calls[parsed.call.id] = index
                            chunk({'tool_calls': [{'index': index, **call}]})

            def parse_text(text, final=False):
                nonlocal lead
                if lead is not None:
                    lead += text
                    tag = '<think>'
                    if not final and tag.startswith(lead) and len(lead) < len(tag):
                        return
                    text = lead[len(tag):] if lead.startswith(tag) else lead
                    lead = None
                if parser is None:
                    if text:
                        progress.event('content')
                        answer.append(text)
                        entries = lp_text.take(text) if lp_text else []
                        lp_entries['content'].extend(entries)
                        if stream:
                            chunk({'content': text}, logprobs={'content': entries} if entries else None)
                else:
                    if text:
                        emit_events(parser.feed(text))
                    if final:
                        emit_events(parser.finish())

            def emit(text, final=False):
                nonlocal stop_buffer, stop_hit, finish
                if stop_hit:
                    return
                stop_buffer += text
                positions = [stop_buffer.find(s) for s in stops if s in stop_buffer]
                if positions:
                    position = min(positions)
                    parse_text(stop_buffer[:position])
                    stop_buffer = ''
                    stop_hit = True
                    if finish != 'tool_calls':
                        finish = 'stop'
                    return
                keep = 0
                if not final:
                    keep = max((n for s in stops for n in range(1, min(len(s), len(stop_buffer) + 1))
                                if stop_buffer.endswith(s[:n])), default=0)
                ready = stop_buffer[:-keep] if keep else stop_buffer
                stop_buffer = stop_buffer[-keep:] if keep else ''
                parse_text(ready, final=final)

            try:
                # The run's own clock: t_start is the engine's acceptance frame (orin_shared_wire.Run.started), the
                # cut between reading the prompt and writing the answer is the first generated token - the fresh
                # cells are read by then - and the decode span runs from that token to the done frame.  Nothing is
                # in both spans, and the prompt's cached part is in neither: S_DONE says how much was reused.
                t_start = session.started_at if session.started_at is not None else time.perf_counter()
                t_first = None
                written = 0
                with session:
                    if cancel.is_set():
                        progress.done(row['generated'], 'cancel', True)
                        metrics.finish(row, finish='cancel', generated=row['generated'])
                        return
                    if stream:
                        self._start(200, 'text/event-stream', [('Cache-Control', 'no-cache')])
                        chunk({'role': 'assistant'})
                    if force:
                        emit_events(parser.feed(force))
                    event = session.event()
                    arrival = time.perf_counter()
                    while event.kind not in ('done', 'cancelled'):
                        if cancel.is_set():
                            progress.done(row['generated'], 'cancel', True)
                            metrics.finish(row, finish='cancel', generated=row['generated'])
                            return
                        action = 'next'
                        if event.kind == 'token':
                            written += 1
                            if t_first is None:
                                t_first = arrival
                                progress.first()
                            if event.token in end:
                                action = 'finish'
                                if finish != 'tool_calls':
                                    finish = 'stop'
                            else:
                                if parser is not None:
                                    reasoning_tokens += in_reasoning(parser)
                                budget_control.count(parser)
                                if lp_text:
                                    lp_text.add(event.token, getattr(event, 'logprob', None))
                                emit(decoder.decode(token_bytes(event.token), final=False))
                                if parser is not None:
                                    # serve names the phase from the events this token produced and from the state it
                                    # is left in (_note then _progress, server.py:6773-6780), not from the state it
                                    # was in before the token was read.
                                    progress.state(parser.state)
                                if stop_hit:
                                    action = 'finish'
                                else:
                                    wrap = budget_control.wrap(parser, decoder, written, effective_max,
                                                               held=bool(lead or stop_buffer))
                                    if wrap is not None:
                                        extra, remaining = wrap
                                        if remaining < 1:
                                            action, finish = 'finish', 'length'
                                        else:
                                            wrapped = True
                                            for token in extra:
                                                written += 1
                                                if stream:
                                                    row['generated'] = written
                                                reasoning_tokens += in_reasoning(parser)
                                                if lp_text:
                                                    lp_text.add(token, None)
                                                emit(decoder.decode(token_bytes(token), final=False))
                                                if stop_hit:
                                                    break
                                            if stop_hit:
                                                action = 'finish'
                                            else:
                                                first_done, continued = session.continue_run(extra, remaining)
                                                progress.tick(written)
                                                arrival = time.perf_counter()
                                                if not continued:
                                                    event, finish = first_done, 'length'
                                                    break
                                                event = session.event()
                                                arrival = time.perf_counter()
                                                continue
                        elif event.kind != 'poll':
                            raise RuntimeError('unexpected lifecycle event')
                        # One line per step at serve's cadence: for a prefill chunk (S_POLL) the reading line, for a
                        # generated token the phase line - each naming what this step left the run at.
                        progress.tick(written)
                        event = session.respond(action)
                        arrival = time.perf_counter()
                    if event.kind == 'cancelled' or cancel.is_set():
                        progress.done(row['generated'], 'cancel', True)
                        metrics.finish(row, finish='cancel', generated=row['generated'])
                        return
                    if stop_hit:
                        parse_text('', final=True)
                    else:
                        emit(decoder.decode(b'', final=True), final=True)
                if validator is not None and not calls and (not stream or not tool_seen):
                    raw_answer = ''.join(answer)
                    content = validated_json(raw_answer, validator, finish)
                    structured_lp = None
                    if lp_text:
                        from .openai_api import _structured_logprobs
                        content, structured_lp = _structured_logprobs(
                            {'message': {'content': raw_answer}, 'logprobs': lp_entries}, content)
                        lp_entries = {'content': (structured_lp or {}).get('content', []),
                                      'reasoning_content': (structured_lp or {}).get('reasoning_content', [])}
                    answer[:] = [content]
                    if stream:
                        buffering = False
                        buffered.clear()
                        chunk({'role': 'assistant'})
                        delta = {'content': answer[0]}
                        if reasoning:
                            delta['reasoning_content'] = ''.join(reasoning)
                        chunk(delta, logprobs=structured_lp)
                report = first_done or event
                # A budget wrap can split one HTTP answer into two engine runs. Count each completed leg once.
                done_events = [report] if report is event else [report, event]
                offered = [getattr(e, 'drafts_offered', None) for e in done_events]
                accepted = [getattr(e, 'drafts_accepted', None) for e in done_events]
                drafts_offered = sum(v for v in offered if v is not None) if any(v is not None for v in offered) else None
                drafts_accepted = sum(v for v in accepted if v is not None) if any(v is not None for v in accepted) else None
                generated = written if wrapped else event.generated
                progress.done(generated, finish, False)
                if (lease is not None and continuation is not None and not thinking and not tools and not stops
                        and validator is None):
                    # Thinking turns use a different template prefix. Do not publish continuation records for them;
                    # a later turn falls back to plain rendering and the engine's exact-prefix check.
                    # Bookkeeping only, and only for what this owner actually committed.
                    # It is recorded before the client is told the turn is finished.
                    tokens = session.committed()
                    if tokens is not None and len(tokens) == event.generated:
                        ids = array('i', submitted)
                        ids.extend(tokens)
                        try:
                            lifecycle.retain(lease, epoch=session.epoch, ids=ids, prev_count=len(messages),
                                             prev_sha=_turn_digest(messages), answer=''.join(answer))
                        except (ValueError, RuntimeError, TimeoutError, OverflowError):
                            pass
                # What this run read and what it wrote, in the names Strata's clients already read: the part of the
                # prompt the owner's session already held (S_DONE's reused field), the tokens written while thinking,
                # and llama.cpp's timings, built by the same helper serve's own route calls
                # (serve.server_parts.core.request_timings) from the run's clock and the wire's counters.
                usage = {'prompt_tokens': report.prompt, 'completion_tokens': generated,
                         'total_tokens': report.prompt + generated,
                         'prompt_tokens_details': {'cached_tokens': report.reused or 0},
                         'completion_tokens_details': {'reasoning_tokens': reasoning_tokens}}
                # The two spans this process measured, kept as measured and handed to both readers.  They used to
                # be read back out of request_timings' reply, which names them llama.cpp's way (predicted_ms, not
                # decode_ms, core.py:417-424) - so this run's record took decode_ms=None, its decode_tok_s went
                # missing from /metrics and /v1/telemetry, the llamacpp:tokens_predicted_seconds_total stayed 0, and
                # the latency histogram saw a 0 s decode for every request.
                prompt_ms = None if t_first is None else (t_first - t_start) * 1000.0
                decode_ms = None if t_first is None else (arrival - t_first) * 1000.0
                timings = request_timings(report.prompt, generated, {
                    'prompt_ms': prompt_ms, 'decode_ms': decode_ms,
                    'reused': report.reused, 'prompt_read': report.prompt - (report.reused or 0),
                    'generated': generated, 'finish': finish, 'drafts_offered': drafts_offered,
                    'drafts_accepted': drafts_accepted}) if t_first is not None else None
                # This run's record: the cells the engine read and already held, the tokens it wrote, the tokens it
                # wrote while thinking, the two spans the route's own clock measured, and what the parser had to read
                # as text (parser.unread) or repair (parser.notes), which is what serve adds to its totals
                # (server.py:7205, 7215).  Written before the reply leaves, so a client that drops the connection
                # mid-write still leaves a finished request behind.
                metrics.finish(row, finish=finish, prompt_tokens=report.prompt, reused=report.reused,
                               generated=generated, reasoning_tokens=reasoning_tokens,
                               prompt_ms=prompt_ms, decode_ms=decode_ms,
                               drafts_offered=drafts_offered, drafts_accepted=drafts_accepted,
                               first_engine_token_s=None if t_first is None else t_first - t_start, timings=timings,
                               unread=getattr(parser, 'unread', 0) or 0,
                               args_repaired=len(getattr(parser, 'notes', None) or ()))
                if stream:
                    last = {**common, 'object': 'chat.completion.chunk',
                            'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}],
                            'usage': None if include_usage else usage}
                    if timings:
                        # serve rides the speed on the finish_reason chunk, with or without include_usage
                        # (server.py:7498), so a client reading the stream gets it either way.
                        last['timings'] = timings
                    self._sse_json(last)
                    if include_usage:
                        self._sse_json({**common, 'object': 'chat.completion.chunk', 'choices': [], 'usage': usage})
                    self._sse(b'[DONE]')
                else:
                    message = {'role': 'assistant', 'content': ''.join(answer)}
                    if reasoning:
                        message['reasoning_content'] = ''.join(reasoning)
                    if calls:
                        message['tool_calls'] = calls
                    choice = {'index': 0, 'message': message, 'finish_reason': finish}
                    if lp_text and any(lp_entries.values()):
                        choice['logprobs'] = {'content': lp_entries['content'], 'refusal': None}
                        if lp_entries['reasoning_content']:
                            choice['logprobs']['reasoning_content'] = lp_entries['reasoning_content']
                    body = {**common, 'object': 'chat.completion', 'choices': [choice], 'usage': usage}
                    if timings:
                        body['timings'] = timings     # openai_api.openai_collect answers with it the same way
                    self._json(200, body)
            except OSError:
                # The reply stopped reaching the client.  The run itself ended when the session was left, which is a
                # cancel; if the record was already written (a failure after the last byte) nothing is added.
                metrics.finish(row, finish='cancel', generated=row['generated'])
                self.close_connection = True
            except StructuredOutputError as exc:
                metrics.finish(row, finish='error', generated=row['generated'])
                detail = {'type': 'structured_output_failed', 'code': 'structured_output_failed', 'message': str(exc)}
                if stream and self._started:
                    self._sse_json({'error': detail})
                    self._sse(b'[DONE]')
                elif not self._started:
                    self._json(502, {'error': detail})
            except (RuntimeError, TimeoutError, ValueError):
                if cancel.is_set():
                    metrics.finish(row, finish='cancel', generated=row['generated'])
                    return
                metrics.finish(row, finish='error', generated=row['generated'])
                if stream and self._started:
                    self._sse_json({'error': {'message': 'Generation failed', 'type': 'server_error'}})
                elif not self._started:
                    self._error(503, 'Generation failed', 'server_error')

    Handler.metrics = metrics        # the caller's way to stop what this record keeps running (the machine sampler)
    return Handler
