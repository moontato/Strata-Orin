"""Anthropic Messages and prompt token counting for the Orin shared server."""
import codecs
import json
import time

from serve.frontend import _has_image, anthropic_to_messages, anthropic_tools, OutputParser, Event
from serve.server_parts.anthropic_api import anthropic_collect
from serve.server_parts.core import StopMatcher
from .orin_shared_wire import Refused
from .orin_shared_tools import append_force, select_tools
from .orin_shared_reasoning import BUDGET_FIELDS, ThinkingBudget, budget_of, in_reasoning, reasoning, require_continuation_support


class _BadRequest(ValueError):
    pass


class _Disconnected(Exception):
    pass


def _prepare(body, *, model, render_prompt, render_thinking, render_tools,
             picture_stager, picture_thinking, picture_tools, render_effort=False, picture_effort=False,
             generation=False, encode_text=None):
    if not isinstance(body, dict) or ('model' in body and body['model'] != model):
        raise _BadRequest('Invalid model or request')
    messages = body.get('messages')
    if (not isinstance(messages, list) or not messages or
            any(not isinstance(message, dict) or message.get('role') not in ('user', 'assistant', 'system')
                or not isinstance(message.get('content'), (str, list)) for message in messages)):
        raise _BadRequest('Invalid messages')
    control = body.get('thinking')
    if control is not None and (not isinstance(control, dict) or control.get('type') not in
                                ('enabled', 'adaptive', 'disabled') or set(control) - {'type', 'budget_tokens'}):
        raise _BadRequest('Unsupported thinking control')
    config = body.get('output_config')
    if config is not None and not isinstance(config, dict):
        raise _BadRequest('Invalid output_config')
    try:
        budget = budget_of(body, control)
        converted, tools, kwargs = anthropic_to_messages(dict(body), True)
        callable_tools, deferred = anthropic_tools(dict(body))
        explicit = (config or {}).get('effort')
        if explicit is None:
            explicit = body.get('reasoning_effort')
        # anthropic_to_messages also derives an effort from thinking.budget_tokens; use this lane's tiers instead.
        if explicit is None and budget is None:
            explicit = kwargs.get('reasoning_effort')
        thinking, effort = reasoning(explicit, budget, default=kwargs.get('enable_thinking', True))
        if isinstance(control, dict) and control.get('type') == 'disabled':
            thinking, effort = False, None
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        raise _BadRequest('Invalid messages, tools or reasoning controls') from None
    force = None
    if generation:
        tools, callable_tools, force = select_tools(body.get('tool_choice'), tools, callable_tools)
        if tools is None and callable_tools is None:
            deferred = False
        # The shared-KV wire cannot inject after thinking; a forced opening must begin this turn instead.
        if force:
            thinking, effort = False, None
    pictures = any(_has_image(message.get('content')) for message in converted)
    if pictures and picture_stager is None:
        raise _BadRequest('Images are not enabled on this serving route')
    render = picture_stager if pictures else render_prompt
    supports_thinking = picture_thinking if pictures else render_thinking
    supports_tools = picture_tools if pictures else render_tools
    supports_effort = picture_effort if pictures else render_effort
    if tools and not supports_tools:
        raise _BadRequest('Tool definitions are not supported by this renderer')
    render_kwargs = {}
    if thinking and supports_thinking:
        render_kwargs['enable_thinking'] = True
        if effort is not None and supports_effort:
            render_kwargs['reasoning_effort'] = effort
    if tools:
        render_kwargs['tools'] = tools
    try:
        images = None
        if pictures:
            staged_messages = []
            for message in converted:
                content = message.get('content')
                if isinstance(content, list):
                    content = [({'type': 'image_url', 'image_url': {'url': part['source']}}
                                if isinstance(part, dict) and part.get('type') == 'image'
                                and isinstance(part.get('source'), str) else part) for part in content]
                    message = {**message, 'content': content}
                staged_messages.append(message)
            prompt, images = render(staged_messages, **render_kwargs)
            if not isinstance(images, list) or not images:
                raise ValueError('prompt and pictures do not match')
        else:
            prompt = render(converted, **render_kwargs)
        if not isinstance(prompt, (list, tuple)) or not prompt:
            raise ValueError('invalid rendered prompt')
        prompt = append_force(prompt, force, encode_text)
    except (ValueError, TypeError, RecursionError):
        raise _BadRequest('Could not render prompt or read its image') from None
    return prompt, images, bool(thinking and supports_thinking), callable_tools, deferred, force


def handle_count_tokens(handler, body, **options):
    try:
        prompt, _, _, _, _, _ = _prepare(body, **options)
    except _BadRequest as exc:
        return handler._error(400, str(exc))
    return handler._json(200, {'input_tokens': len(prompt)})


def _iter_message_events(*, session, prompt, model, thinking, tools, deferred, decoder, token_bytes,
                         end_tokens, stops, cancel, progress, metrics, row, force=None, stream=False,
                         budget=None, maximum=0, encode_text=None):
    """Translate the lifecycle stream through the upstream Anthropic event generator."""
    from serve.server import anthropic_events

    class Service:
        def model_for(self, req):
            return model

        def run(self, ids, thinking, tools, max_new, req, cancel, **unused):
            parser = OutputParser(thinking=thinking, tools=tools, declared_only=True, recover=True,
                                  deferred=deferred, stream_tools=True) if thinking or tools else None
            matcher = StopMatcher(stops)
            budget_control = ThinkingBudget(budget, thinking, parser, encode_text, session)
            first_done = None
            wrapped = False
            written = reasoning_tokens = 0
            finish = 'length'
            start = session.started_at if session.started_at is not None else time.perf_counter()
            first = None
            lead = '' if thinking else None

            def parse(text, final=False):
                nonlocal lead
                if lead is not None:
                    lead += text
                    if not final and '<think>'.startswith(lead) and len(lead) < len('<think>'):
                        return []
                    text = lead[len('<think>'):] if lead.startswith('<think>') else lead
                    lead = None
                events = parser.feed(text) if parser is not None and text else ([Event('content', text)] if text else [])
                if final and parser is not None:
                    events.extend(parser.finish())
                for event in events:
                    progress.event(event.kind, getattr(event.call, 'name', None))
                return events

            with session:
                if force:
                    for parsed in parser.feed(force):
                        progress.event(parsed.kind, getattr(parsed.call, 'name', None))
                        yield 'event', parsed
                event = session.event()
                arrival = time.perf_counter()
                while event.kind not in ('done', 'cancelled'):
                    if cancel.is_set():
                        raise TimeoutError('request cancelled')
                    action = 'next'
                    if event.kind == 'token':
                        written += 1
                        # A client can disconnect while a parsed event is being written, before tick().
                        if stream:
                            row['generated'] = written
                        if first is None:
                            first = arrival
                            progress.first()
                        if event.token in end_tokens:
                            action, finish = 'finish', 'stop'
                        else:
                            if parser is not None:
                                reasoning_tokens += in_reasoning(parser)
                            budget_control.count(parser)
                            text = matcher.push(decoder.decode(token_bytes(event.token), final=False))
                            for parsed in parse(text):
                                yield 'event', parsed
                            if parser is not None:
                                progress.state(parser.state)
                            if matcher.hit is not None:
                                action, finish = 'finish', 'stop'
                            else:
                                wrap = budget_control.wrap(parser, decoder, written, maximum,
                                                           held=bool(lead or matcher.held))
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
                                            text = matcher.push(decoder.decode(token_bytes(token), final=False))
                                            for parsed in parse(text):
                                                yield 'event', parsed
                                            if matcher.hit is not None:
                                                break
                                        if matcher.hit is not None:
                                            action, finish = 'finish', 'stop'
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
                    progress.tick(written)
                    event = session.respond(action)
                    arrival = time.perf_counter()
                if event.kind == 'cancelled' or cancel.is_set():
                    raise TimeoutError('request cancelled')
                tail = '' if matcher.hit is not None else matcher.push(decoder.decode(b'', final=True)) + matcher.flush()
                for parsed in parse(tail, final=True):
                    yield 'event', parsed
            prompt_ms = None if first is None else (first - start) * 1000
            decode_ms = None if first is None else (arrival - first) * 1000
            report = first_done or event
            generated = written if wrapped else event.generated
            progress.done(generated, finish, False)
            metrics.finish(row, finish=finish, prompt_tokens=report.prompt, reused=report.reused,
                           generated=generated, reasoning_tokens=reasoning_tokens,
                           prompt_ms=prompt_ms, decode_ms=decode_ms,
                           first_engine_token_s=None if first is None else first - start,
                           unread=getattr(parser, 'unread', 0) or 0,
                           args_repaired=len(getattr(parser, 'notes', None) or ()))
            yield 'done', {'finish': finish, 'stop_sequence': matcher.hit, 'prompt_tokens': report.prompt,
                           'reused': report.reused, 'completion_tokens': generated}

    yield from anthropic_events(Service(), {}, prompt, thinking, tools, 0, cancel, deferred=deferred)


def handle_messages(handler, body, *, lifecycle, ready, cancel, model, render_prompt, render_thinking, render_tools,
                    picture_stager, picture_thinking, picture_tools, sampling_enabled, decoder_factory,
                    render_effort=False, picture_effort=False,
                    token_bytes, end_tokens, metrics, progress_every_s, progress_out, request_timeout, encode_text=None):
    from .orin_shared_http import _Progress, _fit_output, _unsupported_chat_fields, serial_sampling

    if not ready():
        return handler._error(503, 'Engine unavailable', 'server_error')
    if not isinstance(body, dict):
        return handler._error(400, 'Invalid request')
    if 'stream' in body and type(body['stream']) is not bool:
        return handler._error(400, 'Invalid stream')
    stream = body.get('stream', False)
    maximum = body.get('max_tokens')
    if type(maximum) is not int or maximum <= 0:
        return handler._error(400, 'Invalid output token limit')
    stops = body.get('stop_sequences', [])
    if not isinstance(stops, list) or any(not isinstance(s, str) or not s for s in stops):
        return handler._error(400, 'Invalid stop_sequences')
    supported = {'model', 'messages', 'system', 'tools', 'thinking', 'max_tokens', 'stream', 'stop_sequences',
                 'temperature', 'top_p', 'top_k', 'tool_choice', 'output_config', 'reasoning_effort'} | set(BUDGET_FIELDS)
    if set(body) - supported:
        return handler._error(400, 'Unsupported request field')
    controls = {k: body[k] for k in ('temperature', 'top_p', 'top_k') if k in body}
    if _unsupported_chat_fields(controls):
        return handler._error(400, 'Invalid sampling parameters')
    if not sampling_enabled and (controls.get('temperature', 0) not in (None, 0) or
                                 controls.get('top_p', 1) not in (None, 1) or
                                 controls.get('top_k', 0) not in (None, 0)):
        return handler._error(400, 'Sampling is not enabled')
    wanted, bad = serial_sampling(controls, lane_open=sampling_enabled)
    if bad:
        return handler._error(400, 'Invalid sampling parameters')
    try:
        prompt, images, enabled, tools, deferred, force = _prepare(
            body, model=model, render_prompt=render_prompt, render_thinking=render_thinking,
            render_tools=render_tools, picture_stager=picture_stager, picture_thinking=picture_thinking,
            picture_tools=picture_tools, render_effort=render_effort, picture_effort=picture_effort,
            generation=True, encode_text=encode_text)
    except _BadRequest as exc:
        return handler._error(400, str(exc))
    try:
        require_continuation_support(lifecycle, enabled, budget_of(body, body.get('thinking')), encode_text)
    except ValueError as exc:
        return handler._error(400, str(exc))
    maximum = _fit_output(len(prompt), maximum)
    if maximum is None:
        return handler._error(413, 'Request exceeds available context capacity')
    row = metrics.begin(prompt_tokens=len(prompt), max_new=maximum)
    progress = _Progress(len(prompt), maximum, every=progress_every_s, out=progress_out, row=row, metrics=metrics)
    try:
        session = lifecycle.run(None, prompt, maximum, timeout=request_timeout, cancel=cancel,
                                images=images, sampling=wanted)
    except Refused as exc:
        metrics.abandon(row)
        if exc.reason == 'capacity':
            return handler._error(413, 'Request exceeds available context capacity')
        if exc.reason == 'prefix':
            return handler._error(409, 'Prompt does not extend the committed lease history')
        return handler._error(400, 'Request refused by engine')
    except TimeoutError:
        metrics.abandon(row)
        return handler._error(503, 'Engine unavailable', 'server_error')
    except (RuntimeError, ValueError):
        metrics.abandon(row)
        return handler._error(503, 'Engine unavailable', 'server_error')
    try:
        with session:
            row['slot'] = lifecycle.slot_of(session.lease) if hasattr(lifecycle, 'slot_of') else None
            if getattr(session, 'submitted_cells', None):
                metrics.note_prompt_total(row, session.submitted_cells)
            decoder = (decoder_factory or (lambda: codecs.getincrementaldecoder('utf-8')('replace')))()
            events = _iter_message_events(session=session, prompt=prompt, model=model, thinking=enabled, tools=tools,
                                          deferred=deferred, decoder=decoder, token_bytes=token_bytes,
                                          end_tokens=end_tokens, stops=stops, cancel=cancel, progress=progress,
                                          metrics=metrics, row=row, force=force, stream=stream,
                                          budget=budget_of(body, body.get('thinking')), maximum=maximum,
                                          encode_text=encode_text)
            if stream:
                if cancel.is_set():
                    raise _Disconnected()
                try:
                    handler._start(200, 'text/event-stream', [('Cache-Control', 'no-cache')])
                except OSError:
                    cancel.set()
                    raise _Disconnected() from None
                try:
                    for item in events:
                        if cancel.is_set():
                            raise _Disconnected()
                        if item is None:
                            frame = b': keep-alive\n\n'
                        else:
                            name, payload = item
                            frame = (f'event: {name}\ndata: '.encode() +
                                     json.dumps(payload, ensure_ascii=False).encode() + b'\n\n')
                        try:
                            handler.wfile.write(frame)
                            handler.wfile.flush()
                        except OSError:
                            cancel.set()
                            raise _Disconnected() from None
                finally:
                    events.close()
                return
            result = anthropic_collect(events)
        return handler._json(200, result)
    except Exception as exc:
        disconnected = isinstance(exc, (_Disconnected, BrokenPipeError, ConnectionResetError)) or cancel.is_set()
        if stream and disconnected:
            cancel.set()
            progress.done(row['generated'], 'cancel', True)
            metrics.finish(row, finish='cancel', generated=row['generated'])
            return
        progress.done(row['generated'], 'error', True)
        metrics.finish(row, finish='error', generated=row['generated'])
        if stream and handler._started:
            error = {'type': 'error', 'error': {'type': 'api_error', 'message': 'Generation failed'}}
            try:
                handler.wfile.write(b'event: error\ndata: ' + json.dumps(error).encode() + b'\n\n')
                handler.wfile.flush()
            except OSError:
                cancel.set()
            return
        if isinstance(exc, TimeoutError):
            return handler._error(504, 'Engine request timed out', 'server_error')
        return handler._error(503, 'Generation failed', 'server_error')
