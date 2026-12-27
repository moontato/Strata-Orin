"""Stateless Responses API for Orin shared serving."""
import codecs
import json
import time

from serve import responses
from serve.frontend import Event, OutputParser, _has_image, tool_choice_of
from serve.structured import StructuredOutputError, prepare_format, validated_json
from .orin_shared_wire import Refused
from .orin_shared_tools import append_force, select_tools
from .orin_shared_reasoning import ThinkingBudget, budget_of, in_reasoning, reasoning, require_continuation_support


class _Disconnected(Exception):
    pass


STATELESS_MESSAGE = ('this server keeps no responses (stateless); send the whole conversation '
                     'to POST /v1/responses')


def stateless_not_found(handler):
    return handler._json(404, responses.error_body(STATELESS_MESSAGE, code='not_found'))


def _iter_response_events(*, asm, session, thinking, tools, decoder, token_bytes, end_tokens,
                          cancel, progress, metrics, row, validator=None, force=None, stream=False,
                          budget=None, maximum=0, encode_text=None):
    """Turn lifecycle tokens into Assembler events; no HTTP framing is done here."""
    yield from asm.start()
    parser = (OutputParser(thinking=thinking, tools=tools, declared_only=True, recover=True, stream_tools=True)
              if thinking or tools else None)
    lead = '' if thinking else None
    budget_control = ThinkingBudget(budget, thinking, parser, encode_text, session)
    first_done = None
    wrapped = False
    written = reasoning_tokens = 0
    finish = 'length'
    first = None
    start = session.started_at if session.started_at is not None else time.perf_counter()

    def parse(text, final=False):
        nonlocal lead
        if lead is not None:
            lead += text
            if not final and '<think>'.startswith(lead) and len(lead) < len('<think>'):
                return []
            text = lead[len('<think>'):] if lead.startswith('<think>') else lead
            lead = None
        parsed = parser.feed(text) if parser is not None and text else ([Event('content', text)] if text else [])
        if final and parser is not None:
            parsed.extend(parser.finish())
        result = []
        for item in parsed:
            progress.event(item.kind, getattr(item.call, 'name', None))
            result.extend(asm.feed(item))
        return result

    with session:
        if force:
            yield from parse(force)
        event = session.event()
        arrival = time.perf_counter()
        while event.kind not in ('done', 'cancelled'):
            if cancel.is_set():
                raise TimeoutError('request cancelled')
            action = 'next'
            if event.kind == 'token':
                written += 1
                # A write may fail while an event is yielded, before progress.tick().
                if stream:
                    row['generated'] = written
                if first is None:
                    first = arrival
                    progress.first()
                if event.token in end_tokens:
                    finish, action = 'stop', 'finish'
                else:
                    if parser is not None:
                        reasoning_tokens += in_reasoning(parser)
                    budget_control.count(parser)
                    yield from parse(decoder.decode(token_bytes(event.token), final=False))
                    if parser is not None:
                        progress.state(parser.state)
                    wrap = budget_control.wrap(parser, decoder, written, maximum, held=bool(lead))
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
                                yield from parse(decoder.decode(token_bytes(token), final=False))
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
        yield from parse(decoder.decode(b'', final=True), final=True)
    prompt_ms = None if first is None else (first - start) * 1000
    decode_ms = None if first is None else (arrival - first) * 1000
    report = first_done or event
    generated = written if wrapped else event.generated
    final_events = asm.finish({'finish': finish, 'prompt_tokens': report.prompt, 'reused': report.reused,
                               'completion_tokens': generated, 'reasoning_tokens': reasoning_tokens},
                              lambda text, reason: validated_json(text, validator, reason))
    progress.done(generated, finish, False)
    metrics.finish(row, finish=finish, prompt_tokens=report.prompt, reused=report.reused,
                   generated=generated, reasoning_tokens=reasoning_tokens,
                   prompt_ms=prompt_ms, decode_ms=decode_ms,
                   first_engine_token_s=None if first is None else first - start,
                   unread=getattr(parser, 'unread', 0) or 0,
                   args_repaired=len(getattr(parser, 'notes', None) or ()))
    yield from final_events


def handle_responses(handler, body, *, lifecycle, ready, cancel, model, render_prompt, render_thinking, render_tools,
                     picture_stager, picture_thinking, picture_tools, sampling_enabled, decoder_factory,
                     render_effort=False, picture_effort=False,
                     token_bytes, end_tokens, metrics, progress_every_s, progress_out, request_timeout, encode_text=None):
    from .orin_shared_http import _MAX_OUTPUT, _Progress, _fit_output, _unsupported_chat_fields, serial_sampling

    def error(status, message, kind='invalid_request_error', param=None, code=None):
        return handler._json(status, responses.error_body(message, kind, param, code))

    try:
        if not isinstance(body, dict):
            raise responses.ResponsesError('send a JSON object')
        responses.check_request(body)
        if 'model' in body and body['model'] != model:
            raise responses.ResponsesError('model not found', 'model', 'model_not_found')
        if 'stream' in body and type(body['stream']) is not bool:
            raise responses.ResponsesError('stream must be a boolean', 'stream')
        messages = responses.input_messages(body)
        if not messages:
            raise responses.ResponsesError('input must not be empty', 'input')
        tools, names, _skipped = responses.request_tools(body)
        choice = body.get('tool_choice')
        if tool_choice_of(choice)[0] == 'none':
            tools = None
        try:
            messages, validator = prepare_format(responses.text_format(body), messages, with_tools=bool(tools))
        except ValueError as exc:
            raise responses.ResponsesError(str(exc).replace('response_format', 'text.format'), 'text.format') from None
        shown = None if tool_choice_of(choice)[0] == 'none' else responses.prompt_tools(body, tools)
        kwargs = responses.template_kwargs(body, {})
        # Read the client word as well: frontend's generic mapping differs from Qwen4's high/medium mapping.
        thinking, effort = reasoning((body.get('reasoning') or {}).get('effort'), budget_of(body),
                                     default=kwargs.get('enable_thinking') is True)
        found, found_names = responses.client_found_tools(body)
        callable_tools = tools
        if tools is not None and found:
            callable_tools = tools + [tool for tool in found if tool['name'] not in names]
            names = {**found_names, **names}
        _, _, force = select_tools(choice, tools)
        controls = {key: body[key] for key in ('temperature', 'top_p') if key in body}
        if _unsupported_chat_fields(controls):
            raise responses.ResponsesError('invalid sampling parameters')
        if not sampling_enabled and (controls.get('temperature', 0) not in (None, 0) or
                                     controls.get('top_p', 1) not in (None, 1)):
            raise responses.ResponsesError('sampling is not enabled')
        wanted, bad = serial_sampling(controls, lane_open=sampling_enabled)
        if bad:
            raise responses.ResponsesError('invalid sampling parameters')
    except responses.ResponsesError as exc:
        return handler._json(exc.status, exc.body())
    except (TypeError, ValueError, KeyError, AttributeError, RecursionError):
        return error(400, 'Invalid Responses request')
    if not ready():
        return error(503, 'Engine unavailable', 'server_error', code='server_error')
    stream = body.get('stream', False)

    pictures = any(_has_image(message.get('content')) for message in messages)
    if pictures and picture_stager is None:
        return error(400, 'Images are not enabled on this serving route', param='input')
    supports_thinking = picture_thinking if pictures else render_thinking
    supports_tools = picture_tools if pictures else render_tools
    supports_effort = picture_effort if pictures else render_effort
    # Forced calls skip thinking: the shared-KV wire cannot inject an opening partway through decoding.
    if force:
        thinking, effort = False, None
    if thinking and not supports_thinking:
        return error(400, 'Thinking is not supported by this renderer', param='reasoning')
    if shown and not supports_tools:
        return error(400, 'Tool definitions are not supported by this renderer', param='tools')
    render_kwargs = {}
    if thinking:
        render_kwargs['enable_thinking'] = True
        if effort is not None and supports_effort:
            render_kwargs['reasoning_effort'] = effort
    if shown:
        render_kwargs['tools'] = shown
    images = None
    try:
        if pictures:
            # input_messages has flattened image sources; the picture stager accepts image_url parts.
            staged = []
            for message in messages:
                content = message.get('content')
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get('type') == 'image':
                            source = part.get('source')
                            if not isinstance(source, str) or not source.startswith(('data:', 'http://', 'https://')):
                                raise ValueError('local image paths are not supported')
                    content = [({'type': 'image_url', 'image_url': {'url': part['source']}}
                                if isinstance(part, dict) and part.get('type') == 'image'
                                and isinstance(part.get('source'), str) else part) for part in content]
                    message = {**message, 'content': content}
                staged.append(message)
            prompt, images = picture_stager(staged, **render_kwargs)
            if not isinstance(images, list) or not images:
                raise ValueError('prompt and pictures do not match')
        else:
            prompt = render_prompt(messages, **render_kwargs)
        if not isinstance(prompt, (list, tuple)) or not prompt:
            raise ValueError('invalid prompt')
        prompt = append_force(prompt, force, encode_text)
    except (ValueError, TypeError, RecursionError):
        return error(400, 'Could not render prompt or read its image', param='input')
    try:
        require_continuation_support(lifecycle, thinking, budget_of(body), encode_text)
    except ValueError as exc:
        return error(400, str(exc), param='reasoning_budget_tokens')
    requested = body.get('max_output_tokens')
    maximum = _MAX_OUTPUT if requested is None or requested <= 0 else int(requested)
    maximum = _fit_output(len(prompt), maximum)
    if maximum is None:
        return error(413, 'Request exceeds available context capacity', param='input', code='context_length_exceeded')
    include = body.get('include') if isinstance(body.get('include'), list) else []
    asm = responses.Assembler(body, model, len(prompt), names, 'reasoning.encrypted_content' in include,
                              json_mode=validator is not None)
    row = metrics.begin(prompt_tokens=len(prompt), max_new=maximum)
    progress = _Progress(len(prompt), maximum, every=progress_every_s, out=progress_out, row=row, metrics=metrics)
    try:
        session = lifecycle.run(None, prompt, maximum, timeout=request_timeout, cancel=cancel,
                                images=images, sampling=wanted)
    except Refused as exc:
        metrics.abandon(row)
        if exc.reason == 'capacity':
            return error(413, 'Request exceeds available context capacity', param='input', code='context_length_exceeded')
        return error(400, 'Request refused by engine')
    except TimeoutError:
        metrics.abandon(row)
        return error(504, 'Engine request timed out', 'server_error', code='server_error')
    except (RuntimeError, ValueError):
        metrics.abandon(row)
        return error(503, 'Engine unavailable', 'server_error', code='server_error')
    try:
        with session:
            row['slot'] = lifecycle.slot_of(session.lease) if hasattr(lifecycle, 'slot_of') else None
            if getattr(session, 'submitted_cells', None):
                metrics.note_prompt_total(row, session.submitted_cells)
            decoder = (decoder_factory or (lambda: codecs.getincrementaldecoder('utf-8')('replace')))()
            events = _iter_response_events(asm=asm, session=session, thinking=thinking, tools=callable_tools,
                                           decoder=decoder, token_bytes=token_bytes, end_tokens=end_tokens,
                                           cancel=cancel, progress=progress, metrics=metrics, row=row,
                                           validator=validator, force=force, stream=stream,
                                           budget=budget_of(body), maximum=maximum, encode_text=encode_text)
            if stream:
                if cancel.is_set():
                    raise _Disconnected()
                try:
                    handler._start(200, 'text/event-stream', [('Cache-Control', 'no-cache')])
                except OSError:
                    cancel.set()
                    raise _Disconnected() from None
                last = time.monotonic()
                try:
                    for event in events:
                        if cancel.is_set():
                            raise _Disconnected()
                        if event is None and time.monotonic() - last < 15:
                            frame = b': keep-alive\n\n'
                        else:
                            event = asm.in_progress() if event is None else event
                            frame = (f"event: {event['type']}\ndata: ".encode() +
                                     json.dumps(event, ensure_ascii=False).encode() + b'\n\n')
                            last = time.monotonic()
                        try:
                            handler.wfile.write(frame)
                            handler.wfile.flush()
                        except OSError:
                            cancel.set()
                            raise _Disconnected() from None
                finally:
                    events.close()
                return
            result = responses.collect(events)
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
            failed = asm.failed(str(exc) if isinstance(exc, StructuredOutputError) else 'Generation failed',
                                'structured_output_failed' if isinstance(exc, StructuredOutputError) else 'server_error')
            try:
                handler.wfile.write(b'event: response.failed\ndata: ' + json.dumps(failed).encode() + b'\n\n')
                handler.wfile.flush()
            except OSError:
                cancel.set()
            return
        if isinstance(exc, StructuredOutputError):
            return error(502, str(exc), 'server_error', code='structured_output_failed')
        if isinstance(exc, TimeoutError):
            return error(504, 'Engine request timed out', 'server_error', code='server_error')
        return error(503, 'Generation failed', 'server_error', code='server_error')
