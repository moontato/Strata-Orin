"""Cross-route tool choices on the shared lane (loopback wire, no model).

A forced tool call skips thinking on Orin: unlike upstream, this wire cannot inject a tool opening after thinking.
"""
import json
import threading
from http.server import ThreadingHTTPServer

import pytest

from server_parts.orin_shared_http import create_handler
from server_parts.orin_shared_lifecycle import Lifecycle
from serve.test_orin_shared_http import FakeWire, request, _serve


SCHEMA = {'type': 'object', 'properties': {'city': {'type': 'string'}}}
CHAT_TOOL = {'type': 'function', 'function': {'name': 'weather', 'parameters': SCHEMA}}
MESSAGE_TOOL = {'name': 'weather', 'input_schema': SCHEMA}
RESPONSE_TOOL = {'type': 'function', 'name': 'weather', 'parameters': SCHEMA}
PATHS = {'chat': '/v1/chat/completions', 'messages': '/v1/messages', 'responses': '/v1/responses'}


@pytest.fixture(scope='module')
def serving():
    wire = FakeWire()
    lifecycle = Lifecycle(wire, io_timeout=.5)
    openings, logs = [], []
    def render(messages, *, enable_thinking=False, tools=None):
        wire.render_modes.append(enable_thinking)
        wire.rendered_tools.append(tools)
        return [1, 2]
    def encode(text):
        openings.append(text)
        return [101, 102]
    handler = create_handler(lifecycle, model='test-model', render_prompt=render,
                             token_bytes=lambda t: wire.token_data[t], eos_ids={12}, api_key='secret',
                             request_timeout=2, encode_text=encode, progress_every_s=0, progress_out=logs.append)
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, wire, openings, logs
    server.shutdown(); server.server_close(); lifecycle.close(); thread.join()


def body_for(route, choice, stream=False, thinking=False):
    if route == 'chat':
        return {'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 8, 'tools': [CHAT_TOOL],
                'tool_choice': choice, 'stream': stream, 'reasoning_effort': 'high' if thinking else 'none'}
    if route == 'messages':
        return {'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 8, 'tools': [MESSAGE_TOOL],
                'tool_choice': choice, 'stream': stream, 'thinking': {'type': 'enabled' if thinking else 'disabled'}}
    return {'input': 'hi', 'max_output_tokens': 8, 'tools': [RESPONSE_TOOL], 'tool_choice': choice,
            'stream': stream, 'reasoning': {'effort': 'high' if thinking else 'none'}}


def frames(raw):
    payloads = []
    for frame in raw.decode().split('\n\n'):
        for line in frame.splitlines():
            if line.startswith('data: ') and line[6:] != '[DONE]':
                payloads.append(json.loads(line[6:]))
    return payloads


def assert_call(route, raw, stream):
    if not stream:
        result = json.loads(raw)
        if route == 'chat':
            call = result['choices'][0]['message']['tool_calls'][0]
            assert call['function']['name'] == 'weather'
            assert json.loads(call['function']['arguments']) == {'city': 'Paris'}
        elif route == 'messages':
            call = next(c for c in result['content'] if c['type'] == 'tool_use')
            assert call['name'] == 'weather' and call['input'] == {'city': 'Paris'}
        else:
            call = next(c for c in result['output'] if c['type'] == 'function_call')
            assert call['name'] == 'weather' and json.loads(call['arguments']) == {'city': 'Paris'}
        return
    events = frames(raw)
    if route == 'chat':
        pieces = [c for event in events for choice in event.get('choices', [])
                  for c in choice.get('delta', {}).get('tool_calls', [])]
        assert sum('id' in p for p in pieces) == 1
        assert next(p['function']['name'] for p in pieces if 'name' in p['function']) == 'weather'
        args = [p['function'].get('arguments', '') for p in pieces]
    elif route == 'messages':
        starts = [e['content_block'] for e in events if e['type'] == 'content_block_start'
                  and e['content_block']['type'] == 'tool_use']
        assert len(starts) == 1 and starts[0]['name'] == 'weather'
        args = [e['delta']['partial_json'] for e in events if e['type'] == 'content_block_delta'
                and e['delta']['type'] == 'input_json_delta']
    else:
        starts = [e['item'] for e in events if e['type'] == 'response.output_item.added'
                  and e['item']['type'] == 'function_call']
        assert len(starts) == 1 and starts[0]['name'] == 'weather'
        args = [e['delta'] for e in events if e['type'] == 'response.function_call_arguments.delta']
    assert json.loads(''.join(args)) == {'city': 'Paris'}
    assert len([a for a in args if a]) >= 2  # actual incremental argument streaming, not only a final replay


@pytest.mark.parametrize('route', PATHS)
@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('named', [False, True])
def test_forced_choice_skips_requested_thinking_and_primes_parser(serving, route, stream, named):
    """Forced calls skip requested thinking because shared-KV cannot inject after a thinking pass."""
    server, wire, openings, logs = serving
    if named:
        choice = {'type': 'tool', 'name': 'weather'} if route == 'messages' else {
            'type': 'function', 'name': 'weather'}
    else:
        choice = {'type': 'any'} if route == 'messages' else 'required'
    wire.tokens = [11, 13, 12]
    wire.token_data.update({11: b'<parameter=city>\nPa', 13: b'ris\n</parameter>\n</function>\n</tool_call>'})
    openings.clear(); logs.clear()
    status, _, raw = request(server, 'POST', PATHS[route], body_for(route, choice, stream, thinking=True))
    assert status == 200, raw
    assert wire.render_modes[-1] is False
    assert wire.seen[-1] == (1, 2, 101, 102)
    assert openings == ['<tool_call>\n<function=weather>\n']
    assert_call(route, raw, stream)
    assert any('writing a tool call: weather' in line for line in logs)


@pytest.mark.parametrize('route', PATHS)
@pytest.mark.parametrize('stream', [False, True])
def test_auto_streams_or_collects_full_calls(serving, route, stream):
    server, wire, openings, _ = serving
    wire.tokens = [11, 13, 12]
    wire.token_data.update({11: b'<tool_call>\n<function=weather>\n<parameter=city>\nPa',
                            13: b'ris\n</parameter>\n</function>\n</tool_call>'})
    openings.clear()
    choice = {'type': 'auto'} if route == 'messages' else 'auto'
    status, _, raw = request(server, 'POST', PATHS[route], body_for(route, choice, stream))
    assert status == 200, raw
    assert not openings and wire.seen[-1] == (1, 2) and wire.rendered_tools[-1]
    assert_call(route, raw, stream)


@pytest.mark.parametrize('route', PATHS)
@pytest.mark.parametrize('choice', ['none', {'type': 'none'}])
def test_none_hides_tools_and_does_not_parse_calls(serving, route, choice):
    server, wire, openings, _ = serving
    wire.tokens = [11, 12]
    wire.token_data[11] = b'<tool_call>\n<function=weather>\n</function>\n</tool_call>'
    openings.clear()
    status, _, raw = request(server, 'POST', PATHS[route], body_for(route, choice))
    assert status == 200, raw
    assert not openings and not wire.rendered_tools[-1]
    result = json.loads(raw)
    if route == 'chat':
        assert not result['choices'][0]['message'].get('tool_calls')
        assert '<tool_call>' in result['choices'][0]['message']['content']
    elif route == 'messages':
        assert all(item['type'] != 'tool_use' for item in result['content'])
        assert '<tool_call>' in result['content'][0]['text']
    else:
        assert all(item['type'] != 'function_call' for item in result['output'])
        assert '<tool_call>' in result['output'][0]['content'][0]['text']


@pytest.mark.parametrize('route', PATHS)
def test_none_does_not_parse_tools_even_when_thinking_is_enabled(serving, route):
    server, wire, openings, _ = serving
    wire.tokens = [11, 12]
    wire.token_data[11] = b'private</think><tool_call>\n<function=weather>\n</function>\n</tool_call>'
    openings.clear()
    status, _, raw = request(server, 'POST', PATHS[route], body_for(route, 'none', thinking=True))
    assert status == 200, raw
    assert wire.render_modes[-1] is True and not wire.rendered_tools[-1] and not openings
    result = json.loads(raw)
    if route == 'chat':
        message = result['choices'][0]['message']
        assert not message.get('tool_calls') and '<tool_call>' in message['content']
    elif route == 'messages':
        assert all(item['type'] != 'tool_use' for item in result['content'])
        assert '<tool_call>' in next(item['text'] for item in result['content'] if item['type'] == 'text')
    else:
        assert all(item['type'] != 'function_call' for item in result['output'])
        assert '<tool_call>' in next(item for item in result['output'] if item['type'] == 'message')['content'][0]['text']


@pytest.mark.parametrize('route', PATHS)
def test_required_with_multiple_tools_uses_generic_opening(serving, route):
    server, wire, openings, _ = serving
    choice = {'type': 'any'} if route == 'messages' else 'required'
    body = body_for(route, choice)
    if route == 'chat':
        body['tools'].append({'type': 'function', 'function': {'name': 'other', 'parameters': SCHEMA}})
    elif route == 'messages':
        body['tools'].append({'name': 'other', 'input_schema': SCHEMA})
    else:
        body['tools'].append({'type': 'function', 'name': 'other', 'parameters': SCHEMA})
    wire.tokens = [11, 13, 12]
    wire.token_data.update({11: b'<function=weather>\n<parameter=city>\nPa',
                            13: b'ris\n</parameter>\n</function>\n</tool_call>'})
    openings.clear()
    status, _, raw = request(server, 'POST', PATHS[route], body)
    assert status == 200, raw
    assert openings == ['<tool_call>\n']
    assert_call(route, raw, False)


@pytest.mark.parametrize('route', ['chat', 'responses'])
def test_openai_nested_named_tool(serving, route):
    server, wire, openings, _ = serving
    choice = {'type': 'function', 'function': {'name': 'weather'}}
    wire.tokens = [11, 13, 12]
    wire.token_data.update({11: b'<parameter=city>\nPa', 13: b'ris\n</parameter>\n</function>\n</tool_call>'})
    openings.clear()
    status, _, raw = request(server, 'POST', PATHS[route], body_for(route, choice))
    assert status == 200, raw
    assert openings == ['<tool_call>\n<function=weather>\n']
    assert_call(route, raw, False)


@pytest.mark.parametrize('route', PATHS)
def test_unknown_named_tool_falls_back_to_auto(serving, route):
    server, wire, openings, _ = serving
    choice = {'type': 'tool', 'name': 'missing'} if route == 'messages' else {
        'type': 'function', 'name': 'missing'}
    wire.tokens = [11, 13, 12]
    wire.token_data.update({11: b'<tool_call>\n<function=weather>\n<parameter=city>\nPa',
                            13: b'ris\n</parameter>\n</function>\n</tool_call>'})
    openings.clear()
    status, _, raw = request(server, 'POST', PATHS[route], body_for(route, choice))
    assert status == 200, raw
    assert not openings and wire.seen[-1] == (1, 2)
    assert_call(route, raw, False)


@pytest.mark.parametrize('route', PATHS)
def test_missing_encoder_rejects_forcing_without_starting_engine(route):
    server, wire, lifecycle, thread = _serve(False)
    try:
        choice = {'type': 'any'} if route == 'messages' else 'required'
        status, _, _ = request(server, 'POST', PATHS[route], body_for(route, choice))
        assert status == 400 and not wire.seen
        status, _, _ = request(server, 'POST', PATHS[route], body_for(route, 'auto'))
        assert status == 200
    finally:
        server.shutdown(); server.server_close(); lifecycle.close(); thread.join()
