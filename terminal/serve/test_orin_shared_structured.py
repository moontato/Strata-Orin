"""Structured-output parity on the Orin shared HTTP stand-in."""
import json

import pytest

from serve.test_orin_shared_http import _serve, request


@pytest.fixture
def server():
    listener, wire, lifecycle, thread = _serve(False)
    yield listener, wire
    listener.shutdown(); listener.server_close(); lifecycle.close(); thread.join()


def formats(kind):
    if kind == 'json_object':
        return {'type': kind}, {'type': kind}
    schema = {'type': 'object', 'properties': {'x': {'type': 'integer'}}, 'required': ['x']}
    return ({'type': 'json_schema', 'json_schema': {'name': 'answer', 'schema': schema}},
            {'type': 'json_schema', 'name': 'answer', 'schema': schema})


def ask(listener, route, stream, fmt, maximum=8, **extra):
    if route == 'chat':
        path = '/v1/chat/completions'
        body = {'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': maximum,
                'response_format': fmt, 'stream': stream, **extra}
    else:
        path = '/v1/responses'
        body = {'input': 'hi', 'max_output_tokens': maximum, 'text': {'format': fmt}, 'stream': stream, **extra}
    return request(listener, 'POST', path, body)


def events(raw):
    out = []
    for frame in raw.decode().split('\n\n'):
        if not frame or frame.startswith(':'):
            continue
        data = next(line[6:] for line in frame.splitlines() if line.startswith('data: '))
        if data != '[DONE]':
            out.append(json.loads(data))
    return out


@pytest.mark.parametrize('route', ['chat', 'responses'])
@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('kind', ['json_object', 'json_schema'])
def test_structured_valid_json_is_extracted_and_canonicalized(server, route, stream, kind):
    listener, wire = server
    wire.tokens = [11, 13, 12]
    wire.token_data.update({11: b'```json\n{"x":', 13: b' 1}\n``` extra'})
    chat_fmt, responses_fmt = formats(kind)
    status, headers, raw = ask(listener, route, stream, chat_fmt if route == 'chat' else responses_fmt)
    assert status == 200, raw
    assert 'OUTPUT FORMAT REQUIREMENT' in wire.rendered_messages[-1][0]['content']
    if not stream:
        result = json.loads(raw)
        content = (result['choices'][0]['message']['content'] if route == 'chat'
                   else result['output'][0]['content'][0]['text'])
    else:
        assert headers['Content-Type'] == 'text/event-stream'
        items = events(raw)
        if route == 'chat':
            content = ''.join(choice['delta'].get('content', '') for item in items
                              for choice in item.get('choices', []))
            assert raw.endswith(b'data: [DONE]\n\n')
        else:
            content = ''.join(item['delta'] for item in items if item['type'] == 'response.output_text.delta')
            assert items[-1]['type'] == 'response.completed'
        assert '```' not in raw.decode() and ' extra' not in raw.decode()
    assert content == '{"x":1}'


@pytest.mark.parametrize('route', ['chat', 'responses'])
@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('schema', [{'type': 'array'}, {'type': 'object', '$ref': 'https://example.com/schema'}])
def test_bad_schema_is_400_before_run(server, route, stream, schema):
    listener, wire = server
    chat_fmt = {'type': 'json_schema', 'json_schema': {'name': 'bad', 'schema': schema}}
    responses_fmt = {'type': 'json_schema', 'name': 'bad', 'schema': schema}
    status, headers, raw = ask(listener, route, stream, chat_fmt if route == 'chat' else responses_fmt)
    assert status == 400 and headers['Content-Type'] == 'application/json'
    error = json.loads(raw)['error']
    if route == 'responses':
        assert error['param'] == 'text.format' and 'text.format' in error['message']
    assert not wire.seen


@pytest.mark.parametrize('route', ['chat', 'responses'])
@pytest.mark.parametrize('stream', [False, True])
def test_invalid_model_json_fails_without_exposing_content(server, route, stream):
    listener, wire = server
    wire.token_data[11] = b'not valid JSON'
    status, headers, raw = ask(listener, route, stream, {'type': 'json_object'})
    if not stream:
        assert status == 502 and json.loads(raw)['error']['code'] == 'structured_output_failed'
    else:
        assert status == 200 and headers['Content-Type'] == 'text/event-stream'
        items = events(raw)
        if route == 'chat':
            assert items[-1]['error']['code'] == 'structured_output_failed'
            assert raw.endswith(b'data: [DONE]\n\n')
        else:
            assert items[-1]['type'] == 'response.failed'
            assert items[-1]['response']['error']['code'] == 'structured_output_failed'
        assert b'not valid JSON' not in raw


@pytest.mark.parametrize('route', ['chat', 'responses'])
@pytest.mark.parametrize('stream', [False, True])
def test_schema_violation_is_rejected_when_jsonschema_installed(server, route, stream):
    from serve.structured import jsonschema_modules
    if jsonschema_modules() is None:
        pytest.skip('upstream supports object-only validation without jsonschema')
    listener, wire = server
    wire.token_data[11] = b'{"x":"not an integer"}'
    chat_fmt, responses_fmt = formats('json_schema')
    status, _, raw = ask(listener, route, stream, chat_fmt if route == 'chat' else responses_fmt)
    if stream:
        assert status == 200
        items = events(raw)
        error = items[-1]['error'] if route == 'chat' else items[-1]['response']['error']
        assert error['code'] == 'structured_output_failed'
        if route == 'chat':
            assert not any(choice.get('delta', {}).get('content') for item in items for choice in item.get('choices', []))
        else:
            assert not any(item['type'] == 'response.output_text.delta' for item in items)
    else:
        assert status == 502 and json.loads(raw)['error']['code'] == 'structured_output_failed'


@pytest.mark.parametrize('route', ['chat', 'responses'])
@pytest.mark.parametrize('stream', [False, True])
def test_text_format_remains_unstructured(server, route, stream):
    listener, wire = server
    status, _, raw = ask(listener, route, stream, {'type': 'text'})
    assert status == 200, raw
    assert wire.rendered_messages[-1][0]['role'] == 'user'
    assert b'hello' in raw


@pytest.mark.parametrize('route', ['chat', 'responses'])
@pytest.mark.parametrize('stream', [False, True])
def test_structured_tool_turn_is_not_validated_as_final_answer(server, route, stream):
    listener, wire = server
    wire.tokens = [11, 13, 14, 12]
    wire.token_data.update({11: b'checking <tool_ca', 13: b'll>\n<function=weather>\n<parameter=city>\n',
                            14: b'Paris\n</parameter>\n</function>\n</tool_call>'})
    schema = {'type': 'object', 'properties': {'city': {'type': 'string'}}}
    tools = ([{'type': 'function', 'function': {'name': 'weather', 'parameters': schema}}] if route == 'chat'
             else [{'type': 'function', 'name': 'weather', 'parameters': schema}])
    status, _, raw = ask(listener, route, stream, {'type': 'json_object'}, tools=tools)
    assert status == 200, raw
    assert b'weather' in raw and b'structured_output_failed' not in raw
    assert 'This applies only to your final answer' in wire.rendered_messages[-1][0]['content']


def test_chat_length_fails_but_responses_reports_incomplete(server):
    listener, wire = server
    wire.token_data[11] = b'{"x":'
    status, _, raw = ask(listener, 'chat', False, {'type': 'json_object'}, maximum=1)
    assert status == 502 and json.loads(raw)['error']['code'] == 'structured_output_failed'
    status, _, raw = ask(listener, 'responses', False, {'type': 'json_object'}, maximum=1)
    assert status == 200
    result = json.loads(raw)
    assert result['status'] == 'incomplete' and result['output'][0]['content'][0]['text'] == '{"x":'
