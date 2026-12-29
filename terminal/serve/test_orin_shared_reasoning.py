"""Orin Qwen4 reasoning controls, using template and loopback stand-ins, not a model."""
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from serve.frontend import ChatTemplate, literal_tags
from serve.server_parts.orin_shared_bootstrap import make_renderers, picture_stager
from serve.server_parts.orin_shared_http import create_handler
from serve.server_parts.orin_shared_lifecycle import Lifecycle
from serve.test_orin_shared_http import FakeWire, request
from serve.test_orin_shared_picture_lane import FakeTokenizer, FakeVision


TEMPLATE = Path(__file__).resolve().parent.parent / 'tests/data/qwen4/chat_template.jinja'
PATHS = {'chat': '/v1/chat/completions', 'messages': '/v1/messages',
         'count': '/v1/messages/count_tokens', 'responses': '/v1/responses'}
ALIASES = ('reasoning_budget_tokens', 'thinking_budget', 'thinking_token_budget', 'thinking_budget_tokens')


class SpyTemplate:
    def __init__(self, wrapped):
        self.wrapped, self.source, self.calls = wrapped, wrapped.source, []

    def render(self, messages, **kwargs):
        self.calls.append(kwargs)
        return self.wrapped.render(messages, **kwargs)


@pytest.mark.parametrize(('requested', 'expected'), [
    ('off', 'off'), ('none', 'off'), ('minimal', 'off'), ('low', 'low'), ('medium', 'high'),
    ('high', 'high'), ('xhigh', 'xhigh'), ('max', 'xhigh'), ('maximum', 'xhigh')])
def test_qwen4_real_template_sanitizes_reasoning(requested, expected):
    template = SpyTemplate(ChatTemplate(TEMPLATE))
    tokenizer = FakeTokenizer()
    render_text, render_prompt = make_renderers(tokenizer, template, literal_tags([]))
    messages = [{'role': 'user', 'content': 'hi'}]
    text, _ = render_text(messages, enable_thinking=True, reasoning_effort=requested)
    assert f'Reasoning effort is set to {expected}.' in text
    kwargs = template.calls[-1]
    assert kwargs['enable_thinking'] is (expected != 'off')
    assert kwargs.get('reasoning_effort') == (None if expected == 'off' else expected)
    assert render_prompt(messages, enable_thinking=True, reasoning_effort=requested) == tokenizer.encode(text)


def test_non_qwen_template_does_not_receive_new_keyword():
    class Plain:
        source = 'not a Qwen4 template'
        def render(self, messages, *, enable_thinking, tools, add_generation_prompt):
            return 'enabled' if enable_thinking else 'disabled'
    text, _ = make_renderers(FakeTokenizer(), Plain(), literal_tags([]))
    assert text([{'role': 'user', 'content': 'hi'}], enable_thinking=True, reasoning_effort='xhigh')[0] == 'enabled'


def test_picture_stager_forwards_effort_to_qwen4_template(tmp_path):
    root, encoded = tmp_path / 'pictures', tmp_path / 'encoded'
    root.mkdir(); encoded.mkdir()
    template = SpyTemplate(ChatTemplate(TEMPLATE))
    tokenizer = FakeTokenizer()
    render_text, _ = make_renderers(tokenizer, template, literal_tags([]))
    stage = picture_stager(tokenizer, render_text, literal_tags([]), FakeVision(encoded, ((1, 1),)), root)
    messages = [{'role': 'user', 'content': [{'type': 'text', 'text': 'hi'},
                {'type': 'image_url', 'image_url': {'url': 'https://example.test/a.png'}}]}]
    ids, images = stage(messages, enable_thinking=True, reasoning_effort='medium')
    assert ids and len(images) == 1
    assert template.calls[-1]['enable_thinking'] is True
    assert template.calls[-1]['reasoning_effort'] == 'high'


@pytest.fixture(scope='module')
def serving():
    wire = FakeWire()
    wire.tokens = [11, 12]
    wire.token_data[11] = b'private</think>answer'
    wire.attach = lambda lease, images, timeout: None
    wire.picture_modes = []
    lifecycle = Lifecycle(wire, io_timeout=.5)
    rendered = []
    def render(messages, *, enable_thinking=False, tools=None, reasoning_effort=None):
        rendered.append((enable_thinking, reasoning_effort, tools))
        return [1, 2]
    def stage(messages, *, enable_thinking=False, tools=None, reasoning_effort=None):
        wire.picture_modes.append((enable_thinking, reasoning_effort, tools))
        return [1, 2], [('0123456789abcdef', 1, 1)]
    handler = create_handler(lifecycle, model='test-model', render_prompt=render, picture_stager=stage,
                             token_bytes=lambda t: wire.token_data[t], eos_ids={12}, api_key='secret',
                             request_timeout=2, encode_text=lambda text: [101], progress_out=lambda line: None)
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    yield server, wire, rendered
    server.shutdown(); server.server_close(); lifecycle.close(); thread.join()


def body(route):
    if route == 'chat':
        return {'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 4}
    if route in ('messages', 'count'):
        return {'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 4}
    return {'input': 'hi', 'max_output_tokens': 4}


def ask(serving, route, updates):
    server, wire, rendered = serving
    value = body(route)
    value.update(updates)
    return request(server, 'POST', PATHS[route], value)


@pytest.mark.parametrize('route', ['chat', 'messages', 'count', 'responses'])
@pytest.mark.parametrize(('value', 'expected'), [('off', (False, None)), ('none', (False, None)),
    ('minimal', (False, None)), ('low', (True, 'low')), ('medium', (True, 'high')),
    ('high', (True, 'high')), ('xhigh', (True, 'xhigh')), ('max', (True, 'xhigh')),
    ('maximum', (True, 'xhigh'))])
def test_explicit_effort_forwarded(serving, route, value, expected):
    updates = ({'reasoning_effort': value} if route == 'chat' else
               {'output_config': {'effort': value}} if route in ('messages', 'count') else
               {'reasoning': {'effort': value}})
    before = len(serving[1].seen)
    status, _, raw = ask(serving, route, updates)
    assert status == 200, raw
    assert serving[2][-1][:2] == expected
    if route == 'count':
        assert len(serving[1].seen) == before


@pytest.mark.parametrize('route', PATHS)
@pytest.mark.parametrize('alias', ALIASES)
@pytest.mark.parametrize(('budget', 'expected'), [(0, (False, None)), (2048, (True, 'low')),
    (2049, (True, 'high')), (16384, (True, 'high')), (16385, (True, 'xhigh'))])
def test_budget_aliases_steer_native_effort(serving, route, alias, budget, expected):
    status, _, raw = ask(serving, route, {alias: budget})
    assert status == 200, raw
    if budget == 0 and route in ('messages', 'count'):
        expected = (True, None)  # thinking enablement is independent of its budget
    assert serving[2][-1][:2] == expected


@pytest.mark.parametrize('route', ['messages', 'count'])
@pytest.mark.parametrize(('control', 'expected'), [
    ({'type': 'enabled', 'budget_tokens': 0}, (True, None)),
    ({'type': 'enabled', 'budget_tokens': 2048}, (True, 'low')),
    ({'type': 'enabled', 'budget_tokens': 2049}, (True, 'high')),
    ({'type': 'enabled', 'budget_tokens': 16385}, (True, 'xhigh')),
    ({'type': 'adaptive'}, (True, None)), ({'type': 'disabled'}, (False, None))])
def test_anthropic_thinking_controls(serving, route, control, expected):
    status, _, raw = ask(serving, route, {'thinking': control})
    assert status == 200, raw
    assert serving[2][-1][:2] == expected


@pytest.mark.parametrize('route', PATHS)
def test_picture_endpoint_forwards_effort(serving, route):
    image = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA=='}}
    if route == 'chat':
        extra = {'messages': [{'role': 'user', 'content': [image]}], 'reasoning_effort': 'medium'}
    elif route in ('messages', 'count'):
        anthro_image = {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': 'AA=='}}
        extra = {'messages': [{'role': 'user', 'content': [anthro_image]}],
                 'thinking': {'type': 'enabled', 'budget_tokens': 5000}}
    else:
        extra = {'input': [{'role': 'user', 'content': [{'type': 'input_image',
                                                          'image_url': 'data:image/png;base64,AA=='}]}],
                 'reasoning': {'effort': 'high'}}
    status, _, raw = ask(serving, route, extra)
    assert status == 200, raw
    assert serving[1].picture_modes[-1][:2] == (True, 'high')


@pytest.mark.parametrize('route', PATHS)
def test_explicit_effort_overrides_budget(serving, route):
    updates = {'reasoning_budget_tokens': 10}
    if route == 'chat':
        updates['reasoning_effort'] = 'high'
    elif route in ('messages', 'count'):
        updates.update(thinking={'type': 'enabled', 'budget_tokens': 2}, output_config={'effort': 'high'})
    else:
        updates['reasoning'] = {'effort': 'high'}
    status, _, raw = ask(serving, route, updates)
    assert status == 200, raw
    assert serving[2][-1][:2] == (True, 'high')


@pytest.mark.parametrize('route', PATHS)
@pytest.mark.parametrize('alias', ALIASES)
@pytest.mark.parametrize('invalid', [True, '10', 1.5])
def test_invalid_top_level_budgets_are_rejected(serving, route, alias, invalid):
    before = len(serving[1].seen), len(serving[2])
    status, _, _ = ask(serving, route, {alias: invalid})
    assert status == 400
    assert (len(serving[1].seen), len(serving[2])) == before


@pytest.mark.parametrize('route', ['messages', 'count'])
@pytest.mark.parametrize('invalid', [True, '10', 1.5])
def test_invalid_anthropic_budget_is_rejected(serving, route, invalid):
    before = len(serving[1].seen), len(serving[2])
    status, _, _ = ask(serving, route, {'thinking': {'type': 'enabled', 'budget_tokens': invalid}})
    assert status == 400
    assert (len(serving[1].seen), len(serving[2])) == before


@pytest.mark.parametrize('route', ['chat', 'messages', 'responses'])
def test_forced_tool_clears_effort_and_thinking(serving, route):
    server, wire, rendered = serving
    old_tokens, old_data = wire.tokens, dict(wire.token_data)
    wire.tokens = [11, 12]
    wire.token_data[11] = b'<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>'
    schema = {'type': 'object', 'properties': {'city': {'type': 'string'}}}
    if route == 'chat':
        extra = {'reasoning_effort': 'xhigh', 'tool_choice': 'required',
                 'tools': [{'type': 'function', 'function': {'name': 'weather', 'parameters': schema}}]}
    elif route == 'messages':
        extra = {'thinking': {'type': 'enabled', 'budget_tokens': 20000}, 'tool_choice': {'type': 'any'},
                 'tools': [{'name': 'weather', 'input_schema': schema}]}
    else:
        extra = {'reasoning': {'effort': 'xhigh'}, 'tool_choice': 'required',
                 'tools': [{'type': 'function', 'name': 'weather', 'parameters': schema}]}
    try:
        status, _, raw = ask(serving, route, extra)
        assert status == 200, raw
        assert rendered[-1][:2] == (False, None)
        assert wire.seen[-1] == (1, 2, 101)
    finally:
        wire.tokens, wire.token_data = old_tokens, old_data
