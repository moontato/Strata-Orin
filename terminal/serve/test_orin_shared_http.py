"""Loopback coverage for the opt-in Orin HTTP handler."""
import http.client
import json
import socket
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from server_parts.orin_shared_http import (_MAX_OUTPUT, _normalize_messages, _turn_digest,
                                   _unsupported_chat_fields, create_handler)
from server_parts.orin_shared_lifecycle import Lifecycle
from server_parts.orin_shared_wire import Event, MAX_OUTPUT_TOKENS, OWNER_CELLS, Refused


class FakeWire:
    def __init__(self):
        self.live = set()
        self.next = 0
        self.active = 0
        self.overlap = False
        self.lock = threading.Lock()
        self.max_active = 0
        self.seen = []
        self.tokens = [11, 12]
        self.token_data = {11: b'hello', 12: b'!'}
        self.render_modes = []
        self.rendered_tools = []
        self.rendered_messages = []
        self.history = {}
        self.max_new_asked = []      # what each run was actually given, after the route's fit
        self.capacity_refusal = False
        self.next_gate = None
        self.entered = threading.Event()
        self.cancelled = threading.Event()
        self.samplings = []
        self.draft_stats = (None, None)

    def new(self, timeout):
        self.next += 1
        self.live.add(self.next)
        return self.next

    def drop(self, lease, timeout):
        self.live.remove(lease)
        self.history.pop(lease, None)

    def run(self, lease, prompt, max_new, timeout, sampling=None):
        # What this run was given for its draw: None is the greedy call every request has always made.
        self.samplings.append(sampling)
        if lease not in self.live:
            raise Refused("stale")
        if self.capacity_refusal:
            raise Refused('capacity')
        old = self.history.get(lease, [])
        if prompt[:len(old)] != old:
            raise Refused('prefix')
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.overlap |= self.active > 1
        self.seen.append(tuple(prompt))
        self.max_new_asked.append(max_new)
        # `len(old)` is what S_DONE's reused field means on the board: the cells this owner had already committed.
        return FakeRun(self, lease, prompt, min(max_new, len(self.tokens)), reused=len(old))

    def quit(self, timeout):
        pass

    def close(self):
        pass


class FakeRun:
    def __init__(self, wire, lease, prompt, count, reused=0):
        self.wire, self.lease, self.prompt, self.count = wire, lease, list(prompt), count
        self.reused = reused
        # orin_shared_wire.Run stamps this the instant S_ACCEPT arrives; the route times its run from it.
        self.started = time.perf_counter()
        self.i = 0

    def done(self):
        self.wire.history[self.lease] = self.prompt + self.wire.tokens[:self.i]
        with self.wire.lock:
            self.wire.active -= 1
        offered, accepted = self.wire.draft_stats
        return Event('done', prompt=len(self.prompt), reused=self.reused, generated=self.i,
                     drafts_offered=offered, drafts_accepted=accepted)

    def event(self, timeout):
        return Event("poll")

    def respond(self, action, timeout):
        if action == "cancel":
            self.wire.drop(self.lease, timeout)
            with self.wire.lock:
                self.wire.active -= 1
            self.wire.cancelled.set()
            return Event('cancelled')
        if action == 'finish' or self.i >= self.count:
            return self.done()
        if self.wire.next_gate is not None and self.i == 1:
            self.wire.entered.set()
            assert self.wire.next_gate.wait(timeout=2)
        token = self.wire.tokens[self.i]
        self.i += 1
        return Event("token", token=token)


def _serve(sampling_lane, prompt_of=None, prefix_cache=False, encode_text=None):
    wire = FakeWire()
    lifecycle = Lifecycle(wire, io_timeout=.5, prefix_cache=prefix_cache)
    def render_prompt(messages, *, enable_thinking=False, tools=None):
        wire.rendered_tools.append(tools)
        wire.render_modes.append(enable_thinking)
        wire.rendered_messages.append(messages)
        if prompt_of is not None:
            return prompt_of(messages)
        return [1, 2, 11, 12, 3] if messages[-1]['content'] == 'continued' else [1, 2]
    handler = create_handler(lifecycle, model="test-model", render_prompt=render_prompt,
                             token_bytes=lambda t: wire.token_data[t], eos_ids={12},
                             api_key="secret", request_timeout=2, body_limit=2048, sampling=sampling_lane,
                             encode_text=encode_text)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, wire, lifecycle, thread


@pytest.fixture
def serving():
    # The route as the board measured it: --orin-shared-sampling absent.
    server, wire, lifecycle, thread = _serve(False)
    yield server, wire
    server.shutdown()
    server.server_close()
    lifecycle.close()
    thread.join()


@pytest.fixture
def serving_sampling():
    # The same route on an engine started with --orin-shared-sampling.
    server, wire, lifecycle, thread = _serve(True)
    yield server, wire
    server.shutdown()
    server.server_close()
    lifecycle.close()
    thread.join()


def request(server, method, path, value=None, auth=True, headers=None):
    conn = http.client.HTTPConnection(*server.server_address, timeout=4)
    body = json.dumps(value).encode() if value is not None else None
    headers = dict(headers) if headers else {"Content-Type": "application/json"}
    if 'Content-Type' not in headers:
        headers.setdefault("Content-Type", "application/json")
    if body is not None:
        headers["Content-Length"] = str(len(body))
    if auth:
        headers["Authorization"] = "Bearer secret"
    conn.request(method, path, body, headers)
    response = conn.getresponse()
    raw = response.read()
    status, headers = response.status, response.headers
    conn.close()
    return status, headers, raw


def payload(**extra):
    return {"messages": [{"role": "user", "content": "hi"}], **extra}


@pytest.mark.parametrize('pictures_enabled', [False, True])
def test_malformed_messages_return_http_400(pictures_enabled):
    wire = FakeWire()
    lifecycle = Lifecycle(wire, io_timeout=.5)
    staged = []
    def stage(messages):
        staged.append(messages)
        raise AssertionError('malformed messages must not reach the picture stager')
    handler = create_handler(lifecycle, model='test-model', render_prompt=lambda m: [1, 2],
                             token_bytes=lambda t: b'hello', api_key='secret', request_timeout=2,
                             picture_stager=stage if pictures_enabled else None)
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        malformed = ({}, {'messages': None}, {'messages': 7}, {'messages': []},
                     {'messages': [None]}, {'messages': [{'role': 'invalid', 'content': 'hi'}]},
                     {'messages': [{'role': 'user', 'content': [{'type': []}]}]})
        for value in malformed:
            for path, body in (('/v1/chat/completions', value), ('/v1/orin/batch', {'requests': [value]})):
                status, headers, raw = request(server, 'POST', path, body)
                assert status == 400, (pictures_enabled, path, value, raw)
                assert headers['Content-Type'] == 'application/json'
                assert json.loads(raw)['error']['type'] == 'invalid_request_error'
        assert wire.seen == [] and not staged
        assert request(server, 'POST', '/v1/chat/completions', payload())[0] == 200
    finally:
        server.shutdown()
        server.server_close()
        lifecycle.close()
        thread.join()


def test_webui_messages_normalize_parts_roles_and_benign_keys(serving):
    server, wire = serving
    messages = [
        {'role': 'developer', 'content': [{'type': 'input_text', 'text': 'Follow '},
                                          {'type': 'text', 'text': 'instructions.'}], 'name': 'dev'},
        {'role': 'system', 'content': None},
        {'role': 'assistant', 'content': None, 'reasoning_content': 'ignored private reasoning',
         'reasoning': 'ignored', 'refusal': None, 'annotations': [], 'tool_calls': []},
        {'role': 'user', 'content': [{'type': 'text', 'text': 'h'}, {'type': 'input_text', 'text': 'i'}],
         'name': 'webui', 'images': [], 'id': 'message-1'},
    ]
    status, _, raw = request(server, 'POST', '/v1/chat/completions', payload(messages=messages))
    assert status == 200 and json.loads(raw)['choices'][0]['message']['content'] == 'hello'
    assert wire.rendered_messages == [[{'role': 'system', 'content': 'Follow instructions.'},
                                       {'role': 'system', 'content': ''},
                                       {'role': 'assistant', 'content': ''},
                                       {'role': 'user', 'content': 'hi'}]]


@pytest.mark.parametrize('pictures_enabled', [False, True])
def test_text_parts_do_not_invoke_picture_stager(pictures_enabled):
    wire = FakeWire()
    lifecycle = Lifecycle(wire, io_timeout=.5)
    rendered = []
    def render(messages):
        rendered.append(messages)
        return [1, 2]
    def stage(messages):
        raise AssertionError('text-only parts must not use the image stager')
    handler = create_handler(lifecycle, model='test-model', render_prompt=render,
                             token_bytes=lambda t: wire.token_data[t], eos_ids={12}, api_key='secret',
                             picture_stager=stage if pictures_enabled else None)
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        body = payload(messages=[{'role': 'user', 'content': [{'type': 'text', 'text': 'hi'}], 'images': []}])
        assert request(server, 'POST', '/v1/chat/completions', body)[0] == 200
        assert rendered == [[{'role': 'user', 'content': 'hi'}]]
    finally:
        server.shutdown(); server.server_close(); lifecycle.close(); thread.join()


@pytest.mark.parametrize('assistant_content', [None, '', 'missing'])
@pytest.mark.parametrize('arguments', ['{"city":"Paris"}', {'city': 'Paris'}])
def test_webui_tool_history_is_normalized(serving, assistant_content, arguments):
    server, wire = serving
    messages = [
        {'role': 'user', 'content': 'weather?'},
        {'role': 'assistant', 'content': assistant_content,
         'tool_calls': [{'id': 'call-1', 'type': 'function',
                         'function': {'name': 'weather', 'arguments': arguments}}]},
        {'role': 'tool', 'tool_call_id': 'call-1', 'name': 'weather',
         'content': [{'type': 'text', 'text': 'sun'}, {'type': 'input_text', 'text': 'ny'}]},
        {'role': 'user', 'content': 'hi'},
    ]
    if assistant_content == 'missing':
        del messages[1]['content']
    status, _, raw = request(server, 'POST', '/v1/chat/completions', payload(messages=messages))
    assert status == 200 and json.loads(raw)['choices'][0]['message']['content'] == 'hello'
    assert wire.rendered_messages == [[
        {'role': 'user', 'content': 'weather?'},
        {'role': 'assistant', 'content': '', 'tool_calls': [
            {'id': 'call-1', 'type': 'function', 'function': {'name': 'weather', 'arguments': {'city': 'Paris'}}}]},
        {'role': 'tool', 'tool_call_id': 'call-1', 'name': 'weather', 'content': 'sunny'},
        {'role': 'user', 'content': 'hi'},
    ]]


@pytest.mark.parametrize('template_path', [
    Path(__file__).parent / 'chat_template.jinja',
    Path(__file__).parent.parent / 'tests/data/qwen4/chat_template.jinja',
])
def test_tool_history_renders_with_real_templates(template_path):
    from serve.frontend import ChatTemplate
    template = ChatTemplate(template_path)
    rendered = []
    def render(messages):
        rendered.append(template.render(messages, enable_thinking=False))
        return [1, 2]
    wire = FakeWire()
    lifecycle = Lifecycle(wire, io_timeout=.5)
    handler = create_handler(lifecycle, model='test-model', render_prompt=render,
                             token_bytes=lambda t: wire.token_data[t], eos_ids={12}, api_key='secret')
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        messages = [{'role': 'user', 'content': 'weather?'},
                    {'role': 'assistant', 'content': None, 'tool_calls': [
                        {'id': 'c1', 'type': 'function',
                         'function': {'name': 'weather', 'arguments': '{"city":"Paris"}'}}]},
                    {'role': 'tool', 'tool_call_id': 'c1', 'content': 'sunny'},
                    {'role': 'user', 'content': 'hi'}]
        assert request(server, 'POST', '/v1/chat/completions', payload(messages=messages))[0] == 200
        assert '<function=weather>' in rendered[0] and '<parameter=city>' in rendered[0]
        assert 'Paris' in rendered[0] and 'sunny' in rendered[0] and 'hi' in rendered[0]
    finally:
        server.shutdown(); server.server_close(); lifecycle.close(); thread.join()


def test_tool_history_digest_retains_calls_results_and_ids():
    def normalized(arguments, result='sunny', call_id='c1'):
        messages, error = _normalize_messages([
            {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': call_id, 'function': {'name': 'weather', 'arguments': arguments}}]},
            {'role': 'tool', 'tool_call_id': call_id, 'content': result}])
        assert error is None
        return messages
    canonical = normalized({'city': 'Paris'})
    assert _turn_digest(canonical) == _turn_digest(normalized('{"city":"Paris"}'))
    assert _turn_digest(canonical) != _turn_digest(normalized({'city': 'Rome'}))
    assert _turn_digest(canonical) != _turn_digest(normalized({'city': 'Paris'}, result='rain'))
    assert _turn_digest(canonical) != _turn_digest(normalized({'city': 'Paris'}, call_id='c2'))
    reordered_a = normalized({'z': {'b': 2, 'a': 1}, 'a': 0})
    reordered_b = normalized({'a': 0, 'z': {'a': 1, 'b': 2}})
    assert _turn_digest(reordered_a) == _turn_digest(reordered_b)
    # Templates iterate mappings in insertion order, including nested mappings rendered as JSON.
    assert json.dumps(reordered_a) == json.dumps(reordered_b)


def test_invalid_tool_history_is_refused_without_logging_values(serving, capsys):
    server, wire = serving
    secret = 'SECRET-TOOL-CONTENT'
    bad = [
        ({'role': 'user', 'content': 'hi', 'tool_calls': [{'function': {}}]}, 'unsupported_message_tool_calls'),
        ({'role': 'assistant', 'content': '', 'tool_calls': [{'type': 'custom', 'function': {}}]}, 'invalid_tool_call'),
        ({'role': 'assistant', 'content': '', 'tool_calls': [{'function': {'name': secret, 'arguments': secret}}]},
         'invalid_tool_call_arguments'),
        ({'role': 'assistant', 'content': '', 'tool_calls': [{'function': {'name': 'f', 'arguments': '[1]'}}]},
         'invalid_tool_call_arguments'),
        ({'role': 'assistant', 'content': '', 'tool_calls': [{'function': {'name': 'f', 'arguments': '{"x":NaN}'}}]},
         'invalid_tool_call_arguments'),
        ({'role': 'tool', 'content': secret}, 'invalid_tool_result_id'),
        ({'role': 'tool', 'tool_call_id': 'c1', 'content': None}, 'unsupported_content_type'),
        ({'role': 'tool', 'tool_call_id': 'c1', 'content': [{'type': 'image_url', 'image_url': secret}]},
         'unsupported_tool_result_part'),
    ]
    for message, reason in bad:
        status, _, raw = request(server, 'POST', '/v1/chat/completions', payload(messages=[message]))
        assert status == 400 and json.loads(raw)['error']['message'] == 'Only text chat messages are supported'
        log = capsys.readouterr().err
        assert secret not in log
        assert json.loads(log.removeprefix('Orin shared HTTP rejected messages: '))['reason'] == reason
    assert not wire.seen


def test_batch_normalizes_text_parts_before_rendering():
    class BatchLifecycle:
        def run_batch(self, requests, *, timeout, cancel):
            return [{'lease': None, 'epoch': None, 'prompt': len(item['prompt']), 'generated': 1,
                     'tokens': [11], 'submitted_prompt': item['prompt']} for item in requests]
    rendered = []
    def render(messages):
        rendered.append(messages)
        return [1, 2]
    handler = create_handler(BatchLifecycle(), model='test-model', render_prompt=render,
                             token_bytes=lambda token: b'hello', api_key='secret')
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        item = {'messages': [{'role': 'developer', 'content': [{'type': 'input_text', 'text': 'hi'}],
                              'name': 'webui', 'images': []}]}
        status, _, raw = request(server, 'POST', '/v1/orin/batch', {'requests': [item]})
        assert status == 200 and json.loads(raw)['choices'][0]['message']['content'] == 'hello'
        assert rendered == [[{'role': 'system', 'content': 'hi'}]]
        tool_item = {'messages': [{'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': 'c1', 'function': {'name': 'f', 'arguments': '{"x":1}'}}]},
            {'role': 'tool', 'tool_call_id': 'c1', 'content': 'result'}, {'role': 'user', 'content': 'hi'}]}
        assert request(server, 'POST', '/v1/orin/batch', {'requests': [tool_item]})[0] == 200
        assert rendered[1][0]['tool_calls'][0]['function']['arguments'] == {'x': 1}
        assert rendered[1][1]['tool_call_id'] == 'c1'
    finally:
        server.shutdown(); server.server_close(); thread.join()


def test_invalid_message_shapes_log_safe_structural_reasons(serving, capsys):
    server, wire = serving
    secret = 'SENSITIVE-MESSAGE-OR-IMAGE-DATA'
    cases = [
        ({}, 'messages_not_list'),
        ({'messages': None}, 'messages_not_list'),
        ({'messages': 7}, 'messages_not_list'),
        ({'messages': []}, 'messages_empty'),
        ({'messages': [None]}, 'message_not_object'),
        ({'messages': [{'role': 'user'}]}, 'missing_role_or_content'),
        ({'messages': [{'role': secret, 'content': secret}]}, 'unsupported_role'),
        ({'messages': [{'role': 'user', 'content': None}]}, 'unsupported_content_type'),
        ({'messages': [{'role': 'user', 'content': []}]}, 'content_parts_empty'),
        ({'messages': [{'role': 'user', 'content': [{'type': 'input_audio', 'data': secret}]}]}, 'unsupported_part_type'),
        ({'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 7}]}]}, 'text_part_not_string'),
        ({'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': secret, 'image_url': secret}]}]},
         'unsupported_text_part_keys'),
        ({'messages': [{'role': 'user', 'content': secret, 'images': [secret]}]}, 'unsupported_message_images'),
        ({'messages': [{'role': 'assistant', 'content': '', 'tool_calls': [{'id': secret}]}]},
         'invalid_tool_call'),
        ({'messages': [{'role': 'user', 'content': secret, secret: 'value'}]}, 'unsupported_message_keys'),
    ]
    for body, reason in cases:
        for path, wrapped in (('/v1/chat/completions', body), ('/v1/orin/batch', {'requests': [body]})):
            status, _, raw = request(server, 'POST', path, wrapped)
            assert status == 400 and json.loads(raw)['error']['message'] == 'Only text chat messages are supported'
            log = capsys.readouterr().err
            assert secret not in log and log.count('\n') == 1
            detail = json.loads(log.removeprefix('Orin shared HTTP rejected messages: '))
            assert detail['reason'] == reason
            if path.endswith('/batch'):
                assert detail['batch_index'] == 0
    assert wire.seen == []


def test_sse_first_delta_before_final_eos_and_finish(serving):
    server, wire = serving
    wire.next_gate = threading.Event()
    conn = http.client.HTTPConnection(*server.server_address, timeout=4)
    try:
        conn.request('POST', '/v1/chat/completions', json.dumps(payload(stream=True)),
                     {'Authorization': 'Bearer secret'})
        response = conn.getresponse()
        assert response.status == 200
        assert b'"role":"assistant"' in response.readline()
        assert response.readline() == b'\n'
        assert b'"content":"hello"' in response.readline()
        assert response.readline() == b'\n'
        assert wire.entered.wait(1) and wire.active == 1
        wire.next_gate.set()
        rest = response.read()
        assert b'"finish_reason":"stop"' in rest and b'data: [DONE]\n\n' in rest and b'!' not in rest
    finally:
        wire.next_gate.set()
        conn.close()
    assert wire.seen == [(1, 2)]


def test_reject_before_output_models_and_leases_reset(serving):
    server, wire = serving
    status, _, _ = request(server, "POST", "/v1/chat/completions", payload(unknown_field=True))
    assert status == 400 and wire.seen == []
    status, _, raw = request(server, "GET", "/v1/models")
    assert status == 200 and json.loads(raw)["data"][0]["id"] == "test-model"
    status, _, raw = request(server, "POST", "/v1/orin/leases", {})
    lease = json.loads(raw)["lease"]
    status, _, raw = request(server, "POST", "/v1/orin/leases/reset", {"lease": lease})
    fresh = json.loads(raw)["lease"]
    assert status == 200 and fresh != lease and lease not in wire.live
    status, _, _ = request(server, "POST", "/v1/orin/leases/drop", {"lease": fresh})
    assert status == 200 and not wire.live


def test_auth_header_bounds_and_unsupported_sampling(serving):
    server, _ = serving
    assert request(server, "POST", "/v1/chat/completions", payload(), auth=False)[0] == 401
    for fields in ({"temperature": 'bad'}, {"top_p": 'bad'}, {"messages": [{"role": "user", "content": [{"type": "image"}]}]}):
        assert request(server, "POST", "/v1/chat/completions", payload(**fields))[0] == 400
    conn = http.client.HTTPConnection(*server.server_address, timeout=4)
    conn.request("POST", "/v1/chat/completions", "{}", {"Authorization": "Bearer secret", "Content-Length": "9999999"})
    response = conn.getresponse()
    assert response.status == 413
    response.read(); conn.close()


@pytest.mark.parametrize('headers, status', [
    ({'x-api-key': 'secret'}, 200),
    ({'x-api-key': 'wrong'}, 401),
    ({'Authorization': 'bearer secret'}, 200),
    ({'Authorization': 'Bearer wrong', 'x-api-key': 'secret'}, 401),
    ({'Authorization': 'Basic ignored', 'x-api-key': 'secret'}, 200),
])
def test_api_key_header_compatibility(serving, headers, status):
    server, _ = serving
    assert request(server, 'GET', '/v1/models', auth=False, headers=headers)[0] == status


def test_duplicate_api_keys_are_rejected(serving):
    server, _ = serving
    conn = http.client.HTTPConnection(*server.server_address, timeout=4)
    conn.putrequest('GET', '/v1/models')
    conn.putheader('x-api-key', 'wrong')
    conn.putheader('x-api-key', 'secret')
    conn.endheaders()
    response = conn.getresponse()
    assert response.status == 401
    response.read()
    conn.close()


def test_webui_payload_streaming_usage_and_empty_tools(serving):
    server, wire = serving
    body = payload(model='test-model', stream=True, stream_options={'include_usage': True}, user='client',
                   max_completion_tokens=1, temperature=0, top_p=1, top_k=0, min_p=0,
                   presence_penalty=0, frequency_penalty=0, repeat_penalty=1, seed=42,
                   stop=[], n=1, reasoning_effort='none', metadata={'project': 'example'},
                   options={'temperature': 0, 'top_p': 1, 'top_k': 0, 'min_p': 0, 'seed': 42},
                   chat_id='chat', session_id='session', message_id='message', tools=[], tool_choice=None)
    status, headers, raw = request(server, 'POST', '/v1/chat/completions', body)
    assert status == 200 and headers['Content-Type'] == 'text/event-stream'
    events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith(b'data: {')]
    usage = [e for e in events if e.get('choices') == []]
    assert len(usage) == 1
    assert all(e.get('usage', 'missing') is None for e in events if e.get('choices'))
    assert usage[0]['usage'] == {'prompt_tokens': 2, 'completion_tokens': 1, 'total_tokens': 3,
                                 'prompt_tokens_details': {'cached_tokens': 0},
                                 'completion_tokens_details': {'reasoning_tokens': 0}}
    assert raw.endswith(b'data: [DONE]\n\n') and wire.seen == [(1, 2)]


def test_webui_options_num_predict_and_empty_tool_choices(serving):
    server, wire = serving
    for choice in (None, '', [], {}, 'none'):
        status, _, raw = request(server, 'POST', '/v1/chat/completions',
                                 payload(options={'num_predict': 1, 'seed': -1}, max_completion_tokens=None,
                                         tools=None, tool_choice=choice))
        assert status == 200 and json.loads(raw)['usage']['completion_tokens'] == 1
    assert len(wire.seen) == 5


def test_non_neutral_controls_are_refused_before_generation(serving, capsys):
    server, wire = serving
    cases = ({'top_p': 'bad'}, {'top_k': -1}, {'min_p': []}, {'presence_penalty': 'bad'},
             {'frequency_penalty': True}, {'repeat_penalty': 0}, {'seed': True}, {'n': 2},
             {'stop': [7]}, {'reasoning_effort': 'invalid'}, {'tool_choice': ['required']},
             {'tools': {}}, {'parallel_tool_calls': 'yes'}, {'options': {'top_p': 'bad'}},
             {'options': {'num_predict': 1}, 'max_tokens': 1},
             {'stream': True, 'stream_options': {'include_usage': 'yes'}},
             {'stream_options': {'include_usage': True}})
    for fields in cases:
        status, _, raw = request(server, 'POST', '/v1/chat/completions', payload(**fields))
        assert status == 400, (fields, raw)
    assert wire.seen == []
    assert 'Unsupported chat request field' in raw.decode()
    assert 'top_p' in capsys.readouterr().err


def test_unsupported_fields_log_names_only_and_escape_newlines(serving, capsys):
    server, wire = serving
    status, _, raw = request(server, 'POST', '/v1/chat/completions',
                             payload(**{'z_unknown': 'private-value', 'a\nfield': 'another-secret',
                                        'options': {'mystery': 'nested-secret'}}))
    assert status == 400
    assert json.loads(raw)['error']['message'] == 'Unsupported chat request field'
    log = capsys.readouterr().err
    assert json.loads(log.removeprefix('Orin shared HTTP rejected chat fields: ')) == [
        'a\nfield', 'options.mystery', 'z_unknown']
    assert 'private-value' not in log and 'another-secret' not in log and 'nested-secret' not in log
    assert log.count('\n') == 1 and wire.seen == []


@pytest.mark.parametrize('effort,thinking', [
    (None, False), ('none', False), ('minimal', False), ('low', True), ('medium', True),
    ('high', True), ('xhigh', True), ('default', True),
])
def test_reasoning_hint_and_nonempty_tools_are_accepted_but_not_parsed(serving, effort, thinking):
    server, wire = serving
    wire.token_data[11] = b'<think>private thoughts</think>answer'
    body = payload(reasoning_effort=effort, tools=[{'type': 'function', 'function': {'name': 'weather'}}],
                   tool_choice='auto', parallel_tool_calls=True)
    status, _, raw = request(server, 'POST', '/v1/chat/completions', body)
    assert status == 200
    answer = json.loads(raw)['choices'][0]['message']
    if thinking:
        assert answer['content'] == 'answer' and answer['reasoning_content'] == 'private thoughts'
    else:
        assert answer['content'] == '<think>private thoughts</think>answer'
        assert 'reasoning_content' not in answer
    assert 'tool_calls' not in answer and wire.render_modes == [thinking]
    assert wire.rendered_tools == [body['tools']]


def test_thinking_stream_emits_tags_in_content_without_parsing(serving):
    server, wire = serving
    wire.token_data[11] = b'<think>reason</think>answer'
    status, _, raw = request(server, 'POST', '/v1/chat/completions', payload(stream=True, reasoning_effort='high'))
    assert status == 200 and raw.endswith(b'data: [DONE]\n\n')
    chunks = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith(b'data: {')]
    deltas = [item['choices'][0]['delta'] for item in chunks]
    assert ''.join(delta.get('reasoning_content', '') for delta in deltas) == 'reason'
    assert ''.join(delta.get('content', '') for delta in deltas) == 'answer'
    assert all('tool_calls' not in delta for delta in deltas)


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('opening', [False, True])
def test_prefilled_reasoning_split_across_tokens(serving, stream, opening):
    server, wire = serving
    wire.tokens = [11, 13, 14, 12]
    wire.token_data.update({11: (b'<thi' if opening else b'private '),
                            13: (b'nk>private ' if opening else b'thought</thi'),
                            14: (b'thought</think>answer' if opening else b'nk>answer')})
    status, _, raw = request(server, 'POST', '/v1/chat/completions', payload(stream=stream, reasoning_effort='high'))
    assert status == 200
    if stream:
        events = [json.loads(line[6:])['choices'][0]['delta'] for line in raw.splitlines()
                  if line.startswith(b'data: {')]
        assert ''.join(e.get('reasoning_content', '') for e in events) == 'private thought'
        assert ''.join(e.get('content', '') for e in events) == 'answer'
    else:
        message = json.loads(raw)['choices'][0]['message']
        assert message['reasoning_content'] == 'private thought' and message['content'] == 'answer'


@pytest.mark.parametrize('stream', [False, True])
def test_native_tool_call_emission(serving, stream):
    server, wire = serving
    wire.tokens = [11, 13, 14, 12]
    wire.token_data.update({11: b'<tool_ca', 13: b'll>\n<function=weather>\n<parameter=city>\n',
                            14: b'Paris\n</parameter>\n</function>\n</tool_call>'})
    tools = [{'type': 'function', 'function': {'name': 'weather', 'parameters': {
        'type': 'object', 'properties': {'city': {'type': 'string'}}}}}]
    status, _, raw = request(server, 'POST', '/v1/chat/completions', payload(stream=stream, tools=tools))
    assert status == 200 and wire.rendered_tools == [tools]
    if stream:
        _, _, calls, finish = streamed_reply(raw)
        assert len(calls) == 1 and calls[0]['index'] == 0 and finish == 'tool_calls'
        call = calls[0]
    else:
        choice = json.loads(raw)['choices'][0]
        assert choice['finish_reason'] == 'tool_calls'
        call = choice['message']['tool_calls'][0]
    assert call['id'].startswith('call_') and call['type'] == 'function'
    assert call['function']['name'] == 'weather' and json.loads(call['function']['arguments']) == {'city': 'Paris'}


@pytest.mark.parametrize('stream', [False, True])
def test_sampling_values_accepted_and_stop_crosses_token_boundary(serving, stream):
    server, wire = serving
    wire.tokens = [11, 13, 12]
    wire.token_data.update({11: b'hello ST', 13: b'OP hidden'})
    body = payload(stream=stream, top_p=.5, top_k=40, min_p=.1, temperature=.7,
                   presence_penalty=1, frequency_penalty=-.5, repeat_penalty=1.1,
                   options={'top_p': .8, 'stop': ['STOP']})
    status, _, raw = request(server, 'POST', '/v1/chat/completions', body)
    assert status == 200
    if stream:
        events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith(b'data: {')]
        assert ''.join(e['choices'][0]['delta'].get('content', '') for e in events) == 'hello '
        assert events[-1]['choices'][0]['finish_reason'] == 'stop'
    else:
        choice = json.loads(raw)['choices'][0]
        assert choice['message']['content'] == 'hello ' and choice['finish_reason'] == 'stop'


def test_make_renderers_pass_tools_to_real_qwen_template():
    from serve.frontend import ChatTemplate, literal_tags
    from server_parts.orin_shared_bootstrap import make_renderers
    class Tokenizer:
        def encode(self, text, **kwargs):
            self.text = text
            return [1, 2]
    tokenizer = Tokenizer()
    template = ChatTemplate(Path(__file__).parent.parent / 'tests/data/qwen4/chat_template.jinja')
    _, render_prompt = make_renderers(tokenizer, template, literal_tags([]))
    tools = [{'type': 'function', 'function': {'name': 'weather', 'parameters': {'type': 'object'}}}]
    assert render_prompt([{'role': 'user', 'content': 'hi'}], tools=tools) == [1, 2]
    assert '<tools>' in tokenizer.text and 'weather' in tokenizer.text


BACKPORT_TOOLS = [{'type': 'function', 'function': {'name': name, 'parameters': {'type': 'object', 'properties': props}}}
                  for name, props in (('read', {'path': {'type': 'string'}, 'limit': {'type': 'integer'}}),
                                      ('edit', {'oldString': {'type': 'string'}, 'newString': {'type': 'string'},
                                                'path': {'type': 'string'}}))]
# #10174: prose running straight into the call, on the same line, inside the reasoning.
ISSUE_10174 = ('...assertions in the tests:<tool_call>\n<function=read>\n<parameter=path>\n/skills/fixtures.py\n'
               '</parameter>\n<parameter=limit>\n60\n</parameter>\n</function>\n</tool_call>')
ISSUE_10174_REASONING = '...assertions in the tests:'
ISSUE_10174_ARGS = {'path': '/skills/fixtures.py', 'limit': 60}
# PR #10195: a quoted tag glued to </think>, then the model's call.
PR_10195 = ("plan `code;`</think><tool_call>\n<function=read>\n<parameter=path>\n/p.py\n</parameter>\n</function>\n</tool_call>")
PR_10195_REASONING = 'plan `code;`'
PR_10195_ARGS = {'path': '/p.py'}
# #10203: a call whose parameters have no </parameter> and no </function>.
ISSUE_10203 = ('<tool_call>\n<function=edit>\n<parameter=oldString>\nalpha\n<parameter=newString>\nbeta\n'
               '<parameter=path>\n/a.go\n</tool_call>')
ISSUE_10203_ARGS = {'oldString': 'alpha', 'newString': 'beta', 'path': '/a.go'}


def carve(text, pieces):
    step = -(-len(text) // pieces)
    return [text[i:i + step] for i in range(0, len(text), step)]


def queue_text(wire, text, pieces):
    """The model's text across `pieces` tokens (split mid-tag) and then the end token."""
    chunks = carve(text, pieces)
    wire.tokens = [20 + k for k in range(len(chunks))] + [12]
    wire.token_data.update({20 + k: chunk.encode() for k, chunk in enumerate(chunks)})


def streamed_reply(raw):
    events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith(b'data: {')]
    deltas = [event['choices'][0]['delta'] for event in events]
    calls = {}
    for delta in deltas:
        for fragment in delta.get('tool_calls') or []:
            index = fragment['index']
            call = calls.setdefault(index, {'index': index, 'function': {'name': '', 'arguments': ''}})
            for field in ('id', 'type'):
                if field in fragment:
                    assert field not in call or call[field] == fragment[field]
                    call[field] = fragment[field]
            for field in ('name', 'arguments'):
                call['function'][field] += fragment.get('function', {}).get(field, '')
    return (''.join(d.get('reasoning_content', '') for d in deltas),
            ''.join(d.get('content', '') for d in deltas), [calls[i] for i in sorted(calls)],
            events[-1]['choices'][0]['finish_reason'])


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('pieces', [1, 2, 7, 23])
@pytest.mark.parametrize('effort,text,expected,tools_index', [
    ('high', ISSUE_10174, (ISSUE_10174_REASONING, 'read', ISSUE_10174_ARGS), 0),
    ('high', PR_10195, (PR_10195_REASONING, 'read', PR_10195_ARGS), 0),
    ('none', ISSUE_10203, ('', 'edit', ISSUE_10203_ARGS), 1),
])
def test_backported_parser_cases_through_shared_http(serving, stream, pieces, effort, text, expected, tools_index):
    server, wire = serving
    queue_text(wire, text, pieces)
    expected_reasoning, name, arguments = expected
    body = payload(stream=stream, reasoning_effort=effort, max_completion_tokens=512,
                   tools=[BACKPORT_TOOLS[tools_index]])
    status, _, raw = request(server, 'POST', '/v1/chat/completions', body)
    assert status == 200, raw
    if stream:
        reasoning, content, calls, finish = streamed_reply(raw)
    else:
        choice = json.loads(raw)['choices'][0]
        reasoning = choice['message'].get('reasoning_content', '')
        content = choice['message']['content']
        calls = choice['message'].get('tool_calls', [])
        finish = choice['finish_reason']
    assert finish == 'tool_calls' and content == ''
    assert reasoning == expected_reasoning
    assert len(calls) == 1 and calls[0]['id'].startswith('call_')
    assert calls[0]['type'] == 'function' and calls[0]['function']['name'] == name
    assert json.loads(calls[0]['function']['arguments']) == arguments


@pytest.mark.parametrize('stream', [False, True])
def test_a_named_tool_call_without_a_declared_tool_stays_text(serving, stream):
    server, wire = serving
    queue_text(wire, 'I could run <tool_call>\n<function=read>\n<parameter=path>\n/p\n</parameter>\n</function>\n</tool_call>', 1)
    status, _, raw = request(server, 'POST', '/v1/chat/completions',
                             payload(stream=stream, reasoning_effort='none', max_completion_tokens=512,
                                     tools=[BACKPORT_TOOLS[1]]))
    assert status == 200
    if stream:
        _, content, calls, finish = streamed_reply(raw)
    else:
        choice = json.loads(raw)['choices'][0]
        content, calls, finish = choice['message']['content'], choice['message'].get('tool_calls', []), choice['finish_reason']
    assert calls == [] and finish != 'tool_calls'
    assert '<tool_call>' in content and '<function=read>' in content


def test_string_tool_choice_and_parallel_false_are_accepted():
    openings = []
    def encode_text(text):
        openings.append(text)
        return [101, 102]
    server, wire, lifecycle, thread = _serve(False, encode_text=encode_text)
    try:
        wire.tokens = [11, 12]
        wire.token_data[11] = b'<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>'
        tools = [{'type': 'function', 'function': {'name': 'weather', 'parameters': {
            'type': 'object', 'properties': {'city': {'type': 'string'}}}}}]
        status, _, raw = request(server, 'POST', '/v1/chat/completions', payload(
            tools=tools, tool_choice='required', parallel_tool_calls=False))
        assert status == 200, raw
        assert openings == ['<tool_call>\n<function=weather>\n']
        assert wire.seen == [(1, 2, 101, 102)] and wire.rendered_tools == [tools]
        choice = json.loads(raw)['choices'][0]
        assert choice['finish_reason'] == 'tool_calls'
        calls = choice['message']['tool_calls']
        assert len(calls) == 1 and calls[0]['id'].startswith('call_') and calls[0]['type'] == 'function'
        assert calls[0]['function']['name'] == 'weather'
        assert json.loads(calls[0]['function']['arguments']) == {'city': 'Paris'}
    finally:
        server.shutdown(); server.server_close(); lifecycle.close(); thread.join()


def test_reasoning_hint_is_accepted_if_custom_renderer_has_no_switch():
    wire = FakeWire()
    lifecycle = Lifecycle(wire, io_timeout=.5)
    handler = create_handler(lifecycle, model='test-model', render_prompt=lambda messages: [1, 2],
                             token_bytes=lambda t: wire.token_data[t], eos_ids={12}, api_key='secret')
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert request(server, 'POST', '/v1/chat/completions', payload(reasoning_effort='high'))[0] == 200
        assert wire.seen == [(1, 2)]
    finally:
        server.shutdown(); server.server_close(); lifecycle.close(); thread.join()


def test_thinking_turn_does_not_publish_continuation_record():
    wire = FakeWire()
    lifecycle = Lifecycle(wire, io_timeout=.5)
    prepared = []
    handler = create_handler(lifecycle, model='test-model',
                             render_prompt=lambda m, **kw: [1, 2, 11, 12, 3] if m[-1]['content'] == 'continued' else [1, 2],
                             token_bytes=lambda t: wire.token_data[t], eos_ids={12}, api_key='secret',
                             continuation=lambda m, record: prepared.append(record), request_timeout=2)
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        lease = json.loads(request(server, 'POST', '/v1/orin/leases', {})[2])['lease']
        assert request(server, 'POST', '/v1/chat/completions', payload(strata_lease=lease))[0] == 200
        assert lifecycle.retained_ids(lease) is not None
        prepared.clear()
        assert request(server, 'POST', '/v1/chat/completions', payload(
            messages=[{'role': 'user', 'content': 'continued'}],
            strata_lease=lease, reasoning_effort='high'))[0] == 200
        assert prepared == [] and lifecycle.retained_ids(lease) is None
    finally:
        server.shutdown(); server.server_close(); lifecycle.close(); thread.join()


def test_retained_continuation_and_refusal_before_sse(serving):
    server, wire = serving
    _, _, raw = request(server, 'POST', '/v1/orin/leases', {})
    lease = json.loads(raw)['lease']
    status, _, reply = request(server, 'POST', '/v1/chat/completions', payload(strata_lease=lease))
    assert status == 200 and json.loads(reply)['usage'] == {
        'prompt_tokens': 2, 'completion_tokens': 2, 'total_tokens': 4,
        'prompt_tokens_details': {'cached_tokens': 0},
        'completion_tokens_details': {'reasoning_tokens': 0}}
    status, headers, _ = request(server, 'POST', '/v1/chat/completions', payload(stream=True, strata_lease=lease))
    assert status == 409 and headers['Content-Type'] == 'application/json'
    continued = {'messages': [{'role': 'user', 'content': 'continued'}], 'strata_lease': lease}
    assert request(server, 'POST', '/v1/chat/completions', continued)[0] == 200
    assert wire.seen == [(1, 2), (1, 2, 11, 12, 3)]
    assert request(server, 'POST', '/v1/chat/completions', payload(strata_lease='forged'))[0] == 404
    wire.capacity_refusal = True
    status, headers, _ = request(server, 'POST', '/v1/chat/completions', payload(stream=True))
    assert status == 413 and headers['Content-Type'] == 'application/json'
    assert len(wire.live) == 1


def test_disconnect_cancels_before_reuse(serving):
    server, wire = serving
    wire.next_gate = threading.Event()
    conn = http.client.HTTPConnection(*server.server_address, timeout=4)
    try:
        conn.request('POST', '/v1/chat/completions', json.dumps(payload(stream=True)),
                     {'Authorization': 'Bearer secret'})
        reply = conn.getresponse()
        assert reply.status == 200 and wire.entered.wait(1)
        # A fenced token will arrive after disconnect; it cannot be committed to
        # a different owner. The watcher and next boundary drain cancellation.
        sock = reply.fp.raw._sock
        sock.shutdown(socket.SHUT_RDWR)
        reply.close()
        time.sleep(.12)  # allow the bounded 50 ms watcher to see TCP EOF
        wire.next_gate.set()
        assert wire.cancelled.wait(1) and not wire.live
        assert request(server, 'POST', '/v1/chat/completions', payload())[0] == 200
        assert not wire.overlap
    finally:
        wire.next_gate.set()
        conn.close()


def test_extra_bytes_after_the_body_end_that_connection(serving):
    server, wire = serving
    wire.next_gate = threading.Event()
    conn = http.client.HTTPConnection(*server.server_address, timeout=4)
    try:
        conn.request('POST', '/v1/chat/completions', json.dumps(payload(stream=True)),
                     {'Authorization': 'Bearer secret'})
        reply = conn.getresponse()
        assert reply.status == 200 and wire.entered.wait(1)
        # Content-Length was already satisfied: a pipelined request is not ours to serve.
        reply.fp.raw._sock.sendall(b'GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n')
        time.sleep(.12)  # allow the bounded 50 ms watcher to see the unexpected byte
        wire.next_gate.set()
        assert wire.cancelled.wait(1) and not wire.live
        assert request(server, 'POST', '/v1/chat/completions', payload())[0] == 200
        assert not wire.overlap
    finally:
        wire.next_gate.set()
        conn.close()


def test_parallel_clients_are_serialized_by_lifecycle(serving):
    server, wire = serving
    results = []
    def call():
        results.append(request(server, "POST", "/v1/chat/completions", payload())[0])
    threads = [threading.Thread(target=call) for _ in range(4)]
    for t in threads: t.start()
    for t in threads: t.join(5)
    assert results == [200] * 4
    assert not wire.overlap and wire.max_active == 1


# The engine's ten S_CFG fields with every one left at its greedy-neutral value (orin_shared_wire.SAMPLING_DEFAULTS).
GREEDY = {'seed': 0, 'temperature': 0.0, 'top_k': 0, 'top_p': 1.0, 'min_p': 0.0, 'min_keep': 1,
          'penalty_last_n': 0, 'penalty_repeat': 1.0, 'penalty_freq': 0.0, 'penalty_present': 0.0}


def greedy(**changed):
    """The ten S_CFG fields with only these changed, seed left out: an unseeded frame draws its own seed."""
    fields = {**GREEDY, **changed}
    if changed.get('temperature', 0) > 0 and 'top_k' not in changed:
        fields['top_k'] = 20
    fields.pop('seed')
    return fields


def _ask(server, **extra):
    return request(server, 'POST', '/v1/chat/completions', payload(**extra))


def test_closed_sampling_lane_names_no_frame(serving):
    """Without --orin-shared-sampling every control is validated and then ignored, as it was before S_CFG existed."""
    server, wire = serving
    bodies = (payload(temperature=0.7), payload(top_p=0.9, top_k=40, min_p=0.05),
              payload(repeat_penalty=1.1, presence_penalty=0.3, frequency_penalty=-0.2),
              payload(seed=7), payload(seed=-1), payload(top_k=65), payload(penalty_last_n=4096),
              payload(min_keep=4), payload(options={'temperature': 0.9, 'min_keep': 2}))
    for body in bodies:
        assert request(server, 'POST', '/v1/chat/completions', body)[0] == 200
    # Ten runs, ten greedy calls: no request put a sampling on any of them.
    assert wire.samplings == [None] * len(bodies)


def _mapped(wire, **changed):
    """The frame a request that changes exactly these should have produced, and the seed it drew."""
    given = wire.samplings[-1]
    assert given is not None
    assert {name: value for name, value in given.items() if name != 'seed'} == greedy(**changed)
    # A frame is being emitted and the request named no seed, so the route drew one: an integer the wire accepts.
    assert type(given['seed']) is int and 0 <= given['seed'] < (1 << 64)
    return given['seed']


def test_open_sampling_lane_sends_what_the_request_named(serving_sampling):
    """With the lane open, a field the argmax path would use goes to the engine on that run's frame."""
    server, wire = serving_sampling
    assert _ask(server, temperature=0.7)[0] == 200
    _mapped(wire, temperature=0.7)
    assert _ask(server, temperature=0.7, top_k=40, top_p=0.9, min_p=0.05, min_keep=4)[0] == 200
    _mapped(wire, temperature=0.7, top_k=40, top_p=0.9, min_p=0.05, min_keep=4)
    # A penalty names a window when the request does not: the same default serve's own request path gives it.
    assert _ask(server, repeat_penalty=1.1)[0] == 200
    _mapped(wire, penalty_repeat=1.1, penalty_last_n=64)
    assert _ask(server, presence_penalty=0.3, frequency_penalty=-0.2, penalty_last_n=200)[0] == 200
    _mapped(wire, penalty_present=0.3, penalty_freq=-0.2, penalty_last_n=200)
    # The llama.cpp spelling in `options` reaches the same field.
    assert _ask(server, options={'repeat_penalty': 1.05})[0] == 200
    _mapped(wire, penalty_repeat=1.05, penalty_last_n=64)
    # A seed the request named is sent as it was named; a temperature-0 draw reads nothing, so it names nothing.
    assert _ask(server, temperature=0.7, seed=7)[0] == 200
    assert wire.samplings[-1] == {**GREEDY, 'temperature': 0.7, 'top_k': 20, 'seed': 7}
    assert _ask(server, seed=7)[0] == 200
    assert wire.samplings[-1] is None
    assert _ask(server, seed=-1)[0] == 200
    assert wire.samplings[-1] is None
    assert _ask(server, temperature=0.7, seed=-1)[0] == 200
    assert 0 <= wire.samplings[-1]['seed'] < (1 << 64)
    # A request that names nothing draws greedy and receives no frame at all.
    assert _ask(server)[0] == 200
    assert wire.samplings[-1] is None


def test_sampled_top_k_omitted_null_and_explicit_values(serving_sampling):
    server, wire = serving_sampling
    for fields, expected in [({'temperature': 0.7}, 20),
                             ({'temperature': 0.7, 'top_k': None}, 20),
                             ({'temperature': 0.7, 'top_k': 0}, 0),
                             ({'temperature': 0.7, 'top_k': 40}, 40),
                             ({'temperature': 0.7, 'options': {'top_k': 40}}, 40),
                             ({'temperature': 0.7, 'top_k': None, 'options': {'top_k': 40}}, 40)]:
        assert _ask(server, **fields)[0] == 200
        assert wire.samplings[-1]['top_k'] == expected
    assert _ask(server, temperature=0)[0] == 200
    assert wire.samplings[-1] is None
    assert _ask(server, temperature=0, repeat_penalty=1.1)[0] == 200
    assert wire.samplings[-1]['top_k'] == 0


def test_sampled_request_without_a_seed_draws_a_new_one_every_time(serving_sampling):
    """Two identical sampled requests are two draws: the frame carries a seed, and it is not the fixed 0."""
    server, wire = serving_sampling
    seeds = []
    for _ in range(4):
        assert _ask(server, temperature=0.7)[0] == 200
        seeds.append(wire.samplings[-1]['seed'])
    assert len(set(seeds)) == len(seeds), seeds
    assert all(type(seed) is int and 0 <= seed < (1 << 64) for seed in seeds)
    # A named seed is not touched: the same request repeated twice carries the seed the client gave it.
    assert _ask(server, temperature=0.7, seed=7)[0] == 200
    assert wire.samplings[-1]['seed'] == 7
    assert _ask(server, temperature=0.7, seed=7)[0] == 200
    assert wire.samplings[-1]['seed'] == 7
    # -1 asks for a different draw each time, exactly like naming no seed at all.
    assert _ask(server, temperature=0.7, seed=-1)[0] == 200
    assert 0 <= wire.samplings[-1]['seed'] < (1 << 64)
    # An unseeded greedy request still gets no frame: the seed rule belongs to a draw that is actually taken.
    assert _ask(server)[0] == 200
    assert _ask(server, seed=-1)[0] == 200
    assert wire.samplings[-2:] == [None, None]


def test_open_sampling_lane_clamps_top_k_to_the_widest_shortlist(serving_sampling):
    """A top_k wider than the sampler's 64-wide shortlist is answered with 64, not refused."""
    server, wire = serving_sampling
    assert _ask(server, temperature=0.7, top_k=80)[0] == 200
    assert wire.samplings[-1]['top_k'] == 64
    assert _ask(server, temperature=0.7, top_k=64)[0] == 200
    assert wire.samplings[-1]['top_k'] == 64
    assert _ask(server, temperature=0.7, top_k=65)[0] == 200
    assert wire.samplings[-1]['top_k'] == 64
    # A width the sampler has no reading for stays a refusal, and a refusal never reaches the wire.
    assert request(server, 'POST', '/v1/chat/completions', payload(temperature=0.7, top_k=-1))[0] == 400
    assert request(server, 'POST', '/v1/chat/completions', payload(top_k=-1))[0] == 400
    assert request(server, 'POST', '/v1/chat/completions', payload(options={'top_k': 'many'}))[0] == 400
    assert sum(1 for given in wire.samplings if given is not None) == 3


def test_open_sampling_lane_refuses_what_its_sampler_cannot_be_given(serving_sampling):
    server, wire = serving_sampling
    for body in (payload(top_k=-1), payload(penalty_last_n=4097),
                 payload(repeat_penalty=200), payload(repeat_penalty=0.001),
                 payload(repetition_penalty=1.1, repeat_penalty=1.2),
                 payload(min_keep=0), payload(min_keep=65),
                 payload(options={'top_k': 'many'}), payload(temperature='warm'),
                 payload(temperature=0.7, seed=1 << 64), payload(temperature=0.7, seed='seven')):
        assert request(server, 'POST', '/v1/chat/completions', body)[0] == 400
    # Refused before the run: none of these reached the engine, and none of them sampled.
    assert wire.samplings == []


def test_sampling_lane_flags_are_read_from_the_launch_record():
    """serial_sampling is the whole mapping, with no HTTP and no engine in the way."""
    from server_parts.orin_shared_http import serial_sampling

    def mapped(**request_fields):
        given, bad = serial_sampling(dict(request_fields), lane_open=True)
        assert bad == set() and given is not None
        assert type(given['seed']) is int and 0 <= given['seed'] < (1 << 64)
        return {name: value for name, value in given.items() if name != 'seed'}

    # Closed: the same request that would have been mapped returns None, and every field stays validated elsewhere.
    assert serial_sampling({'temperature': 0.7, 'top_k': 65}, lane_open=False) == (None, set())
    # Open: a field the argmax path reads, or nothing.
    assert serial_sampling({'temperature': 0.0}, lane_open=True) == (None, set())
    assert mapped(min_p=0.1) == greedy(min_p=0.1)
    # Wider than the sampler's shortlist is answered with 64; a width it has no reading for is named back.
    assert mapped(top_k=80) == greedy(top_k=64)
    assert mapped(top_k=64) == greedy(top_k=64)
    assert serial_sampling({'top_k': -1}, lane_open=True) == (None, {'top_k'})
    assert serial_sampling({'top_k': 'many'}, lane_open=True) == (None, {'top_k'})
    assert serial_sampling({'penalty_last_n': 4097}, lane_open=True) == (None, {'penalty_last_n'})
    assert serial_sampling({'repetition_penalty': 101}, lane_open=True) == (None, {'repetition_penalty'})
    assert serial_sampling({'temperature': 0.7, 'seed': 1 << 64}, lane_open=True) == (None, {'seed'})
    assert serial_sampling({'temperature': 0.7, 'seed': 'seven'}, lane_open=True) == (None, {'seed'})
    # One control under two spellings, named twice with different values, is not a coin flip.
    assert serial_sampling({'repeat_penalty': 1.1, 'repetition_penalty': 1.2}, lane_open=True) == (
        None, {'repeat_penalty', 'repetition_penalty'})
    assert mapped(repeat_penalty=1.1, repetition_penalty=1.1) == greedy(penalty_repeat=1.1, penalty_last_n=64)
    # The argmax path reads a penalty window, so a penalty is a change even at temperature 0.
    mapped_penalties = serial_sampling({'presence_penalty': 0.5}, lane_open=True)[0]
    assert mapped_penalties['temperature'] == 0.0 and mapped_penalties['penalty_last_n'] == 64
    # `options` is the llama.cpp spelling of the same controls, and a top-level field wins.
    assert mapped(options={'temperature': 0.9}) == greedy(temperature=0.9)
    assert mapped(temperature=0.2, options={'temperature': 0.9}) == greedy(temperature=0.2)
    # The seed: named is passed through, -1 and unset both draw a fresh one, and it is only drawn for a frame that
    # is actually being emitted.
    assert serial_sampling({'temperature': 0.7, 'seed': 7}, lane_open=True)[0]['seed'] == 7
    drawn = {serial_sampling({'temperature': 0.7}, lane_open=True)[0]['seed'] for _ in range(8)}
    assert len(drawn) > 1, drawn
    assert serial_sampling({'temperature': 0.7, 'seed': -1}, lane_open=True)[0]['seed'] >= 0
    assert serial_sampling({'seed': -1}, lane_open=True) == (None, set())
    assert serial_sampling({'seed': 7}, lane_open=True) == (None, set())


def test_open_sampling_lane_leaves_the_tool_path_alone(serving_sampling):
    """Sampling is a draw, not a parser: a tool-carrying request is rendered, parsed and answered as it was."""
    server, wire = serving_sampling
    tools = [{'type': 'function', 'function': {'name': 'weather',
                                               'parameters': {'type': 'object',
                                                              'properties': {'city': {'type': 'string'}}}}}]
    status, _, raw = request(server, 'POST', '/v1/chat/completions', payload(tools=tools, temperature=0.7))
    assert status == 200
    assert wire.rendered_tools[-1] == tools
    assert json.loads(raw)['choices'][0]['message']['content'] == 'hello'
    _mapped(wire, temperature=0.7)


def test_open_sampling_lane_leaves_stop_truncation_alone(serving_sampling):
    server, wire = serving_sampling
    wire.tokens = [11, 13, 12]
    wire.token_data.update({11: b'hello ST', 13: b'OP hidden'})
    status, _, raw = request(server, 'POST', '/v1/chat/completions',
                             payload(temperature=0.7, stop=['STOP']))
    assert status == 200
    choice = json.loads(raw)['choices'][0]
    # The stop sequence is honoured here, in Python, exactly as it was with the lane closed: the tokens after it are
    # generated by the engine and discarded, and the usage counts them.
    assert choice['message']['content'] == 'hello ' and choice['finish_reason'] == 'stop'
    _mapped(wire, temperature=0.7)


def test_the_same_request_is_answered_the_same_way_whether_the_lane_is_open(serving, serving_sampling):
    """The stand-in engine draws greedy whatever it is handed, so this compares the route, not the sampler."""
    (closed_server, closed_wire), (open_server, open_wire) = serving, serving_sampling
    bodies = [payload(temperature=0.7, top_p=0.9, top_k=20),
              payload(tools=[{'type': 'function', 'function': {'name': 'weather', 'parameters': {}}}]),
              payload(stop=['!']),
              payload()]
    def comparable(raw):
        answer = json.loads(raw)
        # Every answer carries its own id and time; the rest of it is what the route produced.  The timings are each
        # run's own wall clock, so they are the same fields with different numbers, not a difference to compare.
        answer.pop('id'), answer.pop('created'), answer.pop('timings', None)
        return answer

    for body in bodies:
        _, _, closed = request(closed_server, 'POST', '/v1/chat/completions', body)
        _, _, opened = request(open_server, 'POST', '/v1/chat/completions', body)
        assert comparable(closed) == comparable(opened)
    # What differs is one thing only: the runs that named a control were given one, and none of them drew differently.
    assert [s is not None for s in closed_wire.samplings] == [False] * len(bodies)
    assert [s is not None for s in open_wire.samplings] == [True, False, False, False]


# The speed and token accounting a chat client shows: llama.cpp's `timings` names and OpenAI's two `*_tokens_details`
# objects, both built the way serve's own route builds them (server_parts.core.request_timings, server.py:7490-7499).
TIMING_KEYS = {'cache_n', 'prompt_n', 'prompt_ms', 'prompt_per_token_ms', 'prompt_per_second',
               'predicted_n', 'predicted_ms', 'predicted_per_token_ms', 'predicted_per_second'}


def _rate(pair_n, pair_ms, pair_per_second):
    """request_timings rounds the millisecond figure to 0.1 ms and the rate to 0.1 tok/s separately, and on a
    sub-millisecond span those two roundings are far apart in relative terms.  What has to hold is that the rate is
    what the *unrounded* span implies: pair_n / (span / 1000) for some span that rounds to the reported one."""
    if pair_ms is None or pair_per_second is None:
        assert pair_ms is None and pair_per_second is None
        return
    assert pair_ms >= 0.0 and pair_per_second > 0.0
    if pair_ms <= 0.05:
        return          # any span under 0.1 ms rounds to this one: the rate says more than the rounded figure does
    lo = pair_n / ((pair_ms + 0.05) / 1000)
    hi = pair_n / ((pair_ms - 0.05) / 1000)
    assert lo - 0.05 <= pair_per_second <= hi + 0.05, (pair_n, pair_ms, pair_per_second, lo, hi)


def test_answer_names_its_tokens_and_its_speed(serving):
    server, wire = serving
    began = time.perf_counter()
    status, _, raw = request(server, 'POST', '/v1/chat/completions', payload())
    elapsed_ms = (time.perf_counter() - began) * 1000.0
    body = json.loads(raw)
    assert status == 200
    assert body['usage']['prompt_tokens_details'] == {'cached_tokens': 0}
    assert body['usage']['completion_tokens_details'] == {'reasoning_tokens': 0}
    timings = body['timings']
    # The names llama.cpp uses, and nothing this lane cannot report: the serial greedy lane drafts nothing, so it
    # sends no draft_n / draft_n_accepted (request_timings adds them only when the engine reported them).
    assert set(timings) == TIMING_KEYS, timings
    assert timings['cache_n'] == 0 and timings['prompt_n'] == body['usage']['prompt_tokens'] == 2
    assert timings['predicted_n'] == body['usage']['completion_tokens'] == 2
    assert timings['prompt_ms'] >= 0.0 and timings['predicted_ms'] >= 0.0
    assert timings['prompt_per_token_ms'] is not None and timings['predicted_per_token_ms'] is not None
    _rate(timings['prompt_n'], timings['prompt_ms'], timings['prompt_per_second'])
    _rate(timings['predicted_n'], timings['predicted_ms'], timings['predicted_per_second'])
    # The two spans are the run and nothing more: prefill ends at the first generated token, decode starts there,
    # so their sum fits inside the request the client just made instead of counting any part of it twice.
    assert timings['prompt_ms'] + timings['predicted_ms'] <= elapsed_ms + 0.2   # each figure is rounded to 0.1 ms


@pytest.mark.parametrize('stats', [(0, 0), (3, 1), (None, None)])
def test_draft_stats_reach_timings_and_metrics(serving, stats):
    server, wire = serving
    wire.draft_stats = stats
    status, _, raw = _ask(server)
    assert status == 200
    body = json.loads(raw)
    if stats[0] is None:
        assert 'draft_n' not in body['timings'] and 'draft_n_accepted' not in body['timings']
    else:
        assert body['timings']['draft_n'] == stats[0]
        assert body['timings']['draft_n_accepted'] == stats[1]
    status, metrics = json_get(server, '/metrics')
    assert status == 200
    assert metrics['requests'][0]['drafts_offered'] == stats[0]
    assert metrics['requests'][0]['drafts_accepted'] == stats[1]
    assert metrics['totals']['drafts_offered'] >= (stats[0] or 0)


def test_read_prompt_and_reused_cells_split_the_timings(serving):
    server, wire = serving
    lease = json.loads(request(server, 'POST', '/v1/orin/leases', {})[2])['lease']
    first = json.loads(request(server, 'POST', '/v1/chat/completions', payload(strata_lease=lease))[2])
    assert first['usage']['prompt_tokens_details'] == {'cached_tokens': 0}
    assert first['timings']['cache_n'] == 0 and first['timings']['prompt_n'] == 2
    second = json.loads(request(server, 'POST', '/v1/chat/completions', {
        'messages': [{'role': 'user', 'content': 'continued'}], 'strata_lease': lease})[2])
    # Five prompt cells, four of them already committed by the first turn: S_DONE says so and the client is told.
    assert second['usage']['prompt_tokens'] == 5 and wire.seen[-1] == (1, 2, 11, 12, 3)
    assert second['usage']['prompt_tokens_details'] == {'cached_tokens': 4}
    assert second['timings']['cache_n'] == 4 and second['timings']['prompt_n'] == 1
    assert second['timings']['prompt_per_token_ms'] is not None
    _rate(1, second['timings']['prompt_ms'], second['timings']['prompt_per_second'])


def test_tokens_written_while_thinking_are_reported_as_reasoning_tokens(serving):
    server, wire = serving
    wire.tokens = [21, 22, 23, 24]
    wire.token_data.update({21: b'<think>one ', 22: b'two ', 23: b'three ', 24: b'</think>answer'})
    status, _, raw = request(server, 'POST', '/v1/chat/completions', payload(reasoning_effort='high', max_tokens=4))
    body = json.loads(raw)
    assert status == 200
    assert body['choices'][0]['message']['content'] == 'answer'
    assert body['choices'][0]['message']['reasoning_content'] == 'one two three '
    # serve counts thinking_n per generated token, on the parser's state as the token arrives (server.py:6766):
    # all four of these arrived while the parser was inside the thinking block, the fourth one closing it.
    assert body['usage']['completion_tokens'] == 4
    assert body['usage']['completion_tokens_details'] == {'reasoning_tokens': 4}


def test_a_run_that_wrote_no_token_reports_no_timings(serving):
    server, wire = serving
    wire.tokens, wire.token_data = [], {}
    status, _, raw = request(server, 'POST', '/v1/chat/completions', payload())
    body = json.loads(raw)
    assert status == 200 and body['usage']['completion_tokens'] == 0
    assert body['usage']['prompt_tokens_details'] == {'cached_tokens': 0}
    assert body['usage']['completion_tokens_details'] == {'reasoning_tokens': 0}
    # No first token means no cut between reading the prompt and writing an answer: nothing to report, not a zero.
    assert 'timings' not in body


@pytest.mark.parametrize('include_usage', [True, False])
def test_stream_carries_the_timings_and_the_details_whether_usage_is_split_out(serving, include_usage):
    server, wire = serving
    body = payload(stream=True, **({'stream_options': {'include_usage': True}} if include_usage else {}))
    status, _, raw = request(server, 'POST', '/v1/chat/completions', body)
    assert status == 200 and raw.endswith(b'data: [DONE]\n\n')
    events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith(b'data: {')]
    finish = [e for e in events if e['choices'] and e['choices'][0]['finish_reason']]
    assert len(finish) == 1
    # Open WebUI reads the speed off the stream: it rides the finish_reason chunk either way, as serve sends it.
    assert set(finish[0]['timings']) == TIMING_KEYS and finish[0]['timings']['predicted_n'] == 2
    if include_usage:
        tail = [e for e in events if e['choices'] == []]
        assert len(tail) == 1 and tail[0]['usage']['total_tokens'] == 4
        assert tail[0]['usage']['prompt_tokens_details'] == {'cached_tokens': 0}
        assert tail[0]['usage']['completion_tokens_details'] == {'reasoning_tokens': 0}
        assert finish[0]['usage'] is None      # the usage moved to its own chunk, the timings stayed
    else:
        assert finish[0]['usage']['prompt_tokens_details'] == {'cached_tokens': 0}
        assert finish[0]['usage']['completion_tokens_details'] == {'reasoning_tokens': 0}


# What a modern OpenAI SDK or coding agent puts on every request.  Each of these is type-checked here and then
# dropped, like `user`, `chat_id`, `session_id`, `message_id` and `metadata` already are: none of them changes what
# is rendered, sampled, or written by this lane.
_SDK_METADATA = {'store': False, 'service_tier': 'default', 'prompt_cache_key': 'pi-session-7',
                 'prompt_cache_retention': '24h', 'safety_identifier': 'user-42', 'verbosity': 'medium'}


def test_sdk_metadata_is_accepted_and_changes_nothing(serving):
    server, wire = serving
    plain = json.loads(request(server, 'POST', '/v1/chat/completions', payload())[2])
    tagged = json.loads(request(server, 'POST', '/v1/chat/completions', payload(**_SDK_METADATA))[2])
    for answer in (plain, tagged):
        answer.pop('id'), answer.pop('created'), answer.pop('timings', None)
    assert plain == tagged
    assert wire.seen == [(1, 2), (1, 2)]      # the same prompt reached the engine either way


def test_every_accepted_spelling_of_the_sdk_metadata_is_answered(serving):
    server, _ = serving
    spellings = [{name: None for name in _SDK_METADATA}, dict(_SDK_METADATA)]
    spellings += [{name: value} for name, value in _SDK_METADATA.items()]
    for body in spellings:
        assert request(server, 'POST', '/v1/chat/completions', payload(**body))[0] == 200, body


# The refusals are checked at the gate itself, which is where the type rule lives, and one of them is then followed
# through the HTTP handler to the status a client actually sees.
@pytest.mark.parametrize('name,value', [('store', 'false'), ('store', 1), ('store', 0), ('service_tier', 5),
                                        ('service_tier', ['default']), ('prompt_cache_key', {'k': 'v'}),
                                        ('prompt_cache_key', 7), ('prompt_cache_retention', 1),
                                        ('safety_identifier', ['user']), ('verbosity', 3), ('verbosity', ['low'])])
def test_sdk_metadata_of_the_wrong_type_is_named_as_unsupported(name, value):
    assert _unsupported_chat_fields(payload(**{name: value})) == {name}


def test_sdk_metadata_of_the_wrong_type_returns_http_400(serving):
    server, _ = serving
    assert request(server, 'POST', '/v1/chat/completions', payload(store='false'))[0] == 400
    assert request(server, 'POST', '/v1/chat/completions', payload(verbosity=3))[0] == 400


def test_the_fields_this_lane_cannot_do_are_still_refused(serving):
    """This lane has no reading for these: no per-token log probabilities or logits bias.
    `max_output_tokens` is named on purpose - serve's own route takes it as the Responses-style spelling of the output
    cap (server.py:9165, serve/responses.py:635) and this lane answers it 400, which is a difference to change by a
    decision rather than by accident."""
    server, _ = serving
    for name, value in (('logprobs', True), ('top_logprobs', 2), ('logit_bias', {'12': -1}),
                        ('frequency_penalty', 'high'), ('max_output_tokens', 64)):
        assert request(server, 'POST', '/v1/chat/completions', payload(**{name: value}))[0] == 400, name


def test_stream_options_takes_include_obfuscation_and_still_refuses_the_rest(serving):
    server, _ = serving
    ok = [payload(stream=True, stream_options={'include_usage': True, 'include_obfuscation': False}),
          payload(stream=True, stream_options={'include_obfuscation': True}),
          payload(stream=True, stream_options={'include_obfuscation': None}),
          payload(stream=True, stream_options={})]
    bad = [payload(stream=True, stream_options={'include_obfuscation': 'yes'}),
           payload(stream=True, stream_options={'include_obfuscation': 1}),
           payload(stream=True, stream_options={'include_obfuscated': True}),
           payload(stream=True, stream_options={'include_obfuscation': True, 'include_usage': 'yes'}),
           payload(stream_options={'include_usage': True})]      # include_usage still needs stream: true
    for body in ok:
        assert request(server, 'POST', '/v1/chat/completions', body)[0] == 200, body
    for body in bad:
        assert request(server, 'POST', '/v1/chat/completions', body)[0] == 400, body


def test_a_developer_message_reaches_the_template_as_the_system_message(serving):
    server, wire = serving
    for role in ('developer', 'system'):
        status, _ = request(server, 'POST', '/v1/chat/completions',
                            {'messages': [{'role': role, 'content': 'Be terse.'}, {'role': 'user', 'content': 'hi'}]})[:2]
        assert status == 200
    # Both spellings reach the renderer as the same canonical message, so a lease's history cannot tell them apart.
    assert wire.rendered_messages == [[{'role': 'system', 'content': 'Be terse.'}, {'role': 'user', 'content': 'hi'}],
                                      [{'role': 'system', 'content': 'Be terse.'}, {'role': 'user', 'content': 'hi'}]]
    assert wire.seen == [(1, 2), (1, 2)]


def test_tool_definitions_carry_strict_to_the_template_unchanged(serving):
    server, wire = serving
    tools = [{'type': 'function', 'function': {'name': 'weather', 'strict': True, 'description': 'lookup',
                                               'parameters': {'type': 'object', 'properties': {}}}},
             {'type': 'function', 'function': {'name': 'time', 'strict': False,
                                               'parameters': {'type': 'object', 'properties': {}}}}]
    status, _, raw = request(server, 'POST', '/v1/chat/completions', payload(tools=tools))
    assert status == 200
    # `strict` is part of the definition the client wrote, and this route hands the definition to the template as it
    # arrived - the way serve's own path does - rather than picking the flag out or refusing the tool for carrying it.
    assert wire.rendered_tools == [tools]
    assert wire.rendered_tools[0][0]['function']['strict'] is True
    assert wire.rendered_tools[0][1]['function']['strict'] is False


def test_the_output_ceiling_is_the_whole_owner_capacity(serving):
    server, wire = serving
    # MAX_OUTPUT_TOKENS is the owner's whole capacity, which is what upstream advertises for a context-bounded route
    # (Service.output_cap, server.py:5057-5066: "the room the context itself leaves").  The prompt's own cells come
    # off per request instead, by _fit_output below, so the advertised number needs no discount for a short prompt.
    assert MAX_OUTPUT_TOKENS == OWNER_CELLS == 262144 and _MAX_OUTPUT == MAX_OUTPUT_TOKENS
    for body in (payload(max_completion_tokens=MAX_OUTPUT_TOKENS), payload(max_tokens=MAX_OUTPUT_TOKENS),
                 payload(max_completion_tokens=200000), payload(options={'num_predict': MAX_OUTPUT_TOKENS})):
        assert request(server, 'POST', '/v1/chat/completions', body)[0] == 200, body
    # What the run was actually asked for: the two-cell prompt of this fixture leaves 262,142, and a cap that fits
    # (200,000) is sent exactly as the client wrote it.
    assert wire.max_new_asked == [OWNER_CELLS - 2, OWNER_CELLS - 2, 200000, OWNER_CELLS - 2]
    for body in (payload(max_completion_tokens=MAX_OUTPUT_TOKENS + 1), payload(max_tokens=MAX_OUTPUT_TOKENS + 1),
                 payload(options={'num_predict': MAX_OUTPUT_TOKENS + 1})):
        assert request(server, 'POST', '/v1/chat/completions', body)[0] == 400, body
    # The advertised limit says the same number the route enforces.
    assert json.loads(request(server, 'GET', '/v1/models')[2])['data'][0]['limit']['output'] == MAX_OUTPUT_TOKENS


# Upstream's fit_max_tokens rule (server.py:6195-6214, on unless --no-fit-max-tokens): a request whose prompt fits is
# answered with the ask shortened to the room left, and only a prompt that leaves no room at all is refused.  The
# wire's hard invariant is untouched - Client.run (orin_shared_wire.py:349) and the batch lane's own check
# (orin_shared_mtp_wire.py:310) still refuse prompt + max_new > OWNER_CELLS - this only stops the route from sending
# a run the wire would throw away.
def test_a_cap_bigger_than_the_room_is_shortened_not_refused():
    prompt = list(range(70000))          # built once: this is a 70,000-cell prompt, not a small one
    server, wire, lifecycle, thread = _serve(False, prompt_of=lambda messages: prompt)
    try:
        status, _, raw = request(server, 'POST', '/v1/chat/completions', payload(max_completion_tokens=200000))
        assert status == 200 and json.loads(raw)['choices'][0]['message']['content'] == 'hello'
        # 70,000 prompt cells in a 262,144-cell owner leave 192,144: that is what the run was asked for.
        assert wire.max_new_asked == [192144] == [OWNER_CELLS - 70000]
        # A cap that already fits is sent as written: shortening only happens when it has to.
        assert request(server, 'POST', '/v1/chat/completions', payload(max_completion_tokens=1000))[0] == 200
        assert wire.max_new_asked == [192144, 1000]
    finally:
        server.shutdown(); server.server_close(); lifecycle.close(); thread.join()


def test_the_last_token_of_an_owner_is_still_its_room():
    """No CTX_SLACK here.  Upstream keeps 8 because `strata --serve` rejects prompt + max_new + 8 > context
    (server_parts/base.py:221); this engine checks prompt + max_new <= capacity exactly
    (program/orin_shared_serve.hpp:308), so a slack would only take back a token the owner has."""
    prompt = list(range(OWNER_CELLS - 1))
    server, wire, lifecycle, thread = _serve(False, prompt_of=lambda messages: prompt)
    try:
        assert request(server, 'POST', '/v1/chat/completions', payload(max_completion_tokens=200000))[0] == 200
        assert wire.max_new_asked == [1]
    finally:
        server.shutdown(); server.server_close(); lifecycle.close(); thread.join()


def test_a_prompt_that_fills_the_owner_is_refused_not_truncated():
    prompt = list(range(OWNER_CELLS))
    server, wire, lifecycle, thread = _serve(False, prompt_of=lambda messages: prompt)
    try:
        for cap in (1, 256, 200000, MAX_OUTPUT_TOKENS):
            assert request(server, 'POST', '/v1/chat/completions', payload(max_completion_tokens=cap))[0] == 413, cap
        assert wire.seen == [] and wire.max_new_asked == []      # no run was made: there is nothing to answer with
    finally:
        server.shutdown(); server.server_close(); lifecycle.close(); thread.join()


def test_the_batch_route_stops_at_the_same_output_ceiling():
    class BatchLifecycle:
        def run_batch(self, requests, *, timeout, cancel):
            return [{'lease': None, 'epoch': None, 'prompt': len(item['prompt']), 'reused': 0, 'generated': 1,
                     'occupied': len(item['prompt']) + 1, 'tokens': [11], 'submitted_prompt': item['prompt']}
                    for item in requests]

    handler = create_handler(BatchLifecycle(), model='test-model', render_prompt=lambda messages: [1, 2],
                             token_bytes=lambda token: b'hello', api_key='secret')
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        def batch(**extra):
            return {'requests': [{'messages': [{'role': 'user', 'content': 'hi'}], **extra}]}

        assert request(server, 'POST', '/v1/orin/batch', batch(max_completion_tokens=MAX_OUTPUT_TOKENS))[0] == 200
        assert request(server, 'POST', '/v1/orin/batch', batch(max_tokens=MAX_OUTPUT_TOKENS))[0] == 200
        assert request(server, 'POST', '/v1/orin/batch?beta=true', batch(max_tokens=8))[0] == 200
        assert request(server, 'POST', '/v1/orin/batch', batch(max_completion_tokens=MAX_OUTPUT_TOKENS + 1))[0] == 400
        assert request(server, 'POST', '/v1/orin/batch', batch(max_tokens=0))[0] == 400
        # One output limit per request, whichever name the client used.
        assert request(server, 'POST', '/v1/orin/batch',
                       batch(max_tokens=8, max_completion_tokens=8))[0] == 400
    finally:
        server.shutdown(); server.server_close(); thread.join()


def test_the_batch_route_shortens_a_cap_the_owner_cannot_hold():
    """The same fit as the serial route, decided per item: a batch request is shortened to its own room, and only a
    prompt that leaves no room at all is refused."""
    class BatchLifecycle:
        def __init__(self):
            self.asked = []

        def run_batch(self, requests, *, timeout, cancel):
            self.asked.append([item['max_new'] for item in requests])
            return [{'lease': None, 'epoch': None, 'prompt': len(item['prompt']), 'reused': 0, 'generated': 1,
                     'occupied': len(item['prompt']) + 1, 'tokens': [11], 'submitted_prompt': item['prompt']}
                    for item in requests]

    def serve_with(prompt):
        life = BatchLifecycle()
        handler = create_handler(life, model='test-model', render_prompt=lambda messages: list(prompt),
                                 token_bytes=lambda token: b'hello', api_key='secret')
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, life, thread

    long_prompt = list(range(120000))      # built once: 120,000 cells per prompt, and two requests
    server, life, thread = serve_with(long_prompt)
    try:
        status, _, raw = request(server, 'POST', '/v1/orin/batch',
                                 {'requests': [{'messages': [{'role': 'user', 'content': 'hi'}],
                                                'max_completion_tokens': 200000}]})
        assert status == 200 and json.loads(raw)['usage']['completion_tokens'] == 1
        assert life.asked == [[OWNER_CELLS - 120000]]         # shortened to the 142,144 cells its prompt left
        assert request(server, 'POST', '/v1/orin/batch',
                       {'requests': [{'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 4096}]})[0] == 200
        assert life.asked[-1] == [4096]                       # a cap that fits is sent as written
    finally:
        server.shutdown(); server.server_close(); thread.join()

    full, full_life, full_thread = serve_with(list(range(OWNER_CELLS)))
    try:
        assert request(full, 'POST', '/v1/orin/batch',
                       {'requests': [{'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 1}]})[0] == 413
        assert full_life.asked == []                          # no batch was made: the prompt fills its owner
    finally:
        full.shutdown(); full.server_close(); full_thread.join()


# The [strata] progress and completion lines this route writes, in serve's wording (server.py:6407-6425, 7136-7138).
# The stand-in wire answers in microseconds, so the rate lines are the ones the RATE_MIN_SPAN_S floor produces and
# the done line says "no speed": a clock younger than the floor says nothing, and this lane's engine reports no
# decode milliseconds on the wire.

def _logged_serving():
    """A route whose progress lines land in a list, stepped at every event instead of once a second."""
    lines = []
    wire = FakeWire()
    lifecycle = Lifecycle(wire, io_timeout=.5)
    handler = create_handler(lifecycle, model="test-model",
                             render_prompt=lambda messages, **kw: [1, 2],
                             token_bytes=lambda t: wire.token_data[t], eos_ids={12},
                             api_key="secret", request_timeout=2, body_limit=2048, sampling=False,
                             progress_out=lines.append, progress_every_s=0.0)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, wire, lifecycle, lines, thread


@pytest.fixture
def serving_logged():
    server, wire, lifecycle, lines, thread = _logged_serving()
    yield server, wire, lines
    server.shutdown()
    server.server_close()
    lifecycle.close()
    thread.join()


def test_progress_and_done_lines_are_serve_wording(serving_logged):
    server, wire, lines = serving_logged
    assert request(server, 'POST', '/v1/chat/completions', payload(max_tokens=256))[0] == 200
    assert lines == ['[strata] reading the prompt: 2 tokens, 0 s so far',
                     '[strata] answering: 1 of max 256 tokens, 4.0 tok/s, 0 s',
                     '[strata] answering: 2 of max 256 tokens, 8.0 tok/s, 0 s',
                     '[strata] done: 2 tokens in 0 s (no speed) (stop, cancel=False)']


def test_progress_lines_count_every_generated_token_the_engine_sent(serving_logged):
    # The stop token is a generated token: serve counts it (its n rises before the stop check, server.py:6749-6760),
    # and S_DONE's number is the same count the body reports.
    server, wire, lines = serving_logged
    wire.tokens = [11, 11, 11, 12]
    wire.token_data[11] = b'a'
    assert request(server, 'POST', '/v1/chat/completions', payload(max_tokens=256))[0] == 200
    assert lines[-1] == '[strata] done: 4 tokens in 0 s (no speed) (stop, cancel=False)'
    assert lines[-2] == '[strata] answering: 4 of max 256 tokens, 16.0 tok/s, 0 s'


def test_progress_names_the_cap_the_run_was_actually_given(serving_logged):
    # A cap that does not fit is shortened before the run (the route's fit), and the line names the shortened cap.
    server, wire, lines = serving_logged
    assert request(server, 'POST', '/v1/chat/completions', payload(max_tokens=MAX_OUTPUT_TOKENS))[0] == 200
    assert wire.max_new_asked == [OWNER_CELLS - 2]      # the two prompt cells come off the cap the route was asked for
    assert any(f' of max {OWNER_CELLS - 2} tokens,' in line for line in lines)
    assert not any(f'{MAX_OUTPUT_TOKENS}' in line for line in lines)


def test_progress_phases_follow_thinking_then_answering(serving_logged):
    server, wire, lines = serving_logged
    wire.tokens = [11, 13, 14, 12]
    wire.token_data.update({11: b'<th', 13: b'ink>deep thought</think>\n', 14: b'answer'})
    assert request(server, 'POST', '/v1/chat/completions', payload(max_tokens=256, reasoning_effort='low'))[0] == 200
    phases = [line.split(':')[0].removeprefix('[strata] ') for line in lines if ' of max ' in line]
    assert phases == ['thinking', 'thinking', 'answering', 'answering']
    assert lines[-1] == '[strata] done: 4 tokens in 0 s (no speed) (stop, cancel=False)'


def test_progress_phases_follow_a_tool_call_and_its_completion(serving_logged):
    server, wire, lines = serving_logged
    wire.tokens = [11, 13, 14, 12]
    wire.token_data.update({11: b'<tool_ca', 13: b'll>\n<function=weather>\n<parameter=city>\n',
                            14: b'Paris\n</parameter>\n</function>\n</tool_call>'})
    tools = [{'type': 'function', 'function': {'name': 'weather', 'parameters': {
        'type': 'object', 'properties': {'city': {'type': 'string'}}}}}]
    assert request(server, 'POST', '/v1/chat/completions', payload(max_tokens=256, tools=tools))[0] == 200
    phases = [line.split(':')[0].removeprefix('[strata] ') for line in lines if ' of max ' in line]
    # This route builds the parser without stream_tools, so a call is named by the parser's state while it is being
    # written and the name is never invented from the request's tool list.  The completed call is reported by the
    # run's final flush, after the last token's line, so it shows in the done line's finish rather than as a phase
    # line of its own - upstream has the same shape for a call that lands on the last token (server.py:6773-6780).
    assert phases == ['answering', 'writing a tool call', 'writing a tool call', 'writing a tool call']
    assert lines[-1] == '[strata] done: 4 tokens in 0 s (no speed) (tool_calls, cancel=False)'


def test_a_cancelled_run_logs_its_done_line(serving_logged):
    server, wire, lines = serving_logged
    wire.next_gate = threading.Event()
    conn = http.client.HTTPConnection(*server.server_address, timeout=4)
    try:
        conn.request('POST', '/v1/chat/completions', json.dumps(payload(max_tokens=256, stream=True)),
                     {'Authorization': 'Bearer secret'})
        reply = conn.getresponse()
        assert reply.status == 200 and wire.entered.wait(1)
        sock = reply.fp.raw._sock
        sock.shutdown(socket.SHUT_RDWR)
        reply.close()
        time.sleep(.12)                     # the bounded 50 ms watcher sees the EOF
        wire.next_gate.set()
        assert wire.cancelled.wait(1)
    finally:
        wire.next_gate.set()
        conn.close()
    assert any(line.startswith('[strata] done: ') and line.endswith('(cancel, cancel=True)') for line in lines), lines


def test_progress_lines_come_once_per_second_on_the_serving_clock():
    from server_parts.orin_shared_http import _Progress, _PROGRESS_EVERY_S
    assert _PROGRESS_EVERY_S == 1.0                       # serve's own every=1.0 (server.py:6407)
    steps = iter([0.0, 0.4, 0.9, 2.0, 2.2, 3.4, 4.6, 6.0])
    lines = []
    p = _Progress(12345, 512, out=lines.append, clock=lambda: next(steps))
    p.tick(0)                                              # 0.4 s in: too early for a line
    p.tick(0)                                              # 0.9 s in: still too early
    assert lines == []
    p.tick(0)                                              # 2.0 s in: the reading line, comma-grouped
    assert lines == ['[strata] reading the prompt: 12,345 tokens, 2 s so far']
    p.tick(0)                                              # 2.2 s in: under a second since the last line
    assert len(lines) == 1
    p.first()                                              # the first generated token, 3.4 s in
    p.event('content')                                     # serve's mapping: the model is answering now
    p.tick(7)                                              # 4.6 s in: 7 tokens over 1.2 s of decode
    p.tick(9)                                              # 6.0 s in: 9 tokens over 2.6 s of decode
    assert lines[1:] == ['[strata] answering: 7 of max 512 tokens, 5.8 tok/s, 5 s',
                         '[strata] answering: 9 of max 512 tokens, 3.5 tok/s, 6 s']
    assert all(not line.startswith('[strata] done:') for line in lines)


def test_done_line_says_no_speed_for_a_span_the_floor_cannot_measure():
    from server_parts.orin_shared_http import _Progress
    lines = []
    p = _Progress(10, 512, out=lines.append, clock=lambda: 5.0)
    p.first()
    p.done(1, 'stop', False)
    assert lines == ['[strata] done: 1 tokens in 0 s (no speed) (stop, cancel=False)']
    lines.clear()
    p2 = _Progress(10, 512, out=lines.append, clock=iter([0.0, 1.0, 4.0]).__next__)
    p2.first()                                             # the first token, 1 s in
    p2.done(30, 'length', True)                            # 30 tokens, last one 4 s in: 30 over 3.0 s
    assert lines == ['[strata] done: 30 tokens in 4 s (10.0 tok/s) (length, cancel=True)']


def test_progress_phases_are_serve_event_mapping():
    from server_parts.orin_shared_http import _Progress
    lines = []
    steps = iter([0.0, 1.2, 2.4, 3.6, 4.8, 6.0])           # every step is 1.2 s apart, decode included
    p = _Progress(10, 512, every=0.0, out=lines.append, clock=steps.__next__)
    p.first()                                              # a token is out, so a line names a phase
    p.event('reasoning')
    p.tick(1)
    p.event('content')
    p.tick(2)
    p.event('tool_start', 'weather')                       # serve's named form, from the parser's streaming view
    p.tick(3)
    p.event('tool_call', 'weather')
    p.tick(4)
    assert lines == ['[strata] thinking: 1 of max 512 tokens, 0.8 tok/s, 2 s',
                     '[strata] answering: 2 of max 512 tokens, 0.8 tok/s, 4 s',
                     '[strata] writing a tool call: weather: 3 of max 512 tokens, 0.8 tok/s, 5 s',
                     '[strata] tool call complete: 4 of max 512 tokens, 0.8 tok/s, 6 s']


def test_progress_lines_never_carry_prompt_reply_or_keys(serving_logged):
    server, wire, lines = serving_logged
    assert request(server, 'POST', '/v1/chat/completions',
                   payload(max_tokens=256, messages=[{'role': 'user', 'content': 'a secret question'}]))[0] == 200
    joined = '\n'.join(lines)
    assert 'secret' not in joined and 'hello' not in joined and 'hi' not in joined
    assert all(line.startswith('[strata] ') for line in lines)


# --------------------------------------------------------------------------------- the read routes (dashboard parity)

def _read_route(*, cors_origins=(), api_key='secret', chat_template='template {{ . }}'):
    """The route with its record wired the way the bootstrap wires it, on a stand-in wire."""
    wire = FakeWire()
    lifecycle = Lifecycle(wire, io_timeout=.5)
    handler = create_handler(lifecycle, model='test-model', render_prompt=lambda messages: [1, 2],
                             token_bytes=lambda token: wire.token_data[token], eos_ids={12}, api_key=api_key,
                             request_timeout=2, body_limit=4096, cors_origins=cors_origins, family='qwen4',
                             chat_template=chat_template, chat_template_caps={'tools': True})
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, wire, lifecycle, handler, thread


@pytest.fixture
def reading():
    server, wire, lifecycle, handler, thread = _read_route()
    yield server, wire, handler.metrics
    server.shutdown()
    server.server_close()
    lifecycle.close()
    thread.join()
    handler.metrics.close()


def get(server, path, auth=True, **headers):
    return request(server, 'GET', path, auth=auth, headers=headers)


def json_get(server, path, **headers):
    status, raw_headers, raw = get(server, path, **headers)
    return status, json.loads(raw)


def test_metrics_answer_from_the_route_s_own_record(reading):
    server, wire, metrics = reading
    from server_parts.orin_shared_metrics import SLOT_LIMIT
    before = metrics.metrics()
    assert before['live']['state'] == 'idle' and before['requests'] == []
    assert set(before) == {'engine', 'live', 'requests', 'conversation_cache', 'requests_kept', 'totals',
                           'hardware', 'hardware_static', 'history', 'time', 'dialects', 'structured_output'}
    assert request(server, 'POST', '/v1/chat/completions', payload(max_tokens=8))[0] == 200

    status, body = json_get(server, '/metrics')
    assert status == 200
    assert body['engine'] == {'model': 'test-model', 'max_context': OWNER_CELLS, 'images': False, 'loaded': True,
                              'gen': None, 'prefill_position': False, 'output_cap': MAX_OUTPUT_TOKENS,
                              'owners_held': 0, 'owners_limit': SLOT_LIMIT}
    totals = body['totals']
    assert totals['requests'] == 1 and totals['prompt_tokens'] == 2 and totals['output_tokens'] == 2
    assert totals['reused'] == 0 and totals['drafts_offered'] == 0 and totals['drafts_accepted'] == 0
    # both spans are this process's own clock, in milliseconds; on a stand-in wire the tokens land in the same
    # instant a real engine would take milliseconds over, so only their sum is a fact here
    assert totals['prompt_ms'] >= 0 and totals['decode_ms'] >= 0 and totals['prompt_ms'] + totals['decode_ms'] > 0
    one = body['requests'][0]
    assert one['finish'] == 'stop' and one['reasoning_tokens'] == 0 and one['prompt_read'] == 2
    assert one['first_engine_token_s'] is not None and one['id'].startswith('chatcmpl-')
    # This route measured a decode span and this time it reached the record: it used to be looked for under a name
    # request_timings never writes (decode_ms, not predicted_ms) and came back missing.
    assert one['decode_ms'] is not None and one['decode_ms'] >= 0.0
    assert one['decode_tok_s'] is None or one['decode_tok_s'] > 0
    assert one['first_engine_token_s'] is not None
    assert one['drafts_offered'] is None
    assert body['conversation_cache'] == {'enabled': False, 'budget_mib': None, 'slots': None, 'requests': 1,
                                          'requests_reused': 0, 'reused_tokens': 0, 'prompt_tokens': 2,
                                          'last_reused': 0, 'last_prompt': 2}
    assert body['hardware'] == {} and body['hardware_static'] == {} and body['history'] == {}
    assert body['requests_kept'] == 1 and body['live']['phase'] is None


def test_jetson_sysfs_telemetry_on_read_routes(reading, tmp_path, monkeypatch):
    from serve import telemetry
    from unittest import mock
    def put(path, text):
        p = tmp_path / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    put('devices/platform/17000000.gpu/load', '375')
    put('class/thermal/thermal_zone0/type', 'gpu-thermal')
    put('class/thermal/thermal_zone0/temp', '51000')
    put('class/hwmon/hwmon0/name', 'ina3221')
    put('class/hwmon/hwmon0/in1_label', 'VDD_GPU_SOC')
    put('class/hwmon/hwmon0/power1_input', '4200000')
    gpu = telemetry._Jetson(sysfs=str(tmp_path))
    tel = telemetry.Telemetry.__new__(telemetry.Telemetry)
    tel.gpu, tel.gpus = gpu, [(0, gpu)]
    tel.ps, tel.extra, tel._disk_prev = None, None, None
    tel.fallback = mock.Mock(cpu=lambda: None, ram=lambda: (None, None))
    sample = tel.sample()
    server, _, metrics = reading
    metrics.telemetry_on = True
    metrics._telemetry = mock.Mock(snapshot=lambda: {'now': sample, 'history': {},
                                                     'static': {'gpu_name': gpu.name()}})
    _, body = json_get(server, '/metrics')
    assert (body['hardware']['gpu_util'], body['hardware']['gpu_temp'], body['hardware']['gpu_power']) == (37.5, 51, 4.2)
    _, status = json_get(server, '/v1/status')
    assert (status['machine']['gpu']['util_pct'], status['machine']['gpu']['temp_c'],
            status['machine']['gpu']['power_w']) == (37.5, 51, 4.2)
    # The llama.cpp route has never exposed hardware; the alternate Prometheus format does.
    text = get(server, '/metrics/prometheus')[2].decode()
    assert 'llamacpp:requests_processing' in text and 'strata:gpu_util' not in text
    text = get(server, '/metrics?format=prometheus')[2].decode()
    assert 'strata:gpu_util' in text and '37.5' in text


def test_metrics_report_the_run_while_it_is_on_the_wire(reading):
    server, wire, metrics = reading
    wire.next_gate = threading.Event()
    done = threading.Thread(target=lambda: request(server, 'POST', '/v1/chat/completions', payload(stream=True)),
                            daemon=True)
    done.start()
    try:
        assert wire.entered.wait(2)                       # one token out, the run held on the wire
        status, body = json_get(server, '/metrics')
        live = body['live']
        assert status == 200 and live['state'] == 'generating' and live['running'] == 1
        assert live['phase'] == 'answering' and live['generated'] == 1 and live['prompt_tokens'] == 2
        assert live['max_tokens'] == OWNER_CELLS - 2 and live['queued'] == 0   # the room this 2-cell prompt leaves
        assert live['prompt_read'] is None and live['prefill_tok_s_mean'] is None
        assert live['reused'] is None                     # DONE has not arrived yet
        assert [row['state'] for row in live['slots']] == ['idle'] * 4   # stand-in leases name no slot
        assert all(row['held'] is False for row in live['slots'])
        assert live['outside_slots'] == 0
        _, status_body = json_get(server, '/status')
        assert status_body['busy'] is True and status_body['phase'] == 'answering' and status_body['generated'] == 1
        assert 'started' not in status_body and 'first_token' not in status_body
        _, v1 = json_get(server, '/v1/status')
        assert v1['activity']['in_flight'] == 1 and v1['loaded'] is True
    finally:
        wire.next_gate.set()
    done.join(4)
    assert metrics.metrics()['live']['state'] == 'idle'
    assert metrics.metrics()['totals']['requests'] == 1


def test_metrics_text_and_prometheus_routes_serve_s_own_formats(reading):
    from serve import prometheus
    server, wire, metrics = reading
    assert request(server, 'POST', '/v1/chat/completions', payload(max_tokens=8))[0] == 200
    status, headers, raw = get(server, '/metrics', **{'Accept': 'text/plain'})
    text = raw.decode()
    assert status == 200 and headers['Content-Type'] == prometheus.CONTENT_TYPE
    assert text.startswith('# HELP vllm:num_requests_running')
    assert 'vllm:request_success_total{model_name="test-model"} 1' in text
    assert 'vllm:e2e_request_latency_seconds_count{model_name="test-model"} 1' in text
    assert 'strata:totals_prompt_seconds_total{model_name="test-model"}' in text
    assert 'strata:live_state{model_name="test-model",state="idle"} 1' in text
    status, headers, raw = get(server, '/metrics?format=prometheus')
    assert status == 200 and headers['Content-Type'] == prometheus.CONTENT_TYPE
    assert raw.decode().startswith('# HELP vllm:num_requests_running')
    status, headers, raw = get(server, '/metrics')       # the Monitor tab's JSON is unchanged
    assert status == 200 and headers['Content-Type'] == 'application/json'
    assert json.loads(raw)['totals']['requests'] == 1
    status, headers, raw = get(server, '/metrics?requests=all')
    assert len(json.loads(raw)['requests']) == 1
    status, headers, raw = get(server, '/metrics/prometheus')
    text = raw.decode()
    assert status == 200 and headers['Content-Type'] == prometheus.CONTENT_TYPE
    assert 'llamacpp:prompt_tokens_total 2' in text and 'llamacpp:tokens_predicted_total 2' in text
    assert 'llamacpp:requests_processing 0' in text and 'llamacpp:requests_deferred 0' in text
    assert 'strata:requests_total 1' in text and 'strata:drafts_offered_total 0' in text
    assert 'strata:conversation_cache' not in text       # no cache log to poll on this lane
    # the two throughput gauges are averages over the window between two scrapes
    assert 'llamacpp:prompt_tokens_seconds' in text
    assert 'llamacpp:prompt_tokens_seconds 0' in get(server, '/metrics/prometheus')[2].decode()


def test_status_v1_status_and_telemetry_routes(reading):
    server, wire, metrics = reading
    status, body = json_get(server, '/status')
    assert status == 200 and body == {'busy': False, 'queued': 0}
    status, body = json_get(server, '/v1/status')
    assert status == 200
    assert body['service'] == 'strata' and body['model'] == 'test-model' and body['loaded'] is True
    assert body['auto_load'] is False and body['vram'] == {'elastic': False}
    assert body['concurrency'] == {'serving': 1, 'requested': 1, 'owners': 4, 'owners_held': 0}
    assert body['dialects'] == ['/v1/chat/completions', '/v1/messages', '/v1/responses']
    assert body['structured_output'] == {'formats': ['json_object', 'json_schema'], 'method': 'prompt_and_validate',
                                         'constrained_decoding': False, 'stream_buffered': True,
                                         'schema_validation': 'jsonschema_if_available_else_object_only'}
    assert body['vision'] == {'enabled': False, 'available': False, 'error': None}
    assert body['machine']['gpu'] is None and body['machine']['ram'] is None
    assert body['last_timings'] is None and body['activity']['last_request_at'] is None
    status, body = json_get(server, '/v1/telemetry')
    assert status == 200 and body['schema_version'] == 1 and body['source'] == 'orin-shared-v1'
    assert body['work']['slots_requested'] == 4 and body['work']['max_queue'] is None
    assert body['model']['id'] == 'test-model' and body['model']['context'] == OWNER_CELLS
    assert body['rates']['prefill_tok_s'] is None
    assert body['instance']['server'] == 'strata'


def test_props_slots_health_and_model_routes(reading):
    from server_parts.orin_shared_wire import SAMPLING_DEFAULTS
    server, wire, metrics = reading
    status, props = json_get(server, '/props')
    assert status == 200
    assert props['default_generation_settings']['n_ctx'] == OWNER_CELLS
    params = props['default_generation_settings']['params']
    assert params['temperature'] == SAMPLING_DEFAULTS['temperature'] and params['top_k'] == 0
    assert params['repeat_penalty'] == SAMPLING_DEFAULTS['penalty_repeat']
    assert params['penalty_last_n'] == SAMPLING_DEFAULTS['penalty_last_n']
    assert params['n_predict'] == MAX_OUTPUT_TOKENS
    assert props['total_slots'] == 4 and props['model_alias'] == 'test-model'
    assert props['chat_template'] == 'template {{ . }}' and props['chat_template_caps'] == {'tools': True}
    assert props['modalities'] == {'vision': False} and props['models_autoload'] is False
    assert props['is_sleeping'] is False and 'build_info' not in props
    assert get(server, '/props?model=other-model')[0] == 404
    assert get(server, '/props?model=test-model')[0] == 200

    status, slots = json_get(server, '/slots')
    assert status == 200 and [row['id'] for row in slots] == [0, 1, 2, 3]
    assert all(row['n_ctx'] == OWNER_CELLS and row['is_processing'] is False and row['n_prompt_tokens'] == 0
               and row['held'] is False and row['generation'] is None for row in slots)

    status, health = json_get(server, '/api/health')
    assert status == 200 and health == {'status': 'ok', 'max_context': OWNER_CELLS, 'model': 'test-model',
                                        'family': 'qwen4', 'images': False, 'api_key': True,
                                        'image_generation': False, 'loaded': True, 'service': 'strata'}
    status, health = json_get(server, '/health')
    assert status == 200 and health == {'status': 'ready'}

    for path in ('/v1/models', '/models'):
        status, body = json_get(server, path)
        assert status == 200 and body['object'] == 'list' and len(body['data']) == 1
        model = body['data'][0]
        assert model['id'] == 'test-model' and model['max_model_len'] == OWNER_CELLS
        assert model['limit'] == {'context': OWNER_CELLS, 'output': MAX_OUTPUT_TOKENS}
        assert model['meta']['llamaswap']['max_output_tokens'] == MAX_OUTPUT_TOKENS
        assert model['status'] == {'value': 'loaded'}
    status, model = json_get(server, '/v1/models/test-model')
    assert status == 200 and model['id'] == 'test-model'
    status, model = json_get(server, '/models/test-model')
    assert status == 200 and model['id'] == 'test-model'
    status, body = json_get(server, '/v1/models/nope')
    assert status == 404 and body['error']['code'] == 'model_not_found' and body['error']['param'] == 'model'


def test_every_read_route_is_gated_on_the_key(reading):
    server, wire, metrics = reading
    for path in ('/metrics', '/metrics/prometheus', '/status', '/v1/status', '/v1/telemetry', '/props', '/slots',
                 '/api/health', '/models', '/v1/models', '/v1/models/test-model', '/health', '/ready', '/v1/health'):
        assert get(server, path, auth=False)[0] == 401, path
    # a CORS preflight carries no credentials (server.py:7888), so it is answered without a key - and with no data
    conn = http.client.HTTPConnection(*server.server_address, timeout=4)
    conn.request('OPTIONS', '/v1/chat/completions', None, {'Origin': 'https://ui.example'})
    reply = conn.getresponse()
    body = reply.read()
    conn.close()
    assert reply.status == 204 and body == b'' and reply.headers['Content-Length'] == '0'
    assert 'Access-Control-Allow-Origin' not in reply.headers       # nothing listed, nothing allowed


def test_cors_headers_follow_serve_s_rule_only_for_a_listed_origin_on_an_api_path():
    wire = FakeWire()
    lifecycle = Lifecycle(wire, io_timeout=.5)
    handler = create_handler(lifecycle, model='test-model', render_prompt=lambda m: [1, 2],
                             token_bytes=lambda token: b'x', eos_ids={12}, api_key='secret', request_timeout=2,
                             cors_origins=('https://ui.example',))
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, headers, _ = get(server, '/v1/models', **{'Origin': 'https://ui.example'})
        assert status == 200 and headers['Access-Control-Allow-Origin'] == 'https://ui.example'
        assert headers['Vary'] == 'Origin' and headers['Access-Control-Max-Age'] == '600'
        assert headers['Access-Control-Allow-Methods'] == 'GET, POST, OPTIONS'
        assert 'Authorization' in headers['Access-Control-Allow-Headers']
        # an origin that is not listed gets no CORS header, and a non-API path never gets one
        assert 'Access-Control-Allow-Origin' not in get(server, '/v1/models',
                                                        **{'Origin': 'https://other.example'})[1]
        assert 'Access-Control-Allow-Origin' not in get(server, '/props', **{'Origin': 'https://ui.example'})[1]
        conn = http.client.HTTPConnection(*server.server_address, timeout=4)
        conn.request('OPTIONS', '/v1/chat/completions', None, {'Origin': 'https://ui.example',
                                                               'Access-Control-Request-Headers': 'X-Test'})
        reply = conn.getresponse()
        reply.read()
        assert reply.status == 204 and reply.headers['Access-Control-Allow-Origin'] == 'https://ui.example'
        assert reply.headers['Access-Control-Allow-Headers'] == 'X-Test'
        conn.close()
        # a POST reply carries the same headers, and a chat request still needs its key
        status, headers, _ = request(server, 'POST', '/v1/chat/completions', payload(),
                                     headers={'Origin': 'https://ui.example'})
        assert status == 200 and headers['Access-Control-Allow-Origin'] == 'https://ui.example'
    finally:
        server.shutdown()
        server.server_close()
        lifecycle.close()
        thread.join()
    handler.metrics.close()


def test_a_refused_run_is_not_a_finished_request_and_a_cancelled_one_is(reading):
    server, wire, metrics = reading
    wire.capacity_refusal = True
    assert request(server, 'POST', '/v1/chat/completions', payload())[0] == 413
    wire.capacity_refusal = False
    totals = metrics.metrics()['totals']
    assert totals['requests'] == 0 and totals['refusals'] == 1 and totals['prompt_tokens'] == 0
    assert metrics.metrics()['requests'] == [] and metrics.metrics()['live']['state'] == 'idle'
    # A request the route turned away before it asked for a run leaves no record either.
    assert request(server, 'POST', '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'hi'}],
                                                            'response_format': {'type': 'invalid'}})[0] == 400
    assert metrics.metrics()['totals']['requests'] == 0 and metrics.metrics()['live']['state'] == 'idle'

    # A run the client dropped: the watcher cancels it and the record says so, once.
    wire.next_gate = threading.Event()
    conn = http.client.HTTPConnection(*server.server_address, timeout=4)
    try:
        conn.request('POST', '/v1/chat/completions', json.dumps(payload(stream=True)),
                     {'Authorization': 'Bearer secret'})
        reply = conn.getresponse()
        assert reply.status == 200 and wire.entered.wait(2)
        reply.fp.raw._sock.shutdown(socket.SHUT_RDWR)
        reply.close()
        time.sleep(.12)                      # the 50 ms watcher sees the EOF
        wire.next_gate.set()
        assert wire.cancelled.wait(2)
    finally:
        wire.next_gate.set()
        conn.close()
    history = metrics.metrics()['requests']
    assert len(history) == 1 and history[0]['finish'] == 'cancel'
    totals = metrics.metrics()['totals']
    assert totals['cancels'] == 1 and totals['requests'] == 1 and totals['prompt_tokens'] == 2
    assert metrics.metrics()['live']['state'] == 'idle' and not wire.live


def test_the_record_and_the_progress_lines_describe_the_same_run(reading, tmp_path):
    lines = []
    wire = FakeWire()
    lifecycle = Lifecycle(wire, io_timeout=.5)
    handler = create_handler(lifecycle, model='test-model', render_prompt=lambda m: [1, 2],
                             token_bytes=lambda token: wire.token_data[token], eos_ids={12}, api_key='secret',
                             request_timeout=2, progress_every_s=0.0, progress_out=lines.append)
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert request(server, 'POST', '/v1/chat/completions', payload(max_tokens=8))[0] == 200
        record = handler.metrics.metrics()['requests'][0]
        assert record['finish'] == 'stop' and record['output_tokens'] == 2 and record['prompt_tokens'] == 2
        assert record['finish'] in lines[-1]                                  # the done line names the same finish
        assert record['reasoning_tokens'] == 0 and record['reused'] == 0
        assert handler.metrics.metrics()['totals']['requests'] == 1
    finally:
        server.shutdown()
        server.server_close()
        lifecycle.close()
        thread.join()
    handler.metrics.close()


def test_a_closed_engine_is_reported_by_the_read_routes():
    wire = FakeWire()
    lifecycle = Lifecycle(wire, io_timeout=.5)
    handler = create_handler(lifecycle, model='test-model', render_prompt=lambda m: [1, 2],
                             token_bytes=lambda token: b'x', eos_ids={12}, api_key='secret', request_timeout=2,
                             ready=lambda: False)
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert get(server, '/health')[0] == 503 and get(server, '/ready')[0] == 503
        assert json_get(server, '/v1/models')[1]['data'] == [] and json_get(server, '/models')[1]['data'] == []
        assert get(server, '/slots')[2] == b'[]'
        assert json_get(server, '/v1/status')[1]['loaded'] is False
        assert json_get(server, '/api/health')[1]['loaded'] is False
        assert json_get(server, '/metrics')[1]['live']['state'] == 'unloaded'
        assert json_get(server, '/metrics')[1]['engine']['loaded'] is False
        assert json_get(server, '/props')[1]['is_sleeping'] is True
        assert 'strata:model_loaded 0' in get(server, '/metrics/prometheus')[2].decode()
    finally:
        server.shutdown()
        server.server_close()
        lifecycle.close()
        thread.join()
    handler.metrics.close()


def test_query_strings_do_not_change_which_route_answers(reading):
    server, wire, metrics = reading
    assert get(server, '/v1/models?x=1')[0] == 200
    assert get(server, '/metrics?x=1')[0] == 200
    assert get(server, '/v1/models/')[0] == 200
    assert json_get(server, '/v1/models/test-model?x=1')[1]['id'] == 'test-model'
    assert get(server, '/nope?x=1')[0] == 404
    assert get(server, '/metrics/prometheus?x=1')[0] == 200
    assert request(server, 'POST', '/v1/chat/completions?beta=true', payload())[0] == 200
    status, _, raw = request(server, 'POST', '/v1/orin/leases?x=1', {})
    assert status == 201
    lease = json.loads(raw)['lease']
    status, _, raw = request(server, 'POST', '/v1/orin/leases/reset?x=1', {'lease': lease})
    assert status == 200
    lease = json.loads(raw)['lease']
    assert request(server, 'POST', '/v1/orin/leases/drop?x=1', {'lease': lease})[0] == 200


# ------------------------------------------------- the cap a request gets when it names none, and the fit

def test_a_request_that_names_no_output_cap_is_given_the_room_the_owner_has():
    # serve's rule (server.py:5056-5064, 6195-6205): the cap is what the context leaves after the prompt, applied per
    # request.  Naming one shortens it; nothing here caps a turn at a number nobody chose.
    wire = FakeWire()
    lifecycle = Lifecycle(wire, io_timeout=.5)
    handler = create_handler(lifecycle, model='test-model', render_prompt=lambda messages: [1, 2],
                             token_bytes=lambda token: wire.token_data[token], eos_ids={12}, api_key='secret',
                             request_timeout=2, body_limit=4096)
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert request(server, 'POST', '/v1/chat/completions', payload())[0] == 200
        assert wire.max_new_asked == [OWNER_CELLS - 2]
        _, _, raw = request(server, 'POST', '/v1/chat/completions', payload())
        # A cap this wide is no promise of a long answer: the model stopped at one token and that is the reply.
        assert json.loads(raw)['choices'][0]['message']['content'] == 'hello'      # token 12 is the end token
        assert json.loads(raw)['choices'][0]['finish_reason'] == 'stop'
        assert request(server, 'POST', '/v1/chat/completions', payload(max_tokens=4096))[0] == 200
        assert wire.max_new_asked[-1] == 4096
        assert request(server, 'POST', '/v1/chat/completions',
                       {'messages': [{'role': 'user', 'content': 'hi'}],
                        'options': {'num_predict': 128}})[0] == 200
        assert wire.max_new_asked[-1] == 128
        assert handler.metrics.metrics()['live']['max_tokens'] is None       # the run is over; no live cap
        assert handler.metrics.metrics()['totals']['requests'] == 4
    finally:
        server.shutdown()
        server.server_close()
        lifecycle.close()
        thread.join()
    handler.metrics.close()


def test_a_long_prompt_shortens_the_cap_it_did_not_name():
    # 70,000 cells of prompt in a 262,144-cell owner: the fit is what stops the engine's own capacity check from
    # refusing the whole request.
    wire = FakeWire()
    lifecycle = Lifecycle(wire, io_timeout=.5)
    handler = create_handler(lifecycle, model='test-model', render_prompt=lambda messages: [1] * 70000,
                             token_bytes=lambda token: wire.token_data[token], eos_ids={12}, api_key='secret',
                             request_timeout=2, body_limit=4096)
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert request(server, 'POST', '/v1/chat/completions', payload())[0] == 200
        assert wire.max_new_asked == [OWNER_CELLS - 70000]
        assert request(server, 'POST', '/v1/chat/completions', payload(max_tokens=OWNER_CELLS - 69999))[0] == 200
        assert wire.max_new_asked[-1] == OWNER_CELLS - 70000                 # the cap asked for did not fit either
    finally:
        server.shutdown()
        server.server_close()
        lifecycle.close()
        thread.join()
    handler.metrics.close()


def test_a_batch_item_that_names_no_cap_is_fitted_the_same_way():
    class BatchLifecycle:
        def __init__(self):
            self.asked = []

        def run_batch(self, requests, *, timeout, cancel):
            self.asked.append([item['max_new'] for item in requests])
            return [{'lease': None, 'epoch': None, 'prompt': len(item['prompt']), 'reused': 0, 'generated': 1,
                     'occupied': len(item['prompt']) + 1, 'tokens': [11], 'submitted_prompt': item['prompt']}
                    for item in requests]

    life = BatchLifecycle()
    handler = create_handler(life, model='test-model', render_prompt=lambda messages: [1] * 120000,
                             token_bytes=lambda token: b'hello', eos_ids={12}, api_key='secret', request_timeout=2)
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        body = {'requests': [{'messages': [{'role': 'user', 'content': 'one'}]},
                            {'messages': [{'role': 'user', 'content': 'two'}], 'max_tokens': 4096}]}
        status, _, raw = request(server, 'POST', '/v1/orin/batch', body)
        assert status == 200 and json.loads(raw)['usage']['completion_tokens'] == 2   # one token for each of the two items
        # The item that named nothing got the room its own 120,000-cell prompt left; the item that named 4,096 kept
        # what it asked for because it fit.
        assert life.asked == [[OWNER_CELLS - 120000, 4096]]
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


# ------------------------------------------------- a prompt read in progress, and what it can honestly say

class PrefillRun:
    """A run that stays in its prompt read: S_POLL events keep arriving and no token comes until the gate opens.
    This is the state the board's engine spends most of a long prompt in, and the only state in which a reading
    position means anything."""

    def __init__(self, wire, lease, prompt):
        self.wire, self.lease, self.prompt, self.i = wire, lease, list(prompt), 0
        self.started = time.perf_counter()

    def event(self, timeout):
        return Event('poll')

    def respond(self, action, timeout):
        if action == 'cancel':
            self.wire.cancelled.set()
            return Event('cancelled')
        if not self.wire.prefill_gate.is_set():
            time.sleep(.002)                       # the engine is busy; this stand-in should not spin
            return Event('poll')
        if self.i >= len(self.wire.tokens):
            return self.done()
        token = self.wire.tokens[self.i]
        self.i += 1
        return Event('token', token=token)

    def done(self):
        return Event('done', prompt=len(self.prompt), reused=self.wire.reused_cells, generated=self.i)


class SlottedLease:
    """The board's shape of a conversation owner: the wire handle the lifecycle keeps carries the slot it sits on and
    the generation of the owner on it (orin_shared_wire.Lease), which is what lets a commit name a run."""

    def __init__(self, slot, generation):
        self.slot, self.generation = slot, generation


class PrefillWire(FakeWire):
    def __init__(self):
        super().__init__()
        self.prefill_gate = threading.Event()
        self.reused_cells = 600

    def new(self, timeout):
        lease = SlottedLease(1, 4)                 # slot 1, owner generation 4
        self.live.add(lease)
        return lease

    def run(self, lease, prompt, max_new, timeout, sampling=None):
        if lease not in self.live:
            raise Refused('stale')
        self.max_new_asked.append(max_new)
        return PrefillRun(self, lease, prompt)


def test_a_run_held_in_its_prompt_read_reports_where_the_read_got_to():
    lines = []
    wire = PrefillWire()
    lifecycle = Lifecycle(wire, io_timeout=.5)
    handler = create_handler(lifecycle, model='test-model', render_prompt=lambda messages: [1] * 3000,
                             token_bytes=lambda token: wire.token_data[token], eos_ids={12}, api_key='secret',
                             request_timeout=2, body_limit=4096, progress_every_s=0.0, progress_out=lines.append)
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        done = threading.Thread(target=lambda: request(server, 'POST', '/v1/chat/completions',
                                                        payload(max_tokens=64, stream=True)), daemon=True)
        done.start()
        try:
            metrics = handler.metrics
            live = json_get(server, '/metrics')[1]['live']
            while live['state'] != 'reading':
                time.sleep(.01)
                live = json_get(server, '/metrics')[1]['live']
            assert live['prompt_read'] is None and live['prompt_total'] == 3000   # nothing has named a position yet
            assert live['reused'] is None and live['prefill_tok_s_mean'] is None
            assert metrics.metrics()['engine']['prefill_position'] is False

            # The engine's own line, applied as the drain applies it: the owner held 600 cells and now holds 1,624.
            assert metrics.prefill_commit(slot=1, generation=4, old_cells=600, cells=1624) is True
            live = json_get(server, '/metrics')[1]['live']
            assert live['prompt_read'] == 1624 and live['prompt_total'] == 3000 and live['reused'] == 600
            assert metrics.metrics()['engine']['prefill_position'] is True
            # The slot row this run sits on carries the same reading position the live card shows, and it is named as
            # reading with the owner's generation.  A slot holding nothing reports no position at all.
            assert [row['prompt_read'] for row in live['slots']] == [None, 1624, None, None]
            assert [row['state'] for row in live['slots']] == ['idle', 'reading', 'idle', 'idle']
            assert live['slots'][1]['generation'] == 4 and live['slots'][1]['prompt_tokens'] == 3000
            assert live['slots'][1]['held_tokens'] == 0        # DONE has not brought the new record in yet
            assert live['outside_slots'] == 0                  # this run is attributed to an owner, not outside them

            _, v1 = json_get(server, '/v1/status')
            assert v1['activity']['in_flight'] == 1
            _, _, prom = get(server, '/metrics/prometheus')
            # What llama.cpp's own dashboard reads while a request is on the wire.  There is no prompt-read gauge to
            # claim here: the totals counters only move with a finished run, and inventing a live one would be a number
            # this lane has no span for.
            assert 'llamacpp:requests_processing 1' in prom.decode()
            assert 'llamacpp:requests_deferred 0' in prom.decode()
            _, telem = json_get(server, '/v1/telemetry')
            assert telem['rates']['answer_tok_s'] is None               # nothing has been generated yet
            assert telem['rates']['prefill_tok_s'] is None      # one commit names no span to divide it by
            wire.prefill_gate.set()
        finally:
            wire.prefill_gate.set()
        done.join(4)
        assert lines and lines[0].startswith('[strata] reading the prompt:')
        assert any('1,624 of 3,000' in line for line in lines), lines
        record = handler.metrics.metrics()['requests'][0]
        assert record['prompt_tokens'] == 3000 and record['reused'] == 600
        assert record['prompt_read'] == 1624 and record['prompt_total'] == 3000
    finally:
        wire.prefill_gate.set()
        server.shutdown()
        server.server_close()
        lifecycle.close()
        thread.join()
    handler.metrics.close()


def test_the_reading_line_uses_the_position_the_engine_named_and_its_fallback_before_it():
    from server_parts.orin_shared_http import _Progress
    from server_parts.orin_shared_metrics import OrinMetrics
    metrics = OrinMetrics(model='test-model', context=OWNER_CELLS, output_cap=MAX_OUTPUT_TOKENS, clock=lambda: 100.0)
    row = metrics.begin(prompt_tokens=12345, max_new=512)
    class Clock:
        def __init__(self):
            self.at = 1000.0

        def __call__(self):
            return self.at

        def advance(self, seconds):
            self.at += seconds

    clock = Clock()
    lines = []
    progress = _Progress(12345, 512, every=0.0, out=lines.append, clock=clock, row=row, metrics=metrics)
    clock.advance(2.0)
    progress.tick(0)                       # no commit yet: serve's fallback form (server.py:6418)
    assert lines == ['[strata] reading the prompt: 12,345 tokens, 2 s so far']
    assert metrics.prefill_commit(slot=2, generation=9, old_cells=500, cells=4096) is True
    clock.advance(3.0)
    progress.tick(0)
    assert lines[1] == '[strata] reading the prompt: 4,096 of 12,345 tokens, 5 s so far'
    assert metrics.prefill_commit(slot=2, generation=9, old_cells=4096, cells=12345) is True
    clock.advance(3.0)
    progress.tick(0)
    assert lines[2].startswith('[strata] reading the prompt: 12,345 of 12,345 tokens,')
    assert all('12345' not in line for line in lines)       # grouped, never a raw count of a raw prompt
    metrics.close()


def test_a_finished_run_records_the_decode_span_it_measured():
    # Each token is delivered through a token_bytes call that takes a measurable slice of the route's clock, so the
    # span between the first token and DONE is a real number and the rate built from it is a real number.
    wire = FakeWire()
    wire.tokens = [11] * 24 + [12]
    wire.token_data = {11: b'x', 12: b''}
    lifecycle = Lifecycle(wire, io_timeout=.5)
    def token_bytes(token):
        time.sleep(.001)
        return wire.token_data[token]
    handler = create_handler(lifecycle, model='test-model', render_prompt=lambda messages: [1] * 1200,
                             token_bytes=token_bytes, eos_ids={12}, api_key='secret', request_timeout=4)
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert request(server, 'POST', '/v1/chat/completions', payload(max_tokens=64))[0] == 200
        metrics = handler.metrics
        one = metrics.metrics()['requests'][0]
        assert one['output_tokens'] == 25 and one['finish'] == 'stop'
        assert one['decode_ms'] is not None and one['decode_ms'] > 0
        assert one['decode_tok_s'] == pytest.approx(25 / (one['decode_ms'] / 1000.0), rel=1e-2)
        assert one['prompt_ms'] is not None and one['prompt_ms'] >= 0
        totals = metrics.metrics()['totals']
        assert totals['decode_ms'] == pytest.approx(one['decode_ms'], abs=.05)
        assert totals['decode_ms'] > 0 and totals['prompt_ms'] >= 0
        # llama.cpp's own throughput counter, which stayed 0.0 while this route mislaid the span
        text = get(server, '/metrics/prometheus')[2].decode()
        gauge = [line for line in text.splitlines() if line.startswith('llamacpp:tokens_predicted_seconds_total')]
        assert gauge and float(gauge[0].split()[-1]) > 0
        _, v1 = json_get(server, '/v1/status')
        assert v1['last_timings']['predicted_n'] == 25 and v1['last_timings']['predicted_ms'] == one['decode_ms']
        assert v1['last_timings']['prompt_n'] == 1200
        # The finished record is what the telemetry's recent-request rows read, so the span shows up there too.
        assert metrics.telemetry_view()['recent'][0]['decode_ms'] == one['decode_ms']
    finally:
        server.shutdown()
        server.server_close()
        lifecycle.close()
        thread.join()
    handler.metrics.close()


# The opt-in prefix cache for requests that name no strata_lease: what a stateless turn reuses, and what it can
# never see.  FakeWire already holds the engine's own rule - a run is refused `prefix` unless its prompt extends what
# that owner committed - so whether a cached owner can serve a turn is decided by the engine stand-in, not here.

# Each of these conversations starts with 70 cells no other one uses, so the cache cannot confuse them; the turns
# that share a conversation share those cells, and the one that does not shares only them.
_OFFSETS = {'a': 1000, 'one': 2000, 'two': 3000, 'three': 4000, 'four': 5000}


def _long_turns(messages):
    """Renders the way a client re-sends a conversation: the same prefix every turn, plus what this turn adds."""
    last = messages[-1]['content']
    if last == 'b':
        return [1000 + i for i in range(1, 71)] + [11, 12, 5]      # the answer came back: this turn extends its owner
    if last == 'c':
        return [1000 + i for i in range(1, 71)] + [21, 22]        # 70 shared cells, then a history that is not his
    offset = _OFFSETS[last]
    return [offset + i for i in range(1, 71)]


@pytest.fixture
def serving_prefix():
    server, wire, lifecycle, thread = _serve(False, prompt_of=_long_turns, prefix_cache=True)
    yield server, wire, lifecycle
    server.shutdown()
    server.server_close()
    lifecycle.close()
    thread.join()


_TURN_1 = [{"role": "user", "content": "a"}]
_TURN_2 = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "hello!"}, {"role": "user", "content": "b"}]
_TRIMMED = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "edited"}, {"role": "user", "content": "c"}]


def _chat(server, messages, max_tokens=2):
    status, headers, raw = request(server, "POST", "/v1/chat/completions",
                                   {"model": "test-model", "messages": messages, "max_tokens": max_tokens})
    return status, json.loads(raw), raw


def test_a_stateless_turn_reuses_the_owner_the_previous_stateless_turn_left_its_conversation_on(serving_prefix):
    server, wire, lifecycle = serving_prefix
    status, first, _ = _chat(server, _TURN_1)
    assert status == 200 and first["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    assert first["usage"]["prompt_tokens"] == 70 and wire.next == 1 and wire.live == {1}   # held when the turn ends
    status, second, _ = _chat(server, _TURN_2)
    assert status == 200
    # The engine's own reused field: every cell this owner had already committed, and no owner created for this turn.
    assert second["usage"]["prompt_tokens_details"]["cached_tokens"] == 72      # every cell that owner had committed
    assert second["usage"]["prompt_tokens"] == 73 and wire.next == 1 and wire.live == {1}
    assert wire.seen[-1] == tuple(1000 + i for i in range(1, 71)) + (11, 12, 5)   # what this caller rendered


def test_a_stateless_turn_that_stops_short_of_the_cached_owner_gets_a_fresh_one_and_a_two_hundred(serving_prefix):
    server, wire, lifecycle = serving_prefix
    assert _chat(server, _TURN_1)[0] == 200                    # 70 cells read, 2 written
    assert _chat(server, _TURN_2)[0] == 200                    # the owner holding them is reused
    held = wire.next
    status, body, _ = _chat(server, _TRIMMED)                  # 70 shared cells, then a history that is not his
    assert status == 200 and body["usage"]["prompt_tokens"] == 72
    assert wire.next == held + 1 and len(wire.live) == held    # a fresh owner took the place of the one that could not
    assert body["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    assert body["choices"][0]["finish_reason"] == "stop"


def test_the_prefix_cache_leaks_nothing_to_a_client_and_a_cache_key_is_not_a_lease(serving_prefix):
    server, wire, lifecycle = serving_prefix
    _, _, raw_first = _chat(server, _TURN_1)
    _, _, raw_second = _chat(server, _TURN_2)
    keys = [key.encode() for key in lifecycle._cache]
    assert keys and all(key not in raw for key in keys for raw in (raw_first, raw_second))
    status, headers, raw = request(server, "GET", "/slots")
    assert status == 200 and all(key not in raw for key in keys) and b"strata_lease" not in raw
    assert all(not any(key in bytes(v, "utf-8") for key in keys) for v in headers.values())
    # A cache key is not a lease: naming one as a lease is the 404 an unknown lease always was, and the cached
    # owner it names is still there to serve the next turn of its conversation.
    status, _, _ = _chat(server, _TRIMMED)                     # the diverging turn replaces one owner with another
    borrowed = next(iter(lifecycle._cache))
    dropped = request(server, "POST", "/v1/orin/leases/drop", {"lease": borrowed})
    assert dropped[0] == 404 and borrowed in lifecycle._cache  # refused as a lease, and still cached as an owner


def test_a_named_lease_makes_room_for_itself_out_of_the_prefix_cache_before_it_ever_reports_no_slots(serving_prefix):
    server, wire, lifecycle = serving_prefix
    for content in ("one", "two", "three", "four"):
        assert _chat(server, [{"role": "user", "content": content}], max_tokens=1)[0] == 200
    assert len(lifecycle._cache) == 4 and len(wire.live) == 4  # four conversations, four owners, none running
    status, _, raw = request(server, "POST", "/v1/orin/leases", {})
    assert status == 201 and json.loads(raw).get("lease")
    assert len(wire.live) == 4                                 # one cached owner left to make room for it
    assert len(lifecycle._cache) == 3
    assert _chat(server, _TRIMMED, max_tokens=1)[0] == 200     # and a stateless turn is still answered


def test_without_the_prefix_cache_every_stateless_turn_still_owns_and_gives_back_its_slot(serving):
    server, wire = serving
    assert _chat(server, _TURN_1)[0] == 200
    assert wire.live == set() and wire.next == 1
    assert _chat(server, _TURN_2)[0] == 200
    assert wire.live == set() and wire.next == 2
