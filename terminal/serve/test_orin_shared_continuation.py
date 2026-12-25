"""Retained-token continuation: real HTTP, real chat template, real tokenizer.

The model's template trims assistant content, and the ids an engine committed need
not be the ids a re-render of the returned text produces. These tests cover what this
server may then submit for the SAME lease, and what it must refuse instead of guessing.
"""
import http.client
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
import string
import sys
import threading

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))

from server_parts.orin_shared_bootstrap import continuation_composer, make_renderers
from server_parts.orin_shared_http import create_handler
from server_parts.orin_shared_lifecycle import Lifecycle
from server_parts.orin_shared_wire import OWNER_CELLS, MAX_OUTPUT_TOKENS, Event, Refused
from serve.frontend import ChatTemplate, literal_tags
from serve.server_parts.end_tokens import end_token_ids
from strata_tokenizer import Tokenizer

TEMPLATE = Path(__file__).resolve().parent / 'chat_template.jinja'
SPECIALS = ['<|im_start|>', '<|im_end|>', '<|endoftext|>', '<think>', '</think>']
PLAIN = list(string.ascii_lowercase) + list(string.digits) + ['C', '\u010a', '\u0120', 'ye', 'yes', 'next']
TYPES = [3, 3, 3, 4, 4] + [1] * len(PLAIN)
SPACE, NEWLINE, EOS = 43, 42, 1  # '\u0120' (space), '\u010a' (newline), '<|im_end|>'
YES_IDS = [29, 9, 23]  # 'y', 'e', 's' as the engine may have committed them


class Engine:
    """Protocol-faithful owner stand-in: exact-prefix preflight, committed = prompt + emitted ids."""

    def __init__(self, script):
        self.script, self.live, self.seen = list(script), set(), []
        self.max_new_seen = []          # what each run was actually given, after this process fitted it
        self.committed, self.active = {}, 0
        self.overlap, self.cancelled = False, threading.Event()
        self._lease, self._lock = 0, threading.Lock()

    def new(self, timeout):
        self._lease += 1
        self.live.add(self._lease)
        return self._lease

    def drop(self, lease, timeout):
        self.live.remove(lease)
        self.committed.pop(lease, None)

    def run(self, lease, prompt, max_new, timeout):
        if lease not in self.live:
            raise Refused('stale')
        old = self.committed.get(lease, [])
        if prompt[:len(old)] != old:
            raise Refused('prefix')
        if len(prompt) + max_new > OWNER_CELLS:
            raise Refused('capacity')
        self.seen.append((lease, tuple(prompt)))
        self.max_new_seen.append(max_new)
        return EngineRun(self, lease, list(prompt), max_new, self.script)

    def quit(self, timeout):
        pass

    def close(self):
        pass


class EngineRun:
    def __init__(self, engine, lease, prompt, max_new, script):
        self.engine, self.lease, self.prompt, self.max_new = engine, lease, prompt, max_new
        self.reused = len(engine.committed.get(lease, []))
        self.emitted = script[:max_new]
        self.polls, self.polls_needed, self.i = 0, (1 if self.reused == len(prompt) else 2), 0
        with engine._lock:
            engine.active += 1
            engine.overlap |= engine.active > 1

    def _finish(self):
        self.engine.committed[self.lease] = self.prompt + self.emitted[:self.i]
        with self.engine._lock:
            self.engine.active -= 1
        return Event('done', prompt=len(self.prompt), reused=self.reused, generated=self.i,
                     occupied=len(self.prompt) + self.i)

    def event(self, timeout):
        return self._step()

    def respond(self, action, timeout):
        if action == 'cancel':
            self.engine.drop(self.lease, timeout)
            with self.engine._lock:
                self.engine.active -= 1
            self.engine.cancelled.set()
            return Event('cancelled')
        return self._step()

    def _step(self):
        if self.polls < self.polls_needed:
            self.polls += 1
            return Event('poll')
        if self.i < len(self.emitted):
            token = self.emitted[self.i]
            self.i += 1
            return Event('token', token=token)
        return self._finish()


def serving_case(engine):
    tok = tokenizer()
    assert (tok.tokens[SPACE], tok.tokens[NEWLINE], tok.tokens[EOS]) == ('\u0120', '\u010a', '<|im_end|>')
    assert [tok.ids[c] for c in 'yes'] == YES_IDS and tok.ids['yes'] not in YES_IDS
    template = ChatTemplate(TEMPLATE)
    render_text, render_prompt = make_renderers(tok, template, literal_tags(tok.control_tokens))
    ends = frozenset(end_token_ids(tok))
    lifecycle = Lifecycle(engine, io_timeout=.5)
    handler = create_handler(lifecycle, model='orin-test', render_prompt=render_prompt,
                             token_bytes=tok.token_bytes, eos_ids=ends, api_key='secret',
                             request_timeout=2, body_limit=65536,
                             continuation=continuation_composer(tok, render_text, ends))
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, engine, lifecycle, tok, render_prompt
    finally:
        server.shutdown()
        server.server_close()
        lifecycle.close()
        thread.join()


def tokenizer():
    return Tokenizer(SPECIALS + PLAIN, ['y e', 'ye s'], token_types=TYPES,
                     special_ids={'<|im_start|>': 0, '<|im_end|>': EOS, '<|endoftext|>': 2,
                                  'tokenizer.ggml.eos_token_id': EOS})


@pytest.fixture
def trimmed_answer():
    """The engine answers ' yes ' (space-delimited ids) and then the end token."""
    yield from serving_case(Engine([SPACE, 29, 9, 23, SPACE, EOS]))


@pytest.fixture
def split_answer():
    """The engine answers ' yes' with four ids; a re-render of ' yes' merges 'yes'."""
    yield from serving_case(Engine([SPACE] + YES_IDS + [EOS]))


def request(server, path, value):
    conn = http.client.HTTPConnection(*server.server_address, timeout=4)
    body = json.dumps(value).encode()
    conn.request('POST', path, body, {'Authorization': 'Bearer secret', 'Content-Length': str(len(body))})
    response = conn.getresponse()
    raw, status, headers = response.read(), response.status, response.headers
    conn.close()
    return status, headers, raw


def chat(server, messages, lease=None, **extra):
    value = {'model': 'orin-test', 'messages': messages, **extra}
    if lease is not None:
        value['strata_lease'] = lease
    return request(server, '/v1/chat/completions', value)


def new_lease(server):
    return json.loads(request(server, '/v1/orin/leases', {})[2])['lease']


def content_of(raw):
    return json.loads(raw)['choices'][0]['message']['content']


def owner_of(lifecycle, lease):
    """The engine-side owner this opaque lease stands for (internal view, test only)."""
    return lifecycle._owners[lease]


GREET = [{'role': 'user', 'content': 'hi'}]


def test_trimmed_answer_continuation_keeps_committed_ids(trimmed_answer):
    server, engine, lifecycle, tok, render_prompt = trimmed_answer
    lease = new_lease(server)
    owner = owner_of(lifecycle, lease)
    status, _, reply = chat(server, GREET, lease)
    assert status == 200 and content_of(reply) == ' yes '
    prompt_one, committed = list(engine.seen[0][1]), list(engine.committed[owner])
    assert committed == prompt_one + [SPACE, 29, 9, 23, SPACE, EOS]

    messages = GREET + [{'role': 'assistant', 'content': ' yes '}, {'role': 'user', 'content': 'next'}]
    plain = render_prompt(messages)
    assert plain[:len(committed)] != committed, 'the fixture no longer shows the trimming problem'

    status, _, reply = chat(server, messages, lease)
    assert status == 200
    seen = list(engine.seen[1][1])
    assert seen[:len(committed)] == committed and seen != plain
    assert seen[len(committed)] == NEWLINE, 'the committed end token must not be doubled'
    assert json.loads(reply)['usage']['prompt_tokens'] == len(seen)
    assert engine.committed[owner][:len(committed)] == committed
    assert lifecycle.retained_ids(lease) == engine.committed[owner]  # bookkeeping matches the owner


def test_developer_is_rendered_as_system_by_real_template(trimmed_answer):
    server, engine, _, _, render_prompt = trimmed_answer
    messages = [{'role': 'developer', 'content': [{'type': 'input_text', 'text': 'hi'}], 'name': 'webui'},
                {'role': 'user', 'content': 'next'}]
    expected = render_prompt([{'role': 'system', 'content': 'hi'}, {'role': 'user', 'content': 'next'}])
    assert chat(server, messages)[0] == 200
    assert list(engine.seen[0][1]) == expected


def test_normalized_webui_history_reuses_only_the_exact_committed_prefix(trimmed_answer):
    server, engine, lifecycle, _, _ = trimmed_answer
    lease = new_lease(server)
    owner = owner_of(lifecycle, lease)
    first = [{'role': 'user', 'content': [{'type': 'text', 'text': 'h'},
                                          {'type': 'input_text', 'text': 'i'}], 'images': [], 'name': 'webui'}]
    assert chat(server, first, lease)[0] == 200
    committed = list(engine.committed[owner])
    messages = GREET + [{'role': 'assistant', 'content': ' yes ', 'reasoning_content': 'ignored', 'tool_calls': []},
                        {'role': 'user', 'content': [{'type': 'text', 'text': 'next'}]}]
    assert chat(server, messages, lease)[0] == 200
    assert list(engine.seen[1][1])[:len(committed)] == committed
    edited = [{'role': 'user', 'content': 'no'}] + messages[1:]
    assert chat(server, edited, lease)[0] == 409
    assert len(engine.seen) == 2


def test_generated_ids_that_retokenize_differently_are_kept(split_answer):
    server, engine, lifecycle, tok, render_prompt = split_answer
    lease = new_lease(server)
    owner = owner_of(lifecycle, lease)
    assert chat(server, GREET, lease)[0] == 200
    prompt_one, committed = list(engine.seen[0][1]), list(engine.committed[owner])
    assert committed[len(prompt_one):] == [SPACE] + YES_IDS + [EOS]

    messages = GREET + [{'role': 'assistant', 'content': ' yes'}, {'role': 'user', 'content': 'more'}]
    plain = render_prompt(messages)
    assert plain[:len(prompt_one)] == prompt_one and plain[len(prompt_one)] == tok.ids['yes']
    assert committed[len(prompt_one):len(committed) - 1] == [SPACE] + YES_IDS

    status, _, _ = chat(server, messages, lease)
    assert status == 200
    seen = list(engine.seen[1][1])
    assert seen[:len(committed)] == committed and seen[len(prompt_one):len(committed) - 1] == [SPACE] + YES_IDS


def test_edited_assistant_text_is_refused_and_the_lease_survives(trimmed_answer):
    server, engine, lifecycle, tok, _ = trimmed_answer
    lease = new_lease(server)
    owner = owner_of(lifecycle, lease)
    assert chat(server, GREET, lease)[0] == 200
    prompt_one, committed = list(engine.seen[0][1]), list(engine.committed[owner])

    edited = GREET + [{'role': 'assistant', 'content': 'no'}, {'role': 'user', 'content': 'next'}]
    status, headers, raw = chat(server, edited, lease, stream=True)
    assert status == 409 and headers['Content-Type'] == 'application/json' and b'data:' not in raw
    assert len(engine.seen) == 1 and engine.seen[-1] == (owner, tuple(prompt_one)), \
        'no run was submitted for the edited history'

    faithful = GREET + [{'role': 'assistant', 'content': ' yes '}, {'role': 'user', 'content': 'next'}]
    assert chat(server, faithful, lease)[0] == 200


def test_an_empty_answer_is_not_guessed(trimmed_answer):
    server, engine, lifecycle, tok, _ = trimmed_answer
    engine.script = [EOS]
    lease = new_lease(server)
    status, _, reply = chat(server, GREET, lease)
    assert status == 200 and content_of(reply) == ''
    messages = GREET + [{'role': 'assistant', 'content': ''}, {'role': 'user', 'content': 'next'}]
    assert chat(server, messages, lease)[0] == 409  # the template drops that turn; nothing bridges it


def test_extra_user_turns_are_composed_from_the_owners_own_ids(trimmed_answer):
    server, engine, lifecycle, tok, render_prompt = trimmed_answer
    lease = new_lease(server)
    owner = owner_of(lifecycle, lease)
    assert chat(server, GREET, lease)[0] == 200
    committed = list(engine.committed[owner])
    messages = GREET + [{'role': 'assistant', 'content': ' yes '}, {'role': 'user', 'content': 'next'},
                        {'role': 'user', 'content': 'again'}]
    assert chat(server, messages, lease)[0] == 200
    assert list(engine.seen[1][1])[:len(committed)] == committed
    too_many = messages + [{'role': 'user', 'content': 'x'}] * 8
    assert chat(server, too_many, lease)[0] == 409  # beyond the supported tail: nothing is composed


@pytest.fixture
def two_owners():
    yield from serving_case(Engine([SPACE, 29, 9, 23, SPACE, EOS]))


def test_an_unpaired_surrogate_is_refused_before_any_run(trimmed_answer):
    server, engine, lifecycle, tok, _ = trimmed_answer
    lease = new_lease(server)
    owner = owner_of(lifecycle, lease)
    assert chat(server, GREET, lease)[0] == 200
    odd = [{'role': 'user', 'content': 'hi \ud800'}]
    status, headers, raw = chat(server, odd, lease, stream=True)
    assert status == 400 and headers['Content-Type'] == 'application/json' and b'data:' not in raw
    assert len(engine.seen) == 1 and engine.seen[0][0] == owner  # nothing was submitted, the lease is intact
    faithful = GREET + [{'role': 'assistant', 'content': ' yes '}, {'role': 'user', 'content': 'next'}]
    assert chat(server, faithful, lease)[0] == 200


def test_one_lease_never_borrows_another_owners_history(two_owners):
    server, engine, lifecycle, tok, _ = two_owners
    a, b = new_lease(server), new_lease(server)
    a_owner, b_owner = owner_of(lifecycle, a), owner_of(lifecycle, b)
    assert chat(server, GREET, a)[0] == 200
    engine.script = [29, tok.ids['o'], tok.ids['o'], tok.ids['o'], EOS]
    assert chat(server, GREET, b)[0] == 200
    own_a = [{'role': 'assistant', 'content': ' yes '}, {'role': 'user', 'content': 'next'}]
    own_b = [{'role': 'assistant', 'content': 'yooo'}, {'role': 'user', 'content': 'next'}]
    assert chat(server, GREET + own_a, a)[0] == 200
    assert chat(server, GREET + own_b, b)[0] == 200
    assert chat(server, GREET + own_b, a)[0] == 409
    assert chat(server, GREET + own_a, b)[0] == 409
    assert not engine.overlap and lifecycle.retained_ids(a) == engine.committed[a_owner]
    assert lifecycle.retained_ids(b) == engine.committed[b_owner]
    assert request(server, '/v1/orin/leases/drop', {'lease': a})[0] == 200
    assert lifecycle.retained_ids(a) is None and a_owner not in engine.committed


def test_delayed_http_retention_cannot_publish_over_new_same_lease_run():
    engine = Engine([])
    for server, engine, lifecycle, tok, _ in serving_case(engine):
        lease = new_lease(server)
        owner = owner_of(lifecycle, lease)
        first_waiting, release_first = threading.Event(), threading.Event()
        second_waiting, release_second = threading.Event(), threading.Event()
        original_retain = lifecycle.retain
        calls = []
        lock = threading.Lock()

        def delayed_retain(*args, **kwargs):
            with lock:
                calls.append(kwargs['epoch'])
                first = len(calls) == 1
            waiting, release = ((first_waiting, release_first) if first
                                else (second_waiting, release_second))
            waiting.set()
            assert release.wait(3)
            return original_retain(*args, **kwargs)

        lifecycle.retain = delayed_retain
        replies = []
        first = threading.Thread(target=lambda: replies.append(chat(server, GREET, lease)))
        second = None
        try:
            first.start()
            assert first_waiting.wait(2)
            engine.script = [29, EOS]
            second = threading.Thread(target=lambda: replies.append(chat(server, GREET, lease)))
            second.start()
            assert second_waiting.wait(2)
            assert lifecycle.retained_ids(lease) is None
            release_second.set()
            second.join(2)
            assert not second.is_alive()
            committed = list(engine.committed[owner])
            assert lifecycle.retained_ids(lease) == committed
            release_first.set()
            first.join(2)
            assert not first.is_alive()
            assert len(replies) == 2 and all(reply[0] == 200 for reply in replies)
            assert lifecycle.retained_ids(lease) == committed
            assert calls[0] is not calls[1]
        finally:
            release_first.set(); release_second.set()
            first.join(2)
            if second is not None:
                second.join(2)


def test_a_reused_prefix_longer_than_the_rendered_prompt_shortens_the_cap(trimmed_answer):
    """The cap is fitted against the room the engine's prompt leaves, not the room the route could see.

    A lease re-sends its owner's committed ids, and after a trimmed answer that prefix is longer than the prompt the
    route rendered.  A request that names no cap - or names one larger than this owner's room - is answered with the
    cap shortened to that room.  It used to be refused with 413 by the engine's own capacity check, for no reason
    anyone chose.
    """
    server, engine, lifecycle, tok, render_prompt = trimmed_answer
    lease = new_lease(server)
    owner = owner_of(lifecycle, lease)
    assert chat(server, GREET, lease)[0] == 200
    prompt_one, committed = list(engine.seen[0][1]), list(engine.committed[owner])
    assert committed == prompt_one + [SPACE, 29, 9, 23, SPACE, EOS]

    messages = GREET + [{'role': 'assistant', 'content': ' yes '}, {'role': 'user', 'content': 'next'}]
    plain = render_prompt(messages)
    status, _, reply = chat(server, messages, lease)
    assert status == 200
    seen = list(engine.seen[1][1])
    assert len(seen) > len(plain), 'the fixture no longer shows a reused prefix longer than the render'
    # The room the engine's own `prompt + max_new <= capacity` check leaves for exactly this prompt.
    assert engine.max_new_seen[-1] == OWNER_CELLS - len(seen)

    # The same rule for a cap the client did name, on a second owner: a request that asks for the whole
    # 262,144-token output ceiling is given the room its own longer reused prefix leaves, not a refusal.
    other = new_lease(server)
    assert chat(server, GREET, other)[0] == 200
    status, _, reply = chat(server, messages, other, max_tokens=MAX_OUTPUT_TOKENS)
    assert status == 200
    assert engine.seen[-1][0] == owner_of(lifecycle, other)
    assert engine.max_new_seen[-1] == OWNER_CELLS - len(engine.seen[-1][1])
    assert json.loads(reply)['choices'][0]['finish_reason'] == 'stop'
