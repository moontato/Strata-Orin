"""The picture lane as the Python side of it runs: the wire frame, the lifecycle order, the HTTP shape.

WHAT THIS CHECKS ON A DEVELOPMENT HOST.
  * `image_clause` - the exact `id:columns:rows` text the engine's S_IMG parser reads, with the limits (8
    pictures, 4096 a side, 16384 cells, a 16-hex image id) the engine enforces.
  * `Client.attach` against a scripted engine over a real pipe: the frame it writes, the reply it accepts, that
    count zero is the clear, and that a named refusal arrives as Refused('invalid_request') instead of killing
    the connection.
  * the lifecycle order: a picture run names its pictures on the wire before the run, a text run sends no S_IMG
    frame at all, and a bad record is caught before anything is written.
  * the HTTP shape: a picture request is refused by name when no stager is wired; a staged request reaches the
    engine with the records the stager returned and one placeholder cell per image token; batch requests stay
    text-only; an unreadable picture is a named refusal and no engine work; a picture turn is not composed from
    the host's retained history.
  * the stager against a real .sve1 file: the ids carry one <|image_pad|> per image token, a literal
    <|image_pad|> written in a message stays text, the staged name comes from the picture's bytes, and a picture
    whose grid and token count disagree is refused before the engine is asked.

WHAT IT DOES NOT PROVE. No engine and no encoder run here: no embedding is read, no rotary table is written, no
KV cell is committed, and no picture reaches a model. Token parity, hardware refusals, checkpoint identity and
throughput stay unmeasured on a development host.
"""
from http.server import ThreadingHTTPServer
import http.client
import json
import pytest
import struct
import subprocess
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from serve.server_parts.orin_shared_bootstrap import picture_stager
from serve.server_parts.orin_shared_http import create_handler
from serve.server_parts.orin_shared_lifecycle import Lifecycle
from serve.server_parts.orin_shared_wire import Client, Event, Refused, image_clause

IMAGE_ID = '0123456789abcdef'
PAD = 248056


# ------------------------------------------------------------------ the wire frame

_SCRIPT = r'''
import json, sys
def out(text):
    sys.stdout.write(text + '\n'); sys.stdout.flush()
out('S_READY 1 4 1048576 262144')
frames = []
answer = json.loads(sys.argv[1])
while True:
    frame = sys.stdin.readline()
    if not frame:
        break
    frames.append(frame.strip())
    parts = frame.split()
    if parts[0] == 'S_NEW':
        out('S_NEW %s 1' % parts[1])
    elif parts[0] == 'S_IMG':
        out(answer.get('img', ' '.join(parts[:4])))
    elif parts[0] == 'S_RUN':
        out('S_ACCEPT %s %s' % (parts[1], parts[2]))
    elif parts[0] == 'S_DROP':
        out(' '.join(parts))
    elif parts[0] == 'S_QUIT':
        out('S_BYE')
        break
sys.stderr.write('FRAMES ' + json.dumps(frames) + '\n')
sys.stderr.flush()
'''


def _piped(tmp_path, answer='{}'):
    process = subprocess.Popen([sys.executable, '-I', '-B', '-c', _SCRIPT, answer],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, cwd=str(tmp_path))
    return process, Client(process, vocab_size=1000)


def _frames(process):
    tail = [line for line in process.stderr.read().splitlines() if line.startswith('FRAMES ')]
    return json.loads(tail[-1][len('FRAMES '):]) if tail else []


def test_image_clause_is_the_text_the_engine_parses():
    assert image_clause([(IMAGE_ID, 4, 6)]) == f'{IMAGE_ID}:4:6'
    assert image_clause([(IMAGE_ID, 4, 6), (IMAGE_ID, 2, 3)]) == f'{IMAGE_ID}:4:6;{IMAGE_ID}:2:3'
    assert image_clause([]) == ''
    for bad in ([(IMAGE_ID, 0, 6)], [(IMAGE_ID, 4097, 6)], [(IMAGE_ID, 200, 200)], [('short', 4, 6)],
                [(IMAGE_ID.upper(), 4, 6)], [(IMAGE_ID, 4.0, 6)], [(4, 4, 6)], [('0123456789abcdeg', 4, 6)],
                [(IMAGE_ID, 4, 6)] * 9, ['not a record'], 'S_IMG 0 1 1'):
        with pytest.raises(ValueError):
            image_clause(bad)


def test_attach_writes_the_frame_the_engine_reads(tmp_path):
    process, client = _piped(tmp_path)
    try:
        client.ready(timeout=10)
        lease = client.new(timeout=10)
        client.attach(lease, [(IMAGE_ID, 4, 6)], timeout=10)
        client.drop(lease, timeout=10)
        client.quit(timeout=10)
    finally:
        client.close()
    assert _frames(process) == ['S_NEW 0', 'S_IMG 0 1 1 0123456789abcdef:4:6', 'S_DROP 0 1', 'S_QUIT']


def test_attach_with_no_records_is_the_clear(tmp_path):
    process, client = _piped(tmp_path)
    try:
        client.ready(timeout=10)
        lease = client.new(timeout=10)
        client.attach(lease, [(IMAGE_ID, 4, 6)], timeout=10)
        client.attach(lease, [], timeout=10)
        client.quit(timeout=10)
    finally:
        client.close()
    assert _frames(process)[2] == 'S_IMG 0 1 0'


def test_a_named_picture_refusal_is_a_refusal_not_a_dead_connection(tmp_path):
    process, client = _piped(tmp_path, answer=json.dumps({'img': 'S_ERR invalid_request'}))
    try:
        client.ready(timeout=10)
        lease = client.new(timeout=10)
        with pytest.raises(Refused) as caught:
            client.attach(lease, [(IMAGE_ID, 4, 6)], timeout=10)
        assert caught.value.reason == 'invalid_request'
        client.quit(timeout=10)                       # the lane is still usable after a named refusal
    finally:
        client.close()


# ------------------------------------------------------------------ the lifecycle order

class FakeRun:
    def __init__(self, wire, lease, prompt, count):
        self.wire, self.lease, self.prompt, self.count, self.i = wire, lease, list(prompt), count, 0

    def done(self):
        return Event('done', prompt=len(self.prompt), generated=self.i)

    def event(self, timeout):
        return Event('poll')

    def respond(self, action, timeout):
        if action == 'cancel':
            return Event('cancelled')
        if action == 'finish' or self.i >= self.count:
            return self.done()
        token = 40 + self.i
        self.i += 1
        return Event('token', token=token)


class FakeWire:
    """Records the frame order the lifecycle produced; the picture frames are what these tests read."""

    def __init__(self):
        self.calls, self.gen = [], 0

    def new(self, timeout):
        self.gen += 1
        self.calls.append(('new', self.gen))
        return self.gen

    def attach(self, lease, images, timeout):
        self.calls.append(('attach', lease, list(images)))

    def run(self, lease, prompt, max_new, timeout):
        self.calls.append(('run', lease, list(prompt), max_new))
        return FakeRun(self, lease, prompt, max_new)

    def drop(self, lease, timeout):
        self.calls.append(('drop', lease))

    def quit(self, timeout):
        self.calls.append(('quit',))

    def close(self):
        pass


@pytest.fixture
def lane():
    wire = FakeWire()
    lifecycle = Lifecycle(wire, io_timeout=.5)
    yield wire, lifecycle
    lifecycle.close()


def _run(wire, lifecycle, **extra):
    lease = lifecycle.create(timeout=5)
    session = lifecycle.run(lease, [1, 2, 3], 2, timeout=5, **extra)
    with session:
        pass
    return wire.calls


def test_a_picture_run_names_its_pictures_before_the_run(lane):
    wire, lifecycle = lane
    calls = _run(wire, lifecycle, images=[(IMAGE_ID, 4, 6)])
    assert [call[0] for call in calls] == ['new', 'attach', 'run']    # named first, then the run
    assert calls[1][2] == [(IMAGE_ID, 4, 6)]


def test_a_text_run_names_no_picture_at_all(lane):
    wire, lifecycle = lane
    assert [call[0] for call in _run(wire, lifecycle)] == ['new', 'run']   # no picture frame on the wire


def test_a_bad_picture_record_never_reaches_the_wire(lane):
    wire, lifecycle = lane
    with pytest.raises(ValueError):
        _run(wire, lifecycle, images=[('not-a-picture-id', 4, 6)])
    assert 'attach' not in [call[0] for call in wire.calls]


# ------------------------------------------------------------------ the HTTP shape

class StubStager:
    """What the bootstrap's stager returns, without an encoder: ids with one placeholder per image token."""

    def __init__(self, error=None):
        self.error, self.seen = error, []
        self.thinking = []

    def __call__(self, messages, *, enable_thinking=False, tools=None):
        self.seen.append(messages)
        self.tools = tools
        self.thinking.append(enable_thinking)
        if self.error is not None:
            raise self.error
        return [1, 2] + [PAD] * 24 + [3], [(IMAGE_ID, 4, 6)]


def _serve(stager=None, continuation=None):
    wire = FakeWire()
    lifecycle = Lifecycle(wire, io_timeout=.5)
    handler = create_handler(wire and lifecycle, model='test-model', render_prompt=lambda m: [1, 2, 3],
                             token_bytes=lambda t: b'word', eos_ids={99}, api_key='secret', request_timeout=4,
                             ready=lambda: True, continuation=continuation, picture_stager=stager)
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, wire, lifecycle, thread


def _call(server, body, path='/v1/chat/completions'):
    raw = json.dumps(body).encode()
    conn = http.client.HTTPConnection(*server.server_address, timeout=6)
    conn.request('POST', path, raw, {'Content-Type': 'application/json', 'Content-Length': str(len(raw)),
                                     'Authorization': 'Bearer secret'})
    response = conn.getresponse()
    out = response.read().decode()
    conn.close()
    return response.status, out


def _picture_body(**extra):
    return {'model': 'test-model', 'max_tokens': 2, **extra, 'messages': [{'role': 'user', 'content': [
        {'type': 'text', 'text': 'what is in this picture?'},
        {'type': 'image_url', 'image_url': {'url': 'file:///tmp/strata-test.png'}}]}]}


def _text_body(**extra):
    return {'model': 'test-model', 'max_tokens': 2, **extra, 'messages': [{'role': 'user', 'content': 'hi'}]}


def test_a_picture_request_without_a_stager_is_refused_by_name():
    server, wire, lifecycle, thread = _serve(stager=None)
    try:
        status, out = _call(server, _picture_body())
        assert status == 400 and 'Images are not enabled on this serving route' in out
        assert wire.calls == []                       # refused before any engine work
    finally:
        server.shutdown(); server.server_close(); lifecycle.close(); thread.join()


def test_a_staged_picture_request_reaches_the_engine_with_its_records():
    stager = StubStager()
    server, wire, lifecycle, thread = _serve(stager=stager)
    try:
        status, out = _call(server, _picture_body())
        assert status == 200 and '"choices"' in out
        kinds = [call[0] for call in wire.calls]
        assert kinds.index('attach') < kinds.index('run')
        assert wire.calls[kinds.index('attach')][2] == [(IMAGE_ID, 4, 6)]
        assert wire.calls[kinds.index('run')][2].count(PAD) == 24    # one cell per image token
        assert stager.seen and stager.seen[0][-1]['content'][1]['image_url']['url'].startswith('file://')
    finally:
        server.shutdown(); server.server_close(); lifecycle.close(); thread.join()


def test_image_request_preserves_parts_and_normalizes_message_metadata():
    stager = StubStager()
    server, wire, lifecycle, thread = _serve(stager=stager)
    try:
        body = _picture_body()
        original_parts = body['messages'][0]['content']
        body['messages'][0].update(name='webui', images=[])
        body['messages'].insert(0, {'role': 'developer', 'content': [{'type': 'text', 'text': 'hi'}]})
        status, _ = _call(server, body)
        assert status == 200
        assert stager.seen == [[{'role': 'system', 'content': [{'type': 'text', 'text': 'hi'}]},
                                {'role': 'user', 'content': original_parts}]]
        assert 'attach' in [call[0] for call in wire.calls]
    finally:
        server.shutdown(); server.server_close(); lifecycle.close(); thread.join()


def test_picture_reasoning_hint_reaches_stager():
    stager = StubStager()
    server, wire, lifecycle, thread = _serve(stager=stager)
    try:
        tools = [{'type': 'function', 'function': {'name': 'weather'}}]
        status, out = _call(server, _picture_body(reasoning_effort='high', tools=tools))
        assert status == 200 and '"choices"' in out
        assert stager.thinking == [True] and stager.tools == tools and 'attach' in [call[0] for call in wire.calls]
    finally:
        server.shutdown(); server.server_close(); lifecycle.close(); thread.join()


def test_a_text_request_never_names_a_picture_even_with_the_lane_wired():
    server, wire, lifecycle, thread = _serve(stager=StubStager())
    try:
        status, out = _call(server, _text_body())
        assert status == 200 and '"choices"' in out
        assert 'attach' not in [call[0] for call in wire.calls]
        assert 'run' in [call[0] for call in wire.calls]
    finally:
        server.shutdown(); server.server_close(); lifecycle.close(); thread.join()


def test_a_batch_request_carrying_a_picture_is_refused():
    server, wire, lifecycle, thread = _serve(stager=StubStager())
    try:
        status, out = _call(server, {'model': 'test-model', 'requests': [{'messages': [
            {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'file:///tmp/x.png'}}]}]}]},
            path='/v1/orin/batch')
        assert status == 400 and 'Images are not supported in a batch request' in out
        assert wire.calls == []
    finally:
        server.shutdown(); server.server_close(); lifecycle.close(); thread.join()


def test_a_picture_that_cannot_be_read_is_a_named_refusal_with_no_engine_work():
    server, wire, lifecycle, thread = _serve(stager=StubStager(error=ValueError('the reader could not read it')))
    try:
        status, out = _call(server, _picture_body())
        assert status == 400 and "Could not read this request" in out
        assert wire.calls == []
    finally:
        server.shutdown(); server.server_close(); lifecycle.close(); thread.join()


def test_a_picture_turn_is_not_composed_from_the_hosts_retained_history():
    # The retained continuation re-renders text history for a lease.  A prompt with placeholder cells has to be the
    # one this request rendered, so composition stays out of the picture path: this compose must never be called.
    calls = []

    def compose(messages, record):
        calls.append(messages)
        return None

    server, wire, lifecycle, thread = _serve(stager=StubStager(), continuation=compose)
    try:
        status, lease = _call(server, {}, path='/v1/orin/leases')
        if status not in (200, 201):
            raise AssertionError('lease creation failed: ' + lease)
        lease_id = json.loads(lease)['lease']
        status, out = _call(server, _picture_body(strata_lease=lease_id))
        assert status == 200 and '"choices"' in out
        assert calls == []
        text_status, text_out = _call(server, _text_body(strata_lease=lease_id))
        assert text_status == 200 and calls            # the same lease still composes its text turns
    finally:
        server.shutdown(); server.server_close(); lifecycle.close(); thread.join()


# ------------------------------------------------------------------ the stager

class FakeTokenizer:
    """Only the three things the stager asks a tokenizer: the two marker ids, the pad's literal ids, a count."""

    SPECIAL = {'<|vision_start|>': 248055, '<|image_pad|>': PAD, '<|vision_end|>': 248057, '<|im_start|>': 1,
               '<|im_end|>': 2}

    def encode(self, text, parse_special=True, plain=()):
        if not parse_special:
            return [700000 + ord(c) for c in text]
        out, rest = [], text
        while rest:
            for marker, token in self.SPECIAL.items():
                if rest.startswith(marker):
                    out.append(token)
                    rest = rest[len(marker):]
                    break
            else:
                out.append(300 + ord(rest[0]))
                rest = rest[1:]
        return out


class FakeVision:
    """Writes a real .sve1 file per source, the way the reader does, and caches it by the source."""

    def __init__(self, root, grids, broken=False):
        self.dir, self.grids, self.broken, self.calls = root, grids, broken, []

    def encode_all(self, sources, cancel=None):
        self.calls.append(list(sources))
        out = []
        for index, source in enumerate(sources):
            ny, nx = self.grids[index]
            cells = ny * nx
            path = self.dir / ('encoded-%d.sve1' % index)
            header = struct.pack('<5i', 0x31455653, cells if not self.broken else cells + 1, nx, ny, 128)
            path.write_bytes(header + b''.join(struct.pack('<f', 1.0 + row) for row in range(cells * 128)))
            out.append((path, cells))
        return out


def _stager(tmp_path, grids=((4, 6),), broken=False):
    root = tmp_path / 'pictures'
    root.mkdir(parents=True)
    encoded = tmp_path / 'encoder'
    encoded.mkdir(parents=True)
    vision = FakeVision(encoded, grids, broken)
    from serve.frontend import literal_tags
    from serve.server_parts.orin_shared_bootstrap import make_renderers

    template = None
    def render_text(messages, add_generation_prompt=True):
        parts = ['<|im_start|>user\n']
        for message in messages:
            content = message['content']
            if isinstance(content, str):
                parts.append(content)
            else:
                for item in content:
                    if item.get('type') == 'text':
                        parts.append(item['text'])
                    else:
                        parts.append('<|vision_start|><|image_pad|><|vision_end|>')
        parts.append('<|im_start|>assistant\n')
        return ''.join(parts), ()
    return picture_stager(FakeTokenizer(), render_text, literal_tags([]), vision, root), root, vision


def test_picture_stager_preserves_tool_history(tmp_path):
    from serve.frontend import literal_tags
    root = tmp_path / 'pictures'
    root.mkdir()
    encoded = tmp_path / 'encoder'
    encoded.mkdir()
    seen = []
    def render_text(messages, add_generation_prompt=True):
        seen.append(messages)
        return '<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>', ()
    stage = picture_stager(FakeTokenizer(), render_text, literal_tags([]), FakeVision(encoded, ((4, 6),)), root)
    history = [{'role': 'assistant', 'content': '', 'tool_calls': [
        {'id': 'c1', 'type': 'function', 'function': {'name': 'weather', 'arguments': {'city': 'Paris'}}}]},
        {'role': 'tool', 'tool_call_id': 'c1', 'name': 'weather', 'content': 'sunny'}]
    stage(history + _picture_messages())
    assert seen[0][:2] == history


def _picture_messages(text='what is this?'):
    return [{'role': 'user', 'content': [{'type': 'text', 'text': text},
                                         {'type': 'image_url', 'image_url': {'url': 'file:///tmp/one.png'}}]}]


def test_text_binding_supplies_the_renderer_used_by_picture_staging(tmp_path):
    """Use the real binding, Qwen template and bootstrap wiring, with only GGUF and encoder stood in."""
    import base64
    from types import SimpleNamespace
    from unittest.mock import patch
    from strata_tokenizer import Tokenizer
    from serve.server import Vision
    from serve.server_parts.orin_shared_bootstrap import text_binding, picture_stager_from_binding

    class BindingTokenizer(FakeTokenizer):
        tokens = [None] * 256
        control_tokens = ()
        special_ids = {}
        def token_bytes(self, token):
            return b'x'

    tokenizer = BindingTokenizer()
    template = Path(__file__).resolve().parent.parent / 'tests/data/qwen4/chat_template.jinja'
    with patch.object(Tokenizer, 'from_gguf', return_value=tokenizer):
        binding = text_binding(SimpleNamespace(native=tmp_path / 'stand-in.gguf', chat_template=template))
    # the ninth entry is the loaded template itself: its text and capability flags are what GET /props reports, the
    # way serve reports them from the template it loaded (server.py:10276-10277)
    assert len(binding) == 9 and binding[8] is not None
    assert binding[8].source == template.read_text() and binding[8]._is_qwen4 is True
    assert isinstance(binding[1]([{'role': 'user', 'content': 'hello'}]), list)
    rendered, plain = binding[7]([{'role': 'user', 'content': 'hello'}])
    assert isinstance(rendered, str) and isinstance(plain, (tuple, list))
    text_messages = [{'role': 'user', 'content': 'hello'}]
    thinking_rendered, _ = binding[7](text_messages, enable_thinking=True)
    assert rendered.endswith('<think></think>') and thinking_rendered.endswith('<think>')
    assert binding[1](text_messages) == binding[1](text_messages, enable_thinking=False)
    assert binding[1](text_messages, enable_thinking=True) != binding[1](text_messages)
    png = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=')
    url = 'data:image/png;base64,' + base64.b64encode(png).decode()
    messages = [{'role': 'user', 'content': [{'type': 'text', 'text': 'What is shown?'},
                {'type': 'image_url', 'image_url': {'url': url}}]}]
    root = tmp_path / 'pictures'; root.mkdir()
    encoder = tmp_path / 'encoder'; encoder.mkdir()
    vision = FakeVision(encoder, ((3, 4),))
    original = vision.encode_all
    def encode_checked(sources, cancel=None):
        assert len(sources) == 1 and Vision.load(sources[0]) == png
        return original(sources, cancel)
    vision.encode_all = encode_checked
    stage = picture_stager_from_binding(binding, vision, root)
    ids, pictures = stage(messages)
    assert ids.count(PAD) == 12
    assert len(pictures) == 1 and pictures[0][1:] == (4, 3)
    thinking_ids, thinking_pictures = stage(messages, enable_thinking=True)
    assert thinking_ids != ids and thinking_ids.count(PAD) == 12 and thinking_pictures == pictures
    assert len(list(root.glob('*.sve1'))) == 1


def test_the_stager_expands_the_template_marker_and_stages_the_picture(tmp_path):
    stage, root, vision = _stager(tmp_path)
    ids, records = stage(_picture_messages())
    assert len(records) == 1 and records[0][1] * records[0][2] == 24    # the grid the reader reported
    assert ids.count(PAD) == 24                                          # one placeholder cell per image token
    staged = list(root.glob('*.sve1'))
    assert len(staged) == 1 and staged[0].name == records[0][0] + '.sve1'
    import hashlib
    assert hashlib.sha256(staged[0].read_bytes()).hexdigest()[:16] == records[0][0]
    assert vision.calls == [['file:///tmp/one.png']]
    # The stand-in renderer has no thinking keyword; a request hint remains compatible.
    thinking_ids, thinking_records = stage(_picture_messages(), enable_thinking=True)
    assert thinking_ids == ids and thinking_records == records


def test_the_staged_name_comes_from_the_picture_bytes_so_a_changed_picture_is_a_different_picture(tmp_path):
    stage, root, vision = _stager(tmp_path)
    first, records = stage(_picture_messages('first'))
    name = records[0][0]
    # The same bytes encode to the same file: the name repeats and nothing new is staged.
    vision.grids = [(4, 6)]
    _again, again = stage(_picture_messages('second'))
    assert again[0][0] == name and len(list(root.glob('*.sve1'))) == 1
    # Different bytes (here: a different grid, so different content) is a different name and a new file.
    stage2, root2, vision2 = _stager(tmp_path / 'other', grids=((6, 4),))
    _ids, other = stage2(_picture_messages('first'))
    assert other[0][0] != name


def test_a_placeholder_written_as_text_does_not_become_a_picture(tmp_path):
    # The template writes one marker triple for the image item; a <|image_pad|> quoted in the message text is not
    # a marker and must not take the picture's place.
    stage, root, vision = _stager(tmp_path)
    messages = [{'role': 'user', 'content': [
        {'type': 'text', 'text': 'a pad looks like this: <|image_pad|> end'},
        {'type': 'image_url', 'image_url': {'url': 'file:///tmp/one.png'}}]}]
    ids, records = stage(messages)
    assert len(records) == 1 and ids.count(PAD) == 24
    # the quoted pad arrived as its literal ids, not as the pad token
    index = ids.index(PAD)
    assert ids[index - 1] == 248055                       # only the marker's pad follows a vision_start
    assert 700000 + ord('<') in ids


def test_a_picture_whose_grid_and_token_count_disagree_is_refused_before_the_engine_is_asked(tmp_path):
    stage, root, vision = _stager(tmp_path, grids=((4, 6),), broken=True)
    with pytest.raises(ValueError) as caught:
        stage(_picture_messages())
    assert 'grid' in str(caught.value)
    assert list(root.glob('*.sve1')) == []


def test_a_swapped_token_count_and_width_is_refused(tmp_path):
    stage, root, vision = _stager(tmp_path, grids=((4, 6),))
    original = vision.encode_all

    def swapped(sources, cancel=None):
        records = original(sources, cancel)
        path, cells = records[0]
        data = bytearray(path.read_bytes())
        magic, count, nx, ny, width = struct.unpack('<5i', data[:20])
        data[:20] = struct.pack('<5i', magic, width, nx, ny, count)
        path.write_bytes(data)
        return records

    vision.encode_all = swapped
    with pytest.raises(ValueError, match='grid'):
        stage(_picture_messages())
    assert list(root.glob('*.sve1')) == []


def test_two_pictures_keep_their_prompt_order(tmp_path):
    stage, root, vision = _stager(tmp_path, grids=((4, 6), (2, 3)))
    messages = [{'role': 'user', 'content': [
        {'type': 'image_url', 'image_url': {'url': 'file:///tmp/one.png'}},
        {'type': 'text', 'text': 'then'},
        {'type': 'image_url', 'image_url': {'url': 'file:///tmp/two.png'}}]}]
    ids, records = stage(messages)
    assert [r[1] * r[2] for r in records] == [24, 6] and ids.count(PAD) == 30
    assert vision.calls[0] == ['file:///tmp/one.png', 'file:///tmp/two.png']
