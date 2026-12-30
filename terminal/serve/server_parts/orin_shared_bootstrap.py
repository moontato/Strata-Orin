"""Closed launch inputs for the opt-in Orin shared-KV HTTP server."""
import argparse
from dataclasses import dataclass
from http.server import ThreadingHTTPServer
from pathlib import Path
import inspect
import os
import secrets
import re
import signal
import subprocess
import sys
import threading

from .orin_shared_http import _turn_digest, create_handler
from .orin_shared_lifecycle import Lifecycle
from .orin_shared_metrics import OrinMetrics
from .orin_shared_wire import Client, MAX_OUTPUT_TOKENS, OWNER_CELLS, WireError
from .orin_shared_mtp_wire import Client as MtpBatchClient


@dataclass(frozen=True)
class Assets:
    engine: Path
    pack: Path
    native: Path
    ple: Path
    expert_profile: Path
    chat_template: Path
    checkpoints: bool = False
    checkpoint_interval: int = 4096
    checkpoint_slots: int = 3
    checkpoint_min_target: int = 2048
    mtp_batch: bool = False
    mtp_runtime: Path | None = None
    picture_dir: Path | str | None = None
    picture_mmproj: Path | None = None
    picture_exe: Path | None = None
    picture_on_cpu: bool = False
    # --orin-shared-sampling: the engine takes each run's sampling from that run's S_CFG frame.  Off (the default)
    # and the engine has no sampling path: every run draws greedy, exactly as before this switch existed.
    sampling: bool = False
    # --orin-shared-prefix-cache: a request that names no strata_lease is offered an engine owner this server kept
    # for that conversation instead of one created for it and dropped when it ends.  Off (the default) and every
    # stateless request owns a slot for its own length and gives it back, exactly as it always did.  It changes no
    # engine flag: the reuse decision, and every rule about which cells may be reused, stays the engine's.
    prefix_cache: bool = False
    # Reserved override: the integrated closed launch profile currently rejects it.
    # None keeps the engine default (248045, the Qwen chat template's <|im_start|>).
    turn_token: int | None = None
    spec: int = 2

    def __post_init__(self):
        if (not isinstance(self.checkpoints, bool) or
                not isinstance(self.checkpoint_interval, int) or not isinstance(self.checkpoint_slots, int) or
                not isinstance(self.checkpoint_min_target, int) or
                not 1 <= self.checkpoint_interval <= 262144 or not 2 <= self.checkpoint_slots <= 4 or
                not 1 <= self.checkpoint_min_target <= 262144 or type(self.mtp_batch) is not bool or
                type(self.sampling) is not bool or type(self.prefix_cache) is not bool or
                (self.turn_token is not None and
                 (type(self.turn_token) is not int or self.turn_token < -1 or self.turn_token > 1_000_000))):
            raise ValueError('invalid Orin serving configuration')
        if self.turn_token is not None and not self.checkpoints:
            raise ValueError('a turn token needs the adaptive checkpoint chain')
        if self.turn_token is not None:
            # The integrated engine's closed Orin launch guard accepts neither the Orin spelling nor --turn-token.
            # Refuse here rather than launch a child that must reject the profile or silently ignore the request.
            raise ValueError('the integrated Orin engine does not support a turn-token override')
        if self.sampling and self.mtp_batch:
            # The sampled-MTP lane names sampling per owner on S_BATCH; it has no S_CFG reader.
            raise ValueError('sampled-MTP batch serving names its sampling on each S_BATCH owner')
        if type(self.spec) is not int or not 2 <= self.spec <= 4:
            raise ValueError('Orin MTP spec width must be an integer from 2 to 4')
        if self.mtp_runtime is not None and not self.mtp_runtime.is_dir():
            raise ValueError('the MTP runtime must be an existing directory')
        if self.mtp_batch:
            if self.checkpoints or self.mtp_runtime is None or self.spec != 2:
                raise ValueError('sampled-MTP batch serving needs an existing runtime, spec 2 and no adaptive checkpoints')
        elif self.mtp_runtime is None and self.spec != 2:
            raise ValueError('a spec width other than 2 requires an MTP runtime')
        if self.picture_dir is not None:
            if self.mtp_batch:
                raise ValueError('sampled-MTP batch serving does not read pictures')
            if type(self.picture_on_cpu) is not bool or (self.picture_mmproj is None) != (self.picture_exe is None):
                # The engine only needs the directory; the reader and its mmproj belong to the encoder side.  A
                # launch that names one without the other is a mistake, and a launch with neither is an engine-only
                # picture lane - what the board harness uses when it stages the picture files itself.
                raise ValueError('the image reader (strata-vision) and its mmproj file are named together or not at all')
            raw_picture_dir = os.fspath(self.picture_dir)
            if (not isinstance(raw_picture_dir, str) or raw_picture_dir.endswith('/') or
                    len(raw_picture_dir) > 512 or not Path(raw_picture_dir).is_absolute()):
                raise ValueError('the picture directory must be an absolute path the engine can open')
            object.__setattr__(self, 'picture_dir', Path(raw_picture_dir))


    def command(self, eos_ids=()):
        if not os.access(self.engine, os.X_OK) or not self.engine.is_file():
            raise ValueError('the Orin engine must be an existing executable')
        if not self.pack.is_dir():
            raise ValueError('the Orin pack must be an existing directory')
        if not all(x.is_file() for x in (self.native, self.ple, self.expert_profile, self.chat_template)):
            raise ValueError('the native model, PLE, expert profile and chat template must be existing files')
        engine, pack, native, ple, expert = (str(p.resolve(strict=True)) for p in
                                              (self.engine, self.pack, self.native, self.ple, self.expert_profile))
        command = [engine, '--serve', '--orin-shared-kv', '--pack', pack, '--native', native,
                   '--native-dense-gguf', native, '--ple-gguf', ple, '--expert-profile', expert,
                   '--expert-cache-zero', '--no-prefill-borrow', '--max-context', '262144', '--kv', 'int8',
                   '--spec', str(self.spec), '--prefill', '1024', '--temperature', '0', '--pcie-mode', 'direct',
                   '--pcie-frac', '1', '--adapt-swaps', '0', '--suffix-draft', '0', '--lookup-chain', '0',
                   '--vram-reserve-mib', '8192', '--prompt-cache', '0', '--conversation-cache-mib', '0',
                   '--conversation-cache-slots', '0',
                   # Named, not left to the default: an explicit --ple-io wins over the engine's auto residency
                   # policy, so the n-gram table is never locked into RAM beside a 1,048,576-cell KV pool.
                   '--ple-io', 'direct']
        if self.checkpoints:
            command += ['--orin-shared-checkpoints', '--checkpoint-policy', 'adaptive',
                        '--orin-checkpoint-interval', str(self.checkpoint_interval),
                        '--orin-checkpoint-slots', str(self.checkpoint_slots),
                        '--orin-checkpoint-min-target', str(self.checkpoint_min_target)]
        if self.picture_dir is not None:
            command += ['--orin-shared-picture-dir', str(self.picture_dir.resolve(strict=False))]
        if self.sampling:
            command += ['--orin-shared-sampling']
        if self.mtp_batch:
            ids = sorted(set(eos_ids))
            if not ids or any(type(token) is not int or token < 0 for token in ids):
                raise ValueError('sampled-MTP serving needs tokenizer end-token ids')
            command += ['--orin-shared-mtp-batch', '--mtp', str(self.mtp_runtime.resolve(strict=True)),
                        '--stop-eos', '--eos-ids', ','.join(map(str, ids))]
        elif self.mtp_runtime is not None:
            command += ['--mtp', str(self.mtp_runtime.resolve(strict=True))]
        return command


def engine_environment(home: Path, library_dirs=()):
    # No implicit STRATA_*, CUDA_, allocator, loader-preload, or API key overrides.
    env = {'PATH': '/usr/bin:/bin', 'LC_ALL': 'C', 'HOME': str(home.resolve(strict=True)),
           'STRATA_MEM_ADMIT': 'strict', 'STRATA_PREFILL_CPU_SHARE': '0', 'STRATA_MEM_RESERVE_GIB': '8'}
    sc = os.environ.get('STRATA_SAMPLER_STREAM_CHAIN')
    if sc in ('0', '1'):
        env['STRATA_SAMPLER_STREAM_CHAIN'] = sc
    paths = [str(p.resolve(strict=True)) for p in library_dirs]
    if any(':' in p or not Path(p).is_dir() for p in paths):
        raise ValueError('invalid engine library directory')
    if paths:
        env['LD_LIBRARY_PATH'] = ':'.join(paths)
    return env


_ENGINE_COMMIT_LINE = 'strata: Orin serving commit '   # the C++ serving loop's own line for every committed block
# That line, spelled out (program/generate.cpp:14840, written by the adapter's witness callback for every block it
# commits - one per 1024-cell prefill unit, orin_shared_serve_cuda.hpp:146/816/830, one per generated cell at 361):
#   strata: Orin serving commit slot=U generation=llu old_cells=U cells=U nonidentity_new=U assigned_pages=U
#           dispatch=prefill|verify cpu_entries=0 gpu_expert_groups=lld
# `old_cells` and `cells` are that conversation owner's cell counts before and after this commit, and `dispatch` says
# which kind it was: "prefill" for a unit of the prompt being read (serve_prefill, generate.cpp:14784-14786), "verify"
# for a step (serve_step, 14800-14802).  Nothing on the S_ wire carries a position while a prompt is read, so this is
# the only place this server can learn how far the read got, how many cells the owner already held, and what a prompt
# read costs per second.
_ENGINE_COMMIT = re.compile(
    r'^strata: Orin serving commit slot=(\d{1,4}) generation=(\d{1,20}) old_cells=(\d{1,10}) cells=(\d{1,10}) '
    r'nonidentity_new=(\d{1,10}) assigned_pages=(\d{1,10}) dispatch=(prefill|verify)\b')


def engine_commit_progress(line):
    """The prompt-reading commit in one engine stderr line, in the shape `OrinMetrics.prefill_commit` takes, or None.

    None for every other line the engine writes - including this same line with `dispatch=verify`, which is a cell
    written in the answer and not progress through the prompt - and for anything that is not that line with its
    fields in its own order.  Only shape is checked here; what the numbers may do to a running request is decided in
    `prefill_commit`, which is where a slot or generation that matches no reading request is dropped.
    """
    if not line:
        return None
    found = _ENGINE_COMMIT.match(line)
    if found is None or found.group(7) != 'prefill':
        return None
    slot, generation, old_cells, cells = (int(found.group(i)) for i in (1, 2, 3, 4))
    return {'slot': slot, 'generation': generation, 'old_cells': old_cells, 'cells': cells}


def engine_log_commits(env=None):
    """STRATA_ORIN_LOG_COMMITS=1 (or true/yes/on) keeps the engine's per-commit lines in the service log; unset or any
    other value keeps them out.  It is read here, from the server's own environment: the engine's environment stays
    the closed one engine_environment builds, with no implicit STRATA_* passed through."""
    raw = os.environ if env is None else env
    return str(raw.get('STRATA_ORIN_LOG_COMMITS', '')).strip().lower() in ('1', 'true', 'yes', 'on')


def serving_telemetry(env=None):
    """STRATA_ORIN_TELEMETRY=1 (or true/yes/on) samples the machine - GPU busy, GPU and system memory, temperature,
    power, CPU - for GET /metrics and /v1/status, with serve's own sampler on its own thread (serve/telemetry.py).
    Off unless named: a route that was never asked about the machine reports nothing about it, and no sampler thread
    starts.  Read from the server's own environment, never passed to the engine."""
    raw = os.environ if env is None else env
    return str(raw.get('STRATA_ORIN_TELEMETRY', '')).strip().lower() in ('1', 'true', 'yes', 'on')


def serving_cors_origins(env=None):
    """STRATA_ORIN_CORS_ORIGINS="https://one.example,https://two.example" lists the browser origins allowed to read
    this API, as serve's --cors-origin does (server.py:7880-7893); "*" allows every origin.  Unset is nothing: no CORS
    header is sent for any path, so a page on another machine keeps out of the API.  A cross-origin binding is the
    operator's choice and the route still needs its key - CORS is not an authentication path."""
    raw = os.environ if env is None else env
    return tuple(part.strip() for part in str(raw.get('STRATA_ORIN_CORS_ORIGINS', '')).split(',') if part.strip())


def forward_engine_stderr(process, *, log_commits=False, sink=None, on_commit=None):
    """Move the engine's stderr to this process's own output line by line, unchanged - except for one class of line:
    the per-commit line the C++ serving loop writes for every block it commits, which buries everything else in a
    service log and is kept only on the opt-in above.

    `on_commit(fields)` is handed that same line's reading progress before the line is dropped: the four numbers and
    nothing else (see `engine_commit_progress`).  It runs on this drain thread, whatever thread started the engine,
    and only for a line that is that line with `dispatch=prefill`.  Keeping the lines out of the log and reading them
    for progress are separate questions: a caller that asks for the lines in the log gets them *and* their progress.
    A callback that raises is this process's own bug and does not stop the pipe being drained - an engine that cannot
    write its stderr stops generating.

    The pipe is read to its end and never left unread.  The drain ends by itself when the engine closes the pipe, and
    it is a daemon thread, so a hung engine cannot keep this process alive behind it."""
    out = sys.stderr if sink is None else sink

    def drain():
        try:
            for raw in process.stderr or ():
                line = raw.decode('utf-8', 'replace').rstrip('\r\n')
                if on_commit is not None:
                    commit = engine_commit_progress(line)
                    if commit is not None:
                        try:
                            on_commit(**commit)
                        except Exception:
                            pass      # reading progress is not worth blocking the engine's stderr over
                if not log_commits and line.startswith(_ENGINE_COMMIT_LINE):
                    continue
                print(line, file=out, flush=True)
        except (OSError, ValueError):
            pass                      # the pipe closed mid-read; there is nothing left to forward

    thread = threading.Thread(target=drain, daemon=True, name='orin-shared-engine-stderr')
    thread.start()
    return thread


def make_renderers(tokenizer, template, tags):
    """The one text view of a conversation this server uses, for prompts and for matching."""
    from serve.frontend import mark_think_literals, unmark_think_literals
    from serve import qwen4_dialect

    qwen4 = qwen4_dialect.is_qwen4_template(getattr(template, 'source', ''))

    def render_text(messages, add_generation_prompt=True, *, enable_thinking=False, tools=None, reasoning_effort=None):
        marked, marked_tools, changed = mark_think_literals(messages, tools, tags)
        kwargs = {'enable_thinking': enable_thinking}
        if qwen4:
            if reasoning_effort is not None:
                kwargs['reasoning_effort'] = reasoning_effort
            kwargs = qwen4_dialect.template_kwargs(kwargs)
        rendered = template.render(marked, tools=marked_tools, add_generation_prompt=add_generation_prompt, **kwargs)
        if changed:
            rendered, plain = unmark_think_literals(rendered, tags)
            return rendered, plain
        return rendered, ()

    def render_prompt(messages, *, enable_thinking=False, tools=None, reasoning_effort=None):
        rendered, plain = render_text(messages, enable_thinking=enable_thinking, tools=tools,
                                      reasoning_effort=reasoning_effort)
        if plain:
            return tokenizer.encode(rendered, parse_special=True, plain=plain)
        return tokenizer.encode(rendered, parse_special=True)

    return render_text, render_prompt


def picture_stager(tokenizer, render_text, tags, vision, root: Path):
    """The picture lane's one request step: `stage(messages) -> (token ids, [(name, columns, rows), ...])`.

    The conversation is rendered through the model's own template, the pictures in it are encoded by
    `strata-vision`, and the template's single `<|image_pad|>` per image becomes one per image token - the layout
    the engine checks against the pictures it reads.  Each picture's embeddings are staged in `root` under a name
    derived from its bytes: the first 16 hex digits of the file's SHA-256.  The same picture bytes therefore map to
    the same name, and a changed picture maps to a different one, which is what the engine's reuse cutoff and
    checkpoint identity compare.

    The staged file is linked to the encoder's own file when they share a filesystem, and copied when they do not;
    nothing here re-encodes a picture the encoder has already cached.  Staged bytes are bounded by
    MAX_STAGED_PICTURE_BYTES; beyond it the request is refused rather than filling the disk.
    """
    import hashlib
    import os
    import shutil
    import struct
    from serve.frontend import _has_image, _parts_of, images_of, mark_think_literals
    from .base import IMAGE_PAD, VISION_START

    pad = tokenizer.encode(IMAGE_PAD, parse_special=True)[0]
    start = tokenizer.encode(VISION_START, parse_special=True)[0]
    literal = tokenizer.encode(IMAGE_PAD, parse_special=False)
    staged: dict[str, int] = {}
    MAX_STAGED_PICTURE_BYTES = 8 * 1024 * 1024 * 1024
    try:
        inspect.signature(render_text).bind([], enable_thinking=True)
        render_supports_thinking = True
    except (TypeError, ValueError):
        render_supports_thinking = False
    try:
        inspect.signature(render_text).bind([], reasoning_effort='low')
        render_supports_effort = True
    except (TypeError, ValueError):
        render_supports_effort = False

    def stage_one(path: Path) -> tuple[str, int, int]:
        """-> (name, columns, rows) for one encoded picture, checked against what the engine expects to read."""
        digest = hashlib.sha256()
        size = 0
        with path.open('rb') as handle:
            while True:
                block = handle.read(1 << 20)
                if not block:
                    break
                digest.update(block)
                size += len(block)
        head = path.open('rb').read(20)
        if len(head) < 20:
            raise ValueError('the image reader wrote a picture file without a header')
        magic, cells, nx, ny, reader_embd = struct.unpack('<5i', head)
        if magic != 0x31455653:
            raise ValueError('the image reader wrote something that is not a picture file')
        # The width is the engine's to check (it reads the file against the model it loaded); what the lane checks
        # here is that the grid and the token count agree, so a run is not refused for a reason the reader caused.
        if nx <= 0 or ny <= 0 or nx * ny != cells or reader_embd <= 0:
            raise ValueError('the picture grid and its token count do not match')
        if nx > 4096 or ny > 4096 or cells > 16384 or size > 256 * 1024 * 1024:
            raise ValueError('the picture is larger than the lane reads')
        name = digest.hexdigest()[:16]
        target = root / (name + '.sve1')
        if name not in staged:
            if size > MAX_STAGED_PICTURE_BYTES - sum(staged.values()):
                raise ValueError('the picture directory is full')
            try:
                os.link(str(path), str(target))
            except OSError:
                shutil.copyfile(str(path), str(target))
            staged[name] = size
        return name, nx, ny

    def stage(messages, cancel=None, *, enable_thinking=False, tools=None, reasoning_effort=None):
        # The same prepared form the template and the encoder are given everywhere else: content becomes the
        # template's list form, whose image items carry their source.
        prepared = [{**m, "content": _parts_of(m["content"]) if _has_image(m["content"]) else m["content"]}
                    for m in messages]
        marked, _kept, _changed = mark_think_literals(prepared, None, tags)
        sources = images_of(marked)                 # prompt order, as the template writes one marker per item
        kwargs = {}
        if enable_thinking and render_supports_thinking:
            kwargs['enable_thinking'] = True
        if reasoning_effort is not None and render_supports_effort:
            kwargs['reasoning_effort'] = reasoning_effort
        if tools:
            kwargs['tools'] = tools
        rendered, plain = render_text(prepared, **kwargs)
        ids = tokenizer.encode(rendered, parse_special=True) if not plain else \
            tokenizer.encode(rendered, parse_special=True, plain=plain)
        if not sources:
            raise ValueError('the prompt carries no image')
        encoded = (vision.encode_all(sources, cancel) if hasattr(vision, 'encode_all')
                   else [vision.encode(src) for src in sources])
        # Only the markers the template writes for an image item are pictures (the same text inside a message is
        # plain text, kept as its literal bytes, or it would take a picture's place and the counts would not match).
        out, k = [], 0
        for index, token in enumerate(ids):
            if token == pad and index > 0 and ids[index - 1] == start:
                if k == len(encoded):
                    raise ValueError('the prompt and its images do not match')
                out += [pad] * encoded[k][1]
                k += 1
            elif token == pad:
                out += literal
            else:
                out.append(token)
        if k != len(encoded):
            raise ValueError('the prompt and its images do not match')
        return out, [stage_one(path) for path, _tokens in encoded]

    return stage


def build_picture_reader(assets):
    """The model's own image reader, on the same model file the engine runs (strata-vision + mmproj)."""
    from serve.server import Vision
    return Vision({'exe': str(assets.picture_exe.resolve(strict=True)),
                   'mmproj': str(assets.picture_mmproj.resolve(strict=True)),
                   'model': str(assets.native.resolve(strict=True)),
                   'gpu': not assets.picture_on_cpu})


def text_binding(assets):
    # Always take vocabulary and merges from the local native GGUF used by the
    # engine, not from another tokenizer with the same number of tokens.
    from strata_tokenizer import Tokenizer
    from serve.frontend import ChatTemplate, literal_tags
    from serve.server_parts.end_tokens import end_token_ids

    tokenizer = Tokenizer.from_gguf(assets.native)
    tokenizer.PIECE_CACHE_MAX = 0  # no cross-request text piece retention in this mode
    template = ChatTemplate(assets.chat_template)
    tags = literal_tags(tokenizer.control_tokens)
    end_ids = end_token_ids(tokenizer)
    model_end = tokenizer.special_ids.get('tokenizer.ggml.eos_token_id')
    if model_end is not None:
        end_ids.add(model_end)
    end_ids = frozenset(end_ids)
    if not end_ids or any(not 0 <= token < len(tokenizer.tokens) for token in end_ids):
        raise ValueError('could not identify the loaded tokenizer end tokens')

    render_text, render_prompt = make_renderers(tokenizer, template, tags)
    compose = continuation_composer(tokenizer, render_text, end_ids)
    # Keep the first eight entries in the order every caller already reads them.  Picture staging also needs the
    # un-tokenized renderer, not render_prompt (which returns token IDs); both must share this tokenizer, template
    # and literal-tag view.  The ninth is the loaded template itself, which is what /props reports from.
    return len(tokenizer.tokens), render_prompt, tokenizer.token_bytes, end_ids, compose, tokenizer, tags, \
        render_text, template


def picture_stager_from_binding(binding, vision, root: Path):
    """Wire the image lane to the text renderer produced by this same text binding."""
    if len(binding) < 8:
        raise ValueError('picture serving requires the text renderer from text_binding')
    return picture_stager(binding[5], binding[7], binding[6], vision, root)


def picture_view(assets):
    """The tokenizer and literal tags the picture lane renders with, when the caller did not hand them over."""
    from strata_tokenizer import Tokenizer
    from serve.frontend import literal_tags
    tokenizer = Tokenizer.from_gguf(str(assets.native.resolve(strict=True)))
    tokenizer.PIECE_CACHE_MAX = 0
    return tokenizer, literal_tags(tokenizer.control_tokens)


_TAIL_TURNS = 8


def continuation_composer(tokenizer, render_text, end_ids):
    """Return the ids a faithful continuation must send, or None for the plain render.

    The template trims assistant content and re-tokenization is not guaranteed to
    reproduce the ids the engine committed, so the ids a lease actually committed are
    reused verbatim only when the messages are exactly the previous turn, the answer
    this server displayed, and new user turns. Nothing is searched for, copied from
    another owner, or guessed.
    """

    def compose(messages, record):
        prev_count, answer = record.prev_count, record.answer
        if prev_count < 1 or len(messages) <= prev_count + 1 or len(messages) - prev_count - 1 > _TAIL_TURNS:
            return None
        prior = messages[prev_count]
        if (set(prior) != {'role', 'content'} or prior['role'] != 'assistant' or prior['content'] != answer
                or any(m['role'] != 'user' for m in messages[prev_count + 1:])):
            return None
        if _turn_digest(messages[:prev_count]) != record.prev_sha:
            return None

        # Mark where the displayed answer sits in the template, and require that the
        # only difference between the marked and the real render is that answer.
        sentinel = 'strataContinuation' + secrets.token_hex(8)
        marked = messages[:prev_count] + [{'role': 'assistant', 'content': sentinel}]
        try:
            turn_end = render_text(marked, add_generation_prompt=False)[0]
            probe = render_text(marked + messages[prev_count + 1:])[0]
            canonical = render_text(messages)[0]
        except Exception:
            return None
        if turn_end.count(sentinel) != 1 or probe.count(sentinel) != 1:
            return None
        closing = turn_end.split(sentinel, 1)[1]
        tail = probe.split(sentinel, 1)[1]
        if not closing or not tail.startswith(closing) or probe.replace(sentinel, answer.strip()) != canonical:
            return None

        closing_ids = tokenizer.encode(closing, parse_special=True)
        if not closing_ids:
            return None
        committed, rest = record.ids, tokenizer.encode(tail[len(closing):], parse_special=True)
        vocab = len(tokenizer.tokens)
        if any(not 0 <= token < vocab for token in closing_ids) or any(not 0 <= token < vocab for token in rest):
            return None  # the committed ids were checked against this vocabulary by the wire client
        if committed[-1] in end_ids:
            # The engine already committed the closing marker as the end token.
            if closing_ids[0] != committed[-1]:
                return None
            suffix = closing_ids[1:] + rest
        else:
            suffix = closing_ids + rest
        return list(committed) + suffix if suffix else None

    return compose


class OrinListener(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 16
    allow_reuse_address = os.name != "nt"

    def __init__(self, port, handler, host='127.0.0.1'):
        self._requests = threading.BoundedSemaphore(16)
        super().__init__((host, port), handler)
        self.timeout = .2

    def process_request(self, request, client_address):
        if not self._requests.acquire(blocking=False):
            try:
                request.settimeout(.1)
                request.sendall(b'HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 0\r\n\r\n')
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._requests.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._requests.release()


def main(argv, *, lifecycle_event=None, interrupt_exit_code=0):
    parser = argparse.ArgumentParser(description='Run the opt-in Orin shared-KV OpenAI chat server.',
                                     allow_abbrev=False)
    for name in ('engine', 'pack', 'native', 'ple', 'expert-profile', 'chat-template', 'home'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--library-dir', type=Path, action='append', default=[])
    parser.add_argument('--model', required=True)
    parser.add_argument('--port', type=int, default=8095)
    parser.add_argument('--host', default='127.0.0.1', help='IPv4 bind host (default: 127.0.0.1)')
    parser.add_argument('--api-key', default=os.environ.get('STRATA_API_KEY', ''))
    parser.add_argument('--orin-shared-checkpoints', action='store_true')
    parser.add_argument('--orin-shared-mtp-batch', action='store_true')
    parser.add_argument('--mtp-runtime', type=Path, default=None)
    parser.add_argument('--spec', type=int, default=2, help='serial MTP window width (2 to 4; batch requires 2)')
    parser.add_argument('--orin-checkpoint-interval', type=int, default=None)
    parser.add_argument('--orin-checkpoint-slots', type=int, default=None)
    parser.add_argument('--orin-checkpoint-min-target', type=int, default=None)
    parser.add_argument('--orin-turn-token', type=int, default=None,
                        help='reserved: this engine does not support a turn-token override; omit to use its default')
    parser.add_argument('--orin-shared-picture-dir', default=None,
                        help='the directory the engine reads picture files from; pictures are accepted only with it')
    parser.add_argument('--vision-exe', type=Path, default=None, help='the image reader (strata-vision)')
    parser.add_argument('--vision-mmproj', type=Path, default=None, help="the model's mmproj file")
    parser.add_argument('--vision-cpu', action='store_true', help='read pictures on the processor, not the GPU')
    parser.add_argument('--orin-shared-sampling', action='store_true',
                        help='let a request name its own sampling (temperature, top_p, top_k, min_p, penalties, seed); '
                             'without it every request draws greedy')
    parser.add_argument('--orin-shared-prefix-cache', action='store_true',
                        help='keep an engine owner for a conversation between the stateless requests that name no '
                             'strata_lease, so the next turn of it can reuse what that owner already committed; '
                             'without it every such request owns its slot for its own length and gives it back')
    args = parser.parse_args(argv)
    if args.orin_shared_mtp_batch and args.orin_shared_checkpoints:
        parser.error('sampled-MTP batch mode does not support adaptive checkpoints')
    if args.orin_shared_mtp_batch and args.mtp_runtime is None:
        parser.error('--orin-shared-mtp-batch requires --mtp-runtime')
    if not 2 <= args.spec <= 4 or ((args.orin_shared_mtp_batch or args.mtp_runtime is None) and args.spec != 2):
        parser.error('--spec must be 2..4 with serial --mtp-runtime and 2 otherwise')
    if args.mtp_runtime is not None and not args.mtp_runtime.is_dir():
        parser.error('--mtp-runtime must name an existing directory')
    picture_inputs = (args.orin_shared_picture_dir is not None, args.vision_exe is not None,
                      args.vision_mmproj is not None)
    if any(picture_inputs) and not all(picture_inputs):
        parser.error('the picture lane needs --orin-shared-picture-dir, --vision-exe and --vision-mmproj together')
    if args.orin_shared_picture_dir is not None and args.orin_shared_mtp_batch:
        parser.error('sampled-MTP batch serving does not read pictures')
    if args.orin_shared_sampling and args.orin_shared_mtp_batch:
        parser.error('sampled-MTP batch serving names its sampling on each S_BATCH owner')
    checkpoint_bounds = (args.orin_checkpoint_interval is not None,
                         args.orin_checkpoint_slots is not None,
                         args.orin_checkpoint_min_target is not None,
                         args.orin_turn_token is not None)
    if any(checkpoint_bounds) and not args.orin_shared_checkpoints:
        parser.error('Orin checkpoint bounds require --orin-shared-checkpoints')
    if args.orin_turn_token is not None:
        parser.error('the integrated Orin engine does not support a turn-token override')
    checkpoint_interval = 4096 if args.orin_checkpoint_interval is None else args.orin_checkpoint_interval
    checkpoint_slots = 3 if args.orin_checkpoint_slots is None else args.orin_checkpoint_slots
    checkpoint_min_target = 2048 if args.orin_checkpoint_min_target is None else args.orin_checkpoint_min_target
    if sys.platform != 'linux' or not 0 <= args.port <= 65535 or not args.model or not args.host or not args.api_key.isascii():
        parser.error('Orin serving requires Linux, a valid host, port and model name, and an ASCII API key if supplied')
    if args.host != '127.0.0.1' and not args.api_key:
        parser.error('binding beyond 127.0.0.1 requires an API key (--api-key or STRATA_API_KEY)')
    assets = Assets(args.engine, args.pack, args.native, args.ple, args.expert_profile, args.chat_template,
                    args.orin_shared_checkpoints, checkpoint_interval, checkpoint_slots, checkpoint_min_target,
                    args.orin_shared_mtp_batch, args.mtp_runtime, args.orin_shared_picture_dir,
                    args.vision_mmproj, args.vision_exe, args.vision_cpu, args.orin_shared_sampling,
                    prefix_cache=args.orin_shared_prefix_cache, turn_token=args.orin_turn_token, spec=args.spec)
    stop = threading.Event()
    previous = {}
    process = client = lifecycle = vision = stderr_drain = handler = None
    picture_root = assets.picture_dir
    result = 1

    def terminate(_sig, _frame):
        stop.set()
        if lifecycle is None and client is not None:
            client.abort()  # unblock startup negotiation; no accepted sessions exist

    try:
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous[sig] = signal.signal(sig, terminate)
        env = engine_environment(args.home, args.library_dir)
        binding = text_binding(assets)
        vocab, render, token_bytes, end_ids, compose = binding[:5]
        # The template this server renders with: /props reports its text and capability flags, and a Qwen4 template is
        # what lets /api/health name the family (serve's own rule reads the same flag, server.py:10276-10277).
        template = binding[8] if len(binding) > 8 else None
        stage_pictures = None
        if picture_root is not None:
            picture_root.mkdir(parents=True, exist_ok=True)
            if not picture_root.is_dir():
                raise ValueError('the picture directory is not a directory')
            vision = build_picture_reader(assets)
            stage_pictures = picture_stager_from_binding(binding, vision, picture_root)
        command = assets.command(end_ids)
        if stop.is_set():
            raise InterruptedError
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, env=env, cwd=args.home)

        def ready():
            # The engine is up when its process is alive and this lifecycle has not failed.  It is read from the
            # record below too, which is built while the engine is still loading: with no lifecycle yet, nothing here
            # claims an engine that is not up.
            return process.poll() is None and lifecycle is not None and lifecycle.available()

        # This process's own record of its runs, built before the engine starts because the stderr drain writes into
        # it: the serving loop's per-commit lines are the only prompt-read position this lane gets (S_POLL carries
        # none), and they are what prefill_commit() turns into live.prompt_read, live.reused and the prompt-read rate
        # that GET /metrics, /metrics/prometheus and /v1/telemetry report.  The lifecycle's read-only views are
        # reached through the same name, resolved when a route reads them rather than when this is built.
        record = OrinMetrics(model=args.model, context=OWNER_CELLS, output_cap=MAX_OUTPUT_TOKENS,
                             ready=ready, vision=lambda: stage_pictures is not None,
                             queue_view=lambda: lifecycle.queue_view() if lifecycle is not None else None,
                             slot_view=lambda: lifecycle.slot_view() if lifecycle is not None else None,
                             chat_template=getattr(template, 'source', None),
                             chat_template_caps=getattr(template, 'caps', None),
                             family='qwen4' if getattr(template, '_is_qwen4', False) else None,
                             telemetry=serving_telemetry(os.environ))
        # The engine's stderr moves through this process so the one line the serving loop repeats per commit can be
        # kept out of the service log (engine_log_commits); everything else is written out unchanged.  The pipe is
        # drained from the start, including through the load, so the engine is never blocked by it, and every commit
        # of a prompt being read reaches this record as the engine writes it.
        stderr_drain = forward_engine_stderr(process, log_commits=engine_log_commits(os.environ),
                                             on_commit=record.prefill_commit)
        client = (MtpBatchClient(process, vocab_size=vocab) if args.orin_shared_mtp_batch
                  else Client(process, vocab_size=vocab))
        if stop.is_set():
            raise InterruptedError
        client.ready(timeout=1200.)
        if stop.is_set():
            raise InterruptedError
        lifecycle = Lifecycle(client, queue_limit=16, io_timeout=120., prefix_cache=assets.prefix_cache)

        tokenizer = binding[5] if len(binding) > 5 else None
        encode_text = (lambda text: tokenizer.encode(text, parse_special=True)) if callable(
            getattr(tokenizer, 'encode', None)) else None
        handler = create_handler(lifecycle, model=args.model, render_prompt=render,
                                 token_bytes=token_bytes, encode_text=encode_text, vocab_size=vocab,
                                 eos_ids=end_ids, api_key=args.api_key, ready=ready,
                                 continuation=compose, picture_stager=stage_pictures, sampling=assets.sampling,
                                 body_limit=(32 * 1024 * 1024 if stage_pictures is not None else 1024 * 1024),
                                 # the record the drain already writes into, not a second one for the routes to build
                                 metrics=record,
                                 cors_origins=serving_cors_origins(os.environ))
        with OrinListener(args.port, handler, host=args.host) as listener:
            host, port = listener.server_address[:2]
            print(f'[strata] Orin shared serving ready at http://{host}:{port}', flush=True)
            if assets.mtp_runtime is not None and not assets.mtp_batch:
                print(f'[strata] Orin shared serving serial MTP on: runtime={assets.mtp_runtime.resolve()} '
                      f'spec={assets.spec}', flush=True)
            if assets.checkpoints:
                print(f'[strata] Orin shared serving checkpoint chain on: a record every ' +
                      f'{assets.checkpoint_interval} cells, {assets.checkpoint_slots} records per owner, a record at ' +
                      f'least {assets.checkpoint_min_target} cells deep, and a record at every chat turn boundary ' +
                      ('named by token ' + str(assets.turn_token) if assets.turn_token is not None else
                       'named by token 248045, the token the Qwen chat template opens a turn with'), flush=True)
            if assets.sampling:
                print('[strata] Orin shared serving sampling lane open: a request that names temperature, top_p, '
                      'top_k, min_p, min_keep, a penalty or a seed hands them to the engine on that run\'s frame, '
                      'and a request that names none draws greedy', flush=True)
            if assets.prefix_cache:
                print('[strata] Orin shared serving prefix cache on: a request that names no strata_lease is offered '
                      'the idle owner this server last saw a matching conversation on, an owner whose committed cells '
                      'the prompt cannot extend is dropped and the same prompt retried on a fresh one, and a named '
                      'lease always takes an owner back from the cache first', flush=True)
                if not assets.checkpoints:
                    print('[strata] Orin shared serving prefix cache has no checkpoint chain behind it: reuse is the '
                          'exact one a prompt extends outright, and every trimmed or edited history costs a fresh '
                          'owner and a full prompt read (--orin-shared-checkpoints)', flush=True)
            if lifecycle_event is not None:
                try:
                    lifecycle_event('ready', {'host': host, 'port': port, 'model': args.model})
                except (OSError, ValueError):
                    pass
            while not stop.is_set() and ready():
                listener.handle_request()
            if not stop.is_set():
                raise WireError('shared engine exited; no automatic restart')
        result = interrupt_exit_code
    except (OSError, RuntimeError, ValueError) as exc:
        if stop.is_set() and lifecycle is None:
            result = interrupt_exit_code
        else:
            print(f'[strata] Orin shared serving: {exc}', file=sys.stderr, flush=True)
    finally:
        try:
            if vision is not None and hasattr(vision, 'stop'):
                vision.stop()          # the reader is a separate process; it is not left running
            if lifecycle is not None:
                lifecycle.close()
            elif client is not None:
                client.close()
            elif process is not None:
                process.kill()
                process.wait(timeout=2.)
        except (OSError, RuntimeError, subprocess.TimeoutExpired):
            result = 1
            print('[strata] Orin shared client cleanup was not confirmed', file=sys.stderr, flush=True)
        finally:
            # GET /metrics' machine sampler (STRATA_ORIN_TELEMETRY) runs on its own thread; it is stopped with this
            # process rather than left holding the exit.
            record = getattr(handler, 'metrics', None)
            if record is not None:
                record.close()
            if stderr_drain is not None:
                # The drain ends when the engine's stderr reaches EOF, which the close above causes.  Waiting a moment
                # lets the last lines out through this process; a drain still running after that is a daemon thread
                # and is not left holding the exit.
                stderr_drain.join(timeout=2.)
            for sig, old in previous.items():
                signal.signal(sig, old)
    return result
