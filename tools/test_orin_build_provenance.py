import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).with_name('orin_build_provenance.py')


def run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], text=True, capture_output=True)


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def case(tmp_path):
    repo, src, build, phase = (tmp_path / x for x in ('repo', 'source', 'run/build', 'run/phase'))
    repo.mkdir(); src.mkdir(); build.mkdir(parents=True); phase.mkdir()
    subprocess.run(['git', 'init', '-q', str(repo)], check=True)
    put(repo / 'input.cu', b'int x;\n')
    put(repo / 'dir/script', b'#!/bin/sh\n')
    (repo / 'dir/script').chmod(0o755)
    subprocess.run(['git', '-C', str(repo), 'add', '.'], check=True)
    subprocess.run(['git', '-C', str(repo), '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-qm', 'fixture'], check=True)
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args])
    commit = git('rev-parse', 'HEAD').decode().strip()
    tree = git('rev-parse', 'HEAD^{tree}').decode().strip()
    bare = tmp_path / 'objects.git'
    subprocess.run(['git', 'clone', '-q', '--bare', str(repo), str(bare)], check=True)
    rows = []
    for row in git('ls-tree', '-rz', 'HEAD').split(b'\0'):
        if not row: continue
        header, name = row.split(b'\t')
        mode, _, oid = header.decode().split()
        data = git('cat-file', 'blob', oid)
        rel = name.decode()
        put(src / rel, data); (src / rel).chmod(int(mode[-3:], 8))
        rows.append(dict(path=rel, mode=mode, oid=oid, sha256=sha(data)))
    manifest = tmp_path / 'source-blobs.jsonl'
    manifest.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    for rel, data in [('compile_commands.json', b'[]'), ('CMakeCache.txt', b'cache'), ('bin/probe', b'binary')]:
        put(build / rel, data)
    (build / 'bin/probe').chmod(0o755)
    put(phase / 'compile.log', b'ok'); put(phase / 'native.log', b'pass')
    tool = tmp_path / 'compiler'; put(tool, b'tool')
    meta = dict(configure_argv=['cmake', '-S', str(src), '-B', str(build)], compile_argv=['cmake', '--build', str(build)], working_directory=str(tmp_path / 'run'), environment={'TMPDIR': '/tmp', 'LD_LIBRARY_PATH': '/lib'}, tools=[dict(name='compiler', path=str(tool), sha256=sha(b'tool'))], logs=['phase/compile.log', 'phase/native.log'], compile_commands='compile_commands.json', cmake_cache='CMakeCache.txt')
    receipt = dict(status='success', sm87=True, fresh=True, executable='bin/probe', executable_sha256=sha(b'binary'), log='phase/native.log')
    metadata, rec, output = (tmp_path / x for x in ('metadata.json', 'receipt.json', 'capture.json'))
    metadata.write_text(json.dumps(meta)); rec.write_text(json.dumps(receipt))
    args = ('capture', '--source', src, '--build', build, '--git-dir', bare, '--source-manifest', manifest, '--metadata', metadata, '--receipt', rec, '--commit', commit, '--tree', tree, '--output', output)
    return locals()


def test_capture_verify_and_changed_files(case):
    assert run(*case['args']).returncode == 0
    doc = json.loads(case['output'].read_text())
    assert doc['reuse_allowed'] is False and doc['metadata']['working_directory'] == str(case['tmp_path'] / 'run')
    assert run('verify', case['output']).returncode == 0
    put(case['phase'] / 'native.log', b'changed')
    assert run('verify', case['output']).returncode == 2


@pytest.mark.parametrize('change', ['missing', 'extra', 'mode', 'bytes', 'symlink', 'duplicate', 'oid', 'unsafe', 'sha'])
def test_source_tampering_rejected(case, change):
    src, rows, manifest = case['src'], case['rows'], case['manifest']
    if change == 'missing': rows.pop()
    elif change == 'extra': put(src / 'extra', b'x')
    elif change == 'mode': (src / 'input.cu').chmod(0o755)
    elif change == 'bytes': put(src / 'input.cu', b'bad')
    elif change == 'symlink':
        (src / 'input.cu').unlink(); (src / 'input.cu').symlink_to(case['tool'])
    elif change == 'duplicate': rows.append(rows[0])
    elif change == 'oid': rows[0]['oid'] = '0' * 40
    elif change == 'unsafe': rows[0]['path'] = '../escape'
    elif change == 'sha': rows[0]['sha256'] = '0' * 64
    manifest.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    assert run(*case['args']).returncode == 2


@pytest.mark.parametrize('field', ['metadata', 'receipt', 'source', 'log_files'])
def test_stripped_document_rejected(case, field):
    assert run(*case['args']).returncode == 0
    doc = json.loads(case['output'].read_text()); del doc[field]
    case['output'].write_text(json.dumps(doc))
    assert run('verify', case['output']).returncode == 2


def test_receipt_tool_and_output(case):
    receipt = case['receipt']; receipt['fresh'] = False
    case['rec'].write_text(json.dumps(receipt))
    assert run(*case['args']).returncode == 2
    receipt['fresh'] = True; case['rec'].write_text(json.dumps(receipt))
    assert run(*case['args']).returncode == 0
    original = case['output'].read_bytes()
    assert run(*case['args']).returncode == 2
    assert case['output'].read_bytes() == original
    put(case['tool'], b'changed')
    assert run('verify', case['output']).returncode == 2


def test_build_symlink_and_output_inside_build_refused(case):
    (case['build'] / 'escape').symlink_to(case['tmp_path'], target_is_directory=True)
    assert run(*case['args']).returncode == 2
    (case['build'] / 'escape').unlink()
    args = list(case['args']); args[-1] = case['build'] / 'capture.json'
    assert run(*args).returncode == 2
    args[-1] = case['tmp_path'] / 'run' / 'capture.json'
    assert run(*args).returncode == 0
    assert run('verify', args[-1]).returncode == 0


def test_receipt_without_executable_mode_refused(case):
    (case['build'] / 'bin/probe').chmod(0o644)
    assert run(*case['args']).returncode == 2
