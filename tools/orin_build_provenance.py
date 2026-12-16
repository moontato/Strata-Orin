#!/usr/bin/env python3
"""Audit a fresh-build record, not a seal or authorization to reuse objects.

The receipt is a caller assertion: its success, freshness and log contents are not
independently proven. Capture and verification do not run a build or board test.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

FORMAT = 'strata-orin-build-provenance-v1'
ENV_ALLOWLIST = {'PATH', 'HOME', 'LANG', 'LC_ALL', 'CUDA_HOME', 'CUDA_PATH', 'CUDACXX', 'CMAKE_GENERATOR', 'CMAKE_PREFIX_PATH', 'CC', 'CXX', 'CUDAHOSTCXX', 'TMPDIR', 'LD_LIBRARY_PATH'}


class ProvenanceError(Exception):
    pass


def require(ok, message):
    if not ok:
        raise ProvenanceError(message)


def keys(value, required):
    require(isinstance(value, dict) and set(value) == set(required), 'missing or unexpected document fields')


def absolute(value, directory=False):
    require(isinstance(value, str) and value and os.path.isabs(value), 'absolute path required')
    path = Path(value)
    require(str(path) == value and os.path.normpath(value) == value and path.resolve(strict=True) == path, 'non-normalized or symlink path')
    require(path.is_dir() if directory else path.is_file(), 'invalid path type')
    return path


def relative(value):
    require(isinstance(value, str) and value and not value.startswith('/') and '\x00' not in value, 'invalid relative path')
    require(all(p not in ('', '.', '..', '.git') for p in value.split('/')), 'unsafe relative path')
    return value


def digest_ok(value, length=64):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{%d}' % length, value) is not None


def file_hash(path, git_blob=False):
    st = path.lstat()
    require(stat.S_ISREG(st.st_mode), f'not a regular file: {path}')
    h = hashlib.sha256()
    blob = hashlib.sha1() if git_blob else None
    if blob:
        blob.update(f'blob {st.st_size}\0'.encode())
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        before = os.fstat(stream.fileno())
        def identity(info):
            return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        require(identity(st) == identity(before), f'file changed while opening: {path}')
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
            if blob:
                blob.update(chunk)
        require(identity(before) == identity(os.fstat(stream.fileno())), f'file changed during digest: {path}')
    return h.hexdigest(), blob.hexdigest() if blob else None


def inventory(root):
    result = []
    def failed(error):
        raise error
    for base, dirs, files in os.walk(root, followlinks=False, onerror=failed):
        for name in dirs + files:
            p = Path(base) / name
            rel = relative(p.relative_to(root).as_posix())
            st = p.lstat()
            require(not stat.S_ISLNK(st.st_mode), f'symlink refused: {p}')
            if stat.S_ISREG(st.st_mode):
                result.append({'path': rel, 'mode': format(stat.S_IMODE(st.st_mode), '04o'), 'size': st.st_size, 'sha256': file_hash(p)[0]})
            else:
                require(stat.S_ISDIR(st.st_mode), f'unsupported entry: {p}')
    return sorted(result, key=lambda x: x['path'])


def git(git_dir, *args):
    env = {'PATH': '/usr/bin:/bin', 'LC_ALL': 'C', 'GIT_NO_REPLACE_OBJECTS': '1',
           'GIT_CONFIG_NOSYSTEM': '1', 'GIT_CONFIG_GLOBAL': '/dev/null'}
    result = subprocess.run(['/usr/bin/git', '--git-dir', str(git_dir), *args], capture_output=True, env=env)
    require(result.returncode == 0, 'git command failed: ' + ' '.join(args))
    return result.stdout


def source_identity(root, git_dir, commit, tree, entries):
    require(digest_ok(commit, 40) and digest_ok(tree, 40), 'full SHA-1 commit and tree required')
    require(git(git_dir, 'rev-parse', '--verify', 'HEAD^{commit}').strip().decode() == commit and
            git(git_dir, 'rev-parse', '--verify', commit + '^{tree}').strip().decode() == tree, 'git HEAD/commit/tree mismatch')
    expected = {}
    for row in git(git_dir, 'ls-tree', '-rz', '--full-tree', commit).split(b'\0'):
        if not row:
            continue
        header, name = row.split(b'\t', 1)
        mode, kind, oid = header.decode('ascii').split(' ')
        rel = relative(os.fsdecode(name))
        require(kind == 'blob' and mode in ('100644', '100755') and rel not in expected, 'unsupported git tree entry')
        expected[rel] = (mode, oid)
    require(isinstance(entries, list) and entries and expected, 'empty source manifest or tree')
    found = {}
    for item in entries:
        keys(item, ('path', 'mode', 'oid', 'sha256'))
        rel = relative(item['path'])
        require(rel not in found and digest_ok(item['oid'], 40) and digest_ok(item['sha256']), 'duplicate or malformed source entry')
        found[rel] = (item['mode'], item['oid'])
    require(found == expected, 'manifest does not match complete git tree')
    actual = {x['path']: x for x in inventory(root)}
    require(set(actual) == set(found), 'export file set mismatch')
    for item in entries:
        rel = item['path']
        require(actual[rel]['mode'] == item['mode'][-4:] and actual[rel]['sha256'] == item['sha256'] and
                file_hash(root / rel, True)[1] == item['oid'], f'exported source mismatch: {rel}')
    return sorted(entries, key=lambda x: x['path'])


def record_file(root, rel):
    relative(rel)
    p = root / rel
    absolute(str(p))
    st = p.lstat()
    return {'path': rel, 'mode': format(stat.S_IMODE(st.st_mode), '04o'), 'size': st.st_size, 'sha256': file_hash(p)[0]}


def audit(source, build, git_dir, commit, tree, entries, meta, receipt):
    source, build, git_dir = absolute(source, True), absolute(build, True), absolute(git_dir, True)
    roots = (source, build, git_dir)
    require(not any(a == b or a in b.parents or b in a.parents
                    for i, a in enumerate(roots) for b in roots[i+1:]), 'source, build and Git roots must not overlap')
    entries = source_identity(source, git_dir, commit, tree, entries)
    keys(meta, ('configure_argv', 'compile_argv', 'working_directory', 'environment', 'tools', 'logs', 'compile_commands', 'cmake_cache'))
    cwd = absolute(meta['working_directory'], True)
    for field in ('configure_argv', 'compile_argv'):
        require(isinstance(meta[field], list) and meta[field] and all(isinstance(x, str) and x for x in meta[field]), 'invalid argv')
    env = meta['environment']
    require(isinstance(env, dict) and all(k in ENV_ALLOWLIST and isinstance(v, str) for k, v in env.items()), 'invalid environment')
    require(isinstance(meta['tools'], list) and meta['tools'], 'tools required')
    seen = set()
    for tool in meta['tools']:
        keys(tool, ('name', 'path', 'sha256'))
        require(isinstance(tool['name'], str) and tool['name'] and tool['name'] not in seen and digest_ok(tool['sha256']), 'invalid tool')
        seen.add(tool['name'])
        require(file_hash(absolute(tool['path']))[0] == tool['sha256'], 'tool identity mismatch')
    require(isinstance(meta['logs'], list) and meta['logs'] and len(set(meta['logs'])) == len(meta['logs']), 'logs required')
    logs = [record_file(cwd, rel) for rel in meta['logs']]
    keys(receipt, ('status', 'sm87', 'fresh', 'executable', 'executable_sha256', 'log'))
    require(receipt['status'] == 'success' and receipt['sm87'] is True and receipt['fresh'] is True and receipt['log'] in meta['logs'], 'fresh successful SM87 receipt and its log required')
    require(digest_ok(receipt['executable_sha256']), 'invalid executable digest')
    files = inventory(build)
    bypath = {x['path']: x for x in files}
    for field, basename in (('compile_commands', 'compile_commands.json'), ('cmake_cache', 'CMakeCache.txt')):
        rel = relative(meta[field])
        require(Path(rel).name == basename and rel in bypath, 'required CMake output missing')
    exe = relative(receipt['executable'])
    require(exe in bypath and int(bypath[exe]['mode'], 8) & 0o111 and
            bypath[exe]['sha256'] == receipt['executable_sha256'], 'receipt executable mismatch')
    return {'format': FORMAT, 'source_root': str(source), 'build_root': str(build), 'git_dir': str(git_dir),
            'source': {'commit': commit, 'tree': tree, 'files': entries}, 'metadata': meta, 'receipt': receipt,
            'build_files': files, 'log_files': logs,
            'external_closure': {'complete': False, 'missing': ['system headers/libraries, toolkit dependency closure, runtime-loaded inputs, and dependencies not represented by captured build files are not proven']}, 'reuse_allowed': False}


def load(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def verify(doc):
    keys(doc, ('format', 'source_root', 'build_root', 'git_dir', 'source', 'metadata', 'receipt', 'build_files', 'log_files', 'external_closure', 'reuse_allowed'))
    require(doc['format'] == FORMAT and doc['reuse_allowed'] is False, 'invalid provenance format or reuse flag')
    keys(doc['source'], ('commit', 'tree', 'files'))
    s = doc['source']
    current = audit(doc['source_root'], doc['build_root'], doc['git_dir'], s['commit'], s['tree'], s['files'], doc['metadata'], doc['receipt'])
    require(doc == current, 'capture differs from audited files or required records')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    c = sub.add_parser('capture')
    for flag in ('source', 'build', 'source-manifest', 'metadata', 'receipt', 'commit', 'tree', 'output'):
        c.add_argument('--' + flag, required=True)
    c.add_argument('--git-dir', required=True, help='absolute repository directory')
    v = sub.add_parser('verify')
    v.add_argument('capture')
    args = parser.parse_args()
    try:
        if args.command == 'verify':
            verify(load(args.capture))
        else:
            with open(args.source_manifest, encoding='utf-8') as stream:
                entries = [json.loads(line) for line in stream if line.strip()]
            git_dir = args.git_dir
            doc = audit(args.source, args.build, git_dir, args.commit, args.tree, entries, load(args.metadata), load(args.receipt))
            output = Path(args.output)
            parent = absolute(str(output.parent), True)
            require(output.name not in ('', '.', '..') and str(output) == str(parent / output.name), 'invalid output path')
            for root in (Path(doc['source_root']), Path(doc['build_root']), Path(doc['git_dir'])):
                require(output != root and root not in output.parents, 'output must be outside audited roots')
            with output.open('x', encoding='utf-8') as stream:
                json.dump(doc, stream, indent=2, sort_keys=True)
                stream.write('\n')
        print('ok')
        return 0
    except (ProvenanceError, OSError, ValueError, TypeError, KeyError, UnicodeError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
