#!/usr/bin/env python3
"""Host-only tests for the Orin serving startup arguments and protocol pipe."""
import os
from pathlib import Path
import subprocess
import tempfile

TEST = r'''
#include "strata/program/orin_shared_serve_launch.hpp"
#include <cstdio>
#include <iostream>
int main(int argc, char** argv) {
    using namespace strata::program::orin_shared_serve;
    if (!launch_arguments(argc, argv)) return 2;
    WireOutput output;
    if (!output.open()) return 3;
    std::printf("library stdout\n");
    std::fprintf(stderr, "ordinary stderr\n");
    std::ostream wire(&output);
    wire << "S_READY 1 4 524288 262144\n" << std::flush;
    return wire ? 0 : 4;
}
'''
ARGS = [
    '--serve', '--orin-shared-kv', '--pack', '/test/pack', '--native', '/test/model',
    '--native-dense-gguf', '/test/model', '--ple-gguf', '/test/ple', '--expert-profile', '/test/profile',
    '--expert-cache-zero', '--no-prefill-borrow', '--max-context', '262144', '--kv', 'int8',
    '--spec', '2', '--prefill', '1024', '--temperature', '0', '--pcie-mode', 'direct', '--pcie-frac', '1',
    '--adapt-swaps', '0', '--suffix-draft', '0', '--lookup-chain', '0', '--vram-reserve-mib', '8192',
    '--prompt-cache', '0', '--conversation-cache-mib', '0', '--conversation-cache-slots', '0',
]


def main():
    engine = Path(__file__).resolve().parents[1] / 'engine'
    with tempfile.TemporaryDirectory(prefix='orin-serve-launch-') as scratch:
        source, binary = (Path(scratch) / name for name in ('probe.cpp', 'probe'))
        source.write_text(TEST)
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-Wall', '-Wextra', '-Werror',
                        '-I', engine / 'include', source, '-o', binary], check=True, timeout=30)
        good = subprocess.run([binary, *ARGS], capture_output=True, check=True, timeout=5)
        assert good.stdout == b'S_READY 1 4 524288 262144\n', good.stdout
        assert set(good.stderr.splitlines()) == {b'library stdout', b'ordinary stderr'}, good.stderr
        for bad in [ARGS[1:], ARGS[:-1], ARGS[:-2], ARGS + ['--serve'], ARGS + ['--help'],
                    ARGS + ['--orin-four-slot-probe'], ARGS + ['--orin-two-owner-probe'],
                    ['8192garbage' if v == '8192' else v for v in ARGS],
                    ['--serve' if v == '/test/pack' else v for v in ARGS],
                    ['1' if i == ARGS.index('--prompt-cache') + 1 else v for i, v in enumerate(ARGS)]]:
            result = subprocess.run([binary, *bad], capture_output=True, timeout=5)
            assert result.returncode == 2 and not result.stdout and not result.stderr, result
    print('Orin serving launch profile: explicit opt-in, forbidden arguments, and wire stdout isolation passed')


if __name__ == '__main__':
    main()
