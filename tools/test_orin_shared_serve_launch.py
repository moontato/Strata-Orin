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
    CheckpointLaunch parsed;
    if (!launch_arguments(argc, argv, &parsed)) return 2;
    if (!parsed.picture_dir.empty()) std::fprintf(stderr, "picture dir %s\n", parsed.picture_dir.c_str());
    if (parsed.sampling) std::fprintf(stderr, "sampling armed\n");
    WireOutput output;
    if (!output.open()) return 3;
    std::printf("library stdout\n");
    std::fprintf(stderr, "ordinary stderr\n");
    std::ostream wire(&output);
    wire << "S_READY 1 4 1048576 262144\n" << std::flush;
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
    '--ple-io', 'direct',
]


def check_prompt_tail_shape(engine):
    batch = (engine / 'include/strata/program/orin_shared_mtp_cuda.hpp').read_text()
    start = batch.index('bool final_prompt_rows(')
    end = batch.index('bool drop_owner(', start)
    prompt_tail = batch[start:end]
    assert 'run_prompt_tail_rows_serial(rows.data(), rows.size()' in prompt_tail
    assert 'run_rows_(&slot, 1, &row.token, &row.position, &target, err_)' in prompt_tail
    assert 'run_rows_(rows.data(), (int) rows.size()' not in prompt_tail
    assert 'verifier_.commit_slot_prefixes(keep_.data(), err_)' in prompt_tail
    decode = batch[batch.index('bool decode_batch_wave('):batch.index('bool finish_run(', batch.index('bool decode_batch_wave('))]
    assert 'sampled::make_plan' in decode
    assert 'run_rows_(slots_.data(), (int) slots_.size()' in decode


def check_graph_witness_scope(engine):
    source = (engine / 'src/program/generate.cpp').read_text()
    assert 'STRATA_ORIN_SERVE_GRAPH_WITNESS' not in source
    assert 'const bool graph_witness = o.orin_shared_kv;' in source
    before = source.index('graph_witness_before_warmup = graph_witness ? Verifier::graphs_made() : 0;')
    warmups = source.index('for (unsigned b = 0; b < owners.size(); ++b) {', before)
    ready = source.index('graph_witness_ready = graph_witness ? Verifier::graphs_made() : 0;', warmups)
    pump = source.index('serving::pump(std::cin, wire, adapter', ready)
    fence = source.index('if (!sync()) fatal("serving shutdown fence");', pump)
    report = source.index('strata: Orin serving graph witness: scope=Verifier::instantiate_evicting_attempts', fence)
    quit_gate = source.index('graph_witness && status == serving::Status::quit', fence)
    final = source.index('Verifier::graphs_made()', report)
    free_graphs = source.index('strata::core::session_graphs_free(gr);', final)
    assert before < warmups < ready < pump < fence < report < final < free_graphs
    assert fence < quit_gate < report
    assert 'before_warmup=%llu ready=%llu final=%llu' in source
    assert 'not a count of every CUDA capture or graph' in source
    assert '--orin-shared-kv' in ARGS


def check_sampling_gate(engine):
    """The serial sampling lane is closed unless the closed profile says otherwise, in both languages."""
    launch = (engine / 'include/strata/program/orin_shared_serve_launch.hpp').read_text()
    assert 'bool sampling = false;' in launch
    assert 'if (flag == "--orin-shared-sampling") {' in launch
    assert 'if (batch_mtp && sampling_seen) return false;' in launch
    assert 'parsed.sampling = sampling_seen;' in launch
    source = (engine / 'src/program/generate.cpp').read_text()
    usage = source.index('"  --orin-shared-sampling')
    armed = source.index('orin_shared_sampling_armed = orin_checkpoint_launch.sampling;')
    witness = source.index('strata: Orin serving sampling lane armed', armed)
    carried = source.index('if (orin_shared_sampling_armed) o.orin_shared_sampling = true;')
    conflict = source.index('strata: sampled-MTP serving names its sampling on each S_BATCH owner', carried)
    assert usage < armed < witness < carried < conflict
    # The witness prints only for an armed lane, so a launch that never names the switch reads as it always did.
    witness_guard = source.rindex('if (orin_shared_sampling_armed)', armed, witness)
    assert witness_guard < witness
    assert 'if (o.orin_shared_sampling && !o.orin_shared_kv)' in source


def check_pool_and_ple_io(engine):
    """The closed profile names --ple-io direct, and the engine lets an explicit --ple-io outrank its auto policy."""
    launch = (engine / 'include/strata/program/orin_shared_serve_launch.hpp').read_text()
    assert '{"--ple-io", "direct"},' in launch
    assert ARGS[ARGS.index('--ple-io') + 1] == 'direct'
    # The Python side names it too, so the launched engine is not left with the default that the policy may override.
    bootstrap = Path(__file__).resolve().parents[1] / 'terminal/serve/server_parts/orin_shared_bootstrap.py'
    boot = bootstrap.read_text()
    assert "'--ple-io', 'direct'" in boot
    # generate.cpp: the auto residency policy is entered only when --ple-io was not given, and the slow-direct
    # fallback switches mode only when it was not given either.
    source = (engine / 'src/program/generate.cpp').read_text()
    explicit = source.index('o.ple_io = next("--ple-io"); o.ple_io_explicit = true;')
    policy = source.index('if (pio.mode == strata::kernels::PleIo::Direct && !o.ple_io_explicit) {', explicit)
    fallback = source.index('bool auto_mmap = !o.ple_io_explicit;', policy)
    assert explicit < policy < fallback
    pool = (engine / 'include/strata/core/orin_shared_kv_pool.hpp').read_text()
    assert 'static constexpr uint32_t physical_cells = 1048576;' in pool
    assert 'static constexpr uint32_t conversation_cells = 262144;' in pool
    q8 = (engine / 'include/strata/core/orin_shared_q8.hpp').read_text()
    assert 'constexpr uint64_t kOrinSharedKvCells = OrinSharedKvPool::physical_cells;' in q8
    assert 'constexpr uint64_t kOrinSharedQ8PayloadBytes = kOrinSharedKvCells * kOrinSharedKvBytesPerCell;' in q8
    # The cells the KV slots are counted from and the cells the payload is sized from are the same constant.
    layer = (engine / 'src/core/layer.cpp').read_text()
    assert layer.count('p.slots = (int64_t) strata::core::kOrinSharedKvCells / s.page_size;') == 2
    session = (engine / 'src/core/session.cpp').read_text()
    assert '2ull * strata::core::kOrinSharedKvCells * g.n_head_kv * g.head_dim * 33 / 32' in session
    assert 'return orin_q4_lite(g) ? strata::core::kOrinSharedQ8PayloadBytes : 0;' in session


def main():
    engine = Path(__file__).resolve().parents[1] / 'engine'
    check_graph_witness_scope(engine)
    check_prompt_tail_shape(engine)
    check_sampling_gate(engine)
    check_pool_and_ple_io(engine)
    with tempfile.TemporaryDirectory(prefix='orin-serve-launch-') as scratch:
        source, binary = (Path(scratch) / name for name in ('probe.cpp', 'probe'))
        source.write_text(TEST)
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-Wall', '-Wextra', '-Werror',
                        '-I', engine / 'include', source, '-o', binary], check=True, timeout=30)
        good = subprocess.run([binary, *ARGS], capture_output=True, check=True, timeout=5)
        assert good.stdout == b'S_READY 1 4 1048576 262144\n', good.stdout
        assert set(good.stderr.splitlines()) == {b'library stdout', b'ordinary stderr'}, good.stderr
        checkpoint_good = ARGS + ['--orin-shared-checkpoints', '--checkpoint-policy', 'adaptive',
                                  '--orin-checkpoint-interval', '4096', '--orin-checkpoint-slots', '3',
                                  '--orin-checkpoint-min-target', '2048']
        checkpoint = subprocess.run([binary, *checkpoint_good], capture_output=True, check=True, timeout=5)
        assert checkpoint.stdout == good.stdout and checkpoint.stderr == good.stderr, checkpoint
        mtp_good = ARGS + ['--orin-shared-mtp-batch', '--mtp', '/test/mtp', '--stop-eos',
                           '--eos-ids', '248044,248046']
        mtp = subprocess.run([binary, *mtp_good], capture_output=True, check=True, timeout=5)
        assert mtp.stdout == good.stdout and mtp.stderr == good.stderr, mtp
        # The picture directory is opt-in on the serial profile: it reaches the parsed launch, and nothing else
        # about the run changes.  On the sampled-MTP profile it is refused - that backend takes no picture.
        picture = subprocess.run([binary, *ARGS, '--orin-shared-picture-dir', '/test/pictures'],
                                 capture_output=True, check=True, timeout=5)
        assert picture.stdout == good.stdout, picture.stdout
        assert set(picture.stderr.splitlines()) == {b'library stdout', b'ordinary stderr',
                                                    b'picture dir /test/pictures'}, picture.stderr
        picture_checkpoint = subprocess.run([binary, *checkpoint_good, '--orin-shared-picture-dir', '/test/pictures'],
                                            capture_output=True, check=True, timeout=5)
        assert picture_checkpoint.stdout == good.stdout, picture_checkpoint.stdout
        assert set(picture_checkpoint.stderr.splitlines()) == {b'library stdout', b'ordinary stderr',
                                                               b'picture dir /test/pictures'}, picture_checkpoint.stderr
        # The sampling switch is opt-in on the serial profile and changes nothing else about the launch: the same
        # wire pipe, the same frames, one extra line on stderr saying the lane is open.
        sampling = subprocess.run([binary, *ARGS, '--orin-shared-sampling'], capture_output=True, check=True, timeout=5)
        assert sampling.stdout == good.stdout, sampling.stdout
        assert set(sampling.stderr.splitlines()) == {b'library stdout', b'ordinary stderr',
                                                     b'sampling armed'}, sampling.stderr
        sampling_checkpoint = subprocess.run([binary, *checkpoint_good, '--orin-shared-sampling'],
                                             capture_output=True, check=True, timeout=5)
        assert sampling_checkpoint.stdout == good.stdout, sampling_checkpoint.stdout
        assert set(sampling_checkpoint.stderr.splitlines()) == {b'library stdout', b'ordinary stderr',
                                                                b'sampling armed'}, sampling_checkpoint.stderr
        sampling_picture = subprocess.run([binary, *ARGS, '--orin-shared-picture-dir', '/test/pictures',
                                           '--orin-shared-sampling'], capture_output=True, check=True, timeout=5)
        assert sampling_picture.stdout == good.stdout, sampling_picture.stdout
        assert set(sampling_picture.stderr.splitlines()) == {b'library stdout', b'ordinary stderr',
                                                             b'picture dir /test/pictures',
                                                             b'sampling armed'}, sampling_picture.stderr
        for bad in [ARGS[1:], ARGS[:-1], ARGS[:-2], ARGS + ['--serve'], ARGS + ['--help'],
                    ARGS + ['--mtp', '/test/mtp'],
                    ARGS + ['--orin-shared-mtp-batch'],
                    mtp_good + ['--orin-shared-checkpoints'],
                    ARGS + ['--orin-four-slot-probe'], ARGS + ['--orin-two-owner-probe'],
                    checkpoint_good + ['--orin-shared-checkpoints'],
                    ARGS + ['--orin-shared-checkpoints', '--orin-shared-checkpoints'],
                    ARGS + ['--orin-shared-checkpoints', '--checkpoint-policy', 'fixed'],
                    ARGS + ['--checkpoint-policy', 'adaptive'],
                    ARGS + ['--orin-checkpoint-interval', '1'],
                    ARGS + ['--orin-shared-checkpoints', '--orin-checkpoint-interval', '0'],
                    ARGS + ['--orin-shared-checkpoints', '--orin-checkpoint-slots', '1'],
                    ARGS + ['--orin-shared-checkpoints', '--orin-checkpoint-slots', '5'],
                    ARGS + ['--orin-shared-checkpoints', '--orin-checkpoint-min-target', '0'],
                    mtp_good + ['--orin-shared-picture-dir', '/test/pictures'],
                    ARGS + ['--orin-shared-picture-dir'],
                    ARGS + ['--orin-shared-picture-dir', 'test/pictures'],
                    ARGS + ['--orin-shared-picture-dir', './test/pictures'],
                    ARGS + ['--orin-shared-picture-dir', '/test/pictures/'],
                    ARGS + ['--orin-shared-picture-dir', '--serve'],
                    ARGS + ['--orin-shared-picture-dir', ''],
                    ARGS + ['--orin-shared-picture-dir', '/test/pictures',
                            '--orin-shared-picture-dir', '/test/other'],
                    ARGS + ['--orin-shared-sampling', '--orin-shared-sampling'],
                    ARGS + ['--serve', '--orin-shared-sampling', '--orin-shared-kv'] + ARGS[2:],
                    mtp_good + ['--orin-shared-sampling'],
                    mtp_good[:2] + ['--orin-shared-sampling'] + mtp_good[2:],
                    ARGS[:ARGS.index('--temperature')] + ['--temperature', '0.7'] +
                    ARGS[ARGS.index('--temperature') + 2:] + ['--orin-shared-sampling'],
                    ARGS[:ARGS.index('--temperature')] + ['--temperature', '1'] +
                    ARGS[ARGS.index('--temperature') + 2:],
                    ['8192garbage' if v == '8192' else v for v in ARGS],
                    ['--serve' if v == '/test/pack' else v for v in ARGS],
                    ['1' if i == ARGS.index('--prompt-cache') + 1 else v for i, v in enumerate(ARGS)]]:
            result = subprocess.run([binary, *bad], capture_output=True, timeout=5)
            assert result.returncode == 2 and not result.stdout and not result.stderr, result
    print('Orin serving launch profile (closed profile pins --ple-io direct over the engine\'s auto PLE residency '
          'policy), 1048576-cell shared pool sized from one constant, picture-directory opt-in, sampling-switch '
          'opt-in, prompt-tail isolation and opt-in graph-witness fence ordering passed')


if __name__ == '__main__':
    main()
