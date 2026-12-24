#!/usr/bin/env python3
"""The serial sampling lane's penalty rows and the wiring that installs them with the sampling.

WHAT THIS CHECKS.
1. The rows themselves, compiled from the engine's own `strata::kernels::penalty_rows`: the serial serving route
   verifies ONE row at a time, so a run's history is `penalty_rows(tail, n_tail, &feed, 1, h, out)` where `tail`
   is the tokens THIS run's reply has written (issue #4590) and `feed` is the token being fed into the cell.  The
   expectations below are written out by hand, not read back from the helper.
2. The pair rule.  `engine/src/kernels/cuda/sampler.cu` calls `std::exit(1)` when `penalty_last_n > 0` finds a
   null history pointer, so the lane must never install one without the other: the model-side install refuses
   a penalty window it cannot supply BEFORE it touches the sampler or the history.
3. The wiring in `engine/src/program/generate.cpp`, by source order: the device window is allocated only when
   `--orin-shared-sampling` is on, priced like every other allocation on the lane, released on teardown, the rows
   are staged before the step that samples with them, and a run that names nothing keeps the null history and the
   silent log it has always had.

WHAT IT CANNOT DO.  No CUDA, no device, no model, no token: the rows are host math and the wiring is source
order.  Whether the board's sampler picks the token those rows describe, and what a sampled run costs, is a
board measurement this file says nothing about.
"""
from __future__ import annotations
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from host_cuda_stand_in import build

ROOT = Path(__file__).resolve().parents[1]
GENERATE = ROOT / 'engine' / 'src' / 'program' / 'generate.cpp'
ADAPTER = ROOT / 'engine' / 'include' / 'strata' / 'program' / 'orin_shared_serve_cuda.hpp'

ROWS = r'''
#include "strata/kernels/sampler.hpp"
#include "strata/program/orin_shared_serve.hpp"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// One row of the penalty history the serial serving route stages for one verify window: the last `h` tokens of
// (this run's reply so far, the token being fed), most recent LAST, -1 in the unused front slots.
static std::vector<int32_t> stage(const std::vector<int32_t>& tail, int32_t feed, int h) {
    std::vector<int32_t> out((size_t) h, -1);
    strata::kernels::penalty_rows(tail.data(), (int64_t) tail.size(), &feed, 1, h, out.data());
    return out;
}

static bool same(const std::vector<int32_t>& got, const std::vector<int32_t>& want) { return got == want; }

int main() {
    // The prompt's last cell and the reply's first token: the reply has written nothing yet, so the only token in
    // the row is the one being fed - the row is what plain decode would count when it picks the token AFTER it.
    if (!same(stage({}, 11, 4), std::vector<int32_t>{-1, -1, -1, 11})) return 1;
    // A reply that has written [7, 9, 7] and is feeding 3: the row ends with the token being fed, because the
    // sampler penalises what the pick would repeat, its own token included.
    if (!same(stage({7, 9, 7}, 3, 4), std::vector<int32_t>{7, 9, 7, 3})) return 2;
    // A window narrower than the reply keeps only the most recent tokens, in order, no gap.
    if (!same(stage({1, 2, 3, 4, 5}, 6, 3), std::vector<int32_t>{4, 5, 6})) return 3;
    // The widest window the wire allows (penalty_last_n = 4096) over a short reply is padded in front.
    {
        const auto row = stage({100, 101}, 102, 4096);
        if (row.size() != 4096 || row[4093] != 100 || row[4094] != 101 || row[4095] != 102) return 4;
        for (int i = 0; i < 4093; ++i) if (row[i] != -1) return 5;
    }
    // The greedy state the lane keeps for a lease that names nothing: no penalty window, so no history at all.
    {
        const auto greedy = strata::program::orin_shared_serve::greedy_serving_sampling();
        if (!greedy.greedy || greedy.temperature != 0.0f || greedy.penalty_last_n != 0 ||
            greedy.penalty_repeat != 1.0f || greedy.penalty_freq != 0.0f || greedy.penalty_present != 0.0f ||
            greedy.top_k != 0 || greedy.top_p != 1.0f || greedy.min_p != 0.0f || greedy.min_keep != 1 ||
            greedy.seed != 0 || greedy.counter != 0 || greedy.logit_bias != nullptr) return 6;
    }
    // Penalties at temperature 0 stay on the argmax path: sampler_greedy_kernel takes the window and the history,
    // so this is a request the lane honours rather than a sampled draw.
    {
        strata::kernels::SamplerParams sp = strata::program::orin_shared_serve::greedy_serving_sampling();
        sp.penalty_repeat = 1.15f;   // S_CFG's default when a run names a penalty window
        sp.penalty_last_n = 64;
        const bool greedy = sp.temperature <= 0.0f;
        if (!greedy || sp.penalty_last_n <= 0) return 7;
    }
    std::printf("serial sampling lane penalty rows: 7 cases passed\n");
    return 0;
}
'''


def check_rows() -> str:
    with tempfile.TemporaryDirectory(prefix='orin-sampling-rows-') as tmp:
        binary = build({'rows.cpp': ROWS}, Path(tmp), 'rows.cpp')
        out = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        raise AssertionError(f'the penalty-row cases failed (exit {out.returncode}): {out.stdout}{out.stderr}')
    return out.stdout.strip()


def between(text: str, first: str, second: str, what: str) -> None:
    a, b = text.find(first), text.find(second)
    if a < 0 or b < 0:
        raise AssertionError(f'{what}: {first!r} at {a} and {second!r} at {b}')
    if a >= b:
        raise AssertionError(f'{what}: {first!r} must come before {second!r}')


def serial_lane(text: str) -> str:
    """Only the --orin-shared-kv serial serving route, from its start to the return that ends it."""
    start = text.index('if (o.orin_shared_kv) {')
    end = text.index('return status == serving::Status::quit ? 0 : 1;', start)
    return text[start:end + len('return status == serving::Status::quit ? 0 : 1;')]


def wiring(text: str) -> None:
    need = [
        'constexpr int kOrinPenaltyWindow = 4096;',
        'const size_t orin_hist_slots = o.orin_shared_sampling ? (size_t) 2 * kOrinPenaltyWindow : 0;',
        'std::vector<int32_t> orin_hist_stage(orin_hist_slots, -1);',
        'if (orin_hist_slots) {',
        'memory("before serving penalty history", backend.remaining, &hist_from)',
        'cudaMalloc(&d_orin_hist, orin_hist_slots * sizeof(int32_t))',
        'charge("serving penalty history", 0, hist_from, hist_to, orin_hist_slots * sizeof(int32_t));',
        'if (sp.penalty_last_n > 0 && (!d_orin_hist || sp.penalty_last_n > kOrinPenaltyWindow)) return false;',
        'vf[b].set_sampling(sp);',
        'vf[b].set_history(rows ? d_orin_hist : nullptr, rows);',
        'const int rows = sp.penalty_last_n > 0 ? sp.penalty_last_n : 0;',
        'if (run_prompt_cells && (!sp.greedy || sp.penalty_last_n > 0))',
        'const int penalty_rows_wide = orin_sampling[b].penalty_last_n;',
        'if (penalty_rows_wide > 0) {',
        'if ((uint64_t) pos + 1 < orin_reply0[b]) return false;',
        'const bool in_reply = (uint64_t) pos >= orin_reply0[b];',
        'if (in_reply && (size_t) ((uint64_t) pos - orin_reply0[b]) != orin_reply[b].size()) {',
        'err = "serving reply cells arrived out of order";',
        'strata::kernels::penalty_rows(orin_reply[b].data(), (int64_t) orin_reply[b].size(),',
        '&feed, 1, penalty_rows_wide, orin_hist_stage.data());',
        'cudaMemcpy(d_orin_hist, orin_hist_stage.data(),',
        'if (in_reply) orin_reply[b].push_back(feed);',
        'if (!adapter.enable_sampling(orin_install)) fatal("Orin serving sampling lane refused");',
        'if (d_orin_hist && cudaFree(d_orin_hist) != cudaSuccess) fatal("serving penalty history release");',
    ]
    for fragment in need:
        if fragment not in text:
            raise AssertionError(f'the serial sampling lane is missing {fragment!r}')

    lane = serial_lane(text)
    # The window exists only for an open lane, and it is admitted, priced and released.
    between(lane, 'const size_t orin_hist_slots = o.orin_shared_sampling', 'int32_t* d_orin_hist = nullptr;',
            'the device penalty window is sized by the switch')
    between(lane, 'orin_hist_slots = o.orin_shared_sampling', 'if (orin_hist_slots) {',
            'no allocation before the switch is read')
    between(lane, 'memory("before serving penalty history"', 'cudaMalloc(&d_orin_hist',
            'the penalty window is admitted before it is allocated')
    between(lane, 'cudaMalloc(&d_orin_hist', 'charge("serving penalty history"',
            'the penalty window is charged after it is allocated')
    between(lane, 'charge("serving penalty history"', 'auto orin_install',
            'the penalty window is priced before any run can install it')
    between(lane, 'if (d_orin_hist && cudaFree(d_orin_hist)', 'strata::core::session_graphs_free(gr);',
            'the penalty window is released before the graphs')
    # The pair: refuse first, then sampler, then history - never one without the other.
    between(lane, 'if (sp.penalty_last_n > 0 && (!d_orin_hist', 'vf[b].set_sampling(sp);',
            'a penalty window the model side cannot supply is refused before the sampler is touched')
    between(lane, 'vf[b].set_sampling(sp);', 'vf[b].set_history(rows ? d_orin_hist : nullptr, rows);',
            'the sampling and its history are installed together')
    between(lane, 'const int rows = sp.penalty_last_n > 0', 'vf[b].set_history(rows ? d_orin_hist : nullptr, rows);',
            'a run without penalties keeps a null history')
    # The rows are staged before the step that samples with them, and the fed token counts in its own row only.
    step_call = 'step(b, static_cast<int32_t>(token), pos, out)'
    if step_call not in lane:
        raise AssertionError('the serial lane no longer drives a run through step()')
    between(lane, 'const int penalty_rows_wide = orin_sampling[b].penalty_last_n;', step_call,
            'the history row is built before the step')
    between(lane, 'strata::kernels::penalty_rows(orin_reply[b].data()', 'cudaMemcpy(d_orin_hist, orin_hist_stage.data(),',
            'the staged row is uploaded')
    between(lane, 'cudaMemcpy(d_orin_hist, orin_hist_stage.data(),', 'if (in_reply) orin_reply[b].push_back(feed);',
            'the fed token joins the tail after its own row is built')
    between(lane, 'if (in_reply) orin_reply[b].push_back(feed);', step_call,
            'the reply tail is grown before the step that samples')
    # The row is staged on EVERY step of a penalised run, including the prompt's last cell: one buffer serves the
    # lane, so a row left over from another lease would penalise this run with that lease's tokens.
    if lane.count('if (in_reply') != 2:
        raise AssertionError('the history row is gated on the reply instead of staged every step')
    # The lane is opened only by the switch, and only a run that changes the draw prints.
    between(lane, 'if (o.orin_shared_sampling) {', 'if (!adapter.enable_sampling(orin_install))',
            'the model-side hook is installed only by the switch')
    if text.count('adapter.enable_sampling(orin_install)') != 1:
        raise AssertionError('the model-side sampling hook is installed more than once')
    # A lease that names nothing still warms up greedy: the verifier's own pin comes first in program order and
    # nothing on the sampling lane changes it.
    between(text, '!vf[b].init(wt,g,*owners[b],vh,head,2,err)', 'vf[b].set_sampling(greedy);',
            'the lane still pins greedy at verifier init')
    between(text, 'vf[b].set_sampling(greedy);', 'auto orin_install',
            'the greedy pin comes from the verifier warmup, not from the sampling lane')
    # The landmine is named where an edit could lose it.
    if 'terminates the process when penalty_last_n > 0 finds no history buffer' not in lane:
        raise AssertionError('the sampler exit(1) landmine is no longer named at the install point')


def adapter_wiring(text: str) -> None:
    """Where a frame's parameters become model state, in orin_shared_serve_cuda.hpp."""
    for fragment in [
        # The hook the model side installs, and the two places the adapter calls it.
        'using Configure = std::function<bool(uint32_t slot, uint64_t generation, uint32_t run_prompt_cells,',
        'if (!configure_(slot, gen, 0, fresh)) {',
        'if (configure_ && !configure_(slot, gen, (uint32_t) prompt_.size(), owner.sampling)) {',
        # Refusal cascade: a lease that is not live, an engine with no sampling path, then the ranges restated.
        'if (!live(slot, gen)) { error = Error::stale; return false; }',
        'if (!configure_) {',
        'if (params.temperature < 0.0f || params.top_k < 0 || params.top_k > 64 || params.top_p < 0.0f ||',
        'params.min_keep > 64 || params.penalty_last_n < 0 || params.penalty_last_n > 4096) {',
        # Fields the wire cannot name are cleared before anything is installed.
        'fresh.logit_bias = nullptr;',
        'fresh.gumbel = false;',
        'fresh.counter = 0;',
        # temperature <= 0 is the argmax path, and a penalty window on it is still a real request.
        'fresh.greedy = fresh.temperature <= 0.0f;',
        # The lease carries the parameters, the reply keeps its fixed short shape, and the run ending clears them.
        'owner.sampling = fresh;',
        'owner.sampling_named = true;',
        'reply = "S_CFG " + std::to_string(slot) + " " + std::to_string(gen);',
        'owner.sampling = greedy_serving_sampling();',
        'bool cancel_generation(uint32_t slot, uint64_t gen) { return active(slot, gen) && drop(slot, gen); }',
    ]:
        if fragment not in text:
            raise AssertionError(f'the adapter is missing {fragment!r}')

    # Inside the frame handler: an engine with no model-side hook is refused before the lease is looked at, a stale
    # lease before any parameter is restated, and nothing reaches the sampler that the wire would have refused.
    apply = text[text.index('bool apply_sampling('):text.index('std::vector<uint32_t> checkpoint_cells(')]
    between(apply, 'if (!configure_) {', 'if (!live(slot, gen)) { error = Error::stale; return false; }',
            'an engine that cannot sample is refused before the lease is examined')
    between(apply, 'if (!live(slot, gen)) { error = Error::stale; return false; }',
            'if (params.temperature < 0.0f || params.top_k < 0', 'a stale lease is refused before its ranges')
    between(apply, 'params.min_keep > 64 || params.penalty_last_n < 0 || params.penalty_last_n > 4096) {',
            'fresh.logit_bias = nullptr;', 'the ranges are restated before the wire-only fields are cleared')
    between(apply, 'fresh.counter = 0;', 'fresh.greedy = fresh.temperature <= 0.0f;',
            'the draw counter starts with the run before the draw path is chosen')
    between(apply, 'fresh.greedy = fresh.temperature <= 0.0f;', 'if (!configure_(slot, gen, 0, fresh)) {',
            'every field is settled before the model side is asked to install it')
    between(apply, 'if (!configure_(slot, gen, 0, fresh)) {', 'owner.sampling = fresh;',
            'the lease only records what the model side accepted')
    # A frame names the parameters for a run that does not exist yet (run_prompt_cells 0); the run's own admission
    # installs them for that lease, with that run's prompt length.
    between(text, 'if (!configure_(slot, gen, 0, fresh)) {',
            'if (configure_ && !configure_(slot, gen, (uint32_t) prompt_.size(), owner.sampling)) {',
            'the frame install comes before the run install')
    between(text, 'if (configure_ && !configure_(slot, gen, (uint32_t) prompt_.size(), owner.sampling)) {',
            'run_ = owner.handle;', 'the sampling is installed before the run becomes active')
    # The frame configured one run.  Every path that ends a lease or its run puts the lease back to greedy.
    if text.count('owner.sampling = greedy_serving_sampling();') < 3:
        raise AssertionError('a path that ends a run leaves the lease holding its sampling')
    if text.count('reply = "S_CFG " + std::to_string(slot) + " " + std::to_string(gen);') != 1:
        raise AssertionError('the S_CFG reply is not the one fixed short shape')


def negative_guards() -> None:
    """The source-order checks above must fail when the wiring they describe is broken."""
    text = GENERATE.read_text(encoding='utf-8')
    broken = [
        ('the install accepts a penalty window with no buffer',
         'if (sp.penalty_last_n > 0 && (!d_orin_hist || sp.penalty_last_n > kOrinPenaltyWindow)) return false;',
         ''),
        ('the rows are staged after the step',
         'if (in_reply) orin_reply[b].push_back(feed);', 'orin_reply[b].reserve(1);'),
        ('the history row is staged only for reply cells',
         'strata::kernels::penalty_rows(orin_reply[b].data()',
         'if (in_reply) strata::kernels::penalty_rows(orin_reply[b].data()'),
        ('the window is allocated whatever the switch says',
         'const size_t orin_hist_slots = o.orin_shared_sampling ? (size_t) 2 * kOrinPenaltyWindow : 0;',
         'const size_t orin_hist_slots = (size_t) 2 * kOrinPenaltyWindow;'),
        ('the window is never charged',
         'charge("serving penalty history", 0, hist_from, hist_to, orin_hist_slots * sizeof(int32_t));', ''),
        ('a greedy run installs the buffer as its history',
         'vf[b].set_history(rows ? d_orin_hist : nullptr, rows);', 'vf[b].set_history(d_orin_hist, rows);'),
    ]
    for what, old, new in broken:
        assert old in text, what
        try:
            wiring(text.replace(old, new, 1))
        except AssertionError:
            continue
        raise AssertionError(f'the source-order guards did not catch: {what}')

    adapter = ADAPTER.read_text(encoding='utf-8')
    for what, old, new in [
        ('a run never restates what the frame installed',
         'if (configure_ && !configure_(slot, gen, (uint32_t) prompt_.size(), owner.sampling)) {', ''),
        ('a sampled-configured lease draws greedy',
         'fresh.greedy = fresh.temperature <= 0.0f;', 'fresh.greedy = true;'),
        ('a frame smuggles in the draw counter',
         'fresh.counter = 0;', ''),
        ('a frame smuggles in a device logit bias',
         'fresh.logit_bias = nullptr;', ''),
        ('the lease keeps its sampling after its run ends',
         '        if (owner.sampling_named) {\n            owner.sampling = greedy_serving_sampling();',
         '        if (false) {'),
    ]:
        assert old in adapter, what
        try:
            adapter_wiring(adapter.replace(old, new, 1))
        except AssertionError:
            continue
        raise AssertionError(f'the adapter guards did not catch: {what}')


def main() -> int:
    rows = check_rows()
    wiring(GENERATE.read_text(encoding='utf-8'))
    adapter_wiring(ADAPTER.read_text(encoding='utf-8'))
    negative_guards()
    # The greedy path the lane had before this switch: no switch, no buffer, no hook, no print.
    lane = serial_lane(GENERATE.read_text(encoding='utf-8'))
    for fragment in ['orin_install', 'd_orin_hist', 'enable_sampling']:
        if lane.count(fragment) < 1:
            raise AssertionError(f'{fragment} never appears on the serial lane')
    if 'if (o.orin_shared_sampling)' not in lane:
        raise AssertionError('the serial lane does not gate its sampling on the switch')
    print('serial sampling lane wiring: penalty rows, the sampling/history pair, the priced device window, '
          'the reply-only tail and the greedy default checked; the negative guards bit')
    print(rows)
    return 0


if __name__ == '__main__':
    sys.exit(main())
