#!/usr/bin/env python3
"""Host-only checks for the opt-in Orin serving checkpoint chain manager.

These checks exercise only the pure policy/chain bookkeeping. They do not touch CUDA,
the model, or a shared KV allocation. They cover per-slot isolation, exact prefix
selection, abandonment of deeper checkpoints, learned-target persistence, cadence, the
ordinary conversation-cache adaptive victim rule, a chat-turn boundary record (whose next
token is -1 and which may therefore never be selected at the full depth of a prompt), and
the rule that decides whether a turn boundary is saved at all.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1] / 'engine'

TEST = r'''
#include "strata/program/orin_shared_serve_checkpoints.hpp"
#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace strata::program::orin_shared_serve;

static std::vector<int32_t> prefix(uint32_t n, int32_t first) {
    std::vector<int32_t> ids;
    for (uint32_t i = 0; i < n; ++i) ids.push_back(first + (int32_t) i);
    return ids;
}

static std::vector<int64_t> as_prompt(const std::vector<int32_t>& ids) {
    return std::vector<int64_t>(ids.begin(), ids.end());
}

static ServingCheckpointRecord make(uint32_t cells, int64_t next) {
    ServingCheckpointRecord r;
    r.cells = cells;
    r.ids = prefix(cells, 1);
    r.pages.assign((cells + 3) / 4, 1);
    r.next = next;
    return r;
}

static std::vector<uint32_t> cells_of(const std::vector<ServingCheckpointRecord>& records) {
    std::vector<uint32_t> out;
    for (const auto& r : records) out.push_back(r.cells);
    return out;
}

int main(int argc, char** argv) {
    const auto mode = argc > 1 ? std::string_view(argv[1]) : "all";

    try {
        ServingCheckpointManager bad(4, ServingCheckpointConfig{true, 100, 1, 1});
        return bad.owners() ? 1 : 0;
    } catch (const std::invalid_argument&) {}

    ServingCheckpointManager disabled(4, ServingCheckpointConfig{});
    assert(!disabled.enabled());
    assert(disabled.insert(0, make(8, 9)).empty());

    if (mode == "all") {
        ServingCheckpointManager m(2, ServingCheckpointConfig{true, 100, 3, 1});
        ServingCheckpointSelection sel;
        const auto short_ids = prefix(3, 1);
        const auto long_ids = prefix(10, 1);
        assert(!m.select(0, as_prompt(long_ids), 10, sel));
        assert(m.save_decision(0, 3) == ServingCheckpointSave::new_record);
        assert(m.insert(0, make(3, 4)).empty());
        assert(cells_of(m.checkpoints(0)) == std::vector<uint32_t>({3}));
        assert(m.save_decision(0, 3) == ServingCheckpointSave::exact);
        m.touch(0, 3);
        assert(m.save_decision(0, 4) == ServingCheckpointSave::none);
        assert(m.save_decision(0, 103) == ServingCheckpointSave::new_record);

        // A different owner slot cannot see this conversation's checkpoint chain.
        assert(!m.select(1, as_prompt(short_ids), 10, sel));
        assert(m.insert(1, make(5, 6)).empty());
        assert(cells_of(m.checkpoints(1)) == std::vector<uint32_t>({5}));
        m.reset(1);
        assert(m.checkpoints(1).empty());
        assert(m.targets(1).empty());

        // Same slot, same generation only: select the deepest exact checkpoint prefix and abandon deeper records.
        m.reset(0);
        assert(m.insert(0, make(3, 4)).empty());
        assert(m.insert(0, make(10, 11)).empty());
        std::vector<int32_t> mismatch = prefix(10, 1);
        mismatch[3] = 99;
        assert(m.select(0, as_prompt(mismatch), 10, sel) && sel.cells == 3 && sel.freed_pages == 2);
        m.record_restored(0, sel.cells, 10);
        assert(cells_of(m.checkpoints(0)) == std::vector<uint32_t>({3}));
        assert(m.targets(0) == std::vector<int64_t>({3}));

        // A deeper exact prefix is preferred when it matches, but restore to the current depth is not a checkpoint.
        m.reset(0);
        assert(m.insert(0, make(3, 4)).empty());
        assert(m.insert(0, make(10, 11)).empty());
        assert(m.select(0, as_prompt(long_ids), 11, sel) && sel.cells == 10);
        assert(m.select(0, as_prompt(short_ids), 10, sel) && sel.cells == 3 && sel.freed_pages == 2);

        // Cadence and adaptive retention. Target 47 is learned, survives when cap permits, and can recreate an
        // exact position after a tighter cap evicted its record.
        m.reset(0);
        ServingCheckpointConfig cap2{true, 100, 2, 1};
        ServingCheckpointManager tight(2, cap2);
        assert(tight.insert(0, make(3, 4)).empty());
        assert(tight.insert(0, make(47, 48)).empty());
        assert(tight.select(0, as_prompt(prefix(47, 1)), 48, sel) && sel.cells == 47);
        tight.record_restored(0, 47, 48);
        assert(tight.targets(0) == std::vector<int64_t>({47}));
        assert(tight.insert(0, make(64, 65)) == std::vector<uint32_t>({47}));
        assert(cells_of(tight.checkpoints(0)) == std::vector<uint32_t>({3, 64}));
        assert(tight.targets(0) == std::vector<int64_t>({47}));
        // A learned position shallower than the remaining deepest checkpoint cannot be recreated from current state.
        assert(tight.save_decision(0, 47) == ServingCheckpointSave::none);

        m.reset(0);
        assert(m.insert(0, make(3, 4)).empty());
        assert(m.insert(0, make(47, 48)).empty());
        assert(m.select(0, as_prompt(prefix(47, 1)), 48, sel) && sel.cells == 47);
        m.record_restored(0, 47, 48);
        assert(m.targets(0) == std::vector<int64_t>({47}));
        assert(m.insert(0, make(64, 65)).empty());
        assert(cells_of(m.checkpoints(0)) == std::vector<uint32_t>({3, 47, 64}));
        assert(m.insert(0, make(82, 83)) == std::vector<uint32_t>({64}));
        assert(cells_of(m.checkpoints(0)) == std::vector<uint32_t>({3, 47, 82}));

        // Invalid records fail before they can corrupt the chain.
        auto broken = make(4, 5);
        broken.pages.pop_back();
        bool threw = false;
        try { m.insert(1, std::move(broken)); } catch (const std::invalid_argument&) { threw = true; }
        assert(threw && m.checkpoints(1).empty());
    }

    if (mode == "turn") {
        // The turn boundary a chain checkpoints at, and the records that stand there.
        ServingCheckpointConfig plain{};
        const ServingCheckpointConfig spaced{true, 100, 3, 1};
        assert(plain.turn_token == 248045);        // the chat template's <|im_start|>, off with the chain off
        assert(spaced.turn_token == 248045);
        const ServingCheckpointConfig off{true, 100, 3, 1, -1};
        ServingCheckpointManager quiet(1, off);
        assert(quiet.turn_token() == -1 && quiet.enabled());
        const ServingCheckpointManager named(1, plain);
        assert(named.turn_token() == 248045);

        ServingCheckpointManager m(2, spaced);
        assert(m.turn_token() == 248045);
        ServingCheckpointSelection sel;

        // A record taken at a chat turn has prefilled up to that cell and decoded nothing from it, so it names no
        // next token.  -1 is the honest way to say that, and insert() takes it.
        assert(m.insert(0, make(6, -1)).empty());
        assert(cells_of(m.checkpoints(0)) == std::vector<uint32_t>({6}));
        assert(m.checkpoints(0)[0].next == -1);
        // Below -1 there is no meaning to check: a chain does not store "minus two" as a token position.
        auto bogus = make(6, -2);
        bool threw = false;
        try { m.insert(0, std::move(bogus)); } catch (const std::invalid_argument&) { threw = true; }
        assert(threw && cells_of(m.checkpoints(0)) == std::vector<uint32_t>({6}));

        // Such a record may only stand for a prefix the request still has to read.  Handed to a request whose every
        // cell it covers, the run would go to decode() with an owner whose next token is -1, and decode() refuses
        // that - so select() refuses it instead, where a shallower record or a fresh read is still a good answer.
        const auto six = as_prompt(prefix(6, 1));
        assert(!m.select(0, six, 7, sel));                                  // 6 cells, 6-cell prompt: refused
        assert(m.select(0, as_prompt(prefix(9, 1)), 10, sel) && sel.cells == 6);   // a cell left to prefill: allowed
        assert(!m.select(0, as_prompt(prefix(4, 1)), 5, sel));             // shallower than the record: as before
        // A record that does know its next token keeps the rule it always had, at the same depth.
        m.reset(0);
        assert(m.insert(0, make(6, 11)).empty());
        assert(m.select(0, six, 7, sel) && sel.cells == 6);
        m.reset(0);

        // Where a turn boundary is saved: it is the cell the next turn of this conversation reads from, so the
        // interval that spaces ordinary snapshots does not apply to it, and neither does min_target - a first turn
        // 39 cells long has a reuse point at 39 cells.  It must still be deeper than the newest record, and the
        // same chain budget bounds the chain.
        assert(m.save_decision(0, 39, true) == ServingCheckpointSave::new_record);
        assert(m.insert(0, make(39, -1)).empty());
        assert(m.save_decision(0, 39, true) == ServingCheckpointSave::exact);      // same place: touch, not a copy
        assert(m.save_decision(0, 12, true) == ServingCheckpointSave::none);       // shallower than the newest record
        assert(m.save_decision(0, 40, true) == ServingCheckpointSave::new_record); // deeper, and 40 < 39 + 100
        assert(m.save_decision(0, 40) == ServingCheckpointSave::none);             // the same cells as a run tail:
        assert(m.save_decision(0, 140) == ServingCheckpointSave::new_record);      // cadence still applies there
        // A boundary is not a learned target: it does not make the policy observe anything.
        assert(m.targets(0).empty() && m.observed(0) == 0);

        // A chain of turn boundaries is bounded like any other chain: the root stays, the newest record stays, and
        // a middle one is what the ordinary victim rule drops.
        assert(m.insert(0, make(140, -1)).empty());
        assert(m.insert(0, make(241, -1)).empty());
        assert(cells_of(m.checkpoints(0)) == std::vector<uint32_t>({39, 140, 241}));
        assert(m.select(0, as_prompt(prefix(250, 1)), 251, sel) && sel.cells == 241);
        // The same chain against a prompt the deepest record covers outright: that record is refused and the run
        // falls back on a shallower one - which is what the rule is for.
        assert(m.select(0, as_prompt(prefix(241, 1)), 242, sel) && sel.cells == 140);
        const auto gone = m.insert(0, make(300, -1));
        assert(gone == std::vector<uint32_t>({140}));   // the oldest middle record: the same rule as any chain
        assert(cells_of(m.checkpoints(0)) == std::vector<uint32_t>({39, 241, 300}));
        // Restoring a boundary record behaves exactly as restoring any other: deeper records go, and the place this
        // lease had to replay is learned.  Nothing about the -1 changes the chain's bookkeeping.
        m.reset(0);
        assert(m.insert(0, make(39, -1)).empty());
        assert(m.insert(0, make(140, -1)).empty());
        assert(m.select(0, as_prompt(prefix(60, 1)), 60, sel) && sel.cells == 39 && sel.freed_pages == 5);
        assert(sel.image_keys.empty() && sel.pages.size() == 10);
        m.record_restored(0, sel.cells, 60);
        assert(cells_of(m.checkpoints(0)) == std::vector<uint32_t>({39}));
        assert(m.targets(0) == std::vector<int64_t>({39}));
        // With nothing shallower to fall back on, a prompt this record covers outright gets no checkpoint at all.
        m.reset(0);
        assert(m.insert(0, make(241, -1)).empty());
        assert(!m.select(0, as_prompt(prefix(241, 1)), 242, sel));
        return 0;
    }

    return 0;
}
'''


def main():
    with tempfile.TemporaryDirectory(prefix='orin-checkpoint-manager-') as scratch:
        source = Path(scratch) / 'probe.cpp'
        source.write_text(TEST, encoding='utf-8')
        binary = Path(scratch) / 'probe'
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-Wall', '-Wextra', '-Werror',
                        '-I', ENGINE / 'include', source, '-o', binary], check=True, timeout=120)
        subprocess.run([binary, 'all'], check=True, timeout=10)
        subprocess.run([binary, 'turn'], check=True, timeout=10)
    print('Orin serving checkpoint chain host checks: prefix selection, truncation, policy targets, eviction, '
          'and chat-turn boundary records passed')


if __name__ == '__main__':
    main()
