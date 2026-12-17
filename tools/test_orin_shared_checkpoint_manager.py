#!/usr/bin/env python3
"""Host-only checks for the opt-in Orin serving checkpoint chain manager.

These checks exercise only the pure policy/chain bookkeeping. They do not touch CUDA,
the model, or a shared KV allocation. They cover per-slot isolation, exact prefix
selection, abandonment of deeper checkpoints, learned-target persistence, cadence, and
the ordinary conversation-cache adaptive victim rule.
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
    print('Orin serving checkpoint chain host checks: prefix selection, truncation, policy targets, and eviction passed')


if __name__ == '__main__':
    main()
