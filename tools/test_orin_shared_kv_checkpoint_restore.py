#!/usr/bin/env python3
"""Checkpoint restore/truncate checks for the four-slot physical page ledger.

This uses the host CUDA stand-in to exercise the same ledger transaction ordering as
MapTransaction. It is host-only: it proves that pages are not recycled by a failed
restore, that a successful restore keeps the prefix page IDs, releases only the suffix
after the completion fence, and leaves the handle and generation unchanged.
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from host_cuda_stand_in import build

TEST = r'''
#include "strata/program/orin_four_slot_cuda.hpp"
#include <cassert>
#include <set>
#include <string_view>
#include <vector>
using namespace strata::program::orin_four_slot;

static std::vector<uint32_t> physical_pages(Pool& pool, Pool::Handle h) {
    const uint32_t pages = pool.committed_pages(h);
    std::vector<uint32_t> out;
    for (uint32_t i = 0; i < pages; ++i) {
        uint32_t page;
        assert(pool.page(h, i, page));
        out.push_back(page);
    }
    return out;
}

static bool complete(Pool& pool, Pool::Ticket t) {
    return pool.acknowledge_reservation(t) && pool.submitted(t) && pool.fence_success(t);
}

int main(int argc, char** argv) {
    const auto mode = argc > 1 ? std::string_view(argv[1]) : "success";

    if (mode == "poison") {
        Pool pool({32, 16, 4});
        Pool::Ticket t;
        Pool::Handle h;
        assert(pool.acquire(0, 8, t, h));
        assert(pool.acknowledge_reservation(t));
        assert(pool.submitted(t));
        assert(pool.device_failure(t));
        return pool.checkpoint_restore(h, 4, t) ? 1 : 0;
    }

    Pool pool({32, 16, 4});   // eight physical pages, four per slot
    Pool::Ticket t;
    Pool::Handle h, peer;
    assert(pool.acquire(0, 8, t, h));
    { MapTransaction tx(pool, t); tx.finish(); }
    assert(pool.cells(h) == 8 && pool.committed_pages(h) == 2);
    assert(pool.grow(h, 16, t));
    { MapTransaction tx(pool, t); tx.finish(); }
    assert(pool.cells(h) == 16 && pool.committed_pages(h) == 4);
    assert(pool.acquire(1, 8, t, peer));
    { MapTransaction tx(pool, t); tx.finish(); }

    if (mode == "success") {
        const auto full = physical_pages(pool, h);
        const uint32_t before_free = pool.free_pages();
        assert(pool.checkpoint_restore(h, 8, t));
        assert(pool.pending_pages(t) == 2);
        assert(complete(pool, t));
        assert(pool.valid(h) && pool.cells(h) == 8 && pool.committed_pages(h) == 2);
        const auto kept = physical_pages(pool, h);
        assert(kept.size() == 2 && kept[0] == full[0] && kept[1] == full[1]);
        assert(kept[0] != kept[1]);
        assert(pool.allocated_pages() == 4 && pool.free_pages() == before_free + 2);
        assert(std::set<uint32_t>(kept.begin(), kept.end()).size() == 2);

        // A contraction inside the last logical page does not recycle a physical page.
        assert(pool.checkpoint_restore(h, 6, t));
        assert(pool.pending_pages(t) == 2);
        assert(complete(pool, t));
        assert(pool.cells(h) == 6 && pool.committed_pages(h) == 2 && pool.free_pages() == before_free + 2);

        // A contraction below one logical page releases exactly the suffix.
        assert(pool.checkpoint_restore(h, 4, t));
        assert(pool.pending_pages(t) == 1);
        assert(complete(pool, t));
        assert(pool.cells(h) == 4 && pool.committed_pages(h) == 1 && pool.free_pages() == before_free + 3);
        return 0;
    }

    if (mode == "rollback") {
        const auto full = physical_pages(pool, h);
        const uint32_t before_free = pool.free_pages();
        assert(pool.checkpoint_restore(h, 8, t));
        assert(pool.pending_pages(t) == 2);
        assert(pool.rollback(t));
        assert(pool.cells(h) == 16 && pool.committed_pages(h) == 4);
        assert(physical_pages(pool, h) == full);
        assert(pool.allocated_pages() == 6 && pool.free_pages() == before_free);
        return 0;
    }

    if (mode == "foreign") {
        const auto h_pages = physical_pages(pool, h);
        const uint32_t h_cells = pool.cells(h), h_free = pool.free_pages();
        assert(pool.checkpoint_restore(peer, 4, t));
        assert(complete(pool, t));
        assert(pool.cells(peer) == 4 && pool.committed_pages(peer) == 1);
        assert(pool.cells(h) == h_cells && physical_pages(pool, h) == h_pages);
        assert(pool.free_pages() == h_free + 1);
        return 0;
    }

    if (mode == "equal") return pool.checkpoint_restore(h, 16, t) ? 1 : 0;
    if (mode == "overflow") return pool.checkpoint_restore(h, 17, t) ? 1 : 0;
    if (mode == "zero") return pool.checkpoint_restore(h, 0, t) ? 1 : 0;
    if (mode == "pending") {
        assert(pool.checkpoint_restore(h, 8, t));
        return pool.checkpoint_restore(h, 4, t) ? 1 : 0;
    }
    if (mode == "generation") {
        Pool::Handle bad = h;
        ++bad.generation;
        return pool.checkpoint_restore(bad, 4, t) ? 1 : 0;
    }
    return 2;
}
'''


def run(binary, args=(), *, expect_zero=True):
    result = subprocess.run([binary, *args], capture_output=True, text=True, timeout=10)
    if expect_zero:
        assert result.returncode == 0, (args, result.stdout, result.stderr)
    else:
        assert result.returncode == 1, (args, result.stdout, result.stderr)
    return result


def main():
    with tempfile.TemporaryDirectory(prefix='orin-checkpoint-ledger-') as scratch:
        binary = build({'probe.cpp': TEST}, Path(scratch), 'probe.cpp')
        run(binary, [])
        run(binary, ['rollback'])
        run(binary, ['foreign'])
        run(binary, ['poison'])
        for mode in ('equal', 'overflow', 'zero', 'pending', 'generation'):
            run(binary, [mode])
    print('four-slot checkpoint ledger host stand-in: prefix retention, suffix release, rollback and refusal cases passed')


if __name__ == '__main__':
    main()
