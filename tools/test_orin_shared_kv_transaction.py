#!/usr/bin/env python3
"""Exercise the production map transaction wrapper with a host CUDA stand-in.

`MapTransaction` is the ordering that keeps a four-slot map change safe: acknowledge
the reservation, fence what came before, submit, install only the new map span, fence
again, and only then publish.  The stand-in injects a failure into each fence and
into one map copy so every fail-stop branch is exercised, and checks that a published
map for one slot never rewrites another slot's entries.

Host simulation only: no kernel, no device, no allocation. It proves the ordering and
the bookkeeping, never Orin behaviour (see tools/host_cuda_stand_in.py).
"""
from __future__ import annotations
import tempfile
from pathlib import Path

from host_cuda_stand_in import build

TEST = r'''
#include "strata/program/orin_four_slot_cuda.hpp"
#include <array>
#include <cassert>
#include <string_view>
using namespace strata::program::orin_four_slot;

int main(int argc, char** argv) {
    const auto mode = argc > 1 ? std::string_view(argv[1]) : "success";
    if (mode == "before-map") bad_fence = 1;      // the fence that must precede any submission
    if (mode == "partial-map") bad_copy = 2;      // the second layer's map copy fails halfway
    if (mode == "after-map") bad_fence = 2;       // the fence that proves the map copies landed
    if (mode == "after-model") bad_fence = 3;     // the completion fence after the model work
    // Two layers per slot; two logical pages per slot and four physical pages total.
    Pool pool({16, 8, 4});
    std::array<std::array<int32_t, 2>, 2> left{{{-1, -1}, {-1, -1}}}, right = left;
    strata::core::QsaState l[2]{}, r[2]{};
    SessionState a{}, b{};
    a.qsa_states = l; b.qsa_states = r; a.qsa_alloc = b.qsa_alloc = 2;
    for (unsigned i = 0; i < 2; ++i) {
        l[i].page_table = left[i].data(); r[i].page_table = right[i].data();
        l[i].n_pages = r[i].n_pages = 2; l[i].n_slots = r[i].n_slots = 4;
    }
    std::vector<int32_t> stage(2, -1);
    Pool::Ticket t;
    Pool::Handle h, j;
    assert(pool.acquire(0, 4, t, h));
    {
        MapTransaction tx(pool, t);
        assert(tx.install(a, 0, stage) == 0);   // slot 0's first two pages are the pool's first two
        assert(!pool.valid(h));                 // nothing is published while the transaction is open
        if (mode != "abandon") tx.finish();
    }
    assert(mode == "success" && pool.cells(h) == 4);
    assert(pool.acquire(1, 4, t, j));
    {
        MapTransaction tx(pool, t);
        assert(tx.install(b, 0, stage) == 1);   // slot 1 lands on different physical pages
        assert(!pool.valid(j));
        for (unsigned i = 0; i < 2; ++i)
            assert(left[i][0] == 0 && right[i][0] == 1 && right[i][1] == -1);   // no peer entry rewritten
        tx.finish();
    }
    assert(pool.grow(h, 8, t));
    {
        MapTransaction tx(pool, t);
        assert(tx.install(a, 1, stage) == 1);   // slot 0 grows onto a page that is not its logical index
        for (unsigned i = 0; i < 2; ++i)        // its own history and the peer's map survive
            assert(left[i][0] == 0 && left[i][1] == 2 && right[i][0] == 1);
        tx.finish();
    }
    assert(pool.cells(h) == 8 && pool.cells(j) == 4 && pool.allocated_pages() == 3);
}
'''


def main():
    with tempfile.TemporaryDirectory(prefix='orin-map-transaction-') as scratch:
        binary = build({'probe.cpp': TEST}, Path(scratch), 'probe.cpp')
        subprocess_run(binary, [])
        for mode, message in (('before-map', 'previous windows'), ('partial-map', 'publish device map span'),
                              ('after-map', 'publish device map fence'), ('after-model', 'map completion fence'),
                              ('abandon', 'unfenced map transaction')):
            result = subprocess_run(binary, [mode], expect_zero=False)
            assert result.returncode == 1 and message in result.stderr, (mode, result.stderr)
    print('four-slot map host stand-in: two layers, nonidentity growth, and five fail-stop cases passed')


def subprocess_run(binary, args, *, expect_zero=True):
    import subprocess
    result = subprocess.run([binary] + args, capture_output=True, text=True, timeout=10)
    if expect_zero:
        assert result.returncode == 0, (args, result.stdout, result.stderr)
    return result


if __name__ == '__main__':
    main()
