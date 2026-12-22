#!/usr/bin/env python3
"""Host-only regression for checkpoint suffix identity and replay receipt order."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SOURCE = Path(os.environ.get('ORIN_SUFFIX_SOURCE', Path(__file__).resolve().parents[1] /
                         'engine/include/strata/program/orin_shared_serve_cuda.hpp'))


class ReceiptOrder(unittest.TestCase):
    def test_logical_identity_before_sort_and_sorted_replay(self):
        text = SOURCE.read_text()
        restore = text.split('bool restore_selected_checkpoint(', 1)[1].split('bool save_completed_checkpoint(', 1)[0]
        preflight = text.split('bool preflight(', 1)[1].split('bool prefill_unit(', 1)[0]
        capture = preflight.split('for (uint32_t i = 0; i < suffix_pages; ++i) {', 1)[1].split('\n                }', 1)[0]
        self.assertIn('run_checkpoint_.released_pages[i]', capture)
        self.assertNotIn('std::sort(run_checkpoint_.released_pages', preflight)
        block = restore.split('        for (uint32_t i = 0; i < suffix_pages; ++i) {', 1)[1].split('        MapTransaction tx', 1)[0]
        block = '        for (uint32_t i = 0; i < suffix_pages; ++i) {' + block
        self.assertLess(block.index('page != run_checkpoint_.released_pages[i]'), block.index('std::sort('))
        self.assertLess(block.index('pool_.checkpoint_restore('), block.index('std::sort('))
        self.assertIn('std::binary_search(first, last, page)', text)
        program = r'''
#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>
#include <cassert>
#include "strata/core/orin_shared_kv_pool.hpp"
namespace orin_four_slot { void failstop(const char*) { throw std::runtime_error("identity"); } }
struct P {
 std::vector<uint32_t> pages;
 bool valid = true, reserve = true;
 bool page(int, uint32_t i, uint32_t& out) { if (!valid || i >= pages.size()) return false; out=pages[i]; return true; }
 bool checkpoint_restore(int, uint32_t, int&) { return reserve; }
};
struct R { std::unique_ptr<uint32_t[]> released_pages; uint32_t cells=4; };
struct O { int handle=0; };
bool check(P& pool_, R& run_checkpoint_, O owner, uint32_t target_pages, uint32_t suffix_pages) {
 int ticket = 0;
 /* ACTUAL_SOURCE */
 return true;
}
int main() {
 using Ledger = strata::core::OrinSharedKvPool;
 Ledger ledger({64, 32, 4}); Ledger::Ticket t; Ledger::Handle h, peer;
 auto finish = [&]() { assert(ledger.acknowledge_reservation(t)); assert(ledger.submitted(t)); assert(ledger.fence_success(t)); };
 assert(ledger.acquire(0,16,t,h)); finish(); assert(ledger.acquire(1,16,t,peer)); finish();
 assert(ledger.release(h,t)); finish(); assert(ledger.release(peer,t)); finish();
 assert(ledger.acquire(0,8,t,h)); finish(); assert(ledger.grow(h,16,t)); finish();
 assert(ledger.grow(h,24,t)); finish();
 std::vector<uint32_t> map;
 for (uint32_t i=0;i<6;++i) { uint32_t id=0; assert(ledger.page(h,i,id)); map.push_back(id); }
 assert((map == std::vector<uint32_t>{4,5,6,7,0,1}));
 P fragmented{map}; O owner; R fr; fr.released_pages.reset(new uint32_t[4]{6,7,0,1});
 assert(check(fragmented,fr,owner,2,4));
 assert(std::is_sorted(fr.released_pages.get(),fr.released_pages.get()+4));
 P pool{{0, 13, 3, 11}}; R r;
 r.released_pages.reset(new uint32_t[3]{13,3,11});
 assert(check(pool,r,owner,1,3));
 assert(r.released_pages[0]==3 && r.released_pages[1]==11 && r.released_pages[2]==13);
 assert(std::binary_search(r.released_pages.get(), r.released_pages.get()+3, 11));
 r.released_pages.reset(new uint32_t[3]{13,3,11}); pool.pages[2]=4;
 try { check(pool,r,owner,1,3); assert(false); } catch (const std::runtime_error&) {}
 pool.pages[2]=3; pool.valid=false;
 try { check(pool,r,owner,1,3); assert(false); } catch (const std::runtime_error&) {}
 pool.valid=true; pool.reserve=false;
 assert(!check(pool,r,owner,1,3));
 assert(r.released_pages[0]==13 && r.released_pages[1]==3 && r.released_pages[2]==11);
 pool.reserve=true; R empty; assert(check(pool,empty,owner,1,0));
}
'''.replace(' /* ACTUAL_SOURCE */', block)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'test.cpp'; binary = Path(tmp) / 'test'
            source.write_text(program)
            include = str(Path(__file__).resolve().parents[1] / 'engine/include')
            subprocess.run(['c++', '-std=c++17', '-Wall', '-Wextra', '-Werror', '-I', include, str(source), '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)


if __name__ == '__main__': unittest.main()
