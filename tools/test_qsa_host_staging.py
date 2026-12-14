#!/usr/bin/env python3
"""Host failure injection for QSA pinned staging ownership and alias fallback."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class QsaHostStagingTest(unittest.TestCase):
    def test_ownership_and_alias_failures(self):
        code = r'''
#include "strata/core/qsa_host_staging.hpp"
#include <cassert>
#include <type_traits>
#include <utility>
using namespace strata::core;
static_assert(!std::is_copy_constructible<QsaPinnedBuffer>::value);
static_assert(!std::is_copy_assignable<QsaPinnedBuffer>::value);
static_assert(!std::is_copy_constructible<QsaPinnedStaging>::value);
static_assert(std::is_nothrow_move_constructible<QsaPinnedStaging>::value);
struct Ops {
 static inline int32_t step[16]{}, pos[16]{}, alias_step[16]{}, alias_pos[16]{};
 static inline int allocations=0, frees=0, aliases=0, fail_alloc=0, fail_alias=0, null_alias=0;
 static inline size_t first=0, second=0;
 static void clear() {allocations=frees=aliases=fail_alloc=fail_alias=null_alias=0; first=second=0;}
 static void* allocate(size_t n) {
   ++allocations; if(allocations==1) first=n; else second=n;
   if(allocations==fail_alloc) return nullptr;
   return allocations==1 ? step : pos;
 }
 static void release(void* p) noexcept {assert(p==step || p==pos); ++frees;}
 static bool alias(int32_t* p,int32_t*& out) {
   ++aliases; if(aliases==fail_alias) return false;
   out=aliases==null_alias ? nullptr : (p==step ? alias_step : alias_pos); return true;
 }
};
struct View { int32_t* step; int32_t* pos; }; // like QsaState: pointers, not owners
int main() {
 { Ops::clear(); Ops::fail_alloc=1; auto p=QsaPinnedStaging::allocate<Ops>(36,52);
   assert(!p && Ops::allocations==1 && Ops::frees==0); }
 { Ops::clear(); Ops::fail_alloc=2; auto p=QsaPinnedStaging::allocate<Ops>(36,52);
   assert(!p && Ops::allocations==2 && Ops::frees==1 && Ops::first==36 && Ops::second==52); }
 { Ops::clear(); auto p=QsaPinnedStaging::allocate<Ops>(36,52); assert(p && Ops::frees==0);
   assert(p.step.get()==Ops::step && p.pos.get()==Ops::pos);
   View v{p.step.get(),p.pos.get()}; {auto copy=v; assert(copy.step==Ops::step && copy.pos==Ops::pos);}
   assert(Ops::frees==0);
   auto owner=std::move(p); assert(!p && owner);
   int32_t *a=nullptr,*b=nullptr;
   assert(qsa_staging_aliases<Ops>(v.step,v.pos,a,b));
   assert(a==Ops::alias_step && b==Ops::alias_pos && Ops::aliases==2 && Ops::frees==0);
   owner.step.reset(); owner.step.reset(); owner.pos.reset(); owner.pos.reset(); assert(Ops::frees==2); }
 for(int failure: {1,2}) {
   Ops::clear(); auto p=QsaPinnedStaging::allocate<Ops>(36,52); Ops::fail_alias=failure;
   auto* a=Ops::step; auto* b=Ops::pos;
   assert(!qsa_staging_aliases<Ops>(p.step.get(),p.pos.get(),a,b));
   assert(!a && !b && Ops::aliases==failure && Ops::frees==0); // caller uses memcpy fallback
   p.step.reset(); p.pos.reset(); assert(Ops::frees==2);
 }
 for(int missing: {1,2}) {
   Ops::clear(); auto p=QsaPinnedStaging::allocate<Ops>(36,52); Ops::null_alias=missing;
   auto* a=Ops::step; auto* b=Ops::pos;
   assert(!qsa_staging_aliases<Ops>(p.step.get(),p.pos.get(),a,b));
   assert(!a && !b && Ops::aliases==missing && Ops::frees==0);
 }
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            cpp = Path(tmp) / 'test.cpp'; exe = Path(tmp) / 'test'
            cpp.write_text(code)
            subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-Wall', '-Wextra', '-Werror',
                            '-I', str(ROOT / 'engine/include'), str(cpp), '-o', str(exe)], check=True)
            subprocess.run([str(exe)], check=True)

    def test_production_wiring(self):
        source = (ROOT / 'engine/src/core/layer.cpp').read_text()
        header = (ROOT / 'engine/include/strata/core/layer.hpp').read_text()
        self.assertIn('QsaPinnedStaging::allocate<QsaStagingOps>', source)
        self.assertIn('qsa_staging_owners().push_back(std::move(staging))', source)
        self.assertIn('qsa_staging_aliases<QsaStagingOps>(st.host_step, st.host_pos, m_step, m_pos)', source)
        self.assertIn('cudaMemcpyAsync(st.step, st.host_step', source)
        self.assertNotIn('QsaPinnedBuffer', header)
        self.assertNotIn('QsaPinnedStaging', header)


if __name__ == '__main__':
    unittest.main()
