#!/usr/bin/env python3
"""Exercise the production RoPE ownership and registry code with host stand-ins."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class QsaRopeRegistrationTest(unittest.TestCase):
    def test_registry_and_owners(self):
        code = r'''
#include "strata/core/qsa_rope_registration.hpp"
#include <cassert>
#include <type_traits>
#include <utility>
using namespace strata::kernels;
using strata::core::QsaRopeRegistration;
static_assert(!std::is_copy_constructible<QsaRopeRegistration>::value);
static_assert(!std::is_copy_assignable<QsaRopeRegistration>::value);
static_assert(std::is_nothrow_move_constructible<QsaRopeRegistration>::value);
static RopeRegistry<RopeTab, RopeScaling, 2> reg;
static int current=0;
static bool fail=false;
namespace strata::kernels {
RopeRegistrationToken rope_table_register_owned(const float* c, const float* s, int n, const RopeScaling& sc) {
 if (fail) return {};
 return reg.set(current, RopeTab{c,s,n},sc,false);
}
void rope_table_release_owned(RopeRegistrationToken t) { reg.release(t); }
}
static bool same(const RopeScaling&,const RopeScaling&) {return true;}
struct View {const float* cos; const float* sin;}; // QsaState and MTP are borrowed views
int main() {
 float a[1]{},b[1]{},c[1]{},d[1]{}; RopeScaling sc{};
 QsaRopeRegistration older, newer;
 assert(older.register_table(a,b,8,sc)); assert(reg.get(0,sc,same).cos==a);
 View owner_view{a,b}, mtp_borrow=owner_view;
 { auto copied=mtp_borrow; assert(copied.cos==a); }
 assert(reg.get(0,sc,same).cos==a);
 // Failed preparation / publication never changes the existing registry.
 fail=true; assert(!newer.register_table(c,d,8,sc)); fail=false;
 assert(reg.get(0,sc,same).cos==a);
 assert(newer.register_table(c,d,8,sc)); older.reset(); older.reset();
 assert(reg.get(0,sc,same).cos==c);
 // A stale token at the *same* address cannot clear the newer generation.
 assert(older.register_table(c,d,8,sc)); auto moved=std::move(older);
 newer.reset(); assert(reg.get(0,sc,same).cos==c);
 reg.release_legacy(c); assert(reg.get(0,sc,same).cos==c);
 // Even failed replacement by an existing owner retains its identity.
 fail=true; assert(!moved.register_table(a,b,8,sc)); fail=false;
 assert(reg.get(0,sc,same).cos==c);
 moved.reset(); moved.reset(); assert(!reg.get(0,sc,same).cos);
 // Legacy API still clears legacy entries on each device, not owned entries.
 auto l=reg.set(0,RopeTab{a,b,8},sc,true); assert(l);
 current=1; assert(newer.register_table(a,b,8,sc));
 reg.release_legacy(a); assert(!reg.get(0,sc,same).cos && reg.get(1,sc,same).cos==a);
 newer.reset(); assert(!reg.get(1,sc,same).cos);
 // Invalid publication does not replace anything.
 auto t=reg.set(0,RopeTab{a,b,8},sc,false); assert(t);
 assert(!reg.set(-1,RopeTab{c,d,8},sc,false)); assert(reg.get(0,sc,same).cos==a);
 reg.release(t); reg.release(t); assert(!reg.get(0,sc,same).cos);
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            cpp = Path(tmp) / 'test.cpp'; exe = Path(tmp) / 'test'
            cpp.write_text(code)
            subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-Wall', '-Wextra', '-Werror',
                            '-pthread', '-I', str(ROOT / 'engine/include'), str(cpp), '-o', str(exe)], check=True)
            subprocess.run([str(exe)], check=True)

    def test_source_order_and_borrowing(self):
        layer = (ROOT / 'engine/src/core/layer.cpp').read_text()
        init = layer.split('uint64_t qsa_state_init(', 1)[1].split('void qsa_rope_release_registration', 1)[0]
        self.assertLess(init.index('cudaDeviceSynchronize() != cudaSuccess'), init.index('qsa_rope_publish_registration(g, st)'))
        self.assertIn('!st.owns_rope || qsa_shapes(g).n_rot != 64', init)
        self.assertIn('st.cos_tab = share_rope->cos_tab', init)
        session = (ROOT / 'engine/src/core/session.cpp').read_text()
        # `session_init` names the borrowed rope table once, in `rope`: ordinal 0 owns it (nullptr), every
        # later QSA state borrows ordinal 0's table, and both initialization paths (private and shared-KV)
        # pass that same `rope`.  A shared-KV carve that dropped the borrowing would not match these lines.
        self.assertIn('const QsaState* rope = j == 0 ? nullptr : &s.qsa_states[s.qsa_ord0];', session)
        self.assertIn('qsa_shared_q8_state_init(g, max_cells, state_base, s.qsa_states[s.qsa_ord0 + j], rope,',
                      session)
        self.assertIn('qsa_state_init(g, max_cells, state_base, s.qsa_states[s.qsa_ord0 + j], rope, 0, false);',
                      session)
        self.assertIn('qsa_rope_publish_registration(g, s.qsa_states[s.qsa_ord0])', session)
        self.assertIn('if (entry.first == &st)', layer)
        self.assertNotIn('QsaRopeRegistration', (ROOT / 'engine/include/strata/core/layer.hpp').read_text())
        mtp = (ROOT / 'engine/src/core/mtp.cpp').read_text()
        self.assertIn('&ss.qsa_states[ss.qsa_primary()]', mtp)


if __name__ == '__main__':
    unittest.main()
