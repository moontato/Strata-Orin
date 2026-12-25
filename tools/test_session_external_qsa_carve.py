#!/usr/bin/env python3
"""Host-compile actual session carve code with fake layer initializers; no CUDA residency is tested."""
import os
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parent.parent
src = (root / 'engine/src/core/session.cpp').read_text()
generate = (root / 'engine/src/program/generate.cpp').read_text()
# The sizing refusal must name the failure before the admission ledger can render.
start = generate.index('if (!arena_each || !payload) {')
end = generate.index('add("four private session arenas"', start)
refusal = generate[start:end]
assert 'unsupported shared Q8 geometry or sizing' in refusal
assert 'no admission ledger was evaluated' in refusal
assert refusal.index('std::fprintf(stderr') < refusal.index('return false;')

def segment(a, b):
    start = src.index(a)
    return src[start:src.index(b, start)]

state_math = segment('constexpr uint64_t SESSION_STATE_ALIGN = 256;', '}  // namespace\n\n/// `NG_HIST`')
carve = segment('static uint64_t ple_hist_bytes()', 'bool SessionState::init_gdn_deferred')
head = r'''
#include "strata/core/geometry.hpp"
#include "strata/core/orin_shared_q8.hpp"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <vector>
namespace strata::kernels {
constexpr int NG_HIST=3, NG_HC_DIM=64;
#ifdef STRATA_WITH_LOOP
int extra_qsa=0, extra_gdn=0;
int loop_extra_qsa_slots(int64_t,int64_t,int64_t) { return extra_qsa; }
int loop_extra_gdn_slots(int64_t,int64_t,int64_t) { return extra_gdn; }
#endif
}
namespace strata::core {
struct QsaState { void* arena=nullptr; void* payload=nullptr; };
struct QsaInitMark { size_t staging, streaming, pools; };
int owners=0, rollback_count=0;
std::recursive_mutex& qsa_init_mutex() {static std::recursive_mutex m; return m;}
QsaInitMark qsa_init_mark() {return {(size_t)owners,0,0};}
void qsa_init_rollback(QsaInitMark m) {owners=(int)m.staging; ++rollback_count;}
struct GdnBuffers {};
struct QsaBuffers {};
struct MoeBuffers {};
struct BlockBuffers { float* R=nullptr; };
struct SessionState {
  int64_t max_cells=0,k=0,layer_lo=0,layer_hi=0,qsa_ord0=0,qsa_alloc=0,gdn_ord0=0,gdn_alloc=0;
  void* gdn_defer=nullptr;
  GdnBuffers gdn; float* gdn_state=nullptr; void* qsa_state_arena=nullptr; QsaState* qsa_states=nullptr;
  QsaBuffers qsa_bufs; void* qsa_buf_arena=nullptr; void* moe_arena=nullptr; MoeBuffers moe;
  void* block_arena=nullptr; BlockBuffers block; float* ple_hist=nullptr; float* R=nullptr;
};
uint64_t gdn_buffers_bytes(const ModelGeometry&) {return 510;}
uint64_t qsa_state_bytes(const ModelGeometry&, int64_t cells, bool rope) {return uint64_t(cells)*3+(rope?513:257);}
struct Shapes { int page_size=4; };
Shapes qsa_shapes(const ModelGeometry&) {return {};}
uint64_t qsa_shared_q8_state_bytes(const ModelGeometry& g, int64_t cells, bool rope) {
  return qsa_state_bytes(g, cells, rope);
}
uint64_t qsa_buffers_bytes(const ModelGeometry&, int64_t) {return 140;}
uint64_t moe_buffers_bytes(const ModelGeometry&, int64_t) {return 271;}
uint64_t block_buffers_bytes(const ModelGeometry&) {return 390;}
void gdn_buffers_init(const ModelGeometry&,void*,GdnBuffers&) {}
int qsa_calls=0, fail_qsa=0, publishes=0, fail_publish=0;
uint64_t qsa_state_init(const ModelGeometry&,int64_t,void* p,QsaState& s,const QsaState*,int64_t,bool publish) {
  assert(!publish); s.arena=p; ++qsa_calls;
  if (qsa_calls==fail_qsa) return 0;
  ++owners; return 1;
}
uint64_t qsa_shared_q8_state_init(const ModelGeometry& g,int64_t cells,void* p,QsaState& s,
                                  const QsaState* rope,void* payload) {
  s.payload=payload;
  return qsa_state_init(g,cells,p,s,rope,0,false);
}
bool qsa_rope_publish_registration(const ModelGeometry&,QsaState&) {++publishes; return !fail_publish;}
void qsa_buffers_init(const ModelGeometry&,int64_t,void*,QsaBuffers&) {}
void moe_buffers_init(const ModelGeometry&,int64_t,void*,MoeBuffers&) {}
void block_buffers_init(const ModelGeometry&,void*,BlockBuffers&) {}
'''
tail = r'''
} // namespace
int main() {
  using namespace strata::core;
  ModelGeometry g; g.n_layers=8; g.qsa_interval=4;
  const int64_t cells=1024,k=2;
  auto full=session_bytes(g,cells,k,0,-1);
  auto qbytes=session_qsa_state_arena_bytes(g,cells,0,-1);
  auto scratch=session_execution_arena_bytes(g,cells,k,0,-1);
  assert(qbytes==qsa_state_bytes(g,cells,true)+qsa_state_bytes(g,cells,false));
  assert(scratch<full && full-scratch<=qbytes);
  void *a=nullptr,*b=nullptr,*c=nullptr;
  assert(posix_memalign(&a,256,full)==0);
  assert(posix_memalign(&b,256,scratch)==0);
  assert(posix_memalign(&c,256,qbytes)==0);
  SessionState normal,external;
  auto used_normal=session_init(g,cells,k,a,normal,0,-1);
  auto used_external=session_init_external_qsa(g,cells,k,b,scratch,c,qbytes,external,0,-1);
  assert(used_normal && used_normal<=full && used_external && used_external<=scratch);
  assert(external.qsa_state_arena==c && external.qsa_states[0].arena==c);
  assert(external.qsa_states[1].arena==(char*)c+qsa_state_bytes(g,cells,true));
  assert(normal.qsa_state_arena!=c && normal.qsa_alloc==external.qsa_alloc);
  assert(publishes==2 && owners==4);
  SessionState failed_later;
  qsa_calls=0; fail_qsa=2;
  assert(!session_init(g,cells,k,a,failed_later,0,-1));
  assert(publishes==2 && owners==4 && rollback_count==1); // prior layers were rolled back
  assert(failed_later.qsa_states==nullptr);
  SessionState failed_first;
  qsa_calls=0; fail_qsa=1;
  assert(!session_init(g,cells,k,a,failed_first,0,-1));
  assert(owners==4 && rollback_count==2 && publishes==2 && !failed_first.qsa_states);
  SessionState failed_publication;
  qsa_calls=0; fail_qsa=0; fail_publish=1;
  assert(!session_init(g,cells,k,a,failed_publication,0,-1));
  assert(owners==4 && rollback_count==3 && publishes==3 && !failed_publication.qsa_states);
  fail_publish=0;
  SessionState bad;
  assert(!session_init_external_qsa(g,cells,k,b,scratch-1,c,qbytes,bad,0,-1));
  assert(!session_init_external_qsa(g,cells,k,b,scratch,c,qbytes-1,bad,0,-1));
  assert(!session_init_external_qsa(g,cells,k,b,scratch,b,qbytes,bad,0,-1));
  assert(!session_init_external_qsa(g,cells,k,b,scratch,(char*)c+1,qbytes,bad,0,-1));
  assert(!session_init_external_qsa(g,cells,k,b,scratch,c,qbytes,external,0,-1));
  auto invalid=g; invalid.qsa_interval=0;
  assert(!session_qsa_state_arena_bytes(invalid,cells,0,-1));
  assert(!session_execution_arena_bytes(invalid,cells,k,0,-1));
  assert(session_qsa_state_arena_bytes(g,cells,0,1)==qsa_state_bytes(g,cells,true));
  // Full Q4-Lite only, with native-smoke layer ranges. The fake layer records
  // binding addresses; actual CUDA map contents are not exercised by this fake.
  ModelGeometry lite; lite.n_embd=2048; lite.n_layers=40; lite.n_head=16;
  lite.ssm_v_heads=32; lite.ssm_conv_channels=8192; lite.ssm_value_dim=4096;
  lite.hc_lr=256; lite.n_expert=256; lite.n_expert_used=8; lite.n_ff=512;
  lite.n_ff_shexp=512; lite.n_mtp_layers=0; // prepared trunk has no in-file MTP tail
  assert(orin_shared_q8_payload_bytes(lite)==11072962560ull);
  auto tail=lite; tail.n_mtp_layers=1;
  assert(orin_shared_q8_payload_bytes(tail)==11072962560ull);
  auto bad_shape=lite; bad_shape.n_head_kv++;
  assert(!orin_shared_q8_payload_bytes(bad_shape));
  assert(!session_shared_q8_bytes(bad_shape,100,8));
  auto bad_tail=lite; bad_tail.n_mtp_layers=2;
  assert(!orin_shared_q8_payload_bytes(bad_tail));
  assert(!orin_shared_q8_payload_bytes(g));
  assert(!session_shared_q8_bytes(lite,0,8));
  assert(!session_shared_q8_bytes(lite,262145,8));
  assert(!session_shared_q8_bytes(lite,100,0));
  auto size=session_shared_q8_bytes(lite,100,8);
  assert(size>0);
#ifdef STRATA_WITH_LOOP
  strata::kernels::extra_qsa=1; assert(!session_shared_q8_bytes(lite,100,8));
  strata::kernels::extra_qsa=0; strata::kernels::extra_gdn=1;
  assert(!session_shared_q8_bytes(lite,100,8)); strata::kernels::extra_gdn=0;
#endif
  void* private_base=nullptr; assert(posix_memalign(&private_base,256,size)==0);
  // Simulated non-dereferenced device range, separated from the host arena.
  OrinSharedQ8Backing backing{reinterpret_cast<void*>(uintptr_t(0x1000000000ull)),11072962560ull};
  SessionState shared;
  assert(!session_init_shared_q8(lite,100,8,private_base,size-1,backing,shared));
  auto short_backing=backing; --short_backing.bytes;
  assert(!session_init_shared_q8(lite,100,8,private_base,size,short_backing,shared));
  auto misaligned=backing; misaligned.base=(char*)backing.base+1;
  assert(!session_init_shared_q8(lite,100,8,private_base,size,misaligned,shared));
  auto wrapping=backing; wrapping.base=reinterpret_cast<void*>(~uintptr_t(255));
  assert(!session_init_shared_q8(lite,100,8,private_base,size,wrapping,shared));
  OrinSharedQ8Backing overlap{private_base,11072962560ull};
  assert(!session_init_shared_q8(lite,100,8,private_base,size,overlap,shared));
  qsa_calls=0; auto used=session_init_shared_q8(lite,100,8,private_base,size,backing,shared);
  assert(used && used<=size && shared.qsa_alloc==10);
  for (int i=0;i<10;++i)
    assert(shared.qsa_states[i].payload==(char*)backing.base+uint64_t(i)*1107296256ull);
  assert(!session_init_shared_q8(lite,100,8,private_base,size,backing,shared));
  void* private_more[3]{}; SessionState slots[3];
  for (int slot=0; slot<3; ++slot) {
    assert(posix_memalign(&private_more[slot],256,size)==0);
    assert(session_init_shared_q8(lite,100,8,private_more[slot],size,backing,slots[slot]));
    for (int i=0;i<10;++i) {
      assert(slots[slot].qsa_states[i].payload==shared.qsa_states[i].payload);
      assert(slots[slot].qsa_states[i].arena!=shared.qsa_states[i].arena);
    }
  }
  void* failed_base=nullptr; assert(posix_memalign(&failed_base,256,size)==0);
  SessionState shared_failed; const int old_owners=owners, old_rollbacks=rollback_count;
  qsa_calls=0; fail_qsa=5;
  assert(!session_init_shared_q8(lite,100,8,failed_base,size,backing,shared_failed));
  assert(owners==old_owners && rollback_count==old_rollbacks+1 && !shared_failed.qsa_states);
  fail_qsa=0; free(failed_base);
  for (int slot=0; slot<3; ++slot) { delete[] slots[slot].qsa_states; free(private_more[slot]); }
  delete[] shared.qsa_states; free(private_base);
  delete[] normal.qsa_states; delete[] external.qsa_states;
  free(a); free(b); free(c);
}
'''
with tempfile.TemporaryDirectory() as td:
    cpp = Path(td) / 'carve.cpp'; exe = Path(td) / 'carve'
    cpp.write_text(head + state_math + carve + tail)
    for flags in ([], ['-DSTRATA_WITH_LOOP']):
        subprocess.run([os.environ.get('CXX','g++'), '-std=c++17', '-Wall', '-Wextra', *flags,
                        '-I'+str(root/'engine/include'), str(cpp), '-o', str(exe)], check=True)
        subprocess.run([str(exe)], check=True)
print('actual session carve source passed host stand-in tests; no device allocation or graph tested')
