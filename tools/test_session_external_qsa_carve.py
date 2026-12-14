#!/usr/bin/env python3
"""Host-compile actual session carve code with fake layer initializers; no CUDA residency is tested."""
import os
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parent.parent
src = (root / 'engine/src/core/session.cpp').read_text()

def segment(a, b):
    start = src.index(a)
    return src[start:src.index(b, start)]

state_math = segment('constexpr uint64_t SESSION_STATE_ALIGN = 256;', '}  // namespace\n\n/// `NG_HIST`')
carve = segment('static uint64_t ple_hist_bytes()', 'bool SessionState::init_gdn_deferred')
head = r'''
#include "strata/core/geometry.hpp"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <vector>
namespace strata::kernels { constexpr int NG_HIST=3, NG_HC_DIM=64; }
namespace strata::core {
struct QsaState { void* arena=nullptr; };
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
  GdnBuffers gdn; float* gdn_state=nullptr; void* qsa_state_arena=nullptr; QsaState* qsa_states=nullptr;
  QsaBuffers qsa_bufs; void* qsa_buf_arena=nullptr; void* moe_arena=nullptr; MoeBuffers moe;
  void* block_arena=nullptr; BlockBuffers block; float* ple_hist=nullptr; float* R=nullptr;
};
uint64_t gdn_buffers_bytes(const ModelGeometry&) {return 510;}
uint64_t qsa_state_bytes(const ModelGeometry&, int64_t cells, bool rope) {return uint64_t(cells)*3+(rope?513:257);}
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
  delete[] normal.qsa_states; delete[] external.qsa_states;
  free(a); free(b); free(c);
}
'''
with tempfile.TemporaryDirectory() as td:
    cpp = Path(td) / 'carve.cpp'; exe = Path(td) / 'carve'
    cpp.write_text(head + state_math + carve + tail)
    subprocess.run([os.environ.get('CXX','g++'), '-std=c++17', '-Wall', '-Wextra',
                    '-I'+str(root/'engine/include'), str(cpp), '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
print('actual session carve source passed host stand-in tests; no device allocation or graph tested')
