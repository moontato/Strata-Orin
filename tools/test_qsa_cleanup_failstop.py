#!/usr/bin/env python3
"""Host fake-driver tests: production cleanup blocks must fail closed."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

class CleanupTest(unittest.TestCase):
    def test_transaction_source_wiring(self):
        layer = (ROOT/'engine/src/core/layer.cpp').read_text()
        init = layer.split('uint64_t qsa_state_init(', 1)[1].split('std::recursive_mutex& qsa_init_mutex()', 1)[0]
        sync = init.index('cudaDeviceSynchronize() != cudaSuccess')
        self.assertGreater(init.index('qsa_staging_owners().push_back(std::move(staging))'), sync)
        self.assertGreater(init.index('kv_host_owners().push_back(std::move(allocation))'), sync)
        self.assertIn('KvHostAllocation allocation;', init)
        self.assertIn('std::unique_ptr<ElasticPool> pending_pool;', init)
        session = (ROOT/'engine/src/core/session.cpp').read_text()
        self.assertIn('qsa_init_rollback(mark)', session)
        self.assertIn('s.qsa_states[s.qsa_ord0 + j]', session)
        sycl = (ROOT/'engine/sycl/src/core/layer.cpp').read_text()
        self.assertIn('const QsaState* share_rope, int64_t ring_cells, bool publish_rope)', sycl)

    def test_registered_and_pinned_cleanup(self):
        layer = (ROOT / 'engine/src/core/layer.cpp').read_text()
        ops = layer[layer.index('struct KvHostOps {'):layer.index('using KvHostAllocation =')]
        budget = (ROOT / 'engine/include/strata/core/pin_budget.hpp').read_text()
        free = budget[budget.index('inline void free_locked('):budget.index('\ninline uint64_t soft_reserve_default_mib', budget.index('inline void free_locked('))]
        head = r'''
#include "strata/core/cleanup_failstop.hpp"
#include <cassert>
#include <cerrno>
#include <cstdint>
#include <sys/wait.h>
#include <sys/resource.h>
#include <unistd.h>
using cudaError_t=int;
constexpr int cudaSuccess=0, cudaHostAllocMapped=1, cudaHostAllocPortable=2, cudaHostRegisterPortable=4, cudaHostRegisterMapped=8;
constexpr int PROT_READ=1, PROT_WRITE=2, MAP_PRIVATE=4, MAP_ANONYMOUS=8;
#define MAP_FAILED ((void*)-1)
static int fail_unregister=0, fail_munmap=0, fail_free=0, uncharges=0;
static int cudaHostUnregister(void*) {return fail_unregister;}
static int cudaHostRegister(void*,size_t,unsigned) {return 0;}
static int cudaGetLastError() {return 0;}
static int cudaFreeHost(void*) {return fail_free;}
static void* mmap(void*,size_t,int,int,int,int) {return (void*)0x1000;}
static int munmap(void*,size_t) {if(fail_unregister) _exit(44); if(fail_munmap) {errno=12; return -1;} return 0;}
namespace strata::core {
int host_alloc_guarded(void** p,size_t,unsigned) {*p=(void*)0x1000; return 0;}
void host_free_guarded(void*) {}
namespace pin_detail { struct State {};
void sim_uncharge(State&,void*) {++uncharges;}
'''
        body = r'''
} // pin_detail
} // core
using namespace strata::core;
'''
        tail = r'''
static void expect_abort(int which) {
 pid_t pid=fork(); assert(pid>=0);
 if(!pid) {
  if(which==1) {fail_unregister=1; KvHostOps::release_registered((void*)0x1000,256);}
  if(which==2) {fail_munmap=1; KvHostOps::release_registered((void*)0x1000,256);}
  if(which==3) {fail_munmap=1; KvHostOps::unmap_anonymous((void*)0x1000,256);}
  if(which==4) {fail_free=1; pin_detail::State s; pin_detail::free_locked(s,(void*)0x1000);}
  _exit(0);
 }
 int status; assert(waitpid(pid,&status,0)==pid); assert(WIFSIGNALED(status) && WTERMSIG(status)==SIGABRT);
}
int main() {
 struct rlimit limit{0,0}; assert(setrlimit(RLIMIT_CORE,&limit)==0);
 pin_detail::State s; pin_detail::free_locked(s,(void*)0x1000); assert(uncharges==1);
 KvHostOps::release_registered((void*)0x1000,256);
 for(int i=1;i<=4;++i) expect_abort(i);
}
'''
        with tempfile.TemporaryDirectory() as td:
            cpp=Path(td)/'test.cpp'; exe=Path(td)/'test'
            cpp.write_text(head + free + body + ops + tail)
            subprocess.run([os.environ.get('CXX','c++'),'-std=c++17','-Wall','-Wextra','-Werror',
                            '-I',str(ROOT/'engine/include'),str(cpp),'-o',str(exe)],check=True)
            subprocess.run([str(exe)],check=True)

if __name__ == '__main__':
    unittest.main()
