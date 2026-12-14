#!/usr/bin/env python3
"""Host-compile MTP's actual retry block with a fake QSA initializer and CUDA allocator."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
class MtpRetryTest(unittest.TestCase):
    def test_retry_and_failed_cleanup(self):
        text = (ROOT/'engine/src/core/mtp.cpp').read_text()
        a = text.index('    uint64_t sb = qsa_state_bytes(g, max_cells, false, ring);')
        b = text.index('    qsa_set_kv_int8(kv_int8_was);', a)
        block = text[a:b]
        head = r'''
#include "strata/core/cleanup_failstop.hpp"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
using namespace strata::core;
using cudaError_t=int; constexpr int cudaSuccess=0;
static int calls=0, mode=1, fail_second=0, bad_free=0, frees=0, mallocs=0;
struct QsaState {int kv_mode=0;};
struct Session {QsaState* qsa_states; int qsa_primary() {return 0;}};
struct Geometry {};
static uint64_t qsa_state_bytes(Geometry,int64_t,bool,int64_t) {return 64;}
static int cudaMalloc(void** p,uint64_t) {++mallocs; *p=(void*)(uintptr_t)(0x1000+mallocs); return 0;}
static int cudaFree(void*) {++frees; return bad_free ? 1 : 0;}
static int cudaGetLastError() {return 0;}
static uint64_t qsa_state_init(Geometry,int64_t,void*,QsaState& st,const QsaState*,int64_t ring) {
 ++calls; if(calls==1) {st.kv_mode=mode; return 0;}
 assert(ring==-1); return fail_second ? 0 : 1;
}
static bool run() {
 Geometry g; int64_t max_cells=64,ring=32; void* state_arena_=nullptr; QsaState st_,primary;
 Session ss{&primary}; std::string err;
'''
        tail = r'''
 return true;
}
int main() {
 struct rlimit lim{0,0}; assert(setrlimit(RLIMIT_CORE,&lim)==0);
 calls=mallocs=frees=0; mode=1; assert(run()); assert(calls==2 && mallocs==2 && frees==1);
 calls=mallocs=frees=0; mode=0; assert(!run()); assert(calls==1 && mallocs==1 && frees==1);
 calls=mallocs=frees=0; mode=1; fail_second=1; assert(!run()); assert(calls==2 && frees==2); fail_second=0;
 pid_t pid=fork(); assert(pid>=0); if(!pid) {calls=mallocs=frees=0; mode=1; bad_free=1; (void)run(); _exit(0);}
 int status; assert(waitpid(pid,&status,0)==pid); assert(WIFSIGNALED(status) && WTERMSIG(status)==SIGABRT);
}
'''
        with tempfile.TemporaryDirectory() as td:
            cpp=Path(td)/'test.cpp'; exe=Path(td)/'test'; cpp.write_text(head+block+tail)
            subprocess.run([os.environ.get('CXX','c++'),'-std=c++17','-Wall','-Wextra','-Werror',
                            '-I',str(ROOT/'engine/include'),str(cpp),'-o',str(exe)],check=True)
            subprocess.run([str(exe)],check=True)
if __name__ == '__main__': unittest.main()
