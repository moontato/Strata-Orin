#!/usr/bin/env python3
"""Compile the actual CUDA VmmRange host methods with failure-injected fake driver calls."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ElasticKvOwnershipTest(unittest.TestCase):
    def test_production_range_failures_and_loans(self):
        source = (ROOT / 'engine/src/core/vmm.cpp').read_text()
        begin = source.index('bool VmmRange::reserve(uint64_t bytes)')
        end = source.index('}  // namespace strata::core', begin)
        methods = source[begin:end]
        free_start = source.index('void vmm_chunk_free(VmmChunk h)')
        free_end = source.index('\nbool VmmRange::reserve', free_start)
        chunk_free = source[free_start:free_end]
        head = r'''
#include "strata/core/vmm.hpp"
#include "strata/core/cleanup_failstop.hpp"
#include <cassert>
#include <sys/wait.h>
#include <sys/resource.h>
#include <unistd.h>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <type_traits>
using CUdeviceptr=unsigned long long;
using CUmemGenericAllocationHandle=unsigned long long;
using CUdevice=int;
using CUresult=int;
struct CUmemAccessDesc {struct {int type=0,id=0;} location; int flags=0;};
constexpr int CUDA_SUCCESS=0, CU_MEM_LOCATION_TYPE_DEVICE=1, CU_MEM_ACCESS_FLAGS_PROT_READWRITE=2;
static std::set<unsigned long long> live;
static std::map<CUdeviceptr,unsigned long long> mappings;
static int reserves=0, frees=0, creates=0, maps=0, accesses=0, unmaps=0;
static int fail_reserve=0, fail_create=0, fail_map=0, fail_access=0, fail_unmap=0, fail_free_va=0, fail_free_chunk=0;
static unsigned long long next_handle=1;
static int reserve_va(CUdeviceptr* p,size_t,size_t,CUdeviceptr,unsigned long long) {
 ++reserves; if(fail_reserve) return 1; *p=4096; return 0;
}
static int fake_free_va(CUdeviceptr p,size_t) {assert(p==4096 && mappings.empty()); ++frees; return fail_free_va ? 1 : 0;}
static int map_va(CUdeviceptr p,size_t,size_t,CUmemGenericAllocationHandle h,unsigned long long) {
 ++maps; if(maps==fail_map) return 1; assert(live.count(h)); assert(mappings.emplace(p,h).second); return 0;
}
static int unmap_va(CUdeviceptr p,size_t) {++unmaps; if(fail_unmap) return 1; assert(mappings.erase(p)==1); return 0;}
static int access_va(CUdeviceptr,size_t,const CUmemAccessDesc*,size_t) {++accesses; return accesses==fail_access ? 1 : 0;}
static int release_chunk(CUmemGenericAllocationHandle h) {if(fail_free_chunk) return 1; assert(live.erase(h)==1); return 0;}
namespace strata::core {
struct Api {bool ok=true; uint64_t gran=256; int dev=0;
 decltype(&reserve_va) reserve=&reserve_va; decltype(&fake_free_va) free_va=&fake_free_va;
 decltype(&map_va) map=&map_va; decltype(&unmap_va) unmap=&unmap_va; decltype(&access_va) access=&access_va;
 decltype(&release_chunk) release=&release_chunk;};
static const Api& api() {static Api a; return a;}
bool vmm_available() {return true;} uint64_t vmm_granularity() {return 256;}
VmmChunk vmm_chunk_new() {++creates; if(creates==fail_create) return 0; auto h=next_handle++; assert(live.insert(h).second); return h;}
'''
        tail = r'''
} // namespace
using namespace strata::core;
static void clean() {
 assert(live.empty() && mappings.empty()); reserves=frees=creates=maps=accesses=unmaps=0;
 fail_reserve=fail_create=fail_map=fail_access=fail_unmap=fail_free_va=fail_free_chunk=0;
}
struct Pool { VmmRange range; };
struct View {unsigned char* base; int pool_index;};
static_assert(!std::is_copy_constructible<VmmRange>::value);
static_assert(!std::is_copy_constructible<std::unique_ptr<Pool>>::value);
int main() {
 struct rlimit limit{0,0}; assert(setrlimit(RLIMIT_CORE,&limit)==0);
 clean(); {VmmRange r; fail_reserve=1; assert(!r.reserve(1024)); assert(!r.base());} clean();
 clean(); {VmmRange r; assert(!r.reserve(std::numeric_limits<uint64_t>::max())); assert(!reserves);} clean();
 // Each allocation/map failure leaves any prior successful chunks owned by the
 // local pool. Destruction unwinds those chunks and its VA reservation.
 for(int i=1;i<=3;++i) {clean(); {auto p=std::make_unique<Pool>(); assert(p->range.reserve(768));
   fail_create=i; assert(!p->range.map_range(0,3,[]{return VmmChunk(0);}));} clean();}
 for(int i=1;i<=3;++i) {clean(); {auto p=std::make_unique<Pool>(); assert(p->range.reserve(768));
   fail_map=i; assert(!p->range.map_range(0,3,[]{return VmmChunk(0);}));} clean();}
 clean(); {auto p=std::make_unique<Pool>(); assert(p->range.reserve(768)); fail_access=1;
   assert(!p->range.map_range(0,3,[]{return VmmChunk(0);})); assert(p->range.mapped_count()==0);} clean();

 // Later initialization failure also destroys the unpublished pool owner.
 clean(); {auto p=std::make_unique<Pool>(); assert(p->range.reserve(512));
   assert(p->range.map_range(0,2,[]{return VmmChunk(0);})); View v{p->range.base(),0};
   {auto borrowed=v; assert(borrowed.base==v.base);} assert(live.size()==2); } clean();
 // An expert loan transfers ownership into the range and back on unmap.
 clean(); {auto loan=vmm_chunk_new(); VmmRange r; assert(r.reserve(256));
   assert(r.map_range(0,1,[&]{return loan;})); assert(r.unmap(0)==loan);
   assert(r.release()); assert(live.count(loan)); vmm_chunk_free(loan); assert(r.release());} clean();
 // A refused cleanup must terminate the process rather than return to inference.
 for (int which=1;which<=3;++which) {
   pid_t pid=fork(); assert(pid>=0);
   if (!pid) {VmmRange r; assert(r.reserve(256)); assert(r.map_range(0,1,[]{return VmmChunk(0);}));
     if(which==1) fail_unmap=1;
     if(which==2) fail_free_chunk=1;
     if(which==3) fail_free_va=1;
     (void)r.release(); _exit(0);}
   int status=0; assert(waitpid(pid,&status,0)==pid); assert(WIFSIGNALED(status) || (WIFEXITED(status) && WEXITSTATUS(status)!=0));
 } clean();
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            cpp = Path(tmp) / 'test.cpp'; exe = Path(tmp) / 'test'
            cpp.write_text(head + chunk_free + methods + tail)
            subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-Wall', '-Wextra', '-Werror',
                            '-I', str(ROOT / 'engine/include'), str(cpp), '-o', str(exe)], check=True)
            subprocess.run([str(exe)], check=True)

    def test_qsa_ownership_wiring(self):
        text = (ROOT / 'engine/src/core/layer.cpp').read_text()
        init = text.split('uint64_t qsa_state_init(', 1)[1].split('bool qsa_rope_publish_registration', 1)[0]
        self.assertIn('std::unique_ptr<ElasticPool> pending_pool', init)
        self.assertLess(init.index('cudaDeviceSynchronize() != cudaSuccess'), init.index('g_pools.push_back(std::move(pending_pool))'))
        self.assertLess(init.index('g_pools.reserve('), init.index('qsa_rope_publish_registration(g, st)'))
        self.assertNotIn('VmmRange', (ROOT / 'engine/include/strata/core/layer.hpp').read_text().split('struct QsaState', 1)[1].split('};', 1)[0])


if __name__ == '__main__':
    unittest.main()
