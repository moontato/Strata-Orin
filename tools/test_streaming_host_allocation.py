#!/usr/bin/env python3
"""Host failure-injection tests for streaming-KV host ownership; no GPU is used."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class StreamingHostAllocationTest(unittest.TestCase):
    def test_acquisition_failure_move_and_cleanup(self):
        code = r'''
#include "strata/core/streaming_host_allocation.hpp"
#include <cassert>
#include <string>
#include <type_traits>
#include <utility>
using A = strata::core::StreamingHostAllocation;
static_assert(!std::is_copy_constructible<A>::value && !std::is_copy_assignable<A>::value);
static_assert(std::is_nothrow_move_constructible<A>::value && std::is_nothrow_move_assignable<A>::value);
struct Ops {
 static inline bool cuda_ok=true, map_ok=true, register_ok=true;
 static inline std::string events;
 static inline char cuda_mem[8], mapped_mem[8];
 static void clear() {cuda_ok=map_ok=register_ok=true; events.clear();}
 static void* allocate_cuda(size_t) { events+='C'; return cuda_ok ? cuda_mem : nullptr; }
 static void release_cuda(void* p,size_t n) noexcept {assert(p==cuda_mem && n==123); events+='c';}
 static void* map_anonymous(size_t) {events+='M'; return map_ok ? mapped_mem : nullptr;}
 static bool register_memory(void* p,size_t) {assert(p==mapped_mem); events+='R'; return register_ok;}
 static void unmap_anonymous(void* p,size_t n) noexcept {assert(p==mapped_mem && n==123); events+='m';}
 static void release_registered(void* p,size_t n) noexcept {assert(p==mapped_mem && n==123); events+='U'; events+='m';}
};
int main() {
 { Ops::clear(); auto a=A::allocate<Ops>(123,false,true); assert(a && a.kind()==A::Kind::CudaHost && a.bytes()==123);
   assert(Ops::events=="C"); a.reset(); a.reset(); assert(!a && a.kind()==A::Kind::None && Ops::events=="Cc"); }
 { Ops::clear(); Ops::cuda_ok=false; auto a=A::allocate<Ops>(123,false,true);
   assert(a && a.kind()==A::Kind::RegisteredAnonymous && Ops::events=="CMR"); a.reset(); assert(Ops::events=="CMRUm"); }
 { Ops::clear(); auto a=A::allocate<Ops>(123,true,true); assert(a.kind()==A::Kind::RegisteredAnonymous && Ops::events=="MR");
   A b=std::move(a); assert(!a && b); a.reset(); b.reset(); b.reset(); assert(Ops::events=="MRUm"); }
 { Ops::clear(); Ops::register_ok=false; auto a=A::allocate<Ops>(123,true,true);
   assert(a.kind()==A::Kind::CudaHost && Ops::events=="MRmC"); a.reset(); assert(Ops::events=="MRmCc"); }
 { Ops::clear(); Ops::map_ok=false; auto a=A::allocate<Ops>(123,true,true);
   assert(a.kind()==A::Kind::CudaHost && Ops::events=="MC"); }
 { Ops::clear(); Ops::cuda_ok=false; Ops::register_ok=false; auto a=A::allocate<Ops>(123,false,true);
   assert(!a && Ops::events=="CMRm"); a.reset(); assert(Ops::events=="CMRm"); }
 { Ops::clear(); Ops::cuda_ok=false; Ops::map_ok=false; auto a=A::allocate<Ops>(123,false,true);
   assert(!a && Ops::events=="CM"); }
 { Ops::clear(); Ops::cuda_ok=false; auto a=A::allocate<Ops>(123,false,false);
   assert(!a && Ops::events=="C"); }
 { Ops::clear(); auto a=A::allocate<Ops>(123,false,true); auto b=A::allocate<Ops>(123,true,true);
   b=std::move(a); assert(!a && b.kind()==A::Kind::CudaHost && Ops::events=="CMRUm");
   b=std::move(b); assert(b); b.reset(); assert(Ops::events=="CMRUmc"); }
 // A failed device alias query destroys the local owner; a successful one is moved to the owner registry.
 { Ops::clear(); {auto a=A::allocate<Ops>(123,true,true); assert(a); /* alias failed */}
   assert(Ops::events=="MRUm"); }
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'test.cpp'
            exe = Path(tmp) / 'test'
            src.write_text(code)
            subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-Wall', '-Wextra', '-Werror',
                            '-I', str(ROOT / 'engine/include'), str(src), '-o', str(exe)], check=True)
            subprocess.run([str(exe)], check=True)

    def test_production_wiring(self):
        text = (ROOT / 'engine/src/core/layer.cpp').read_text()
        self.assertIn('cudaHostUnregister(p)', text)
        self.assertIn('host_free_guarded(p)', text)
        self.assertIn('cudaHostGetDevicePointer((void**) &d, h, 0) != cudaSuccess || d == nullptr', text)
        self.assertLess(text.index('cudaHostGetDevicePointer((void**) &d, h, 0)'),
                        text.index('kv_host_owners().push_back(std::move(allocation))'))
        header = (ROOT / 'engine/include/strata/core/layer.hpp').read_text()
        self.assertNotIn('StreamingHostAllocation', header)  # QsaState stays a non-owning view


if __name__ == '__main__':
    unittest.main()
