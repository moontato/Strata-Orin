#!/usr/bin/env python3
"""Compile the production expert-plan block with host stand-ins; no CUDA execution."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'engine/src/core/expert_source.cpp'


class MappedExpertDispatchTest(unittest.TestCase):
    def test_production_planner_and_fallback(self):
        text = SOURCE.read_text()
        begin = '        for (int q = 0; q < nd; ++q) {\n            const int64_t i0 = distinct[q];'
        end = '        if (d.fetch_admit > 0 && P.dst2 != nullptr)'
        self.assertEqual(text.count(begin), 1)
        block = text[text.index(begin):text.index(end, text.index(begin))]
        self.assertIn('++d.pcie_experts;', block)
        self.assertIn('++d.multi_entries;', text)
        self.assertIn('++d.offload_entries;', text)
        self.assertIn('d.multi_misses += njobs;', text)
        self.assertNotIn('device_alias(d.layers, ids[i0])', block)
        head = r'''
#include <cassert>
#include <cstdint>
#include <cstddef>
#include <set>
#include <vector>
struct GpuPlanSink {
    unsigned long long ptr[64]{}, ptr2[64]{}, staging=0x8000;
    int start[65]{}, start2[65]{}, dst[64]{}, tok[64]{};
    int staging_cap=64, pcie_mode=1;
    bool device_hits_only=false;
};
struct Source {
    uint8_t data[4]{};
    bool pinned_ok[4]{true,true,true,true}, alias_ok[4]{true,true,true,true};
    int alias_reads[4]{};
    bool pinned(int, int e) {return pinned_ok[e];}
    const uint8_t* blob(int, int e) {return &data[e];}
    const uint8_t* device_alias(int, int e) {++alias_reads[e]; return alias_ok[e] ? &data[e] : nullptr;}
};
struct Peer { bool has(int,int) {return false;} };
struct Foresight {
    bool has(int,int) {return false;}
    bool take(int,int,unsigned long long&) {return false;}
    void note_miss(Source*,int,int) {}
};
struct Dispatch {
    Source* src; int layers=0, n_expert=4; int32_t* host_res;
    Peer* peer=nullptr; Foresight* fs=nullptr;
    const uint8_t* cache_base=nullptr; const uint64_t* cache_slot_off=nullptr;
    int cache_blob=16; int pcie_experts=0;
};
struct Layout { uint64_t blob_bytes(int) {return 16;} };
struct Result { std::vector<int> kind, dst; std::vector<unsigned long long> ptr;
    int gpu_groups=0, gpu_entries=0, cpu_entries=0, cpu_jobs=0, hits=0, alias_calls=0; };
Result plan(Source& src, int mode, int cap, const std::vector<int32_t>& in, bool hit=false) {
    int32_t resident[4]={-1,-1,-1,-1};
    uint8_t cache[64]{}; if (hit) resident[2]=0;
    Dispatch d{&src,0,4,resident}; d.cache_base=cache;
    GpuPlanSink sink; sink.pcie_mode=mode; sink.staging_cap=cap;
    GpuPlanSink& P=sink; Layout lay; int k=(int)in.size();
    int64_t n=in.size(); const int32_t* ids=in.data();
    int64_t distinct[64]{}, first_of[64]{}; int nd=0,nmiss=0;
    for(int64_t i=0;i<n;++i) {
        first_of[i]=i;
        for(int64_t j=0;j<i;++j) if(ids[j]==ids[i]) {first_of[i]=first_of[j];break;}
        if(first_of[i]==i) { distinct[nd++]=i; if(resident[ids[i]]<0) ++nmiss; }
    }
    bool skip_d[64]{},pick[64]{}, fetch_on=false; int m=nmiss;
    auto helper_holds=[](int32_t){return false;};
    int32_t kind[64]{}; int miss_rank=0,groups=0,entries=0,fetches=0;
    const uint8_t* dma_src[64]{}; const uint8_t* mapped_src[64]{}; int64_t pcie_i0[64]{};
'''
        tail = r'''
    (void)dma_src;
    Result r; r.gpu_groups=d.pcie_experts; r.kind.assign(kind,kind+n);
    for(int q=0;q<fetches;++q) { assert(P.ptr2[q]!=0); r.ptr.push_back(P.ptr2[q]); }
    for(int i=0;i<entries;++i) r.dst.push_back(P.dst[i]);
    std::set<int> cpu_ids;
    for(int i=0;i<n;++i) {
        if(kind[i]==1) ++r.gpu_entries;
        else if(kind[i]==0) ++r.hits;
        else if(kind[i]==-1) {++r.cpu_entries; cpu_ids.insert(ids[i]);}
        else assert(false);
    }
    r.cpu_jobs=(int)cpu_ids.size();
    for(int x:src.alias_reads) r.alias_calls+=x;
    return r;
}
int main() {
    // Repeated rows of one expert are one GPU group but two routed entries.
    { Source s; auto r=plan(s,1,64,{0,1,1,2});
      assert(r.gpu_groups==3 && r.gpu_entries==4 && r.cpu_entries==0 && r.cpu_jobs==0);
      assert(r.ptr.size()==3 && r.dst.size()==4 && r.alias_calls==3); }
    // Pinned but unaddressable: all its routed rows remain CPU jobs, with no null GPU pointer.
    for(int mode: {1,2}) { Source s; s.alias_ok[1]=false; auto r=plan(s,mode,64,{0,1,1,2});
      assert(r.gpu_groups==2 && r.gpu_entries==2 && r.cpu_entries==2 && r.cpu_jobs==1);
      assert((r.kind==std::vector<int>{1,-1,-1,1}) && r.ptr.size()==2 && r.dst.size()==2);
      assert(r.alias_calls==3); }
    // DMA does not consume a mapped alias and must retain its old behavior.
    { Source s; s.alias_ok[1]=false; auto r=plan(s,0,64,{0,1,1,2});
      assert(r.gpu_groups==3 && r.cpu_entries==0 && r.alias_calls==0); }
    // Unpinned blobs and a full group capacity both fall back, with their rows intact.
    { Source s; s.pinned_ok[0]=false; auto r=plan(s,1,1,{0,1,1,2});
      assert(r.gpu_groups==1 && r.gpu_entries==2 && r.cpu_entries==2 && r.cpu_jobs==2);
      assert((r.kind==std::vector<int>{-1,1,1,-1})); }
    // Cache hits do not query an alias and retain their own accounting.
    { Source s; s.alias_ok[2]=false; auto r=plan(s,1,64,{0,1,2},true);
      assert(r.gpu_groups==2 && r.gpu_entries==2 && r.hits==1 && r.cpu_entries==0);
      assert(s.alias_reads[2]==0); }
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            cpp = Path(tmp) / 'dispatch.cpp'
            exe = Path(tmp) / 'dispatch'
            cpp.write_text(head + block + tail)
            subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-Wall', '-Wextra', '-Werror',
                            str(cpp), '-o', str(exe)], check=True)
            subprocess.run([str(exe)], check=True)


if __name__ == '__main__':
    unittest.main()
