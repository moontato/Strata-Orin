#!/usr/bin/env python3
"""Host stand-in experiment; no GPU or numerical parity claim."""
from pathlib import Path
import subprocess
import tempfile
from host_cuda_stand_in import build
from test_orin_shared_serve_cuda import TEST


def run(enabled):
    source = TEST.replace('const uint32_t logical = long_prompt ? 1040 : 12;',
                          'const uint32_t logical = long_prompt ? 8200 : 12;')
    source = source.replace('Pool pool({long_prompt ? 2048u : 16u, logical, 4});',
                            'Pool pool({long_prompt ? 16384u : 16u, logical, 4});')
    begin = source.index('    if (long_prompt) {\n        std::string text = "1";')
    end = source.index('    assert(pre(0, one, "1,2,3,4,5", 2)', begin)
    branch = r'''
    if (long_prompt) {
        std::string text="1";
        for (unsigned i=1;i<8192;++i) text+=",1";
        assert(pre(0,one,text,1) && reused==0);
        while (!complete) assert(a.prefill_unit(0,one,text,complete));
        assert(private_pos[0]==8192);
        assert(a.decode(0,one,token) && a.finish_run(0,one,8193));
#ifdef STRATA_ORIN_CANONICAL_BOUNDARY_EXPERIMENT
        assert((chunk_sizes==std::vector<uint32_t>{1024,1024,1024,1022,1024,1024,1024,1022}));
        assert(std::find(commits.begin(),commits.end(),std::make_tuple(0u,4094u,4095u))!=commits.end());
        assert(std::find(commits.begin(),commits.end(),std::make_tuple(0u,4095u,4096u))!=commits.end());
#else
        assert((chunk_sizes==std::vector<uint32_t>{1024,1024,1024,1024,1024,1024,1024,1023}));
#endif
        return 0;
    }
'''
    source = source[:begin] + branch + source[end:]
    if enabled:
        source = '#define STRATA_ORIN_CANONICAL_BOUNDARY_EXPERIMENT 1\n' + source
    with tempfile.TemporaryDirectory() as tmp:
        binary = build({'test.cpp': source}, Path(tmp), 'test.cpp')
        subprocess.run([str(binary), 'long'], check=True, timeout=30)


if __name__ == '__main__':
    run(False)
    run(True)
    print('canonical boundary host stand-in: default and experimental paths passed')
