#!/usr/bin/env python3
"""check_mem_admission_block_compile.py - the STRATA_MEM_ADMIT block of src/program/generate.cpp, compiled and run.

generate.cpp itself needs a CUDA toolkit, a model and a GPU; this needs a C++ compiler.  The block's text is sliced
out of generate.cpp and built against the declarations it makes of the engine (session_bytes, qsa_kv_host_bytes,
qsa_state_bytes, qsa_kv_elastic_cells, the experts' arena figure, cudaGetDevice, read_facts), while the arithmetic it
prices with is the real thing: include/strata/core/kv_backing.hpp and include/strata/core/mem_admission.hpp are
compiled as they are, not stubbed.  If the block in the file does not compile, or does not behave, this says so.

Five cases:
  1  STRATA_MEM_ADMIT unset        nothing runs, the start continues
  2  advisory, over budget        the ledger is printed, the start continues, and the shortfall is named
  3  strict, over budget          the ledger is printed and the start returns 1 before the slots are carved
  4  strict, it fits             the ledger is printed, the start continues, no refusal
  5  strict, a figure unreadable  the ledger says what could not be read and the start returns 1: unknown is not a pass

Exit 0 when all five behave as stated.  No GPU, no CUDA, no model, no download.
"""
import os
import subprocess
import sys
import tempfile

ENGINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine")
GEN = os.path.join(ENGINE, "src", "program", "generate.cpp")
START = "        // The admission ledger."
END = "        uint64_t bytes0 = 0;"

PREAMBLE = r"""
// ---- the declarations the block makes of the engine, and the numbers a test wants to hand it -------------
#include "strata/core/geometry.hpp"      // the real ModelGeometry, not a look-alike
#include "strata/core/kv_backing.hpp"
#include "strata/core/mem_admission.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

// cudaGetDevice / cudaGetLastError: generate.cpp gets them from <cuda_runtime.h>; here they answer "device 0".
#define CUDA_STUB_OK 0
static int cudaGetDevice(int* d) { *d = 0; return CUDA_STUB_OK; }
static int cudaGetLastError() { return CUDA_STUB_OK; }
#define cudaSuccess CUDA_STUB_OK

namespace strata::core {
strata::kernels::QsaShapes qsa_shapes(const ModelGeometry&) {   // layout.hpp's function, at the shapes of a q4_lite build
    strata::kernels::QsaShapes s{};
    s.n_head = 16; s.n_head_kv = 2; s.head_dim = 256; s.idx_dim = 128; s.idx_block = 4; s.page_size = 4; s.n_rot = 64;
    return s;
}
uint64_t session_bytes(const ModelGeometry&, int64_t, int64_t, int64_t, int64_t) { return CASE_SESSION; }
uint64_t qsa_kv_host_bytes() { return CASE_HOST; }
bool qsa_kv_elastic() { return true; }
int64_t qsa_kv_elastic_cells() { return 16384; }
uint64_t qsa_state_bytes(const ModelGeometry&, int64_t, bool, int64_t) { return CASE_DRAFT; }
uint64_t vmm_granularity() { return 2ull << 20; }
bool qsa_kv_hybrid() { return false; }
bool qsa_kv_q4() { return false; }
bool qsa_kv_int8() { return true; }
int64_t qsa_kv_resident() { return 4096; }
}  // namespace strata::core

namespace strata::core::detail {
struct HostMemory { long long available = 0; unsigned long long cgroup_limit = ~0ull; };
}

namespace strata::core::admission {
// read_facts is src/core/mem_admission.cpp's half (it needs the runtime); here the case decides what it answers.
Facts read_facts(int) {
    Facts f;
    f.ram_total = 61ull << 30;
    f.reserve = 8ull << 30;
    f.source = "stubbed figures (the block's own arithmetic, the case's own numbers)";
#if ADM_CASE == 5
    f.device_known = false;
    f.unified = true;
    f.host_known = true;
    f.ram_available = 20ull << 30;
    f.why = "cudaMemGetInfo did not answer (the aperture is unknown and the pool is shared)";
    return f;
#endif
    f.ok = true;
    f.device_known = true;
    f.host_known = true;
    f.unified = true;
    f.device_total = 30ull << 30;
#if ADM_CASE == 4
    f.device_free = 44ull << 30;
    f.ram_available = 48ull << 30;   // a bigger board: the same start fits
#else
    f.device_free = 24ull << 30;
    f.ram_available = 20ull << 30;   // the Orin's figure before the engine allocated anything
#endif
    return f;
}
}  // namespace strata::core::admission

static const uint64_t GiB = 1ull << 30;
"""

MAIN_TAIL = r"""
    std::fprintf(stderr, "AFTER-BLOCK: the start continued\n");
    return 0;
}
"""


def main():
    cxx = os.environ.get("CXX") or "c++"
    if not os.path.isfile(GEN):
        print("SKIPPED: src/program/generate.cpp is not in this tree")
        return 77
    with open(GEN, "r", encoding="utf-8") as f:
        gen = f.read()
    i = gen.find(START)
    j = gen.find(END, i)
    if i < 0 or j < 0:
        print("SKIPPED: the STRATA_MEM_ADMIT block is not in src/program/generate.cpp (its markers moved)")
        return 77
    block = gen[i:j]
    if "read_facts" not in block or "plan.admit" not in block:
        print("SKIPPED: the sliced text is not the ledger")
        return 77
    print(f"sliced {len(block.splitlines())} lines of the ledger out of src/program/generate.cpp")

    # the surrounding names the block reads
    env = r"""
    int adm_dev_unused = 0; (void) adm_dev_unused;
    strata::core::ModelGeometry g{};
    g.n_layers = 40; g.qsa_interval = 4;   // n_qsa_layers() is derived: 10 attention layers of 40
    struct Opts { int64_t max_context = 262144; int spec = 2; int batch = 2; } o{};
    const int64_t K = 8;
    struct Stage { int dev; int64_t lb, le; };
    std::vector<Stage*> stages{};
    bool multi_gpu = false;
    std::vector<int64_t> split_at{};
    std::vector<int> bslot_ss(1);            // one stage: the solo path's stage-sessions
    int fit = o.batch;                       // the slots as asked (strict admission may not cut this)
    const bool adm_off = false; (void) adm_off;
    auto experts_and_cache = [&]() -> uint64_t { return CASE_LATER; };   // generate.cpp's own lambda, at the figure the case hands it
"""

    cases = [
        (1, "STRATA_MEM_ADMIT unset", dict(CASE_SESSION=4300 * 1024 * 1024, CASE_HOST=2600 * 1024 * 1024,
                                           CASE_DRAFT=300 * 1024 * 1024, CASE_LATER=8 * 1024 * 1024 * 1024,
                                           ADMISSION="strata::core::admission::Mode::Off"),
         dict(exit=0, must=["AFTER-BLOCK"], must_not=["charged", "refusing"])),
        (2, "advisory, over budget", dict(CASE_SESSION=4300 * 1024 * 1024, CASE_HOST=2600 * 1024 * 1024,
                                          CASE_DRAFT=300 * 1024 * 1024, CASE_LATER=8 * 1024 * 1024 * 1024,
                                          ADMISSION="strata::core::admission::Mode::Advisory"),
         dict(exit=0, must=["memory admission (advisory, one shared pool)", "advisory: the start goes ahead anyway",
                            "short by", "AFTER-BLOCK"], must_not=["refusing to start"])),
        (3, "strict, over budget", dict(CASE_SESSION=4300 * 1024 * 1024, CASE_HOST=2600 * 1024 * 1024,
                                        CASE_DRAFT=300 * 1024 * 1024, CASE_LATER=8 * 1024 * 1024 * 1024,
                                        ADMISSION="strata::core::admission::Mode::Strict"),
         dict(exit=1, must=["memory admission (strict, one shared pool)", "batch slots: session arenas",
                            "elastic K/V: growth to --max_context", "experts' arena + conversation cache",
                            "short by", "refusing to start"], must_not=["AFTER-BLOCK"])),
        (4, "strict, it fits", dict(CASE_SESSION=4300 * 1024 * 1024, CASE_HOST=2600 * 1024 * 1024,
                                    CASE_DRAFT=300 * 1024 * 1024, CASE_LATER=8 * 1024 * 1024 * 1024,
                                    ADMISSION="strata::core::admission::Mode::Strict"),
         dict(exit=0, must=["memory admission (strict, one shared pool)", "charged", "AFTER-BLOCK"],
              must_not=["refusing to start", "short by"])),
        (5, "strict, a figure unreadable", dict(CASE_SESSION=4300 * 1024 * 1024, CASE_HOST=2600 * 1024 * 1024,
                                                CASE_DRAFT=300 * 1024 * 1024, CASE_LATER=8 * 1024 * 1024 * 1024,
                                                ADMISSION="strata::core::admission::Mode::Strict"),
         dict(exit=1, must=["cannot price", "cudaMemGetInfo did not answer", "refusing to start"],
              must_not=["AFTER-BLOCK"])),
    ]

    problems = 0
    with tempfile.TemporaryDirectory() as td:
        inc = os.path.join(ENGINE, "include")
        for num, name, defs, expect in cases:
            src = PREAMBLE + "\n//ENV\n" + env
            for k, v in defs.items():
                src = src.replace(k, str(v))
            env_src = src.split("\n//ENV\n")[1]
            src = src.split("\n//ENV\n")[0]
            head = f"#define ADM_CASE {num}\n" + src
            body = MAIN_TAIL
            full = head + "\nint main() {\n" + env_src + "    const strata::core::admission::Mode adm = " + \
                   defs["ADMISSION"] + ";\n" + block + body
            path = os.path.join(td, f"adm_case_{num}.cpp")
            with open(path, "w", encoding="utf-8") as f:
                f.write(full)
            exe = os.path.join(td, f"adm_case_{num}")
            # experts_and_cache is defined above the block in generate.cpp; the slice needs it too
            compile_cmd = [cxx, "-std=c++17", "-Wall", "-Wextra", "-Wpedantic", "-I" + inc, "-o", exe, path]
            r = subprocess.run(compile_cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print(f"FAIL [{name}] case {num}: the sliced block does not compile:\n{r.stderr[:3000]}")
                problems += 1
                continue
            run = subprocess.run([exe], capture_output=True, text=True)
            out = run.stdout + run.stderr
            ok = run.returncode == expect["exit"]
            for m in expect["must"]:
                if m not in out:
                    ok = False
                    print(f"FAIL [{name}] case {num}: {m!r} is missing from its output")
            for m in expect["must_not"]:
                if m in out:
                    ok = False
                    print(f"FAIL [{name}] case {num}: {m!r} appeared when it must not")
            if not ok:
                problems += 1
                print(f"---- case {num} ({name}) output ----\n{out[:2500]}")
            else:
                first = next((ln for ln in out.splitlines() if "memory admission" in ln), "(no ledger printed)")
                print(f"ok  case {num}: {name}: exit {run.returncode}, {first}")

    if problems:
        print(f"\ncheck_mem_admission_block_compile: {problems} problem(s)")
        return 1
    print("check_mem_admission_block_compile: the block in generate.cpp compiles, prices, prints and refuses as stated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
