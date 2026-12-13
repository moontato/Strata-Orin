#!/usr/bin/env python3
"""Compile and run the STRATA_UMA_CAP_FREE block exactly as src/program/generate.cpp holds it.

generate.cpp is a CUDA translation unit; on a machine with no CUDA toolkit the only honest way to exercise the
block is to take its text out of the file and compile it against the runtime's own declarations as the block
sees them.  The text is not retyped here: it is sliced out of generate.cpp between its own comment markers, so
what is compiled is what the build would compile.  The stubs answer only what the block asks of the runtime
(cudaGetDevice, cudaDeviceGetAttribute(cudaDevAttrIntegrated), cudaGetLastError) and of the host-memory read;
the arithmetic is the real include/strata/core/uma_cache.hpp.

Five cases: the variable unset, =1 with an integrated device and the RAM already gone, =1 with a partial cap,
=1 on a discrete card, and =1 when the host read fails.  Nothing is allocated, no service is touched, nothing is
downloaded.  Exit 0 when the block behaves; 77 when the compiler or the markers are not there.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent / "engine"   # tools/ -> the repo root -> engine/
GEN = ENGINE / "src" / "program" / "generate.cpp"
HDR = ENGINE / "include" / "strata" / "core" / "uma_cache.hpp"
MARK_START = "{   // STRATA_UMA_CAP_FREE=1 (opt-in):"
MARK_END = "\n        }\n#endif"
# The cap block records what it took in the shared-floor state declared just before the auto sizing, so that
# declaration block is sliced too: what is compiled is the block plus the state it writes.
DECL_START = "uint64_t shared_floor_taken = 0;"
DECL_END = "return strata::core::shared_floor_reserve_mib((int64_t) o.vram_reserve_mib, shared_floor_taken);"


def skip(why):
    print(f"SKIPPED: {why}")
    return 77


def main():
    cc = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if not cc:
        return skip("no C++ compiler (set CXX)")
    if not GEN.is_file() or not HDR.is_file():
        return skip("engine/src/program/generate.cpp or include/strata/core/uma_cache.hpp is not in this tree")
    src = GEN.read_text(encoding="utf-8")
    i = src.find(MARK_START)
    if i < 0:
        return skip("the cap block's marker is not in generate.cpp (the block moved or was renamed)")
    j = src.find(MARK_END, i)
    if j < 0:
        return skip("the cap block's end marker is not in generate.cpp")
    block = src[i:j + len("\n        }")]           # the block's own text, braces included
    if "cap_on" not in block or "uma_cap_free_bytes" not in block:
        return skip("the sliced text is not the cap block")
    di = src.find(DECL_START)
    if di < 0:
        return skip("the shared-floor state the cap writes is not where this guard looks for it")
    dj = src.find("\n    };", src.find(DECL_END, di))
    if dj < 0:
        return skip("the shared-floor helpers do not close where this guard expects")
    decl = src[di:dj + len("\n    };")]
    if "cache_free_bytes" not in decl or "reserve_mib_after_floor" not in decl:
        return skip("the sliced state is not the shared-floor helpers")

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "strata" / "core").mkdir(parents=True)
        shutil.copy2(HDR, td / "strata" / "core" / "uma_cache.hpp")
        runner = f"""
// A stub runtime with the two calls the block makes, and the cases it is asked about.
#include "strata/core/uma_cache.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

enum cudaError_t {{ cudaSuccess = 0, cudaErrorUnknown = 1 }};
enum cudaDeviceAttr {{ cudaDevAttrIntegrated = 18 }};


static int g_integrated = 1;             // the case the harness sets
static uint64_t g_available = 0;
static uint64_t g_device_free = 0;       // what device_free_bytes() answers, for the helpers' re-reads
static bool g_host_read_ok = true;
static int g_errors_cleared = 0;

cudaError_t cudaGetDevice(int* d) {{ *d = 0; return cudaSuccess; }}
cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int) {{ *v = (a == cudaDevAttrIntegrated) ? g_integrated : 0; return cudaSuccess; }}
cudaError_t cudaGetLastError() {{ ++g_errors_cleared; return cudaSuccess; }}
namespace strata {{ namespace platform {{ uint64_t total_physical_memory() {{ return 61ull << 30; }} }} }}
namespace strata {{ namespace core {{ namespace detail {{
struct HostMemory {{ uint64_t available = 0; const char* why = nullptr; }};
bool host_available_memory(HostMemory& m) {{ if (!g_host_read_ok) {{ m.why = "the fixture says no"; return false; }} m.available = g_available; return true; }}
}}
inline size_t device_free_bytes() {{ return (size_t) g_device_free; }}   // src/core/expert_cache.cpp's figure, as the case sets it
}} }}

struct Opts {{ int vram_reserve_mib; }};

// The shared-floor state and the block, sliced verbatim out of src/program/generate.cpp.
static uint64_t run_block(uint64_t free_b) {{
    Opts o {{ 8192 }};                                    // the board's --vram-reserve-mib
    g_device_free = free_b;
{decl}
{block}
    (void) o.vram_reserve_mib; (void) cache_free_bytes; (void) reserve_mib_after_floor;
    return free_b;
}}

static uint64_t run_case(const char* env, int integrated, uint64_t available, bool host_ok, uint64_t reserve_env) {{
    if (env) setenv("STRATA_UMA_CAP_FREE", env, 1); else unsetenv("STRATA_UMA_CAP_FREE");
    if (reserve_env != (uint64_t) -1) {{ char b[32]; std::snprintf(b, sizeof b, "%llu", (unsigned long long) reserve_env); setenv("STRATA_UMA_RESERVE_GIB", b, 1); }}
    else unsetenv("STRATA_UMA_RESERVE_GIB");
    g_integrated = integrated; g_available = available; g_host_read_ok = host_ok; g_errors_cleared = 0;
    const uint64_t GiB = 1ull << 30;
    return run_block(20 * GiB);
}}

int main() {{
    const uint64_t GiB = 1ull << 30;
    int fails = 0;
    auto check = [&](bool ok, const char* what) {{ if (!ok) {{ std::printf("FAIL: %s\\n", what); ++fails; }} }};
    const uint64_t avail_low = GiB * 54 / 10;      // 5.4 GiB: what the Orin report leaves
    uint64_t f;
    f = run_case(nullptr, 1, avail_low, true, (uint64_t) -1);
    check(f == 20 * GiB, "the variable unset changed the free figure (the default path must be untouched)");
    f = run_case("0", 1, avail_low, true, (uint64_t) -1);
    check(f == 20 * GiB, "STRATA_UMA_CAP_FREE=0 changed the free figure");
    f = run_case("1", 1, avail_low, true, (uint64_t) -1);
    check(f == 0, "an integrated device with 5.4 GiB left and the 8 GiB reserve was not capped to 0");
    f = run_case("1", 1, 12 * GiB, true, (uint64_t) -1);
    check(f == 4 * GiB, "12 GiB available with an 8 GiB reserve should size the cache from 4 GiB");
    f = run_case("1", 1, 12 * GiB, true, 0);       // no reserve: the old sizing
    check(f == 20 * GiB, "STRATA_UMA_RESERVE_GIB=0 must leave the GPU's own figure (12 < 20 does not raise here)");
    f = run_case("1", 0, avail_low, true, (uint64_t) -1);
    check(f == 20 * GiB, "a discrete card was capped - the block is for integrated devices");
    f = run_case("1", 1, avail_low, false, (uint64_t) -1);
    check(f == 20 * GiB, "a failed host-memory read changed the free figure");
    if (fails) {{ std::printf("check_uma_cap_block_compile: %d problem(s)\\n", fails); return 1; }}
    std::printf("check_uma_cap_block_compile: the block as generate.cpp holds it leaves the default alone and caps only an integrated device\\n");
    return 0;
}}
"""
        (td / "main.cpp").write_text(runner, encoding="utf-8")
        exe = td / "probe"
        cmd = [cc, "-std=c++17", "-Wall", "-Wextra", f"-I{td}", "-o", str(exe), str(td / "main.cpp")]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print("FAIL: the sliced block does not compile")
            print(r.stderr[-4000:])
            return 1
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        sys.stdout.write(run.stdout)
        sys.stdout.write(run.stderr)
        return run.returncode


if __name__ == "__main__":
    sys.exit(main())
