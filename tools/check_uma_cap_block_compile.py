#!/usr/bin/env python3
"""Compile and run the STRATA_UMA_CAP_FREE block exactly as src/program/generate.cpp holds it.

generate.cpp is a CUDA translation unit; on a machine with no CUDA toolkit the only honest way to exercise the block is
to take its text out of the file and compile it against the runtime's own declarations as the block sees them.  The text
is not retyped here: it is sliced out of generate.cpp between its own comment markers, so what is compiled is what the
build would compile.  The stubs answer only what the block asks of the runtime (the integrated attribute, the host-memory
read, the last-error clearing) and of the admission mode; the arithmetic is the real include/strata/core/uma_cache.hpp.

Eleven cases: the variable unset; =0; =1 with an integrated device and the RAM nearly gone; =1 with a partial cap; =1 with
STRATA_UMA_RESERVE_GIB=0; =1 on a discrete card; =1 when the host read fails (advisory sizes as the last release did,
strict refuses the start it cannot honour); =1 where the cap arms but binds nothing; and =1 when the device answers that
it is not integrated.  Nothing is allocated, no service is touched, nothing is downloaded.

Exit 0 when the block behaves; 1 for a defect; 77 when the compiler or a marker is not there.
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
DECL_START = "uint64_t shared_floor_taken = 0;"
DECL_END = "shared_floor_taken = cb.s.taken_bytes;"      # cache_budget's record of its own observation
STRICT_START = "auto strict_keeps_what_was_asked = [&](const std::string& what_happens) -> bool {"
STRICT_END = "return false;\n    };"

_RUNNER = r"""
// A stub runtime with the calls the block and its helpers make, and the cases the harness asks about.
#include "strata/core/uma_cache.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

enum cudaError_t { cudaSuccess = 0, cudaErrorUnknown = 1 };
enum cudaDeviceAttr { cudaDevAttrIntegrated = 18 };

static int g_integrated = 1;
static uint64_t g_available = 0;
static uint64_t g_device_free = 0;        // what device_free_bytes() answers
static bool g_host_read_ok = true;
static int g_errors_cleared = 0;
static int g_device_reads = 0;

cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int) { *v = (a == cudaDevAttrIntegrated) ? g_integrated : 0; return cudaSuccess; }
cudaError_t cudaGetLastError() { ++g_errors_cleared; return cudaSuccess; }
namespace strata { namespace platform { uint64_t total_physical_memory() { return 61ull << 30; } } }
namespace strata { namespace core { namespace detail {
struct HostMemory { uint64_t available = 0; const char* why = nullptr; };
bool host_available_memory(HostMemory& m) { if (!g_host_read_ok) { m.why = "the fixture says no"; return false; } m.available = g_available; return true; }
}
inline size_t device_free_bytes() { ++g_device_reads; return (size_t) g_device_free; }
namespace admission { enum class Mode { Off, Advisory, Strict }; }
} }

struct Opts { int vram_reserve_mib; };

static uint64_t g_free_after = 0;     // what the first sizing prices against
static int g_rc = 0;                  // the block's own return: 1 is the engine refusing to start
static bool g_armed = false;          // the sizings after this one must re-observe the board
static uint64_t g_taken = 0;          // what the floor withheld, in the block's own reading
static int64_t g_reserve_mib = 0;     // and the reserve that goes with that same reading

static void run_block(uint64_t free_b, int strict, int vram_reserve_mib) {
    Opts o { vram_reserve_mib };
    strata::core::admission::Mode adm = strict ? strata::core::admission::Mode::Strict
                                               : strata::core::admission::Mode::Advisory;
    g_device_free = free_b;
    g_free_after = free_b;
@STRICT@
@DECL@
    auto cap_block = [&]() -> int {
@BLOCK@
        return 0;
    };
    g_rc = cap_block();
    g_armed = shared_cap_armed;
    g_taken = shared_floor_taken;
    const CacheBudget cb0 = cache_budget(g_armed); // the first sizing's pair only re-reads when the cap is armed
    if (!cb0.refused && cb0.owns_free_figure) g_free_after = (uint64_t) cb0.s.free_bytes;
    g_reserve_mib = cb0.s.reserve_mib;
    (void) o.vram_reserve_mib;
}

static void run_case(const char* env, int integrated, uint64_t available, bool host_ok, uint64_t reserve_env,
                     int strict, uint64_t free_in, int vram_reserve_mib = 8192) {
    if (env) setenv("STRATA_UMA_CAP_FREE", env, 1); else unsetenv("STRATA_UMA_CAP_FREE");
    if (reserve_env != (uint64_t) -1) {
        char b[32]; std::snprintf(b, sizeof b, "%llu", (unsigned long long) reserve_env);
        setenv("STRATA_UMA_RESERVE_GIB", b, 1);
    } else unsetenv("STRATA_UMA_RESERVE_GIB");
    g_integrated = integrated; g_available = available; g_host_read_ok = host_ok; g_errors_cleared = 0; g_device_reads = 0;
    run_block(free_in, strict, vram_reserve_mib);
}

int main() {
    const uint64_t GiB = 1ull << 30, MiB = 1ull << 20;
    int fails = 0;
    auto check = [&](bool ok, const char* what) { if (!ok) { std::printf("FAIL: %s\n", what); ++fails; } };
    const uint64_t avail_low = GiB * 54 / 10;      // 5.4 GiB: what the Orin report leaves
    const uint64_t free_in = 20 * GiB;

    run_case(nullptr, 1, avail_low, true, (uint64_t) -1, 0, free_in);
    check(g_free_after == free_in && g_rc == 0 && !g_armed && g_taken == 0 && g_device_reads == 0,
          "the variable unset changed the free figure, armed something, took a floor, or added a device read to the default path");

    run_case("0", 1, avail_low, true, (uint64_t) -1, 0, free_in);
    check(g_free_after == free_in && g_rc == 0 && !g_armed && g_device_reads == 0,
          "STRATA_UMA_CAP_FREE=0 changed the free figure or added a device read to the default path");

    run_case("1", 1, avail_low, true, (uint64_t) -1, 0, free_in);
    check(g_rc == 0 && g_armed && g_free_after == 0 && g_device_reads == 1,
          "an integrated device with 5.4 GiB left and the 8 GiB reserve was not capped to 0 by one paired sizing read");
    check(g_taken == 8 * GiB && g_reserve_mib == 0,
          "with the whole figure capped the sizing still kept a reserve out of nothing");

    run_case("1", 1, 12 * GiB, true, (uint64_t) -1, 0, free_in);
    check(g_free_after == 4 * GiB && g_taken == 8 * GiB && g_reserve_mib == 0,
          "12 GiB available with an 8 GiB reserve should size the cache from 4 GiB and credit only the actual UMA reserve");

    run_case("1", 1, 10 * GiB, true, (uint64_t) -1, 0, free_in, 12288);
    check(g_free_after == 2 * GiB && g_taken == 8 * GiB && g_reserve_mib == 4096 &&
          g_free_after <= (uint64_t) g_reserve_mib * MiB,
          "20 GiB CUDA free, 10 GiB available, 8 GiB UMA and 12 GiB VRAM reserves must leave no cache room");

    run_case("1", 1, 12 * GiB, true, 0, 0, free_in);
    check(g_free_after == 20 * GiB && g_taken == 0 && g_reserve_mib == 8192,
          "STRATA_UMA_RESERVE_GIB=0 must leave the GPU's own figure and the reserve as asked");

    run_case("1", 0, avail_low, true, (uint64_t) -1, 0, free_in);
    check(g_free_after == 20 * GiB && !g_armed && g_rc == 0,
          "a discrete card was capped or armed - the block is for integrated devices");

    run_case("1", 1, avail_low, false, (uint64_t) -1, 0, free_in);
    check(g_free_after == 20 * GiB && !g_armed && g_taken == 0 && g_rc == 0,
          "a failed host-memory read changed the free figure or armed a floor nobody read");

    run_case("1", 1, avail_low, false, (uint64_t) -1, 1, free_in);
    check(g_rc == 1,
          "STRATA_MEM_ADMIT=strict ran a start whose cap it could not read: it must refuse, not size from a figure "
          "nobody confirmed");

    run_case("1", 1, 30 * GiB, true, (uint64_t) -1, 0, free_in);
    check(g_free_after == 20 * GiB && g_armed && g_taken == 0 && g_reserve_mib == 8192,
          "a cap that armed but bound nothing changed the figures, or kept a discount for a floor it took nothing for");

    if (fails) { std::printf("check_uma_cap_block_compile: %d problem(s)\n", fails); return 1; }
    std::printf("check_uma_cap_block_compile: the block as generate.cpp holds it leaves the default alone, caps only "
                "an integrated device, and refuses a strict start whose cap cannot be read\n");
    return 0;
}
"""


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
    block = src[i:j + len("\n        }")]
    if "cap_on" not in block or "uma_cap_free_bytes" not in block:
        return skip("the sliced text is not the cap block")
    di = src.find(DECL_START)
    if di < 0:
        print("FAIL: the shared-floor state the cap writes is not in generate.cpp where this guard reads it: the code "
              "this guard exists to check is gone or renamed, and a guard that skips instead of reporting that is a "
              "guard that is not running")
        return 1
    dj = src.find(DECL_END, di)
    if dj < 0:
        print("FAIL: cache_budget does not record what its own observation took, where this guard reads it: the state "
              "the cap writes is elsewhere and this guard would compile something other than what the engine runs")
        return 1
    dk = src.find("\n    };", dj)
    if dk < 0:
        return skip("the shared-floor state does not close where this guard expects")
    decl = src[di:dk + len("\n    };")]
    for need in ("cache_budget", "shared_ram_read", "CacheBudget", "shared_cache_budget_unobserved"):
        if need not in decl:
            print(f"FAIL: the sliced state no longer holds `{need}`: this guard would be compiling something other "
                  f"than what the engine runs")
            return 1
    si = src.find(STRICT_START)
    if si < 0:
        print("FAIL: strict_keeps_what_was_asked is not in generate.cpp where this guard reads it: the block's refusal "
              "path cannot be compiled without it")
        return 1
    sj = src.find(STRICT_END, si)
    if sj < 0:
        return skip("strict_keeps_what_was_asked does not close where this guard expects")
    strict = src[si:sj + len(STRICT_END)]

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "strata" / "core").mkdir(parents=True)
        shutil.copy2(HDR, td / "strata" / "core" / "uma_cache.hpp")
        runner = _RUNNER.replace("@STRICT@", strict).replace("@DECL@", decl).replace("@BLOCK@", block)
        (td / "runner.cpp").write_text(runner, encoding="utf-8")
        r = subprocess.run([cc, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Wpedantic", f"-I{td}",
                            str(td / "runner.cpp"), "-o", str(td / "runner")], capture_output=True, text=True)
        if r.returncode != 0:
            print("FAIL: the sliced text does not compile:\n" + r.stderr[-4000:])
            return 1
        out = subprocess.run([str(td / "runner")], capture_output=True, text=True)
        sys.stdout.write(out.stdout)
        if out.returncode != 0:
            sys.stdout.write(out.stderr[-1500:])
            print(f"(the harness exited {out.returncode})")
            return 1
        if "refusing to start" not in out.stderr:
            print("FAIL: the strict case did not print the engine's refusal line: a start that ends without saying why "
                  "is indistinguishable from a crash")
            return 1
        return 0


if __name__ == "__main__":
    sys.exit(main())
