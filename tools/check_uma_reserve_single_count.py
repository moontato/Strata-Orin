#!/usr/bin/env python3
"""check_uma_reserve_single_count.py - the shared RAM floor is kept once, on the board's own numbers.

An AGX Orin (61 GiB, CUDA 13.2.86, aarch64), the operator's run of 2026-12-13 against `7816738ee`:

    uncapped baseline          14.17 GiB read free, 8,192 MiB reserve, 256 MiB late allowance
                               -> 3,045 resident expert slots, 75.8% GPU routing, 33.0 tok/s, 7.19 GiB MemAvailable left
    STRATA_UMA_CAP_FREE=1      14.81 GiB raw CUDA free, 14.83 GiB MemAvailable, the cap's 8 GiB -> 6.83 GiB
                               then the sizing's own 8,192 MiB deducted from that
                               -> 0 resident experts, 48.3% CPU routing, 25.2 tok/s, 13.21 GiB MemAvailable left

Two keep-free figures naming one pool.  `shared_floor_once` (include/strata/core/uma_cache.hpp) protects the larger
claim and hands the sizing only the part of its reserve the cap did not already keep; `cache_free_bytes()` and
`reserve_mib_after_floor()` in src/program/generate.cpp apply that at every cache sizing, so a re-read of the device
after an allocation cannot price against bytes the cap said the system keeps.  What the engine really allocates after
the cache - the prompt path's buffers, the drafter's bind, the late allocations - stays deducted in full.

The text under test is sliced out of generate.cpp between its own markers (the declarations of the two helpers, the
cap block, and the line that builds the sizing's reserve), compiled against the runtime's own declarations as that
code sees them, and run against the figures above.  The slot counts are derived from the board's own baseline
(3,045 slots from 14.17 GiB - 8,192 MiB - 256 MiB gives that pack's blob size), so a "fixed" run is compared with
what the same board did with no cap at all.  Nothing is allocated, no service is touched, nothing is downloaded.

Exit 0 as documented, 1 for a defect, 77 when the compiler or a marker is missing.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent / "engine"
GEN = ENGINE / "src" / "program" / "generate.cpp"
UMA = ENGINE / "include" / "strata" / "core" / "uma_cache.hpp"
AUTO = ENGINE / "include" / "strata" / "core" / "auto_cache.hpp"

DECL_START = "uint64_t shared_floor_taken = 0;"
DECL_END = "return strata::core::shared_floor_reserve_mib((int64_t) o.vram_reserve_mib, shared_floor_taken);"
CAP_START = "{   // STRATA_UMA_CAP_FREE=1 (opt-in):"
RESERVE_LINE = "const int64_t reserve = ((reserve_mib_after_floor() + prefill_mib) << 20) + mtp_bind + pipe_first;"


def skip(why):
    print(f"SKIPPED: {why}")
    return 77


def slice_between(text, start, end, *, include_end_line=True):
    i = text.find(start)
    if i < 0:
        return None
    j = text.find(end, i)
    if j < 0:
        return None
    j = text.find("\n", j) if include_end_line else j
    return text[i:j]


def main():
    cc = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if not cc:
        return skip("no C++ compiler (set CXX)")
    for f in (GEN, UMA, AUTO):
        if not f.is_file():
            return skip(f"{f} is not in this tree")
    gen = GEN.read_text(encoding="utf-8")
    decl = slice_between(gen, DECL_START, DECL_END)
    if decl is not None:
        tail = gen.find("\n    };", gen.find(DECL_END))       # the lambda's own closing brace
        if tail > 0:
            decl = gen[gen.find(DECL_START):tail + len("\n    };")]
    if decl is None or "cache_free_bytes" not in decl or "reserve_mib_after_floor" not in decl:
        print("FAIL: the shared-floor helpers are not in generate.cpp where this guard reads them: the code this "
              "guard exists to check is gone or renamed, and a guard that skips instead of reporting that is a guard "
              "that is not running")
        return 1
        return skip("the shared-floor helper declarations are not where this guard looks for them")
    cap_at = gen.find(CAP_START)
    if cap_at < 0 or gen.find("\n        }\n#endif", cap_at) < 0:
        print("FAIL: the cap block is not where this guard reads it (its marker or its closing brace moved): the "
              "accounting it does is unchecked")
        return 1
    cap_end = gen.find("\n        }\n#endif", cap_at)
    cap = gen[cap_at:cap_end + len("\n        }")]
    if "shared_floor_once" not in cap or "shared_cap_active = true" not in cap or "shared_floor_taken = sf.taken_bytes" not in cap:
        print("FAIL: the cap block no longer records what it took out of the pool: the sizing cannot know the floor "
              "was already kept")
        return 1
    if gen.count(RESERVE_LINE) != 1:
        print("FAIL: the auto cache sizing no longer builds its reserve from reserve_mib_after_floor(): the reserve is "
              "being taken from --vram-reserve-mib again, in full, next to a cap that kept it")
        return 1

    # ---- the wiring half: which sites read the floor, and where the cap may not appear ----
    problems = []
    n_cache = gen.count("cache_free_bytes()")
    n_res = gen.count("reserve_mib_after_floor()")
    if n_cache < 5:
        problems.append(f"only {n_cache} cache sizings read cache_free_bytes(): a re-read of the device would price "
                        f"against the uncapped figure")
    if n_res < 4:
        problems.append(f"only {n_res} sizings read reserve_mib_after_floor(): a reserve would be kept twice")
    # Every site that keeps room out of a cache sizing reads it through the floor.  The sites are named by their own
    # text, so a sizing going back to the raw reserve is a report and not a count that happens to stay above a limit.
    sites = [("the two per-layer sizings", "const size_t room_keep = (size_t) reserve_mib_after_floor() << 20;", 2),
             ("the profile-ordered sizing", "const size_t keep_free = ((size_t) reserve_mib_after_floor() << 20)", 1),
             ("the prompt path's room figure", "- reserve_mib_after_floor() - (int64_t) (pipe_first >> 20)", 1)]
    for name, text, want in sites:
        got = gen.count(text)
        if got != want:
            problems.append(f"{name} does not read the reserve after the floor {want} time(s); it reads it {got}")
    if "free_room = free_b > ((size_t) o.vram_reserve_mib << 20)" in gen:
        problems.append("a per-layer sizing deducts o.vram_reserve_mib from a re-read free figure directly")
    # a HIP-only block is upstream's and is measured by nothing here: no helper may appear in one
    auto_at_first = gen.find("if (o.expert_cache < 0) {")
    for m in re.finditer(r"#if[^\n]*STRATA_USE_HIP[^\n]*\n", gen):
        if m.start() < auto_at_first:
            continue
        # `#if !defined(STRATA_USE_HIP)` is the CUDA side, which is exactly where this fix lives
        if "defined(STRATA_USE_HIP)" not in gen[m.start():m.end()] or re.search(r"!\s*defined\(STRATA_USE_HIP\)", gen[m.start():m.end()]):
            continue
        end = gen.find("#endif", m.end())
        if end > 0 and ("reserve_mib_after_floor" in gen[m.end():end] or "cache_free_bytes" in gen[m.end():end]):
            problems.append(f"the shared-floor helpers were applied inside a HIP-only block (line "
                            f"{gen[:m.start()].count(chr(10)) + 1}): that path is upstream's and no measurement here covers it")
    auto_at = gen.find("if (o.expert_cache < 0) {")
    if auto_at < 0 or auto_at > cap_at:
        problems.append("the cap is not inside the automatic cache sizing (--expert-cache N reaches it)")
    # the HIP-only block must stay as upstream wrote it: this fix is opt-in on CUDA Linux
    hip = gen.find("#if defined(STRATA_USE_HIP) && defined(__linux__)")
    if hip > 0:
        seg = gen[hip:hip + 4000]
        if "reserve_mib_after_floor" in seg or "cache_free_bytes" in seg:
            problems.append("the shared-floor helpers were applied inside a HIP-only block: that path is upstream's "
                            "and is not measured here")
    cap_span = (cap_at, cap_at + len(cap))            # the cap reading the reserve to work out the overlap is not a sizing
    shrink_at = gen.find("(int64_t) o.vram_reserve_mib << 20) + pipe_first + post_cache_extra_b")
    for m in re.finditer(r"o\.vram_reserve_mib << 20", gen):
        line = gen[:m.start()].count(chr(10)) + 1
        if cap_span[0] <= m.start() <= cap_span[1]:
            continue
        if 0 <= shrink_at and abs(m.start() - shrink_at) < 60:
            continue      # the post-cache shrink loop below, kept on purpose and named below
        problems.append(f"line {line} keeps `o.vram_reserve_mib << 20` out of a cache sizing next to a cap that already "
                        f"kept that much of the same pool: {gen[max(0, m.start() - 70):m.start()].strip()[-70:]}")
    # The named boundary: the post-cache shrink loop compares what the device ACTUALLY has left, after the cache was
    # allocated, with the reserve the operator asked to be left.  That is the floor measured once on the real figure,
    # not a second budget, and it is not covered by this fix or by any measurement here - so it stays as upstream wrote it.
    if "free_b = strata::core::device_free_bytes(); (void) total_b;\n            // #6128" not in gen:
        problems.append("the post-cache shrink loop's measurement of what the device has left changed: it is upstream's, "
                        "measured against nothing here, and a change to it needs its own measurement")
    hdr = UMA.read_text(encoding="utf-8")
    if "max(taken, asked)" not in hdr:
        problems.append("the header no longer states the rule as the larger claim")

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "strata" / "core").mkdir(parents=True)
        shutil.copy2(UMA, td / "strata" / "core" / "uma_cache.hpp")
        shutil.copy2(AUTO, td / "strata" / "core" / "auto_cache.hpp")

        runner = f"""
// A stub runtime with exactly what the sliced text asks of it; the arithmetic is the engine's own headers.
#include "strata/core/uma_cache.hpp"
#include "strata/core/auto_cache.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <string>

enum cudaError_t {{ cudaSuccess = 0, cudaErrorUnknown = 1 }};
enum cudaDeviceAttr {{ cudaDevAttrIntegrated = 18 }};

static int g_integrated = 1;
static uint64_t g_available = 0;
static bool g_host_read_ok = true;
static uint64_t g_device_free = 0;          // what device_free_bytes() reports, per read
static int g_errors_cleared = 0;

cudaError_t cudaGetDevice(int* d) {{ *d = 0; return cudaSuccess; }}
cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int) {{ *v = (a == cudaDevAttrIntegrated) ? g_integrated : 0; return cudaSuccess; }}
cudaError_t cudaGetLastError() {{ ++g_errors_cleared; return cudaSuccess; }}
namespace strata {{ namespace platform {{ uint64_t total_physical_memory() {{ return 61ull << 30; }} }} }}
namespace strata {{ namespace core {{ namespace detail {{
struct HostMemory {{ uint64_t available = 0; const char* why = nullptr; }};
bool host_available_memory(HostMemory& m) {{ if (!g_host_read_ok) {{ m.why = "the fixture says no"; return false; }} m.available = g_available; return true; }}
}}
// the real device_free_bytes() of src/core/expert_cache.cpp, replaced by the figure the case sets
inline size_t device_free_bytes() {{ return (size_t) g_device_free; }}
}} }}

struct Opts {{ int vram_reserve_mib; }};

struct Result {{
    uint64_t free_b;          // what the cache is sized from, after the cap
    int64_t reserve_b;        // what the sizing keeps out of it, after the floor
    uint64_t taken;           // what the cap took out of the pool
    int64_t slots_fixed;      // the cache as generate.cpp sizes it now
    int64_t slots_doubled;    // the same sizing with the reserve deducted in full: the defect the board saw
    int64_t reread_capped;    // a re-read after an allocation, through cache_free_bytes()
}};

// One case, with the sliced text of generate.cpp in the order the engine runs it.
static Result run_case(const char* cap_env, uint64_t reserve_env_gib, int integrated, uint64_t raw_free,
                       uint64_t available, bool host_ok, int vram_reserve_mib, int64_t blob, uint64_t reread_raw) {{
    if (cap_env) setenv("STRATA_UMA_CAP_FREE", cap_env, 1); else unsetenv("STRATA_UMA_CAP_FREE");
    if (reserve_env_gib != (uint64_t) -1) {{
        char b[32]; std::snprintf(b, sizeof b, "%llu", (unsigned long long) reserve_env_gib);
        setenv("STRATA_UMA_RESERVE_GIB", b, 1);
    }} else unsetenv("STRATA_UMA_RESERVE_GIB");
    g_integrated = integrated; g_available = available; g_host_read_ok = host_ok; g_errors_cleared = 0;
    g_device_free = raw_free;

    Opts o {{ vram_reserve_mib }};
    const int64_t prefill_mib = 0, mtp_bind = 0, pipe_first = 0;   // the board's start priced none of them here
    size_t free_b = (size_t) strata::core::device_free_bytes();

{decl}

{cap}

    const int64_t re_read = (int64_t) (reread_raw ? (uint64_t) cache_free_bytes() : 0);   // a re-read after an allocation
    g_device_free = raw_free;   // restore for the assertions below

{RESERVE_LINE}

    Result r;
    r.free_b = free_b; r.reserve_b = reserve; r.taken = shared_floor_taken; r.reread_capped = re_read;
    r.slots_fixed = strata::core::auto_cache_slots((int64_t) free_b, reserve, blob, 1, strata::core::kLateAllocMib).slots;
    const int64_t doubled = (((int64_t) o.vram_reserve_mib + prefill_mib) << 20) + mtp_bind + pipe_first;
    r.slots_doubled = strata::core::auto_cache_slots((int64_t) free_b, doubled, blob, 1, strata::core::kLateAllocMib).slots;
    return r;
}}

int main() {{
    const uint64_t MiB = 1ull << 20, GiB = 1ull << 30;
    int fails = 0;
    auto check = [&](bool ok, const char* what) {{ if (!ok) {{ std::printf("FAIL: %s\\n", what); ++fails; }} }};

    // The board's own figures, in MiB: 14.81 GiB reported free, 14.83 GiB MemAvailable, the default reserve on 61 GiB.
    const uint64_t raw = 15165 * MiB, avail = 15186 * MiB;
    // The baseline's blob: 3,045 slots from 14.17 GiB less 8,192 MiB reserve less 256 MiB late allowance.
    const int64_t baseline_budget = (int64_t) ((14510ull - 8192ull - 256ull) * MiB);
    const int64_t blob = (int64_t) (baseline_budget / 3045ull);
    const int64_t baseline_slots = (int64_t) ((14510ll * (int64_t) MiB - (8192ll << 20) - (256ll << 20)) / blob);

    // 1. the board's case: the cap binds, and the reserve is not kept a second time.
    Result a = run_case("1", (uint64_t) -1, 1, raw, avail, true, 8192, blob, 0);
    check(a.taken == raw - (avail - 8192 * MiB), "the cap took something other than MemAvailable - 8 GiB off the pool");
    check(a.free_b == avail - 8192 * MiB, "the cache was not sized from MemAvailable minus the reserve (6.83 GiB)");
    check(a.reserve_b == (int64_t) (8192ll * (int64_t) MiB - (int64_t) a.taken),
          "the sizing did not keep exactly the part of its reserve the cap had not already kept");
    check(a.slots_fixed > 0, "the cache opened with no resident expert: the reserve is still being counted twice");
    check(a.slots_fixed >= baseline_slots,
          "with the cap the cache holds fewer slots than the same board held uncapped - the floor is being charged twice");
    check(a.slots_doubled == 0, "this harness no longer reproduces the board's zero-resident-expert case (14.81/14.83/8192)");

    // 2. a re-read of the device after an allocation is capped the same way.
    Result b = run_case("1", (uint64_t) -1, 1, raw, avail, true, 8192, blob, raw + 3 * GiB);
    check(b.reread_capped == (int64_t) (avail - 8192 * MiB),
          "a re-read of the device priced against the uncapped figure (the cap must be re-applied to it)");

    // 3. unequal, the engine's reserve larger: the floor is the larger claim, the rest of the reserve is kept.
    Result c = run_case("1", 2, 1, raw, avail, true, 8192, blob, 0);
    check(c.taken == raw - (avail - 2048 * MiB), "with STRATA_UMA_RESERVE_GIB=2 the cap took the wrong figure");
    check(c.reserve_b == (int64_t) (8192ll * (int64_t) MiB - (int64_t) c.taken),
          "the reserve larger than the floor was not reduced to its own remaining part");
    check(c.taken + (uint64_t) c.reserve_b == 8192 * MiB,
          "the two keep-free figures are not one floor: taken + remaining is not max(taken, asked)");

    // 4. unequal the other way: the OS floor larger, the reserve entirely inside it.
    Result d = run_case("1", 10, 1, raw, avail, true, 3000, blob, 0);
    check(d.taken == raw - (avail - 10240 * MiB), "with STRATA_UMA_RESERVE_GIB=10 the cap took the wrong figure");
    check(d.free_b == avail - 10240 * MiB, "with a 10 GiB floor the cache was not sized from 4.83 GiB");
    check(d.reserve_b == 0, "a reserve entirely inside the floor was deducted a second time");
    check(d.taken + (uint64_t) d.reserve_b == d.taken, "taken + remaining is not the larger claim");

    // 5. nothing recorded, every default kept: the variable unset, =0, a discrete card, a failed RAM read,
    //    and a board where the cap does not bind (the GPU's own figure is the smaller one).
    Result off = run_case(nullptr, (uint64_t) -1, 1, raw, avail, true, 8192, blob, 0);
    check(off.free_b == raw && off.reserve_b == (int64_t) (8192ll << 20) && off.taken == 0,
          "STRATA_UMA_CAP_FREE unset changed the free figure or the reserve (the default path must be untouched)");
    Result zero = run_case("0", (uint64_t) -1, 1, raw, avail, true, 8192, blob, 0);
    check(zero.free_b == raw && zero.reserve_b == (int64_t) (8192ll << 20), "STRATA_UMA_CAP_FREE=0 changed the sizing");
    Result disc = run_case("1", (uint64_t) -1, 0, raw, avail, true, 8192, blob, 0);
    check(disc.free_b == raw && disc.reserve_b == (int64_t) (8192ll << 20), "a discrete card was capped and its reserve reduced");
    Result noTel = run_case("1", (uint64_t) -1, 1, raw, avail, false, 8192, blob, 0);
    check(noTel.free_b == raw && noTel.reserve_b == (int64_t) (8192ll << 20),
          "with no telemetry readable the sizing changed anyway (an unread figure must not invent a floor)");
    Result nobind = run_case("1", (uint64_t) -1, 1, raw, 30 * GiB, true, 8192, blob, 0);
    check(nobind.free_b == raw && nobind.reserve_b == (int64_t) (8192ll << 20),
          "the cap bound where the GPU's own figure was already the smaller one");

    // 6. the header's rule on its own: the larger claim, never the sum, never negative, rounded down.
    {{
        using strata::core::shared_floor_once;
        const uint64_t Gi = GiB;
        auto s1 = shared_floor_once(8 * Gi, 8 * Gi);
        check(s1.overlap_bytes == 8 * Gi && s1.remaining_bytes == 0 && s1.floor_bytes == 8 * Gi,
              "equal reserves: the floor is not kept once");
        auto s2 = shared_floor_once(2 * Gi, 8 * Gi);
        check(s2.overlap_bytes == 2 * Gi && s2.remaining_bytes == 6 * Gi && s2.floor_bytes == 8 * Gi,
              "reserve larger than the floor: the sum was taken, or the floor was not the larger claim");
        auto s3 = shared_floor_once(10 * Gi, 3 * Gi);
        check(s3.overlap_bytes == 3 * Gi && s3.remaining_bytes == 0 && s3.floor_bytes == 10 * Gi,
              "floor larger than the reserve: the reserve was kept again");
        auto s4 = shared_floor_once(0, 8 * Gi);
        check(s4.overlap_bytes == 0 && s4.remaining_bytes == 8 * Gi, "with nothing protected the reserve must stand as asked");
        auto s5 = shared_floor_once(8 * Gi, 0);
        check(s5.overlap_bytes == 0 && s5.remaining_bytes == 0 && s5.floor_bytes == 8 * Gi, "no reserve asked: nothing to keep");
        check(strata::core::shared_floor_reserve_mib(8192, 8192 * MiB) == 0, "MiB form: equal figures left a reserve");
        check(strata::core::shared_floor_reserve_mib(8192, 0) == 8192, "MiB form: nothing protected reduced the reserve");
        check(strata::core::shared_floor_reserve_mib(8192, 8192 * MiB - 1024) == 0,
              "MiB form: a partial MiB of overlap rounded the floor up, charging the pool a second time");
        check(strata::core::shared_floor_reserve_mib(-1, 0) == 0, "a negative reserve became a negative budget");
    }}

    if (fails) {{ std::printf("check_uma_reserve_single_count: %d problem(s)\\n", fails); return 1; }}
    std::printf("check_uma_reserve_single_count: on the board's own figures the shared floor is kept once (6.83 GiB sized, "
                "%lld slots against %lld uncapped) and the late/prefill/drafter allowances are still priced; "
                "with the cap off every figure is what it was\\n", (long long) a.slots_fixed, (long long) baseline_slots);
    return 0;
}}
"""
        (td / "main.cpp").write_text(runner, encoding="utf-8")
        exe = td / "probe"
        r = subprocess.run([cc, "-std=c++17", "-Wall", "-Wextra", f"-I{td}", "-o", str(exe), str(td / "main.cpp")],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print("FAIL: the sliced reservation code does not compile")
            print(r.stderr[-6000:])
            return 1
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        sys.stdout.write(run.stdout)
        sys.stdout.write(run.stderr)
        if run.returncode != 0:
            return run.returncode
        if problems:
            for p in problems:
                print("FAIL:", p)
            print(f"check_uma_reserve_single_count: {len(problems)} wiring problem(s)")
            return 1
        print(f"check_uma_reserve_single_count: {n_cache} cache sizings read the capped figure, {n_res} read the "
              f"reserve after the floor")
        return 0


if __name__ == "__main__":
    sys.exit(main())
