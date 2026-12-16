#!/usr/bin/env python3
"""check_uma_reserve_single_count.py - the shared RAM floor is kept once, and both figures come from one reading.

An AGX Orin (61 GiB, CUDA 13.2.86, aarch64), the operator's run of 2026-12-13 against `7816738ee`:

    uncapped baseline          14.17 GiB read free, 8,192 MiB reserve, 256 MiB late allowance
                               -> 3,045 resident expert slots, 75.8% GPU routing, 33.0 tok/s, 7.19 GiB MemAvailable left
    STRATA_UMA_CAP_FREE=1      14.81 GiB raw CUDA free, 14.83 GiB MemAvailable, the cap's 8 GiB -> 6.83 GiB
                               then the sizing's own 8,192 MiB deducted from that
                               -> 0 resident experts, 48.3% CPU routing, 25.2 tok/s, 13.21 GiB MemAvailable left

Two keep-free figures naming one pool.  `shared_floor_once` / `shared_cache_budget` (include/strata/core/uma_cache.hpp)
protect the larger claim and hand the sizing only the part of its reserve the cap did not already keep.  In
src/program/generate.cpp one call - `cache_budget()` - returns BOTH numbers for one observation: what a sizing may price
against, and what it keeps out of it.  Read apart, the pair could describe no instant at all - the free figure falling
back to the raw device reading when a shared-RAM reading failed while the reserve kept the discount an earlier successful
reading had earned - and that is a budget larger than the pool.  `cache_budget()` re-observes at every re-read, so a cap
that stops binding gives the reserve back, a cap that starts binding takes it, and a reading that cannot be made credits
nothing (with STRATA_MEM_ADMIT=strict it refuses instead of pricing what it could not read).  What the engine really
allocates after the cache - the prompt path's buffers, the drafter's bind, the late allocations - stays deducted in full.

The text under test is sliced out of generate.cpp between markers the file itself carries (the shared-floor state and
`cache_budget`, the `strict_keeps_what_was_asked` it calls, and the cap block), compiled against the runtime's own
declarations as that code sees them, and run against the figures above plus the transitions the board can produce: a cap
that armed and then cannot be read, a device that changes what it reports, and a host figure that moves up and down
between sizings.  The slot counts come from the board's own baseline (3,045 slots from 14.17 GiB - 8,192 MiB - 256 MiB
gives that pack's blob size), so a capped run is judged against what the same board did with no cap at all.  Nothing is
allocated, no service is touched, nothing is downloaded.

Exit 0 as documented, 1 for a defect, 77 when the compiler or a file is missing.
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

STRICT_START = "auto strict_keeps_what_was_asked = [&](const std::string& what_happens) -> bool {"
STRICT_END = "return false;\n    };"
DECL_START = "uint64_t shared_floor_taken = 0;"
DECL_END = "shared_floor_taken = cb.s.taken_bytes;"
CAP_START = "{   // STRATA_UMA_CAP_FREE=1 (opt-in):"
CAP_END = "\n        }\n#endif"

# The sites, named by their own text: a sizing that goes back to a reserve computed somewhere else, or that reads the
# device on its own, changes one of these and is reported rather than absorbed into a count.
SITES = [
    ("the first auto sizing builds its reserve from its own observation",
     "const int64_t reserve = ((cb0.s.reserve_mib + prefill_mib) << 20) + mtp_bind + pipe_first;", 1),
    ("the first sizing uses the paired free figure even when the cap's own re-read fails",
     "if (cb0.owns_free_figure) free_b = (size_t) cb0.s.free_bytes;", 1),
    ("the head-to-host re-plan builds a reserve from its own reading",
     "const int64_t reserve_now = ((cb.s.reserve_mib + prefill_mib) << 20) + mtp_bind + pipe_first;", 1),
    ("the two per-layer sizings keep room out with the pair they just read",
     "const size_t room_keep = (size_t) cb.s.reserve_mib << 20;", 2),
    ("the profile-ordered sizing keeps room out with the pair it just read",
     "const size_t keep_free = ((size_t) cb.s.reserve_mib << 20)", 1),
    ("the every-expert-resident check reads the reserve of its own reading",
     "- cb.s.reserve_mib - (int64_t) (pipe_first >> 20)", 1),
    ("both reserve-lowering adaptations keep the NEW reserve less the floor already held",
     "strata::core::shared_floor_reserve_mib((int64_t) r, shared_floor_taken)", 2),
    ("the head-to-host sizing prices against the reserve it just read, not the one computed above it",
     "auto_cache_slots((int64_t) free_b, reserve_now, blob, min_slots", 1),
]
GONE = ["cache_free_bytes", "reserve_mib_after_floor", "shared_cap_active", "shared_ram_telemetry"]

# Measurements of what the device has ACTUALLY left, compared with the reserve asked in full: the floor measured once on
# a real figure, not a second budget.  Named here so a budget sizing hiding in one of them is a report.
MEASUREMENTS = [
    ("free_b = strata::core::device_free_bytes(); (void) total_b;\n            // #6128",
     "the post-cache shrink loop"),
    ("const size_t fb = strata::core::device_free_bytes();\n        const int64_t room_mib = fb > cache_b",
     "the prompt-path-without-a-loan check"),
]

_RUNNER = r"""
// A stub runtime that answers only what the sliced text asks of it; the arithmetic is the engine's own headers.
#include "strata/core/uma_cache.hpp"
#include "strata/core/auto_cache.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <string>

enum cudaError_t { cudaSuccess = 0, cudaErrorUnknown = 1 };
enum cudaDeviceAttr { cudaDevAttrIntegrated = 18 };

static int g_integrated = 1;
static uint64_t g_available = 0;
static bool g_host_read_ok = true;
static bool g_device_answer_ok = true;    // the device refuses to answer cudaDevAttrIntegrated at all
static uint64_t g_device_free = 0;        // what device_free_bytes() reports, per read
static int g_errors_cleared = 0;

cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int) {
    if (!g_device_answer_ok) return cudaErrorUnknown;
    *v = (a == cudaDevAttrIntegrated) ? g_integrated : 0; return cudaSuccess;
}
cudaError_t cudaGetLastError() { ++g_errors_cleared; return cudaSuccess; }
namespace strata { namespace platform { uint64_t total_physical_memory() { return 61ull << 30; } } }
namespace strata { namespace core { namespace detail {
struct HostMemory { uint64_t available = 0; const char* why = nullptr; };
bool host_available_memory(HostMemory& m) { if (!g_host_read_ok) { m.why = "the fixture says no"; return false; } m.available = g_available; return true; }
}
// the real device_free_bytes() of src/core/expert_cache.cpp, replaced by the figure the case sets
inline size_t device_free_bytes() { return (size_t) g_device_free; }
namespace admission { enum class Mode { Off, Advisory, Strict }; }
} }

struct Opts { int vram_reserve_mib; };

// A re-read of the board, in the order the engine meets it: after an allocation, after another process moved, after the
// driver answered something different.
struct Step { uint64_t raw; uint64_t avail; int integrated; int device_ok; int host_ok; };
struct Obs {
    uint64_t free_b = 0;      // what this observation lets a sizing price against
    int64_t reserve_mib = 0;  // what that sizing keeps out of it
    uint64_t taken = 0;       // what the floor withheld, in THIS observation
    bool observed = false;    // the shared-RAM reading behind both figures succeeded
    bool owns_free = false;   // an armed cap supplies raw fallback too, not the earlier capped figure
    bool refused = false;     // strict mode refused rather than price an unread figure
};
struct Result {
    Obs first;
    Obs reread[4];
    int n_reread = 0;
    int start_rc = 0;         // the cap block's own return: 1 is the engine refusing to start
    uint64_t free_b = 0;
    int64_t reserve_b = 0;    // the reserve the first sizing builds
    int64_t slots_fixed = 0, slots_doubled = 0;
};

static Result run_case(const char* cap_env, uint64_t reserve_env_gib, int strict, int integrated, uint64_t raw,
                       uint64_t avail, bool host_ok, bool device_ok, int vram_reserve_mib, int64_t blob,
                       const Step* steps, int n_steps, bool fail_first_sizing = false) {
    if (cap_env) setenv("STRATA_UMA_CAP_FREE", cap_env, 1); else unsetenv("STRATA_UMA_CAP_FREE");
    if (reserve_env_gib != (uint64_t) -1) {
        char b[32]; std::snprintf(b, sizeof b, "%llu", (unsigned long long) reserve_env_gib);
        setenv("STRATA_UMA_RESERVE_GIB", b, 1);
    } else unsetenv("STRATA_UMA_RESERVE_GIB");
    g_integrated = integrated; g_available = avail; g_host_read_ok = host_ok; g_device_answer_ok = device_ok;
    g_device_free = raw; g_errors_cleared = 0;

    Result out;
    strata::core::admission::Mode adm = strict ? strata::core::admission::Mode::Strict
                                               : strata::core::admission::Mode::Advisory;
    Opts o { vram_reserve_mib };
    const int64_t prefill_mib = 0, mtp_bind = 0, pipe_first = 0;   // the board's start priced none of them here
    size_t free_b = (size_t) strata::core::device_free_bytes();

@STRICT@

@DECL@

    auto cap_block = [&]() -> int {
@CAP@
        return 0;
    };
    out.start_rc = cap_block();

    // The cap block's observation and the first cache sizing are separate reads.  Let the first sizing fail after the
    // cap succeeded to check that it uses the raw fallback, not the earlier cap's stale `free_b`.
    if (fail_first_sizing) g_host_read_ok = false;
    { const CacheBudget cb0 = cache_budget(shared_cap_armed);
      if (cb0.owns_free_figure) free_b = (size_t) cb0.s.free_bytes;
      out.first = Obs { (uint64_t) free_b, cb0.s.reserve_mib, shared_floor_taken, cb0.observed,
                        cb0.owns_free_figure, cb0.refused }; }
    for (int i = 0; i < n_steps; ++i) {
        g_device_free = steps[i].raw; g_available = steps[i].avail; g_integrated = steps[i].integrated;
        g_device_answer_ok = steps[i].device_ok != 0; g_host_read_ok = steps[i].host_ok != 0;
        const CacheBudget cb = cache_budget();
        out.reread[out.n_reread++] = Obs { (uint64_t) cb.s.free_bytes, cb.s.reserve_mib, shared_floor_taken,
                                           cb.observed, cb.owns_free_figure, cb.refused };
    }

    g_device_free = raw; g_available = avail; g_integrated = integrated; g_host_read_ok = host_ok;
    const CacheBudget cbA = cache_budget();     // the first sizing's own observation, as site A takes it
    out.free_b = (uint64_t) cbA.s.free_bytes;
    out.reserve_b = cbA.s.reserve_mib;
    const int64_t reserve = ((cbA.s.reserve_mib + prefill_mib) << 20) + mtp_bind + pipe_first;
    out.slots_fixed = strata::core::auto_cache_slots((int64_t) cbA.s.free_bytes, reserve, blob, 1,
                                                     strata::core::kLateAllocMib).slots;
    const int64_t doubled = (((int64_t) o.vram_reserve_mib + prefill_mib) << 20) + mtp_bind + pipe_first;
    out.slots_doubled = strata::core::auto_cache_slots((int64_t) cbA.s.free_bytes, doubled, blob, 1,
                                                       strata::core::kLateAllocMib).slots;
    (void) free_b;
    return out;
}

int main() {
    const uint64_t MiB = 1ull << 20, GiB = 1ull << 30;
    int fails = 0;
    auto check = [&](bool ok, const char* what) { if (!ok) { std::printf("FAIL: %s\n", what); ++fails; } };

    // The board's own figures: 14.81 GiB reported free, 14.83 GiB MemAvailable, the default reserve on 61 GiB.
    const uint64_t raw = 15165 * MiB, avail = 15186 * MiB;
    // The baseline's blob: 3,045 slots from 14.17 GiB less 8,192 MiB reserve less 256 MiB late allowance.
    const int64_t baseline_budget = (int64_t) ((14510ull - 8192ull - 256ull) * MiB);
    const int64_t blob = (int64_t) (baseline_budget / 3045ull);
    const int64_t baseline_slots = (int64_t) ((14510ll * (int64_t) MiB - (8192ll << 20) - (256ll << 20)) / blob);

    // 1. the board's case: the cap binds, and the reserve is not kept a second time.
    Result a = run_case("1", (uint64_t) -1, 0, 1, raw, avail, true, true, 8192, blob, nullptr, 0);
    check(a.start_rc == 0, "the cap block refused a start it had no reason to refuse");
    check(a.first.taken == 8192 * MiB, "the confirmed UMA reserve was not recorded as the floor already applied");
    check(a.first.free_b == avail - 8192 * MiB, "the cache was not sized from MemAvailable minus the reserve (6.83 GiB)");
    check(a.first.reserve_mib == 0,
          "the sizing did not keep exactly the part of its 8,192 MiB the UMA floor had not already kept");
    check(a.slots_fixed > 0, "the cache opened with no resident expert: the reserve is still being counted twice");
    check(a.slots_fixed >= baseline_slots,
          "with the cap the cache holds fewer slots than the same board held uncapped - the floor is being charged twice");
    check(a.slots_doubled == 0, "this harness no longer reproduces the board's zero-resident-expert case (14.81/14.83/8192)");
    check(a.slots_fixed > a.slots_doubled, "the fix changed nothing this harness can see: the two sizings agree");

    // 1a. The CUDA aperture may overstate the RAM actually available. Only the 8 GiB UMA reserve is already
    //      protected; the 10 GiB CUDA/host gap is not reserve credit for a 12 GiB VRAM reserve.
    Result unequal = run_case("1", (uint64_t) -1, 0, 1, 20 * GiB, 10 * GiB, true, true, 12288, blob, nullptr, 0);
    check(unequal.first.free_b == 2 * GiB && unequal.first.taken == 8 * GiB && unequal.first.reserve_mib == 4096,
          "an unequal CUDA-free / host-available pair credited the aperture gap as an already-protected reserve");
    check(unequal.slots_fixed == 0,
          "20 GiB CUDA free, 10 GiB MemAvailable, 8 GiB UMA and 12 GiB VRAM reserves must leave no cache allocation");

    // 2. a cap that armed, then cannot be read: the pair is the raw figure with the reserve in FULL, and the credit an
    //    earlier reading earned is gone.  Advisory continues; strict refuses.  Both name the same pair.
    {
        const Step s[] = { { raw, avail, 1, 1, 0 } };      // this sizing cannot read the host figure
        Result r = run_case("1", (uint64_t) -1, 0, 1, raw, avail, true, true, 8192, blob, s, 1);
        check(r.first.taken == 8192 * MiB, "the case meant to unbind later did not start with the cap binding");
        check(r.n_reread == 1 && r.reread[0].free_b == raw,
              "a sizing with no readable host figure priced something other than the device's raw figure");
        check(r.reread[0].reserve_mib == 8192,
              "an unread observation still credited the floor an earlier reading took: a raw figure with a discounted "
              "reserve is a budget nobody observed");
        check(r.reread[0].taken == 0, "the floor taken by a reading this one cannot confirm is still recorded");
        check(!r.reread[0].refused && r.start_rc == 0, "advisory mode refused a start it is allowed to continue");
        Result rs = run_case("1", (uint64_t) -1, 1, 1, raw, avail, true, true, 8192, blob, s, 1);
        check(rs.reread[0].refused,
              "strict mode did not refuse a required reading it cannot make (it refuses; it does not price the raw figure)");
        check(rs.reread[0].reserve_mib == 8192 && rs.reread[0].free_b == raw,
              "the pair strict mode reports must be the uncredited one, not a half-discounted one");
    }
    // 2a. the cap succeeds, but the FIRST cache sizing's own re-read fails.  It must throw away the cap block's
    //     earlier capped `free_b`, price the raw device figure, and keep the reserve in full.  This is the stale-pair
    //     defect the original guard did not model: sizing from the cap figure plus a full reserve is an overcharge;
    //     sizing from raw bytes plus the discounted reserve would be an unobserved budget.
    {
        Result r = run_case("1", (uint64_t) -1, 0, 1, raw, avail, true, true, 8192, blob,
                            nullptr, 0, true);
        check(r.start_rc == 0 && r.first.owns_free && !r.first.observed && !r.first.refused,
              "the cap block succeeded, the first sizing read failed, and advisory mode did not keep the cap armed "
              "with an explicit raw fallback");
        check(r.first.free_b == raw && r.first.reserve_mib == 8192 && r.first.taken == 0,
              "the first sizing used the cap block's stale capped figure or its stale reserve discount after its own "
              "reading failed; it must use raw device free plus the full reserve");
        Result rs = run_case("1", (uint64_t) -1, 1, 1, raw, avail, true, true, 8192, blob,
                             nullptr, 0, true);
        check(rs.first.refused,
              "strict mode let the first cache sizing proceed after the cap block's successful observation became "
              "unavailable on its own re-read");
    }
    // 2b. the device itself stops answering (not the host): the same rule, and in strict mode still a refusal.
    {
        const Step s[] = { { raw, avail, 1, 0, 1 } };
        Result r = run_case("1", (uint64_t) -1, 0, 1, raw, avail, true, true, 8192, blob, s, 1);
        check(r.reread[0].free_b == raw && r.reread[0].reserve_mib == 8192 && r.reread[0].taken == 0,
              "a device that will not answer cudaDevAttrIntegrated left a discounted reserve in place");
        Result rs = run_case("1", (uint64_t) -1, 1, 1, raw, avail, true, true, 8192, blob, s, 1);
        check(rs.reread[0].refused, "strict mode priced a device reading it could not make");
    }
    // 2c. the device changes what it reports (integrated -> not integrated): there is no shared floor on such a device,
    //     so nothing is kept out of the raw figure and nothing is credited.  Neither mode refuses: that is an answer,
    //     not a missing reading.
    {
        const Step s[] = { { raw, avail, 0, 1, 1 } };
        Result r = run_case("1", (uint64_t) -1, 0, 1, raw, avail, true, true, 8192, blob, s, 1);
        check(r.reread[0].free_b == raw && r.reread[0].reserve_mib == 8192 && r.reread[0].taken == 0,
              "a device reporting itself not integrated was still capped, or still kept a floor credit");
        check(!r.reread[0].refused, "a device that answers 'not integrated' gave telemetry: strict mode must not refuse it");
        Result rs = run_case("1", (uint64_t) -1, 1, 1, raw, avail, true, true, 8192, blob, s, 1);
        check(!rs.reread[0].refused && !rs.first.refused && rs.start_rc == 0,
              "strict mode refused a reading the device did answer");
    }
    // 3. transitions between binding and nonbinding, in both directions, with the reserve moving with the floor.
    {
        const Step up[] = { { 20 * GiB, 30 * GiB, 1, 1, 1 } };    // the host figure grows: the floor stops binding
        Result g = run_case("1", (uint64_t) -1, 0, 1, raw, avail, true, true, 8192, blob, up, 1);
        check(g.first.taken > 0, "the case was meant to start with the cap binding");
        check(g.reread[0].free_b == 20 * GiB && g.reread[0].taken == 0 && g.reread[0].reserve_mib == 8192,
              "a cap that stopped binding kept its discount: the reserve is not given back when no floor is held");
        const Step down[] = { { 20 * GiB, 9 * GiB, 1, 1, 1 } };   // and the other way round
        Result d = run_case("1", (uint64_t) -1, 0, 1, 20 * GiB, 30 * GiB, true, true, 8192, blob, down, 1);
        check(d.first.taken == 0 && d.first.free_b == 20 * GiB && d.first.reserve_mib == 8192,
              "a cap armed but not binding in the first reading changed the figures anyway");
        check(d.reread[0].free_b == 1 * GiB && d.reread[0].taken == 8 * GiB && d.reread[0].reserve_mib == 0,
              "a board that became the binding one after an allocation was not capped at its own new figure");
    }
    // 4. a re-read of the device after an allocation: capped the same way, with its own reserve.
    {
        const Step after[] = { { 14 * GiB, avail, 1, 1, 1 } };    // 1 GiB allocated, the host figure unchanged
        Result b = run_case("1", (uint64_t) -1, 0, 1, raw, avail, true, true, 8192, blob, after, 1);
        check(b.reread[0].free_b == avail - 8192 * MiB,
              "a re-read of the device priced against the uncapped figure (the cap must be re-applied to it)");
        check(b.reread[0].taken == 8192 * MiB && b.reread[0].reserve_mib == 0,
              "the re-read did not credit only its actual 8 GiB UMA reserve floor");
    }
    // 5. unequal, the engine's reserve larger: the floor is the larger claim, the rest of the reserve is kept.
    {
        Result c = run_case("1", 2, 0, 1, raw, avail, true, true, 8192, blob, nullptr, 0);
        check(c.first.taken == 2048 * MiB, "with STRATA_UMA_RESERVE_GIB=2 the actual floor was not recorded");
        check(c.first.reserve_mib == 6144,
              "a reserve larger than the UMA floor was not reduced to its own remaining part");
        check(c.first.taken + ((uint64_t) c.first.reserve_mib << 20) == 8192 * MiB,
              "the two keep-free figures are not one floor: taken + remaining is not max(taken, asked)");
    }
    // 6. unequal the other way: the OS floor larger, the reserve entirely inside it.
    {
        Result e = run_case("1", 10, 0, 1, raw, avail, true, true, 3000, blob, nullptr, 0);
        check(e.first.taken == 10240 * MiB, "with STRATA_UMA_RESERVE_GIB=10 the actual floor was not recorded");
        check(e.first.free_b == avail - 10240 * MiB, "with a 10 GiB floor the cache was not sized from 4.83 GiB");
        check(e.first.reserve_mib == 0, "a reserve entirely inside the floor was deducted a second time");
    }
    // 7. nothing recorded, every default kept: unset, =0, a discrete card, a reading that fails at the arming itself
    //    (advisory sizes as the last release did; strict refuses the start), and a board the cap does not bind.
    {
        Result off = run_case(nullptr, (uint64_t) -1, 0, 1, raw, avail, true, true, 8192, blob, nullptr, 0);
        check(off.free_b == raw && off.reserve_b == 8192 && off.first.taken == 0,
              "STRATA_UMA_CAP_FREE unset changed the free figure or the reserve (the default path must be untouched)");
        check(off.start_rc == 0 && !off.first.refused, "the default path reported a refusal");
        Result zero = run_case("0", (uint64_t) -1, 0, 1, raw, avail, true, true, 8192, blob, nullptr, 0);
        check(zero.free_b == raw && zero.reserve_b == 8192, "STRATA_UMA_CAP_FREE=0 changed the sizing");
        Result disc = run_case("1", (uint64_t) -1, 0, 0, raw, avail, true, true, 8192, blob, nullptr, 0);
        check(disc.free_b == raw && disc.reserve_b == 8192 && disc.start_rc == 0,
              "a discrete card was capped and its reserve reduced");
        Result noTel = run_case("1", (uint64_t) -1, 0, 1, raw, avail, false, true, 8192, blob, nullptr, 0);
        check(noTel.free_b == raw && noTel.reserve_b == 8192 && noTel.start_rc == 0,
              "with no telemetry readable at the cap's own arming the advisory start changed anyway");
        Result noTelStrict = run_case("1", (uint64_t) -1, 1, 1, raw, avail, false, true, 8192, blob, nullptr, 0);
        check(noTelStrict.start_rc == 1,
              "strict mode ran a start whose cap it could not read: the cap asked for is not the cap applied");
        Result noBind = run_case("1", (uint64_t) -1, 0, 1, raw, 30 * GiB, true, true, 8192, blob, nullptr, 0);
        check(noBind.free_b == raw && noBind.reserve_b == 8192 && noBind.first.taken == 0,
              "the cap bound where the GPU's own figure was already the smaller one");
    }
    // 8. the reserve-lowering adaptations (both of them): the new reserve is the ask LESS the floor already held.
    {
        const uint64_t taken = 8000 * MiB;
        check(strata::core::shared_floor_reserve_mib(3000, taken) == 0,
              "a 3,000 MiB reserve inside an 8,000 MiB floor was deducted again");
        check(strata::core::shared_floor_reserve_mib(12000, taken) == 4000,
              "a reserve larger than the floor did not keep only its own remaining part");
        check(strata::core::shared_floor_reserve_mib(3000, 0) == 3000,
              "with no floor held the lowered reserve was discounted for nothing");
    }
    // 9. the header's rule on its own: the larger claim, never the sum, never negative, rounded down.
    {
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
        check(s4.overlap_bytes == 0 && s4.remaining_bytes == 8 * Gi, "with nothing protected the reserve stands as asked");
        auto s5 = shared_floor_once(8 * Gi, 0);
        check(s5.overlap_bytes == 0 && s5.remaining_bytes == 0 && s5.floor_bytes == 8 * Gi, "no reserve asked: nothing to keep");
        check(strata::core::shared_floor_reserve_mib(8192, 8192 * MiB) == 0, "MiB form: equal figures left a reserve");
        check(strata::core::shared_floor_reserve_mib(8192, 0) == 8192, "MiB form: nothing protected reduced the reserve");
        check(strata::core::shared_floor_reserve_mib(8192, 8192 * MiB - 1024) == 0,
              "MiB form: a partial MiB of overlap rounded the floor up, charging the pool a second time");
        check(strata::core::shared_floor_reserve_mib(-1, 0) == 0, "a negative reserve became a negative budget");
    }
    // 10. the pair as the header forms it: one call, both figures, and the unobserved form credited by nothing.
    {
        using strata::core::shared_cache_budget;
        using strata::core::shared_cache_budget_unobserved;
        auto b1 = shared_cache_budget(15165 * MiB, 15186 * MiB, 8192 * MiB, 8192);
        check(b1.binds && b1.free_bytes == 15186 * MiB - 8192 * MiB && b1.taken_bytes == 8192 * MiB && b1.reserve_mib == 0,
              "shared_cache_budget did not give the sizing both of its figures in one answer");
        auto b2 = shared_cache_budget(20 * GiB, 30 * GiB, 8192 * MiB, 8192);
        check(!b2.binds && b2.free_bytes == 20 * GiB && b2.taken_bytes == 0 && b2.reserve_mib == 8192,
              "a nonbinding observation kept a discount it took nothing for");
        auto b3 = shared_cache_budget(20 * GiB, 30 * GiB, 0, 8192);
        check(!b3.binds && b3.reserve_mib == 8192, "STRATA_UMA_RESERVE_GIB=0 was not the old sizing");
        auto unequal = shared_cache_budget(20 * GiB, 10 * GiB, 8 * GiB, 12288);
        check(unequal.binds && unequal.free_bytes == 2 * GiB && unequal.taken_bytes == 8 * GiB &&
              unequal.floor_bytes == 12 * GiB && unequal.reserve_mib == 4096,
              "the CUDA/host gap was incorrectly credited as reserve already applied");
        check(strata::core::auto_cache_slots((int64_t) unequal.free_bytes,
                                             (int64_t) unequal.reserve_mib * (int64_t) MiB,
                                             (int64_t) MiB, 1, 0).slots == 0,
              "20/10/8/12 GiB leaves a cache slot when the actual shared reserve says it must not");
        auto u = shared_cache_budget_unobserved(15165 * MiB, 8192);
        check(!u.binds && u.free_bytes == 15165 * MiB && u.taken_bytes == 0 && u.floor_bytes == 0 && u.reserve_mib == 8192,
              "the unobserved pair is not the sizing the engine had before this cap existed");
    }

    if (fails) { std::printf("check_uma_reserve_single_count: %d problem(s)\n", fails); return 1; }
    std::printf("check_uma_reserve_single_count: cases on the board's own figures (14.81 GiB free, 14.83 GiB "
                "available, 8,192 MiB kept, 3,045 resident slots uncapped): the floor is one claim, both figures come "
                "from one observation, a failed first re-read uses raw free with the full reserve, and strict mode "
                "refuses a required reading it cannot make@PROBE_NOTE@\n");
    return 0;
}
"""


def skip(why):
    print(f"SKIPPED: {why}")
    return 77


def fail(why):
    print(f"FAIL: {why}")
    return 1


def main():
    cc = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if not cc:
        return skip("no C++ compiler (set CXX)")
    for f in (GEN, UMA, AUTO):
        if not f.is_file():
            return skip(f"{f} is not in this tree")
    gen = GEN.read_text(encoding="utf-8")

    # ---- the slices: what is compiled is the file's own text, between markers the file carries ----
    si = gen.find(STRICT_START)
    if si < 0:
        return fail("strict_keeps_what_was_asked is not in generate.cpp where this guard reads it: cache_budget's "
                    "refusal path cannot be checked without it")
    sj = gen.find(STRICT_END, si)
    if sj < 0:
        return fail("strict_keeps_what_was_asked does not close where this guard expects")
    strict = gen[si:sj + len(STRICT_END)]

    di = gen.find(DECL_START)
    if di < 0:
        return fail("the shared-floor state is not in generate.cpp where this guard reads it: the code this guard "
                    "exists to check is gone or renamed, and a guard that skips instead of reporting that is a guard "
                    "that is not running")
    dj = gen.find(DECL_END, di)
    if dj < 0:
        return fail("cache_budget does not record what its observation took where this guard expects it: a re-read "
                    "would inherit an earlier reading's credit")
    dk = gen.find("\n    };", dj)
    if dk < 0:
        return fail("the shared-floor state does not close where this guard expects")
    decl = gen[di:dk + len("\n    };")]
    for need in ("shared_cache_budget_unobserved", "cache_budget", "SharedRead", "shared_floor_taken = 0",
                 "strict_keeps_what_was_asked", "CacheBudget", "owns_free_figure = true"):
        if need not in decl:
            return fail(f"the sliced shared-floor state no longer holds `{need}`: this guard would be compiling "
                        f"something other than what the engine runs")

    cap_at = gen.find(CAP_START)
    if cap_at < 0 or gen.find(CAP_END, cap_at) < 0:
        return fail("the cap block is not where this guard reads it (its marker or its closing brace moved): the "
                    "accounting it does is unchecked")
    cap = gen[cap_at:gen.find(CAP_END, cap_at) + len("\n        }")]
    for need in ("shared_ram_read(", "shared_cap_armed = true", "shared_floor_taken = sf.taken_bytes",
                 "shared_floor_once(reserve,", "shared_cap_armed = false", "return 1"):
        if need not in cap:
            return fail(f"the cap block no longer contains `{need}`: the floor is armed, refused or recorded somewhere "
                        f"this guard cannot see")

    for name, text, want in SITES:
        got = gen.count(text)
        if got != want:
            return fail(f"{name}: expected {want} occurrence(s) of `{text}`, found {got}")
    n_budget = gen.count("cache_budget()") + gen.count("cache_budget(shared_cap_armed)")
    if n_budget != 8:
        return fail(f"{n_budget} sizings call cache_budget(); the eight that price a cache are the ones this guard "
                    f"tracks - a sizing reading the device on its own was added, or one of them stopped asking")
    n_refuse = gen.count("if (cb.refused) return 1;") + gen.count("if (cb0.refused) return 1;") + \
        gen.count("if (cb0f.refused) return 1;")
    if n_refuse != n_budget:
        return fail(f"{n_refuse} of the {n_budget} sizings honour a strict-mode refusal: a refused reading would be "
                    f"priced anyway")
    for gone in GONE:
        if gone in gen:
            return fail(f"`{gone}` is back in generate.cpp: the two figures are being read apart again, which is what "
                        f"let a reserve stay credited after a reading that could not confirm it")
    if gen.count("if (cb0.owns_free_figure) free_b = (size_t) cb0.s.free_bytes;") != 1:
        return fail("the first sizing leaves the cap block's earlier free figure in place after its own telemetry "
                    "re-read fails: the returned raw+full-reserve pair is not the pair actually priced")
    if gen.count("auto_cache_slots((int64_t) free_b, reserve, blob, min_slots") != 1:
        return fail("a cache sizing prices a freshly read free figure against a reserve computed earlier: the pair is "
                    "being taken from two instants again")

    # The fix is opt-in on CUDA Linux: the HIP blocks stay as upstream wrote them, and nothing here measures them.
    cap_span = (cap_at, cap_at + len(cap))
    for m in re.finditer(r"#if[^\n]*STRATA_USE_HIP[^\n]*\n", gen):
        head = gen[m.start():m.end()]
        if not re.search(r"defined\(STRATA_USE_HIP\)", head) or re.search(r"!\s*defined\(STRATA_USE_HIP\)", head):
            continue          # `!defined(STRATA_USE_HIP)` is the CUDA side, where this fix lives
        end = gen.find("#endif", m.end())
        if end < 0:
            continue
        seg = gen[m.end():end]
        if "cache_budget" in seg or "shared_floor_reserve_mib" in seg or "shared_cache_budget" in seg:
            return fail(f"the shared-RAM pairing was applied inside a HIP-only block (line "
                        f"{gen[:m.start()].count(chr(10)) + 1}): that path is upstream's, measured on Strix Halo, and "
                        f"nothing here measures it")
    auto_at = gen.find("if (o.expert_cache < 0) {")
    if auto_at < 0 or auto_at > cap_at:
        return fail("the cap is not inside the automatic cache sizing (--expert-cache N reaches it)")
    for text, who in MEASUREMENTS:
        if text not in gen:
            return fail(f"{who} is not where this guard reads it: it measures what the device has left and is kept as "
                        f"upstream wrote it, so a budget sizing hiding there would go unnoticed")
    shrink_at = gen.find("(int64_t) o.vram_reserve_mib << 20) + pipe_first + post_cache_extra_b")
    nolend_at = gen.find(MEASUREMENTS[1][0])

    # The Orin probe enumerates the reserve three more times, all single counts: one figure kept free for the
    # probe's own admission, never a cache sizing that kept it and then keeps it again.  Each allowance proves
    # its shape instead of skipping it, so a probe that drifts to a second keep-free figure fails with a named
    # reason.  The guard also runs against trees older than the probe: with no probe accessor in the file the
    # allowances are skipped and the pass line says so.
    probe_spans = []
    probe_name = ""
    # The probe has been spelled two ways in this chain: `o.orin_two_owner_probe` (the field, from `f7543b8b8` to
    # `ea836511d`) and `o.orin_probe()` (the accessor both probes share, from `d4f1dedef` on).  Both are the same
    # keep-free rule, so the guard recognises either and refuses a tree that holds neither only when the probe is
    # genuinely absent.
    probe_here = "o.orin_probe()" in gen or "o.orin_two_owner_probe" in gen
    if probe_here:
        serving = 'else if (a == "--orin-shared-kv")' in gen
        mode = (r"o\.orin_probe\(\) \|\| o\.orin_shared_kv" if serving
                else r"o\.orin_(?:probe\(\)|two_owner_probe)")
        m_raise = re.search(r"if \(" + mode + r"\)\s*\{\s*"
                            r"facts\.reserve = std::max\(facts\.reserve, \(uint64_t\) o\.vram_reserve_mib << 20\);", gen)
        if not m_raise:
            return fail("the Orin probe's ask_admission branch no longer raises facts.reserve with "
                        "`std::max(facts.reserve, (uint64_t) o.vram_reserve_mib << 20)`: the probe stopped keeping "
                        "the full reserve free in its admission reading, and this guard cannot tell that apart from "
                        "a keep-free figure made twice")
        probe_spans.append(m_raise.span())
        floors = list(re.finditer(r"const uint64_t floor = \(uint64_t\) o\.vram_reserve_mib << 20;", gen))
        # One keep-free figure per probe gate, counted from the gates themselves rather than from a hardcoded
        # branch list: the two-owner probe came first, the four-slot probe is newer, and the guard has to read
        # honestly on a tree that holds only one of them (for example the hardware-qualified `5f56aff8`).
        gates = list(re.finditer(r"auto memory = \[&\]\(const char\* point, uint64_t extra, Facts\* sample = nullptr\)", gen))
        if len(floors) != len(gates) or not gates:
            return fail(f"the probe branches hold {len(floors)} `const uint64_t floor = (uint64_t) o.vram_reserve_mib "
                        f"<< 20;` lines for {len(gates)} probe `memory` gate(s): a probe branch lost the figure it "
                        f"keeps free, or a gate appeared without one")
        for fm in floors:
            room_at = gen.find("two::has_room(f.ram_available, f.device_free, reserve, extra", fm.end())
            if room_at < 0:
                return fail(f"line {gen[:fm.start()].count(chr(10)) + 1}: the probe's `floor` is no longer the figure "
                            f"handed to two::has_room(f.ram_available, f.device_free, reserve, extra): the probe's "
                            f"one keep-free figure stopped being what admission prices")
            if "std::max(floor, f.reserve)" not in gen[fm.end():room_at]:
                return fail(f"line {gen[:fm.start()].count(chr(10)) + 1}: a probe memory lambda no longer takes "
                            f"`std::max(floor, f.reserve)` as the figure handed to two::has_room: the reserve kept "
                            f"free must be the larger of the probe floor and the fresh reading, never a second "
                            f"figure beside it")
            probe_spans.append(fm.span())
        probe_name = (f"Orin probe (ask_admission raise, {len(floors)} probe floor"
                      f"{'s' if len(floors) > 1 else ''}, one keep-free figure per gate)")

    used = []
    for m in re.finditer(r"o\.vram_reserve_mib << 20", gen):
        line = gen[:m.start()].count(chr(10)) + 1
        if cap_span[0] <= m.start() <= cap_span[1]:
            used.append("cap span")
            continue
        if 0 <= shrink_at and abs(m.start() - shrink_at) < 60:
            used.append("shrink loop")
            continue          # the shrink loop named above
        if 0 <= nolend_at and abs(m.start() - nolend_at) < 400:
            used.append("no-loan check")
            continue          # the no-loan check named above: a fresh figure and the reserve in full, once
        if any(s <= m.start() < e for s, e in probe_spans):
            used.append(probe_name)
            continue          # the probe's single-count occurrence named above
        return fail(f"line {line} keeps `o.vram_reserve_mib << 20` out of a cache sizing next to a cap that already "
                    f"kept that much of the same pool: {gen[max(0, m.start() - 70):m.start()].strip()[-70:]}")
    seen = []
    for name in used:
        if name not in seen:
            seen.append(name)
    probe_note = "; allowances used: " + ", ".join(seen)
    if not probe_here:
        probe_note += "; no Orin probe in this tree: probe allowances skipped"
    hdr = " ".join(re.sub(r"/+", " ", UMA.read_text(encoding="utf-8")).split())   # comments wrap: match the words
    for need in ("max(taken, asked)", "ONE OBSERVATION, BOTH FIGURES", "shared_cache_budget_unobserved",
                 "not the CUDA host gap", "the only pair an unconfirmed floor may produce"):
        if need not in hdr:
            return fail(f"include/strata/core/uma_cache.hpp no longer states `{need}`: the arithmetic this guard "
                        f"checks would have no stated meaning")

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "strata" / "core").mkdir(parents=True)
        shutil.copy2(UMA, td / "strata" / "core" / "uma_cache.hpp")
        shutil.copy2(AUTO, td / "strata" / "core" / "auto_cache.hpp")
        runner = _RUNNER.replace("@STRICT@", strict).replace("@DECL@", decl).replace("@CAP@", cap)
        runner = runner.replace("@PROBE_NOTE@", probe_note)
        src = td / "runner.cpp"
        src.write_text(runner, encoding="utf-8")
        cmd = [cc, "-std=c++17", "-O1", "-Wall", "-Wextra", f"-I{td}", str(src), "-o", str(td / "runner")]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print("FAIL: the sliced text does not compile:\n" + r.stderr[-4000:])
            return 1
        run = subprocess.run([str(td / "runner")], capture_output=True, text=True)
        sys.stdout.write(run.stdout)
        if run.returncode != 0:
            sys.stdout.write(run.stderr[-1500:])
            print(f"(the harness exited {run.returncode})")
            return 1
        # The strict cases above must have SAID why they refused, in the engine's own words.  A strict case can refuse
        # more than once (its later sizings meet the same unread board), so the count is a floor, not an equality; what
        # must not appear is a strict case that refused silently, or an advisory one that refused at all.
        refusals = run.stderr.count("refusing to start")
        if refusals < 4:
            print(f"FAIL: the strict path printed {refusals} refusal line(s) where the four strict cases here need at "
                  f"least 4 - a refusal that is not explained is indistinguishable from a crash")
            return 1
        if "does not let the engine start something other than what was asked" not in run.stderr:
            print("FAIL: the refusals did not name the mode that required them: a person reading the log cannot tell "
                  "a strict refusal from any other failure")
            return 1
        if "the cap does not run on this start" not in run.stderr:
            print("FAIL: the advisory cap block did not say the cap did not run when its reading failed: a start sized "
                  "from the device's figure with no cap is a different start, and the log has to say so")
            return 1
        return 0


if __name__ == "__main__":
    sys.exit(main())
