#!/usr/bin/env python3
"""check_orin_sampled_mtp_expert_route.py - the experts a sampled-MTP wave routes reach the GPU, never the CPU.

The Orin run of candidate b580e43f14 held its wave inside the batch window - the log carries
`rows=4 window_rows=8 window_limit=8 verifier_max_t=8 kernel_window_max=8` - and then refused one boundary deeper:

    strata: sampled-MTP batch refusal: protocol=pump: decode wave refusal
        backend=adapter: verifier rows refused
        reason=unexpected CPU expert dispatch in sampled-MTP target rows

That reason is the lane's own fail-stop guard: in sampled-MTP target rows every expert the rows route must be computed
on the GPU.  The batch verifier was built on the verifier's default PCIe mode - 0, the copy engine staging each group's
blob into one of the verifier's staging blobs - while the shared-KV route this qualification runs on puts every verifier
it launches in mode 1 (direct: the grouped kernel reads the blob through its device alias and consumes no staging blob;
the qualified serving verifier at `vf[b].set_pcie_mode(1)` runs that way).  The dispatch that splits a window's routed
entries into GPU groups and CPU jobs bounded its groups by `P.staging_cap` in every mode and by arrays hardcoded at 64.
A wave of 4 rows over 2 owners routes 40 (row, expert) pairs, so groups past that bound fell through as CPU jobs,
`multi_entries` rose above the count snapshotted before the run, and the guard refused.  The qualified serialized lane
never hit this because it runs one row at a time: at most 10 distinct experts against 16 staging blobs.

Rules, read out of the source on a machine with no CUDA toolkit and no GPU:

  1  the batch verifier runs on the route the shared-KV lane uses: `set_pcie_mode(1)` before its window is built;
  2  the lane states how many expert groups one wave routes - this build's window rows x the experts a row routes - and
     hands that number to the verifier before the window is built, from the same constant it builds the window from;
  3  the dispatch bounds a window's groups by that window's own capacity (`pcie_group_limit`): only a mode that consumes
     no staging blob takes a stated group count, modes 0 and 2 stay bounded by their staging blobs, the plan's own group
     arrays and the named table limit kMaxPcieGroups clamp it from above, and the per-group staging array (`dst2`,
     `kStagingBlobs` entries) keeps its own bound - so widening the group list cannot write past an array;
  4  a miss that could not be grouped and a miss whose blob could not reach the device are counted separately, and both
     counts are printed when the lane refuses and in the shutdown witness;
  5  the guard itself is untouched: `if (cpu_rows != 0)` still fail-stops with the same named reason, it neither
     continues the batch nor throws, and a CPU-served expert is refused rather than accepted;
  6  the engine proves the route before it serves anyone - mode direct, experts per row known, the wave's groups inside
     the table limit, and the built window's group capacity covering the wave - and refuses with those counts;
  7  a host test replays the board's wave (4 rows, 2 owners) under the route that ran (mode 0, 16 blobs: a CPU share,
     the refusal) and under the route the shared route uses (mode 1 with the lane's number: none), sweeps 1..8 rows over
     1..4 owners with mixed one-row and two-row groups, refuses a wave that names one owner twice, and separates a blob
     with no device alias from a full group list; it is in the host C++ battery.

Exit 0 when all hold; exit 77 (skip) when the files these rules span are not in this tree.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GENERATE = ROOT / "engine" / "src" / "program" / "generate.cpp"
DISPATCH = ROOT / "engine" / "src" / "core" / "expert_source.cpp"
SOURCE_IF = ROOT / "engine" / "include" / "strata" / "core" / "expert_source.hpp"
VERIFY_IF = ROOT / "engine" / "include" / "strata" / "core" / "verify.hpp"
VERIFY = ROOT / "engine" / "src" / "core" / "verify.cpp"
ADAPTER = ROOT / "engine" / "include" / "strata" / "program" / "orin_shared_mtp_cuda.hpp"
TEST = ROOT / "engine" / "tests" / "core" / "orin_expert_route_test.cpp"
CMAKE = ROOT / "engine" / "CMakeLists.txt"

problems = 0


def fail(message):
    global problems
    problems += 1
    print(f"FAIL: {message}")


def read(path):
    return path.read_text(encoding="utf-8")


def require(text, needle, why, *, count=1, where=""):
    found = text.count(needle)
    if found != count:
        fail(f"{why}: expected {count} copy of {needle!r}{(' in ' + where) if where else ''}, found {found}")
        return -1
    return text.index(needle)


def require_all(text, needles, why, where=""):
    for needle in needles:
        require(text, needle, why, where=where)


def at_least(text, needle, least, why, where=""):
    found = text.count(needle)
    if found < least:
        fail(f"{why}: expected at least {least} copy of {needle!r}{(' in ' + where) if where else ''}, found {found}")


def forbidden(text, needle, why, where=""):
    found = text.count(needle)
    if found:
        fail(f"{why}: {needle!r} appears {found} time(s){(' in ' + where) if where else ''}")


def ordered(text, first, second, why, where=""):
    a, b = text.find(first), text.find(second)
    if a < 0:
        fail(f"{why}: {first!r} missing{(' in ' + where) if where else ''}")
    if b < 0:
        fail(f"{why}: {second!r} missing{(' in ' + where) if where else ''}")
    if a >= 0 and b >= 0 and a >= b:
        fail(f"{why}: {first!r} must come before {second!r}{(' in ' + where) if where else ''}")


def between(text, first, second, why):
    a = text.find(first)
    if a < 0:
        fail(f"{why}: {first!r} missing")
        return ""
    b = text.find(second, a)
    return text[a:b] if b > a else text[a:a + 6000]


def main():
    missing = [p for p in (GENERATE, DISPATCH, SOURCE_IF, VERIFY_IF, VERIFY, ADAPTER, TEST, CMAKE) if not p.exists()]
    if missing:
        print("check_orin_sampled_mtp_expert_route: files not in this tree: " +
              ", ".join(str(p.relative_to(ROOT)) for p in missing))
        return 77

    gen = read(GENERATE)
    disp = read(DISPATCH)
    sif = read(SOURCE_IF)
    vif = read(VERIFY_IF)
    vfy = read(VERIFY)
    adapter = read(ADAPTER)
    test = read(TEST)

    # ---- 1. the batch verifier runs on the route the shared-KV lane uses ---------------------------
    window_rows = require(gen, "const int mtp_window_rows = strata::program::orin_shared_mtp_cuda::Adapter::kWaveRows;",
                          "the lane builds its batch window from the adapter's one wave-row constant")
    lane = between(gen, "vf[0].set_pcie_mode(1);", "charge(\"batch verifier\"", "the sampled-MTP batch verifier's lane")
    if not lane:
        fail("the sampled-MTP batch verifier's lane could not be read in generate.cpp "
             "(from `vf[0].set_pcie_mode(1);` to `charge(\"batch verifier\"`)")
    require(gen, "vf[0].set_pcie_mode(1);",
            "the sampled-MTP verifier must run on the shared route's direct reads (mode 1), the mode the qualified "
            "serving verifier uses")
    at_least(gen, "vf[b].set_pcie_mode(1);", 2,
            "the qualified shared-KV serving verifiers keep the same direct route (this candidate changes no serving "
            "route)")
    ordered(lane, "vf[0].set_pcie_mode(1);", "if (!vf[0].init(wt,g,*owners[0],vh,head,mtp_window_rows,err)",
            "the route must be set before the window is built", where="the sampled-MTP batch lane")

    # ---- 2. the lane states one wave's group need once, before the window is built -----------------
    require(lane, "const int route_experts = (int) owners[0]->k;",
            "the experts one row routes are read from the model's own routing width, not assumed")
    require(lane, "const int64_t wave_group_bound = (int64_t) mtp_window_rows * (int64_t) route_experts;",
            "one wave's expert groups are named from the same window the lane builds (window rows x experts per row)")
    require(lane, "vf[0].set_pcie_group_cap(wave_group_bound);", "the lane hands that number to the verifier")
    ordered(lane, "const int64_t wave_group_bound = (int64_t) mtp_window_rows * (int64_t) route_experts;",
            "vf[0].set_pcie_group_cap(wave_group_bound);", "the number must be stated before it is handed over",
            where="the sampled-MTP batch lane")
    ordered(lane, "vf[0].set_pcie_group_cap(wave_group_bound);",
            "if (!vf[0].init(wt,g,*owners[0],vh,head,mtp_window_rows,err)",
            "the group bound must reach the verifier before its window is built", where="the sampled-MTP batch lane")
    require(adapter, "static constexpr int kWaveRows = (int) sampled::kOwnerWaveRows * (int) Pool::slot_count;",
            "one wave's rows are named once in the adapter, and the lane's window and group bound both read it")

    # ---- 3. the dispatch bounds a window's groups by that window's own capacity --------------------
    require(sif, "inline constexpr int64_t kMaxPcieGroups = 128;", "the dispatch's group tables carry one named limit")
    require(sif, "int64_t pcie_group_cap = 0;", "a plan carries the group capacity its caller states, defaulting to none")
    i = require(sif, "inline int64_t pcie_group_limit(const GpuPlanSink& P) {",
                "the capacity rule is one function the dispatch and the verifier both read")
    rule = sif[i:i + 700]
    require(rule, "if (P.cap <= 0) return 0;", "a plan without group arrays hands the device no groups")
    require(rule, "int64_t cap = P.pcie_mode == 1 && P.pcie_group_cap > 0 ? P.pcie_group_cap : P.staging_cap;",
            "only the mode that consumes no staging blob (1) takes a stated group count; modes 0 and 2 stay bounded by "
            "their staging blobs")
    require(rule, "if (cap > P.cap) cap = P.cap;",
            "a group holds at least one entry, so the plan's own group arrays bound it")
    require(rule, "if (cap > kMaxPcieGroups) cap = kMaxPcieGroups;", "a request never exceeds the dispatch's tables")
    require_all(vif, ["void set_pcie_group_cap(int64_t groups) { pcie_group_cap_ = groups; sink_.pcie_group_cap = groups; }",
                      "int64_t pcie_group_cap_ = 0;",
                      "int64_t window_group_limit() const { return strata::core::pcie_group_limit(sink_); }",
                      "int64_t staging_blobs() const { return sink_.staging_cap; }",
                      "int64_t plan_group_capacity() const { return sink_.cap; }",
                      "int expert_route_mode() const { return sink_.pcie_mode; }"],
                "the verifier states, carries and reports the route its windows take, through the same rule",
                where="verify.hpp")
    at_least(vfy, "sink_.pcie_group_cap = pcie_group_cap_;", 2,
            "the capacity is applied when the window is built and re-applied for every group slot: a slot that lost it "
            "would fall back to the CPU")

    k = require(disp, "const int64_t group_cap = pcie_group_limit(P);",
                "the dispatch reads the window's own group capacity")
    gate = disp[k:k + 7000]
    require(gate, "if (in_share && fetches < group_cap) {", "the group gate is the window's capacity, not its blobs")
    require(gate, "const uint8_t* mapped = src != nullptr && P.pcie_mode != 0",
            "a blob that must be read through a device alias is only a group if that alias exists")
    require(gate, "} else ++d.miss_no_alias;", "a blob that cannot reach the device is counted as itself")
    require(gate, "} else if (in_share && !fetch_on)\n                        ++d.miss_no_group;",
            "a miss the group list could not hold is counted as itself")
    forbidden(disp, "fetches < P.staging_cap && fetches < 64",
              "the old gate (blobs in every mode, arrays of 64) must not stay anywhere in the dispatch")
    forbidden(gate, "fetches < P.staging_cap &&", "no group gate in the multi-token path may bound groups by the blobs")
    for name in ("dma_src", "mapped_src", "pcie_i0"):
        require(disp, f"{name}[kMaxPcieGroups]", f"the dispatch's {name} group array is sized by the named limit")
    # Widening the group list must not write past an array: the per-group arrays the loop fills are the ones sized by
    # the plan's group capacity, and the array sized by the blob count keeps its own bound.
    require(disp, "P.ptr2[q] = P.pcie_mode != 0 ? (unsigned long long) mapped_src[q]",
            "the PCIe group list is written per group, and pcie_group_limit clamps groups to the plan's group capacity")
    require(disp, "for (int q = 0; q < fetches && q < P.staging_cap; ++q) P.dst2[q] = 0;",
            "the staging array (sized by the blob count) keeps its own bound even when groups exceed it")
    require(disp, "P.counts[2] = fetches;", "the grouped launch is told how many PCIe groups the window holds")

    # ---- 4. what the lane prints when it refuses, and what it records when it runs -----------------
    require_all(gen, ["sampled-MTP target-row expert route: refused rows=%d ",
                      "cpu_expert_entries=%lld device_expert_groups=%lld group_limit=%lld ",
                      "staging_blobs=%lld plan_groups=%lld misses_without_group=%lld ",
                      "misses_without_alias=%lld wave_expert_groups=%d\\n"],
                "a refused wave names the CPU entries it counted, the groups the device took, the capacity it hit and "
                "why the rest could not be grouped", where="generate.cpp")
    require_all(gen, ["sampled-MTP expert route witness: windows=%llu cpu_expert_entries=%llu ",
                      "device_expert_groups=%llu misses_without_group=%llu misses_without_alias=%llu ",
                      "group_limit=%lld staging_blobs=%lld mode=%s\\n"],
                "the shutdown witness records the route the lane ran and every count on it", where="generate.cpp")
    at_least(gen, "route_windows", 3, "the lane accumulates its route counts across the wave windows it ran")
    require(gen, "nog0 = drive.d.miss_no_group, noa0 = drive.d.miss_no_alias",
            "the lane brackets each window with its own route counts, not a global total")
    require(gen, "const int64_t cpu_rows = drive.d.multi_entries - cpu0, gpu_groups = drive.d.pcie_experts - gpu0;",
            "the CPU entries and the device groups of one window are read from the same bracket")

    # ---- 5. the guard itself is untouched ----------------------------------------------------------
    guard = between(gen, "const int64_t cpu_rows = drive.d.multi_entries - cpu0",
                      "invalid sampled-MTP target verifier row", "the CPU-dispatch guard")
    require(guard, "if (cpu_rows != 0) {", "the lane still refuses any CPU-served expert in sampled-MTP target rows")
    require(guard, "run_error = \"unexpected CPU expert dispatch in sampled-MTP target rows\";",
            "with the same named reason the board reported")
    require(guard, "return false;", "and it fail-stops: the batch is not continued and nothing is thrown")
    forbidden(guard, "continue;", "the CPU-dispatch guard may not skip the wave instead of refusing it")
    forbidden(guard, "throw ", "the CPU-dispatch guard may not throw")

    # ---- 6. the engine proves the route before it serves anyone ------------------------------------
    require(lane, "vf[0].expert_route_mode() != 1 || route_experts < 1 ||",
            "start-up proves the verifier really runs the route the lane stated")
    require(lane, "wave_group_bound > (int64_t) strata::core::kMaxPcieGroups ||",
            "start-up proves the wave's groups fit the dispatch's tables")
    require(lane, "vf[0].window_group_limit() < wave_group_bound) {",
            "start-up proves the built window's group capacity covers the wave")
    require(lane, "fatal(\"sampled-MTP expert route group capacity\");",
            "and refuses on its own named boundary rather than serving a wave the route cannot hold")
    require_all(lane, ["sampled-MTP expert route cannot hold one wave's groups: ",
                       "route=%s group_bound=%lld group_limit=%lld plan_groups=%lld ",
                       "staging_blobs=%lld experts_per_row=%d wave_rows=%d group_table=%lld\\n"],
                "that refusal prints the route, the bound, the capacity, and the limits it compared",
                where="the sampled-MTP batch lane")
    require_all(lane, ["sampled-MTP expert route: rows=%d experts_per_row=%d ",
                       "wave_expert_groups=%d group_limit=%d plan_groups=%d staging_blobs=%d\\n"],
                "start-up records the route, the wave's groups, and the capacity the window was proved against",
                where="the sampled-MTP batch lane")
    # The refusal the board saw keeps the wave's row counts beside it (the boundary names are pinned elsewhere).
    require(adapter, "refuse(\"adapter: verifier rows refused\",\n                   rows_detail(plan) + \" | \" + ledger_report(grew));",
            "the boundary the board reported still names the wave's rows and the ledger beside its reason")

    # ---- 7. the host test that replays this, and the battery that builds it ------------------------
    require(test, "#include \"strata/core/expert_source.hpp\"",
            "the host test reads the dispatch's own plan structure")
    at_least(test, "strata::core::pcie_group_limit(P)", 2, "and applies the same capacity rule, not a copy of it")
    for name, why in (("group_limit_is_the_modes_own_capacity", "each mode's own capacity, asked for or not"),
                      ("the_wave_that_refused_on_the_board", "the board's 4-row wave under the route that ran and under the route the shared route uses"),
                      ("every_wave_shape_reaches_the_device", "1..8 rows over 1..4 owners with mixed one-row and two-row groups"),
                      ("a_blob_without_a_device_alias_is_named_as_one", "a blob the device cannot reach, separated from a full group list")):
        require(test, f"{name}();", f"the host test runs {why}")
    at_least(test, "duplicate_slot", 1, "the host test shows a wave naming one owner twice is refused (owner isolation)")
    at_least(test, "kMaxPcieGroups", 2, "the host test checks one wave's groups against the dispatch's table limit")
    cmake = read(CMAKE)
    for needle in ("add_executable(orin_expert_route_test tests/core/orin_expert_route_test.cpp)",
                   "target_include_directories(orin_expert_route_test PRIVATE include)",
                   "add_test(NAME orin_expert_route_test COMMAND orin_expert_route_test)"):
        require(cmake, needle, "the expert-route replay is registered in the engine's test battery")

    if problems:
        print(f"\ncheck_orin_sampled_mtp_expert_route: {problems} problem(s)")
        return 1
    print("check_orin_sampled_mtp_expert_route: the sampled-MTP verifier runs on the shared route's direct reads; the "
          "lane states one wave's expert groups and proves the built window against them; the dispatch bounds a "
          "window's groups by that window's own capacity (16 blobs where a blob is consumed, the plan's group arrays "
          "and kMaxPcieGroups above); a CPU-served expert is still refused by the same named guard, now with the counts "
          "that say why")
    print("host-only: nothing was compiled with CUDA, no GPU ran, no blob was read and no token was sampled - these are "
          "the numbers the dispatch, the verifier and the lane compare, not proof that a wave runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
