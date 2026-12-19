#!/usr/bin/env python3
"""check_orin_sampled_mtp_expert_route_negative.py - every defect the expert-route rules are supposed to catch.

tools/check_orin_sampled_mtp_expert_route.py reads one sampled-MTP wave's expert route out of the source: the mode the
batch verifier runs on, the group count the lane states for one wave, the capacity rule the dispatch applies to a
window's groups, the counts that say why a miss could not reach the device, and the guard that refuses a CPU-served
expert.  A rule that never fires is not a rule, so this file stages each defect in a copy of the files the guard reads
and requires the guard to name it.  The staged tree holds only what the guard reads; nothing here is built or run.

Mutations, each one something a board run would pay for:
 1  the batch verifier left on the staged route (mode 0) it ran on the board
 2  the route set after the verifier's window is built
 3  the group count stated as a literal instead of from the lane's own window
 4  the lane never hands its group count to the verifier
 5  the experts a row routes assumed instead of read from the model
 6  the dispatch bounds a window's groups by its staging blobs again
 7  the dispatch applies a blobs-and-64 gate instead of the window's capacity
 8  the capacity rule takes a stated group count in a mode that stages a blob
 9  the capacity rule no longer clamped by the plan's own group arrays
10  the capacity rule no longer clamped by the dispatch's table limit
11  a plan without group arrays claims a group count anyway
12  a group array sized by a literal again
13  the staging array (sized by the blob count) loses its own bound
14  a miss the group list could not hold no longer counted as itself
15  a pinned blob counted as a group without its device alias
16  the group capacity not re-applied for a group slot
17  the verifier reports a group capacity it did not apply
18  stating the group capacity never reaches the plan the dispatch reads
19  the CPU-dispatch guard relaxed to a threshold
20  the CPU-dispatch guard skips the wave instead of refusing it
21  the refusal line loses the route counts
22  the witness loses the miss counts
23  the start-up proof that the route covers the wave weakened
24  the wave's groups no longer checked against the table limit
25  the route the verifier runs no longer proved at start-up
26  the start-up route refusal given another boundary's name
27  the board's wave dropped from the host replay
28  the 1..8 rows over 1..4 owners sweep dropped from the host replay
29  the unreachable-blob replay dropped from the host replay
30  the host replay no longer reading the dispatch's own structures
31  the host replay dropped from the engine's test battery
32  the lane's window rows duplicated as a literal instead of the wave constant
33  the adapter's wave rows widened

Exit 0 when the unmutated copy passes and every mutation is caught and named.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GUARD = ROOT / "tools" / "check_orin_sampled_mtp_expert_route.py"
GENERATE_REL = "engine/src/program/generate.cpp"
DISPATCH_REL = "engine/src/core/expert_source.cpp"
SOURCE_IF_REL = "engine/include/strata/core/expert_source.hpp"
VERIFY_IF_REL = "engine/include/strata/core/verify.hpp"
VERIFY_REL = "engine/src/core/verify.cpp"
ADAPTER_REL = "engine/include/strata/program/orin_shared_mtp_cuda.hpp"
TEST_REL = "engine/tests/core/orin_expert_route_test.cpp"
CMAKE_REL = "engine/CMakeLists.txt"
STAGED = (GENERATE_REL, DISPATCH_REL, SOURCE_IF_REL, VERIFY_IF_REL, VERIFY_REL, ADAPTER_REL, TEST_REL, CMAKE_REL)

LANE_ROUTE = ("vf[0].set_pcie_mode(1);\n"
              "                    const int route_experts = (int) owners[0]->k;")
INIT_CALL = "if (!vf[0].init(wt,g,*owners[0],vh,head,mtp_window_rows,err)"
CHARGE = "charge(\"batch verifier\", 0, prefill_done, verifier_init_done, vf_bytes[0]);"
CAP_RULE_LINE = "int64_t cap = P.pcie_mode == 1 && P.pcie_group_cap > 0 ? P.pcie_group_cap : P.staging_cap;"
NO_GROUP_ARM = "} else if (in_share && !fetch_on)\n                        ++d.miss_no_group;"
CPU_GUARD = "run_error = \"unexpected CPU expert dispatch in sampled-MTP target rows\"; return false;"
ROUTE_PROOF = "vf[0].window_group_limit() < wave_group_bound) {"

MUTATIONS = [
    ("the batch verifier left on the staged route it ran on the board", GENERATE_REL,
     [("vf[0].set_pcie_mode(1);", "vf[0].set_pcie_mode(0);")], "must run on the shared route's direct reads"),
    ("the route set after the verifier's window is built", GENERATE_REL,
     [(LANE_ROUTE, "const int route_experts = (int) owners[0]->k;"),
      (CHARGE, "vf[0].set_pcie_mode(1);\n                    " + CHARGE)],
     "the route must be set before the window is built"),
    ("the group count stated as a literal instead of from the lane's window", GENERATE_REL,
     [("const int64_t wave_group_bound = (int64_t) mtp_window_rows * (int64_t) route_experts;",
       "const int64_t wave_group_bound = 16;")], "window rows x experts per row"),
    ("the lane never hands its group count to the verifier", GENERATE_REL,
     [("vf[0].set_pcie_group_cap(wave_group_bound);", "// (the verifier decides its own group count)")],
     "hands that number to the verifier"),
    ("the experts a row routes assumed instead of read from the model", GENERATE_REL,
     [("const int route_experts = (int) owners[0]->k;", "const int route_experts = 10;")],
     "read from the model's own routing width"),
    ("the dispatch bounds a window's groups by its staging blobs again", DISPATCH_REL,
     [("if (in_share && fetches < group_cap) {", "if (in_share && fetches < P.staging_cap) {")],
     "the group gate is the window's capacity"),
    ("the dispatch applies a blobs-and-64 gate instead of the window's capacity", DISPATCH_REL,
     [("const int64_t group_cap = pcie_group_limit(P);", "const int64_t group_cap = std::min(P.staging_cap, (int64_t) 64);")],
     "reads the window's own group capacity"),
    ("the capacity rule takes a stated group count in a mode that stages a blob", SOURCE_IF_REL,
     [(CAP_RULE_LINE, "int64_t cap = P.pcie_group_cap > 0 ? P.pcie_group_cap : P.staging_cap;")],
     "only the mode that consumes no staging blob"),
    ("the capacity rule no longer clamped by the plan's own group arrays", SOURCE_IF_REL,
     [("if (cap > P.cap) cap = P.cap;", "if (cap > (int64_t) kMaxPcieGroups * 8) cap = kMaxPcieGroups * 8;")],
     "the plan's own group arrays bound it"),
    ("the capacity rule no longer clamped by the dispatch's table limit", SOURCE_IF_REL,
     [("if (cap > kMaxPcieGroups) cap = kMaxPcieGroups;", "if (cap > 4096) cap = 4096;")],
     "never exceeds the dispatch's tables"),
    ("a plan without group arrays claims a group count anyway", SOURCE_IF_REL,
     [("if (P.cap <= 0) return 0;", "if (P.cap < -1) return 0;")], "a plan without group arrays"),
    ("a group array sized by a literal again", DISPATCH_REL,
     [("const uint8_t* dma_src[kMaxPcieGroups];", "const uint8_t* dma_src[64];")],
     "dma_src group array is sized by the named limit"),
    ("the staging array loses its own bound when groups exceed it", DISPATCH_REL,
     [("for (int q = 0; q < fetches && q < P.staging_cap; ++q) P.dst2[q] = 0;", "for (int q = 0; q < fetches; ++q) P.dst2[q] = 0;")],
     "keeps its own bound even when groups exceed it"),
    ("a miss the group list could not hold no longer counted as itself", DISPATCH_REL,
     [(NO_GROUP_ARM, "} else if (in_share && !fetch_on)\n                        ++d.pcie_experts;")],
     "a miss the group list could not hold is counted as itself"),
    ("a pinned blob counted as a group without its device alias", DISPATCH_REL,
     [("const uint8_t* mapped = src != nullptr && P.pcie_mode != 0", "const uint8_t* mapped = src != nullptr && P.pcie_mode != 99")],
     "only a group if that alias exists"),
    ("the group capacity not re-applied for a group slot", VERIFY_REL,
     [("sink_.pcie_group_cap = pcie_group_cap_;   // re-applied every group: pcie_group_limit decides which of the two binds",
       "sink_.pcie_group_cap = 0;   // re-applied every group: pcie_group_limit decides which of the two binds")],
     "re-applied for every group slot"),
    ("the verifier reports a group capacity it did not apply", VERIFY_IF_REL,
     [("int64_t window_group_limit() const { return strata::core::pcie_group_limit(sink_); }",
       "int64_t window_group_limit() const { return sink_.staging_cap; }")], "through the same rule"),
    ("stating the group capacity never reaches the plan the dispatch reads", VERIFY_IF_REL,
     [("void set_pcie_group_cap(int64_t groups) { pcie_group_cap_ = groups; sink_.pcie_group_cap = groups; }",
       "void set_pcie_group_cap(int64_t groups) { pcie_group_cap_ = groups; }")],
     "states, carries and reports the route"),
    ("the CPU-dispatch guard relaxed to a threshold", GENERATE_REL,
     [("if (cpu_rows != 0) {", "if (cpu_rows > 8) {")], "still refuses any CPU-served expert"),
    ("the CPU-dispatch guard skips the wave instead of refusing it", GENERATE_REL,
     [(CPU_GUARD, "if (cpu_rows < 0) continue;\n                " + CPU_GUARD)], "may not skip the wave"),
    ("the refusal line loses the route counts", GENERATE_REL,
     [("cpu_expert_entries=%lld device_expert_groups=%lld group_limit=%lld ", "cpu=%lld groups=%lld limit=%lld ")],
     "names the CPU entries it counted"),
    ("the witness loses the miss counts", GENERATE_REL,
     [("device_expert_groups=%llu misses_without_group=%llu misses_without_alias=%llu ", "device_expert_groups=%llu ")],
     "records the route the lane ran and every count on it"),
    ("the start-up proof that the route covers the wave weakened", GENERATE_REL,
     [(ROUTE_PROOF, "wave_group_bound < 0) {")], "proves the built window's group capacity covers the wave"),
    ("the wave's groups no longer checked against the table limit", GENERATE_REL,
     [("wave_group_bound > (int64_t) strata::core::kMaxPcieGroups ||", "wave_group_bound > (int64_t) 4096 ||")],
     "fit the dispatch's tables"),
    ("the route the verifier runs no longer proved at start-up", GENERATE_REL,
     [("vf[0].expert_route_mode() != 1 || route_experts < 1 ||", "route_experts < 1 ||")],
     "really runs the route the lane stated"),
    ("the start-up route refusal given another boundary's name", GENERATE_REL,
     [("fatal(\"sampled-MTP expert route group capacity\");", "fatal(\"sampled-MTP batch window row capacity\");")],
     "its own named boundary"),
    ("the board's wave dropped from the host replay", TEST_REL,
     [("the_wave_that_refused_on_the_board();", "// dropped")], "the host test runs the board's 4-row wave"),
    ("the 1..8 rows over 1..4 owners sweep dropped from the host replay", TEST_REL,
     [("every_wave_shape_reaches_the_device();", "// dropped")], "1..8 rows over 1..4 owners"),
    ("the unreachable-blob replay dropped from the host replay", TEST_REL,
     [("a_blob_without_a_device_alias_is_named_as_one();", "// dropped")], "a blob the device cannot reach"),
    ("the host replay no longer reading the dispatch's own structures", TEST_REL,
     [("#include \"strata/core/expert_source.hpp\"", "#include <cstdint>")],
     "reads the dispatch's own plan structure"),
    ("the host replay dropped from the engine's test battery", CMAKE_REL,
     [("add_test(NAME orin_expert_route_test COMMAND orin_expert_route_test)", "# (orin_expert_route_test not registered)")],
     "registered in the engine's test battery"),
    ("the lane's window rows duplicated as a literal", GENERATE_REL,
     [("const int mtp_window_rows = strata::program::orin_shared_mtp_cuda::Adapter::kWaveRows;",
       "const int mtp_window_rows = 8;")], "the adapter's one wave-row constant"),
    ("the adapter's wave rows widened", ADAPTER_REL,
     [("static constexpr int kWaveRows = (int) sampled::kOwnerWaveRows * (int) Pool::slot_count;",
       "static constexpr int kWaveRows = 16;")], "one wave's rows are named once in the adapter"),
]


def stage(root):
    for rel in STAGED:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, target)
    guard = root / "tools" / GUARD.name
    guard.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(GUARD, guard)
    return guard


def run(guard):
    return subprocess.run([sys.executable, str(guard)], capture_output=True, text=True, timeout=120)


def main():
    if not GUARD.is_file():
        print("check_orin_sampled_mtp_expert_route_negative: skip (the guard is not in this tree)")
        return 77
    problems = 0
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        guard = stage(root)
        base = run(guard)
        if base.returncode != 0:
            print(f"FAIL: the unmutated copy does not pass the guard:\n{base.stdout}{base.stderr}")
            return 1
        print("clean: the staged copy passes the guard")
        copies = {rel: root / rel for rel in STAGED}
        for name, rel, pairs, expect in MUTATIONS:
            target = copies[rel]
            src = target.read_text(encoding="utf-8")
            bad = [(old, src.count(old)) for old, _ in pairs if src.count(old) != 1]
            if bad:
                print(f"FAIL: mutation {name!r} targets the wrong number of places ({bad}) - the source moved")
                problems += 1
                continue
            text = src
            for old, new in pairs:
                text = text.replace(old, new, 1)
            target.write_text(text, encoding="utf-8")
            r = run(guard)
            out = r.stdout + r.stderr
            if r.returncode == 0:
                print(f"MISSED: {name} - the guard passed a source that has it")
                problems += 1
            elif expect not in out:
                print(f"UNCALLED: {name} - the guard failed but did not name it (looked for {expect!r}):\n{out[:1600]}")
                problems += 1
            else:
                print(f"caught: {name}")
            target.write_text(src, encoding="utf-8")
    if problems:
        print(f"\ncheck_orin_sampled_mtp_expert_route_negative: {problems} problem(s)")
        return 1
    print(f"check_orin_sampled_mtp_expert_route_negative: all {len(MUTATIONS)} route mutations caught and named")
    print("host-only: these are staged source defects read by a source check, not runs of the engine")
    return 0


if __name__ == "__main__":
    sys.exit(main())
