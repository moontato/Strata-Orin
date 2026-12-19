#!/usr/bin/env python3
"""check_orin_sampled_mtp_wave_capacity_negative.py - every defect the wave-capacity rules are supposed to catch.

tools/check_orin_sampled_mtp_wave_capacity.py reads one wave's row count, the verifier window built to hold it, and the
price of that window out of the source.  A rule that never fires is not a rule, so this file stages each defect in a
copy of the files the guard reads and requires the guard to name it.  The staged tree holds only what the guard reads.
Nothing here is built or run.

Mutations, each one something a board run would pay for:
 1  the board's defect: the batch verifier built at the serial lane's 2-token window again
 2  the engine's window constant replaced by a literal 2 (window and price decided separately)
 3  the window priced at 2 rows while it is built at 8
 4  the per-slot commit entry priced as `2 + 2` again
 5  the start-up proof that the built window holds one wave dropped
 6  the proof no longer using the cap stage_batch applies
 7  the proof no longer checking that every shared owner became a batch slot
 8  the plan cap computed a second time instead of from the shared constant
 9  the adapter's pre-wave row check dropped (the refusal goes back to the verifier's internal one)
10  the adapter's window capacity ignoring this build's kernel width
11  the row report losing its window counts
12  the wave widened to 16 rows - wider than the narrow window the kernels are built for
13  the rows per owner widened to 3
14  the shared verifier's row rule relaxed so a window can hold more rows than it was built for
15  stage_batch no longer capped by this build's kernel width
16  init_slots sizing each slot's commit entry independently of the window
17  the narrow window width widened from 8 rows
18  every lane widened to the sampled-MTP window (the serial lane's default changed)
19  the batch layout capture bound raised alongside the window
20  the replay of the board's 2-row refusal dropped from the host test
21  the mixed accepted/rejected full-wave replay dropped from the battery
22  the uneven owner completion replay dropped from the battery
23  the row and window replay dropped from the host test battery

Exit 0 when the unmutated copy passes and every mutation is caught and named.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GUARD = ROOT / "tools" / "check_orin_sampled_mtp_wave_capacity.py"
GENERATE_REL = "engine/src/program/generate.cpp"
ADAPTER_REL = "engine/include/strata/program/orin_shared_mtp_cuda.hpp"
PLAN_REL = "engine/include/strata/core/sampled_mtp_batch.hpp"
VERIFY_REL = "engine/src/core/verify.cpp"
BATCH_ROWS_REL = "engine/include/strata/core/batch_rows.hpp"
LIMITS_REL = "engine/include/strata/kernels/window_limits.hpp"
TEST_REL = "engine/tests/core/sampled_mtp_batch_test.cpp"
CMAKE_REL = "engine/CMakeLists.txt"
STAGED = (GENERATE_REL, ADAPTER_REL, PLAN_REL, VERIFY_REL, BATCH_ROWS_REL, LIMITS_REL, TEST_REL, CMAKE_REL)

PROOF_BLOCK = (
    "                    // The window a wave runs in, proved against the wave it is asked to hold, before any owner "
    "is served.\n"
    "                    // A build whose kernels hold fewer rows than one wave is refused here, not in the middle of "
    "a step.\n"
    "                    if (vf[0].max_t() != mtp_window_rows ||\n"
    "                        std::min(vf[0].max_t(), (int) strata::kernels::kVerifyMaxT) < mtp_window_rows ||\n"
    "                        vf[0].n_slots() != (int) Pool::slot_count) {\n"
    "                        std::fprintf(stderr, \"strata: sampled-MTP batch window cannot hold one wave's rows: \"\n"
    "                                             \"window_max_t=%d kernel_window_max=%d wave_rows=%d owners=%d\\n\",\n"
    "                                     vf[0].max_t(), (int) strata::kernels::kVerifyMaxT, mtp_window_rows, "
    "vf[0].n_slots());\n"
    "                        fatal(\"sampled-MTP batch window row capacity\");\n"
    "                    }\n"
)

MUTATIONS = [
    ("the batch verifier built at the serial lane's 2-token window again (the board's defect)",
     GENERATE_REL,
     "vf[0].init(wt,g,*owners[0],vh,head,mtp_window_rows,err)",
     "vf[0].init(wt,g,*owners[0],vh,head,2,err)",
     "must be built at the wave's row count"),
    ("the window constant replaced by a literal 2",
     GENERATE_REL,
     "const int mtp_window_rows = strata::program::orin_shared_mtp_cuda::Adapter::kWaveRows;",
     "const int mtp_window_rows = 2;",
     "the engine's window must be the adapter's wave row count"),
    ("the window priced at 2 rows while it is built at 8",
     GENERATE_REL,
     "const int window_rows = o.orin_shared_mtp_batch && b == 0 ? mtp_window_rows : 2;",
     "const int window_rows = 2;",
     "prices its window at the wave's rows"),
    ("the per-slot commit entry priced as 2 + 2 again",
     GENERATE_REL,
     "const int64_t cb = 2 + (int64_t) mtp_window_rows;",
     "const int64_t cb = 2 + 2;",
     "priced as 2 + the window's rows"),
    ("the start-up proof that the built window holds one wave dropped",
     GENERATE_REL,
     PROOF_BLOCK,
     "",
     "must prove the window it built against the wave"),
    ("the proof no longer using the cap stage_batch applies",
     GENERATE_REL,
     "std::min(vf[0].max_t(), (int) strata::kernels::kVerifyMaxT) < mtp_window_rows ||",
     "vf[0].max_t() < mtp_window_rows ||",
     "the same cap stage_batch uses"),
    ("the proof no longer checking every shared owner became a batch slot",
     GENERATE_REL,
     "vf[0].n_slots() != (int) Pool::slot_count) {",
     "vf[0].max_t() > 0) {",
     "every shared owner was registered as a batch slot"),
    ("the batch layout capture bound raised alongside the window",
     GENERATE_REL,
     "vf[0].set_batch_graph_limit(16);",
     "vf[0].set_batch_graph_limit(64);",
     "the batch layout capture bound is unchanged"),
    ("the wave's plan cap computed a second time instead of from the shared constant",
     ADAPTER_REL,
     "make_plan(inputs.data(), inputs.size(), vocab_, (size_t) kWaveRows,",
     "make_plan(inputs.data(), inputs.size(), vocab_, 2 * Pool::slot_count,",
     "must not be a second copy of the arithmetic"),
    ("the adapter's pre-wave row check dropped",
     ADAPTER_REL,
     "        if ((int) plan.rows.size() > window_row_capacity())\n"
     "            return refuse(\"adapter: wave rows exceed the batch window\", rows_detail(plan));\n",
     "",
     "refused before the rows are asked for"),
    ("the adapter's window capacity ignoring this build's kernel width",
     ADAPTER_REL,
     "return std::min(verifier_.max_t(), (int) strata::kernels::kVerifyMaxT);",
     "return verifier_.max_t();",
     "capped by this build's kernel window"),
    ("the row report losing the window's counts",
     ADAPTER_REL,
     '" window_rows=" + std::to_string(window_row_capacity()) +',
     '" x=" +',
     "the row report must carry this count"),
    ("the wave widened to 16 rows - wider than the narrow window",
     ADAPTER_REL,
     "static_assert(kWaveRows == 8,",
     "static_assert(kWaveRows == 16,",
     "must be pinned to two per shared owner"),
    ("the rows one owner may submit widened to 3",
     PLAN_REL,
     "inline constexpr uint32_t kOwnerWaveRows = 2;",
     "inline constexpr uint32_t kOwnerWaveRows = 3;",
     "one wave's rows per owner must be a named 2"),
    ("the wave cap widened past the owners it serves",
     PLAN_REL,
     "inline constexpr size_t wave_row_capacity(size_t owners) { return (size_t) kOwnerWaveRows * owners; }",
     "inline constexpr size_t wave_row_capacity(size_t owners) { return (size_t) kOwnerWaveRows * owners * 2; }",
     "owners x kOwnerWaveRows"),
    ("the shared verifier's row rule relaxed",
     BATCH_ROWS_REL,
     "if (S < 1 || S > max_t || hbase < 0 ||",
     "if (S < 1 || hbase < 0 ||",
     "refuse a window wider than it holds"),
    ("stage_batch no longer capped by this build's kernel width",
     VERIFY_REL,
     "batch_rows_error(rows, S, pos, (int) slots_.size(), std::min(max_t_, kVerifyMaxT), hbase,",
     "batch_rows_error(rows, S, pos, (int) slots_.size(), max_t_, hbase,",
     "must still cap a window at this build's kernel width"),
    ("init_slots sizing each slot's commit entry independently of the window",
     VERIFY_REL,
     "const int64_t S = (int64_t) slots.size(), CB = 2 + max_t_;",
     "const int64_t S = (int64_t) slots.size(), CB = 4;",
     "size each slot's commit entry from the window"),
    ("the narrow window width widened from 8 rows",
     LIMITS_REL,
     "inline constexpr int kVerifyNarrowT = 8;",
     "inline constexpr int kVerifyNarrowT = 16;",
     "the narrow window width a wave must fit is unchanged"),
    ("every lane widened to the sampled-MTP window",
     GENERATE_REL,
     "const int window_rows = o.orin_shared_mtp_batch && b == 0 ? mtp_window_rows : 2;",
     "const int window_rows = mtp_window_rows;",
     "the serial lane keeps 2"),
    ("the replay of the board's 2-row refusal dropped from the host test",
     TEST_REL,
     "std::min(2, strata::kernels::kWindowMaxT)",
     "std::min(8, strata::kernels::kWindowMaxT)",
     "the board's refusal under the 2-row window"),
    ("the full-wave mixed accepted/rejected draft replay dropped from the battery",
     TEST_REL,
     "    full_wave_with_mixed_accepted_and_rejected_drafts();\n",
     "",
     "define full_wave_with_mixed_accepted_and_rejected_drafts and call it"),
    ("the uneven owner completion replay dropped from the battery",
     TEST_REL,
     "    uneven_owner_completion_in_one_wave();\n",
     "",
     "define uneven_owner_completion_in_one_wave and call it"),
    ("the row and window replay dropped from the host test battery",
     CMAKE_REL,
     "  add_executable(sampled_mtp_batch_test tests/core/sampled_mtp_batch_test.cpp)\n",
     "",
     "must run with the host tests"),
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
        print("check_orin_sampled_mtp_wave_capacity_negative: skip (the guard is not in this tree)")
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
        for name, rel, old, new, expect in MUTATIONS:
            target = copies[rel]
            src = target.read_text(encoding="utf-8")
            if src.count(old) != 1:
                print(f"FAIL: mutation {name!r} targets {src.count(old)} places, expected 1 - the source moved")
                problems += 1
                continue
            target.write_text(src.replace(old, new, 1), encoding="utf-8")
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
        print(f"\ncheck_orin_sampled_mtp_wave_capacity_negative: {problems} problem(s)")
        return 1
    print(f"check_orin_sampled_mtp_wave_capacity_negative: all {len(MUTATIONS)} capacity mutations caught and named")
    print("host-only: these are staged source defects read by a source check, not runs of the engine")
    return 0


if __name__ == "__main__":
    sys.exit(main())
