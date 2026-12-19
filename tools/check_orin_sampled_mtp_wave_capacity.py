#!/usr/bin/env python3
"""check_orin_sampled_mtp_wave_capacity.py - one wave's rows, one window, one price.

The Orin run of candidate 4aeced3a7 got further than any earlier candidate: two owners' prompts finished, a decode
wave launched, and the verifier refused inside its own layout check -

    strata: sampled-MTP batch refusal: protocol=pump: decode wave refusal
        backend=adapter: verifier rows refused
        reason=verify: batch rows out of range (init_slots)

The reason is a disagreement between two numbers that were written down separately.  The wave plan was built under a
cap of `2 * Pool::slot_count` = 8 rows (every owner's current token plus its draft), the verifier window was built at
start-up with `max_t = 2` (the serial lane's window), and the price of that window was computed with `cb = 2 + 2`.  The
board's log carries both halves of it - `strata verify: window up to 2 tokens` and `strata verify: batch windows of up
to 4 sequences` - and the witness shows the largest window that ever ran (`max_rows=2`).  The rules below are read out
of the source, on a machine with no CUDA toolkit:

  1  the rows one owner may put in one wave is one named number (2), and the wave's cap is that number times the
     owners (8), declared once and used by every caller of the row limit;
  2  the adapter's window cap, the engine's `Verifier::init` window, and the pricing of that window all read the same
     constant - a plan the window cannot run is refused as a plan, not run and refused inside the verifier;
  3  the engine proves the built window against the wave it must hold before it serves anyone, with counts;
  4  the shared verifier's own rule (a window holds at most `min(max_t_, kVerifyMaxT)` rows, `init_slots` sizes each
     slot's commit entry as `2 + max_t_`) and the narrow window width (8) are unchanged: nothing was widened to make
     this fit, the lane simply asked for the window its wave needs;
  5  the serial shared-KV lane keeps the 2-token window it has always had, and the batch layout capture bound (16) is
     unchanged;
  6  the host test that replays the board's wave - the refused layout under the old capacity, the accepted layout
     under the new one, one to four owners, mixed accepted and rejected drafts, and uneven owner completion - is in
     the host test battery.

Exit 0 when all hold; exit 77 (skip) when the files these rules span are not in this tree.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GENERATE = ROOT / "engine" / "src" / "program" / "generate.cpp"
ADAPTER = ROOT / "engine" / "include" / "strata" / "program" / "orin_shared_mtp_cuda.hpp"
PLAN = ROOT / "engine" / "include" / "strata" / "core" / "sampled_mtp_batch.hpp"
VERIFY = ROOT / "engine" / "src" / "core" / "verify.cpp"
BATCH_ROWS = ROOT / "engine" / "include" / "strata" / "core" / "batch_rows.hpp"
WINDOW_LIMITS = ROOT / "engine" / "include" / "strata" / "kernels" / "window_limits.hpp"
TEST = ROOT / "engine" / "tests" / "core" / "sampled_mtp_batch_test.cpp"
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


def forbidden(text, needle, why, where=""):
    found = text.count(needle)
    if found:
        fail(f"{why}: {needle!r} appears {found} time(s){(' in ' + where) if where else ''}")


def at_least(text, needle, least, why, where=""):
    found = text.count(needle)
    if found < least:
        fail(f"{why}: expected at least {least} copy of {needle!r}{(' in ' + where) if where else ''}, found {found}")


def ordered(text, first, second, why, where=""):
    a, b = text.find(first), text.find(second)
    if a < 0 or b < 0:
        fail(f"{why}: one of {first!r} / {second!r} is missing{(' in ' + where) if where else ''}")
        return
    if a > b:
        fail(f"{why}: {first!r} must come before {second!r}{(' in ' + where) if where else ''}")


def main():
    missing = [str(p.relative_to(ROOT)) for p in (GENERATE, ADAPTER, PLAN, VERIFY, BATCH_ROWS, WINDOW_LIMITS, TEST, CMAKE)
               if not p.is_file()]
    if missing:
        print("check_orin_sampled_mtp_wave_capacity: skip (not in this tree: " + ", ".join(missing) + ")")
        return 77

    plan, adapter, generate = read(PLAN), read(ADAPTER), read(GENERATE)
    verify, batch_rows, limits = read(VERIFY), read(BATCH_ROWS), read(WINDOW_LIMITS)
    test, cmake = read(TEST), read(CMAKE)

    # 1  the rows per owner, and the wave's cap, are one number in the host contract.
    require(plan, "inline constexpr uint32_t kOwnerWaveRows = 2;",
            "one wave's rows per owner must be a named 2 (current token plus draft)")
    require(plan, "inline constexpr size_t wave_row_capacity(size_t owners) { return (size_t) kOwnerWaveRows * owners; }",
            "the wave's row cap must be owners x kOwnerWaveRows", where=plan_name(PLAN))

    # 2  the adapter: the same constant for its plan cap, its window check, and its report.
    require(adapter, "static constexpr int kWaveRows = (int) sampled::kOwnerWaveRows * (int) Pool::slot_count;",
            "the adapter's wave row count must come from the host contract", where=plan_name(ADAPTER))
    require(adapter, 'static_assert(kWaveRows == 8,',
            "a sampled-MTP wave's rows must be pinned to two per shared owner", where=plan_name(ADAPTER))
    require(adapter, "static_assert(kWaveRows <= (int) strata::kernels::kVerifyNarrowT,",
            "a wave must fit the narrow window the engine's kernels are built for", where=plan_name(ADAPTER))
    require(adapter, "make_plan(inputs.data(), inputs.size(), vocab_, (size_t) kWaveRows,",
            "the decode wave's plan must be built under the window's own row count", where=plan_name(ADAPTER))
    forbidden(adapter, "make_plan(inputs.data(), inputs.size(), vocab_, 2 * Pool::slot_count,",
              "the plan cap must not be a second copy of the arithmetic", where=plan_name(ADAPTER))
    cap_at = require(adapter, "int window_row_capacity() const {",
                     "the adapter must be able to read the window it will be asked to run", where=plan_name(ADAPTER))
    if "std::min(verifier_.max_t(), (int) strata::kernels::kVerifyMaxT)" not in adapter[cap_at:cap_at + 400]:
        fail("the adapter's window capacity must be the built window capped by this build's kernel window")
    require(adapter, 'if ((int) plan.rows.size() > window_row_capacity())',
            "a wave wider than the window must be refused before the rows are asked for", where=plan_name(ADAPTER))
    require(adapter, 'refuse("adapter: wave rows exceed the batch window", rows_detail(plan))',
            "the refusal must name the rows it asked for and the window that has to hold them",
            where=plan_name(ADAPTER))
    ordered(adapter, 'if ((int) plan.rows.size() > window_row_capacity())', 'run_rows_(slots_.data()',
            "the row capacity check must precede the verifier call", where=plan_name(ADAPTER))
    require(adapter, 'refuse("adapter: verifier rows refused",\n                   rows_detail(plan) + " | " + ledger_report(grew));',
            "a refused row launch must report the wave's rows and every owner's ledger", where=plan_name(ADAPTER))
    for field in ('rows=', 'window_rows=', 'owner_rows=', 'verifier_max_t=', 'kernel_window_max='):
        at_least(adapter, field, 1, "the row report must carry this count", where=plan_name(ADAPTER))

    # 3  the engine: one window, one price, and a start-up proof of both.
    require(generate, "const int mtp_window_rows = strata::program::orin_shared_mtp_cuda::Adapter::kWaveRows;",
            "the engine's window must be the adapter's wave row count", where=plan_name(GENERATE))
    require(generate, "const int window_rows = o.orin_shared_mtp_batch && b == 0 ? mtp_window_rows : 2;",
            "the sampled-MTP lane prices its window at the wave's rows; the serial lane keeps 2", where=plan_name(GENERATE))
    require(generate, "price_serial_init(wt, g, *owners[b], vh, head, window_rows, vf_bytes[b], err)",
            "the priced verifier must be the window the lane will build", where=plan_name(GENERATE))
    require(generate, "const int64_t cb = 2 + (int64_t) mtp_window_rows;",
            "the per-slot commit entry must be priced as 2 + the window's rows", where=plan_name(GENERATE))
    forbidden(generate, "cb = 2 + 2;", "the slot commit entry price must not be a hard-coded 2 again", plan_name(GENERATE))
    require(generate, "vf[0].init(wt,g,*owners[0],vh,head,mtp_window_rows,err)",
            "the batch verifier's window must be built at the wave's row count", where=plan_name(GENERATE))
    forbidden(generate, "vf[0].init(wt,g,*owners[0],vh,head,2,err)",
              "the batch verifier must not be built at the serial lane's 2-token window", plan_name(GENERATE))
    require(generate, "vf[0].max_t() != mtp_window_rows",
            "the engine must prove the window it built against the wave it must hold", where=plan_name(GENERATE))
    require(generate, "std::min(vf[0].max_t(), (int) strata::kernels::kVerifyMaxT) < mtp_window_rows",
            "the proof must use the same cap stage_batch uses", where=plan_name(GENERATE))
    require(generate, "vf[0].n_slots() != (int) Pool::slot_count",
            "the proof must check every shared owner was registered as a batch slot", where=plan_name(GENERATE))
    require(generate, 'fatal("sampled-MTP batch window row capacity")',
            "a window too small for one wave must stop the start, not a decode step", where=plan_name(GENERATE))
    require(generate, "vf[0].set_batch_graph_limit(16);",
            "the batch layout capture bound is unchanged by this correction", where=plan_name(GENERATE))

    # 4  the shared verifier's rule and the narrow width are untouched: this lane asked for the window its wave needs,
    #    it did not relax what a window may hold.
    require(batch_rows, "if (S < 1 || S > max_t || hbase < 0 ||",
            "the batch row rule must still refuse a window wider than it holds", where=plan_name(BATCH_ROWS))
    require(verify, "std::min(max_t_, kVerifyMaxT)",
            "stage_batch must still cap a window at this build's kernel width", where=plan_name(VERIFY))
    require(verify, "const int64_t S = (int64_t) slots.size(), CB = 2 + max_t_;",
            "init_slots must size each slot's commit entry from the window it was built with", where=plan_name(VERIFY))
    require(limits, "inline constexpr int kVerifyNarrowT = 8;",
            "the narrow window width a wave must fit is unchanged", where=plan_name(WINDOW_LIMITS))

    # 5  the host replay of the board's wave, in the battery.
    require(cmake, "add_executable(sampled_mtp_batch_test tests/core/sampled_mtp_batch_test.cpp)",
            "the row and window replay must run with the host tests", where=plan_name(CMAKE))
    for name in ("wave_rows_match_the_batch_window_the_engine_builds",
                 "one_to_four_owners_each_take_their_own_rows",
                 "maximum_speculative_wave_against_the_window_rule",
                 "uneven_owner_completion_in_one_wave",
                 "full_wave_with_mixed_accepted_and_rejected_drafts"):
        require(test, name, f"the replay must define {name} and call it", count=2, where=plan_name(TEST))
    require(test, "CHECK(wave_row_capacity(4) == 8);", "the wave cap must be pinned at 8 rows", where=plan_name(TEST))
    require(test, "CHECK(wave_row_capacity(4) == (size_t) strata::kernels::kVerifyNarrowT);",
            "the wave cap must be pinned to the narrow window", where=plan_name(TEST))
    at_least(test, "std::min(2, strata::kernels::kWindowMaxT)", 1,
             "the replay must show the board's refusal under the 2-row window", where=plan_name(TEST))
    at_least(test, '"verify: batch rows out of range (init_slots)"', 1,
             "the replay must name the board's refusal", where=plan_name(TEST))
    at_least(test, "std::min(8, strata::kernels::kWindowMaxT)", 1,
             "the replay must show the same wave accepted by the 8-row window", where=plan_name(TEST))

    if problems:
        print(f"check_orin_sampled_mtp_wave_capacity: {problems} rule(s) broken")
        return 1
    print("check_orin_sampled_mtp_wave_capacity: one wave is two rows per owner (8 for four owners); the plan cap, the "
          "verifier window the engine builds, and the price of that window read the same constant; the built window is "
          "proved against the wave before anyone is served; a wave wider than the window is refused as a plan with "
          "rows=..., window_rows=..., owner_rows=...; the shared verifier's row rule, its kernel width cap and the "
          "narrow 8-row window are unchanged; the serial lane keeps its 2-token window")
    print("host-only: nothing was compiled with CUDA, no GPU ran and no token was sampled - these are the numbers the "
          "engine and adapter compare, not proof that a wave runs")
    return 0


def plan_name(path):
    return str(path.relative_to(ROOT))


if __name__ == "__main__":
    sys.exit(main())
