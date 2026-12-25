#!/usr/bin/env python3
"""check_orin_sampled_mtp_charge_windows.py - the four-slot probe charges each phase over its own reads.

The board's Orin run of candidate 533901b fail-stopped with "four-slot probe fatal: backend allowance exceeded at
private".  Nothing was over-budget: the probe measured the private PLE/host phase from the pre-execution read to the
read taken *after* the owner-private MTP states, and had already charged those MTP states as their own window, so
1,225,424,896 device bytes were spent twice against the conserved 1 GiB backend allowance (excess 1,181,757,440 over a
remaining 1,073,741,824).  The rules below are read out of the source, on a machine with no CUDA toolkit:

  1  the owner-private MTP states are bracketed by their own reads and charged over them;
  2  the private phase is bracketed by the read before the MTP allocations and the read before them, so it cannot
     contain a phase that was already charged;
  3  what the backend finishes after the MTP allocations is charged as its own window, so no span between the
     pre-execution read and the private phase's end is left uncharged;
  4  the non-sampled-MTP path charges the private phase exactly as the qualified probe always did;
  5  the total spend guard against execution_budget is still there for both host and device;
  6  the conserved backend allowance (4 x 256 MiB) and the shared pool's capacity (4 slots, 1048576 physical cells,
     262144 cells per conversation, 4 cells per block) are unchanged - this is a window correction, not a wider budget;
  7  every read a charge uses is taken before that charge, and no charge label repeats;
  8  the private phase is priced exactly as the qualified probe priced it, and the C++ test that replays the board's
     readings is registered with the host test battery.

Exit 0 when all hold; exit 77 (skip) when the probe source is not in this tree.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GENERATE = ROOT / "engine" / "src" / "program" / "generate.cpp"
TWO_OWNER = ROOT / "engine" / "include" / "strata" / "program" / "orin_two_owner_probe.hpp"
POOL = ROOT / "engine" / "include" / "strata" / "core" / "orin_shared_kv_pool.hpp"
CMAKE = ROOT / "engine" / "CMakeLists.txt"

problems = 0


def fail(message):
    global problems
    problems += 1
    print(f"FAIL: {message}")


def require(text, needle, why, *, count=1, where=None):
    found = text.count(needle)
    if found != count:
        fail(f"{why}: expected {count} copy of {needle!r}{' in ' + where if where else ''}, found {found}")
        return -1
    return text.index(needle)


def main():
    if not GENERATE.is_file():
        print("check_orin_sampled_mtp_charge_windows: skip (engine/src/program/generate.cpp not in this tree)")
        return 77
    text = GENERATE.read_text(encoding="utf-8")
    start_anchor = text.index("        const uint64_t execution_budget = sat_add(private_budget,")
    end_anchor = text.index("strata: four-slot ready:")
    probe = text[start_anchor:end_anchor]
    if 'o.orin_shared_mtp_batch' not in probe:
        fail("the four-slot probe region does not contain the sampled-MTP lane: the region was cut wrong")

    # 1: the owner-private MTP states are bracketed and charged over their own window.
    mtp_before = require(probe, 'memory("before owner-private MTP states", sat_add(load_budget, backend.remaining), &before_mtp)',
                         "the MTP phase must be gated and sampled before its allocations", where="the MTP lane")
    mtp_after = require(probe, 'memory("after owner-private MTP states", backend.remaining, &after_mtp)',
                        "the MTP phase must be sampled after its allocations with the remaining allowance", where="the MTP lane")
    mtp_charge = require(probe, 'charge("owner-private MTP state", 0, before_mtp, after_mtp, load_budget);',
                         "the MTP phase must be charged over before_mtp to after_mtp at load_budget", where="the MTP lane")
    if not (mtp_before < mtp_after < mtp_charge):
        fail("the MTP charge does not follow the two reads that bracket it")

    # 2: the private phase ends at the read taken before the MTP allocations.
    baseline_decl = require(probe, "Facts private_state_done, mtp_state_done;",
                            "both window boundaries must be declared where the charges can see them")
    private_assign = require(probe, "private_state_done = before_mtp;",
                             "the private window must end at the read taken before the MTP allocations")
    tail_assign = require(probe, "mtp_state_done = after_mtp;",
                          "the backend tail window must start at the read taken after the MTP allocations")
    if not (baseline_decl < mtp_before < private_assign < mtp_after < tail_assign):
        fail("the window boundaries are assigned in the wrong order relative to the MTP reads")
    private_charge = require(probe, 'charge("private", 0, start, private_state_done, private_budget);',
                             "the sampled-MTP private charge must run from the pre-execution read to private_state_done")
    if not (private_assign < private_charge):
        fail("the private charge uses private_state_done before it is assigned")

    # 3: the backend work that finishes after the MTP allocations is charged, priced at nothing.
    tail_charge = require(probe, 'charge("state after the owner-private MTP allocations", 0, mtp_state_done, prior, 0);',
                          "the span between the MTP allocations and the private phase's end must be charged")
    if not (tail_assign < tail_charge):
        fail("the backend tail charge uses mtp_state_done before it is assigned")

    # 4: the default path is untouched.
    legacy_charge = require(probe, 'charge("private", 0, start, prior, private_budget);   // the window the qualified probe has always used',
                            "the non-sampled-MTP path must keep the qualified private window")
    branch = require(probe, "if (o.orin_shared_mtp_batch) {\n            // Every phase is charged over the reads that bracket only its own allocations.",
                     "the sampled-MTP windows must sit in their own branch, with the reason written next to them")
    if not (branch < private_charge < tail_charge < legacy_charge):
        fail("the sampled-MTP charges and the default charge are not in the branch order the fix requires")

    # 5: the totals the fix must not weaken.
    require(probe, "within_spend(start.ram_available,after.ram_available,execution_budget)",
            "the host total must still be checked against execution_budget")
    require(probe, "within_spend(start.device_free,after.device_free,execution_budget)",
            "the device total must still be checked against execution_budget")
    require(probe, 'memory("after private PLE and host state", 0, &prior)', "the private phase's end read must remain")
    require(probe, 'memory("before execution", execution_budget, &start)', "the pre-execution ask must remain")

    # 6: the prices and the guards they are charged against.
    require(probe, "const uint64_t execution_budget = sat_add(private_budget,", "execution_budget must still price the private phase")
    require(probe, "mtp_owner_state_budget), backend.remaining)", "execution_budget must price the owner-private MTP states and the backend allowance once")
    guards = TWO_OWNER.read_text(encoding="utf-8")
    require(guards, "inline constexpr uint64_t kBackendAllowance = 256ull << 20;", "the phase allowance must stay 256 MiB")
    require(guards, "inline constexpr uint64_t kTotalBackendAllowance = 4 * kBackendAllowance;", "the conserved pool must stay 4 x 256 MiB")
    pool = POOL.read_text(encoding="utf-8")
    for needle, why in (("slot_count = 4;", "four slots"),
                        ("physical_cells = 1048576;", "1048576 physical cells"),
                        ("conversation_cells = 262144;", "262144 cells per conversation"),
                        ("block_cells = 4;", "4 cells per block")):
        require(pool, needle, f"the shared pool's capacity must stay at {why}")

    # 7: the prices the fix must not touch, and the test that replays the board's readings.
    require(text, "const uint64_t private_budget = host_budget + 3 * (ple_emb + rounded(ple_emb) + rounded(ple_scratch));",
            "the private phase must stay priced as the qualified probe priced it", where="the probe's budgets")
    if not CMAKE.is_file():
        fail("engine/CMakeLists.txt is missing, so the charge-window replay test cannot be registered")
    else:
        cmake = CMAKE.read_text(encoding="utf-8")
        require(cmake, "add_executable(orin_shared_mtp_private_window_test tests/program/orin_shared_mtp_private_window_test.cpp)",
                "the charge-window replay test must be built", where="engine/CMakeLists.txt")
        require(cmake, "add_test(NAME orin_shared_mtp_private_window_test COMMAND orin_shared_mtp_private_window_test)",
                "the charge-window replay test must run with the host test battery", where="engine/CMakeLists.txt")

    # 8: no label charged twice, and every charge follows the reads it names.
    labels = re.findall(r'charge\("([^"]+)"', probe)
    # "private" legitimately appears twice: one window per branch, and only one branch runs.  Every other label must
    # appear once, because a label charged twice spends the allowance twice.
    dupes = sorted({label for label in labels if labels.count(label) > 1 and label != "private"})
    if dupes:
        fail(f"charge labels repeat, which re-spends the allowance: {dupes}")
    if labels.count("private") != 2:
        fail(f"the private phase is charged {labels.count('private')} times; the sampled-MTP branch and the default "
             "branch each need exactly one window")
    windows = re.findall(r'charge\("private", 0, (\w+), (\w+), private_budget\);', probe)
    if {tuple(pair) for pair in windows} != {("start", "private_state_done"), ("start", "prior")}:
        fail(f"the two private windows are {windows}; they must be (start, private_state_done) for sampled MTP and "
             "(start, prior) for the default path")
    if len(labels) < 8:
        fail(f"the probe now charges only {len(labels)} phases; the four-slot probe charges private, MTP state, the backend tail, "
             "prefill, verifier/batch verifier and warmup per owner")
    for match in re.finditer(r'charge\\("([^"]+)", \\w+, (\\w+), (\\w+), ([\\w]+)\\);', probe):
        label, first, last, price = match.group(1), match.group(2), match.group(3), match.group(4)
        sample_first, sample_last = probe.find("&" + first + ")"), probe.find("&" + last + ")")
        if sample_last != -1 and sample_last > match.start():
            fail(f"charge(\"{label}\") uses the read {last!r} that is taken after it ({price} priced)")
        if sample_first != -1 and sample_first > match.start():
            fail(f"charge(\"{label}\") uses the read {first!r} that is taken after it ({price} priced)")
    # The only window allowed to end at `prior` is the default path's, and only inside its else-branch.
    for match in re.finditer(r'charge\\("private", 0, start, prior, private_budget\\);', probe):
        if "} else {" not in probe[max(0, match.start() - 400):match.start()]:
            fail("the private window measured from `start` to `prior` is used outside the non-sampled-MTP branch: "
                 "that span contains the owner-private MTP allocations")

    if problems:
        print(f"\ncheck_orin_sampled_mtp_charge_windows: {problems} problem(s)")
        return 1
    print(f"check_orin_sampled_mtp_charge_windows: {len(labels)} phases charged, each over the reads that bracket it; "
          "the private phase cannot re-measure the owner-private MTP states; the backend tail is priced; the totals "
          "guard, the private phase's price, the 4 x 256 MiB allowance and the 1048576-cell pool are unchanged; the "
          "replay test is registered with ctest")
    return 0


if __name__ == "__main__":
    sys.exit(main())
