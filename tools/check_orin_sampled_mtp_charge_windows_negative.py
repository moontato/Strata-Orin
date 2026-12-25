#!/usr/bin/env python3
"""check_orin_sampled_mtp_charge_windows_negative.py - every defect the charge-window rules are supposed to catch.

tools/check_orin_sampled_mtp_charge_windows.py reads the four-slot probe's accounting out of the source.  A rule that
never fires is not a rule, so this file stages each accounting defect in a copy of the files the guard reads and
requires the guard to name it.  The staged tree holds only what the guard reads: the probe source, the two headers that
hold the allowance and the pool capacity, and the guard itself.  Nothing here is built or run.

Mutations, each one something a board run would pay for:
  1  the board's defect: the private window measured from the pre-execution read to the read after the owner-private
     MTP states, which charges those states twice (the Orin's "backend allowance exceeded at private")
  2  the private window ending at the read taken after the MTP allocations instead of before them
  3  the MTP states charged from the pre-execution read rather than over their own bracket
  4  the backend work that finishes after the MTP allocations left uncharged
  5  the private window's boundary never assigned, so the charge spans the MTP allocations
  6  the conserved backend allowance widened from 4 x 256 MiB to 8 x 256 MiB
  7  the shared pool's physical capacity widened from 1048576 cells
  8  the total spend guard against execution_budget dropped for the host
  9  execution_budget no longer pricing the conserved backend allowance
 10  the owner-private MTP states left uncharged altogether
 11  the private phase re-priced upwards, so the window correction hides a wider budget
 12  the shared pool widened to 294912 cells per conversation
 13  the per-phase backend allowance widened from 256 MiB to 320 MiB
 14  the C++ test that replays the board's readings dropped from the host test battery

Exit 0 when the unmutated copy passes and every mutation is caught and named.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GUARD = ROOT / "tools" / "check_orin_sampled_mtp_charge_windows.py"
GENERATE_REL = "engine/src/program/generate.cpp"
TWO_OWNER_REL = "engine/include/strata/program/orin_two_owner_probe.hpp"
POOL_REL = "engine/include/strata/core/orin_shared_kv_pool.hpp"
CMAKE_REL = "engine/CMakeLists.txt"

MUTATIONS = [
    ("the private window measured from the pre-execution read to the read after the MTP states (the board's defect)",
     GENERATE_REL,
     '            charge("private", 0, start, private_state_done, private_budget);\n',
     '            charge("private", 0, start, prior, private_budget);\n',
     "the two private windows are"),
    ("the private window ending at the read taken after the MTP allocations",
     GENERATE_REL,
     'charge("private", 0, start, private_state_done, private_budget);',
     'charge("private", 0, start, mtp_state_done, private_budget);',
     "the two private windows are"),
    ("the owner-private MTP states charged from the pre-execution read",
     GENERATE_REL,
     'charge("owner-private MTP state", 0, before_mtp, after_mtp, load_budget);',
     'charge("owner-private MTP state", 0, start, after_mtp, load_budget);',
     "charged over before_mtp to after_mtp"),
    ("the backend work after the MTP allocations left uncharged",
     GENERATE_REL,
     '            charge("state after the owner-private MTP allocations", 0, mtp_state_done, prior, 0);\n',
     '',
     "must be charged"),
    ("the private window's boundary never assigned",
     GENERATE_REL,
     '            private_state_done = before_mtp;   // the private allocations are complete here; the MTP states are their own window\n',
     '',
     "the private window must end at the read taken before the MTP allocations"),
    ("the conserved backend allowance widened to 8 x 256 MiB",
     TWO_OWNER_REL,
     "inline constexpr uint64_t kTotalBackendAllowance = 4 * kBackendAllowance;",
     "inline constexpr uint64_t kTotalBackendAllowance = 8 * kBackendAllowance;",
     "the conserved pool must stay 4 x 256 MiB"),
    ("the shared pool widened to 1114112 physical cells",
     POOL_REL,
     "static constexpr uint32_t physical_cells = 1048576;",
     "static constexpr uint32_t physical_cells = 1114112;",
     "1048576 physical cells"),
    ("the host total spend guard dropped",
     GENERATE_REL,
     "        if (!two::within_spend(start.ram_available,after.ram_available,execution_budget) ||",
     "        if (false ||",
     "the host total must still be checked"),
    ("execution_budget no longer prices the backend allowance",
     GENERATE_REL,
     "mtp_owner_state_budget), backend.remaining));",
     "mtp_owner_state_budget));",
     "must price the owner-private MTP states and the backend allowance"),
    ("the owner-private MTP states left uncharged",
     GENERATE_REL,
     '            charge("owner-private MTP state", 0, before_mtp, after_mtp, load_budget);\n',
     '',
     "the MTP phase must be charged over before_mtp to after_mtp"),
    ("the private phase re-priced upwards",
     GENERATE_REL,
     "const uint64_t private_budget = host_budget + 3 * (ple_emb + rounded(ple_emb) + rounded(ple_scratch));",
     "const uint64_t private_budget = 2 * host_budget + 3 * (ple_emb + rounded(ple_emb) + rounded(ple_scratch));",
     "the private phase must stay priced as the qualified probe priced it"),
    ("the shared pool widened to 294912 cells per conversation",
     POOL_REL,
     "static constexpr uint32_t conversation_cells = 262144;",
     "static constexpr uint32_t conversation_cells = 294912;",
     "262144 cells per conversation"),
    ("the per-phase backend allowance widened to 320 MiB",
     TWO_OWNER_REL,
     "inline constexpr uint64_t kBackendAllowance = 256ull << 20;",
     "inline constexpr uint64_t kBackendAllowance = 320ull << 20;",
     "the phase allowance must stay 256 MiB"),
    ("the charge-window replay test dropped from the host test battery",
     CMAKE_REL,
     "  add_test(NAME orin_shared_mtp_private_window_test COMMAND orin_shared_mtp_private_window_test)\n",
     '',
     "the charge-window replay test must run with the host test battery"),
]


def stage(root):
    for rel in (GENERATE_REL, TWO_OWNER_REL, POOL_REL, CMAKE_REL):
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
        print("check_orin_sampled_mtp_charge_windows_negative: skip (the guard is not in this tree)")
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
        generate = root / GENERATE_REL
        two_owner = root / TWO_OWNER_REL
        pool = root / POOL_REL
        cmake = root / CMAKE_REL
        for name, rel, old, new, expect in MUTATIONS:
            target = {GENERATE_REL: generate, TWO_OWNER_REL: two_owner, POOL_REL: pool, CMAKE_REL: cmake}[rel]
            src = target.read_text(encoding="utf-8")
            if src.count(old) != 1:
                print(f"FAIL: mutation {name!r} targets {src.count(old)} places, expected 1 - the probe moved")
                problems += 1
                continue
            target.write_text(src.replace(old, new, 1), encoding="utf-8")
            r = run(guard)
            out = r.stdout + r.stderr
            if r.returncode == 0:
                print(f"MISSED: {name} - the guard passed a probe that has it")
                problems += 1
            elif expect not in out:
                print(f"UNCALLED: {name} - the guard failed but did not name it (looked for {expect!r}):\n{out[:1600]}")
                problems += 1
            else:
                print(f"caught: {name}")
            target.write_text(src, encoding="utf-8")
    if problems:
        print(f"\ncheck_orin_sampled_mtp_charge_windows_negative: {problems} problem(s)")
        return 1
    print(f"check_orin_sampled_mtp_charge_windows_negative: all {len(MUTATIONS)} accounting mutations caught and named")
    return 0


if __name__ == "__main__":
    sys.exit(main())
