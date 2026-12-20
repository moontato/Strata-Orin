#!/usr/bin/env python3
"""check_orin_sampled_mtp_launch_environment_negative.py - the launch-environment guard, pointed at its own defects.

tools/check_orin_sampled_mtp_launch_environment.py reads the closed Orin profile's environment rule, the sampled-MTP
lane's own read of STRATA_MTP_WITNESS, the launcher that builds the engine's environment, and the host test that pins the
launch environment - and then compiles and runs the rule against the launcher's real environment.  A guard that only
notices a witness that was never admitted is worth little: the board failure of candidate 79925a4fc91 was the opposite,
an engine refusing a variable the harness legitimately set.  Each mutation below is staged in a copy of the files the
guard reads, and the guard must catch and name it.

 1  the witness admitted on every lane, not only the lane that reads it (the door widens to serial serving and the probes)
 2  the witness admitted for any value at all
 3  the one-argument rule the serial lane and the probes call starts admitting the witness
 4  the batch lane derived from --orin-shared-kv instead of --orin-shared-mtp-batch
 5  generate.cpp stops passing the lane it derived to the rule
 6  the adapter parses the witness loosely again (atoi: 1x and 2 turn it on)
 7  the launcher starts setting a STRATA_* override the profile refuses
 8  the launcher stops pinning the 8 GiB reserve the profile requires
 9  the host test stops requiring the serial lane to refuse the witness
10  the host test stops exercising the refused values
11  the host test's pinned launch environment drifts from the launcher's
12  the host test stops exercising the unrelated overrides it must leave refused
13  the host test is dropped from engine/CMakeLists.txt
14  the blanket STRATA_*/CUBLAS_* rejection removed alongside the witness rule

Exit 0 when the unmutated copy passes and every mutation is caught and named.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GUARD = ROOT / "tools" / "check_orin_sampled_mtp_launch_environment.py"
HEADER_REL = "engine/include/strata/program/orin_two_owner_probe.hpp"
GENERATE_REL = "engine/src/program/generate.cpp"
ADAPTER_REL = "engine/include/strata/program/orin_shared_mtp_cuda.hpp"
BOOTSTRAP_REL = "terminal/serve/server_parts/orin_shared_bootstrap.py"
TEST_REL = "engine/tests/program/orin_launch_environment_test.cpp"
CMAKE_REL = "engine/CMakeLists.txt"
STAGED = (HEADER_REL, GENERATE_REL, ADAPTER_REL, BOOTSTRAP_REL, TEST_REL, CMAKE_REL)

MUTATIONS = [
    ("witness admitted on every lane", HEADER_REL,
     'if (name == "STRATA_MTP_WITNESS") return sampled_mtp_lane && (value == "1" || value == "0");',
     'if (name == "STRATA_MTP_WITNESS") return value == "1" || value == "0";',
     "not admitted as (this lane asked for the batch lane)"),
    ("witness admitted for any value", HEADER_REL,
     'if (name == "STRATA_MTP_WITNESS") return sampled_mtp_lane && (value == "1" || value == "0");',
     'if (name == "STRATA_MTP_WITNESS") return sampled_mtp_lane && !value.empty();',
     "exactly 1 or 0"),
    ("the serial lane starts admitting the witness", HEADER_REL,
     "inline bool environment_entry_allowed(std::string_view entry) { return environment_entry_allowed(entry, false); }",
     "inline bool environment_entry_allowed(std::string_view entry) { return environment_entry_allowed(entry, true); }",
     "no longer passes no lane"),
    ("the batch lane derived from --orin-shared-kv", GENERATE_REL,
     'if (std::strcmp(argv[i], "--orin-shared-mtp-batch") == 0) sampled_mtp_lane = true;',
     'if (std::strcmp(argv[i], "--orin-shared-kv") == 0) sampled_mtp_lane = true;',
     "derived from --orin-shared-mtp-batch alone"),
    ("generate.cpp stops passing the lane", GENERATE_REL,
     "environment_entry_allowed(*e, sampled_mtp_lane)",
     "environment_entry_allowed(*e)",
     "does not pass the lane it derived"),
    ("the adapter parses the witness loosely again", ADAPTER_REL,
     "return v != nullptr && v[0] == '1' && v[1] == '\\0';",
     "return v != nullptr && std::atoi(v) != 0;",
     "not read as exactly 1"),
    ("the launcher sets an override the profile refuses", BOOTSTRAP_REL,
     "'STRATA_MEM_ADMIT': 'strict',",
     "'STRATA_SPEC_FIXED': '1', 'STRATA_MEM_ADMIT': 'strict',",
     "the closed profile admits exactly"),
    ("the launcher drops the reserve the profile requires", BOOTSTRAP_REL,
     "'STRATA_MEM_RESERVE_GIB': '8'",
     "'STRATA_MEM_RESERVE_GIB': '4'",
     "the closed profile admits exactly"),
    ("the host test drops the serial lane's refusal", TEST_REL,
     'expect(false, "STRATA_MTP_WITNESS=1", false, "the serial lane never constructs the sampled-MTP adapter");',
     'expect(true, "STRATA_MTP_WITNESS=1", false, "the serial lane never constructs the sampled-MTP adapter");',
     "require the serial serving lane to refuse"),
    ("the host test drops the refused values", TEST_REL,
     '"STRATA_MTP_WITNESS=2", "STRATA_MTP_WITNESS=10", "STRATA_MTP_WITNESS=01",',
     '"STRATA_MTP_WITNESS=10", "STRATA_MTP_WITNESS=01",',
     "value validation is not exercised"),
    ("the host test's diagnostic launch list drifts from the launcher's", TEST_REL,
     '    "STRATA_MEM_RESERVE_GIB=8",\n    "LD_LIBRARY_PATH=/usr/local/cuda-13.2/targets/sbsa-linux/lib",\n'
     '    "STRATA_MTP_WITNESS=1",',
     '    "LD_LIBRARY_PATH=/usr/local/cuda-13.2/targets/sbsa-linux/lib",\n    "STRATA_MTP_WITNESS=1",',
     "its diagnostic launch list names"),
    ("the host test stops exercising the unrelated overrides", TEST_REL,
     '"STRATA_SPEC_FIXED=1", "STRATA_ADAPT_OVERLAP=1", "STRATA_LOGITS_DUMP=1",',
     '"STRATA_ADAPT_OVERLAP=1", "STRATA_LOGITS_DUMP=1",',
     "STRATA_SPEC_FIXED is not exercised"),
    ("the host test dropped from CMake", CMAKE_REL,
     "  add_executable(orin_launch_environment_test tests/program/orin_launch_environment_test.cpp)\n"
     "  target_include_directories(orin_launch_environment_test PRIVATE include)\n"
     "  add_test(NAME orin_launch_environment_test COMMAND orin_launch_environment_test)\n",
     "",
     "not registered"),
    ("the blanket STRATA_* rejection removed", HEADER_REL,
     'if (name.substr(0, 7) == "STRATA_" || name.substr(0, 7) == "CUBLAS_") return false;',
     'if (name == "STRATA_SPEC_FIXED") return false;',
     "blanket STRATA_*/CUBLAS_* rejection is gone"),
]


def run_guard(root):
    return subprocess.run([sys.executable, "-B", str(GUARD), "--root", str(root)],
                          capture_output=True, text=True, timeout=900)


def prepare(root):
    for rel in STAGED:
        source = ROOT / rel
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())


def main():
    base = run_guard(ROOT)
    if base.returncode != 0:
        print("FAIL: the unmutated candidate does not pass its own launch-environment guard:\n"
              + base.stdout + base.stderr)
        return 1
    print("baseline: " + (base.stdout.strip().splitlines() or [""])[-1])
    problems = 0
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        prepare(root)
        # The staged tree holds only the files the guard reads; the guard's compiled half needs the engine include tree.
        shutil.copytree(ROOT / "engine" / "include", root / "engine" / "include", dirs_exist_ok=True)
        for name, rel, old, new, expect in MUTATIONS:
            target = root / rel
            src = target.read_text(encoding="utf-8")
            if src.count(old) != 1:
                print(f"FAIL: mutation {name!r} matches {src.count(old)} places, expected 1 - the source moved")
                problems += 1
                continue
            target.write_text(src.replace(old, new, 1), encoding="utf-8")
            r = run_guard(root)
            out = r.stdout + r.stderr
            if r.returncode == 0:
                print(f"MISSED: {name} - the guard passed a source that has it")
                problems += 1
            elif expect not in out:
                print(f"UNCALLED: {name} - the guard refused but did not name it (looked for {expect!r}):\n{out[:1200]}")
                problems += 1
            else:
                print(f"caught: {name}")
            target.write_text(src, encoding="utf-8")
    if problems:
        print(f"\ncheck_orin_sampled_mtp_launch_environment_negative: {problems} problem(s)")
        return 1
    print(f"check_orin_sampled_mtp_launch_environment_negative: all {len(MUTATIONS)} launch-environment mutations "
          "caught and named")
    print("host-only: the guard compiles and runs the closed profile's rule against the launcher's real environment; "
          "these mutations are staged in copies of the files it reads. No GPU, no engine, no CUDA build.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
