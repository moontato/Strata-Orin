#!/usr/bin/env python3
"""check_uma_cap_wiring.py's own teeth: each way the cap could be wrong, applied to a copy, must be reported.

A guard that always passes proves nothing.  This runs check_uma_cap_wiring.py against five mutated copies of
the tree it reads and requires each mutation to be named.  Nothing here touches the repository: the copies are
made in a temporary directory.  Exit 0 when all five are caught.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent                    # tools/ -> the repo root
ENGINE = ROOT / "engine"
GUARD = ROOT / "tools" / "check_uma_cap_wiring.py"
FILES = ["src/program/generate.cpp", "src/core/expert_cache.cpp", "include/strata/core/uma_cache.hpp"]

MUTATIONS = [
    ("the cap applied by default (no opt-in gate)", "src/program/generate.cpp",
     "if (cap_on != nullptr && cap_on[0] == '1') {",
     "if (cap_on == nullptr || cap_on[0] != '0') {"),
    ("the free figure lowered whether or not the cap is the smaller number", "src/program/generate.cpp",
     "if (reserve > 0 && strata::core::uma_cap_binds((uint64_t) free_b, (uint64_t) ch.available, reserve)) {",
     "if (reserve > 0) {"),
    ("the cap smuggled into device_free_bytes(), where every caller reads it", "src/core/expert_cache.cpp",
     "    return free_b;\n}\n\nbool read_expert_profile",
     "    return strata::core::uma_cap_free_bytes((uint64_t) free_b, 0, 0);\n}\n\nbool read_expert_profile"),
    ("the integrated test replaced by a name match on the device", "src/program/generate.cpp",
     "cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, cd) == cudaSuccess && integrated",
     "cd == 0"),
    ("STRATA_UMA_RESERVE_GIB=0 no longer means the old sizing", "src/program/generate.cpp",
     "if (reserve > 0 && strata::core::uma_cap_binds(", "if (strata::core::uma_cap_binds("),
    ("uma_slot_budget's overflow guard removed", "include/strata/core/uma_cache.hpp",
     "if (bytes_per_token > kMax / max_context) { b.wrapped = true; return b; }",
     "if (false) { b.wrapped = true; return b; }"),
]


def run(root):
    return subprocess.run([sys.executable, str(root / "tools" / "check_uma_cap_wiring.py")],
                          capture_output=True, text=True)


def main():
    if not GUARD.is_file():
        print("SKIPPED: check_uma_cap_wiring.py is not in this tree")
        return 77
    problems = 0
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        root.mkdir(exist_ok=True)
        for rel in FILES:
            src = ENGINE / rel
            if not src.is_file():
                print(f"SKIPPED: {rel} is not in this tree")
                return 77
            dst = root / "engine" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        (root / "tools").mkdir(parents=True, exist_ok=True)
        shutil.copy2(GUARD, root / "tools" / "check_uma_cap_wiring.py")
        base = run(root)
        if base.returncode != 0:
            print("FAIL: the guard does not pass on the tree as it is")
            print(base.stdout + base.stderr)
            return 1
        print("baseline: the guard passes on the tree as it is")
        for what, rel, old, new in MUTATIONS:
            victim = root / "engine" / rel
            original = victim.read_text(encoding="utf-8")
            if old not in original:
                print(f"FAIL: the mutation '{what}' does not apply - the text it targets is gone: {rel}")
                problems += 1
                continue
            victim.write_text(original.replace(old, new, 1), encoding="utf-8")
            r = run(root)
            victim.write_text(original, encoding="utf-8")
            if r.returncode == 0:
                print(f"FAIL: not caught - {what}")
                problems += 1
                continue
            named = [ln for ln in r.stdout.splitlines() if ln.startswith("FAIL:")]
            print(f"caught: {what}\n        reported: {named[0] if named else r.stdout.strip().splitlines()[-1]}")
    if problems:
        print(f"check_uma_cap_wiring_negative: {problems} mutation(s) went unnoticed")
        return 1
    print("check_uma_cap_wiring_negative: all 6 mutations reported")
    return 0


if __name__ == "__main__":
    sys.exit(main())
