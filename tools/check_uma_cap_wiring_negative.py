#!/usr/bin/env python3
"""check_uma_cap_wiring.py's own teeth: each way the cap could be wrong, applied to a copy, must be reported.

A guard that always passes proves nothing.  This runs check_uma_cap_wiring.py against a mutated copy of the tree it
reads for each way the cap and its one-observation pairing could be wrong, and requires each mutation to be named.  Nothing here touches the repository: the copies are
made in a temporary directory.  Exit 0 when all fifteen are caught.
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
    ("the integrated test read but never used to decide", "src/program/generate.cpp",
     'if (!integrated) { (void) cudaGetLastError(); why_out = "the device does not report itself integrated"; return SharedRead::NotIntegrated; }',
     'if (false) { (void) cudaGetLastError(); why_out = "the device does not report itself integrated"; return SharedRead::NotIntegrated; }'),
    ("a sizing whose board could not be read still keeps the earlier reading's floor credit", "src/program/generate.cpp",
     """            cb.s = strata::core::shared_cache_budget_unobserved((uint64_t) raw, (int64_t) o.vram_reserve_mib);
            shared_floor_taken = 0;""",
     """            cb.s = strata::core::shared_cache_budget_unobserved((uint64_t) raw, (int64_t) o.vram_reserve_mib);"""),
    ("strict mode no longer consulted where the board is unreadable", "src/program/generate.cpp",
     "if (rd == SharedRead::Failed && adm == strata::core::admission::Mode::Strict) {",
     "if (rd == SharedRead::Failed && false) {"),
    ("a re-read stops recording what its own observation took", "src/program/generate.cpp",
     "        shared_floor_taken = cb.s.taken_bytes;   // re-observed every time: a cap that binds nothing here takes nothing",
     "        // (the floor recorded at the arming stands for every later sizing)"),
    ("a sizing prices a fresh reading against the reserve computed earlier", "src/program/generate.cpp",
     "auto_cache_slots((int64_t) free_b, reserve_now, blob, min_slots",
     "auto_cache_slots((int64_t) free_b, reserve, blob, min_slots"),
    ("a strict refusal no longer stops the sizing that saw it", "src/program/generate.cpp",
     "                if (cb.refused) return 1;\n                const size_t fb = (size_t) cb.s.free_bytes;",
     "                const size_t fb = (size_t) cb.s.free_bytes;"),
    ("the free figure and the reserve split into two separate readings again", "src/program/generate.cpp",
     "    auto cache_budget = [&](bool need_free_figure = true) -> CacheBudget {",
     "    auto cache_free_bytes = [&]() -> size_t { return strata::core::device_free_bytes(); };\n"
     "    auto cache_budget = [&](bool need_free_figure = true) -> CacheBudget {"),
    ("the uncapped first sizing adds a device-memory re-read to the old default path", "src/program/generate.cpp",
     "const size_t raw = (shared_cap_armed || need_free_figure) ? strata::core::device_free_bytes() : 0;",
     "const size_t raw = strata::core::device_free_bytes();"),
    ("an armed cap no longer owns the raw fallback when its sizing re-read fails", "src/program/generate.cpp",
     "cb.owns_free_figure = true;",
     "cb.owns_free_figure = false;"),
    ("the first sizing keeps the cap block's stale capped figure after its re-read fails", "src/program/generate.cpp",
     "if (cb0.owns_free_figure) free_b = (size_t) cb0.s.free_bytes;",
     "if (cb0.observed) free_b = (size_t) cb0.s.free_bytes;"),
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
    print(f"check_uma_cap_wiring_negative: all {len(MUTATIONS)} mutations reported")
    return 0


if __name__ == "__main__":
    sys.exit(main())
