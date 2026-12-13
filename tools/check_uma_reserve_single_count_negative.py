#!/usr/bin/env python3
"""check_uma_reserve_single_count.py's own teeth: each way the reserve accounting could go back to counting the
same floor twice, applied to a copy of the tree, must be reported.

Thirteen mutations.  Nine of them are the arithmetic or the bookkeeping (the header's max rule, its rounding, the cap
forgetting to record what it took, the re-read of the device escaping the cap); three are sites going back to the raw
reserve or the raw reading; one is the fix leaking into a HIP-only block that nothing here measured.  The repository is
not touched: the copies live in a temporary directory.  Exit 0 when all thirteen are caught.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "engine"
GUARD = ROOT / "tools" / "check_uma_reserve_single_count.py"
FILES = ["src/program/generate.cpp", "include/strata/core/uma_cache.hpp", "include/strata/core/auto_cache.hpp"]

GEN = "src/program/generate.cpp"
HDR = "include/strata/core/uma_cache.hpp"

MUTATIONS = [
    # ---- the header's rule ----
    ("the sizing's whole reserve counted as overlap-free on top of the floor", HDR,
     "s.overlap_bytes = already_taken < reserve_asked ? already_taken : reserve_asked;",
     "s.overlap_bytes = 0;"),
    ("the reserve kept in full even where the floor already keeps it", HDR,
     "s.remaining_bytes = reserve_asked > already_taken ? reserve_asked - already_taken : 0;",
     "s.remaining_bytes = reserve_asked;"),
    ("the two keep-free figures summed instead of maxed", HDR,
     "s.floor_bytes = already_taken > reserve_asked ? already_taken : reserve_asked;",
     "s.floor_bytes = already_taken + reserve_asked;"),
    ("a partial MiB of overlap rounded up, charging the pool again", HDR,
     "const uint64_t keep = s.remaining_bytes >> 20;",
     "const uint64_t keep = (s.remaining_bytes + (1ull << 20) - 1) >> 20;"),
    ("a negative reserve accepted (it becomes an enormous budget)", HDR,
     "const uint64_t asked = reserve_asked_mib > 0 ? (uint64_t) reserve_asked_mib : 0ull;",
     "const uint64_t asked = (uint64_t) reserve_asked_mib;"),
    ("uma_cap_free_bytes taking the larger figure instead of the smaller", HDR,
     "return gpu_free < room ? gpu_free : room;",
     "return gpu_free > room ? gpu_free : room;"),

    # ---- the cap block forgetting what it took ----
    ("the cap lowers the figure but records nothing, so the sizing deducts the reserve again", GEN,
     "shared_floor_taken = sf.taken_bytes;",
     "shared_floor_taken = 0;"),
    ("the cap block never activates the shared-floor helpers", GEN,
     "shared_cap_active = true;",
     "shared_cap_active = false;"),
    ("the integrated test dropped in the cap block: a discrete card gets a shared-RAM floor and a reduced reserve", GEN,
     "cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, cd) == cudaSuccess && integrated",
     "cd == 0"),

    # ---- the sizings ----
    ("the main cache sizing back to the raw reserve", GEN,
     "const int64_t reserve = ((reserve_mib_after_floor() + prefill_mib) << 20) + mtp_bind + pipe_first;",
     "const int64_t reserve = (((int64_t) o.vram_reserve_mib + prefill_mib) << 20) + mtp_bind + pipe_first;"),
    ("a per-layer sizing back to the raw reserve", GEN,
     "        const size_t room_keep = (size_t) reserve_mib_after_floor() << 20;\n        const size_t free_room = free_b > room_keep ? free_b - room_keep : 0;\n        const uint64_t max_b = (uint64_t) nibble_max_slot_bytes();",
     "        const size_t room_keep = (size_t) o.vram_reserve_mib << 20;\n        const size_t free_room = free_b > room_keep ? free_b - room_keep : 0;\n        const uint64_t max_b = (uint64_t) nibble_max_slot_bytes();"),
    ("a re-read of the device escaping the cap (it prices against bytes the floor already holds)", GEN,
     "        const size_t raw = strata::core::device_free_bytes();\n        if (!shared_cap_active) return raw;",
     "        const size_t raw = strata::core::device_free_bytes();\n        if (true) return raw;"),
    ("the fix applied inside the HIP-only block that nothing here measured", GEN,
     "        const int64_t own_mib = ((int64_t) strata::prefill::Prefill::bytes_needed_owned(g, ss, o.prefill_chunk, srcp != nullptr) >> 20) + 64;\n        const size_t fb = strata::core::device_free_bytes();\n        const int64_t room_mib = fb > cache_b ? (int64_t) ((fb - cache_b) >> 20) - o.vram_reserve_mib - (int64_t) (pipe_first >> 20) : 0;",
     "        const int64_t own_mib = ((int64_t) strata::prefill::Prefill::bytes_needed_owned(g, ss, o.prefill_chunk, srcp != nullptr) >> 20) + 64;\n        const size_t fb = cache_free_bytes();\n        const int64_t room_mib = fb > cache_b ? (int64_t) ((fb - cache_b) >> 20) - reserve_mib_after_floor() - (int64_t) (pipe_first >> 20) : 0;"),
]


def run(root):
    return subprocess.run([sys.executable, str(root / "tools" / "check_uma_reserve_single_count.py")],
                          capture_output=True, text=True)


def main():
    if not GUARD.is_file():
        print("SKIPPED: check_uma_reserve_single_count.py is not in this tree")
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
        shutil.copy2(GUARD, root / "tools" / "check_uma_reserve_single_count.py")
        base = run(root)
        if base.returncode != 0:
            print("FAIL: the guard does not pass on the tree as it is")
            print((base.stdout + base.stderr)[-4000:])
            return 1
        print("baseline: the guard passes on the tree as it is")
        for what, rel, old, new in MUTATIONS:
            victim = root / "engine" / rel
            original = victim.read_text(encoding="utf-8")
            if original.count(old) != 1:
                print(f"FAIL: the mutation '{what}' does not apply cleanly ({original.count(old)} matches): {rel}")
                problems += 1
                continue
            victim.write_text(original.replace(old, new, 1), encoding="utf-8")
            r = run(root)
            victim.write_text(original, encoding="utf-8")
            if r.returncode == 0:
                print(f"FAIL: not caught - {what}")
                problems += 1
                continue
            named = [ln for ln in (r.stdout + r.stderr).splitlines() if ln.startswith("FAIL:")]
            print(f"caught: {what}\n        reported: {named[0] if named else (r.stdout or r.stderr).strip().splitlines()[-1]}")
    if problems:
        print(f"check_uma_reserve_single_count_negative: {problems} mutation(s) went unnoticed")
        return 1
    print(f"check_uma_reserve_single_count_negative: all {len(MUTATIONS)} mutations caught")
    return 0


if __name__ == "__main__":
    sys.exit(main())
