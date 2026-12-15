#!/usr/bin/env python3
"""check_uma_reserve_single_count.py's own teeth: the arithmetic and the one-observation pair must be guarded.

Twenty-six mutations of copies of the three files the guard reads. They cover the header's max/overlap/rounding rules,
the unequal CUDA/host aperture gap, the unobserved and nonbinding budgets, the armed cap, integrated-device detection,
strict refusal, first-sizing raw fallback, both reserve/floor re-reads, the sizing's reserve, the unchanged HIP path,
and the Orin probe's three single-count keep-free figures. Each mutation has to make the positive guard fail; the
repository is not touched. Exit 0 when all twenty-six are caught.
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
    ("the sizing's whole reserve counted as overlap-free on top of the floor", HDR,
     "s.overlap_bytes = already_protected < reserve_asked ? already_protected : reserve_asked;", "s.overlap_bytes = 0;"),
    ("the reserve kept in full even where the floor already keeps it", HDR,
     "s.remaining_bytes = reserve_asked > already_protected ? reserve_asked - already_protected : 0;",
     "s.remaining_bytes = reserve_asked;"),
    ("the two keep-free figures summed instead of maxed", HDR,
     "s.floor_bytes = already_protected > reserve_asked ? already_protected : reserve_asked;",
     "s.floor_bytes = already_protected + reserve_asked;"),
    ("a partial MiB of overlap rounded up, charging the pool again", HDR,
     "const uint64_t keep = s.remaining_bytes >> 20;",
     "const uint64_t keep = (s.remaining_bytes + (1ull << 20) - 1) >> 20;"),
    ("the unobserved pair gives credit for a floor that was not read", HDR,
     "b.reserve_mib = shared_floor_reserve_mib(reserve_asked_mib, 0);\n    return b;",
     "b.reserve_mib = shared_floor_reserve_mib(reserve_asked_mib, 1);\n    return b;"),
    ("a nonbinding observation keeps a floor discount it did not take", HDR,
     "b.reserve_mib = shared_floor_reserve_mib(reserve_asked_mib, 0);\n        return b;",
     "b.reserve_mib = shared_floor_reserve_mib(reserve_asked_mib, 1);\n        return b;"),
    ("uma_cap_free_bytes taking the larger figure instead of the smaller", HDR,
     "return gpu_free < room ? gpu_free : room;", "return gpu_free > room ? gpu_free : room;"),
    ("the CUDA/host aperture gap is mistaken for reserve already applied", HDR,
     "const SharedFloor sf = shared_floor_once(desktop_reserve, asked << 20);",
     "const SharedFloor sf = shared_floor_once(device_free - capped, asked << 20);"),
    ("the initial cap block credits the raw-to-cap gap as reserve overlap", GEN,
     "strata::core::shared_floor_once(reserve, (uint64_t) o.vram_reserve_mib << 20);",
     "strata::core::shared_floor_once((uint64_t) free_b - capped, (uint64_t) o.vram_reserve_mib << 20);"),
    ("the cap lowers the figure but records nothing", GEN,
     "shared_floor_taken = sf.taken_bytes;", "shared_floor_taken = 0;"),
    ("the cap's paired raw fallback is not marked as the figure it owns", GEN,
     "cb.owns_free_figure = true;", "cb.owns_free_figure = false;"),
    ("the first sizing ignores an unread fallback and keeps the earlier capped figure", GEN,
     "if (cb0.owns_free_figure) free_b = (size_t) cb0.s.free_bytes;",
     "if (cb0.observed) free_b = (size_t) cb0.s.free_bytes;"),
    ("an unread re-read carries a floor credit from its earlier observation", GEN,
     """            cb.s = strata::core::shared_cache_budget_unobserved((uint64_t) raw, (int64_t) o.vram_reserve_mib);
            shared_floor_taken = 0;
            if (rd == SharedRead::Failed""",
     """            cb.s = strata::core::shared_cache_budget_unobserved((uint64_t) raw, (int64_t) o.vram_reserve_mib);
            if (rd == SharedRead::Failed"""),
    ("the cap never arms later sizings to re-read the same board", GEN,
     "shared_cap_armed = true;\n                    const uint64_t reserve =",
     "shared_cap_armed = false;\n                    const uint64_t reserve ="),
    ("the integrated attribute is read but no longer rules out a discrete card", GEN,
     "if (!integrated) { (void) cudaGetLastError(); why_out = \"the device does not report itself integrated\"; return SharedRead::NotIntegrated; }",
     "if (false) { (void) cudaGetLastError(); why_out = \"the device does not report itself integrated\"; return SharedRead::NotIntegrated; }"),
    ("strict mode no longer refuses an unread shared-RAM observation", GEN,
     "if (rd == SharedRead::Failed && adm == strata::core::admission::Mode::Strict) {",
     "if (rd == SharedRead::Failed && false) {"),
    ("a sizing no longer takes its free figure and reserve from cache_budget", GEN,
     "const CacheBudget cb0 = cache_budget(shared_cap_armed);", "const CacheBudget cb0{};"),
    ("a freshly read free figure is priced against an older reserve", GEN,
     "auto_cache_slots((int64_t) free_b, reserve_now, blob, min_slots",
     "auto_cache_slots((int64_t) free_b, reserve, blob, min_slots"),
    ("the reserve-lowering adaptation charges the floor twice again", GEN,
     "if (fit_mib >= kSmallReserveMib) {\n                const int r = (int) std::min<int64_t>(fit_mib, o.vram_reserve_mib);\n"
     "                // the NEW reserve, less the part the shared floor already keeps: r replaces the ask, it is not a second\n"
     "                // claim on the pool the cap lowered (shared_floor_reserve_mib is the same rule as everywhere else here)\n"
     "                const int64_t keep_r = strata::core::shared_floor_reserve_mib((int64_t) r, shared_floor_taken);",
     "if (fit_mib >= kSmallReserveMib) {\n                const int r = (int) std::min<int64_t>(fit_mib, o.vram_reserve_mib);\n"
     "                // the NEW reserve, less the part the shared floor already keeps: r replaces the ask, it is not a second\n"
     "                // claim on the pool the cap lowered (shared_floor_reserve_mib is the same rule as everywhere else here)\n"
     "                const int64_t keep_r = (int64_t) r;"),
    ("the fixed-size no-loan check uses the reserve from a different reading", GEN,
     "const CacheBudget cb = cache_budget();   // the same reading - and the same floor - the shared-cache sizing uses",
     "const CacheBudget cb{};   // no paired board observation"),
    ("a re-read prices against a constant instead of the device's current figure", GEN,
     "const size_t raw = (shared_cap_armed || need_free_figure) ? strata::core::device_free_bytes() : 0;",
     "const size_t raw = 0;"),
    ("the CUDA one-observation rule leaks into the HIP-only block", GEN,
     "free_b = (size_t) room;\n                }\n            } else {\n                (void) cudaGetLastError();\n            }\n        }\n#endif\n#if defined(__linux__) && !defined(STRATA_USE_HIP)",
     "free_b = (size_t) room; // cache_budget\n                }\n            } else {\n                (void) cudaGetLastError();\n            }\n        }\n#endif\n#if defined(__linux__) && !defined(STRATA_USE_HIP)"),
    ("the Orin probe's ask_admission no longer raises facts.reserve to the full VRAM reserve", GEN,
     "facts.reserve = std::max(facts.reserve, (uint64_t) o.vram_reserve_mib << 20);\n", ""),
    ("the four-slot probe's memory lambda prices f.reserve alone, dropping the probe floor", GEN,
     "            const uint64_t reserve = std::max(floor, f.reserve);\n"
     "            if (sample || extra || !f.ok || !f.unified || !two::has_room(f.ram_available, f.device_free, reserve, extra))",
     "            const uint64_t reserve = f.reserve;\n"
     "            if (sample || extra || !f.ok || !f.unified || !two::has_room(f.ram_available, f.device_free, reserve, extra))"),
    ("the two-owner probe's memory lambda counts the reserve twice (floor plus f.reserve)", GEN,
     "            const uint64_t reserve = std::max(floor, f.reserve);\n"
     "            std::fprintf(stderr, \"strata: two-owner memory %s:",
     "            const uint64_t reserve = floor + f.reserve;\n"
     "            std::fprintf(stderr, \"strata: two-owner memory %s:"),
    ("the four-slot probe loses its keep-free floor line", GEN,
     "        const uint64_t floor = (uint64_t) o.vram_reserve_mib << 20;\n"
     "        auto memory = [&](const char* point, uint64_t extra, Facts* sample = nullptr) {",
     "        auto memory = [&](const char* point, uint64_t extra, Facts* sample = nullptr) {"),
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
