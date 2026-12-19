#!/usr/bin/env python3
"""check_mem_admission_block_compile_negative.py - every defect the admission cases are supposed to catch.

tools/check_mem_admission_block_compile.py compiles the production admission code out of src/program/generate.cpp and
runs it at figures a case states, including the three cases that price the sampled-MTP lane (--orin-shared-mtp-batch).
A case that would pass with the code broken is not a case, so this file stages each defect in a copy of the two things
the guard reads - src/program/generate.cpp and the engine headers it compiles against - and requires the guard to name
it.  Nothing here is built by CMake or run on a device.

Mutations, each one something a board run would pay for:
  1  the batch lane prices ONE owner-private MTP K/V state instead of four (the four-slot lane would start with three
     owners' draft states unpriced and be stopped later by the card, not by admission)
  2  the batch lane charged under the serialized drafter's line name, so a report cannot tell the two lanes apart
  3  the drafter's state priced over the whole context instead of the drafter's own window ring (the batch lane's upper
     bound becomes the pool's whole per-conversation length, four times over)
  4  the four owner MTP pinned staging reserves left off the ledger
  5  the four owner MTP compute/head reserves left off the ledger
  6  those reserves priced once instead of once per owner
  7  the batch flag dropped from the admission condition, so a sampled-MTP start is admitted as a serialized one
  8  the serialized drafter's ring expression replaced, so the two lanes' prices are indistinguishable

Exit 0 when the unmutated copy passes and every mutation is caught and named.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GUARD = ROOT / "tools" / "check_mem_admission_block_compile.py"
GENERATE_REL = "engine/src/program/generate.cpp"

MUTATIONS = [
    ("the batch lane prices one owner-private MTP state instead of four",
     GENERATE_REL,
     "const uint64_t copies = o.orin_shared_mtp_batch ? 4ull : (uint64_t) priced;",
     "const uint64_t copies = 1ull;",
     "case 21"),
    ("the batch lane charged under the serialized drafter's line name",
     GENERATE_REL,
     'add(o.orin_shared_mtp_batch ? "four owner-private MTP K/V states (upper bound)" :',
     'add(false ? "four owner-private MTP K/V states (upper bound)" :',
     "case 20"),
    ("the drafter's state priced over the whole context instead of its window ring",
     GENERATE_REL,
     "o.mtp_window + 4 * std::min(o.spec, (int) strata::kernels::kVerifyNarrowT) + 64 : 0",
     "o.max_context : 0",
     "case 20"),
    ("the four owner MTP pinned staging reserves left off the ledger",
     GENERATE_REL,
     'add("four owner MTP pinned staging reserves", 0, 4ull * (64ull << 20), 0, false);',
     ";",
     "case 20"),
    ("the four owner MTP compute/head reserves left off the ledger",
     GENERATE_REL,
     'add("four owner MTP compute/head reserves (conservative)", sat_mul(reserve_mib << 20, 4), 0, 0, false);',
     ";",
     "case 21"),
    ("the drafter reserves priced once instead of once per owner",
     GENERATE_REL,
     "sat_mul(reserve_mib << 20, 4)",
     "reserve_mib << 20",
     "case 21"),
    ("the batch flag dropped from the admission condition",
     GENERATE_REL,
     "if (o.spec > 0 && !o.orin_probe() && (!o.orin_shared_kv || o.orin_shared_mtp_batch)) {",
     "if (o.spec > 0 && !o.orin_probe() && (!o.orin_shared_kv)) {",
     "case 20"),
    ("the serialized drafter's ring expression replaced, so the two lanes' prices look alike",
     GENERATE_REL,
     ": (strata::core::qsa_kv_resident() > 0 ? strata::core::qsa_kv_resident() : -1);",
     ": (int64_t) 0;",
     "case 22"),
]


def stage_tree(td: Path) -> Path:
    """Only what the guard reads: the guard itself, generate.cpp, and the headers it compiles against."""
    root = td / "tree"
    (root / "tools").mkdir(parents=True)
    shutil.copy2(GUARD, root / "tools" / GUARD.name)
    (root / "engine" / "src" / "program").mkdir(parents=True)
    shutil.copy2(ROOT / "engine" / "src" / "program" / "generate.cpp", root / GENERATE_REL)
    shutil.copytree(ROOT / "engine" / "include", root / "engine" / "include")
    shutil.copytree(ROOT / "engine" / "cmake", root / "engine" / "cmake") if (ROOT / "engine" / "cmake").is_dir() else None
    return root


def run_guard(root: Path):
    r = subprocess.run([sys.executable, "-B", str(root / "tools" / GUARD.name)],
                       capture_output=True, text=True, timeout=1800)
    return r.returncode, r.stdout + r.stderr


def main() -> int:
    problems = 0
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        base = stage_tree(td)
        rc, out = run_guard(base)
        if rc != 0:
            print(f"FAIL: the unmutated copy does not pass:\n{out[:4000]}")
            return 1
        print(f"ok  unmutated: {out.strip().splitlines()[-1]}")

        for i, (name, rel, old, new, expect) in enumerate(MUTATIONS, start=1):
            td2 = td / f"m{i}"
            td2.mkdir()
            root = stage_tree(td2)
            target = root / rel
            src = target.read_text(encoding="utf-8")
            if src.count(old) < 1:
                print(f"FAIL [{name}]: the mutation target is not in {rel} - the mutation is stale")
                problems += 1
                continue
            target.write_text(src.replace(old, new, 1), encoding="utf-8")
            rc, out2 = run_guard(root)
            if rc == 0:
                print(f"FAIL [{name}]: the guard passed a tree with this defect in it")
                problems += 1
                continue
            lines = [ln for ln in out2.splitlines() if ln.startswith("FAIL") or "problem" in ln]
            named = any(expect in ln for ln in lines)
            if not named:
                print(f"FAIL [{name}]: the guard refused, but not where this defect shows ({expect!r} absent):")
                print("\n".join(lines[:6]))
                problems += 1
                continue
            print(f"caught [{name}]: " + lines[0])

    if problems:
        print(f"check_mem_admission_block_compile_negative: {problems} mutation(s) not caught")
        return 1
    print(f"check_mem_admission_block_compile_negative: all {len(MUTATIONS)} admission mutations caught and named")
    return 0


if __name__ == "__main__":
    sys.exit(main())
