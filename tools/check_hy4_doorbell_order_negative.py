#!/usr/bin/env python3
"""check_hy4_doorbell_order.py's own teeth: five ways the doorbell barriers could be wrong, each applied to a copy.

A guard that always passes proves nothing.  Each mutation is written into a copy of the headers in a temporary
directory (the repository is not touched), the guard is run against it, and the mutation must be named.  The
baseline must pass first.  Exit 0 when all five are caught, 77 when the guard or the headers are not here.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent                    # tools/ -> the repo root
ENGINE = ROOT / "engine"
GUARD = ROOT / "tools" / "check_hy4_doorbell_order.py"
OWN = "include/strata/hy4flash_gguf/own.hpp"
RELAX = "include/strata/platform/cpu_relax.hpp"

MUTATIONS = [
    ("the load barrier dropped", OWN,
     "    strata_load_fence();   // dmb ishld: what the device wrote before the flag is read after it\n", ""),
    ("the store barrier applied to every architecture, x86 included", OWN,
     "#else\n    __atomic_store_n(p, x, __ATOMIC_RELEASE);\n#endif\n}",
     "#else\n    strata_store_fence();\n    __atomic_store_n(p, x, __ATOMIC_RELEASE);\n#endif\n}"),
    ("a barrier written by hand instead of the shared one", OWN,
     "    strata_store_fence();", "    __asm__ __volatile__(\"dmb sy\" ::: \"memory\");"),
    ("the x86 branch rewritten (the objects would change at -O0)", OWN,
     "    return __atomic_load_n(p, __ATOMIC_ACQUIRE);",
     "    const T v = __atomic_load_n(p, __ATOMIC_ACQUIRE);\n    return v;"),
    ("the store barrier weakened from outer-shareable to inner-shareable", RELAX,
     'inline void strata_store_fence() { __asm__ __volatile__("dmb oshst" ::: "memory"); }',
     'inline void strata_store_fence() { __asm__ __volatile__("dmb ishst" ::: "memory"); }'),
]


def main():
    if not GUARD.is_file():
        print("SKIPPED: check_hy4_doorbell_order.py is not in this tree")
        return 77
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # The guard compares the tree it reads against the committed tree.  The copy is its own repository holding
        # the headers as they are here, committed: a run with no mutation is then a real "nothing changed" (the x86
        # streams compare equal), and every mutation below is an uncommitted change the guard must see.
        for rel in (OWN, RELAX):
            src = ENGINE / rel
            if not src.is_file():
                print(f"SKIPPED: {rel} is not in this tree")
                return 77
            dst = root / "engine" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        (root / "tools").mkdir(exist_ok=True)
        shutil.copy2(GUARD, root / "tools" / GUARD.name)
        for cmd in (["git", "init", "-q"], ["git", "add", "-A"],
                    ["git", "-c", "user.email=guard@local", "-c", "user.name=guard", "commit", "-q", "-m", "before"]):
            r = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
            if r.returncode != 0:
                print("SKIPPED: git is not usable for the copy:", r.stderr[-400:])
                return 77
        base = subprocess.run([sys.executable, str(root / "tools" / GUARD.name)], capture_output=True, text=True)
        if base.returncode != 0:
            print("FAIL: the guard does not pass on an unmutated copy")
            print(base.stdout[-2500:] + base.stderr[-1500:])
            return 1
        print("baseline: the guard passes on an unmutated copy (the x86 streams compare equal there too)")
        problems = 0
        for what, rel, old, new in MUTATIONS:
            victim = root / "engine" / rel
            original = victim.read_text(encoding="utf-8")
            if old not in original:
                print(f"FAIL: the mutation '{what}' does not apply - its target text is gone from {rel}")
                problems += 1
                continue
            victim.write_text(original.replace(old, new, 1), encoding="utf-8")
            r = subprocess.run([sys.executable, str(root / "tools" / GUARD.name)], capture_output=True, text=True)
            victim.write_text(original, encoding="utf-8")
            if r.returncode == 0:
                print(f"FAIL: not caught - {what}")
                problems += 1
                continue
            named = [ln for ln in r.stdout.splitlines() if ln.startswith("FAIL:")]
            print(f"caught: {what}")
            for ln in named[:3] or [r.stdout.strip().splitlines()[-1]]:
                print(f"        {ln}")
        if problems:
            print(f"check_hy4_doorbell_order_negative: {problems} mutation(s) went unnoticed")
            return 1
    print("check_hy4_doorbell_order_negative: all 5 mutations reported")
    return 0


if __name__ == "__main__":
    sys.exit(main())
