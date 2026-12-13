#!/usr/bin/env python3
"""check_checkpoint_policy_block_compile.py's own teeth: each way the checkpoint retention policy could stop being what
its documentation says, applied to a copy of the tree in a temporary directory, must be reported.

Eleven mutations: the default flipped to adaptive; the adaptive branch switched off; the "nothing learned yet" gate
removed; `adaptive_victim`'s fallback to the plain rule removed; its newest-item exemption removed; its pinned exemption
removed; its two-target cap raised; its shallow floor dropped; the floor ignored in the record; the record firing
without deeper state held; and the documentation's untested-scope paragraph removed.  Six are caught by running the
sliced code, four by the guard's own rules, and the header ones by compiling and running the pure tests of the copy.
The repository is not touched.  Exit 0 when all eleven are caught.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "engine"
GUARD = ROOT / "tools" / "check_checkpoint_policy_block_compile.py"

FILES = ["src/program/generate.cpp",
         "include/strata/program/conv_cache.hpp",
         "include/strata/core/checkpoint_policy.hpp",
         "src/core/checkpoint_policy_test.cpp",
         "src/program/conv_cache_test.cpp",
         "CMakeLists.txt"]
DOCS = ["docs/CHECKPOINT_RETENTION.md"]

GEN = "src/program/generate.cpp"
CV = "include/strata/program/conv_cache.hpp"
CP = "include/strata/core/checkpoint_policy.hpp"

MUTATIONS = [
    ("the optional retention policy on by default", GEN,
     "bool checkpoint_policy_adaptive = false;", "bool checkpoint_policy_adaptive = true;"),
    ("the adaptive branch switched off, so the policy never runs", GEN,
     ": (ckpt_adaptive && !ckpt_learn.empty())", ": (false && !ckpt_learn.empty())"),
    ("the 'nothing learned yet' gate dropped", GEN,
     ": (ckpt_adaptive && !ckpt_learn.empty())", ": (ckpt_adaptive)"),
    ("the record fires without deeper state held than the resume", GEN,
     "if (deepest > resume && n - resume >= o.prompt_cache_every) {",
     "if (n - resume >= o.prompt_cache_every) {"),
    ("adaptive_victim no longer answers the plain rule when nothing was learned", CV,
     "if (targets == nullptr || n_targets == 0)\n        return eviction_victim(stamps, n, cap, tail, pinned);",
     "if (false)\n        return eviction_victim(stamps, n, cap, tail, pinned);"),
    ("the checkpoint just saved becomes a candidate", CV,
     "if ((pinned && pinned[i]) || i == newest) continue;", "if (pinned && pinned[i]) continue;"),
    ("a pinned shared prefix becomes a candidate", CV,
     "if ((pinned && pinned[i]) || i == newest) continue;", "if (i == newest) continue;"),
    ("a conversation keeps every position it ever learned", CP,
     "constexpr size_t kMaxTargets = 2;", "constexpr size_t kMaxTargets = 8;"),
    ("the shallow floor dropped", CP,
     "constexpr int64_t kMinTarget = 2048;", "constexpr int64_t kMinTarget = 0;"),
    ("the caller's floor ignored: a resume at 1,024 tokens becomes a target", CP,
     "const int64_t floor = min_target > 0 ? min_target : kMinTarget;", "const int64_t floor = 0;"),
    ("the documentation stops saying this was never measured on a board", "docs/CHECKPOINT_RETENTION.md",
     "No board, no model, no server.", "This policy is well understood."),
]


def run_guard(root):
    return subprocess.run([sys.executable, str(root / "tools" / "check_checkpoint_policy_block_compile.py")],
                          capture_output=True, text=True, env=dict(os.environ, CXX=os.environ.get("CXX", "g++")))


def run_pure_tests(root):
    """The copy's own pure tests: a header whose rule changed must fail the test that states the rule."""
    cxx = os.environ.get("CXX", "g++")
    inc = str(root / "engine" / "include")
    bad = []
    for name, rel in (("checkpoint_policy_test", "src/core/checkpoint_policy_test.cpp"),
                      ("conv_cache_test", "src/program/conv_cache_test.cpp")):
        src = root / "engine" / rel
        if not src.is_file():
            bad.append(f"{name}: its source is missing from the copy")
            continue
        exe = src.with_suffix("")
        r = subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", "-I" + inc, "-o", str(exe), str(src)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            bad.append(f"{name}: does not compile any more:\n{r.stderr[:800]}")
            continue
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        if run.returncode != 0:
            fails = [ln for ln in run.stdout.splitlines() if "FAIL" in ln]
            bad.append(f"{name}: fails - " + (fails[0] if fails else run.stdout[-300:]))
    return bad


def main():
    if not GUARD.is_file():
        print("SKIPPED: check_checkpoint_policy_block_compile.py is not in this tree")
        return 77
    cxx = os.environ.get("CXX", "g++")
    if subprocess.run([cxx, "--version"], capture_output=True).returncode != 0:
        print("SKIPPED: no C++ compiler (set CXX)")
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
        for rel in DOCS:
            src = ROOT / rel
            if not src.is_file():
                print(f"SKIPPED: {rel} is not in this tree")
                return 77
            dst = root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        (root / "tools").mkdir(parents=True, exist_ok=True)
        shutil.copy2(GUARD, root / "tools" / GUARD.name)

        base = run_guard(root)
        if base.returncode != 0:
            print("FAIL: the guard does not pass on the tree as it is")
            print((base.stdout + base.stderr)[-3000:])
            return 1
        pure = run_pure_tests(root)
        if pure:
            print("FAIL: the tree as it is does not pass its own pure tests:")
            for b in pure:
                print("  " + b)
            return 1
        print("baseline: the guard and both pure tests pass on the tree as it is")

        for what, rel, old, new in MUTATIONS:
            path = (root / rel) if rel.startswith("docs/") else (root / "engine" / rel)
            original = path.read_text(encoding="utf-8")
            if original.count(old) != 1:
                print(f"FAIL: the mutation '{what}' does not apply cleanly ({original.count(old)} matches): {rel}")
                problems += 1
                continue
            path.write_text(original.replace(old, new, 1), encoding="utf-8")
            g = run_guard(root)
            pure = run_pure_tests(root)
            out = g.stdout + g.stderr
            caught = g.returncode != 0 or bool(pure)
            path.write_text(original, encoding="utf-8")
            if not caught:
                print(f"FAIL: not caught - {what}")
                problems += 1
                continue
            named = [ln for ln in (out.splitlines() + pure) if ln.startswith("FAIL") or "fails -" in ln]
            print(f"caught: {what}\n        reported: {named[0][:170] if named else 'the pure tests failed'}")

        # the guard itself must not be quiet when the code it checks is gone
        gen = root / "engine" / GEN
        src = gen.read_text(encoding="utf-8")
        gone = src.replace("if (ckpt_adaptive && o.prompt_cache_every > 0 && o.prompt_cache > 1) {",
                           "if (false) {", 1)
        gen.write_text(gone, encoding="utf-8")
        g = run_guard(root)
        gen.write_text(src, encoding="utf-8")
        if g.returncode == 0:
            print("FAIL: deleting the record block left the guard silent")
            problems += 1
        else:
            print("caught: the record block deleted outright\n        reported: the guard says the code it checks is gone")

    if problems:
        print(f"check_checkpoint_policy_block_compile_negative: {problems} mutation(s) went unnoticed")
        return 1
    print(f"check_checkpoint_policy_block_compile_negative: all {len(MUTATIONS)} mutations caught")
    return 0


if __name__ == "__main__":
    sys.exit(main())
