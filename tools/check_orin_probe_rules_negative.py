#!/usr/bin/env python3
"""check_orin_probe_rules_negative.py - each mutation of the board probe that the rules are supposed to catch.

tools/check_orin_probe_rules.py reads the probe's source and compiles it as C++.  This file mutates a copy of the tree
and requires the rules to name every mutation: a rule that never fires is not a rule.

Mutations, each one a defect a board run would pay for:
  1  a counter read after cudaFreeHost(box)              - use-after-free of the mailbox page
  2  strata_cpu_pause() called from the kernel           - host inline assembly in device code
  3  a launch with no launch_ok() after it               - a failed launch reported as a clean handshake
  4  a cudaDeviceSynchronize whose return is dropped     - the numbers printed after it are about a device that never finished
  5  the host's bounded spin replaced by while (true)    - a lost handshake hangs the run
  6  cudaHostAllocMapped replaced by cudaHostAllocDefault- the mapping the doorbells sit on is gone
  7  the inconclusive case exiting 0                     - a probe that cannot see a missing barrier reports a pass
  8  a control variant made identical to production      - the control that must fail cannot fail

Exit 0 when every mutation is caught and named, and when the unmutated copy passes.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GUARD = ROOT / "tools" / "check_orin_probe_rules.py"
PROBE_REL = "tools/orin_device_probe.cu"

MUTATIONS = [
    ("a counter read after the mailbox page is released",
     "    (void) cudaFreeHost(box);                                    // nothing reads the mailbox after this line",
     "    (void) cudaFreeHost(box);\n    out.dev_timeouts = box->dev_timeouts;   // the defect: read after the free"),
    ("a host-only pause called from the kernel",
     "            __nanosleep(200);\n        }\n        if (timed_out) {",
     "            strata_cpu_pause();\n        }\n        if (timed_out) {"),
    ("a launch with no launch_ok() after it",
     "    if (!launch_ok(v.name)) out.launch_failed = true;",
     "    (void) 0;"),
    ("a cudaDeviceSynchronize whose return is thrown away",
     "    const cudaError_t se = cudaDeviceSynchronize();",
     "    cudaDeviceSynchronize();"),
    ("the host's bounded spin replaced by an unbounded one",
     "        for (unsigned long long s = 0; s < spin_limit; ++s) {\n            flag = v.host_barrier",
     "        while (true) {\n            flag = v.host_barrier"),
    ("the mapped host allocation without the mapping flag",
     "cudaHostAlloc(reinterpret_cast<void**>(&box), sizeof(Mailbox), cudaHostAllocMapped)",
     "cudaHostAlloc(reinterpret_cast<void**>(&box), sizeof(Mailbox), cudaHostAllocDefault)"),
    ("an inconclusive probe reporting a pass",
     "        if (exit_code == 0 && !conclusive) exit_code = 3;",
     "        if (exit_code == 0 && !conclusive) exit_code = 0;"),
    ("the no-kernel-fence control made identical to production",
     "{\"no-kernel-fence\", 0, 1,",
     "{\"no-kernel-fence\", 1, 1,"),
    ("the K/V growth sized by the probe's own arithmetic instead of the engine's header",
     "    rep.mapped_one = strata::core::kv_elastic_mapped_bytes(sh, cells_max, slots, fmt, gran, &wrapped);",
     "    rep.mapped_one = (unsigned long long) slots * sh.n_head_kv * sh.page_size * sh.head_dim * 2;   // the defect: a transcription"),
    ("a growth step that maps its region but never writes it",
     "                                     reinterpret_cast<unsigned*>(va + from), words, (unsigned) (12345 + cells), bad);",
     "                                     reinterpret_cast<unsigned*>(va + from), words, 12345u, bad);"),
    ("the growth plan allocated before it was priced against what the board can map",
     "            if (plan_map > cap_bytes) {",
     "            if (plan_map < 0) {   // the defect: an unsigned figure that can never refuse"),
    ("the pool's address range freed before its chunks were unmapped",
     "        for (size_t c = 0; c < handles.size(); ++c) {\n            (void) cuMemUnmap(at_of[c], size_of[c]);\n            (void) cuMemRelease(handles[c]);\n        }\n        (void) cuMemAddressFree(va, rep.reserve_one);",
     "        (void) cuMemAddressFree(va, rep.reserve_one);\n        for (size_t c = 0; c < handles.size(); ++c) {\n            (void) cuMemUnmap(at_of[c], size_of[c]);\n            (void) cuMemRelease(handles[c]);\n        }"),
]

EXPECTS = [
    "read after cudaFreeHost(box)",
    "which is host-only",
    "is not followed by launch_ok",
    "its return is not checked where it is made",
    "unbounded while",
    "not allocated with cudaHostAllocMapped",
    "inconclusive verdict no longer has its own exit code",
    "the variants are not the four expected ones",
    "computes pool sizes with",
    "no longer writes the region it just mapped",
    "does not check 'plan_map > cap_bytes' before it allocates anything",
    "no release loop in the order the CUDA rules require",
]


def run_guard(root: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(root / "tools" / "check_orin_probe_rules.py")],
                          capture_output=True, text=True, cwd=str(root))


def main() -> int:
    if not GUARD.is_file() or not (ROOT / PROBE_REL).is_file():
        print("SKIPPED: the probe or its rules are not in this tree")
        return 77
    problems = 0
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "tree"
        (root / "tools").mkdir(parents=True)
        shutil.copy2(GUARD, root / "tools" / "check_orin_probe_rules.py")
        shutil.copy2(ROOT / PROBE_REL, root / PROBE_REL)
        shutil.copytree(ROOT / "engine" / "include", root / "engine" / "include")

        base = run_guard(root)
        if base.returncode != 0:
            print("FAIL: the unmutated copy does not pass its own rules:\n" + (base.stdout + base.stderr)[:2500])
            return 1
        print("baseline: the unmutated copy passes (it compiles as C++ and keeps every rule)")

        probe = root / PROBE_REL
        src = probe.read_text(encoding="utf-8")
        for (name, old, new), expect in zip(MUTATIONS, EXPECTS):
            if src.count(old) != 1:
                print(f"FAIL: mutation {name!r} targets {src.count(old)} places, expected 1 - the probe moved")
                problems += 1
                continue
            probe.write_text(src.replace(old, new, 1), encoding="utf-8")
            r = run_guard(root)
            out = r.stdout + r.stderr
            if r.returncode == 0:
                print(f"MISSED: {name} - the rules passed a probe that has it")
                problems += 1
            elif expect not in out:
                print(f"UNCALLED: {name} - the rules failed but did not name it (looked for {expect!r}):\n{out[:1500]}")
                problems += 1
            else:
                print(f"caught: {name}")
            probe.write_text(src, encoding="utf-8")

    if problems:
        print(f"\ncheck_orin_probe_rules_negative: {problems} problem(s)")
        return 1
    print(f"check_orin_probe_rules_negative: all {len(MUTATIONS)} mutations caught and named")
    return 0


if __name__ == "__main__":
    sys.exit(main())
