#!/usr/bin/env python3
"""check_orin_serving_checkpoint_accounting_negative.py - every defect the checkpoint accounting rules catch.

tools/check_orin_serving_checkpoint_accounting.py reads the --orin-shared-kv serving lane's checkpoint accounting out
of the source.  A rule that never fires is not a rule, so this file stages each defect in a copy of the two files the
guard reads and requires the guard to name it.  The staged tree holds only what the guard reads: the serving source,
the CUDA adapter header, and the guard itself.  Nothing here is built or run.

Mutations, each one something a board run would pay for:
  1  the defect this change removes: the restore charged its copy against the startup allowance
  2  the restore priced the same copy with backend.remaining as the extra it needed
  3  checkpoint_reserve wrote err, so a checkpoint answer became a failstop
  4  checkpoint_reserve called fatal itself
  5  checkpoint_reserve asked the startup allowance for the room
  6  the restore stopped printing what it cost
  7  the restore measured only the host drop and called it the cost
  8  a restore the model side refused was accepted anyway
  9  a refused save printed the restore's wording, so the skip was lost
 10  the restore skipped the reserve question entirely
 11  the adapter restored without asking for the suffix pages' room
 12  a charge moved into the serving callbacks, where a per-request path would run it
 13  a startup charge deleted, so the change hid a wider startup budget
 14  checkpoint_reserve's outcome baked back into one fixed sentence for every caller
 15  the restore ended a request that had already restored, on a reading taken after it

Exit 0 when the unmutated copy passes and every mutation is caught and named.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GUARD = ROOT / "tools" / "check_orin_serving_checkpoint_accounting.py"
GENERATE_REL = "engine/src/program/generate.cpp"
ADAPTER_REL = "engine/include/strata/program/orin_shared_serve_cuda.hpp"

RESTORE_RETURN = ('                return true;\n            };\n'
                  '            serving_cuda::Adapter adapter(pool, owners, clear_model,')
RESTORE_RESERVE = ('                if (!checkpoint_reserve("before checkpoint restore", from, price,\n'
                   '                        "this restore is refused, and the run that asked for it does not go on")) '
                   'return false;\n')

MUTATIONS = [
    ("the restore charged its copy against the startup allowance (the defect this change removes)",
     GENERATE_REL,
     RESTORE_RETURN,
     '                charge("checkpoint restore", b, from, to, price);\n' + RESTORE_RETURN,
     "checkpoint_restore calls charge()"),
    ("the restore priced its copy with backend.remaining as the room it needed",
     GENERATE_REL,
     'checkpoint_reserve("before checkpoint restore", from, price,',
     'checkpoint_reserve("before checkpoint restore", from, price + backend.remaining,',
     "names backend.remaining"),
    ("checkpoint_reserve wrote err, so a checkpoint answer became a failstop",
     GENERATE_REL,
     "            return fits;",
     '            if (!fits) err = "no room for that checkpoint";\n            return fits;',
     "checkpoint_reserve must not set err"),
    ("checkpoint_reserve fail-stopped the server itself",
     GENERATE_REL,
     "            return fits;",
     '            if (!fits) fatal("checkpoint reserve");\n            return fits;',
     "checkpoint_reserve must not call fatal"),
    ("checkpoint_reserve asked the startup allowance for the room",
     GENERATE_REL,
     "two::has_room(f.ram_available, f.device_free, reserve, price)",
     "two::has_room(f.ram_available, f.device_free, reserve + backend.remaining, price)",
     "checkpoint_reserve must not ask against backend.remaining"),
    ("the restore stopped printing what it cost",
     GENERATE_REL,
     '"strata: Orin serving checkpoint restore slot=%u priced=%llu MiB measured=%llu MiB "',
     '"strata: Orin serving checkpoint restored slot=%u "',
     "a restore must print its own accounting line"),
    ("the restore measured only the host drop and called it the cost",
     GENERATE_REL,
     'const uint64_t device = fell(from.device_free, to.device_free);\n'
     '                const uint64_t measured = std::max(host, device);',
     'const uint64_t device = fell(from.device_free, to.device_free);\n'
     '                const uint64_t measured = host;',
     "must measure its own drop as max(host_drop, device_drop)"),
    ("a restore the model side refused was accepted anyway",
     GENERATE_REL,
     "if (!strata::core::conversation_checkpoint_restore(checkpoint, s, g, err)) return false;",
     "(void) strata::core::conversation_checkpoint_restore(checkpoint, s, g, err);",
     "a restore the model side refuses must be refused"),
    ("a refused save printed the restore's wording, so the skip was lost",
     GENERATE_REL,
     '"that checkpoint is skipped, the turn it was taken for goes on")) {',
     '"this restore is refused, and the run that asked for it does not go on")) {',
     "a refused save must be said to be skipped"),
    ("the restore skipped the reserve question entirely",
     GENERATE_REL,
     RESTORE_RESERVE,
     "                (void) from;\n",
     "a restore must be admitted through checkpoint_reserve"),
    ("the adapter restored without asking for the suffix pages' room",
     ADAPTER_REL,
     '!check_memory("before serving checkpoint restore", uint64_t(suffix_pages) * sizeof(uint32_t))',
     '!check_memory("before serving prefill", uint64_t(suffix_pages) * sizeof(uint32_t))',
     "the adapter must ask for the suffix-page receipt's room"),
    ("a charge moved into the serving callbacks, where a per-request path would run it",
     GENERATE_REL,
     "            serving_cuda::Adapter adapter(pool, owners, clear_model,",
     '            charge("late owner state", 0, prior, after, 0);\n'
     '            serving_cuda::Adapter adapter(pool, owners, clear_model,',
     "sit between the serving callbacks and the wire pump"),
    ("a startup charge deleted, so the change hid a wider startup budget",
     GENERATE_REL,
     '            charge("warmup", b, warm_base, warm_done, 0);\n',
     "",
     "is gone: this change removes a runtime charge"),
    ("checkpoint_reserve's outcome baked back into one fixed sentence for every caller",
     GENERATE_REL,
     "uint64_t price, const char* outcome) {",
     "uint64_t price) {",
     "outcome must be a parameter each caller states"),
    ("the restore ended a request that had already restored, on a reading taken after it",
     GENERATE_REL,
     "if (!strata::core::conversation_checkpoint_restore(checkpoint, s, g, err)) return false;",
     'if (!strata::core::conversation_checkpoint_restore(checkpoint, s, g, err) ||\n'
     '                    !memory("after checkpoint restore", backend.remaining, &to)) return false;',
     "must not gate its measurement behind a memory() reading"),
]


def stage(root):
    for rel in (GENERATE_REL, ADAPTER_REL):
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, target)
    guard = root / "tools" / GUARD.name
    guard.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(GUARD, guard)
    return guard


def run(guard):
    return subprocess.run([sys.executable, str(guard)], capture_output=True, text=True, timeout=180)


def main():
    problems = 0
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        guard = stage(root)
        clean = run(guard)
        if clean.returncode != 0:
            print(f"FAIL: the unmutated copy did not pass its own guard:\n{clean.stdout}{clean.stderr}")
            return 1
        print("clean copy passes the guard")
        for name, rel, old, new, expect in MUTATIONS:
            target = root / rel
            src = target.read_text(encoding="utf-8")
            if src.count(old) != 1:
                print(f"FAIL: mutation {name!r} targets {src.count(old)} places, expected 1 - the source moved")
                problems += 1
                continue
            target.write_text(src.replace(old, new, 1), encoding="utf-8")
            r = run(guard)
            out = r.stdout + r.stderr
            if r.returncode == 0:
                print(f"MISSED: {name} - the guard passed a serving lane that has it")
                problems += 1
            elif expect not in out:
                print(f"UNCALLED: {name} - the guard failed but did not name it (looked for {expect!r}):\n{out[:1600]}")
                problems += 1
            else:
                print(f"caught: {name}")
            target.write_text(src, encoding="utf-8")
    if problems:
        print(f"\ncheck_orin_serving_checkpoint_accounting_negative: {problems} problem(s)")
        return 1
    print(f"check_orin_serving_checkpoint_accounting_negative: all {len(MUTATIONS)} accounting mutations caught "
          "and named")
    return 0


if __name__ == "__main__":
    sys.exit(main())
