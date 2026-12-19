#!/usr/bin/env python3
"""check_orin_sampled_mtp_refusal_diagnostics_negative.py - every defect the refusal-naming rules are supposed to catch.

tools/check_orin_sampled_mtp_refusal_diagnostics.py reads the sampled-MTP refusal reporting out of the source.  A rule
that never fires is not a rule, so this file stages each reporting defect in a copy of the files the guard reads and
requires the guard to name it.  The staged tree holds only what the guard reads: the batch protocol, the CUDA adapter,
the serving caller, the wire client, the two tests that pin the frame and the refusals, the host test registration,
and the guard itself.  Nothing here is built or run.

Mutations, each one something a board run would pay for:
  1  the board's defect: a refused prompt unit stops the lane with no name, so the run reports only "invalid or
     incomplete sampled-MTP serving transaction" and the invariant that refused is never known
  2  the Refusal the pump fills in dropped, so the caller has nothing to print
  3  pump() no longer takes the Refusal
  4  refuse() stops the lane but never records the boundary it stopped it at
  5  two different checks share one boundary name, so a report names a family instead of a check
  6  a refusal stops recording and the batch continues after it
  7  the adapter no longer exposes the boundary it refused at
  8  the adapter no longer exposes the words the failing step returned
  9  the adapter's decode boundary admission refuses without naming itself
 10  page contraction refuses without naming itself
 11  an adapter step refuses with a throw instead of returning false
 12  the serving caller never hands the pump a Refusal, so the protocol boundary is lost
 13  the serving caller never prints the refusal, so the board sees the generic line again
 14  the fail-stop no longer carries the boundary name in its own message
 15  the wire client treats the engine's prompt-completion frame as an unknown frame and kills the engine mid-transaction
 16  the client stops counting the batches the engine reported as prefilled
 17  the loopback protocol test no longer emits the frame the real engine emits, hiding the client defect again
 18  the C++ test no longer checks that the refusal names its boundary
 19  the refusal test dropped from the host test battery
 20  a wider condition overwrites the inner boundary the failing check already named
 21  one of the nine pump-facing adapter steps no longer starts a fresh refusal, so a stale boundary is reported
 22  the serving caller reads the adapter's refusal only after the shutdown fence, which clears it

Exit 0 when the unmutated copy passes and every mutation is caught and named.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GUARD = ROOT / "tools" / "check_orin_sampled_mtp_refusal_diagnostics.py"
BATCH_REL = "engine/include/strata/program/orin_shared_mtp_batch.hpp"
ADAPTER_REL = "engine/include/strata/program/orin_shared_mtp_cuda.hpp"
GENERATE_REL = "engine/src/program/generate.cpp"
CLIENT_REL = "terminal/serve/server_parts/orin_shared_mtp_wire.py"
SERVE_TEST_REL = "terminal/serve/test_orin_shared_mtp_wire.py"
TEST_REL = "engine/tests/program/orin_shared_mtp_refusal_test.cpp"
CMAKE_REL = "engine/CMakeLists.txt"

STAGED = (BATCH_REL, ADAPTER_REL, GENERATE_REL, CLIENT_REL, SERVE_TEST_REL, TEST_REL, CMAKE_REL)

PRINT_BLOCK = (
    '                std::fprintf(stderr, "strata: sampled-MTP batch refusal: protocol=%s backend=%s reason=%s detail=%s\\n",\n'
    '                             pump_refusal.boundary ? pump_refusal.boundary : "unnamed boundary",\n'
    '                             adapter_boundary.empty() ? "none" : adapter_boundary.c_str(),\n'
    '                             adapter_reason.empty() ? "none" : adapter_reason.c_str(),\n'
    '                             adapter_detail.empty() ? "none" : adapter_detail.c_str());\n'
)
ERR_BLOCK = (
    '                err = std::string("sampled-MTP batch refusal at ") +\n'
    '                      (pump_refusal.boundary ? pump_refusal.boundary : "unnamed boundary") +\n'
    '                      " backend " + (adapter_boundary.empty() ? std::string("none") : adapter_boundary) +\n'
    '                      (adapter_detail.empty() ? std::string() : " " + adapter_detail);\n'
)

MUTATIONS = [
    ("a refused prompt unit stops the lane without naming the boundary (the board's blind failure)",
     BATCH_REL,
     '            if (!backend.prefill_batch_unit(ready)) return refuse("pump: prefill unit refusal");',
     '            if (!backend.prefill_batch_unit(ready)) return Status::fatal;',
     "only refuse() may turn a refusal into a fatal stop"),
    ("the Refusal the pump fills in dropped",
     BATCH_REL,
     "struct Refusal {",
     "struct RefusalDropped {",
     "the batch protocol must declare a Refusal"),
    ("pump() no longer takes the Refusal",
     BATCH_REL,
     "           size_t line_limit, Refusal* refusal = nullptr) {",
     "           size_t line_limit) {",
     "pump() must take the Refusal"),
    ("refuse() stops the lane but never records the boundary",
     BATCH_REL,
     "        if (refusal) refusal->boundary = boundary;\n",
     "",
     "refuse() must record the boundary"),
    ("two different checks share one boundary name",
     BATCH_REL,
     'if (!backend.decode_batch_wave(wave)) return refuse("pump: decode wave refusal");',
     'if (!backend.decode_batch_wave(wave)) return refuse("pump: prefill unit refusal");',
     "share a boundary name"),
    ("a refusal records the boundary but the batch continues after it",
     BATCH_REL,
     'if (!backend.decode_batch_wave(wave)) return refuse("pump: decode wave refusal");',
     'if (!backend.decode_batch_wave(wave)) refuse("pump: decode wave refusal");',
     "does not return, so the batch would continue"),
    ("the adapter no longer exposes the boundary it refused at",
     ADAPTER_REL,
     "    const char* refusal() const { return refusal_; }\n",
     "",
     "the adapter must expose the boundary"),
    ("the adapter no longer exposes the words the failing step returned",
     ADAPTER_REL,
     "    const std::string& reason() const { return err_; }\n",
     "",
     "the adapter must expose the words"),
    ("the adapter's decode boundary admission refuses without naming itself",
     ADAPTER_REL,
     '        if (!batch_active_ || pool_.poisoned() || !check_memory("sampled-MTP decode boundary", 0))\n'
     '            return refuse("adapter: decode boundary state or admission");',
     '        if (!batch_active_ || pool_.poisoned() || !check_memory("sampled-MTP decode boundary", 0)) return false;',
     "the adapter must keep the name this diagnosis depends on"),
    ("page contraction refuses without naming itself",
     ADAPTER_REL,
     '        if (!pool_.checkpoint_restore(owner.handle, cells, ticket))\n            return refuse("adapter: page contraction refused", suffix_detail(slot, cells));',
     '        if (!pool_.checkpoint_restore(owner.handle, cells, ticket))\n            return false;',
     "the adapter must keep the name this diagnosis depends on"),
    ("an adapter step refuses with a throw instead of returning false",
     ADAPTER_REL,
     'return refuse("adapter: wave plan refused");',
     'throw std::runtime_error("wave plan refused");',
     "only the constructor guard may throw"),
    ("the serving caller never hands the pump a Refusal",
     GENERATE_REL,
     "                status = batch_wire::pump(std::cin, wire, adapter, Pool::conversation_cells, g.n_vocab, max_batch_line,\n"
     "                                          &pump_refusal);",
     "                status = batch_wire::pump(std::cin, wire, adapter, Pool::conversation_cells, g.n_vocab, max_batch_line);",
     "must pass that Refusal to pump"),
    ("the serving caller never prints the refusal",
     GENERATE_REL,
     PRINT_BLOCK,
     "",
     "the engine must print the boundary"),
    ("the fail-stop no longer carries the boundary name",
     GENERATE_REL,
     ERR_BLOCK,
     "",
     "the fail-stop must carry the boundary name"),
    ("the wire client treats the prompt-completion frame as unknown and kills the engine",
     CLIENT_REL,
     "                    if line == 'S_PREFILLED_BATCH':\n"
     "                        # The lane finished every owner's prompt. It is not a poll: the poll that follows it is what\n"
     "                        # the driver waits for before asking for the next wave.\n"
     "                        run.prefilled = True\n"
     "                        continue\n",
     "",
     "the wire client must accept the frame"),
    ("the client stops counting the batches the engine prefilled",
     CLIENT_REL,
     "            if run.prefilled:\n                self._prefill_completions += 1\n",
     "",
     "the client must count the batches"),
    ("the loopback protocol test no longer emits the frame the real engine emits",
     SERVE_TEST_REL,
     "            emit('S_PREFILLED_BATCH')\n",
     "            emit('S_POLL_BATCH')\n",
     "the loopback engine must emit the frame"),
    ("the C++ test no longer checks that the refusal names its boundary",
     TEST_REL,
     '        check(names(refusal, "pump: prefill unit refusal"), "the named boundary is the prompt unit");\n',
     "",
     "the C++ test must replay this refusal"),
    ("the refusal test dropped from the host test battery",
     CMAKE_REL,
     "  add_test(NAME orin_shared_mtp_refusal_test COMMAND orin_shared_mtp_refusal_test)\n",
     "",
     "the refusal test must run with the host test battery"),
    ("a wider condition overwrites the boundary the inner check already named",
     ADAPTER_REL,
     "        if (!refusal_) {\n            refusal_ = boundary;\n            detail_ = std::move(detail);\n        }\n        return false;\n    }",
     "        refusal_ = boundary;\n        detail_ = std::move(detail);\n        return false;\n    }",
     "only the first refusal in a step may name the boundary"),
    ("the decode step no longer starts a fresh refusal, so a stale boundary can be reported",
     ADAPTER_REL,
     "    bool decode_batch_wave(std::vector<WaveOutput>& output) {\n        begin_step();\n",
     "    bool decode_batch_wave(std::vector<WaveOutput>& output) {\n",
     "must each start a fresh refusal"),
    ("the serving caller reads the adapter's refusal after the shutdown fence, which has already cleared it",
     GENERATE_REL,
     "                if (adapter.refusal()) adapter_boundary = adapter.refusal();\n"
     "                adapter_reason = adapter.reason();\n"
     "                adapter_detail = adapter.refusal_detail();\n"
     '                if (!adapter.shutdown_fence()) fatal("sampled-MTP serving shutdown fence");',
     '                if (!adapter.shutdown_fence()) fatal("sampled-MTP serving shutdown fence");\n'
     "                if (adapter.refusal()) adapter_boundary = adapter.refusal();\n"
     "                adapter_reason = adapter.reason();\n"
     "                adapter_detail = adapter.refusal_detail();",
     "must read the adapter's refusal before the shutdown fence"),
]


def stage(root):
    for rel in STAGED:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, target)
    guard = root / "tools" / GUARD.name
    guard.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(GUARD, guard)
    return guard


def run(guard):
    return subprocess.run([sys.executable, str(guard)], capture_output=True, text=True, timeout=120)


def main():
    if not GUARD.is_file():
        print("check_orin_sampled_mtp_refusal_diagnostics_negative: skip (the guard is not in this tree)")
        return 77
    problems = 0
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        guard = stage(root)
        base = run(guard)
        if base.returncode != 0:
            print("FAIL: the unmutated copy does not pass its own guard\n" + base.stdout + base.stderr)
            return 1
        for why, rel, old, new, expected in MUTATIONS:
            path = root / rel
            text = path.read_text(encoding="utf-8")
            if text.count(old) != 1:
                print(f"FAIL: mutation {why!r} does not stage cleanly in {rel} (found {text.count(old)})")
                problems += 1
                continue
            path.write_text(text.replace(old, new, 1), encoding="utf-8")
            result = run(guard)
            path.write_text(text, encoding="utf-8")
            if result.returncode == 0:
                print(f"FAIL: mutation not caught: {why}")
                problems += 1
                continue
            if expected not in result.stdout:
                print(f"FAIL: mutation {why} stopped the guard but did not name it ({expected!r} absent)")
                problems += 1
                continue
            print(f"caught: {why}")
    if problems:
        print(f"check_orin_sampled_mtp_refusal_diagnostics_negative: {problems} problems")
        return 1
    print(f"check_orin_sampled_mtp_refusal_diagnostics_negative: all {len(MUTATIONS)} reporting mutations caught and "
          "named")
    return 0


if __name__ == "__main__":
    sys.exit(main())
