#!/usr/bin/env python3
"""check_orin_sampled_mtp_refusal_diagnostics.py - a refused sampled-MTP transaction names the boundary that refused.

Candidate 4cfe0055 fail-stopped on the Orin with one line from the engine - "four-slot probe fatal: invalid or
incomplete sampled-MTP serving transaction" - and its batch witness showed verifier_calls=0, so the engine stopped
before any verifier row ran, but nothing in the source said which invariant stopped it.  The wire client made that
unfixable from the outside: it treated the engine's S_PREFILLED_BATCH frame as an unknown frame and killed the engine
mid-transaction, so the only report left was "wire EOF".

The rules below are read out of the source, on a machine with no CUDA toolkit and no GPU:

  1  the batch protocol declares a Refusal that carries the boundary name, and pump() takes it;
  2  every stop in the pump goes through refuse(), which records the name and then stops: no bare "return
     Status::fatal" is left inside the pump, and no refusal is allowed to continue the batch;
  3  every boundary name in the pump is distinct, so a report identifies one check rather than a family of them;
  4  the CUDA adapter names its own boundary at every step the pump can refuse, keeps it in refusal(), and keeps the
     words the failing step returned in reason(); every step the pump calls starts with no refusal recorded and only the
     first refusal in a step names the boundary, so the inner check wins over the condition that noticed it; a refusal
     still returns false - nothing is retried, widened, or routed around, and neither the pump nor the adapter throws;
  5  the serving caller passes a Refusal to pump, reads the adapter's boundary and words before the shutdown fence
     (which is a step of its own and clears them), prints protocol=, backend= and reason= on stderr after the batch
     witness, and puts the boundary in the string the fail-stop prints, so the engine's own words name the invariant;
  6  the wire client knows S_PREFILLED_BATCH as the frame that ends a prompt unit, counts the batches the engine
     reported as prefilled, and still fails closed on a frame outside the protocol;
  7  the loopback protocol test emits S_PREFILLED_BATCH the way the engine does, and a C++ test replays a refusal at
     the prompt unit, at a verifier wave, at an unknown frame, and at an owner the lane never accepted; that test is
     registered with the host test battery.

Exit 0 when all hold; exit 77 (skip) when the sampled-MTP sources are not in this tree.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BATCH_REL = "engine/include/strata/program/orin_shared_mtp_batch.hpp"
ADAPTER_REL = "engine/include/strata/program/orin_shared_mtp_cuda.hpp"
GENERATE_REL = "engine/src/program/generate.cpp"
CLIENT_REL = "terminal/serve/server_parts/orin_shared_mtp_wire.py"
SERVE_TEST_REL = "terminal/serve/test_orin_shared_mtp_wire.py"
TEST_REL = "engine/tests/program/orin_shared_mtp_refusal_test.cpp"
CMAKE_REL = "engine/CMakeLists.txt"

# The steps the batch pump calls on the adapter.  Each must name the boundary it refused at.
ADAPTER_STEPS = (
    "create", "drop", "preflight_batch", "reserve_pages", "commit_reserved_maps", "restore_ledgers",
    "contract_map", "prefill_batch_unit", "final_prompt_rows",
    "decode_batch_wave", "launch_one_chain", "save_residual", "finish_run", "cancel_generation", "finish_batch",
    "shutdown_fence", "drop_owner",
)

# The boundaries a board run's diagnosis depends on: where a prompt unit, a verifier row, a page reservation, a
# drafter chain, or a completion fence stopped the lane.  Renaming or dropping one of these names brings back the
# single unhelpful line candidate 4cfe0055 produced.
CRITICAL_BOUNDARIES = (
    "adapter: batch preflight page budget",
    "adapter: map reservation page budget",
    "adapter: prefill unit state or admission",
    "adapter: prompt page ledger disagrees with the prefill position",
    "adapter: prompt history disagrees with the prefill cursor",
    "adapter: prompt prefill refused",
    "adapter: prompt tail is not one unfilled cell from the accepted prompt",
    "adapter: final prompt row state",
    "adapter: final prompt row page ledger",
    "adapter: target prompt row refused",
    "adapter: prompt row ledger after the verifier commit",
    "adapter: prompt row commit refused",
    "adapter: decode boundary state or admission",
    "adapter: owner is not ready at the decode boundary",
    "adapter: wave plan refused",
    "adapter: wave rows exceed the batch window",
    "adapter: verifier rows refused",
    "adapter: sampled resolution refused",
    "adapter: wave output rejected",
    "adapter: verifier commit refused",
    "adapter: wave residual after the verifier commit",
    "adapter: contraction asks for more cells than the ledger holds",
    "adapter: contraction would grow the page map",
    "adapter: page contraction refused",
    "adapter: page contraction after the wave refused",
    "adapter: ledger restore refused",
    "adapter: owner ledger after the wave",
    "adapter: drafter chain launch refused",
    "adapter: completion ledger",
    "adapter: cancellation lease",
    "adapter: batch completion fence",
    "adapter: shutdown fence",
    "adapter: owner page release refused",
)

problems = 0


def fail(message):
    global problems
    problems += 1
    print(f"FAIL: {message}")


def require(text, needle, why, *, count=1, where=""):
    found = text.count(needle)
    if found != count:
        fail(f"{why}: expected {count} copy of {needle!r}{' in ' + where if where else ''}, found {found}")
        return -1
    return text.index(needle)


def named_boundaries(text, prefix):
    """Every refuse("<name>") in source order, with the byte offset of each call.  The prefix ends inside the string
    literal, so the captured name is whatever follows it up to the closing quote."""
    return [(m.start(), m.group(1)) for m in re.finditer(re.escape(prefix) + r'([^"]+)"', text)]


def main():
    paths = {rel: ROOT / rel for rel in (BATCH_REL, ADAPTER_REL, GENERATE_REL, CLIENT_REL, SERVE_TEST_REL, TEST_REL,
                                         CMAKE_REL)}
    missing = [rel for rel, path in paths.items() if not path.is_file()]
    if missing:
        print("check_orin_sampled_mtp_refusal_diagnostics: skip (not in this tree: " + ", ".join(missing) + ")")
        return 77

    batch = paths[BATCH_REL].read_text(encoding="utf-8")
    adapter = paths[ADAPTER_REL].read_text(encoding="utf-8")
    generate = paths[GENERATE_REL].read_text(encoding="utf-8")
    client = paths[CLIENT_REL].read_text(encoding="utf-8")
    serve_test = paths[SERVE_TEST_REL].read_text(encoding="utf-8")
    refusal_test = paths[TEST_REL].read_text(encoding="utf-8")
    cmake = paths[CMAKE_REL].read_text(encoding="utf-8")

    # 1-3: the pump records which check stopped the lane.
    require(batch, "struct Refusal {", "the batch protocol must declare a Refusal that carries the boundary",
            where=BATCH_REL)
    require(batch, "const char* boundary = nullptr;", "the Refusal must hold the boundary name", where=BATCH_REL)
    require(batch, "Refusal* refusal = nullptr)", "pump() must take the Refusal the caller passes", where=BATCH_REL)
    helper = require(batch, "if (refusal) refusal->boundary = boundary;", "refuse() must record the boundary before it "
                                                                            "stops the lane", where=BATCH_REL)
    if helper >= 0:
        require(batch, "return Status::fatal;", "only refuse() may turn a refusal into a fatal stop", where=BATCH_REL)
    pump_boundaries = named_boundaries(batch, 'refuse("pump:')
    if len(pump_boundaries) < 35:
        fail(f"the batch pump must name every boundary it can stop at: found {len(pump_boundaries)}, expected at least 35")
    names = [name for _, name in pump_boundaries]
    if len(set(names)) != len(names):
        duplicated = sorted({name for name in names if names.count(name) > 1})
        fail("two different pump checks share a boundary name, so a report would not identify one check: " +
             ", ".join(duplicated))
    for offset, name in pump_boundaries:
        head = batch[max(0, offset - 40):offset]
        if "return " not in head:
            fail(f"pump boundary {name!r} does not return, so the batch would continue after a refusal")
    if "throw " in batch:
        fail("the batch pump must refuse and stop, not throw")

    # 4: the adapter names its own boundary at every step the pump can refuse at.
    require(adapter, "bool refuse(const char* boundary, std::string detail = std::string()) {", "the adapter must record "
            "the boundary it refused at and the counts that boundary compared",
            where=ADAPTER_REL)
    require(adapter, "if (!refusal_) {\n            refusal_ = boundary;\n            detail_ = std::move(detail);\n        }",
            "only the first refusal in a step may name the boundary, so the inner check wins over the condition "
            "that noticed it", where=ADAPTER_REL)
    require(adapter, "void begin_step() {\n        refusal_ = nullptr;\n        detail_.clear();\n    }", "the adapter must "
            "clear the refusal and its counts at the start of a step the pump calls", where=ADAPTER_REL)
    if adapter.count("begin_step();") != 9:
        fail("the nine pump-facing adapter steps (create, drop, preflight_batch, prefill_batch_unit, decode_batch_wave, "
             f"finish_run, cancel_generation, finish_batch, shutdown_fence) must each start a fresh refusal: found "
             f"{adapter.count('begin_step();')} of 9")
    require(adapter, "const char* refusal() const { return refusal_; }", "the adapter must expose the boundary it "
                                                                         "refused at", where=ADAPTER_REL)
    require(adapter, "const std::string& reason() const { return err_; }", "the adapter must expose the words the "
                                                                           "failing step returned", where=ADAPTER_REL)
    require(adapter, "const char* refusal_ = nullptr;", "the adapter must hold the last refusal", where=ADAPTER_REL)
    adapter_boundaries = named_boundaries(adapter, 'refuse("adapter:')
    if len(adapter_boundaries) < 30:
        fail(f"the adapter must name every boundary it can refuse at: found {len(adapter_boundaries)}, expected at "
             "least 30")
    adapter_names = [name for _, name in adapter_boundaries]
    if len(set(adapter_names)) != len(adapter_names):
        duplicated = sorted({name for name in adapter_names if adapter_names.count(name) > 1})
        fail("two different adapter checks share a boundary name: " + ", ".join(duplicated))
    starts = []
    for step in ADAPTER_STEPS:
        match = re.search(r"^    bool " + step + r"\(", adapter, re.M)
        if match is None:
            fail(f"adapter step {step}() is not in {ADAPTER_REL}, so its refusal cannot be checked")
            continue
        starts.append((match.start(), step))
    starts.sort()
    for index, (offset, step) in enumerate(starts):
        end = starts[index + 1][0] if index + 1 < len(starts) else len(adapter)
        body = adapter[offset:end]
        if 'refuse("adapter:' not in body and 'four::failstop("' not in body:
            fail(f"adapter step {step}() can stop without naming where it stopped: a batch step either records "
                 "a refusal or names the divergence it fail-stopped on")
    # The adapter's one throw is the pre-existing constructor guard; a step that refuses must return, not throw.
    require(adapter, 'throw std::invalid_argument("incompatible sampled-MTP serving adapter");',
            "the adapter's constructor guard must stay the only throw", where=ADAPTER_REL)
    if adapter.count("throw ") != 1:
        fail("an adapter step must record its refusal and return false; only the constructor guard may throw")
    for name in CRITICAL_BOUNDARIES:
        require(adapter, f'"{name}', "the adapter must keep the name this diagnosis depends on", where=ADAPTER_REL)

    # 5: the serving caller prints the boundary the pump and the adapter named, then fail-stops with it.
    require(generate, "batch_wire::Refusal pump_refusal{};", "the serving caller must give the pump a Refusal",
            where=GENERATE_REL)
    require(generate, "&pump_refusal)", "the serving caller must pass that Refusal to pump", where=GENERATE_REL)
    captured = require(generate, "if (adapter.refusal()) adapter_boundary = adapter.refusal();", "the serving caller "
                                         "must read the boundary the adapter named", where=GENERATE_REL)
    fenced = require(generate, "if (!adapter.shutdown_fence()) fatal(", "the serving caller must still fence the owners",
                     where=GENERATE_REL)
    if captured >= 0 and fenced >= 0 and captured > fenced:
        fail("the serving caller must read the adapter's refusal before the shutdown fence, which starts its own step "
             "and clears it")
    require(generate, "adapter_reason = adapter.reason();", "the serving caller must read the words the failing step "
                                                            "returned", where=GENERATE_REL)
    where = require(generate, 'strata: sampled-MTP batch refusal: protocol=%s backend=%s reason=%s', "the engine must "
                                                                                                     "print the boundary "
                                                                                                     "it stopped at",
                    where=GENERATE_REL)
    stop = require(generate, 'fatal("invalid or incomplete sampled-MTP serving transaction")', "the sampled-MTP stop "
                                                                                              "must stay a fail-stop",
                   where=GENERATE_REL)
    named = require(generate, 'err = std::string("sampled-MTP batch refusal at ")', "the fail-stop must carry the "
                                                                                    "boundary name", where=GENERATE_REL)
    if 0 <= where and 0 <= stop and 0 <= named and not (where < stop and named < stop):
        fail("the engine must print the refusal and name it before it fail-stops")

    # 6: the wire client knows the frame that ends a prompt unit, and still fails closed on anything else.
    require(client, "if line == 'S_PREFILLED_BATCH':", "the wire client must accept the frame that ends a prompt unit",
            where=CLIENT_REL)
    require(client, "run.prefilled = True", "the driver must record that the engine reported the prompts prefilled",
            where=CLIENT_REL)
    require(client, "self._prefill_completions += 1", "the client must count the batches the engine prefilled",
            where=CLIENT_REL)
    require(client, "def prefill_completions(self):", "the count must be readable on the client", where=CLIENT_REL)
    require(client, "'unexpected sampled-MTP batch frame'", "the driver must still fail closed on a frame outside the "
                                                            "protocol", where=CLIENT_REL)

    # 7: the loopback test emits the frame the engine emits, and the C++ test replays refusals at named boundaries.
    require(serve_test, "emit('S_PREFILLED_BATCH')", "the loopback engine must emit the frame the real engine emits, "
                                                      "and the unknown-frame test must replace that same emit",
            where=SERVE_TEST_REL, count=2)
    require(serve_test, "def test_prefill_completion_frame_is_part_of_the_batch_protocol(self):",
            "the client must be tested against the prompt-unit frame", where=SERVE_TEST_REL)
    require(serve_test, "def test_a_frame_outside_the_batch_protocol_still_fails_closed(self):",
            "the client must be tested against a frame outside the protocol", where=SERVE_TEST_REL)
    for name in ("pump: prefill unit refusal", "pump: decode wave refusal",
                 "pump: control frame outside the batch protocol", "pump: wave names an owner that is not live"):
        require(refusal_test, f'"{name}"', "the C++ test must replay this refusal", where=TEST_REL)
    require(refusal_test, "check(backend.waves == 0", "the test must show no verifier row ran after a refused prompt "
                                                       "unit", where=TEST_REL)
    require(cmake, "add_executable(orin_shared_mtp_refusal_test tests/program/orin_shared_mtp_refusal_test.cpp)",
          "the refusal test must build with the engine tests", where=CMAKE_REL)
    require(cmake, "add_test(NAME orin_shared_mtp_refusal_test COMMAND orin_shared_mtp_refusal_test)",
          "the refusal test must run with the host test battery", where=CMAKE_REL)

    print(f"check_orin_sampled_mtp_refusal_diagnostics: {len(pump_boundaries)} pump boundaries and "
          f"{len(adapter_boundaries)} adapter boundaries named; every stop returns; the caller prints protocol=, "
          f"backend= and reason= before it fail-stops; the wire client accepts S_PREFILLED_BATCH and still fails "
          f"closed; the refusal test runs with the host battery")
    print("host-only: nothing was compiled with CUDA, no GPU ran, and no behaviour was measured - the names are what "
          "the engine will print when it refuses, not proof that it refuses for a particular reason")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
