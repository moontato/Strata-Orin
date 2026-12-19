#!/usr/bin/env python3
"""check_orin_sampled_mtp_prefill_order.py - a sampled-MTP step fences its cells only after its rows ran.

Candidate 931124468d2 fail-stopped on the Orin with

    strata: sampled-MTP batch refusal: protocol=pump: prefill unit refusal
        backend=adapter: prompt page ledger disagrees with the prefill position reason=none

The pool publishes an owner's cells only when a map transaction fences (`orin_shared_kv_pool.hpp` assigns
`s.cells = s.target_cells` inside `fence_success`, and `cells()` returns 0 while a transaction is open).  The batch
prompt path fenced the whole chunk first and only then ran its rows, so the ledger stood ahead of the prompt cursor by
exactly the chunk - and the adapter's own pre-chunk check, reading the ledger after that fence, refused on every batch
before any verifier row ran.  The qualified serial serving path (`prefill_unit` in `orin_shared_serve_cuda.hpp`) never
had that shape: it publishes the map, runs the rows on it, and fences after.

The rules below are read out of the source, on a machine with no CUDA toolkit and no GPU:

  1  the pool keeps its contract: a slot's cells and pages change only in `fence_success`, and are unreadable while a
     transaction is open;
  2  the serial serving path keeps the order the board qualified: install the map, run the prefill, fence;
  3  the batch chunk prefill keeps that order per owner: read the ledger, prove the budget, grow, publish the map,
     run the rows, fence, and only then move the prompt cursor and the written history; a run that fails after its map
     was published must fail through the transaction (`tx.fail`), which poisons the ledger and stops the process with
     the ledger counts in its message - the pool's rule that every failure after submission is process-fatal - rather
     than returning out of an open transaction;
  4  the aggregate budget proof (`reserve_pages`) mutates nothing: no grow, no map transaction, no fence;
  5  a batched verifier step - the final prompt row and the decode wave, whose rows run for several owners in one
     window - commits its cells in fenced transactions that complete before the rows launch, records what it committed
     (`grew`) and contracts it back (`restore_ledgers`) on every refusal that happens before its rows are committed,
     so a refused step never leaves the ledger claiming cells no row wrote; a map transaction left open, or a device
     failure that does not poison the ledger, stays fatal;
  6  every ledger check reports the counts it compared: the adapter keeps them in `refusal_detail()`, the serving
     caller reads them before the shutdown fence, and the printed refusal line carries `detail=`;
  7  the capacity constants the guards depend on are unchanged (524288 physical cells, 262144 per owner, 4 cells per
     block), and `engine/tests/program/orin_shared_mtp_prefill_ledger_test.cpp` replays both orders on the real pool -
     the defective one, which is the board's refusal, and the qualified one - and runs with the host test battery.

Exit 0 when all hold; exit 77 (skip) when the sampled-MTP sources are not in this tree.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POOL_REL = "engine/include/strata/core/orin_shared_kv_pool.hpp"
FOUR_REL = "engine/include/strata/program/orin_four_slot_cuda.hpp"
SERVE_REL = "engine/include/strata/program/orin_shared_serve_cuda.hpp"
ADAPTER_REL = "engine/include/strata/program/orin_shared_mtp_cuda.hpp"
GENERATE_REL = "engine/src/program/generate.cpp"
TEST_REL = "engine/tests/program/orin_shared_mtp_prefill_ledger_test.cpp"
CMAKE_REL = "engine/CMakeLists.txt"

# A ledger refusal that says only "disagrees" is what cost a board run.  Each of these must carry its counts.
COUNTED_LEDGER_BOUNDARIES = (
    "adapter: prompt page ledger disagrees with the prefill position",
    "adapter: prompt history disagrees with the prefill cursor",
    "adapter: owner history and page ledger disagree at batch preflight",
    "adapter: final prompt row page ledger",
    "adapter: prompt row ledger after the verifier commit",
    "adapter: owner is not ready at the decode boundary",
    "adapter: owner ledger after the wave",
    "adapter: wave residual after the verifier commit",
    "adapter: completion ledger",
)
# Refusals that follow a committed reservation: each must be paired with taking that reservation back.
RESTORED_REFUSALS = (
    "adapter: target prompt row refused",
    "adapter: target prompt row output or residual",
    "adapter: prompt row commit refused",
    "adapter: verifier rows refused",
    "adapter: sampled resolution refused",
    "adapter: wave output rejected",
    "adapter: verifier commit refused",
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


def body(text, signature):
    """The source of one member function, from its signature to the line that closes it."""
    start = text.find(signature)
    if start < 0:
        fail(f"{signature} is not in the source")
        return ""
    depth = 0
    cursor = text.index("{", start)
    for index in range(cursor, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start:index + 1]
    fail(f"{signature} does not close")
    return ""


def in_order(where, source, name, steps):
    """Each step must appear, and in the order given."""
    offsets = []
    for step in steps:
        offset = source.find(step)
        if offset < 0:
            fail(f"{name} must contain {step!r} ({where})")
            return
        offsets.append(offset)
    for first, second in zip(offsets, offsets[1:]):
        if first >= second:
            fail(f"{name} must {steps[offsets.index(first) + 1]!r} before it {steps[offsets.index(first)]!r}: "
                 "the order is what keeps the ledger on the cells its rows wrote")
            return


def main():
    paths = {rel: ROOT / rel for rel in (POOL_REL, FOUR_REL, SERVE_REL, ADAPTER_REL, GENERATE_REL, TEST_REL, CMAKE_REL)}
    missing = [rel for rel, path in paths.items() if not path.is_file()]
    if missing:
        print("check_orin_sampled_mtp_prefill_order: skip (not in this tree: " + ", ".join(missing) + ")")
        return 77

    pool = paths[POOL_REL].read_text(encoding="utf-8")
    four = paths[FOUR_REL].read_text(encoding="utf-8")
    serve = paths[SERVE_REL].read_text(encoding="utf-8")
    adapter = paths[ADAPTER_REL].read_text(encoding="utf-8")
    generate = paths[GENERATE_REL].read_text(encoding="utf-8")
    test = paths[TEST_REL].read_text(encoding="utf-8")
    cmake = paths[CMAKE_REL].read_text(encoding="utf-8")

    # 1: the pool publishes cells only at the fence, and hides them while a transaction is open.
    fence_publish = body(pool, "bool fence_success(Ticket t)")
    if "s.cells = s.target_cells" not in fence_publish:
        fail("the pool must publish an owner's cells inside fence_success, nowhere else")
    if pool.count("s.cells = s.target_cells") != 1:
        fail("only the completion fence may move an owner's cell count")
    require(pool, "return valid(h) && slots_[h.slot].op == Operation::none ? slots_[h.slot].cells : 0;",
            "cells() must deny access while a transaction is open", where=POOL_REL)
    require(pool, "if (extra > free_.size()) return false;",
            "a grow must refuse before it takes any page when the pool cannot cover it", where=POOL_REL)

    # 2: the order the board qualified, in the serial serving path.
    serial = body(serve, "bool prefill_unit(uint32_t slot, uint64_t gen, std::string_view, bool& completed)")
    in_order(SERVE_REL, serial, "the serial prefill_unit",
             ["MapTransaction tx(pool_, ticket);", "tx.install(", "if (!prefill_(", "tx.finish();"])

    # 3: the batch chunk prefill keeps that order, per owner.
    chunk = body(adapter, "bool prefill_batch_unit(bool& all_prompts_ready)")
    if "reserve_pages(ends, needed)" not in chunk:
        fail("the batch prompt unit must prove the whole group's page demand before it touches a map")
    in_order(ADAPTER_REL, chunk, "the batch chunk prefill",
             ['if (pool_.cells(owner.handle) != begin)',
              'if (!pool_.grow(owner.handle, ends[slot], ticket))',
              'tx.install(*views_[slot], pages(begin), map_);',
              'if (!prefill_[slot]->run(ids.data(), count, begin, err_))',
              'tx.finish();',
              'owner.prefill_pos = ends[slot];'])
    if 'tx.fail((std::string("adapter: prompt prefill refused: ")' not in chunk:
        fail("a prompt chunk whose rows fail after its map was published must fail through the transaction, which "
            "poisons the ledger and reports the ledger counts it stopped with")
    if 'return refuse("adapter: prompt prefill refused")' in chunk:
        fail("a failed run must not return out of an open map transaction; the transaction must be fenced or failed")
    if 'if (owner.history.size() != begin)' not in chunk:
        fail("the batch chunk prefill must also check that the written history matches the prompt cursor it is about "
            "to continue from")

    # 4: the budget proof proves and changes nothing.
    proof = body(adapter, "bool reserve_pages(const std::array<uint32_t, Pool::slot_count>& ends,")
    for forbidden in ("pool_.grow(", "MapTransaction", "tx.finish(", "contract_map("):
        if forbidden in proof:
            fail(f"reserve_pages is the proof step only: it must not contain {forbidden!r}")
    for required in ("pool_.free_pages()", "pool_.committed_pages(", 'refuse("adapter: map reservation page budget")',
                     'refuse("adapter: map reservation owner lease")'):
        if required not in proof:
            fail(f"reserve_pages must still prove {required!r} before any map changes")

    # 5: a batched step records what it committed and takes it back when it refuses.
    require(four, "pool_.device_failure(ticket_);\n        failstop(why);",
            "a map transaction that fails after submission must poison the ledger and stop the process", where=FOUR_REL)
    require(four, "~MapTransaction() { if (!done_) fail(\"unfenced map transaction\"); }",
            "a map transaction may not be left unfenced", where=FOUR_REL)
    commit = body(adapter, "bool commit_reserved_maps(const std::array<uint32_t, Pool::slot_count>& ends,")
    for required in ("pool_.grow(owner.handle, ends[slot], ticket)", "tx.install(*views_[slot], pages(old_cells), map_);",
                     "tx.finish();", "grew.push_back({slot, old_cells});"):
        if required not in commit:
            fail(f"commit_reserved_maps must {required!r} so the failure path can undo exactly that")
    if 'four::failstop("sampled-MTP aggregate page preflight diverged")' not in commit:
        fail("if the page proof and the pool disagree, commit_reserved_maps must name that divergence and stop; "
             "it may not quietly continue with a different page count")
    restore = body(adapter, "bool restore_ledgers(const std::vector<std::pair<unsigned, uint32_t>>& grew)")
    if "contract_map(slot, cells)" not in restore:
        fail("restore_ledgers must contract each owner back to the cells its rows wrote")
    if 'refuse("adapter: ledger restore refused"' not in restore:
        fail("a ledger it cannot take back must be named, with the counts it was taking back to")
    for step in ("bool final_prompt_rows(const std::array<bool, Pool::slot_count>& needs_final, bool& ready)",
                 "bool decode_batch_wave(std::vector<WaveOutput>& output)"):
        step_body = body(adapter, step)
        if "commit_reserved_maps(ends, needed, grew)" not in step_body:
            fail(f"{step.split('(')[0]} must commit its reserved cells through commit_reserved_maps, which records them")
        for name in RESTORED_REFUSALS:
            needle = f'refuse("{name}"'
            if needle not in step_body:
                continue
            offset = step_body.index(needle)
            window = step_body[offset:offset + 400]
            if "restore_ledgers(grew)" not in window:
                fail(f"{name} follows a committed reservation, so it must restore the ledger before returning")
    if adapter.count("restore_ledgers(grew)") != len(RESTORED_REFUSALS):
        fail(f"every refusal between committing a batch step's cells and committing its rows must restore the ledger: "
             f"expected {len(RESTORED_REFUSALS)}, found {adapter.count('restore_ledgers(grew)')}")

    # 6: a ledger refusal names the counts it compared, and the engine prints them.
    for name in COUNTED_LEDGER_BOUNDARIES:
        needle = f'refuse("{name}",'
        if needle not in adapter:
            fail(f"{name} must report the ledger counts it compared (refuse({name!r}, ledger_detail(...)))")
    for helper in ("std::string ledger_detail(unsigned slot, uint32_t expected_cells) const",
                   "std::string ledger_report(const std::vector<std::pair<unsigned, uint32_t>>& grew) const"):
        if helper not in adapter:
            fail(f"the adapter must keep {helper!r} so a ledger report carries expected and observed counts")
    for field in ("ledger_cells=", "expected_cells=", "written_cells=", "prompt_cursor=", "ledger_pages=",
                  "expected_pages=", "pool_free_pages="):
        if field not in adapter:
            fail(f"the ledger report must carry {field!r}, which is what a board report needs to read")
    require(adapter, "const std::string& refusal_detail() const { return detail_; }",
            "the adapter must expose the counts of the boundary it refused at", where=ADAPTER_REL)
    require(adapter, "detail_ = std::move(detail);", "refuse() must keep those counts with the boundary",
            where=ADAPTER_REL)
    if adapter.count("detail_.clear();") != 1:
        fail("begin_step() must clear the recorded counts along with the boundary")
    require(generate, "adapter_detail = adapter.refusal_detail();", "the serving caller must read the counts",
            where=GENERATE_REL)
    detail = require(generate, "detail=%s", "the printed refusal must carry the counts", where=GENERATE_REL)
    read = require(generate, "adapter_detail = adapter.refusal_detail();", "the counts must be read before the fence",
                   where=GENERATE_REL)
    fenced = generate.find("if (!adapter.shutdown_fence()) fatal(")
    stopped = generate.find('fatal("invalid or incomplete sampled-MTP serving transaction")')
    if 0 <= detail and 0 <= fenced and 0 <= read and read > fenced:
        fail("the serving caller must read the ledger counts before the shutdown fence, which clears them")
    if 0 <= detail and 0 <= stopped and detail > stopped:
        fail("the engine must print the counts before it fail-stops")

    # 7: the capacity contract and the host replay.
    require(pool, "static constexpr uint32_t physical_cells = 524288;", "the shared pool's capacity is a guard, not a "
                                                                        "knob", where=POOL_REL)
    require(pool, "static constexpr uint32_t conversation_cells = 262144;", "the per-owner length stays 262144",
            where=POOL_REL)
    require(pool, "static constexpr uint32_t block_cells = 4;", "pages stay four cells wide", where=POOL_REL)
    for needle in ("chunk_commit_then_write", "chunk_write_then_commit", "wave(Owner& owner, bool accept_draft)",
                   "pool.release(owners[1]->handle, ticket)", "checkpoint_restore"):
        if needle not in test:
            fail(f"the ledger replay must exercise {needle!r}: the defective order, the qualified order, acceptance "
                 "and rejection, a cancellation, and a contraction")
    require(test, "void defective_order() {", "the replay must contain the order that failed on the board",
            where=TEST_REL)
    require(test, "defective_order();", "the replay must run that order, not only define it", where=TEST_REL)
    if "disagreement == length - 1" not in test:
        fail("the replay must show that the defective order leaves the ledger ahead of the cursor by the whole chunk")
    for needle in ("add_executable(orin_shared_mtp_prefill_ledger_test tests/program/orin_shared_mtp_prefill_ledger_test.cpp)",
                   "add_test(NAME orin_shared_mtp_prefill_ledger_test COMMAND orin_shared_mtp_prefill_ledger_test)"):
        require(cmake, needle, "the ledger replay must build and run with the engine tests", where=CMAKE_REL)

    counted = sum(1 for name in COUNTED_LEDGER_BOUNDARIES if f'refuse("{name}",' in adapter)
    print(f"check_orin_sampled_mtp_prefill_order: the pool publishes cells only at its fence; the serial prefill and "
          f"the batch chunk prefill both map, run, then fence; {adapter.count('restore_ledgers(grew)')} refused batch "
          f"steps take their reserved cells back; {counted} ledger boundaries report expected and observed counts and "
          f"the engine prints detail= before it fail-stops; the ledger replay runs with the host battery")
    print("host-only: nothing was compiled with CUDA, no GPU ran and no token was sampled - this reads the order out "
          "of the source and replays the ledger arithmetic on the pool the adapter runs on")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
