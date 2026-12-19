#!/usr/bin/env python3
"""check_orin_sampled_mtp_prefill_order_negative.py - each ordering rule is tested by staging its defect.

check_orin_sampled_mtp_prefill_order.py claims that a sampled-MTP step publishes its K/V cells only after the rows that
earned them ran, that a batch step contracts the cells it committed when it refuses, that a contraction asks
MapTransaction::clear_suffix for a map suffix only when it actually releases a page, that a ledger or contraction
refusal reports the counts it compared, and that a map transaction left open or a device failure that does not poison
the ledger stays fatal.  This file stages each of those defects in a copy of the tree - including the exact ones that
cost candidate 931124468d2 (the fence before the rows) and candidate aac05ab88 (a suffix reclaim with no page to
release) their board runs - and fails unless the guard refuses it and says which rule it refused.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GUARD = ROOT / "tools" / "check_orin_sampled_mtp_prefill_order.py"
POOL = "engine/include/strata/core/orin_shared_kv_pool.hpp"
FOUR = "engine/include/strata/program/orin_four_slot_cuda.hpp"
SERVE = "engine/include/strata/program/orin_shared_serve_cuda.hpp"
ADAPTER = "engine/include/strata/program/orin_shared_mtp_cuda.hpp"
GENERATE = "engine/src/program/generate.cpp"
TEST = "engine/tests/program/orin_shared_mtp_prefill_ledger_test.cpp"
SUFFIX_TEST = "engine/tests/program/orin_shared_mtp_suffix_test.cpp"
CMAKE = "engine/CMakeLists.txt"

LEDGER_CHECK = (
    "                if (pool_.cells(owner.handle) != begin)\n"
    "                    return refuse(\"adapter: prompt page ledger disagrees with the prefill position\",\n"
    "                                  ledger_detail(slot, begin));")
FENCE_AND_ADVANCE = (
    "                tx.finish();\n"
    "                owner.history.insert(owner.history.end(), owner.prompt.begin() + begin, "
    "owner.prompt.begin() + ends[slot]);\n"
    "                owner.prefill_pos = ends[slot];")
WRITES = (
    "                owner.history.insert(owner.history.end(), owner.prompt.begin() + begin, "
    "owner.prompt.begin() + ends[slot]);\n"
    "                owner.prefill_pos = ends[slot];")
RUN = "                if (!prefill_[slot]->run(ids.data(), count, begin, err_))"
TX_FAIL = (
    "                tx.fail((std::string(\"adapter: prompt prefill refused: \") + err_ + \" | \" +\n"
    "                             ledger_detail(slot, begin)).c_str());")
DETAIL_REFUSAL = (
    "refuse(\"adapter: prompt page ledger disagrees with the prefill position\",\n"
    "                                  ledger_detail(slot, begin))")

mutations = (
    ("the prompt ledger check moved after its chunk was committed (the board's refusal)", ADAPTER, (
        (LEDGER_CHECK, "                // the ledger is not consulted before this owner's chunk runs"),
        (FENCE_AND_ADVANCE,
         "                tx.finish();\n" + LEDGER_CHECK + "\n" + WRITES),
    )),
    ("the prompt rows run after their cells were already published", ADAPTER, (
        (FENCE_AND_ADVANCE, WRITES),
        (RUN, "                tx.finish();\n" + RUN),
    )),
    ("the prompt cursor advanced before the fence that publishes the cells", ADAPTER, (
        (FENCE_AND_ADVANCE,
         "                owner.prefill_pos = ends[slot];\n"
         "                tx.finish();\n"
         "                owner.history.insert(owner.history.end(), owner.prompt.begin() + begin, "
         "owner.prompt.begin() + ends[slot]);"),
    )),
    ("the page budget proof started committing maps while it proved them", ADAPTER, (
        ("        if (extra > pool_.free_pages()) return refuse(\"adapter: map reservation page budget\");\n"
         "        return true;",
         "        if (extra > pool_.free_pages()) return refuse(\"adapter: map reservation page budget\");\n"
         "        Pool::Ticket ticket;\n"
         "        if (!pool_.grow(owners_[0].handle, ends[0], ticket)) return false;\n"
         "        return true;"),
    )),
    ("a failed prompt run returns out of an open map transaction", ADAPTER, (
        (TX_FAIL, "                return refuse(\"adapter: prompt prefill refused\", ledger_detail(slot, begin));"),
    )),
    ("a refused verifier step leaves the cells it committed claimed", ADAPTER, (
        ("            refuse(\"adapter: verifier rows refused\",\n"
         "                   rows_detail(plan) + \" | \" + ledger_report(grew));\n"
         "            restore_ledgers(grew);",
         "            refuse(\"adapter: verifier rows refused\",\n"
         "                   rows_detail(plan) + \" | \" + ledger_report(grew));"),
    )),
    ("commit_reserved_maps stops recording the cells it committed", ADAPTER, (
        ("            grew.push_back({slot, old_cells});", "            // nothing records what this step committed"),
    )),
    ("restore_ledgers no longer contracts the cells it committed", ADAPTER, (
        ('            if (!contract_map(slot, cells))\n                return refuse("adapter: ledger restore refused", suffix_detail(slot, cells));',
         '            if (false)\n                return refuse("adapter: ledger restore refused", suffix_detail(slot, cells));'),
    )),
    ("a ledger it cannot take back stops naming the counts it was taking back", ADAPTER, (
        ('return refuse("adapter: ledger restore refused", suffix_detail(slot, cells));', "return false;"),
    )),
    ("the page proof and the pool disagreeing is no longer named", ADAPTER, (
        ('four::failstop("sampled-MTP aggregate page preflight diverged");', "return false;"),
    )),
    ("a ledger refusal stops reporting the counts it compared", ADAPTER, (
        (DETAIL_REFUSAL, "refuse(\"adapter: prompt page ledger disagrees with the prefill position\")"),
    )),
    ("refuse() stops keeping the counts with the boundary", ADAPTER, (
        ("detail_ = std::move(detail);", "detail_.clear();"),
    )),
    ("a device failure no longer poisons the ledger it leaves mapped", FOUR, (
        ("pool_.device_failure(ticket_);\n        failstop(why);", "failstop(why);"),
    )),
    ("an unfenced map transaction is left open", FOUR, (
        ("~MapTransaction() { if (!done_) fail(\"unfenced map transaction\"); }", "~MapTransaction() {}"),
    )),
    ("the engine stops printing the ledger counts it was given", GENERATE, (
        ("\"strata: sampled-MTP batch refusal: protocol=%s backend=%s reason=%s detail=%s\\n\",",
         "\"strata: sampled-MTP batch refusal: protocol=%s backend=%s reason=%s\\n\","),
        ("                             adapter_reason.empty() ? \"none\" : adapter_reason.c_str(),\n"
         "                             adapter_detail.empty() ? \"none\" : adapter_detail.c_str());",
         "                             adapter_reason.empty() ? \"none\" : adapter_reason.c_str());"),
    )),
    ("the engine reads the counts only after the shutdown fence cleared them", GENERATE, (
        ("                adapter_detail = adapter.refusal_detail();\n"
         "                if (!adapter.shutdown_fence()) fatal(\"sampled-MTP serving shutdown fence\");",
         "                if (!adapter.shutdown_fence()) fatal(\"sampled-MTP serving shutdown fence\");\n"
         "                adapter_detail = adapter.refusal_detail();"),
    )),
    ("the serial prefill commits its cells before it runs them", SERVE, (
        ("        if (!prefill_(slot, *views_[slot], prompt_.data() + pos, end - pos, pos)) "
         "tx.fail(\"serving prefill result\");",
         "        tx.finish();\n"
         "        if (!prefill_(slot, *views_[slot], prompt_.data() + pos, end - pos, pos)) "
         "tx.fail(\"serving prefill result\");"),
    )),
    ("the pool publishes an owner's cells outside its fence", POOL, (
        ("s.cells = s.target_cells; s.committed_pages = s.target_pages;", "s.committed_pages = s.target_pages;"),
    )),
    ("the pool publishes cells while a transaction is still open", POOL, (
        ("return valid(h) && slots_[h.slot].op == Operation::none ? slots_[h.slot].cells : 0;",
         "return valid(h) ? slots_[h.slot].cells : 0;"),
    )),
    ("the pool takes pages for a grow it cannot cover", POOL, (
        ("        if (extra > free_.size()) return false;", "        if (extra > free_.size() + 1) return false;"),
    )),
    ("the ledger replay stops replaying the order that failed on the board", TEST, (
        ("        defective_order();\n        fixed_order();", "        fixed_order();"),
    )),
    ("the ledger replay no longer measures how far ahead the bad order got", TEST, (
        ("check(disagreement == length - 1,", "check(disagreement > 0 && length == 0 && false,"),
    )),
    ("the ledger replay is dropped from the host battery", CMAKE, (
        ("  add_test(NAME orin_shared_mtp_prefill_ledger_test COMMAND orin_shared_mtp_prefill_ledger_test)",
         "  # the ledger replay is no longer run"),
    )),
    ("the adapter asked for a map suffix even when the contraction released no page (the shape that stopped "
     "candidate aac05ab88)", ADAPTER, (
        ("        if (kept_pages < old_pages) tx.clear_suffix(*views_[slot], old_pages, map_);",
         "        tx.clear_suffix(*views_[slot], old_pages, map_);"),
    )),
    ("contract_map stopped comparing the page counts on both sides of a contraction", ADAPTER, (
        ("        const uint32_t old_pages = pages(old_cells), kept_pages = pages(cells);\n",
         "        const uint32_t kept_pages = old_pages;\n"),
    )),
    ("the contraction boundary stopped reporting its counts", ADAPTER, (
        ('return refuse("adapter: page contraction after the wave refused", suffix_detail(result.slot, committed));',
         'return refuse("adapter: page contraction after the wave refused");'),
    )),
    ("a suffix report lost the numbers that say whether a page is released", ADAPTER, (
        ('               " pages_to_release=" + std::to_string(committed_pages > kept_pages ? committed_pages - kept_pages : 0) +\n',
         ""),
        ('               " cells_in_last_page=" + std::to_string(in_last_page) +\n', ""),
    )),
    ("MapTransaction::clear_suffix had its page rule relaxed instead of the adapter asking only when a page frees",
     FOUR, (
        ("        if (done_ || kept_pages >= old_pages || staging.size() < old_pages)",
         "        if (done_ || kept_pages > old_pages || staging.size() < old_pages)"),
    )),
    ("the adapter's page count became a floor instead of a ceiling", ADAPTER, (
        ("        return cells / Pool::block_cells + (cells % Pool::block_cells != 0);",
         "        return cells / Pool::block_cells;"),
    )),
    ("the suffix replay no longer restates the map transaction's rule", SUFFIX_TEST, (
        ("    return kept_pages >= old_pages || staging_pages < old_pages;",
         "    return kept_pages > old_pages || staging_pages < old_pages;"),
    )),
    ("the suffix replay stopped running the alignment arithmetic", SUFFIX_TEST, (
        ("        every_alignment();\n", ""),
    )),
    ("the suffix replay stopped running the shape the board reached", SUFFIX_TEST, (
        ("        the_boards_shape();\n", ""),
    )),
    ("the suffix replay left the host battery", CMAKE, (
        ("  add_test(NAME orin_shared_mtp_suffix_test COMMAND orin_shared_mtp_suffix_test)\n", ""),
    )),
    ("the suffix replay is dropped from the battery entirely", CMAKE, (
        ("  add_executable(orin_shared_mtp_suffix_test tests/program/orin_shared_mtp_suffix_test.cpp)\n",
         "  # the suffix replay is no longer built\n"),
        ("  add_test(NAME orin_shared_mtp_suffix_test COMMAND orin_shared_mtp_suffix_test)\n", ""),
    )),
)


def run_guard(root):
    return subprocess.run([sys.executable, str(root / "tools" / GUARD.name)],
                          capture_output=True, text=True)


def main():
    baseline = run_guard(ROOT)
    if baseline.returncode != 0:
        print("check_orin_sampled_mtp_prefill_order_negative: baseline check failed")
        print(baseline.stdout + baseline.stderr)
        return 1

    failures = 0
    caught = 0
    with tempfile.TemporaryDirectory(prefix="sampled-mtp-order-negative-") as tmp:
        root = Path(tmp)
        for rel in {m[1] for m in mutations} | {CMAKE, SUFFIX_TEST, FOUR}:
            dst = root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text((ROOT / rel).read_text(encoding="utf-8"), encoding="utf-8")
        # The guard reads the tree it lives in, so it has to be there - and it is copied once, unmutated.
        guard_copy = root / "tools" / GUARD.name
        guard_copy.parent.mkdir(parents=True, exist_ok=True)
        guard_copy.write_text(GUARD.read_text(encoding="utf-8"), encoding="utf-8")

        for name, rel, edits in mutations:
            path = root / rel
            source = path.read_text(encoding="utf-8")
            staged = source
            applied = 0
            for old, new in edits:
                if old not in staged:
                    continue
                staged = staged.replace(old, new, 1)
                applied += 1
            if applied < len(edits):
                print(f"  FAIL: the mutation '{name}' staged {applied} of {len(edits)} parts of its defect")
                failures += 1
                continue
            if staged == source:
                print(f"  FAIL: the mutation '{name}' changed nothing")
                failures += 1
                continue
            path.write_text(staged, encoding="utf-8")
            result = run_guard(root)
            output = result.stdout + result.stderr
            mentioned = any(rule.lower() in output.lower() for rule in
                            ("map", "fence", "grow", "ledger", "reserve_pages", "restore_ledgers", "detail=",
                             "refuse", "pool", "grew", "replay", "add_test", "transaction", "suffix", "page",
                             "contraction", "must be present"))
            if result.returncode == 0 or not mentioned:
                print(f"  FAIL: {name} was accepted")
                print("         guard said: " + (output.strip().splitlines() or ["(nothing)"])[0])
                failures += 1
            else:
                line = next((l for l in output.splitlines() if l.startswith("FAIL:")), output.strip().splitlines()[0])
                print(f"  caught: {name}")
                print(f"          guard: {line}")
                caught += 1
            path.write_text(source, encoding="utf-8")

    if failures:
        print(f"check_orin_sampled_mtp_prefill_order_negative: {failures} mutation(s) not caught")
        return 1
    print(f"check_orin_sampled_mtp_prefill_order_negative: {caught} mutations staged, all refused (the board's prefill "
          f"order, publishing before writing, a budget proof that mutates, an unfenced transaction, an unrestored "
          f"commit, a silent ledger refusal, a fence-cleared report, and a dropped replay)")
    print("host-only: these are staged source defects read by a source check, not runs of the engine")
    return 0


if __name__ == "__main__":
    sys.exit(main())
