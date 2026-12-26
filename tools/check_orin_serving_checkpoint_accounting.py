#!/usr/bin/env python3
"""check_orin_serving_checkpoint_accounting.py - what a serving checkpoint costs is reserve-checked, never charged.

The --orin-shared-kv serving lane charges its startup allowance (`two::BackendSpend::remaining`) while startup
allocations land: `charge("private")`, `charge("prefill")`, `charge("verifier")`, `charge("warmup")`,
`charge("final")`, `charge("serving penalty history")`, and the sampled-MTP lane's `charge("owner-private MTP
state")`, `charge("sampled-MTP bind")`, `charge("sampled-MTP graphs")`.  `BackendSpend::charge` answering false sets
`err = "backend allowance exceeded at <label>"` and the lane's `fatal()` fail-stops the process.

A checkpoint save, and the copy that reads one back, are mid-conversation work.  They are asked against the reserve
the system keeps (`checkpoint_reserve`) and printed.  Neither may call `charge()`: `charge()` prices the drop between
two system-wide readings, so ordinary OS RAM jitter - a page cache, another process on a unified board - drains an
allowance no checkpoint claimed, and the request that merely resumed a conversation ends in a fail-stop named
"checkpoint restore" (or "EXCEEDED" on the printed line).  That is what `charge("checkpoint restore", ...)` did, and
it is the last runtime site of that kind on this lane.

The rules below are read out of the source, on a machine with no CUDA toolkit:

  1  checkpoint_reserve asks the reserve question (reserve, room_past_reserve, unified, reading), prints instead of
     failing, sets no `err`, calls no `fatal`, and never names `backend.remaining`;
  2  every callback the lane hands the serving adapter - clear_model, serve_prefill, serve_step, witness, headroom,
     checkpoint_admit, checkpoint_save, checkpoint_restore, orin_install - contains no `charge(` and no
     `backend.remaining`: nothing a per-request path runs draws down the startup allowance;
  3  a save and a restore each ask through checkpoint_reserve exactly once ("before checkpoint save", "before
     checkpoint restore"), and the wording they print names what a "no" means there - a skipped save, a refused
     restore;
  4  a restore prints what it really cost on the same fields a save prints (priced, measured, host_drop, device_drop,
     host, device, over_price), after the restore itself, and a measurement over its price is not a failure;
  5  genuine restore failures still fail closed: the async join is failstop, a refused core restore returns false,
     and the adapter still reserve-checks the suffix-page receipt before restoring;
  6  the startup charges are all still there, and all of them sit before the serving callbacks are defined - this
     removes a runtime charge, it does not widen or move the startup accounting.

Exit 0 when all hold; exit 77 (skip) when the serving source is not in this tree.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GENERATE = ROOT / "engine" / "src" / "program" / "generate.cpp"
ADAPTER = ROOT / "engine" / "include" / "strata" / "program" / "orin_shared_serve_cuda.hpp"

problems = 0


def fail(message):
    global problems
    problems += 1
    print(f"FAIL: {message}")


def require(text, needle, why, *, count=1, where=None):
    found = text.count(needle)
    if found != count:
        fail(f"{why}: expected {count} copy of {needle!r}{' in ' + where if where else ''}, found {found}")
        return -1
    return text.index(needle)


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return "\n".join(line.split("//")[0] for line in text.splitlines())


def lambda_body(text, name, before=None):
    """The body of `auto name = [&](` up to its matching `};`, or None.

    With `before`, the last definition at or before that offset is used: the serving lane re-declares some helper
    names (headroom) in its sampled-MTP branch, and the serving adapter takes the one nearest its construction.
    """
    head = f"auto {name} = ["
    at = text.rfind(head, 0, before) if before is not None else text.find(head)
    if at < 0:
        return None
    open_at = text.index("{", at)
    depth = 0
    for i in range(open_at, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[open_at:i + 1]
    return None


def lambda_head(text, name, before=None):
    head = f"auto {name} = ["
    at = text.rfind(head, 0, before) if before is not None else text.find(head)
    return text[at:at + 400] if at >= 0 else ""


def print_fields(text, label, where):
    line = f"strata: Orin serving checkpoint {label} slot=%u"
    at = require(text, line, f"a {label} must print its own accounting line", where=where)
    if at < 0:
        return
    span = text[at:at + 900]
    for field in ("priced=%llu MiB", "measured=%llu MiB", "host_drop=%llu MiB", "device_drop=%llu MiB",
                  "host=%llu MiB", "device=%llu MiB"):
        if field not in span:
            fail(f"the {label} line must name {field!r} so a board run can read what it cost ({where})")
    if "over_price=1" not in span:
        fail(f"the {label} line must mark a cost above its price with over_price=1 ({where})")


def main():
    if not GENERATE.is_file() or not ADAPTER.is_file():
        print("check_orin_serving_checkpoint_accounting: skip (serving source not in this tree)")
        return 77
    raw = GENERATE.read_text(encoding="utf-8")
    if "auto checkpoint_restore = [&](" not in raw or "serving_cuda::Adapter adapter(pool, owners," not in raw:
        print("check_orin_serving_checkpoint_accounting: skip (no --orin-shared-kv serving lane in this source)")
        return 77
    text = strip_comments(raw)

    lane_start = require(text, "auto checkpoint_reserve = [&](const char* point,",
                         "the serving lane must declare its checkpoint reserve question")
    adapter_at = require(text, "serving_cuda::Adapter adapter(pool, owners,",
                         "the serving lane must build its adapter")
    pump_at = require(text, "const auto status = serving::pump(std::cin, wire, adapter,",
                      "the serving lane must run its wire pump")
    if not (0 <= lane_start < adapter_at < pump_at):
        fail("the reserve question, the adapter and the pump are out of order: the region was cut wrong")
        return 1 if problems else 0

    # 1: the reserve question: printed, never fatal, never against the startup allowance.
    reserve = lambda_body(text, "checkpoint_reserve")
    if reserve is None:
        fail("checkpoint_reserve's body could not be read")
    else:
        require(reserve, "const uint64_t reserve = std::max(floor, f.reserve);",
                "checkpoint_reserve must ask against this system's reserve", where="checkpoint_reserve")
        require(reserve, "two::has_room(f.ram_available, f.device_free, reserve, price)",
                "checkpoint_reserve must ask has_room with the reserve and the price alone",
                where="checkpoint_reserve")
        require(reserve, "no room for it past the reserve",
                "checkpoint_reserve must say what it found", where="checkpoint_reserve")
        require(reserve, "room_past_reserve=%llu MiB",
                "checkpoint_reserve must print how much room sits past the reserve", where="checkpoint_reserve")
        require(reserve, "reading=%s", "checkpoint_reserve must say whether it trusts the reading",
                where="checkpoint_reserve")
        if "err =" in reserve or "err=" in reserve:
            fail("checkpoint_reserve must not set err - that is how a checkpoint refusal becomes a failstop")
        if "fatal(" in reserve:
            fail("checkpoint_reserve must not call fatal")
        if "backend.remaining" in reserve:
            fail("checkpoint_reserve must not ask against backend.remaining - the startup allowance is not a "
                 "checkpoint budget")
    if "const char* outcome" not in lambda_head(text, "checkpoint_reserve"):
        fail("checkpoint_reserve's outcome must be a parameter each caller states, not one fixed sentence" +
             " baked into the print: a skipped save and a refused restore are different answers")

    # 2: no per-request callback charges the startup allowance.
    runtime = text[text.index("auto clear_model = [&]("):adapter_at]
    if "charge(" in runtime:
        fail("a serving callback between clear_model and the adapter calls charge(): a per-request path must not "
             "draw down backend.remaining")
    if "backend.remaining" in runtime:
        fail("a serving callback between clear_model and the adapter names backend.remaining")
    for name in ("clear_model", "serve_prefill", "serve_step", "witness", "headroom", "checkpoint_admit",
                 "checkpoint_save", "checkpoint_restore", "orin_install"):
        body = lambda_body(text, name, before=adapter_at if name == "headroom" else None)
        if body is None:
            fail(f"the serving callback {name} is missing from the lane")
            continue
        if "charge(" in body:
            fail(f"{name} calls charge(): what a per-request path runs is reserve-checked, not charged")
        if "backend.remaining" in body:
            fail(f"{name} names backend.remaining")

    # 3: both checkpoint paths ask the reserve question, each naming its own outcome.
    save_at = lambda_body(text, "checkpoint_admit")
    restore_at = lambda_body(text, "checkpoint_restore")
    if save_at is not None:
        save_reserve = require(save_at, 'checkpoint_reserve("before checkpoint save", from, price,',
                               "a save must be admitted through checkpoint_reserve", where="checkpoint_admit")
        skip_outcome = require(save_at, "that checkpoint is skipped, the turn it was taken for goes on",
                               "a refused save must be said to be skipped", where="checkpoint_admit")
        if 0 <= save_reserve and 0 <= skip_outcome and skip_outcome < save_reserve:
            fail("the save's outcome text must follow its reserve question")
    if restore_at is not None:
        require(restore_at, 'checkpoint_reserve("before checkpoint restore", from, price,',
                "a restore must be admitted through checkpoint_reserve", where="checkpoint_restore")
        require(restore_at, "this restore is refused",
                "a refused restore must be said to be refused: a run cannot read a record halfway",
                where="checkpoint_restore")
        if "checkpoint_reserve(\"before checkpoint save\"" in restore_at:
            fail("checkpoint_restore uses the save's reserve question")

    # 4: the restore prints what it cost, after the restore, and a cost above its price is not a failure.
    if restore_at is not None:
        restore_call = require(restore_at, "conversation_checkpoint_restore(checkpoint, s, g, err)",
                               "the restore must call the core restore", where="checkpoint_restore")
        print_fields(restore_at, "restore", "checkpoint_restore")
        measured = restore_at.find("const uint64_t measured = std::max(host, device);")
        if measured < 0:
            fail("checkpoint_restore must measure its own drop as max(host_drop, device_drop)")
        elif restore_call >= 0 and measured < restore_call:
            fail("checkpoint_restore must measure after the restore it is pricing")
        require(restore_at, "const auto to = strata::core::admission::read_facts(primary_device);",
                "checkpoint_restore must read the facts it measures from", where="checkpoint_restore")
        if "memory(\"after checkpoint restore\"" in restore_at:
            fail("checkpoint_restore must not gate its measurement behind a memory() reading that already "
                 "succeeded - that ends a request that worked")
    save_body = lambda_body(text, "checkpoint_save")
    if save_body is not None:
        print_fields(save_body, "save", "checkpoint_save")

    # 5: genuine failures still fail closed.
    require(restore_at or "", "if (!strata::core::conversation_checkpoint_restore(checkpoint, s, g, err)) return false;",
            "a restore the model side refuses must be refused", where="checkpoint_restore")
    require(restore_at or "", "failstop(\"serving checkpoint restore completion unknown\")",
            "a restore whose asynchronous save never completed must fail-stop", where="checkpoint_restore")
    adapter_src = strip_comments(ADAPTER.read_text(encoding="utf-8"))
    require(adapter_src, 'check_memory("before serving checkpoint restore"',
            "the adapter must ask for the suffix-page receipt's room before it restores", where="the adapter")

    # 6: the startup accounting is untouched, and every charge it makes lands before the serving callbacks.
    callbacks_at = text.index("auto clear_model = [&](")
    startup = [
        'charge("private", 0, start, private_state_done, private_budget);',
        'charge("state after the owner-private MTP allocations", 0, mtp_state_done, prior, 0);',
        'charge("private", 0, start, prior, private_budget);',
        'charge("prefill", b, prior, prefill_done, pf_bytes[b]);',
        'charge("warmup", b, warm_base, warm_done, 0);',
        'charge("final", 0, prior, after, 0);',
        'charge("verifier", b, prefill_done, verifier_init_done, vf_bytes[b]);',
        'charge("serving penalty history", 0, hist_from, hist_to, orin_hist_slots * sizeof(int32_t));',
        'charge("owner-private MTP state", 0, before_mtp, after_mtp, load_budget);',
    ]
    for label in startup:
        at = text.find(label)
        if at < 0:
            fail(f"the startup charge {label!r} is gone: this change removes a runtime charge, not the startup one")
        elif at > callbacks_at:
            fail(f"the startup charge {label!r} now sits after the serving callbacks: the accounting moved")
    total = len(re.findall(r"charge\(\"", text[:callbacks_at]))
    after = len(re.findall(r"charge\(\"", text[callbacks_at:pump_at]))
    if after:
        fail(f"{after} charge() site(s) sit between the serving callbacks and the wire pump")
    if total != 12:
        fail(f"{total} labelled charge() sites sit before the serving callbacks; expected the 12 startup ones")

    if problems:
        print(f"\ncheck_orin_serving_checkpoint_accounting: {problems} problem(s)")
        return 1
    print("check_orin_serving_checkpoint_accounting: checkpoint save and restore are reserve-checked and printed; "
          "no per-request serving callback charges the startup allowance")
    return 0


if __name__ == "__main__":
    sys.exit(main())
