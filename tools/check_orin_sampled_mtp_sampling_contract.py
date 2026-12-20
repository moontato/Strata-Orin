#!/usr/bin/env python3
"""check_orin_sampled_mtp_sampling_contract.py - what the lane was asked, and what it says it did.

The Orin run of 2026-12-20 ran a greedy control (temperature 0) and still saw a shared wave move when only the seed
changed.  Greedy target decoding is seed-independent, so either the lane sampled a row it was asked to decode greedily,
or the run never asked for greedy on that row.  It was the second: the harness's batch requests rebuilt the sealed
sampling themselves, so the control's temperature 0 reached the single-owner cases and never reached a shared wave.
Nothing in the engine explains that run, and nothing in the reading of it was safe to keep.

The fix has two halves, and this screen reads both out of the source on a machine with no CUDA toolkit.

  1  the sampling a wave runs under is readable from the engine itself: one line per admitted owner naming the
     temperature, greedy flag, filters and penalty window that owner's state carries;
  2  so is what each wave decided: one line per owner group naming the position it ran at, the current token, the
     draft it proposed, the target row's own sample for that same position, whether they agreed, what it emitted and
     what it made pending;
  3  both are opt-in (STRATA_MTP_WITNESS), bounded, read from the plan and the resolution that already ran, never
     printed inside a refusal, and silent when the variable is unset - the default path is the last release's;
  4  the rule those lines are read against is unchanged: a draft is accepted only when it is the target row's own
     sample for the draft's position, and a rejected draft is replaced by that same sample, held pending;
  5  the verifier's own row sampling is unchanged and per-row: each row takes its slot's parameters and draws at that
     row's position, and a row whose slot is greedy with no penalty keeps the window's argmax untouched;
  6  the host battery replays greedy seed independence, the equality of a solo stream and a speculating stream over
     the same target samples, and the accepted/rejected facts.

Exit 0 when all hold; exit 77 (skip) when a file these rules span is not in this tree.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ADAPTER = ROOT / "engine" / "include" / "strata" / "program" / "orin_shared_mtp_cuda.hpp"
PLAN = ROOT / "engine" / "include" / "strata" / "core" / "sampled_mtp_batch.hpp"
VERIFY = ROOT / "engine" / "src" / "core" / "verify.cpp"
TEST = ROOT / "engine" / "tests" / "core" / "sampled_mtp_batch_test.cpp"

WAVE_FIELDS = ("slot", "generation", "position", "rows", "current", "draft", "target_first", "target_last",
               "accepted", "emitted", "next", "temperature", "greedy", "penalty_last_n", "seed")
OWNER_FIELDS = ("slot", "generation", "temperature", "greedy", "top_k", "top_p", "min_p", "min_keep",
                "penalty_last_n", "penalty_repeat", "seed", "prompt_tokens", "reply_start")

failed = []


def need(condition, what):
    if not condition:
        failed.append(what)


def read(path):
    if not path.is_file():
        sys.stderr.write(f"check_orin_sampled_mtp_sampling_contract: {path} is not in this tree\n")
        sys.exit(77)
    return path.read_text(encoding="utf-8")


def block(text, start_marker, end_marker):
    """The source between two markers, or an empty string when the start is missing."""
    start = text.find(start_marker)
    if start < 0:
        return ""
    end = text.find(end_marker, start + len(start_marker))
    return text[start:end if end > 0 else len(text)]


def main():
    adapter, plan, verify, test = read(ADAPTER), read(PLAN), read(VERIFY), read(TEST)

    # 1  opt-in, read once, silent when the variable is unset.
    gate = block(adapter, "static bool wave_witness_requested()", "\n    }")
    need('getenv("STRATA_MTP_WITNESS")' in gate, "the wave witness is not read from STRATA_MTP_WITNESS")
    need("v != nullptr && v[0] == '1' && v[1] == '\\0'" in gate,
         "the wave witness is not on for exactly the value 1, which is the value the closed Orin profile admits")
    need("atoi" not in gate, "the wave witness is parsed loosely again, so 1x or 2 would turn a measurement on")
    need("getenv(\"STRATA_MTP_WITNESS\")" in gate, "the wave witness no longer reads the variable the profile admits")
    need("static const bool on" in gate, "the wave witness re-reads its switch instead of reading it once")
    need("wave_witness_ = wave_witness_requested();" in adapter, "the adapter never arms the wave witness")
    need("bool wave_witness_ = false;" in adapter, "the wave witness is not off by default in the adapter")

    # 2  both lines name the facts the reading needs.
    wave_line = block(adapter, '"strata: sampled-MTP wave: slot=%u', ");")
    need(wave_line, "the engine prints no per-wave sampled-MTP witness line")
    for field in WAVE_FIELDS:
        need(f"{field}=" in wave_line, f"the wave witness line does not name {field}")
    owner_line = block(adapter, '"strata: sampled-MTP owner sampling: slot=%u', ");")
    need(owner_line, "the engine prints no per-owner sampled-MTP sampling line")
    for field in OWNER_FIELDS:
        need(f"{field}=" in owner_line, f"the owner sampling line does not name {field}")
    need("owner.sampling.temperature" in owner_line and "owner.sampling.seed" in owner_line,
         "the owner sampling line does not read the sampling that owner's state carries")

    # 3  bounded, and reported as bounded.
    need("kWaveWitnessCap" in adapter and "wave_witness_lines_ < kWaveWitnessCap" in adapter,
         "the wave witness has no bound")
    need("++wave_witness_lines_" in wave_line or "++wave_witness_lines_" in adapter,
         "the wave witness does not count the lines it printed")
    need("sampled-MTP wave witness lines=" in adapter, "the witness never reports how many lines it wrote")
    need(adapter.count("if (wave_witness_)") >= 2 and
         "if (wave_witness_ && wave_witness_lines_ < kWaveWitnessCap)" in adapter,
         "a witness print is not gated on the witness being on")

    # 4  the wave facts come from the plan and the resolution that already ran.
    need("targets_[(size_t) group.first]" in wave_line or "targets_[(size_t) group.first]" in adapter,
         "the wave witness does not report the target row's own sample")
    need("result.accepted_draft" in wave_line and "result.next" in wave_line,
         "the wave witness does not report what the resolution decided")
    resolve_at = adapter.find("sampled::resolve(plan, targets_.data()")
    witness_at = adapter.find('"strata: sampled-MTP wave: slot=%u')
    need(resolve_at >= 0 and witness_at > resolve_at,
         "the wave witness is printed before the resolution it reports")
    need("refuse(\"adapter: sampled-MTP wave" not in adapter and "refuse(\"adapter: sampled-MTP owner" not in adapter,
         "the wave witness is printed from a refusal path")

    # 5  the rule those lines are read against.
    need("const bool accepted = group.count == 2 && target_samples[group.first] == group.draft;" in plan,
         "a draft is no longer accepted only when it is the target row's own sample for its position")
    need("result.next = target_samples[group.first + (accepted ? 1 : 0)];" in plan,
         "the pending replacement is no longer the target's own sample of the row that was refused")
    need("result.committed_cells = group.position + keep;" in plan,
         "the owner's committed cells no longer follow the accepted prefix")

    # 6  the verifier samples each row with that row's own parameters and position.
    sample_rows = block(verify, "bool Verifier::sample_rows(int S, std::string& err)", "\nbool Verifier::")
    draw = block(verify, "int Verifier::slot_row_draw(int S, int t,", "\nbool Verifier::")
    for name, part in (("sample_rows", sample_rows), ("slot_row_draw", draw)):
        need(part, f"verify.cpp no longer defines {name}")
        need("slot_sp_[(size_t) last_rows_[t]]" in part, f"{name} does not take row t's own slot parameters")
        need("sp.counter = (uint64_t) last_pos_b_[t];" in part, f"{name} does not draw row t at row t's position")
        need("sp.greedy || sp.temperature <= 0.0f" in part, f"{name} no longer treats a greedy row as greedy")
    need("if ((sp.greedy || sp.temperature <= 0.0f) && !pen && !bias) return 0;" in draw,
         "a plain greedy row no longer keeps the window's argmax token untouched")

    # 7  the battery replays the three readings.
    for case in ("greedy_wave_resolution_reads_no_seed", "speculating_over_the_same_answers_emits_the_same_stream",
                 "accepted_and_rejected_resolution_names_each_owner_fact"):
        need(f"{case}();" in test, f"the host battery never runs {case}")
        need(f"static void {case}()" in test, f"the host battery has no {case}")

    if failed:
        for item in failed:
            sys.stderr.write(f"FAIL: {item}\n")
        sys.exit(1)
    sys.stdout.write("check_orin_sampled_mtp_sampling_contract: ok - the lane prints the sampling each owner carries "
                     "and the draft/target facts of every wave, opt-in and bounded; acceptance stays equality with the "
                     "target row's own sample; each row draws with its own parameters at its own position; the battery "
                     "replays greedy seed independence, solo/shared stream equality and accepted/rejected facts\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
