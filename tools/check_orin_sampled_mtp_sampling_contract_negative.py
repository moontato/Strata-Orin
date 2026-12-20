#!/usr/bin/env python3
"""check_orin_sampled_mtp_sampling_contract_negative.py - every defect the sampling-contract rules are for.

tools/check_orin_sampled_mtp_sampling_contract.py reads the sampled-MTP lane's own witness (the sampling each admitted
owner carries, and each wave's draft against the target row's own sample), the acceptance rule that witness is read
against, and the verifier's per-row sampling, out of the source.  A rule that never fires is not a rule, so this file
stages each defect in a copy of the four files the guard reads and requires the guard to name it.  The staged tree holds
only what the guard reads; nothing here is built or run.

Mutations:
 1  the witness always on, whatever the environment says
 2  the witness on unless the variable says otherwise (the default path changes)
 3  the switch re-read on every call instead of once
 4  the adapter never arms the witness
 5  the adapter's witness flag on by default
 6  the per-wave log unbounded
 7  the wave line stops naming the target row's own sample
 8  the wave line stops naming whether the draft was accepted
 9  the owner line reports default sampler parameters instead of that owner's
10  the wave line printed before the resolution it reports
11  a draft accepted against the wrong row's sample
12  a rejected draft replaced by the wrong row's sample
13  every row of a window drawing at the first row's position
14  a plain greedy row no longer keeping the window's argmax token
15  a new reading dropped from the host battery

Exit 0 when the unmutated copy passes and every mutation is caught and named.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GUARD = ROOT / "tools" / "check_orin_sampled_mtp_sampling_contract.py"
ADAPTER_REL = "engine/include/strata/program/orin_shared_mtp_cuda.hpp"
PLAN_REL = "engine/include/strata/core/sampled_mtp_batch.hpp"
VERIFY_REL = "engine/src/core/verify.cpp"
TEST_REL = "engine/tests/core/sampled_mtp_batch_test.cpp"
FILES = (ADAPTER_REL, PLAN_REL, VERIFY_REL, TEST_REL)

WAVE_PRINT = ('            if (wave_witness_ && wave_witness_lines_ < kWaveWitnessCap) {\n'
              '                ++wave_witness_lines_;\n')
RESOLVE_CALL = '        if (!sampled::resolve(plan, targets_.data()'


def stage(tree):
    for name in FILES:
        source = ROOT / name
        target = tree / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    tools = tree / "tools"
    tools.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(GUARD, tools / GUARD.name)


def run(tree):
    return subprocess.run([sys.executable, str(tree / "tools" / GUARD.name)], capture_output=True, text=True)


def move_witness(text):
    """Lift the per-wave witness print above the resolution it reports - the order that would report -1 rows."""
    start = text.find(WAVE_PRINT)
    if start < 0:
        raise SystemExit(f"mutation {label}: the wave witness block is not where this file expects")
    end = text.find("\n            }\n", start) + len("\n            }\n")
    block = text[start:end]
    text = text[:start] + text[end:]
    at = text.find(RESOLVE_CALL)
    if at < 0:
        raise SystemExit(f"mutation {label}: the resolve call is not in the staged copy")
    return text[:at] + block + text[at:]


def mutate(tree, name, pairs):
    path = tree / name
    text = original = path.read_text(encoding="utf-8")
    if pairs == "MOVE_WITNESS_BEFORE_RESOLVE":
        text = move_witness(text)
    for old, new in (pairs if pairs != "MOVE_WITNESS_BEFORE_RESOLVE" else []):
        if old not in text:
            raise SystemExit(f"mutation {label} cannot be staged in {name}: {old[:60]!r} is not there")
        text = text.replace(old, new, 1)
    if text == original:
        raise SystemExit(f"mutation {label} changed nothing")
    path.write_text(text, encoding="utf-8")


MUTATIONS = [
    ("witness always on", ADAPTER_REL,
     [('const char* v = std::getenv("STRATA_MTP_WITNESS");', '(void) 0;')],
     "not read from STRATA_MTP_WITNESS"),
    ("witness on unless told off", ADAPTER_REL,
     [("return v != nullptr && v[0] == '1' && v[1] == '\\0';", "return v == nullptr || v[0] == '0';")],
     "not on for exactly the value 1"),
    ("switch re-read every call", ADAPTER_REL,
     [("static const bool on = [] {", "const bool on = [] {")],
     "re-reads its switch instead of reading it once"),
    ("adapter never arms it", ADAPTER_REL,
     [("        wave_witness_ = wave_witness_requested();\n", "")],
     "never arms the wave witness"),
    ("flag on by default", ADAPTER_REL,
     [("bool wave_witness_ = false;", "bool wave_witness_ = true;")],
     "not off by default"),
    ("unbounded log", ADAPTER_REL,
     [("wave_witness_lines_ < kWaveWitnessCap", "wave_witness_lines_ < (1ULL << 40)")],
     "no bound"),
    ("no target sample in the wave line", ADAPTER_REL,
     [('"current=%d draft=%d target_first=%d target_last=%d accepted=%d emitted=%u "',
       '"current=%d draft=%d target_last=%d accepted=%d emitted=%u "')],
     "does not name target_first"),
    ("no acceptance flag in the wave line", ADAPTER_REL,
     [('accepted=%d emitted=%u "', 'emitted=%u "')],
     "does not name accepted"),
    ("owner line reports defaults", ADAPTER_REL,
     [("owner.sampling.temperature", "strata::kernels::SamplerParams{}.temperature")],
     "does not read the sampling that owner's state carries"),
    ("wave line before the resolution", ADAPTER_REL, "MOVE_WITNESS_BEFORE_RESOLVE",
     "printed before the resolution it reports"),
    ("draft accepted against the wrong row", PLAN_REL,
     [("target_samples[group.first] == group.draft", "target_samples[group.first + 1] == group.draft")],
     "accepted only when it is the target row's own sample"),
    ("rejected draft replaced from the wrong row", PLAN_REL,
     [("result.next = target_samples[group.first + (accepted ? 1 : 0)];",
       "result.next = target_samples[group.first + 1];")],
     "pending replacement is no longer the target's own sample"),
    ("every row draws at the first row's position", VERIFY_REL,
     [("        sp.counter = (uint64_t) last_pos_b_[t];\n        if (!pen) sp.penalty_last_n = 0;",
       "        sp.counter = (uint64_t) last_pos_b_[0];\n        if (!pen) sp.penalty_last_n = 0;")],
     "draw row t at row t's position"),
    ("greedy row no longer greedy", VERIFY_REL,
     [("if ((sp.greedy || sp.temperature <= 0.0f) && !pen && !bias) return 0;",
       "if (!pen && !bias) return 0;")],
     "keeps the window's argmax token untouched"),
    ("reading missing from the battery", TEST_REL,
     [("    greedy_wave_resolution_reads_no_seed();\n", "")],
     "never runs greedy_wave_resolution_reads_no_seed"),
]

label = ""


def main():
    global label
    with tempfile.TemporaryDirectory() as home:
        tree = Path(home) / "tree"
        tree.mkdir()
        stage(tree)
        first = run(tree)
        if first.returncode != 0:
            sys.stderr.write(f"the unmutated copy fails:\n{first.stdout}{first.stderr}\n")
            return 1
        caught = 0
        for label, name, pairs, expected in MUTATIONS:
            mutate(tree, name, pairs)
            result = run(tree)
            message = result.stdout + result.stderr
            if result.returncode == 0:
                sys.stderr.write(f"mutation '{label}' passed the guard\n")
                return 1
            if expected not in message:
                sys.stderr.write(f"mutation '{label}' was refused without naming it: {message.strip()[:300]}\n")
                return 1
            caught += 1
            shutil.rmtree(tree)
            tree.mkdir()
            stage(tree)
        sys.stdout.write(f"check_orin_sampled_mtp_sampling_contract_negative: ok - {caught} staged defects, each "
                         "caught and named\n")
        return 0


if __name__ == "__main__":
    sys.exit(main())
