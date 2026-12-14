#!/usr/bin/env python3
"""--checkpoint-policy adaptive, compiled and run as src/program/generate.cpp holds it.

generate.cpp itself needs a CUDA toolkit this machine has not got, so the four pieces this policy touches are sliced
out of the file at their own markers and compiled against the real headers they use
(include/strata/program/conv_cache.hpp, include/strata/core/checkpoint_policy.hpp) and a small stand-in for what they
read (a checkpoint chain, the options, the request's token counts).  Nothing here runs a model, a GPU or a conversation:
what is checked is which index the retention picks, and when the engine records a replayed-from position.

Exit 0 when every case answers as stated, 77 when generate.cpp or a compiler is missing (said, not silently passed).
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "engine" / "src" / "program" / "generate.cpp"

SWITCH_START = 'static const char* kCkptPolicyEnv = std::getenv("STRATA_CHECKPOINT_POLICY");'
SWITCH_END = '(docs/CHECKPOINT_RETENTION.md)\\n");'
VICTIM_START = 'const size_t victim = o.prompt_cache_spread'
VICTIM_END = 'tail_flags.get(), pin_flags.get());'
DEEPEST_START = "int64_t deepest_before_resume = 0;"
DEEPEST_END = "deepest_before_resume = std::max(deepest_before_resume, (int64_t) k.ids.size());"
LEARN_START = 'if (ckpt_adaptive && o.prompt_cache_every > 0 && o.prompt_cache > 1) {'
LEARN_END_AFTER = '\n            pp_total = n;'      # where the sliced block ends in generate.cpp: its own closing braces

HEAD = "#include \"strata/program/conv_cache.hpp\"\n#include \"strata/core/checkpoint_policy.hpp\"\n"


def slice_between(src, start, end, tail=""):
    i = src.find(start)
    if i < 0:
        return None
    j = src.find(end, i)
    if j < 0:
        return None
    return src[i:j + len(end) + len(tail)]


PREAMBLE = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

// What the sliced pieces read.  The chain is the same shape conv_cache.hpp's policies are written against.
struct ConvCheckpoint { std::vector<int32_t> ids; };
struct Opts {
    bool prompt_cache_spread = false;
    bool checkpoint_policy_adaptive = CASE_POLICY_FLAG;
    int64_t prompt_cache = CASE_CACHE;
    int64_t prompt_cache_every = CASE_EVERY;
    int64_t prompt_cache_root = CASE_ROOT;
};
static Opts o;
static strata::core::checkpoint_policy::Learned ckpt_learn;
static std::vector<ConvCheckpoint> checks;
static std::vector<uint64_t> stamps;
static std::vector<int64_t> lens;          // the chain's token counts, as generate.cpp builds them for the policy
static std::unique_ptr<bool[]> tail_flags, pin_flags;
static struct Pool { void give(ConvCheckpoint&&) {} } ckpt_pool;      // STRATA_CKPT_POOL, off in these cases
static int64_t resume = CASE_RESUME, n = CASE_N;
[[maybe_unused]] static const char* adaptive_source = "test";
[[maybe_unused]] static bool adaptive_owner_continuation = false, pin_sibling = false;
[[maybe_unused]] static int64_t adaptive_ignored_before = 0, adaptive_repeats_before = 0, req_pin = 0;

static void build_chain() {
    static const int64_t chain_len[] = {1000, 8000, 16000, 24000, 32000, 40000};
    static const uint64_t st[] = {1, 9, 5, 4, 3, 2};                 // newest: index 1, oldest: index 5
    for (size_t i = 0; i < 6; ++i) {
        checks.push_back(ConvCheckpoint{std::vector<int32_t>((size_t) chain_len[i], 7)});
        stamps.push_back(st[i]);
        lens.push_back(chain_len[i]);
    }
    bool t[6] = {false, false, false, false, false, false}, p[6] = {false, false, false, false, false, false};
    const std::vector<int> tail_idx = CASE_TAIL, pin_idx = CASE_PIN;
    for (int i : tail_idx) t[i] = true;
    for (int i : pin_idx) p[i] = true;
    tail_flags.reset(new bool[6]); for (int i = 0; i < 6; ++i) tail_flags[i] = t[i];
    pin_flags.reset(new bool[6]);  for (int i = 0; i < 6; ++i) pin_flags[i] = p[i];
}

static void show_chain(const char* tag) {
    std::printf("%s chain:", tag);
    for (const ConvCheckpoint& k : checks) std::printf(" %zu", k.ids.size());
    std::printf("\n");
}

int main() {
    build_chain();
"""

BODY = r"""
    if (CASE_PRE > 0) ckpt_learn.observe(CASE_PRE, o.prompt_cache_root);      // a conversation that replayed before
    show_chain(ckpt_adaptive ? "adaptive" : "fixed");

    // ---- the retention decision, sliced from generate.cpp ----
{VICTIM}

    show_chain("after");
    std::printf("VICTIM %zu\n", victim);
    std::printf("PLAIN %zu\n", strata::program::conv_cache::eviction_victim(
        stamps.data(), stamps.size(), o.prompt_cache, tail_flags.get(), pin_flags.get()));
    std::printf("SPREAD %zu\n", strata::program::conv_cache::spread_victim(
        lens.data(), stamps.data(), stamps.size(), o.prompt_cache, tail_flags.get(), pin_flags.get()));
    std::printf("targets %zu, ignored %lld\n", ckpt_learn.targets.size(), (long long) ckpt_learn.ignored_shallow);
    (void) resume; (void) n; (void) ckpt_pool;
    return 0;
}
"""

LEARN_BODY = r"""
    // ---- the old chain's depth is captured before off_path drops its suffix ----
{DEEP}
    // ---- what the engine records about this request, sliced from generate.cpp ----
{LEARN}
    std::printf("targets %zu, ignored %lld, observed %lld\n", ckpt_learn.targets.size(),
                (long long) ckpt_learn.ignored_shallow, (long long) ckpt_learn.observed);
    (void) stamps; (void) tail_flags; (void) pin_flags; (void) ckpt_pool; (void) checks;
    return 0;
}
"""

# name, overrides, expectations (must / must_not appear in the case's output)
CASES = [
    ("policy off: a learned position changes nothing",
     dict(CASE_POLICY_FLAG="false", CASE_PRE=40000, CASE_EVERY=16384, CASE_CACHE=5, CASE_ROOT=2048,
          CASE_RESUME=8000, CASE_N=40000, CASE_TAIL="{}", CASE_PIN="{}"),
     dict(where="full", must=["VICTIM 5", "PLAIN 5"], must_not=["no measurement of it exists", "VICTIM 2"])),
    ("--prompt-cache-spread keeps its rule when both are asked for",
     dict(CASE_POLICY_FLAG="true", CASE_PRE=40000, CASE_EVERY=16384, CASE_CACHE=5, CASE_ROOT=2048,
          CASE_RESUME=8000, CASE_N=40000, CASE_TAIL="{}", CASE_PIN="{}", CASE_SPREAD="true"),
     dict(where="full", must=["SPREAD 1", "VICTIM 1"], must_not=["VICTIM 2"])),
    ("adaptive with nothing learned: the plain rule, item for item",
     dict(CASE_POLICY_FLAG="true", CASE_PRE=0, CASE_EVERY=16384, CASE_CACHE=5, CASE_ROOT=2048,
          CASE_RESUME=8000, CASE_N=40000, CASE_TAIL="{}", CASE_PIN="{}"),
     dict(where="full", must=["VICTIM 5", "PLAIN 5", "no measurement of it exists"], must_not=[])),
    ("adaptive with a target at the chain's deepest point: the furthest leaves",
     dict(CASE_POLICY_FLAG="true", CASE_PRE=40000, CASE_EVERY=16384, CASE_CACHE=5, CASE_ROOT=2048,
          CASE_RESUME=8000, CASE_N=40000, CASE_TAIL="{}", CASE_PIN="{}"),
     dict(where="full", must=["VICTIM 2", "PLAIN 5"], must_not=[])),
    ("a pinned checkpoint is not taken by this policy either",
     dict(CASE_POLICY_FLAG="true", CASE_PRE=40000, CASE_EVERY=16384, CASE_CACHE=5, CASE_ROOT=2048,
          CASE_RESUME=8000, CASE_N=40000, CASE_TAIL="{}", CASE_PIN="{4}"),
     dict(where="full", must=["VICTIM 2"], must_not=[])),
    ("the item furthest from every target, when it is pinned, is passed over",
     dict(CASE_POLICY_FLAG="true", CASE_PRE=40000, CASE_EVERY=16384, CASE_CACHE=5, CASE_ROOT=2048,
          CASE_RESUME=8000, CASE_N=40000, CASE_TAIL="{}", CASE_PIN="{2}"),
     dict(where="full", must=["VICTIM 3"], must_not=["VICTIM 2"])),
    ("a tail checkpoint still leaves first under this policy",
     dict(CASE_POLICY_FLAG="true", CASE_PRE=40000, CASE_EVERY=16384, CASE_CACHE=5, CASE_ROOT=2048,
          CASE_RESUME=8000, CASE_N=40000, CASE_TAIL="{3}", CASE_PIN="{}"),
     dict(where="full", must=["VICTIM 3"], must_not=[])),
    ("the chain holds nothing deeper than the resume: nothing learned",
     dict(CASE_POLICY_FLAG="true", CASE_PRE=0, CASE_EVERY=16384, CASE_CACHE=5, CASE_ROOT=2048,
          CASE_RESUME=40000, CASE_N=60000, CASE_TAIL="{}", CASE_PIN="{}"),
     dict(where="learn", must=["targets 0"], must_not=["reuse stopped at"])),
    ("the request re-read less than one checkpoint spacing: nothing learned",
     dict(CASE_POLICY_FLAG="true", CASE_PRE=0, CASE_EVERY=16384, CASE_CACHE=5, CASE_ROOT=2048,
          CASE_RESUME=8000, CASE_N=9000, CASE_TAIL="{}", CASE_PIN="{}"),
     dict(where="learn", must=["targets 0", "observed 0"], must_not=["reuse stopped at"])),
    ("the resume is shallower than --prompt-cache-root: refused, and counted",
     dict(CASE_POLICY_FLAG="true", CASE_PRE=0, CASE_EVERY=16384, CASE_CACHE=5, CASE_ROOT=2048,
          CASE_RESUME=1024, CASE_N=40000, CASE_TAIL="{}", CASE_PIN="{}"),
     dict(where="learn", must=["targets 0", "ignored 1", "observed 1"], must_not=["reuse stopped at"])),
    ("a replay past one spacing with deeper state held: the position is recorded",
     dict(CASE_POLICY_FLAG="true", CASE_PRE=0, CASE_EVERY=16384, CASE_CACHE=5, CASE_ROOT=2048,
          CASE_RESUME=8000, CASE_N=40000, CASE_TAIL="{}", CASE_PIN="{}"),
     dict(where="learn", must=["reuse stopped at 8000 tokens", "targets 1"], must_not=[])),
    ("a cold read at token zero does not learn from the previous chain's depth",
     dict(CASE_POLICY_FLAG="true", CASE_PRE=0, CASE_EVERY=16384, CASE_CACHE=5, CASE_ROOT=2048,
          CASE_RESUME=0, CASE_N=40000, CASE_TAIL="{}", CASE_PIN="{}"),
     dict(where="learn", must=["targets 0", "observed 0"], must_not=["reuse stopped at"])),
    ("an unrecognised STRATA_CHECKPOINT_POLICY value is reported, not guessed",
     dict(CASE_POLICY_FLAG="false", CASE_PRE=40000, CASE_EVERY=16384, CASE_CACHE=5, CASE_ROOT=2048,
          CASE_RESUME=8000, CASE_N=40000, CASE_TAIL="{}", CASE_PIN="{}"),
     dict(where="full", env={"STRATA_CHECKPOINT_POLICY": "adaptive1"},
          must=["neither 'fixed' nor 'adaptive'", "VICTIM 5", "PLAIN 5"],
          must_not=["no measurement of it exists"])),
    ("STRATA_CHECKPOINT_POLICY=adaptive is the same policy as the flag",
     dict(CASE_POLICY_FLAG="false", CASE_PRE=40000, CASE_EVERY=16384, CASE_CACHE=5, CASE_ROOT=2048,
          CASE_RESUME=8000, CASE_N=40000, CASE_TAIL="{}", CASE_PIN="{}"),
     dict(where="full", env={"STRATA_CHECKPOINT_POLICY": "adaptive"},
          must=["VICTIM 2", "PLAIN 5", "no measurement of it exists"], must_not=[])),
    ("the budget of one slot keeps no policy: the oldest leaves",
     dict(CASE_POLICY_FLAG="true", CASE_PRE=40000, CASE_EVERY=16384, CASE_CACHE=1, CASE_ROOT=2048,
          CASE_RESUME=8000, CASE_N=40000, CASE_TAIL="{}", CASE_PIN="{}"),
     dict(where="full", must=["VICTIM 0"], must_not=[])),
]


def main():
    if not GEN.is_file():
        print("SKIPPED: src/program/generate.cpp is not in this tree")
        return 77
    cxx = os.environ.get("CXX", "g++")
    if subprocess.run([cxx, "--version"], capture_output=True).returncode != 0:
        print("SKIPPED: no C++ compiler (set CXX)")
        return 77
    src = GEN.read_text(encoding="utf-8")
    switch = slice_between(src, SWITCH_START, SWITCH_END)
    victim = slice_between(src, VICTIM_START, VICTIM_END)
    li = src.find(LEARN_START)
    lj = src.find(LEARN_END_AFTER, li) if li >= 0 else -1
    learn = src[li:lj] if li >= 0 and lj >= 0 else None
    deepest = slice_between(src, DEEPEST_START, DEEPEST_END)
    for what, piece in (("the policy switch", switch), ("the victim selection", victim),
                        ("the pre-prune chain depth", deepest), ("the record", learn)):
        if piece is None:
            print(f"FAIL: {what} is not in generate.cpp where this guard reads it: the code this guard exists to check "
                  f"is gone or renamed")
            return 1
    for what, piece in (("the policy switch", switch), ("the victim selection", victim), ("the record", learn)):
        if "ckpt_adaptive" not in piece and what != "the record":
            print(f"FAIL: {what} no longer reads the policy this guard checks")
            return 1
    if "bool checkpoint_policy_adaptive = false;" not in src:
        print("FAIL: generate.cpp no longer defaults the checkpoint policy to fixed: an optional retention policy must "
              "not be on by default")
        return 1
    if src.count("adaptive_victim") != 1:
        print(f"FAIL: generate.cpp calls adaptive_victim {src.count('adaptive_victim')} times: the policy chooses which "
              f"checkpoint leaves, at the one place a chain is trimmed")
        return 1
    cv = ROOT / "engine" / "include" / "strata" / "program" / "conv_cache.hpp"
    cp = ROOT / "engine" / "include" / "strata" / "core" / "checkpoint_policy.hpp"
    doc = ROOT / "docs" / "CHECKPOINT_RETENTION.md"
    if not cv.is_file() or not cp.is_file():
        print("SKIPPED: the two headers this policy lives in are not in this tree")
        return 77
    cv_src = cv.read_text(encoding="utf-8")
    body_at = cv_src.find("inline size_t adaptive_victim")
    if body_at < 0:
        print("FAIL: conv_cache.hpp has no adaptive_victim: the policy has no rule to choose by")
        return 1
    body = cv_src[body_at:cv_src.find("}  // namespace strata::program::conv_cache", body_at)]
    first = body[body.find("{") + 1:body.find(";", body.find("{")) + 1]
    if "targets == nullptr || n_targets == 0" not in first or "return eviction_victim" not in first:
        print("FAIL: adaptive_victim no longer falls back to the plain rule before it does anything else: with nothing "
              "learned it must answer exactly what eviction_victim answers")
        return 1
    for need, why in (("i == newest", "the checkpoint just saved is not the victim under this policy either"),
                      ("pinned && pinned[i]", "a pinned shared prefix is not taken by this policy either")):
        if need not in body:
            print(f"FAIL: adaptive_victim dropped `{need}`: {why}")
            return 1
    if "!ckpt_learn.empty()" not in victim:
        print("FAIL: the retention no longer checks that anything was learned before applying the policy: a policy with "
              "nothing learned is the plain rule, and the code should say so where a reader can see it")
        return 1
    if not doc.is_file():
        print("FAIL: docs/CHECKPOINT_RETENTION.md is not there: an opt-in retention policy with no written scope is a "
              "feature nobody can judge")
        return 1
    dtxt = doc.read_text(encoding="utf-8")
    for phrase in ("No board, no model, no server.",
                   "is not a measurement of this code on this hardware",
                   "stays `fixed` until a run like the above says otherwise"):
        if phrase not in dtxt:
            print(f"FAIL: docs/CHECKPOINT_RETENTION.md no longer says {phrase!r}: the scope this policy was checked in "
                  f"has to stay in the document")
            return 1
    if "checkpoint_policy_test" not in (ROOT / "engine" / "CMakeLists.txt").read_text(encoding="utf-8"):
        print("FAIL: checkpoint_policy_test is not registered in engine/CMakeLists.txt: the pure test would not run in a "
              "build")
        return 1
    if '"--checkpoint-policy"' not in src:
        print("FAIL: --checkpoint-policy is not parsed: the policy can only be reached through an environment variable, "
              "which is not what the help text says")
        return 1
    # Ownership is the part a pure victim test cannot see: the learned positions must move with the chain that taught
    # them, not stay on the server loop and silently change the next independent conversation's victim.
    cache_h = ROOT / "engine" / "include" / "strata" / "core" / "conversation_cache.hpp"
    if not cache_h.is_file():
        print("FAIL: SavedConversation's owner header is missing: parked retention state has nowhere to live")
        return 1
    cache_src = cache_h.read_text(encoding="utf-8")
    lifecycle = [
        ("the main session's state is established before park_source is built",
         src.find("checkpoint_policy::Learned ckpt_learn;") < src.find("struct ParkSource")),
        ("ParkSource carries a value copy of the learned state", "checkpoint_policy::LearnedPlain policy_learned;" in src),
        ("SavedConversation owns the parked state by value", "checkpoint_policy::LearnedPlain policy_learned;" in cache_src),
        ("a main-session park takes the current chain's state", "ckpt_learn.to_plain(), loop_key_cached" in src and
         "ckpt_learn.to_plain(), ss" in src),
        ("park_source stores the state on the image it captures", "image.policy_learned = src.policy_learned;" in src),
        ("each batch slot owns its own state", src.count("checkpoint_policy::LearnedPlain policy_learned;") >= 2),
        ("parking a slot uses that slot's state, not the main session's", "sl.checks, sl.cvec, sl.policy_learned" in src),
        ("a valid parked restore gives the main session its own targets",
         "Learned::from_plain(incoming->policy_learned)" in src),
        ("the host-K/V swap parks the outgoing conversation's state before it is exchanged",
         "outgoing.policy_learned = ckpt_learn.to_plain();" in src),
        ("a borrowed prefix from an independent sibling starts empty and leaves the donor's state alone",
         "This request is a sibling that borrowed only a shared prefix" in src and
         "ckpt_learn = strata::core::checkpoint_policy::Learned{};\n                cvec_cached = donor->cvec;" in src),
        ("a slot source installs the state of the chain it returned",
         "Learned::from_plain(\n                        bs[(size_t) slot_source].policy_learned)" in src),
        ("a batch admission transfers the current conversation into its new slot",
         "sl.policy_learned = ckpt_learn.to_plain();   // the learned targets go with the chain put in this slot" in src),
        ("a cancelled partial prompt read carries its current state into the slot it resumes in",
         "sl.policy_learned = ckpt_learn.to_plain();\n                        sl.cached = true;\n                        sl.partial = true;" in src),
        ("a slot read/reassignment preserves the state of the conversation it is continuing",
         "const auto held_policy = sl.policy_learned;" in src and "sl.policy_learned = held_policy;" in src),
        ("a cold or incompatible history clears the prior conversation's targets",
         (lambda a, b: 0 <= a < b and "ckpt_learn = strata::core::checkpoint_policy::Learned{};" in src[a:b])(
             src.find("if (resume == 0) {\n                // No source supplied compatible conversation state"),
             src.find("strata::core::session_zero(ss, g, nullptr, main_cs);",
                      src.find("if (resume == 0) {\n                // No source supplied compatible conversation state")))),
        ("the old chain's deepest state is captured before off-path checkpoints are dropped, and only for a real resume",
         (lambda a, b, c: 0 <= a < b < c)(src.find(DEEPEST_START), src.find("auto off_path =", src.find(DEEPEST_START)),
                                             src.find("checks.erase(std::remove_if(checks.begin(), checks.end(), off_path), checks.end());",
                                                      src.find("auto off_path =", src.find(DEEPEST_START)))) and
         "if (ckpt_adaptive && resume > 0)" in deepest and "deepest_before_resume > resume" in learn),
        ("a branch prunes targets deeper than the shared prefix it actually resumed from",
         "ckpt_learn.keep_through(resume);" in src),
        ("a steering-mode change clears targets learned for the old history",
         "if (want_cvec != cvec_cached)" in src and "ckpt_learn = strata::core::checkpoint_policy::Learned{};\n                live_ok = false;" in src),
        ("a disk session restore starts without in-memory learned policy state",
         "Session files intentionally do not serialize adaptive-retention learning" in src),
        ("non-finite state flush clears learned targets with the live chain",
         "ckpt_learn = strata::core::checkpoint_policy::Learned{};\n                checks.clear();\n                tail_ckpt_len = -1;" in src),
        ("a non-finite batch slot is not kept with its old targets", "sl.policy_learned = {};" in src),
        ("a running slot flushed for non-finite state drops its targets before it finishes",
         "sl.tainted = true;\n                        sl.policy_learned = {};" in src),
        ("a cached slot discarded by the non-finite flush loses its targets",
         "sl.partial = false;\n                        sl.policy_learned = {};" in src),
        ("a parked slot invalidated by fixed-graph padding cannot leave stale targets behind",
         "park_slot((int) b);\n                        bs[b].cached = false;\n                        bs[b].policy_learned = {};" in src),
    ]
    for what, ok in lifecycle:
        if not ok:
            print(f"FAIL: {what}: the retention state is not attached to the same ownership transition as its checkpoint chain")
            return 1
    if "persistent SSD index formats do not serialize it" not in cp.read_text(encoding="utf-8"):
        print("FAIL: the policy state no longer says session-file and persistent SSD formats do not carry it: a restart "
              "must not pretend it restored targets it did not save")
        return 1

    if "checkpoint_at(" in learn:
        print("FAIL: the record block saves a checkpoint: this policy chooses which of the existing ones leaves, it does "
              "not create any")
        return 1

    problems = 0
    with tempfile.TemporaryDirectory() as td:
        inc = str(ROOT / "engine" / "include")
        for num, (name, over, expect) in enumerate(CASES, 1):
            defs = dict(CASE_POLICY_FLAG="false", CASE_SPREAD="false", CASE_PRE=0, CASE_EVERY=16384,
                        CASE_CACHE=5, CASE_ROOT=2048, CASE_RESUME=8000, CASE_N=40000, CASE_TAIL="{}", CASE_PIN="{}")
            defs.update(over)
            defs["CASE_SPREAD"] = over.get("CASE_SPREAD", "false")
            body_head = PREAMBLE.replace("CASE_POLICY_FLAG", defs["CASE_POLICY_FLAG"])
            body = body_head + "\n" + switch + "\n"
            if expect["where"] == "learn":
                body += LEARN_BODY.replace("{DEEP}", deepest).replace("{LEARN}", learn)
            else:
                body += BODY.replace("{VICTIM}", victim)
            body = body.replace("o.prompt_cache_spread", "CASE_SPREAD ? true : o.prompt_cache_spread")
            for k in sorted(defs, key=len, reverse=True):
                body = body.replace(k, str(defs[k]))
            left = [ln for ln in body.splitlines() if any(k in ln for k in defs)]
            if left:
                print(f"FAIL: case {num} left a placeholder in: {left[:3]}")
                problems += 1
                continue
            path = os.path.join(td, f"ckpt_case_{num}.cpp")
            with open(path, "w", encoding="utf-8") as f:
                f.write(HEAD + body)
            exe = os.path.join(td, f"ckpt_case_{num}")
            r = subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Wpedantic", "-I" + inc, "-o", exe, path],
                               capture_output=True, text=True)
            if r.returncode != 0:
                print(f"FAIL [{name}] case {num}: the sliced code does not compile:\n{r.stderr[:2500]}")
                problems += 1
                continue
            env = dict(os.environ)
            env.pop("STRATA_CHECKPOINT_POLICY", None)
            env.update(expect.get("env", {}))
            run = subprocess.run([exe], capture_output=True, text=True, env=env)
            out = run.stdout + run.stderr
            ok = run.returncode == 0
            for m in expect["must"]:
                if m not in out:
                    ok = False
                    print(f"FAIL [{name}] case {num}: {m!r} is missing from its output")
            for m in expect["must_not"]:
                if m in out:
                    ok = False
                    print(f"FAIL [{name}] case {num}: {m!r} appeared when it must not")
            if not ok:
                problems += 1
                print(f"---- case {num} ({name}) output ----\n{out[:2000]}")
            else:
                line = next((ln for ln in out.splitlines() if ln.startswith("VICTIM") or ln.startswith("targets")), "(no answer)")
                print(f"ok  case {num}: {name}: {line}")

    if problems:
        print(f"\ncheck_checkpoint_policy_block_compile: {problems} problem(s)")
        return 1
    print("check_checkpoint_policy_block_compile: the policy switch, the retention choice and the recorded position "
          "compile and answer as generate.cpp states them")
    return 0


if __name__ == "__main__":
    sys.exit(main())
