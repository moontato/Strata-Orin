// src/core/checkpoint_policy_test.cpp - what --checkpoint-policy adaptive remembers, and what it refuses to remember.
//
// Pure arithmetic over token counts: no CUDA, no device, no model, no serve loop.  The rule it checks:
//
//   1. unset, "fixed", or an unrecognised value: the fixed policy, and a value it did not understand is reported;
//   2. a replayed-from position is kept at most once, ascending, and at most kMaxTargets of them;
//   3. a position shallower than --prompt-cache-root (default 2048) is not turned into a target, and that is counted
//      rather than swallowed;
//   4. the distance a checkpoint is judged by is the distance to the NEAREST target, so a checkpoint that covers one
//      target is not dropped because it is far from the other.
#include "strata/core/checkpoint_policy.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

using namespace strata::core::checkpoint_policy;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int main() {
    check(kMaxTargets == 2, "two learned positions, no more: a policy that keeps everything is a leak");
    check(kMinTarget == 2048, "the shallow floor is upstream's --prompt-cache-root default, not a new number");

    {   // 1. the switch
        bool typo = true;
        check(from_env(nullptr, &typo) == Policy::Fixed && !typo, "no value given: fixed, and no complaint");
        typo = true;
        check(from_env("", &typo) == Policy::Fixed && !typo, "an empty value: fixed, and no complaint");
        typo = true;
        check(from_env("fixed", &typo) == Policy::Fixed && !typo, "\"fixed\": fixed");
        typo = false;
        check(from_env("adaptive", &typo) == Policy::Adaptive && !typo, "\"adaptive\": adaptive");
        typo = false;
        check(from_env("adaptive1", &typo) == Policy::Fixed && typo, "\"adaptive1\": fixed, and the typo is reported");
        typo = false;
        check(from_env("Adaptive", &typo) == Policy::Fixed && typo, "'Adaptive' with a capital A: reported, not guessed");
    }

    {   // 2. learned positions: once each, ascending, capped
        Learned l;
        l.observe(16384, 2048);
        l.observe(8192, 2048);
        l.observe(8192, 2048);
        check(l.targets == std::vector<int64_t>({8192, 16384}), "out-of-order observes land ascending");
        check(l.repeats == 1, "the same position observed twice is one target, and the repeat is counted");
        check(l.observed == 3, "every observe is counted, including the one that changed nothing");
        l.observe(32768, 2048);
        check(l.targets == std::vector<int64_t>({16384, 32768}), "the third position replaces the shallowest (the root is pinned anyway)");
        check(l.targets.size() == kMaxTargets, "the cap holds");
        check(!l.empty(), "a conversation that replayed has targets");
    }

    {   // 3. too shallow for a slot: counted, not silently dropped
        Learned l;
        l.observe(1024, 2048);
        l.observe(2047, 2048);
        check(l.targets.empty(), "positions under the floor are not targets");
        check(l.ignored_shallow == 2 && l.observed == 2, "and the two refusals are in the figures the engine prints");
        check(l.empty(), "so the policy still chooses nothing: the plain rule runs");
        Learned d;
        d.observe(4096, 0);       // a caller that passed no floor gets the documented one
        check(d.targets == std::vector<int64_t>({4096}), "floor 0 falls back to kMinTarget, not to 0");
        Learned z;
        z.observe(0, 2048);
        check(z.targets.empty() && z.ignored_shallow == 1, "a cold read from token 0 is not a target: the root covers it");
    }

    {   // 4. the distance a checkpoint is judged by
        Learned l;
        l.targets = {8192, 40960};
        check(l.nearest_distance(8192) == 0, "a checkpoint exactly on a target is as near as it can be");
        check(l.nearest_distance(40960) == 0, "the other target counts the same way");
        check(l.nearest_distance(8692) == 500, "500 tokens past the first target");
        check(l.nearest_distance(12000) == 3808, "nearest means the closest of the two, not the first listed");
        check(l.nearest_distance(24576) == 16384, "the midpoint is as far from one as from the other");
        check(l.nearest_distance(1000) == 7192, "shallower than every target still has a distance");
        Learned e;
        check(e.nearest_distance(1000) == (size_t) -1, "nothing learned: no distance, so the caller falls back to its plain rule");
    }

    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
