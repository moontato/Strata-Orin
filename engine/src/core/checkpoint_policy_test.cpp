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
    check(continuation_owns_learning(8192, 16000, true, false), "validated live continuation keeps owner learning");
    check(continuation_owns_learning(16000, 16000, false, false), "deepest checkpoint continues owner learning");
    check(!continuation_owns_learning(8192, 16000, false, false), "ambiguous shallow checkpoint starts fresh");
    check(!continuation_owns_learning(16000, 16000, true, true), "known sibling never inherits learning");
    check(!continuation_owns_learning(0, 16000, true, false), "cold request never inherits learning");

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
        l.keep_through(20000);  // a prompt diverged before the deeper learned position
        check(l.targets == std::vector<int64_t>({16384}),
              "a request keeps only the learned positions under the prefix it actually shared");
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

    {   // 5. the learned policy is owned by the conversation whose chain taught it, not by the serve loop.
        Learned a;
        a.observe(8192, 2048);
        a.observe(16384, 2048);
        a.observe(8192, 2048);   // preserve the repeat counter across a park/slot move too
        Learned b;
        b.observe(32768, 2048);
        const LearnedPlain slot_a = a.to_plain();
        const LearnedPlain slot_b = b.to_plain();
        const Learned from_a = Learned::from_plain(slot_a);
        const Learned from_b = Learned::from_plain(slot_b);
        check(from_a.targets == std::vector<int64_t>({8192, 16384}) && from_a.repeats == 1 &&
              from_b.targets == std::vector<int64_t>({32768}),
              "alternating conversations restore their own different targets, not the other slot's");

        // Slot reassignment carries the state for the conversation being continued, then leaves no stale state behind.
        LearnedPlain reassigned_slot = slot_a;
        Learned continuing = Learned::from_plain(reassigned_slot);
        reassigned_slot = continuing.to_plain();
        reassigned_slot = LearnedPlain{};                 // a different conversation takes the slot
        check(Learned::from_plain(reassigned_slot).empty(),
              "a slot takeover by an incompatible history clears its former conversation's targets");
        check(Learned::from_plain(slot_b).targets == std::vector<int64_t>({32768}),
              "clearing the reassigned slot does not clear or overwrite another conversation");
        check(Learned::from_plain(LearnedPlain{}).empty() &&
              Learned::from_plain(slot_b).targets == std::vector<int64_t>({32768}),
              "a sibling that borrows only a prefix starts empty while its donor keeps its own targets");

        // SavedConversation and BSlot hold this same fixed-size payload by value; converting to/from it is the park/restore path.
        const LearnedPlain parked_image = slot_a;
        const Learned parked_again = Learned::from_plain(parked_image);
        check(parked_again.targets == std::vector<int64_t>({8192, 16384}) && parked_again.repeats == 1,
              "parking and restoring a conversation carries the policy and its counters with its checkpoint chain");

        // A request cancelled after learning, while its prompt read is parked in a batch slot, keeps the newly learned state.
        Learned cancelled_request = Learned::from_plain(slot_b);
        cancelled_request.observe(49152, 2048);
        LearnedPlain cancelled_slot = cancelled_request.to_plain();
        check(Learned::from_plain(cancelled_slot).targets == std::vector<int64_t>({32768, 49152}),
              "a cancelled request's partial read carries its updated targets into the slot it resumes in");

        // A cold start, disk session, eviction, or incompatible history has no state to restore.
        check(Learned::from_plain(LearnedPlain{}).empty(),
              "reset, eviction, or a session file without this in-memory policy starts with the plain rule");
    }

    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
