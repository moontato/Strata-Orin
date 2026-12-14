#pragma once
// include/strata/core/checkpoint_policy.hpp - what --checkpoint-policy adaptive remembers between requests, and what it
// is allowed to do with it.  Header-only and pure (no CUDA, no device, no model): a conversation's checkpoint chain is a
// vector of token counts and last-use stamps, and this file turns one fact the engine already knows - a request resumed
// at N tokens while state deeper than that existed - into a position worth keeping a checkpoint at.
//
// What it is NOT: it never takes a checkpoint the other policies would not have taken, it never restores anything, and
// it cannot make state that was never saved.  It chooses which of the checkpoints already in the chain leaves when the
// chain is over its budget (strata::program::conv_cache::adaptive_victim), and nothing else.  With nothing learned it is
// the plain policy, item for item.
//
// The two numbers below are upstream's own, not new ones: --prompt-cache-root (default 2048) is the shallowest turn
// boundary upstream is willing to checkpoint, and a chain's budget is --prompt-cache.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::core::checkpoint_policy {

enum class Policy { Fixed, Adaptive };

/// Use the same conservative continuation convention as the parked cache: a matching live state or its deepest
/// checkpoint is a continuation; a shallower checkpoint may be a sibling. The caller must first validate token,
/// image and execution-mode compatibility and must flag known sibling borrows and pinned-prefix branches.
inline bool continuation_owns_learning(int64_t resume, int64_t original_depth, bool matched_live,
                                       bool known_sibling) {
    return resume > 0 && !known_sibling &&
           (matched_live || (original_depth > 0 && resume >= original_depth));
}

/// How many divergence positions one conversation keeps.  The chain's budget is `--prompt-cache` slots; a policy that
/// retained everything it ever learned is not a policy, it is a leak.
constexpr size_t kMaxTargets = 2;

/// A learned position shallower than this is not worth a slot: this is upstream's --prompt-cache-root default (2048),
/// the smallest turn boundary it checkpoints at all.
constexpr int64_t kMinTarget = 2048;

/// `--checkpoint-policy adaptive|fixed`, or STRATA_CHECKPOINT_POLICY.  Fixed is the default and is what the last release
/// did; an unrecognised value is Fixed with `*typo` set, so the engine says it did not take the policy rather than
/// silently running something else.
inline Policy from_env(const char* value, bool* typo) {
    if (typo != nullptr) *typo = false;
    if (value == nullptr || value[0] == '\0') return Policy::Fixed;
    if (std::strcmp(value, "adaptive") == 0) return Policy::Adaptive;
    if (std::strcmp(value, "fixed") == 0) return Policy::Fixed;
    if (typo != nullptr) *typo = true;
    return Policy::Fixed;
}

/// The same state in the fixed-size form a parked conversation holds by value (`SavedConversation::policy_learned`).
/// Plain members on purpose: a parked image is copied and moved by value, and the live SSD-tier entry keeps this payload
/// beside its session file.  The session-file and persistent SSD index formats do not serialize it: a conversation read
/// from either after restart starts with nothing learned, and the retention is then the plain rule, as in the last release.
struct LearnedPlain {
    int64_t count = 0;                                ///< 0..kMaxTargets
    int64_t target[kMaxTargets] = {0, 0};             ///< ascending, the first `count` of them
    int64_t observed = 0;                             ///< reuse stopped short of deeper state, however often
    int64_t ignored_shallow = 0;                      ///< ... of which below the caller's floor
    int64_t repeats = 0;                             ///< ... of which already a target
};

/// The positions this conversation's requests stopped reusing at, deepest last-use order preserved by insertion.
struct Learned {
    std::vector<int64_t> targets;             ///< ascending, unique, at most kMaxTargets
    int64_t observed = 0;                     ///< reuse stopped short of state that existed, however often
    int64_t ignored_shallow = 0;              ///< ... of which below kMinTarget: counted, never dropped silently
    int64_t repeats = 0;                      ///< ... of which already a target

    /// A request resumed at `resume` tokens while the chain held state deeper than that: the deeper checkpoints do not
    /// cover this conversation's prefix, and the next request whose history diverges near here will replay from here.
    /// `min_target` is what the caller is willing to keep a slot for (upstream's --prompt-cache-root).
    void observe(int64_t resume, int64_t min_target) {
        ++observed;
        const int64_t floor = min_target > 0 ? min_target : kMinTarget;
        if (resume < floor) {
            ++ignored_shallow;
            return;
        }
        auto it = std::lower_bound(targets.begin(), targets.end(), resume);
        if (it != targets.end() && *it == resume) {
            ++repeats;
            return;                                            // already kept: nothing to change
        }
        targets.insert(it, resume);
        if (targets.size() > kMaxTargets)
            targets.erase(targets.begin());                   // the shallowest goes: the root is pinned anyway
    }

    /// Distance (in tokens) from `len` to the nearest learned position; SIZE_MAX when there is none, which is what makes
    /// the victim rule fall back to upstream's least-recently-used one instead of inventing a preference.
    size_t nearest_distance(int64_t len) const {
        if (targets.empty()) return (size_t) -1;
        size_t best = (size_t) -1;
        for (const int64_t t : targets) {
            const uint64_t d = (uint64_t) (t > len ? t - len : len - t);
            if (d < best) best = (size_t) d;
        }
        return best;
    }

    bool empty() const { return targets.empty(); }

    /// Once a request chooses a shared prefix at `resume`, positions deeper than it belong to the history this prompt
    /// did not share.  Forget them before learning from the new branch; the remaining targets still describe prefixes
    /// the current conversation actually reuses.
    void keep_through(int64_t resume) {
        targets.erase(std::remove_if(targets.begin(), targets.end(), [resume](int64_t t) { return t > resume; }),
                      targets.end());
    }

    /// Another record of THIS conversation (its parked image, the slot it moved through, a chain merged into this one):
    /// the union, ascending, capped at kMaxTargets with the shallowest going, each position counted once.  `min_target`
    /// is the caller's floor, so a record learned under a shallower --prompt-cache-root cannot push a slot below the
    /// one this start is willing to keep.
    void absorb(const Learned& other, int64_t min_target) {
        const int64_t floor = min_target > 0 ? min_target : kMinTarget;
        for (const int64_t t : other.targets) {
            if (t < floor) { ++ignored_shallow; continue; }
            auto it = std::lower_bound(targets.begin(), targets.end(), t);
            if (it != targets.end() && *it == t) continue;               // both records know this one
            targets.insert(it, t);
        }
        while (targets.size() > kMaxTargets) targets.erase(targets.begin());
    }

    LearnedPlain to_plain() const {
        LearnedPlain p;
        p.count = (int64_t) targets.size();
        for (size_t i = 0; i < targets.size() && i < kMaxTargets; ++i) p.target[i] = targets[i];
        p.observed = observed;
        p.ignored_shallow = ignored_shallow;
        p.repeats = repeats;
        return p;
    }
    static Learned from_plain(const LearnedPlain& p) {
        Learned l;
        const int64_t n = p.count < 0 ? 0 : (p.count > (int64_t) kMaxTargets ? (int64_t) kMaxTargets : p.count);
        for (int64_t i = 0; i < n; ++i) l.targets.push_back(p.target[i]);
        std::sort(l.targets.begin(), l.targets.end());
        l.targets.erase(std::unique(l.targets.begin(), l.targets.end()), l.targets.end());
        l.observed = p.observed;
        l.ignored_shallow = p.ignored_shallow;
        l.repeats = p.repeats;
        return l;
    }
};

}  // namespace strata::core::checkpoint_policy
