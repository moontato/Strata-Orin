// include/strata/core/head_graph_state.hpp - which captured window graph wrote head_logits_, and which ran the
// bit-plane LM head straight into the token array.  A table of bools and the rule that keeps it right across
// replays; no CUDA, no GPU (adapted from upstream 1c8ea6ebf, #10774).
//
// WHY THIS EXISTS.  record_window() captures a window's head one of two ways:
//   * native_mmvq, native_mmvq_il or the split head write T rows of logits into head_logits_, and the graph's argmax
//     reads those rows; or
//   * vhead_bitplane_argmax reads the head's bit-plane weights and writes only the T picks, into m_out_.  The graph
//     never writes head_logits_, which then still holds an earlier window's rows.
// A window that samples reads the logits again after its graph replays (Verifier::run: ensure_head_logits, then
// sample_tokens).  It has to know which of the two the graph it just replayed did - and that answer belongs to the
// GRAPH, not to the Verifier.  One bool on the Verifier cannot carry it: ensure_head_logits rebuilds the logits and
// clears the flag, so the second token of the same conversation replays the same bit-plane graph with the flag
// already false, the rebuild is skipped, and the sampler draws from the first token's logits.  Nothing crashes; the
// text is drawn from the wrong distribution.
//
// So: record what a graph did when it is captured, say it again at every launch of that graph, and let the consumer
// clear only the live flag (head_logits_rebuilt).  A window with no captured graph answers false, which is the safe
// answer: it asks for no rebuild.
#pragma once

#include <cstring>

namespace strata::core {

/// One entry per captured window graph: [bank][long-resident variant][window width].  verify.hpp static_asserts this
/// against the engine's own limits (strata::kernels::kVerifyLongT, strata::spec::TreePlan::kMaxT), so a build with a
/// wider window cannot silently index past the table.
inline constexpr int kHeadGraphMaxT = 64;

struct HeadGraphState {
    enum : int { kBankPlain = 0, kBankPlainNr = 1, kBankTree = 2, kBankTreeNr = 3, kBanks = 4 };

    bool bitplane[kBanks][2][kHeadGraphMaxT + 1] = {};   // true: this graph wrote m_out_ and not head_logits_

    static bool holds(int bank, int sel, int t) {
        return bank >= 0 && bank < kBanks && sel >= 0 && sel < 2 && t >= 1 && t <= kHeadGraphMaxT;
    }

    /// capture: what record_window just did for this graph.
    void record(int bank, int sel, int t, bool used) {
        if (holds(bank, sel, t)) bitplane[bank][sel][t] = used;
    }

    /// replay: what the graph about to be launched did when it was captured.  Every launch site asks before anything
    /// in the window can read head_logits_.
    bool of(int bank, int sel, int t) const { return holds(bank, sel, t) && bitplane[bank][sel][t]; }

    /// one captured graph destroyed or evicted: its entry may not outlive it (other window sizes keep theirs)
    void forget_entry(int bank, int sel, int t) {
        if (holds(bank, sel, t)) bitplane[bank][sel][t] = false;
    }
    void forget(int bank, int sel) {
        if (bank < 0 || bank >= kBanks || sel < 0 || sel >= 2) return;
        for (int t = 1; t <= kHeadGraphMaxT; ++t) bitplane[bank][sel][t] = false;
    }
    void forget_bank(int bank) {
        if (bank < 0 || bank >= kBanks) return;
        for (int s = 0; s < 2; ++s) forget(bank, s);
    }
    void clear() { std::memset(bitplane, 0, sizeof bitplane); }

    bool any() const {
        for (int b = 0; b < kBanks; ++b)
            for (int s = 0; s < 2; ++s)
                for (int t = 1; t <= kHeadGraphMaxT; ++t)
                    if (bitplane[b][s][t]) return true;
        return false;
    }
};

/// The bank a window launch uses: the tree graphs or the solo ones, the doorbell variant or the zero-doorbell one
/// (the same two bools every launch site picks its cudaGraphExec_t from).
inline int head_bank(bool is_tree, bool doorbell_off) { return (is_tree ? 2 : 0) + (doorbell_off ? 1 : 0); }

/// ensure_head_logits' rule, in one place: rebuilding head_logits_ from head_mixed_ clears the flag for THIS window.
/// The captured graph's own entry stays as it was, so the next replay of that graph raises the flag again and the
/// rebuild happens once per replay instead of once per conversation.
inline void head_logits_rebuilt(bool& live) { live = false; }

}   // namespace strata::core
