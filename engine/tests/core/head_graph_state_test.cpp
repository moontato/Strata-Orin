// tests/core/head_graph_state_test.cpp - the head state of a CAPTURED WINDOW GRAPH, across replays (#10774).
//
// No GPU, no CUDA, no model: this is the state machine of include/strata/core/head_graph_state.hpp, run against the
// sequence Verifier::run() uses.  It exists because the bug it guards is invisible to any single-window test: a
// captured bit-plane head writes only the picks (m_out_), never head_logits_, and a sampled window rebuilds the
// logits from head_mixed_ and clears the live flag.  If the flag were one bool on the Verifier, the second token of
// the same conversation would replay that same graph with the flag already false, skip the rebuild, and sample from
// the FIRST token's logits.  Test 3 is that sequence, three tokens long.
#include "strata/core/head_graph_state.hpp"

#include "strata/kernels/verify_kernels.hpp"

#include <cstdio>
#include <string>

namespace {
int checks = 0, failures = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { ++failures; std::fprintf(stderr, "FAIL: %s\n", what); }
}
using strata::core::HeadGraphState;
using G = HeadGraphState;

/// What Verifier does per window, in the order it does it: the launch site names the graph's head state, and the
/// sampled consumer rebuilds only when that says the graph wrote picks only.  `rebuilds` counts the head passes,
/// which is the cost the sampled lane pays and the thing a stale flag would silently skip.
struct WindowRun {
    HeadGraphState graphs;
    bool live = false;                    // Verifier::head_bitplane_used_
    int rebuilds = 0, launches = 0, samples = 0;
    void capture(int bank, int sel, int t, bool bitplane) {
        graphs.record(bank, sel, t, bitplane);
        live = bitplane;                  // capture ran record_window, which set the flag itself
    }
    void launch(int bank, int sel, int t) {
        live = graphs.of(bank, sel, t);   // Verifier::prelaunch / Verifier::run, before cudaGraphLaunch
        ++launches;
    }
    void sampled_window() {               // Verifier::run's re-sample block, then ensure_head_logits
        ++samples;
        if (live) { ++rebuilds; strata::core::head_logits_rebuilt(live); }
    }
};
}   // namespace

int main() {
    static_assert(strata::kernels::kVerifyLongT <= strata::core::kHeadGraphMaxT,
                  "the test table must cover the engine's window widths (verify.hpp asserts the same)");

    // 1. a fresh table says nothing: no window asks for a rebuild it does not need
    {
        HeadGraphState st;
        check(!st.any(), "1: a fresh table holds no bit-plane graph");
        check(!st.of(G::kBankPlain, 0, 1), "1: an uncaptured window answers false");
        check(!st.of(G::kBankTreeNr, 1, strata::core::kHeadGraphMaxT), "1: every bank and width starts false");
    }

    // 2. capture records what record_window did, per graph
    {
        WindowRun w;
        w.capture(G::kBankPlain, 0, 1, true);
        check(w.graphs.of(G::kBankPlain, 0, 1), "2: the solo T=1 graph says it wrote picks only");
        check(!w.graphs.of(G::kBankPlain, 0, 2), "2: its own width says nothing about another width");
        check(!w.graphs.of(G::kBankPlainNr, 0, 1), "2: ... or another bank");
    }

    // 3. THE MULTI-TOKEN REPLAY (the bug #10774 is about): the same bit-plane graph, replayed by three consecutive
    //    sampled tokens of one conversation.  Each replay must ask for its own rebuild.
    {
        WindowRun w;
        w.capture(G::kBankPlain, 0, 1, true);            // the serial lane's one-token window: bit-plane head
        for (int token = 0; token < 3; ++token) {
            w.launch(G::kBankPlain, 0, 1);
            check(w.live, "3: the replay of a bit-plane graph raises the flag again");
            w.sampled_window();
            check(!w.live, "3: the consumer's rebuild clears the live flag for this window only");
            check(w.graphs.of(G::kBankPlain, 0, 1), "3: ... and leaves the captured graph's own state alone");
        }
        check(w.launches == 3 && w.samples == 3, "3: three replays ran");
        check(w.rebuilds == 3, "3: three rebuilds - one per replay (one bool on the Verifier would give one)");
    }

    // 4. a graph that wrote its logits is never rebuilt from
    {
        WindowRun w;
        w.capture(G::kBankPlain, 0, 1, false);           // native_mmvq wrote head_logits_
        for (int token = 0; token < 3; ++token) { w.launch(G::kBankPlain, 0, 1); w.sampled_window(); }
        check(w.rebuilds == 0, "4: a graph that wrote head_logits_ pays no extra head pass");
        check(!w.graphs.any(), "4: and its bank stays saying false");
    }

    // 5. the two graph families the launch sites choose between (solo / tree, doorbell / zero-doorbell)
    {
        check(strata::core::head_bank(false, false) == G::kBankPlain, "5: the solo zero-doorbell bank");
        check(strata::core::head_bank(false, true) == G::kBankPlainNr, "5: the solo doorbell bank");
        check(strata::core::head_bank(true, false) == G::kBankTree, "5: the tree zero-doorbell bank");
        check(strata::core::head_bank(true, true) == G::kBankTreeNr, "5: the tree doorbell bank");
        WindowRun w;
        w.capture(G::kBankPlainNr, 0, 2, true);          // a loan made the stage run the doorbell graph: bit-plane
        w.capture(G::kBankPlain, 0, 2, false);           // the same width in the zero-doorbell bank: logits written
        w.launch(G::kBankPlain, 0, 2);
        check(!w.live, "5: the zero-doorbell replay reads its own graph's state");
        w.launch(G::kBankPlainNr, 0, 2);
        check(w.live, "5: the doorbell replay reads its own");
        check(w.rebuilds == 0, "5: nothing sampled yet, so no rebuild yet");
    }

    // 6. the long-context select variant is a graph of its own
    {
        WindowRun w;
        w.capture(G::kBankPlain, 1, 1, true);            // only [1] captured (STRATA_SELECT_LONG)
        w.launch(G::kBankPlain, 0, 1);
        check(!w.live, "6: [0] says nothing about [1]");
        w.launch(G::kBankPlain, 1, 1);
        check(w.live, "6: [1] knows what it did");
    }

    // 7. a graph evicted for VRAM must not leave an entry that outlives it, and the other widths keep theirs
    {
        WindowRun w;
        w.capture(G::kBankPlain, 0, 1, true);
        w.capture(G::kBankPlain, 0, 2, true);
        w.graphs.forget_entry(G::kBankPlain, 0, 1);      // evict_window_graph's victim
        check(!w.graphs.of(G::kBankPlain, 0, 1), "7: the evicted width says nothing");
        check(w.graphs.of(G::kBankPlain, 0, 2), "7: the widths still captured keep their state");
        w.launch(G::kBankPlain, 0, 1);                   // and its next capture re-records it
        check(!w.live, "7: an evicted graph asks for no rebuild");
        w.capture(G::kBankPlain, 0, 1, false);
        w.launch(G::kBankPlain, 0, 1);
        check(!w.live, "7: a re-captured graph answers with what the new capture did");
    }

    // 8. the loop's visit banks and the single-pass bypass bank carry their graphs' state with them (cyc_select,
    //    select_loop_bypass swap exec_ / exec_nr_ and launched_ / launched_nr_ beside these)
    {
        struct Bank { HeadGraphState state; };
        Bank visit_a, visit_b;
        visit_a.state.record(G::kBankPlain, 0, 1, true);      // visit A captured a bit-plane window
        visit_b.state.record(G::kBankPlain, 0, 1, false);     // visit B captured a logits-writing one
        HeadGraphState loaded = visit_a.state;                // exec_ / exec_nr_ hold A's graphs
        check(loaded.of(G::kBankPlain, 0, 1), "8: the loaded visit replays A's graph");
        visit_a.state = loaded;                               // cyc_select: save the outgoing visit
        loaded = visit_b.state;                               // ... and load the incoming one
        check(!loaded.of(G::kBankPlain, 0, 1), "8: after the swap the replay reads B's graph, not A's");
        visit_b.state = loaded;
        loaded = visit_a.state;
        check(loaded.of(G::kBankPlain, 0, 1), "8: swapping back restores A's state with A's graphs");
    }

    // 9. out-of-range answers false, and a record outside the table is refused rather than wrapping
    {
        HeadGraphState st;
        st.record(G::kBankPlain, 0, 0, true);
        st.record(G::kBankPlain, 0, strata::core::kHeadGraphMaxT + 1, true);
        st.record(G::kBankPlain, 2, 1, true);
        st.record(G::kBanks, 0, 1, true);
        check(!st.any(), "9: nothing was written outside the table");
        check(!st.of(G::kBankPlain, 0, 0), "9: T = 0 answers false");
        check(!st.of(G::kBankPlain, 0, strata::core::kHeadGraphMaxT + 1), "9: a width past the table answers false");
        check(!st.of(G::kBankPlain, 2, 1), "9: a select variant that does not exist answers false");
        check(!st.of(G::kBanks, 0, 1), "9: a bank that does not exist answers false");
        st.record(G::kBankPlain, 0, strata::core::kHeadGraphMaxT, true);
        check(st.of(G::kBankPlain, 0, strata::core::kHeadGraphMaxT), "9: the last width the table has is in it");
    }

    // 10. destroying a stage's graphs clears the table; forget(bank, sel) clears one select variant only
    {
        HeadGraphState st;
        for (int t = 1; t <= 4; ++t) {
            st.record(G::kBankPlain, 0, t, true);
            st.record(G::kBankPlain, 1, t, true);
            st.record(G::kBankTree, 0, t, true);
        }
        st.forget(G::kBankPlain, 1);
        check(!st.of(G::kBankPlain, 1, 2), "10: the variant that was forgotten says nothing");
        check(st.of(G::kBankPlain, 0, 2), "10: the other variant keeps its graphs' state");
        check(st.of(G::kBankTree, 0, 2), "10: and so does the other bank");
        st.clear();
        check(!st.any(), "10: a stage that destroyed every graph holds no state");
    }

    std::printf("head_graph_state_test: %d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
