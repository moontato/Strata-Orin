// src/core/mem_admission_test.cpp - the admission decision, arithmetic only (no GPU, no allocation).
//
// The cases are the ones that a start actually lands on: an integrated board with one pool, a card and a system
// pool, a missing figure, and the two mistakes the header exists to avoid - charging a device line and a host line
// against two budgets when they are the same RAM, and subtracting a reserve twice.
#include "strata/core/mem_admission.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <vector>

using namespace strata::core::admission;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
static const uint64_t GiB = 1ull << 30, MiB = 1ull << 20;

static Facts orin_facts() {
    Facts f;
    f.ok = true;
    f.unified = true;
    f.device_known = true;
    f.host_known = true;
    f.ram_total = 61 * GiB;
    f.ram_available = 30 * GiB;   // what the board had free before the engine allocated anything
    f.device_total = 30 * GiB;    // cudaMemGetInfo's total on Orin reports the system RAM
    f.device_free = 26 * GiB;     // the aperture room left at that moment
    f.reserve = 8 * GiB;
    f.source = "test";
    return f;
}

int main() {
    // The reserve has its own environment variable (STRATA_UMA_RESERVE_GIB, shared with the expert-cache cap): the
    // tests fix it, and one case below sets it on purpose.  An ambient value in the shell is not part of what is checked.
    setenv("STRATA_UMA_RESERVE_GIB", "", 1);

    // ---- STRATA_MEM_ADMIT ----
    bool complained = false;
    CHECK(mode_from_env(nullptr) == Mode::Off);
    CHECK(mode_from_env("") == Mode::Off);
    CHECK(mode_from_env("strict") == Mode::Strict);
    CHECK(mode_from_env("1") == Mode::Strict);
    CHECK(mode_from_env("advisory") == Mode::Advisory);
    CHECK(mode_from_env("stricty", &complained) == Mode::Off && complained);   // a typo is neither a policy nor a pass
    complained = false;
    CHECK(mode_from_env("off", &complained) == Mode::Off && complained);

    // ---- the reserve, subtracted once ----
    CHECK(reserve_bytes(61 * GiB, nullptr) == 8 * GiB);            // the larger of 8 GiB and 8% of 61 GiB
    CHECK(reserve_bytes(128 * GiB, nullptr) == (128 * GiB) / 100 * 8);  // 8% = 10,241 MiB, larger than the 8 GiB floor
    CHECK(reserve_bytes(61 * GiB, "0") == 0);                       // the no-reserve case: price against all of it
    CHECK(reserve_bytes(61 * GiB, "12") == 12 * GiB);
    CHECK(reserve_bytes(61 * GiB, "2.5") == (uint64_t) (2.5 * (double) GiB));
    CHECK(reserve_bytes(61 * GiB, "-4") == 8 * GiB);               // a negative reserve is not a reserve
    CHECK(reserve_bytes(61 * GiB, "eight") == 8 * GiB);            // unparseable falls back to the rule
    setenv("STRATA_UMA_RESERVE_GIB", "4", 1);
    CHECK(reserve_bytes(61 * GiB, nullptr) == 4 * GiB);            // the expert-cache reserve's own variable is the one read
    CHECK(reserve_bytes(61 * GiB, "12") == 12 * GiB);              // STRATA_MEM_RESERVE_GIB still wins over it
    setenv("STRATA_UMA_RESERVE_GIB", "", 1);

    const Facts f = orin_facts();

    // ---- one shared pool: a device line and a host line are the SAME memory ----
    std::vector<Line> two_sessions;
    two_sessions.push_back(Line{"session 0 device K/V + state", 4 * GiB + 900 * MiB, 0, 0, false});
    two_sessions.push_back(Line{"session 0 host K/V copy", 0, 2 * GiB + 600 * MiB, 0, false});
    two_sessions.push_back(Line{"session 1 device K/V + state", 4 * GiB + 900 * MiB, 0, 0, false});
    two_sessions.push_back(Line{"session 1 host K/V copy", 0, 2 * GiB + 600 * MiB, 0, false});
    Plan p = evaluate(f, two_sessions, Mode::Strict, 4 * GiB + 900 * MiB + 2 * GiB + 600 * MiB, "session");
    CHECK(p.admit);
    CHECK(p.charge == 15288 * MiB);   // 2 x 4,996 MiB device + 2 x 2,648 MiB host
    CHECK(p.budget == 22 * GiB);                          // min(device_free 26, MemAvailable 30 - reserve 8)
    CHECK(p.budget != 14 * GiB);                          // NOT 30 - 8 - 8: the reserve taken twice
    CHECK(p.growth == 0);
    CHECK(p.fit_units == 2);                              // informational only: 22,528 / 7,644 MiB a session

    // the same two sessions at the size the operator is actually running: two 262,144-cell contexts
    std::vector<Line> tight;
    tight.push_back(Line{"session 0 device K/V + state", 4 * GiB + 900 * MiB, 0, 0, false});
    tight.push_back(Line{"session 1 device K/V + state", 4 * GiB + 900 * MiB, 0, 0, false});
    tight.push_back(Line{"host KV copies (2 sessions)", 0, 5 * GiB + 200 * MiB, 0, false});
    tight.push_back(Line{"expert arena", 0, 8 * GiB, 0, false});
    tight.push_back(Line{"ple / conv history x2", 0, 3 * MiB, 0, false});
    Plan pt = evaluate(f, tight, Mode::Strict, 2 * (4 * GiB + 900 * MiB), "session");
    CHECK(!pt.admit);
    CHECK(pt.charge == 23507 * MiB);
    CHECK(pt.short_by == 979 * MiB);
    CHECK(pt.fit_units == 2);

    // the same start when the pool really is big enough, and what a refusal must report
    Facts big = f;
    big.device_free = 40 * GiB;
    big.ram_available = 52 * GiB;
    Plan pb = evaluate(big, tight, Mode::Strict, 2 * (4 * GiB + 900 * MiB), "session");
    CHECK(pb.admit && pb.budget == 40 * GiB && pb.short_by == 0);
    Facts small = f;
    small.device_free = 9 * GiB;                          // production was already running when this start was asked
    Plan ps = evaluate(small, tight, Mode::Strict, 0, "session");
    CHECK(!ps.admit && ps.budget == 9 * GiB && ps.short_by == 14291 * MiB);

    // ---- a start that is only a plan: address space is reported, never charged ----
    std::vector<Line> virt;
    virt.push_back(Line{"elastic K/V address space", 0, 0, 8 * GiB, false});
    virt.push_back(Line{"elastic K/V mapped now", 12 * MiB, 0, 0, false});
    virt.push_back(Line{"elastic K/V growth to 262,144 cells", 2 * GiB, 0, 0, true});
    Plan pv = evaluate(f, virt, Mode::Strict, 0, "session");
    CHECK(pv.virtual_demand == 8 * GiB);
    CHECK(pv.charge == 2 * GiB + 12 * MiB);              // the reservation is not in the charge
    CHECK(pv.growth == 2 * GiB);                          // but the growth is reported, separately
    CHECK(pv.admit && pv.budget == 22 * GiB);

    // growth that does not fit is a refusal, because it is memory the requests will need
    std::vector<Line> grow;
    grow.push_back(Line{"mapped at start", 20 * MiB, 0, 0, false});
    grow.push_back(Line{"growth to the full context", 25 * GiB, 0, 0, true});
    Plan pg = evaluate(f, grow, Mode::Strict, 0, "session");
    CHECK(!pg.admit && pg.charge == 25 * GiB + 20 * MiB && pg.short_by == 3 * GiB + 20 * MiB);

    // ---- a missing figure is a refusal, in strict mode ----
    Facts no_host = f;
    no_host.ok = false;
    no_host.host_known = false;
    no_host.why = "MemAvailable did not answer";
    Plan pn = evaluate(no_host, two_sessions, Mode::Strict, 0, "session");
    CHECK(!pn.admit && pn.charge == 0 && pn.note.find("MemAvailable") != std::string::npos);
    Plan pn_adv = evaluate(no_host, two_sessions, Mode::Advisory, 0, "session");
    CHECK(!pn_adv.admit && pn_adv.mode == Mode::Advisory);   // the caller prints it and starts anyway; the note stands

    // ---- discrete card: two budgets, and the shortfall is the worse of the two ----
    Facts d = f;
    d.unified = false;
    d.device_total = 24 * GiB; d.device_free = 10 * GiB;
    d.ram_available = 40 * GiB;
    std::vector<Line> dl;
    dl.push_back(Line{"card: weights + KV", 9 * GiB, 0, 0, false});
    dl.push_back(Line{"host: expert arena", 0, 38 * GiB, 0, false});
    Plan pd = evaluate(d, dl, Mode::Strict, 0, "session");
    CHECK(!pd.admit && pd.device_budget == 10 * GiB && pd.host_budget == 32 * GiB && pd.short_by == 6 * GiB);
    dl.push_back(Line{"host: expert arena (bigger)", 0, 4 * GiB, 0, false});
    Plan pd2 = evaluate(d, dl, Mode::Strict, 0, "session");
    CHECK(!pd2.admit && pd2.short_by == 10 * GiB);       // 42 GiB of host against 32 GiB
    std::vector<Line> dl2;
    dl2.push_back(Line{"card", 14 * GiB, 0, 0, false});
    dl2.push_back(Line{"host", 0, 1 * GiB, 0, false});
    Plan pd3 = evaluate(d, dl2, Mode::Strict, 0, "session");
    CHECK(!pd3.admit && pd3.short_by == 4 * GiB);        // the card's shortfall, not the host's
    CHECK(pd3.fit_units == 0);

    // ---- an unknown pool question is not a strict pass ----  cudaDevAttrIntegrated not answering, a SYCL build with no
    // such attribute, a gfx906 HIP build with none either: the figures exist, but whether they are ONE pool or two is
    // not known, and the two-pool arithmetic would call a shared board's over-commitment a fit.
    Facts u = f;
    u.unified = false;
    u.integrated_seen = -1;                       // nobody answered
    std::vector<Line> ul;
    ul.push_back(Line{"device arenas + pinned K/V", 20 * GiB, 12 * GiB, 0, false});
    Plan pu = evaluate(u, ul, Mode::Strict, 0, "conversation");
    CHECK(pu.device_budget == 26 * GiB && pu.host_budget == 22 * GiB);   // the arithmetic was computed and is printed
    CHECK(pu.device_demand == 20 * GiB && pu.host_demand == 12 * GiB);   // and it would fit, line by line
    CHECK(!pu.admit);                                                     // refused anyway: the question is unanswered
    CHECK(pu.note.find("integrated status is unknown") != std::string::npos);
    CHECK(pu.note.find("STRATA_MEM_UNIFIED") != std::string::npos);
    Plan pu_adv = evaluate(u, ul, Mode::Advisory, 0, "conversation");
    // Advisory computes the two-pool arithmetic and does NOT refuse - that is what advisory means - but the note names
    // the assumption, so nobody reads "it fits" as an answer to a question that was never answered.
    CHECK(pu_adv.admit && pu_adv.note.find("integrated status is unknown") != std::string::npos);
    Facts u0 = u;
    u0.integrated_seen = 0;                        // the same numbers, with the question answered outright
    Plan pu0 = evaluate(u0, ul, Mode::Strict, 0, "conversation");
    CHECK(pu0.admit && pu0.note.find("integrated status is unknown") == std::string::npos);   // so this refusal is arithmetic, not caution

    // ---- advisory never refuses, and never changes a number on the engine's behalf ----
    Plan pa = evaluate(small, tight, Mode::Advisory, 0, "session");
    // Advisory computes the same verdict and reports it; the CALLER starts anyway.  `admit` is what strict acts on.
    CHECK(!pa.admit && pa.mode == Mode::Advisory && pa.budget == 9 * GiB && pa.charge == 23507 * MiB);

    // ---- saturation: two absurd lines must not wrap into a pass ----
    std::vector<Line> huge;
    huge.push_back(Line{"a", ~0ull - 100, 0, 0, false});
    huge.push_back(Line{"b", ~0ull - 100, 0, 0, false});
    Plan ph = evaluate(f, huge, Mode::Strict, 0, "session");
    CHECK(ph.charge == ~0ull && !ph.admit && ph.short_by > 0);

    // ---- the ledger text carries the arithmetic a person needs to change a number ----
    std::string text = render(ps, small, "start");
    CHECK(text.find("strict") != std::string::npos);
    CHECK(text.find("one shared pool") != std::string::npos);
    CHECK(text.find("short by 13.96 GiB") != std::string::npos);
    CHECK(text.find("expert arena") != std::string::npos);
    CHECK(text.find("reserve 8192 MiB") != std::string::npos);
    CHECK(text.find("available 30720 MiB") != std::string::npos);
    std::string text2 = render(pb, big, "start");
    CHECK(text2.find("short by") == std::string::npos);   // admitted: no shortfall line
    // Which point of the start a ledger prices is part of the line, because two asks price different commitments and
    // the second one's budget is what the first one's allocations left.
    std::string text3 = render(ps, small, "before the batch slots");
    CHECK(text3.find("before the batch slots") != std::string::npos);
    std::string text4 = render(pu, u, "before the sessions' arenas");
    CHECK(text4.find("before the sessions' arenas") != std::string::npos);
    CHECK(text4.find("integrated status is unknown") != std::string::npos);

    if (fails == 0) std::printf("mem_admission_test: all checks passed\n");
    return fails == 0 ? 0 : 1;
}
