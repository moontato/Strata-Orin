// include/strata/core/mem_admission.hpp - deciding, before allocating, whether this start's memory exists.
//
// WHAT THE THREE NUMBERS ARE, and why a budget that mixes them is wrong.
//
//   logical capacity     the cells a session may reach (--max-context).  It is not memory; it is what memory will
//                        eventually be needed for.
//   virtual reservation  address space a pool took (VmmRange::reserve).  It costs an address range, not bytes.
//   committed backing    bytes the driver or the kernel has actually handed over: mapped VMM chunks, cudaMalloc'd
//                        pools, pinned host pages.
//
// On a discrete card the committed backing splits into two pools: the card's and the system's.  On an integrated
// board (a Jetson Orin, a DGX Spark, an AMD APU) there is ONE pool: what cudaMemGetInfo calls free is aperture
// room, and what /proc/meminfo calls MemAvailable is the same RAM after everyone else's claims.  Charge a device
// line and a host line against those two figures independently and the same bytes are promised twice, which is how
// a start that "fit" ends killed by the kernel during its first requests.
//
// THE RESERVE IS SUBTRACTED ONCE.  `device_free_bytes()` (src/core/expert_cache.cpp) already raises the device
// figure to MemAvailable minus its own headroom (STRATA_UMA_HEADROOM_GIB).  An admission decision is made from the
// RAW driver figure plus the host figure, with ONE reserve (STRATA_MEM_RESERVE_GIB, default: the same
// uma_desktop_reserve_bytes rule).  Applying both reserves to the same figure would take the system's share out
// twice and refuse a start that fits.
//
// ADVISORY OR STRICT.  STRATA_MEM_ADMIT=advisory prints the ledger and starts anyway - what the expert-cache cap
// does, and not admission.  STRATA_MEM_ADMIT=strict refuses, before anything is allocated, when the committed
// demand does not fit, and also when the memory information it would have priced against is not available: unknown
// is not a pass.  Strict mode never reduces --batch or --max-context on the engine's behalf; it says no, and the
// person decides which number to change.  Unset: nothing here runs and the start is the last release's.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "strata/core/uma_cache.hpp"   // uma_desktop_reserve_bytes: the reserve, implemented once

namespace strata::core::admission {

enum class Mode { Off, Advisory, Strict };

/// STRATA_MEM_ADMIT: "strict" or "1" for strict admission, "advisory" to print and continue, anything else (unset
/// included) for off.  A misspelled value is off and says so, because a typo must not turn into either a refusal
/// policy or a silent pass.
inline Mode mode_from_env(const char* value, bool* complained = nullptr) {
    if (value == nullptr || value[0] == '\0') return Mode::Off;
    const std::string v(value);
    if (v == "strict" || v == "1") return Mode::Strict;
    if (v == "advisory") return Mode::Advisory;
    if (complained) *complained = true;
    return Mode::Off;
}

/// The reserve the system keeps, once.  STRATA_MEM_RESERVE_GIB=<GiB> when given (0 = no reserve); otherwise the
/// reserve the expert-cache cap uses, read from the same variable and computed by the same function
/// (uma_desktop_reserve_bytes in include/strata/core/uma_cache.hpp: STRATA_UMA_RESERVE_GIB, else the larger of 8 GiB
/// and 8% of the RAM).  ONE implementation on purpose: two rules for "what stays free" is how a reserve ends up
/// subtracted twice.
inline uint64_t reserve_bytes(uint64_t total_ram, const char* env_gib) {
    const char* v = (env_gib != nullptr && env_gib[0] != '\0') ? env_gib : std::getenv("STRATA_UMA_RESERVE_GIB");
    return strata::core::uma_desktop_reserve_bytes(total_ram, v);
}

/// What the machine says about its memory, read once at an admission point.  `ok` is false when a figure the
/// decision needs could not be read; a strict decision then refuses rather than assuming.
struct Facts {
    bool ok = false;                  ///< every figure the decision needs is present
    std::string why;                  ///< when !ok: what could not be read
    bool unified = false;             ///< the device's memory IS the system RAM (integrated device)
    int integrated_seen = 1;          ///< how that was learned: 1 shared, 0 separate, -1 nobody answered (see evaluate)
    bool device_known = false;        ///< cudaMemGetInfo answered
    bool host_known = false;          ///< MemAvailable (cgroup-bounded) answered
    uint64_t ram_total = 0;
    uint64_t ram_available = 0;       ///< MemAvailable, bounded by the cgroup when there is one
    uint64_t cgroup_limit = ~uint64_t{0};
    uint64_t device_total = 0;        ///< the RAW driver figure, before any raising to host RAM
    uint64_t device_free = 0;
    uint64_t reserve = 0;             ///< subtracted once, below
    std::string source;               ///< how the figures were read, for the log line
    std::string source_unified;       ///< how the pool question was answered, including "nobody answered"
};

/// The part that talks to the runtime and the OS: defined in src/core/mem_admission.cpp, which
/// cmake/strata_gpu_engine.cmake compiles into strata_engine and engine/sycl/CMakeLists.txt compiles into the SYCL
/// port's engine.  Declared here because a start prices itself with this call; the header keeps CUDA out of sight, so
/// the decision above compiles and runs on a host with no CUDA anywhere.
Facts read_facts(int device_ordinal);

/// One line of what this start will commit.  `device` and `host` are bytes the driver / the kernel will hand over
/// (committed backing); `virtual_bytes` is address space reserved and is reported, never charged.  A line may fill
/// both when a session genuinely holds two copies (a streamed session's VRAM window and its pinned host copy) - on
/// an integrated board the decision charges their SUM against the one pool.
struct Line {
    std::string name;
    uint64_t device = 0;
    uint64_t host = 0;
    uint64_t virtual_bytes = 0;
    bool growth = false;   ///< not needed now, needed when a request gets longer (the elastic K/V's next chunks)
};

struct Plan {
    Mode mode = Mode::Off;
    bool unified = false;
    bool facts_ok = false;
    bool admit = true;              ///< the verdict strict mode acts on; advisory reports it and starts anyway
    uint64_t charge = 0;            ///< committed bytes charged against the budget(s) below
    uint64_t budget = 0;            ///< the unified pool's budget (unified boards)
    uint64_t device_demand = 0, host_demand = 0;
    uint64_t device_budget = 0, host_budget = 0;   ///< discrete cards: two budgets
    uint64_t virtual_demand = 0;
    uint64_t growth = 0;            ///< committed bytes the elastic K/V still has to map
    uint64_t short_by = 0;
    uint64_t fit_units = 0;         ///< informational: how many of the priced unit fit (never applied)
    uint64_t unit_bytes = 0;
    std::string unit;               ///< what that unit is ("session", "batch slot")
    std::vector<Line> lines;
    std::string note;               ///< what was priced and what was not
};

inline uint64_t sat_add(uint64_t a, uint64_t b) {
    constexpr uint64_t kMax = ~uint64_t{0};
    return a > kMax - b ? kMax : a + b;
}

/// The decision.  `unit_bytes` / `unit` are for the informational "how many fit" figure only; a strict decision
/// acts on `admit` and never on `fit_units`.
inline Plan evaluate(const Facts& f, const std::vector<Line>& lines, Mode mode,
                     uint64_t unit_bytes = 0, const std::string& unit = "session") {
    Plan p;
    p.mode = mode;
    p.unified = f.unified;
    p.facts_ok = f.ok;
    p.unit_bytes = unit_bytes;
    p.unit = unit;
    p.virtual_demand = 0;
    for (const Line& l : lines) {
        p.lines.push_back(l);
        p.device_demand = sat_add(p.device_demand, l.device);
        p.host_demand = sat_add(p.host_demand, l.host);
        p.virtual_demand = sat_add(p.virtual_demand, l.virtual_bytes);
        if (l.growth) p.growth = sat_add(p.growth, l.device + l.host);
    }
    if (mode == Mode::Off) { p.admit = true; return p; }   // unset: nothing here runs

    if (!f.ok) {
        // Unknown is not a pass.  A start that proceeds on an unread figure is the failure this exists to avoid.
        p.admit = false;
        p.note = "the memory figures this decision needs are not available: " + (f.why.empty() ? std::string("no source") : f.why);
        return p;
    }

    if (f.unified) {
        const uint64_t host_room = f.ram_available > f.reserve ? f.ram_available - f.reserve : 0;
        p.budget = f.device_free < host_room ? f.device_free : host_room;
        p.charge = sat_add(p.device_demand, p.host_demand);   // one pool: the sum, counted once
        p.admit = p.charge <= p.budget;
        p.short_by = p.admit ? 0 : p.charge - p.budget;
        if (unit_bytes) p.fit_units = p.charge && p.budget ? p.budget / unit_bytes : 0;
        return p;
    }
    p.device_budget = f.device_free;
    p.host_budget = f.ram_available > f.reserve ? f.ram_available - f.reserve : 0;
    p.charge = p.device_demand + p.host_demand;
    const bool dev_ok = p.device_demand <= p.device_budget;
    const bool host_ok = p.host_demand <= p.host_budget;
    p.admit = dev_ok && host_ok;
    p.short_by = std::max(dev_ok ? 0ull : p.device_demand - p.device_budget,
                          host_ok ? 0ull : p.host_demand - p.host_budget);
    if (unit_bytes && p.budget == 0) p.fit_units = 0;
    if (unit_bytes) {
        const uint64_t by_dev = p.device_budget && unit_bytes ? p.device_budget / unit_bytes : 0;
        const uint64_t by_host = p.host_budget && unit_bytes ? p.host_budget / unit_bytes : 0;
        p.fit_units = std::min(by_dev, by_host);
    }
    // An unknown pool question must not become a strict pass.  Pricing a shared-RAM board as two pools charges the
    // same bytes twice - the arithmetic above would say "it fits" about a start the kernel then kills - so strict mode
    // refuses while the lines are still printed, and in either mode the ledger says the question went unanswered, so a
    // person reading an advisory ledger knows the two-pool figures are an assumption and can answer it outright
    // (STRATA_MEM_UNIFIED=1|0).
    if (f.integrated_seen < 0) {
        p.note = (p.note.empty() ? "" : p.note + "  ") +
            "the device's integrated status is unknown (cudaDevAttrIntegrated did not answer and STRATA_MEM_UNIFIED was "
            "not given): the figures above are priced as two pools, which a board whose memory is shared must not be "
            "priced against";
        if (mode == Mode::Strict) p.admit = false;
    }
    return p;
}

inline uint64_t sat_mul(uint64_t a, uint64_t b) {
    constexpr uint64_t kMax = ~uint64_t{0};
    return (a && b > kMax / a) ? kMax : a * b;
}

inline uint64_t gib_u64(uint64_t b) { return b >> 30; }

/// The ledger, printed as it was computed: every line, the pool(s) it was charged against, and what is still not
/// priced.  A refusal that does not show its arithmetic is not usable by the person who has to change a number.
inline std::string render(const Plan& p, const Facts& f, const char* what) {
    constexpr double GiB = 1073741824.0;
    char buf[256];
    std::string s;
    s += "strata: memory admission (";
    s += p.mode == Mode::Strict ? "strict" : "advisory";
    s += p.unified ? ", one shared pool) " : ", card and system pools) ";
    s += what;                       // which point of the start this ledger prices
    s += "\n";
    s += "  read: RAM total " + std::to_string(f.ram_total / 1024 / 1024) + " MiB, available " +
         std::to_string(f.ram_available / 1024 / 1024) + " MiB, device free " +
         std::to_string(f.device_free / 1024 / 1024) + " MiB of " + std::to_string(f.device_total / 1024 / 1024) +
         " MiB, reserve " + std::to_string(f.reserve / 1024 / 1024) + " MiB  [" + f.source + "]\n";
    for (const Line& l : p.lines) {
        std::snprintf(buf, sizeof buf, "  %-28s device %7.2f GiB  host %7.2f GiB  virtual %7.2f GiB%s\n",
                      l.name.c_str(), l.device / GiB, l.host / GiB, l.virtual_bytes / GiB,
                      l.growth ? "  (needed as the context grows)" : "");
        s += buf;
    }
    if (!p.facts_ok) {
        // No budget to charge against: the lines are what WOULD have been committed, and the reason the decision
        // cannot be made.  Printing "charged 0 against 0" would read like a pass.
        s += "  cannot price: " + p.note + "\n";
        return s;
    }
    if (p.unified) {
        std::snprintf(buf, sizeof buf, "  charged %.2f GiB against a %.2f GiB pool", p.charge / GiB, p.budget / GiB);
        s += buf;
        if (p.growth) {
            std::snprintf(buf, sizeof buf, " (of which %.2f GiB is context growth the requests still need)", p.growth / GiB);
            s += buf;
        }
        s += "\n";
    } else {
        std::snprintf(buf, sizeof buf, "  charged device %.2f GiB against %.2f GiB, host %.2f GiB against %.2f GiB\n",
                      p.device_demand / GiB, p.device_budget / GiB, p.host_demand / GiB, p.host_budget / GiB);
        s += buf;
    }
    if (!p.admit) {
        std::snprintf(buf, sizeof buf, "  short by %.2f GiB", p.short_by / GiB);
        s += buf;
        if (p.unit_bytes && p.fit_units) {
            std::snprintf(buf, sizeof buf, "; the pool holds %llu %s%s at these sizes (said, not applied)",
                          (unsigned long long) p.fit_units, p.unit.c_str(), p.unit == "session" ? "" : "s");
            s += buf;
        }
        s += p.mode == Mode::Advisory ? "  (advisory: the start goes ahead anyway)\n" : "\n";
    }
    if (!p.note.empty()) s += "  note: " + p.note + "\n";
    return s;
}

}  // namespace strata::core::admission
