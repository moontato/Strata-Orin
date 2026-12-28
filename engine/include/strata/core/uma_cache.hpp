// include/strata/core/uma_cache.hpp - sizing the GPU expert cache on a device whose memory IS the system RAM.
//
// On a Strix Halo (or any APU) "free VRAM" is the GPU-addressable pool: the BIOS carve-out plus the GTT, up to nearly all of the RAM when
// the kernel was told ttm.pages_limit (docs/STRIX_HALO.md recommends 112 GiB of a 128 GiB box).  The expert arena (every expert, in RAM) is
// already counted in what the OS has used, but the cache copies experts INTO that same RAM, so a cache sized from the pool alone can ask for
// more bytes than the OS has left - the OOM killer then takes the engine, or the desktop.  The auto cache is therefore sized from
// min(what the GPU says is free, the RAM the OS says is available - a reserve for the desktop).  Only the AUTO size: --expert-cache N is
// kept as asked (the engine warns).  STRATA_UMA_RESERVE_GIB=N sets the reserve (0 = no reserve: the old sizing).
//
// The same arithmetic is written out below as uma_cap_free_bytes so it can be applied to a CUDA integrated device (a Jetson Orin, a
// DGX Spark) as well as to the HIP APU path that reads it today, and so that what a start needs - uma_slot_budget - can be checked
// before anything is allocated.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace strata::core {

/// The RAM an integrated GPU's expert cache leaves to the OS and the desktop: STRATA_UMA_RESERVE_GIB when set (0 = none), else the larger of
/// 8 GiB and 8% of the installed RAM (a desktop session with a browser needs ~6 GiB; 8% is ~10 GiB on 128 GB).
inline uint64_t uma_desktop_reserve_bytes(uint64_t total_ram, const char* env_gib = std::getenv("STRATA_UMA_RESERVE_GIB")) {
    constexpr uint64_t GiB = 1ull << 30;
    if (env_gib != nullptr && env_gib[0] != '\0') {
        char* end = nullptr;
        const double v = std::strtod(env_gib, &end);
        if (end != env_gib && v >= 0.0) return (uint64_t) (v * (double) GiB);
    }
    const uint64_t pct = total_ram / 100 * 8;
    return pct > 8 * GiB ? pct : 8 * GiB;
}

/// The bytes the auto cache may use: the RAM available now, less the reserve (0 when that is already gone).
inline uint64_t uma_cache_room_bytes(uint64_t available, uint64_t reserve) {
    return available > reserve ? available - reserve : 0;
}

/// THE CUDA-LINUX INTEGRATED CASE (a Jetson Orin, a DGX Spark): the same arithmetic as above, applied to the figure
/// the engine sizes from.  `device_free_bytes()` (src/core/expert_cache.cpp) reads a unified-memory device with
/// `cudaDevAttrIntegrated` and then RAISES CUDA's free figure to `MemAvailable - headroom` when the OS has more
/// than the driver reports.  It never lowers it.  On a board whose graphics memory IS the system RAM the driver's
/// figure is the aperture, not a second pool: what other processes hold, and what this process has already pinned,
/// is RAM the driver does not subtract.  So the raise-only rule can leave a plan priced against bytes nobody has.
/// Measured on an AGX Orin (61 GiB RAM, CUDA 13.2.86, aarch64, 2026-12-12 operator report): the engine's process
/// RSS 53.4 GiB with 41.2 GiB mapped through NvMap, and 5.4 GiB of MemAvailable left - a device-side figure of
/// "free" on such a board says nothing about those 5.4 GiB.  The cap prices the plan against the smaller of the two.
/// Only the AUTO sizing: `--expert-cache N` is kept as asked, as above.
inline uint64_t uma_cap_free_bytes(uint64_t gpu_free, uint64_t host_available, uint64_t reserve) {
    const uint64_t room = uma_cache_room_bytes(host_available, reserve);
    return gpu_free < room ? gpu_free : room;
}

/// Whether the cap is the binding number (it lowers what the GPU reported): the condition for saying so in the log.
/// With no reserve and more RAM available than the driver reports it does not bind, which is the old sizing.
inline bool uma_cap_binds(uint64_t gpu_free, uint64_t host_available, uint64_t reserve) {
    return uma_cap_free_bytes(gpu_free, host_available, reserve) < gpu_free;
}

/// THE SAME FLOOR, COUNTED ONCE.  The cap above keeps `reserve` bytes of the shared pool for the OS.  The engine's
/// `--vram-reserve-mib` keeps bytes of that SAME pool free for what it allocates after the cache.  On a board whose
/// graphics memory is system RAM the two claims are not two reserves, and subtracting both from a figure the cap has
/// already lowered keeps the floor out twice.
/// Measured on an AGX Orin (61 GiB, CUDA 13.2.86, aarch64, the operator's run of 2026-12-13 against `7816738ee`):
/// 14.81 GiB reported free, 14.83 GiB MemAvailable, the cap's 8 GiB leaving 6.83 GiB, and a second 8,192 MiB on top of
/// it left a cache budget under zero - 0 resident expert slots, 48.3% of routing on the CPU, 25.2 tok/s aggregate
/// against the same build uncapped at 3,045 resident slots, 75.8% on the GPU and 33.0 tok/s.
/// The rule is the larger claim, not the sum of them: the floor is `max(taken, asked)`, and what the sizing still has
/// to keep out itself is the part of its own reserve that the cap did not already keep.  Everything the engine really
/// allocates after the cache - the prompt path's buffers, the drafter's bind, the late allocations - is a different
/// kind of claim and stays deducted in full; this function is given only the keep-free figures.
struct SharedFloor {
    uint64_t taken_bytes = 0;       ///< the observed UMA reserve already applied to the host-available budget (not the CUDA/host gap)
    uint64_t asked_bytes = 0;       ///< what the sizing's own reserve asks to keep out
    uint64_t overlap_bytes = 0;     ///< the part of the sizing's reserve that is the same claim
    uint64_t remaining_bytes = 0;   ///< what the sizing must still keep out, of its own
    uint64_t floor_bytes = 0;       ///< max(taken, asked): the pool protected, once
};

inline SharedFloor shared_floor_once(uint64_t already_protected, uint64_t reserve_asked) {
    SharedFloor s;
    s.taken_bytes = already_protected;
    s.asked_bytes = reserve_asked;
    s.overlap_bytes = already_protected < reserve_asked ? already_protected : reserve_asked;
    s.remaining_bytes = reserve_asked > already_protected ? reserve_asked - already_protected : 0;
    s.floor_bytes = already_protected > reserve_asked ? already_protected : reserve_asked;
    return s;
}

/// The reserve, in the MiB the sizing works in, after the floor the cap already protected.  With nothing protected it
/// is the reserve as asked, which is every path that does not opt into the cap.
inline int64_t shared_floor_reserve_mib(int64_t reserve_asked_mib, uint64_t already_protected) {
    const uint64_t asked = reserve_asked_mib > 0 ? (uint64_t) reserve_asked_mib : 0ull;
    const SharedFloor s = shared_floor_once(already_protected, asked << 20);
    const uint64_t keep = s.remaining_bytes >> 20;   // a partial MiB is rounded down: the floor is never rounded up
    return keep > (uint64_t) 0x7fffffff ? (int64_t) 0x7fffffff : (int64_t) keep;
}

/// ONE OBSERVATION, BOTH FIGURES.  A cache sizing needs two numbers from the same instant: what the board has free to
/// price against, and what the sizing must keep out of it.  They used to be computed separately - the free figure
/// falling back to the raw device reading when the shared-RAM reading failed, while the reserve kept the discount a
/// previous successful reading had earned - and the pair then described no instant at all: raw bytes with a reserve
/// already lowered by a floor this reading did not confirm, which on the board this cap exists for is a budget bigger
/// than the pool.  A caller gets both from this function, once per observation, and re-calls it at every re-read.
struct SharedCacheBudget {
    uint64_t free_bytes = 0;      ///< what a sizing may price against in this observation
    uint64_t taken_bytes = 0;     ///< actual shared reserve already applied (not the delta from the raw device figure)
    uint64_t floor_bytes = 0;     ///< max(taken, asked): the pool this observation holds for the system
    int64_t reserve_mib = 0;      ///< what the sizing still has to keep out of `free_bytes` itself
    bool binds = false;           ///< the shared floor is the binding number in this observation
};

/// The pair as one shared-RAM observation gives it: `device_free` (what the device reports free), `host_available`
/// (MemAvailable as this build reads it), `desktop_reserve` (STRATA_UMA_RESERVE_GIB or its default) and
/// `reserve_asked_mib` (the engine's --vram-reserve-mib).  When the floor does not bind in this observation the pair is
/// the device's own figure with the reserve asked in full: a cap that binds nothing takes nothing.
inline SharedCacheBudget shared_cache_budget(uint64_t device_free, uint64_t host_available, uint64_t desktop_reserve,
                                             int64_t reserve_asked_mib) {
    SharedCacheBudget b;
    const uint64_t asked = (uint64_t) (reserve_asked_mib > 0 ? reserve_asked_mib : 0);
    if (desktop_reserve == 0 || !uma_cap_binds(device_free, host_available, desktop_reserve)) {
        b.free_bytes = device_free;
        b.reserve_mib = shared_floor_reserve_mib(reserve_asked_mib, 0);
        return b;
    }
    const uint64_t capped = uma_cap_free_bytes(device_free, host_available, desktop_reserve);
    // Only the actual UMA reserve is already protected by the host-available cap. The difference between CUDA free
    // and `capped` can also include a stale aperture/host-availability gap; it is not reserve credit for the VRAM ask.
    const SharedFloor sf = shared_floor_once(desktop_reserve, asked << 20);
    b.binds = true;
    b.free_bytes = capped;
    b.taken_bytes = sf.taken_bytes;
    b.floor_bytes = sf.floor_bytes;
    b.reserve_mib = shared_floor_reserve_mib(reserve_asked_mib, sf.taken_bytes);
    return b;
}

/// The pair when the shared-RAM observation could not be made at all: the device's raw figure and its reserve asked in
/// FULL.  It is the sizing the engine had before this cap existed, and it is the only pair an unconfirmed floor may
/// produce - the raw figure with the reserve already discounted is a budget that was never observed by anything.
inline SharedCacheBudget shared_cache_budget_unobserved(uint64_t device_free, int64_t reserve_asked_mib) {
    SharedCacheBudget b;
    b.free_bytes = device_free;
    b.reserve_mib = shared_floor_reserve_mib(reserve_asked_mib, 0);
    return b;
}

/// WHAT A START WITH SEVERAL SESSIONS OF ONE LONG CONTEXT COSTS on such a board, and whether the shared pool has it.
/// `bytes_per_token` is the KV cost of one session's token (the caller's own figure: for the Q4 GGUF engine's INT8 KV
/// it is 2 * n_head_kv * head_dim bytes plus one fp16 scale per 64 elements, in the QSA layers only - 10,560 B/token
/// for q4_lite: 10 of its 40 layers, n_head_kv 2, head_dim 256; the indexer's pooled keys and the GDN state are not
/// in that number and are added by the caller when it has them).  Saturating: a product that would wrap reports the
/// wrap as "no session fits", never as a small number.
struct UmaSlotBudget {
    uint64_t bytes_per_session = 0;   ///< bytes_per_token * max_context, saturated
    uint64_t total = 0;               ///< that many sessions, saturated
    uint64_t budget = 0;              ///< what the shared pool can give
    uint64_t sessions_fit = 0;        ///< how many sessions the budget holds
    bool wrapped = false;             ///< the estimate could not be formed without wrapping
    bool fits = false;                ///< all `sessions` fit in `budget`
};

inline UmaSlotBudget uma_slot_budget(uint64_t budget, uint64_t bytes_per_token, uint64_t max_context, uint64_t sessions) {
    UmaSlotBudget b;
    b.budget = budget;
    constexpr uint64_t kMax = ~uint64_t{0};
    if (bytes_per_token == 0 || max_context == 0 || sessions == 0) return b;   // nothing asked: nothing to fit
    if (bytes_per_token > kMax / max_context) { b.wrapped = true; return b; }
    b.bytes_per_session = bytes_per_token * max_context;
    if (b.bytes_per_session > kMax / sessions) { b.wrapped = true; b.total = kMax; return b; }
    b.total = b.bytes_per_session * sessions;
    b.sessions_fit = b.bytes_per_session ? budget / b.bytes_per_session : 0;
    b.fits = b.total <= budget;
    return b;
}

/// The admission line: the pool, the demand, and what it says about this start.  Names the arithmetic it used.
inline std::string uma_slot_budget_line(const UmaSlotBudget& b, const char* what, uint64_t bytes_per_token,
                                        uint64_t max_context, uint64_t sessions) {
    constexpr double GiB = 1073741824.0;
    char buf[512];
    if (b.wrapped) {
        std::snprintf(buf, sizeof buf,
                      "strata: %s: the shared-pool estimate for %llu session(s) of %llu tokens at %llu B/token "
                      "overflows 64 bits; refusing to plan against it",
                      what, (unsigned long long) sessions, (unsigned long long) max_context,
                      (unsigned long long) bytes_per_token);
        return buf;
    }
    if (b.fits) {
        std::snprintf(buf, sizeof buf,
                      "strata: %s: %llu session(s) x %llu tokens at %llu B/token = %.2f GiB of the %.2f GiB this "
                      "shared pool can give (%.2f GiB left); the board's RAM and its graphics memory are one pool",
                      what, (unsigned long long) sessions, (unsigned long long) max_context,
                      (unsigned long long) bytes_per_token, b.total / GiB, b.budget / GiB,
                      (b.budget > b.total ? (b.budget - b.total) / GiB : 0.0));
        return buf;
    }
    std::snprintf(buf, sizeof buf,
                  "strata: %s: %llu session(s) x %llu tokens at %llu B/token = %.2f GiB, the shared pool has "
                  "%.2f GiB: room for %llu session(s) of this context. A smaller --max-context, fewer --batch slots, "
                  "a smaller expert cache or a denser --kv fits",
                  what, (unsigned long long) sessions, (unsigned long long) max_context,
                  (unsigned long long) bytes_per_token, b.total / GiB, b.budget / GiB,
                  (unsigned long long) b.sessions_fit);
    return buf;
}

/// G16 (Q4-P8, 2026-11-08): the reserve the auto cache keeps free on Windows HIP when none was given.  A DISCRETE card of 15 GiB or more gets the floor (#1376: a
/// 20 GB card ended with 323 MiB free at the default 700 and Windows paged); an INTEGRATED GPU (the device property `integrated`, the same test the UMA sizing above
/// uses) does not: its pool is the RAM, the room the floor frees is taken straight back by the RAM budget's page-locked complement, and on a Strix Halo with
/// UD-Q4_K_XL the prompt path's own buffers then found 0 MiB and the engine stepped its chunk down for ever.  `current_mib` is what the engine would use without
/// the floor (the default 700); a reserve given on the command line never comes here.
inline int wddm_auto_reserve_mib(bool integrated, uint64_t total_bytes, int current_mib, int floor_mib = 2560) {
    constexpr uint64_t GiB = 1ull << 30;
    if (integrated || total_bytes < 15 * GiB || current_mib >= floor_mib) return current_mib;
    return floor_mib;
}

/// BATCH SLOTS ON THE STRIX HALO (Windows HIP, integrated GPU): the page-locked memory of a start is the RAM copy of experts (the pinned complement) plus the streamed
/// K/V that every session pins for the whole --max-context (1.55 GiB a session at 131,072; the main session and every slot).  UD-Q4_K_XL, 131,072 tokens, 4 slots,
/// head 4e1e5f248, complement + pinned K/V in GiB: 20.33 + 7.75 = 28.1 (job strix-20261112-1836-e6f0 / -1854-a210 / -1903-afc9) and 18.00 + 7.75 = 25.75
/// (-1923-8a6a: the prompt path's 16,384 chunk did not fit, the 6,144 chunk did, then "the OS gave no more page-locked memory" at the verify window) FAILED;
/// 15.00 + 7.75 = 22.75 (-1937-7dbd) and 8.00 + 7.75 = 15.75 (-1928-0caf) STARTED and served with the 16,384 chunk; three slots at 16.40 + 6.20 = 22.60
/// (-1834-6629) started.  So the RAM copy is capped to what leaves complement + pinned K/V at the level of the largest start that worked, 22.75 GiB (the
/// largest budget that started, 15 GiB, plus 4 slots' K/V).  One bracket (15 works, 18 fails), not a derived limit.  The experts left out are read from the SSD.
inline uint64_t uma_pinned_complement_cap_bytes(uint64_t kv_pinned_bytes) {
    constexpr uint64_t level = (1ull << 30) * 2275 / 100;   // 22.75 GiB
    return level > kv_pinned_bytes ? level - kv_pinned_bytes : 0;   // 0 = keep no expert in RAM: every expert outside the GPU cache is read from the SSD (a start, not a refusal)
}

/// The cap as the budget that pin_cache_complement takes: a budget of 0 there means "no limit", so "nothing in RAM" is the smallest real budget, 1 byte (no expert's blob
/// fits in it: the copy is empty and every expert the cache does not hold is read from the SSD).  Never an error, never a negative size.
inline uint64_t uma_pinned_complement_budget_bytes(uint64_t kv_pinned_bytes) {
    const uint64_t cap = uma_pinned_complement_cap_bytes(kv_pinned_bytes);
    return cap > 0 ? cap : 1;
}

/// STRIX HALO 96/32 BIOS SPLIT (Windows HIP, integrated gfx1151): when the BIOS carve-out holds >= 60 GiB (`gpu_free_bytes >= 60 GiB`)
/// while Windows sees < 40 GiB of system RAM (`host_total_bytes < 40 GiB`), and the entire expert pack (`expert_bytes`) plus 16 GiB of
/// headroom for prefill/KV/MTP fits inside `gpu_free_bytes` with `no_prefill_borrow` active (no cache slots lent to prefill), every
/// expert lives permanently in the GPU carve-out (`xcache`).  Skipping the duplicate host RAM arena (`o.mmap_experts = true` for the
/// one-shot startup fill into `xcache`) keeps ~20 GiB of scarce Windows RAM free for KV, MTP, PLE row cache and the OS instead of
/// hitting the 8 GiB Windows RAM floor or printing a false RAM-shortage fallback notice.
constexpr bool uma_carveout_all_vram_default(bool win_igpu_gfx1151, bool no_prefill_borrow, bool shared_arena_requested,
                                             uint64_t host_total_bytes, uint64_t gpu_free_bytes, uint64_t expert_bytes) {
    constexpr uint64_t GiB = 1ull << 30;
    if (!win_igpu_gfx1151 || !no_prefill_borrow || shared_arena_requested || expert_bytes == 0) return false;
    if (host_total_bytes == 0 || host_total_bytes >= 40 * GiB) return false;
    if (gpu_free_bytes < 60 * GiB) return false;
    return expert_bytes + 16 * GiB <= gpu_free_bytes;
}

/// #8724: MiB an integrated GPU's load allocates AFTER the auto cache, out of system RAM, that the device figures do not show.  Radeon 890M (gfx1150,
/// 64 GB, Linux, Qwen4-35B-A3B UD-Q4_K_XL, 262,144 context, MTP): MemAvailable fell 2.4-2.5 GiB from the cache's sizing to the end of the verify
/// windows' capture (almost all of it at the first, 1-token window), against the 256 MiB kLateAllocMib prices, and the start ended 3.3 GiB under
/// the desktop reserve.  STRATA_UMA_LATE_MIB=N sets it (0: only kLateAllocMib).
constexpr int64_t kUmaLateAllocMib = 2560;
inline int64_t uma_late_alloc_mib(const char* env_mib = std::getenv("STRATA_UMA_LATE_MIB")) {
    if (env_mib != nullptr && env_mib[0] != '\0') {
        char* end = nullptr;
        const long long v = std::strtoll(env_mib, &end, 10);
        if (end != env_mib && *end == '\0' && v >= 0) return (int64_t) v;
    }
    return kUmaLateAllocMib;
}

/// #10935: byte cap for the native-pack sizing loop on an integrated GPU whose auto cache was sized from system RAM.
/// Using `slots * blob` (where `blob` is the floored mean layer size) can be a few KiB below the true sum of per-layer
/// strided slot sizes when every expert fits, dropping the last expert (e.g. 10,239 of 10,240) and turning off the
/// all-resident paths and zero-doorbell verify graph.  Pricing the cap from the actual UMA room `auto_cache_slots`
/// itself used (`uma_free_b - reserve_b - post_cache_late_b`, or 0 when `auto_slots <= 0`) preserves the #8724 desktop
/// and late-allocation reserves while letting all-resident packs open every slot.
inline int64_t uma_auto_cache_cap_bytes(int64_t auto_slots, int64_t uma_free_b, int64_t reserve_b, int64_t post_cache_late_b) noexcept {
    if (auto_slots <= 0) return 0;
    const int64_t kept = reserve_b + (post_cache_late_b > 0 ? post_cache_late_b : 0);
    return uma_free_b > kept ? (uma_free_b - kept) : 0;
}

/// #8724: the byte cap of the native-pack sizing loop, which walks the profile's pairs with each layer's own slot size.  `asked_budget`: the
/// slots asked for, priced at the largest slot (an explicit --expert-cache N); `free_room`: the device's free figure less what stays free;
/// `uma_cache_b`: the bytes an integrated GPU's auto sizing gave the cache, -1 when that sizing did not run.  With auto the device figure is
/// the cap, except on an integrated GPU, whose device figure is the GTT pool (nearly all of the RAM): there the UMA bytes are kept, or the
/// loop fills the whole profile into the RAM the auto sizing left to the OS.
inline uint64_t native_cache_cap_bytes(bool auto_cache, uint64_t asked_budget, uint64_t free_room, int64_t uma_cache_b) {
    if (!auto_cache) return asked_budget < free_room ? asked_budget : free_room;
    if (uma_cache_b >= 0) return (uint64_t) uma_cache_b < free_room ? (uint64_t) uma_cache_b : free_room;
    return free_room;
}

}  // namespace strata::core
