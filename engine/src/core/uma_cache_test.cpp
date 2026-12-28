// src/core/uma_cache_test.cpp - the RAM reserve of an integrated GPU's auto expert cache, the cap on the free figure,
// and what several long sessions cost on a board whose graphics memory is the system RAM (no GPU needed).
#include "strata/core/auto_cache.hpp"
#include "strata/core/uma_cache.hpp"

#include <cstdio>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
    using namespace strata::core;
    constexpr uint64_t GiB = 1ull << 30;
    // the larger of 8 GiB and 8% of the RAM
    CHECK(uma_desktop_reserve_bytes(32 * GiB, nullptr) == 8 * GiB);
    CHECK(uma_desktop_reserve_bytes(64 * GiB, nullptr) == 8 * GiB);          // 8% = 5.1 GiB
    CHECK(uma_desktop_reserve_bytes(128 * GiB, nullptr) > 10 * GiB);         // 8% = 10.2 GiB
    CHECK(uma_desktop_reserve_bytes(128 * GiB, nullptr) < 11 * GiB);
    CHECK(uma_desktop_reserve_bytes(0, nullptr) == 8 * GiB);                 // RAM unknown: the floor
    // the person's own figure, 0 included
    CHECK(uma_desktop_reserve_bytes(128 * GiB, "0") == 0);
    CHECK(uma_desktop_reserve_bytes(128 * GiB, "4") == 4 * GiB);
    CHECK(uma_desktop_reserve_bytes(128 * GiB, "2.5") == 2 * GiB + GiB / 2);
    CHECK(uma_desktop_reserve_bytes(128 * GiB, "") > 10 * GiB);              // empty: not set
    CHECK(uma_desktop_reserve_bytes(64 * GiB, "x") == 8 * GiB);              // not a number: ignored
    CHECK(uma_desktop_reserve_bytes(64 * GiB, "-3") == 8 * GiB);
    // the room
    CHECK(uma_cache_room_bytes(100 * GiB, 10 * GiB) == 90 * GiB);
    CHECK(uma_cache_room_bytes(10 * GiB, 10 * GiB) == 0);
    CHECK(uma_cache_room_bytes(5 * GiB, 10 * GiB) == 0);
    CHECK(uma_cache_room_bytes(5 * GiB, 0) == 5 * GiB);
    // G16: the Windows HIP floor of the auto cache's reserve is for a discrete card of 15 GiB or more only
    CHECK(wddm_auto_reserve_mib(false, 20 * GiB, 700) == 2560);              // a 20 GB discrete card (#1376): the floor
    CHECK(wddm_auto_reserve_mib(false, 15 * GiB, 700) == 2560);              // 15 GiB: the floor (#1709)
    CHECK(wddm_auto_reserve_mib(false, 16 * GiB - 1, 700) == 2560);          // a 16 GB card reports just under 16
    CHECK(wddm_auto_reserve_mib(false, 8 * GiB, 700) == 700);                // a smaller card keeps its own sizing
    CHECK(wddm_auto_reserve_mib(false, 15 * GiB - 1, 700) == 700);
    CHECK(wddm_auto_reserve_mib(true, 94027ull << 20, 700) == 700);          // a Strix Halo (94,027 MiB pool): no floor
    CHECK(wddm_auto_reserve_mib(true, 20 * GiB, 700) == 700);                // integrated wins whatever the size
    CHECK(wddm_auto_reserve_mib(false, 20 * GiB, 3000) == 3000);             // a larger reserve is never lowered
    CHECK(wddm_auto_reserve_mib(true, 94027ull << 20, 3000) == 3000);
    // #8724: the late allocation an integrated GPU prices after its auto cache
    CHECK(uma_late_alloc_mib(nullptr) == kUmaLateAllocMib);
    CHECK(uma_late_alloc_mib("") == kUmaLateAllocMib);                       // empty: not set
    CHECK(uma_late_alloc_mib("0") == 0);
    CHECK(uma_late_alloc_mib("4096") == 4096);
    CHECK(uma_late_alloc_mib("x") == kUmaLateAllocMib);                      // not a number: ignored
    CHECK(uma_late_alloc_mib("-1") == kUmaLateAllocMib);
    CHECK(uma_late_alloc_mib("12k") == kUmaLateAllocMib);
    // #8724: the native-pack loop's cap.  An explicit --expert-cache N: its budget, within the room.
    CHECK(native_cache_cap_bytes(false, 10 * GiB, 25 * GiB, -1) == 10 * GiB);
    CHECK(native_cache_cap_bytes(false, 30 * GiB, 25 * GiB, -1) == 25 * GiB);
    CHECK(native_cache_cap_bytes(false, 10 * GiB, 25 * GiB, 5 * GiB) == 10 * GiB);   // the UMA bytes are for auto only
    // auto on a discrete card: the room
    CHECK(native_cache_cap_bytes(true, 10 * GiB, 25 * GiB, -1) == 25 * GiB);
    // auto on an integrated GPU (890M: 25 GiB of GTT free, the UMA sizing gave 15.6 GiB): the UMA bytes, never the whole pool
    CHECK(native_cache_cap_bytes(true, 17 * GiB, 25 * GiB, 15 * GiB) == 15 * GiB);
    CHECK(native_cache_cap_bytes(true, 17 * GiB, 12 * GiB, 15 * GiB) == 12 * GiB);   // less room than that: the room
    CHECK(native_cache_cap_bytes(true, 17 * GiB, 25 * GiB, 0) == 0);                 // the UMA sizing left nothing: no cache
    // #10935: integrated GPU UMA cap preserves all-resident mixed packs instead of losing the last slot to floor(avg_blob)
    {
        constexpr uint64_t MiB = 1ull << 20;
        // Mixed 40-layer pack (e.g. GSQ-RCO-IQ3_XXS): 10 layers at 1,180,160 B and 30 layers at 1,180,416 B.
        // Sum across 40 layers = 47,214,080 B -> floor(sum / 40) = 1,180,352 B, but 47,214,080 % 40 != 0 when sizes vary by 256 B.
        const int64_t n_layers = 40, n_expert = 256, total_experts = n_layers * n_expert;
        uint64_t layer_sum = 0;
        for (int64_t l = 0; l < n_layers; ++l) layer_sum += (l < 13) ? 1180160ull : 1180416ull;
        const int64_t floored_avg = (int64_t) (layer_sum / (uint64_t) n_layers);
        const uint64_t exact_all_bytes = layer_sum * (uint64_t) n_expert;
        // Old formula `slots * floored_avg` is strictly less than `exact_all_bytes`, dropping the 10,240th expert.
        CHECK((uint64_t) (total_experts * floored_avg) < exact_all_bytes);
        // With 20.53 GiB UMA room, 687 MiB reserve, 2560 MiB late alloc: actual UMA cap covers all 10,240 experts cleanly.
        const int64_t uma_free = (int64_t) (20 * GiB + 542 * MiB);
        const int64_t reserve_b = (int64_t) (687 * MiB);
        const int64_t late_b = (int64_t) (2560 * MiB);
        const int64_t uma_cap = uma_auto_cache_cap_bytes(total_experts, uma_free, reserve_b, late_b);
        CHECK(uma_cap == uma_free - reserve_b - late_b);
        CHECK(native_cache_cap_bytes(true, 15 * GiB, 40 * GiB, uma_cap) == (uint64_t) uma_cap);
        CHECK((uint64_t) uma_cap >= exact_all_bytes);
        // Tight partial UMA fit (#8724): still respects desktop + late reserves and never expands into GTT.
        const int64_t tight_free = (int64_t) (10 * GiB);
        const int64_t tight_cap = uma_auto_cache_cap_bytes(5000, tight_free, reserve_b, late_b);
        CHECK(tight_cap == tight_free - reserve_b - late_b);
        CHECK(native_cache_cap_bytes(true, 15 * GiB, 25 * GiB, tight_cap) == (uint64_t) tight_cap);
        // Zero slots granted: cap stays 0.
        CHECK(uma_auto_cache_cap_bytes(0, uma_free, reserve_b, late_b) == 0);
        // Reserves exceed free room: clamped to 0, never negative.
        CHECK(uma_auto_cache_cap_bytes(100, (int64_t) (1 * GiB), reserve_b, late_b) == 0);
    }
    // the pinned complement cap with batch slots (UD-Q4_K_XL, 131,072 tokens: 1.55 GiB of pinned K/V a session, the main one and each slot)
    {
        const uint64_t kv = GiB * 155 / 100;
        const uint64_t budget38 = 38 * GiB;
        auto capped = [&](int sessions) { const uint64_t c = uma_pinned_complement_cap_bytes(kv * (uint64_t) sessions); return c < budget38 ? c : budget38; };
        // the starts that worked keep their complement: 1 session (solo) 4.62 GiB, 3 (2 slots) 12.47, 4 (3 slots) 16.40
        CHECK(capped(1) > 4 * GiB + GiB * 62 / 100);
        CHECK(capped(3) >= 12 * GiB + GiB * 47 / 100);
        CHECK(capped(4) >= 16 * GiB + GiB * 40 / 100);
        // 4 slots (5 sessions): 22.75 - 7.75 = 15.0 GiB, the largest budget that started (job strix-20261112-1937-7dbd)
        CHECK(capped(5) >= 14 * GiB + GiB * 99 / 100 && capped(5) <= 15 * GiB + GiB / 100);
        CHECK(capped(5) < 18 * GiB);                                          // 18 failed
        // many slots: the K/V alone is over the level (15 sessions x 1.55 GiB = 23.25 > 22.75): the cap is 0 = no RAM copy, and the budget handed to the pin is 1 byte
        // (0 would mean "no limit"): a start with every expert outside the GPU cache read from the SSD, never an error, never a wrapped (negative) size
        CHECK(uma_pinned_complement_cap_bytes(30 * GiB) == 0);
        CHECK(uma_pinned_complement_cap_bytes(kv * 15) == 0);
        CHECK(uma_pinned_complement_budget_bytes(30 * GiB) == 1);
        CHECK(uma_pinned_complement_budget_bytes(kv * 15) == 1);
        CHECK(uma_pinned_complement_budget_bytes(~0ull) == 1);                // the largest input
        CHECK(uma_pinned_complement_cap_bytes(0) == GiB * 2275 / 100);        // no session at all: the whole level
        CHECK(uma_pinned_complement_cap_bytes(kv * 9) > 8 * GiB + GiB * 50 / 100);   // 8 slots + the main session (9 x 1.55 = 13.95): 8.8 GiB, still a copy
        CHECK(uma_pinned_complement_cap_bytes(kv * 14) > 0);                  // 14 sessions: 1.05 GiB left
        CHECK(uma_pinned_complement_budget_bytes(kv * 5) == uma_pinned_complement_cap_bytes(kv * 5));   // above zero the budget is the cap itself
    }
    // 96/32 BIOS split carve-out all-VRAM mode on Windows gfx1151
    CHECK(uma_carveout_all_vram_default(true, true, false, 31 * GiB, 104 * GiB, 20 * GiB));
    CHECK(!uma_carveout_all_vram_default(true, true, false, 63 * GiB, 63 * GiB, 20 * GiB));    // 64/64 split keeps host arena
    CHECK(!uma_carveout_all_vram_default(true, true, false, 31 * GiB, 50 * GiB, 20 * GiB));    // small GPU pool
    CHECK(!uma_carveout_all_vram_default(true, true, false, 31 * GiB, 64 * GiB, 52 * GiB));    // experts do not fit with 16 GiB headroom
    CHECK(!uma_carveout_all_vram_default(true, false, false, 31 * GiB, 104 * GiB, 20 * GiB));  // prefill borrows cache slots
    CHECK(!uma_carveout_all_vram_default(false, true, false, 31 * GiB, 104 * GiB, 20 * GiB));  // non-gfx1151 / Linux
    // THE CAP ON A CUDA INTEGRATED DEVICE (a Jetson Orin, a DGX Spark): the GPU's free figure priced against the RAM the OS has left.
    // The AGX Orin report of 2026-12-12 (61 GiB RAM, CUDA 13.2.86, aarch64, Qwen4-35B-A3B UD-Q4_K_XL resident): process RSS 53.4 GiB,
    // 41.2 GiB mapped through NvMap, ~5.4 GiB MemAvailable.  The GPU-side figure is not in that report: 20 GiB below stands in for a
    // card-sized "free" so the rule is exercised, not the measurement.
    {
        const uint64_t avail = GiB * 54 / 10;        // 5.4 GiB, as reported
        const uint64_t gpu = 20 * GiB;               // a device-side figure of the kind a unified board reports
        CHECK(uma_desktop_reserve_bytes(61 * GiB, nullptr) == 8 * GiB);                              // a 61 GiB board: the 8 GiB floor
        CHECK(uma_cap_free_bytes(gpu, avail, 8 * GiB) == 0);                                         // the RAM is already gone: nothing to size from
        CHECK(uma_cap_binds(gpu, avail, 8 * GiB));
        CHECK(uma_cap_free_bytes(gpu, avail, 4 * GiB) == GiB * 14 / 10);                             // 5.4 - 4 = 1.4 GiB
        CHECK(uma_cap_free_bytes(gpu, 12 * GiB, 8 * GiB) == 4 * GiB);                                // the cap binds, partially
        CHECK(uma_cap_free_bytes(3 * GiB, 12 * GiB, 8 * GiB) == 3 * GiB);                            // the GPU figure is the smaller: unchanged
        CHECK(!uma_cap_binds(3 * GiB, 12 * GiB, 8 * GiB));
        CHECK(uma_cap_free_bytes(gpu, 40 * GiB, 0) == gpu);                                          // STRATA_UMA_RESERVE_GIB=0: the old sizing
        CHECK(!uma_cap_binds(gpu, 40 * GiB, 0));
        CHECK(uma_cap_free_bytes(gpu, 0, 8 * GiB) == 0);                                             // nothing readable: none free, never negative
        CHECK(uma_cap_free_bytes(0, 40 * GiB, 8 * GiB) == 0);
        CHECK(uma_cap_free_bytes(~0ull, ~0ull, 0) == ~0ull);                                         // the largest inputs do not wrap

        const SharedCacheBudget paired = shared_cache_budget(20 * GiB, 12 * GiB, 8 * GiB, 8192);
        CHECK(paired.binds && paired.free_bytes == 4 * GiB && paired.taken_bytes == 8 * GiB);
        CHECK(paired.floor_bytes == 8 * GiB && paired.reserve_mib == 0);                             // actual UMA reserve, max(taken, asked)
        const SharedCacheBudget larger_ask = shared_cache_budget(20 * GiB, 12 * GiB, 8 * GiB, 20480);
        CHECK(larger_ask.floor_bytes == 20 * GiB && larger_ask.reserve_mib == 12288);              // only the 8 GiB actual UMA floor overlaps
        const SharedCacheBudget not_binding = shared_cache_budget(3 * GiB, 12 * GiB, 8 * GiB, 8192);
        CHECK(!not_binding.binds && not_binding.free_bytes == 3 * GiB && not_binding.taken_bytes == 0 &&
              not_binding.reserve_mib == 8192);                                                      // full reserve, no cap credit
        const SharedCacheBudget unobserved = shared_cache_budget_unobserved(20 * GiB, 8192);
        CHECK(unobserved.free_bytes == 20 * GiB && unobserved.taken_bytes == 0 && unobserved.reserve_mib == 8192);
        // The CUDA aperture can report more free bytes than the host has available. The cap applies its 8 GiB
        // desktop floor to the host figure (10 - 8 = 2 GiB); that 10 GiB driver/host discrepancy is not reserve
        // already taken. A 12 GiB VRAM reserve therefore still leaves 4 GiB to subtract, and no cache slot fits.
        const SharedCacheBudget unequal = shared_cache_budget(20 * GiB, 10 * GiB, 8 * GiB, 12288);
        CHECK(unequal.binds && unequal.free_bytes == 2 * GiB);
        CHECK(unequal.taken_bytes == 8 * GiB && unequal.floor_bytes == 12 * GiB && unequal.reserve_mib == 4096);
        CHECK(auto_cache_slots((int64_t) unequal.free_bytes, (int64_t) unequal.reserve_mib * (1 << 20),
                               1 << 20, 1, 0).slots == 0);
    }
    // WHAT A START WITH SEVERAL SESSIONS OF ONE LONG CONTEXT COSTS on such a board (the requirement of two independent 262,144-token
    // sessions).  INT8 KV on q4_lite: 10 of its 40 layers are attention (ModelGeometry::n_qsa_layers = n_layers / qsa_interval),
    // n_head_kv 2, head_dim 256.  The layout is src/core/layer.cpp's own (the kv_int8 line: K and V one byte an element, plus one
    // fp16 scale per KV_Q8_GROUP=64 elements for each of them), so per token = 10 layers x 2 heads x (256 + 256 + 8 + 8) = 10,560 B.
    // The indexer's pooled keys and the GDN state are extra and belong to the caller's figure; the arithmetic here is the same
    // whatever is added.
    {
        const uint64_t kvt = 10560;
        const uint64_t ctx = 262144;
        const UmaSlotBudget two = uma_slot_budget(GiB * 54 / 10, kvt, ctx, 2);
        CHECK(two.bytes_per_session == kvt * ctx);                        // 2,768,238,336 B
        CHECK(two.total == 2ull * kvt * ctx);                             // 5,536,476,672 B
        // The exact figures docs/ORIN_SHARED_RAM.md quotes.  Both are dyadic, so the comparison is exact and not a
        // rounding tolerance: 2,768,238,336 B is 2.578125 GiB and 5,536,476,672 B is 5.15625 GiB.  The engine's own
        // line prints them rounded to two decimals (2.58 / 5.16), which is what a budget is compared against.
        CHECK((double) two.bytes_per_session / (double) (1ull << 30) == 2.578125);
        CHECK((double) two.total / (double) (1ull << 30) == 5.15625);
        CHECK(2ull * two.bytes_per_session == two.total);
        CHECK(two.sessions_fit == 2);
        CHECK(two.fits);
        CHECK(!uma_slot_budget(5 * GiB, kvt, ctx, 2).fits);               // 5.00 GiB of pool: one session and no more
        CHECK(uma_slot_budget(5 * GiB, kvt, ctx, 2).sessions_fit == 1);
        CHECK(uma_slot_budget(0, kvt, ctx, 2).sessions_fit == 0);         // no pool: nothing fits, no wrap, no error
        CHECK(uma_slot_budget(8 * GiB, kvt, ctx, 3).fits);                // three sessions: 7.73 GiB
        CHECK(!uma_slot_budget(8 * GiB, kvt, ctx, 4).fits);
        CHECK(!uma_slot_budget(8 * GiB, kvt, ctx, 0).fits);               // nothing asked
        CHECK(uma_slot_budget(8 * GiB, 0, ctx, 2).total == 0);
        // a per-token figure large enough to wrap is reported as a wrap, and the plan is refused rather than priced against a small number
        const UmaSlotBudget w = uma_slot_budget(8 * GiB, ~0ull, ctx, 2);
        CHECK(w.wrapped && !w.fits);
        const UmaSlotBudget w2 = uma_slot_budget(8 * GiB, kvt, ~0ull, 2);
        CHECK(w2.wrapped && !w2.fits);
        const UmaSlotBudget w3 = uma_slot_budget(8 * GiB, kvt, ctx, 1ull << 40);
        CHECK(w3.wrapped && !w3.fits && w3.total == ~0ull);
        // the lines say the numbers they were computed from (a refusal must be readable, not just a nonzero exit)
        const std::string ref = uma_slot_budget_line(uma_slot_budget(5 * GiB, kvt, ctx, 2), "two contexts", kvt, ctx, 2);
        CHECK(ref.find("5.16 GiB") != std::string::npos);
        CHECK(ref.find("5.00 GiB") != std::string::npos);
        CHECK(ref.find("room for 1 session") != std::string::npos);
        const std::string ok = uma_slot_budget_line(two, "two contexts", kvt, ctx, 2);
        CHECK(ok.find("2.58 GiB a session") == std::string::npos);   // the line names the total, not a per-session figure
        CHECK(ok.find("left") != std::string::npos);
        CHECK(ok.find("one pool") != std::string::npos);
        CHECK(uma_slot_budget_line(w, "two contexts", ~0ull, ctx, 2).find("overflows") != std::string::npos);
    }
    if (fails == 0) std::printf("uma_cache_test: all checks passed\n");
    return fails == 0 ? 0 : 1;
}
