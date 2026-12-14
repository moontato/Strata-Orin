#pragma once

namespace strata::core {

// Profile loading historically treats zero as auto. The explicit override is
// independent of argument order and applies even when a profile is loaded.
inline constexpr int expert_cache_requested_slots(int requested, bool force_zero) {
    return force_zero ? 0 : requested;
}

inline constexpr int expert_cache_profile_slots(int requested, bool force_zero) {
    return force_zero ? 0 : (requested == 0 ? -1 : requested);
}

}  // namespace strata::core
