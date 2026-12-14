#pragma once

#include "strata/kernels/mrope.hpp"
#include <utility>

namespace strata::core {

// Owns a registry identity only. Neither table memory nor captured graphs are
// owned here. The caller must retain the backing until all users are quiescent.
class QsaRopeRegistration {
public:
    QsaRopeRegistration() = default;
    ~QsaRopeRegistration() { reset(); }
    QsaRopeRegistration(const QsaRopeRegistration&) = delete;
    QsaRopeRegistration& operator=(const QsaRopeRegistration&) = delete;
    QsaRopeRegistration(QsaRopeRegistration&& other) noexcept { *this = std::move(other); }
    QsaRopeRegistration& operator=(QsaRopeRegistration&& other) noexcept {
        if (this != &other) { reset(); token_ = other.token_; other.token_ = {}; }
        return *this;
    }
    void reset() noexcept {
        if (token_) strata::kernels::rope_table_release_owned(token_);
        token_ = {};
    }
    bool register_table(const float* cos, const float* sin, int max_pos, const strata::kernels::RopeScaling& scaling) {
        const auto next = strata::kernels::rope_table_register_owned(cos, sin, max_pos, scaling);
        if (!next) return false; // previous owner and current registry remain unchanged
        reset(); // the old generation cannot erase the just-published generation
        token_ = next;
        return true;
    }
private:
    strata::kernels::RopeRegistrationToken token_{};
};

} // namespace strata::core
