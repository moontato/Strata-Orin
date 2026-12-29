// Host-only bookkeeping for one serial serving speculative window.
#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <string>

namespace strata::program::orin_shared_serve {

// The verifier scores out[i] from input win[i]. The first emitted token, win[0],
// was chosen by the preceding step and therefore carries that step's logprob.
class MtpPendingWindow {
public:
    static constexpr int max_width = 4;

    struct Emission {
        int64_t token = -1;
        int64_t next = -1;
        std::string logprob;
        std::string next_logprob;
    };

    bool open(uint32_t pos, const int64_t* win, const int64_t* out, int width,
              const std::string& first_logprob, const std::string* row_logprobs) {
        if (active_ || !win || !out || width < 2 || width > max_width ||
            pos > std::numeric_limits<uint32_t>::max() - static_cast<uint32_t>(width)) return false;
        for (int i = 0; i < width; ++i) if (win[i] < 0 || out[i] < 0) return false;
        int accepted = 1;
        while (accepted < width && win[accepted] == out[accepted - 1]) ++accepted;
        pos_ = pos;
        width_ = width;
        accepted_ = accepted;
        cursor_ = 0;
        first_logprob_ = first_logprob;
        for (int i = 0; i < width; ++i) {
            win_[i] = win[i];
            out_[i] = out[i];
            row_logprobs_[i] = row_logprobs && i < accepted ? row_logprobs[i] : std::string{};
        }
        active_ = true;
        return true;
    }

    bool take(Emission& emission) {
        if (!active_ || cursor_ >= accepted_) return false;
        const int i = cursor_++;
        emission.token = win_[i];
        emission.next = out_[i];
        emission.logprob = i == 0 ? first_logprob_ : row_logprobs_[i - 1];
        emission.next_logprob = row_logprobs_[i];
        return true;
    }

    void clear() { *this = MtpPendingWindow{}; }
    bool active() const { return active_; }
    bool exhausted() const { return active_ && cursor_ == accepted_; }
    uint32_t pos() const { return pos_; }
    int width() const { return width_; }
    int accepted() const { return accepted_; }
    int consumed() const { return cursor_; }
    int64_t token_at(int i) const { return active_ && i >= 0 && i < accepted_ ? win_[i] : -1; }
    uint32_t occupied() const { return pos_ + static_cast<uint32_t>(cursor_); }

private:
    bool active_ = false;
    uint32_t pos_ = 0;
    int width_ = 0, accepted_ = 0, cursor_ = 0;
    std::array<int64_t, max_width> win_{}, out_{};
    std::array<std::string, max_width> row_logprobs_{};
    std::string first_logprob_;
};

inline bool mtp_may_propose(bool enabled, bool draft_available, bool greedy, bool has_bias,
                            uint32_t remaining) {
    return enabled && draft_available && remaining > 1 && (greedy || !has_bias);
}

} // namespace strata::program::orin_shared_serve
