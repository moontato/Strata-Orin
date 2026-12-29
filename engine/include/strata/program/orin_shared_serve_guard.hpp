// Opt-in host-memory fail-stop guard for shared Orin serving.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace strata::program::orin_shared_serve_guard {

inline constexpr uint64_t kib_per_gib = 1024ULL * 1024ULL;
inline constexpr uint64_t startup_min_kib = 32ULL * kib_per_gib;
inline constexpr uint64_t runtime_min_kib = 8ULL * kib_per_gib;

// Accepts exactly one decimal MemAvailable field, with the Linux kB unit.
inline bool parse_memavailable_kib(std::string_view text, uint64_t& available_kib) {
    bool found = false;
    uint64_t parsed = 0;
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t end = text.find('\n', pos);
        std::string_view line = text.substr(pos, end == text.npos ? text.size() - pos : end - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        size_t cursor = 0;
        while (cursor < line.size() && (line[cursor] == ' ' || line[cursor] == '\t')) ++cursor;
        constexpr std::string_view key = "MemAvailable:";
        if (line.substr(cursor, key.size()) == key) {
            if (found) return false;
            found = true;
            cursor += key.size();
            while (cursor < line.size() && (line[cursor] == ' ' || line[cursor] == '\t')) ++cursor;
            const size_t digits = cursor;
            uint64_t value = 0;
            while (cursor < line.size() && line[cursor] >= '0' && line[cursor] <= '9') {
                const unsigned digit = static_cast<unsigned>(line[cursor++] - '0');
                if (value > (std::numeric_limits<uint64_t>::max() - digit) / 10) return false;
                value = value * 10 + digit;
            }
            if (cursor == digits) return false;
            while (cursor < line.size() && (line[cursor] == ' ' || line[cursor] == '\t')) ++cursor;
            if (line.substr(cursor) != "kB") return false;
            parsed = value;
        }
        if (end == text.npos) break;
        pos = end + 1;
    }
    if (!found) return false;
    available_kib = parsed;
    return true;
}

inline bool read_memavailable_kib(uint64_t& available_kib) {
    std::ifstream input("/proc/meminfo");
    if (!input) return false;
    std::string contents;
    contents.reserve(4096);
    char chunk[1024];
    while (input) {
        input.read(chunk, sizeof(chunk));
        const auto count = input.gcount();
        if (count > 0) {
            if (contents.size() + static_cast<size_t>(count) > 65536) return false;
            contents.append(chunk, static_cast<size_t>(count));
        }
    }
    if (!input.eof()) return false;
    return parse_memavailable_kib(contents, available_kib);
}

class HostWatchdog {
    using Reader = std::function<bool(uint64_t&)>;
    Reader reader_ = read_memavailable_kib;
    std::chrono::milliseconds interval_{500};
    std::atomic<bool> stopping_{false};
    std::thread worker_;

    void monitor() noexcept {
        while (!stopping_.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(interval_);
            if (stopping_.load(std::memory_order_acquire)) break;
            uint64_t available = 0;
            try {
                if (!reader_(available) || available < runtime_min_kib) std::_Exit(86);
            } catch (...) {
                std::_Exit(86);
            }
        }
    }
public:
    HostWatchdog() = default;
#ifdef STRATA_ORIN_SHARED_SERVE_GUARD_TESTING
    // Test-only dependency injection; this constructor is absent from runtime builds.
    template<class ReaderLike>
    HostWatchdog(ReaderLike reader, std::chrono::milliseconds interval)
        : reader_(std::move(reader)), interval_(interval) {}
#endif
    HostWatchdog(const HostWatchdog&) = delete;
    HostWatchdog& operator=(const HostWatchdog&) = delete;
    HostWatchdog(HostWatchdog&&) = delete;
    HostWatchdog& operator=(HostWatchdog&&) = delete;

    // What this watchdog will actually poll at, so a start-up line can report the interval it really runs with.
    int interval_ms() const noexcept { return (int) interval_.count(); }

    bool start() noexcept {
        if (worker_.joinable()) return false;
        uint64_t available = 0;
        try {
            if (!reader_(available) || available < startup_min_kib) return false;
        } catch (...) {
            return false;
        }
        stopping_.store(false, std::memory_order_release);
        try {
            worker_ = std::thread([this] { monitor(); });
        } catch (...) {
            return false;
        }
        return true;
    }
    ~HostWatchdog() {
        stopping_.store(true, std::memory_order_release);
        if (worker_.joinable()) worker_.join();
    }
};

} // namespace strata::program::orin_shared_serve_guard
