// Closed startup profile and private stdout for Linux Orin shared serving.
#pragma once

#include <array>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <fcntl.h>
#include <streambuf>
#include <string>
#include <string_view>
#include <unistd.h>

namespace strata::program::orin_shared_serve {

// Check the entire opt-in command before opening model files or touching CUDA.
// Null value means a switch; empty value means a required artifact path.
struct CheckpointLaunch {
    bool enabled = false;
    bool policy_adaptive = false;
    bool interval_given = false, slots_given = false, min_given = false;
    uint32_t interval = 4096, slots = 3, min_target = 2048;
    // --orin-shared-picture-dir: the directory the serving engine reads <id>.sve1 picture embeddings from.
    // Empty (the default) keeps the lane closed: S_IMG is refused and no picture file is opened.
    std::string picture_dir;
    // --orin-shared-sampling: this lane takes a run's sampling from that run's own S_CFG frame.
    // False (the default) keeps the lane closed: S_CFG is refused and every run draws greedy.  The profile's
    // --temperature 0 stays required either way - it is what a run with no frame draws with.
    bool sampling = false;
};

inline bool decimal_value(std::string_view value, uint32_t low, uint32_t high, uint32_t& out) {
    if (value.empty() || value.substr(0, 2) == "--") return false;
    uint64_t parsed = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || parsed < low || parsed > high)
        return false;
    out = (uint32_t) parsed;
    return true;
}

inline bool launch_arguments(int argc, char* const* argv, CheckpointLaunch* checkpoints = nullptr) {
    struct Flag { std::string_view name; const char* value; };
    constexpr Flag profile[] = {
        {"--serve", nullptr}, {"--orin-shared-kv", nullptr},
        {"--orin-shared-mtp-batch", nullptr}, {"--mtp", ""}, {"--stop-eos", nullptr}, {"--eos-ids", ""},
        {"--pack", ""}, {"--native", ""}, {"--native-dense-gguf", ""}, {"--ple-gguf", ""}, {"--expert-profile", ""},
        {"--expert-cache-zero", nullptr}, {"--no-prefill-borrow", nullptr},
        {"--max-context", "262144"}, {"--kv", "int8"}, {"--spec", "2"}, {"--prefill", "1024"},
        {"--temperature", "0"}, {"--pcie-mode", "direct"}, {"--pcie-frac", "1"}, {"--adapt-swaps", "0"},
        {"--suffix-draft", "0"}, {"--lookup-chain", "0"}, {"--vram-reserve-mib", "8192"},
        {"--prompt-cache", "0"}, {"--conversation-cache-mib", "0"}, {"--conversation-cache-slots", "0"},
        // The n-gram table is read from SSD, named explicitly rather than left to the default: an explicit --ple-io
        // wins over the auto residency policy (src/program/generate.cpp:7092 `!o.ple_io_explicit`), so nothing locks
        // the table into RAM on a lane whose resident INT8 KV pool is 1,048,576 cells.
        {"--ple-io", "direct"},
    };
    std::array<bool, sizeof(profile) / sizeof(profile[0])> seen{};
    CheckpointLaunch parsed;
    bool checkpoint_seen = false, policy_seen = false, interval_seen = false, slots_seen = false, min_seen = false;
    bool picture_seen = false, sampling_seen = false;
    for (int i = 1; i < argc; ++i) {
        size_t n = 0;
        while (n < seen.size() && profile[n].name != argv[i]) ++n;
        if (n != seen.size()) {
            if (seen[n]) return false;
            seen[n] = true;
            if (const char* expected = profile[n].value) {
                if (++i == argc) return false;
                const std::string_view value(argv[i]);
                if (value.empty() || value.substr(0, 2) == "--" || (*expected && value != expected)) return false;
            }
            continue;
        }
        const std::string_view flag(argv[i]);
        if (flag == "--orin-shared-checkpoints") {
            if (checkpoint_seen) return false;
            checkpoint_seen = true;
            continue;
        }
        if (flag == "--checkpoint-policy") {
            if (policy_seen) return false;
            if (++i == argc) return false;
            const std::string_view value(argv[i]);
            if (value != "adaptive") return false;   // this opt-in serving lane is adaptive or it is not enabled
            policy_seen = true;
            parsed.policy_adaptive = true;
            continue;
        }
        if (flag == "--orin-checkpoint-interval") {
            if (interval_seen) return false;
            if (++i == argc) return false;
            if (!decimal_value(argv[i], 1, 262144, parsed.interval)) return false;
            interval_seen = true;
            continue;
        }
        if (flag == "--orin-checkpoint-slots") {
            if (slots_seen) return false;
            if (++i == argc) return false;
            if (!decimal_value(argv[i], 2, 4, parsed.slots)) return false;
            slots_seen = true;
            continue;
        }
        if (flag == "--orin-checkpoint-min-target") {
            if (min_seen) return false;
            if (++i == argc) return false;
            if (!decimal_value(argv[i], 1, 262144, parsed.min_target)) return false;
            min_seen = true;
            continue;
        }
        if (flag == "--orin-shared-picture-dir") {
            if (picture_seen) return false;
            if (++i == argc) return false;
            const std::string_view value(argv[i]);
            // An absolute directory, no longer than the wire can carry, and not another switch in disguise.
            if (value.empty() || value[0] != '/' || value.substr(0, 2) == "--" || value.size() > 512 ||
                value.back() == '/') return false;
            parsed.picture_dir = std::string(value);
            picture_seen = true;
            continue;
        }
        if (flag == "--orin-shared-sampling") {
            if (sampling_seen) return false;
            sampling_seen = true;
            continue;
        }
        return false;
    }
    if ((policy_seen || interval_seen || slots_seen || min_seen) && !checkpoint_seen) return false;
    const bool batch_mtp = seen[2];
    const bool mtp_path = seen[3];
    const bool stop_eos = seen[4];
    if (batch_mtp != mtp_path || (batch_mtp && (!stop_eos || checkpoint_seen))) return false;
    // The sampled-MTP backend has no picture path: S_IMG is refused there, so a picture directory is not accepted
    // on that profile either.
    if (batch_mtp && picture_seen) return false;
    // The sampled-MTP lane already names each owner's sampling on its S_BATCH clause; S_CFG is the serial lane's.
    if (batch_mtp && sampling_seen) return false;
    parsed.enabled = checkpoint_seen;
    parsed.sampling = sampling_seen;
    parsed.interval_given = interval_seen;
    parsed.slots_given = slots_seen;
    parsed.min_given = min_seen;
    for (size_t i = 0; i < seen.size(); ++i) {
        if (i >= 2 && i <= 5) continue; // sampled-MTP switches are optional on the serial profile
        if (!seen[i]) return false;
    }
    if (checkpoints) *checkpoints = parsed;
    return true;
}

// Preserve the original stdout pipe for wire frames; from this point onward all
// ordinary startup/library stdout shares stderr. The default and probe paths
// never redirect either descriptor. This streambuf does not retain user data.
class WireOutput : public std::streambuf {
    int fd_ = -1;
protected:
    std::streamsize xsputn(const char* data, std::streamsize size) override {
        std::streamsize sent = 0;
        while (sent < size) {
            const auto n = ::write(fd_, data + sent, static_cast<size_t>(size - sent));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            sent += n;
        }
        return sent;
    }
    int_type overflow(int_type c) override {
        if (traits_type::eq_int_type(c, traits_type::eof())) return traits_type::not_eof(c);
        const char byte = traits_type::to_char_type(c);
        return xsputn(&byte, 1) == 1 ? c : traits_type::eof();
    }
public:
    WireOutput() = default;
    WireOutput(const WireOutput&) = delete;
    WireOutput& operator=(const WireOutput&) = delete;
    bool open() {
        if (fd_ != -1) return false;
        fd_ = ::fcntl(STDOUT_FILENO, F_DUPFD_CLOEXEC, 3);
        if (fd_ == -1) return false;
        return ::dup2(STDERR_FILENO, STDOUT_FILENO) != -1;
    }
    ~WireOutput() override { if (fd_ != -1) ::close(fd_); }
};

} // namespace strata::program::orin_shared_serve
