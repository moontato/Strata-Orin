// Closed startup profile and private stdout for Linux Orin shared serving.
#pragma once

#include <array>
#include <cerrno>
#include <fcntl.h>
#include <streambuf>
#include <string_view>
#include <unistd.h>

namespace strata::program::orin_shared_serve {

// Check the entire opt-in command before opening model files or touching CUDA.
// Null value means a switch; empty value means a required artifact path.
inline bool launch_arguments(int argc, char* const* argv) {
    struct Flag { std::string_view name; const char* value; };
    constexpr Flag profile[] = {
        {"--serve", nullptr}, {"--orin-shared-kv", nullptr},
        {"--pack", ""}, {"--native", ""}, {"--native-dense-gguf", ""}, {"--ple-gguf", ""}, {"--expert-profile", ""},
        {"--expert-cache-zero", nullptr}, {"--no-prefill-borrow", nullptr},
        {"--max-context", "262144"}, {"--kv", "int8"}, {"--spec", "2"}, {"--prefill", "1024"},
        {"--temperature", "0"}, {"--pcie-mode", "direct"}, {"--pcie-frac", "1"}, {"--adapt-swaps", "0"},
        {"--suffix-draft", "0"}, {"--lookup-chain", "0"}, {"--vram-reserve-mib", "8192"},
        {"--prompt-cache", "0"}, {"--conversation-cache-mib", "0"}, {"--conversation-cache-slots", "0"},
    };
    std::array<bool, sizeof(profile) / sizeof(profile[0])> seen{};
    for (int i = 1; i < argc; ++i) {
        size_t n = 0;
        while (n < seen.size() && profile[n].name != argv[i]) ++n;
        if (n == seen.size() || seen[n]) return false;
        seen[n] = true;
        if (const char* expected = profile[n].value) {
            if (++i == argc) return false;
            const std::string_view value(argv[i]);
            if (value.empty() || value.substr(0, 2) == "--" || (*expected && value != expected)) return false;
        }
    }
    for (const bool present : seen) if (!present) return false;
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
