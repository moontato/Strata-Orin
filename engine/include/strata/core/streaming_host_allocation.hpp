#pragma once

#include <cstddef>
#include <utility>

namespace strata::core {

// Sole owner of one streaming-KV host allocation. Views of the allocation must
// not copy this object or outlive it. Does not own any device alias.
class StreamingHostAllocation {
public:
    enum class Kind { None, CudaHost, RegisteredAnonymous };
    using Release = void (*)(void*, size_t) noexcept;

    StreamingHostAllocation() = default;
    ~StreamingHostAllocation() { reset(); }
    StreamingHostAllocation(const StreamingHostAllocation&) = delete;
    StreamingHostAllocation& operator=(const StreamingHostAllocation&) = delete;
    StreamingHostAllocation(StreamingHostAllocation&& other) noexcept { *this = std::move(other); }
    StreamingHostAllocation& operator=(StreamingHostAllocation&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_; bytes_ = other.bytes_; kind_ = other.kind_; release_ = other.release_;
            other.ptr_ = nullptr; other.bytes_ = 0; other.kind_ = Kind::None; other.release_ = nullptr;
        }
        return *this;
    }
    void reset() noexcept {
        if (ptr_ && release_) release_(ptr_, bytes_);
        ptr_ = nullptr; bytes_ = 0; kind_ = Kind::None; release_ = nullptr;
    }
    void* get() const noexcept { return ptr_; }
    size_t bytes() const noexcept { return bytes_; }
    Kind kind() const noexcept { return kind_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }

    // Ops methods are static. A failed registration must not retain a registration;
    // this factory immediately unmaps that anonymous allocation before trying CUDA.
    template<class Ops>
    static StreamingHostAllocation allocate(size_t bytes, bool register_first, bool allow_register) {
        auto cuda = [bytes]() -> StreamingHostAllocation {
            void* p = Ops::allocate_cuda(bytes);
            return p ? StreamingHostAllocation(p, bytes, Kind::CudaHost, &Ops::release_cuda) : StreamingHostAllocation{};
        };
        auto registered = [bytes]() -> StreamingHostAllocation {
            void* p = Ops::map_anonymous(bytes);
            if (!p) return {};
            if (!Ops::register_memory(p, bytes)) { Ops::unmap_anonymous(p, bytes); return {}; }
            return StreamingHostAllocation(p, bytes, Kind::RegisteredAnonymous, &Ops::release_registered);
        };
        if (allow_register && register_first) {
            auto a = registered();
            return a ? std::move(a) : cuda();
        }
        auto a = cuda();
        return a ? std::move(a) : (allow_register ? registered() : StreamingHostAllocation{});
    }
private:
    StreamingHostAllocation(void* p, size_t bytes, Kind kind, Release release) noexcept
        : ptr_(p), bytes_(bytes), kind_(kind), release_(release) {}
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
    Kind kind_ = Kind::None;
    Release release_ = nullptr;
};

} // namespace strata::core
