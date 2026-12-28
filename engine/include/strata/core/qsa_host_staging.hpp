#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

namespace strata::core {

// Owns one pinned allocation, not its CUDA alias. No automatic ownership is
// attached to the raw pointers used by QsaState or copied execution views.
class QsaPinnedBuffer {
public:
    using Release = void (*)(void*) noexcept;
    QsaPinnedBuffer() = default;
    ~QsaPinnedBuffer() { reset(); }
    QsaPinnedBuffer(const QsaPinnedBuffer&) = delete;
    QsaPinnedBuffer& operator=(const QsaPinnedBuffer&) = delete;
    QsaPinnedBuffer(QsaPinnedBuffer&& other) noexcept { *this = std::move(other); }
    QsaPinnedBuffer& operator=(QsaPinnedBuffer&& other) noexcept {
        if (this != &other) {
            reset(); ptr_ = other.ptr_; release_ = other.release_;
            other.ptr_ = nullptr; other.release_ = nullptr;
        }
        return *this;
    }
    void reset() noexcept {
        if (ptr_) release_(ptr_);
        ptr_ = nullptr; release_ = nullptr;
    }
    int32_t* get() const noexcept { return static_cast<int32_t*>(ptr_); }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }
    template<class Ops> static QsaPinnedBuffer allocate(size_t bytes) {
        void* p = Ops::allocate(bytes);
        return p ? QsaPinnedBuffer(p, &Ops::release) : QsaPinnedBuffer{};
    }
private:
    QsaPinnedBuffer(void* p, Release release) noexcept : ptr_(p), release_(release) {}
    void* ptr_ = nullptr;
    Release release_ = nullptr;
};

struct QsaPinnedStaging {
    QsaPinnedBuffer step, pos;
    template<class Ops> static QsaPinnedStaging allocate(size_t step_bytes, size_t pos_bytes) {
        QsaPinnedStaging result;
        result.step = QsaPinnedBuffer::allocate<Ops>(step_bytes);
        if (!result.step) return {};
        result.pos = QsaPinnedBuffer::allocate<Ops>(pos_bytes);
        if (!result.pos) return {}; // result's first allocation is released
        return result;
    }
    explicit operator bool() const noexcept { return bool(step) && bool(pos); }
};

// Preserve the existing per-use alias lookup and copy fallback. An alias is a
// borrowed device address, never an owner. Only publish a pair when both exist.
template<class Ops>
bool qsa_staging_aliases(int32_t* step, int32_t* pos, int32_t*& step_alias, int32_t*& pos_alias) {
    step_alias = nullptr; pos_alias = nullptr;
    int32_t* a = nullptr; int32_t* b = nullptr;
    if (!Ops::alias(step, a) || !a || !Ops::alias(pos, b) || !b) return false;
    step_alias = a; pos_alias = b;
    return true;
}

} // namespace strata::core
