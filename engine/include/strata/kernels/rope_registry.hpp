#pragma once

#include <cstdint>
#include <limits>
#include <mutex>

namespace strata::kernels {

// An identity, not an owner. Only the holder of the corresponding owner may
// release it; a generation is never reused within this registry's lifetime.
struct RopeRegistrationToken {
    uint64_t generation = 0;
    int device = -1;
    explicit operator bool() const noexcept { return generation != 0; }
};

// Host-only registry. Table memory is always owned elsewhere, and a snapshot
// may already be embedded in an in-flight kernel or captured graph.
template<class Table, class Scaling, int Devices>
class RopeRegistry {
    struct Entry {
        Table table{};
        Scaling scaling{};
        uint64_t generation = 0;
        bool legacy = false;
    };
public:
    RopeRegistrationToken set(int device, Table table, const Scaling& scaling, bool legacy) {
        std::lock_guard<std::mutex> lock(mu_);
        if (device < 0 || device >= Devices || next_ == std::numeric_limits<uint64_t>::max()) return {};
        const uint64_t id = ++next_;
        entries_[device] = Entry{table, scaling, id, legacy};
        return {id, device};
    }
    void release(RopeRegistrationToken token) {
        std::lock_guard<std::mutex> lock(mu_);
        if (token.device >= 0 && token.device < Devices && token.generation != 0 &&
            entries_[token.device].generation == token.generation) entries_[token.device] = Entry{};
    }
    // Backward-compatible pointer-only releases apply only to legacy sets. They
    // cannot invalidate a newer owned registration, even at the same address.
    void release_legacy(const float* cos) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!cos) return;
        for (auto& e : entries_) if (e.legacy && e.table.cos == cos) e = Entry{};
    }
    template<class Equal> Table get(int device, const Scaling& scaling, Equal equal) {
        std::lock_guard<std::mutex> lock(mu_);
        if (device < 0 || device >= Devices) return {};
        const Entry& e = entries_[device];
        return e.table.cos && equal(e.scaling, scaling) ? e.table : Table{};
    }
private:
    std::mutex mu_;
    uint64_t next_ = 0;
    Entry entries_[Devices]{};
};

} // namespace strata::kernels
