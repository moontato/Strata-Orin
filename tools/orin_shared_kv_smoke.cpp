// Standalone SM87 resident INT8 K/V backing smoke. Links the production kv_q8.cu;
// does not initialize a model, Prefill, Verifier, or mutate default inference.
#include <cuda_runtime.h>
#include "strata/core/layout.hpp"
#include "strata/core/orin_shared_kv_pool.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "orin_shared_kv_smoke_layout.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Pool = strata::core::OrinSharedKvPool;
using namespace strata::kernels;
constexpr uint64_t GiB = 1ull << 30, Floor = 8 * GiB, Start = 32 * GiB;
constexpr auto Geo = strata::core::kCompiledGeometry;
constexpr size_t Layers = Geo.n_qsa_layers(), Values = Geo.n_head_kv * Geo.head_dim;
constexpr size_t Codes = Pool::physical_cells * Values;
constexpr size_t Scales = Codes / KV_Q8_GROUP * sizeof(uint16_t);
constexpr size_t Payload = Layers * (2 * Codes + 2 * Scales);
constexpr size_t MapPages = Pool::conversation_cells / Pool::block_cells;
constexpr auto Io = strata::orin_kv_smoke::slot_layout(MapPages, kStepCount, Layers * Values);
constexpr size_t IoAlign = strata::orin_kv_smoke::kIoAlignment;
constexpr size_t IoBytes = Pool::slot_count * Io.stride;
constexpr uint8_t Touch = 0xa5;
static_assert(Layers == 10 && Values == 512 && Geo.head_dim == 256 && Payload == 11072962560ull);
static_assert(Codes % 256 == 0 && Scales % 256 == 0 && MapPages * Pool::block_cells == Pool::conversation_cells);
static_assert(IoAlign >= alignof(ushort4) && IoAlign >= alignof(uint4));
static_assert((Values * sizeof(uint16_t)) % IoAlign == 0 && (Values * sizeof(float)) % IoAlign == 0);
static_assert(Io.stride % IoAlign == 0 && IoBytes == 1294464);

[[noreturn]] void unsafe(cudaError_t e, const char* at) {
    std::fprintf(stderr, "shared KV smoke: unsafe CUDA failure at %s: %s\n", at, cudaGetErrorString(e));
    std::fflush(nullptr);
    std::_Exit(1);  // Unknown completion: never free/remap dangling graph bindings.
}
void gpu(cudaError_t e, const char* at) { if (e != cudaSuccess) unsafe(e, at); }
void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }

uint64_t available() {
    std::ifstream in("/proc/meminfo");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("MemAvailable:", 0) != 0) continue;
        unsigned long long kib = 0;
        char unit[8]{};
        if (std::sscanf(line.c_str(), "MemAvailable: %llu %7s", &kib, unit) == 2 && std::string(unit) == "kB" &&
            kib <= std::numeric_limits<uint64_t>::max() / 1024) return kib * 1024;
        break;
    }
    throw std::runtime_error("cannot read host memory headroom");
}
struct Memory { uint64_t host, device; };
Memory memory(const char* where, uint64_t prospective = 0) {
    size_t free = 0, total = 0;
    gpu(cudaMemGetInfo(&free, &total), where);
    const auto host = available();
    std::printf("MEM %s host=%llu device=%llu planned=%llu total=%llu\n", where,
                (unsigned long long)host, (unsigned long long)free,
                (unsigned long long)prospective, (unsigned long long)total);
    check(std::min<uint64_t>(host, free) >= Floor + prospective, "strict shared-pool admission refused");
    return {host, free};
}

struct Q8Layer { int8_t *k = nullptr, *v = nullptr; uint16_t *ks = nullptr, *vs = nullptr; };
struct Slot {
    int32_t *map = nullptr, *step = nullptr, *id = nullptr;
    float *k = nullptr, *v = nullptr;
    uint16_t *out_k = nullptr, *out_v = nullptr;
    cudaGraphExec_t write = nullptr, read = nullptr;
};

class Probe {
public:
    void open() {
        check(available() >= Start, "32 GiB startup floor");
        cudaDeviceProp prop{};
        gpu(cudaGetDeviceProperties(&prop, 0), "device identity");
        check(prop.integrated && prop.major == 8 && prop.minor == 7, "standalone probe requires integrated SM87");
        gpu(cudaSetDevice(0), "configure device");
        check(s_.page_size == Pool::block_cells, "native resident page granule disagrees with ledger");
        constexpr auto budget = Payload + IoBytes + GiB;
        const auto before = memory("before allocation", budget);
        alloc(backing_, Payload);
        check(reinterpret_cast<uintptr_t>(backing_) % IoAlign == 0, "unaligned K/V root");
        // Write a nonzero pattern across the full root. Read both ends of each
        // carved range to attest the touch without treating an UMA gauge as a byte ledger.
        gpu(cudaMemset(backing_, Touch, Payload), "touch entire K/V allocation");
        gpu(cudaDeviceSynchronize(), "physical commitment");
        memory("payload committed", IoBytes + GiB);
        unsigned verified_edges = 0;
        for (size_t l = 0; l < Layers; ++l) {
            auto* p = backing_ + l * (2 * Codes + 2 * Scales);
            layers_[l] = {reinterpret_cast<int8_t*>(p), reinterpret_cast<int8_t*>(p + Codes),
                          reinterpret_cast<uint16_t*>(p + 2 * Codes), reinterpret_cast<uint16_t*>(p + 2 * Codes + Scales)};
            for (size_t length : {Codes, Codes, Scales, Scales}) {
                for (size_t at : {size_t{0}, length - 1}) {
                    uint8_t value = 0;
                    gpu(cudaMemcpy(&value, p + at, 1, cudaMemcpyDeviceToHost), "read K/V touch sentinel");
                    check(value == Touch, "K/V touch sentinel mismatch");
                    ++verified_edges;
                }
                p += length;
            }
        }
        std::printf("PAYLOAD_TOUCH bytes=%zu verified_range_edges=%u pattern=a5\n", Payload, verified_edges);
        alloc(io_, IoBytes);
        gpu(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "probe stream");
        for (size_t i = 0; i < slots_.size(); ++i) {
            auto* p = io_ + i * Io.stride;
            auto take = [p](size_t offset) {
                check(reinterpret_cast<uintptr_t>(p + offset) % IoAlign == 0, "unaligned graph I/O pointer");
                return p + offset;
            };
            auto& slot = slots_[i];
            slot.map = reinterpret_cast<int32_t*>(take(Io.map));
            slot.step = reinterpret_cast<int32_t*>(take(Io.step));
            slot.id = reinterpret_cast<int32_t*>(take(Io.id));
            slot.k = reinterpret_cast<float*>(take(Io.k));
            slot.v = reinterpret_cast<float*>(take(Io.v));
            slot.out_k = reinterpret_cast<uint16_t*>(take(Io.out_k));
            slot.out_v = reinterpret_cast<uint16_t*>(take(Io.out_v));
            gpu(cudaMemset(slot.map, 0xff, MapPages * sizeof(int32_t)), "initialize private map");
        }
        gpu(cudaDeviceSynchronize(), "map initialization");
        std::printf("IO_LAYOUT alignment=%zu slot_stride=%zu out_k_offset=%zu out_v_offset=%zu validated_slots=%u\n",
                    IoAlign, Io.stride, Io.out_k, Io.out_v, Pool::slot_count);
        for (auto& slot : slots_) { capture(slot, true); capture(slot, false); }
        const auto after = memory("graphs captured");
        auto drop = [](uint64_t a, uint64_t b) { return a > b ? a - b : 0; };
        check(std::max(drop(before.host, after.host), drop(before.device, after.device)) <= budget,
              "observed startup spend exceeded payload, I/O, and opaque allowance");
        std::printf("READY slots=%u physical_cells=%u physical_pages=%u max_conversation=%u payload_bytes=%zu "
                    "io_bytes=%zu capture_count=%u\n", Pool::slot_count, Pool::physical_cells, pool_.physical_page_count(),
                    Pool::conversation_cells, Payload, IoBytes, captures_);
    }

    void exercise() {
        // First reserve 128K each; then extend every owner from a separated range to its full 256K.
        // Four owners at their full length are exactly what the 1048576-cell pool holds.  This deliberately
        // makes each final logical map non-identity and discontinuous.
        constexpr uint32_t base = 131072, full = Pool::conversation_cells;
        for (uint32_t i = 0; i < Pool::slot_count; ++i) {
            acquire(i, base);
            write_check(i, base - 1, i + 1);
        }
        for (uint32_t i = 0; i < Pool::slot_count; ++i) {
            grow(i, full);
            read_check(i, base - 1, i + 1);
            write_check(i, base, i + 9);
            write_check(i, full - 1, i + 17);
            uint32_t last_old = 0, first_new = 0;
            check(pool_.page(handles_[i], base/Pool::block_cells-1, last_old) &&
                  pool_.page(handles_[i], base/Pool::block_cells, first_new) && first_new != last_old + 1,
                  "test did not exercise a discontinuous device map");
        }
        check(pool_.free_pages() == 0, "four-slot assignment did not fill pool");
        Pool::Ticket bad;
        // Each owner is already at the length its lease may reach, and the pool has no page left: neither ask
        // is admitted, and a refused ask takes nothing from the ledger.
        check(!pool_.grow(handles_[0], full + Pool::block_cells, bad) &&
              !pool_.grow(handles_[2], full + 1, bad), "over-capacity reservation was accepted");
        check(pool_.free_pages() == 0 && pool_.committed_pages(handles_[0]) == full / Pool::block_cells,
              "a refused reservation took a page it should not have");
        for (uint32_t i = 0; i < Pool::slot_count; ++i) read_check(i, full - 1, i + 17);
        std::printf("CAPACITY slots=4 assigned=262144,262144,262144,262144 free_pages=0 denied_overcommit=1\n");
        memory("four assigned");

        // A 1048576-cell pool is full only when all four leases hold their full 262144 cells, so the pages two
        // releases hand back go to fresh generations on those same slots - and the two leases that were never
        // touched stay addressable while that happens.
        const auto old1 = handles_[1], old3 = handles_[3];
        release(1); release(3);
        check(!pool_.valid(old1) && !pool_.valid(old3), "released generations are still valid");
        acquire(1, full); acquire(3, full);
        check(pool_.free_pages() == 0, "four max-length leases did not fill pool");
        write_check(0, full - 1, 30); write_check(2, full - 1, 31);
        read_check(0, base - 1, 1); read_check(2, base - 1, 3);
        read_check(0, full - 1, 17); read_check(2, full - 1, 19);
        read_check(0, full - 1, 30); read_check(2, full - 1, 31);
        std::printf("CAPACITY slots=4 assigned=262144,262144,262144,262144 free_pages=0\n");
        memory("four assignments refilled");

        // Redistribute physically released pages to a new generation and prove the
        // two surviving slots are still addressable before touching the recycled cells.
        // The lease being released here is replaced by its own next generation, which is the one handed the pages
        // it gave back: the old handle must not see them and the new one must.
        const auto old0 = handles_[0];
        const uint32_t released_page = physical(0, full - 1);
        release(0);
        acquire(0, full);
        check(!pool_.valid(old0) && !pool_.valid(old1) && pool_.free_pages() == 0, "unsafe reuse");
        uint32_t recycled_position = full;
        for (uint32_t i = 0; i < MapPages; ++i) {
            uint32_t page = 0;
            check(pool_.page(handles_[0], i, page), "missing recycled page");
            if (page == released_page) { recycled_position = i * Pool::block_cells + (full - 1) % Pool::block_cells; break; }
        }
        check(recycled_position < full, "test did not hand released owner pages back to a new generation");
        write_check(0, recycled_position, 32);
        read_check(2, full - 1, 19); read_check(2, full - 1, 31);
        Pool::Ticket reset;
        Pool::Handle future;
        const auto former = handles_[1];
        check(pool_.reset(former, reset, future), "reset reservation refused");
        publish(reset); handles_[1] = future;
        check(!pool_.valid(former) && pool_.valid(future) && pool_.cells(future) == 0, "reset generation/length failed");
        grow(1, 1);
        write_check(1, 0, 33);
        const auto free_before_tail = pool_.free_pages();
        grow(1, Pool::block_cells);
        check(pool_.free_pages() == free_before_tail, "growing into reserved tail consumed a second page");
        write_check(1, Pool::block_cells - 1, 34);
        read_check(1, 0, 33);
        read_check(2, full - 1, 31);
        release(0); release(1); release(2); release(3);
        check(pool_.free_pages() == pool_.physical_page_count() && captures_ == 2 * Pool::slot_count,
              "pool not empty or a graph was recaptured");
    }

    void close() {
        if (stream_) gpu(cudaDeviceSynchronize(), "drain before graph destruction");
        for (auto& slot : slots_) {
            if (slot.write) gpu(cudaGraphExecDestroy(slot.write), "destroy write graph");
            if (slot.read) gpu(cudaGraphExecDestroy(slot.read), "destroy read graph");
            slot.write = slot.read = nullptr;
        }
        if (stream_) { gpu(cudaStreamDestroy(stream_), "destroy graph stream"); stream_ = nullptr; }
        if (io_) { gpu(cudaFree(io_), "free I/O root"); io_ = nullptr; }
        if (backing_) { gpu(cudaFree(backing_), "free physical root"); backing_ = nullptr; }
    }
    ~Probe() { close(); }
    unsigned checks() const { return checks_; }
private:
    static void alloc(uint8_t*& ptr, size_t n) {
        void* p = nullptr;
        const auto e = cudaMalloc(&p, n);
        if (e == cudaErrorMemoryAllocation) throw std::runtime_error("ordinary CUDA allocation refusal");
        gpu(e, "allocate root"); ptr = static_cast<uint8_t*>(p);
    }
    void capture(Slot& slot, bool writer) {
        cudaGraph_t graph = nullptr;
        gpu(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal), "begin graph capture");
        for (size_t l = 0; l < Layers; ++l) {
            const auto& a = layers_[l]; const size_t x = l * Values;
            if (writer) kv_append_q8_step(a.k, a.v, a.ks, a.vs, slot.map, slot.step, slot.k+x, slot.v+x, s_, stream_);
            else kv_gather_q8_step(a.k, a.v, a.ks, a.vs, slot.map, slot.id, slot.step, 1, s_, slot.out_k+x, slot.out_v+x, stream_);
        }
        gpu(cudaStreamEndCapture(stream_, &graph), "end graph capture");
        gpu(cudaGraphInstantiate(writer ? &slot.write : &slot.read, graph, 0), "instantiate stable graph");
        gpu(cudaGraphDestroy(graph), "destroy capture template");
        ++captures_;
    }
    void publish(Pool::Ticket t) {
        int32_t* dev = slots_[t.slot].map;
        std::fill(staging_.begin(), staging_.end(), -1);
        for (uint32_t p = 0; p < pool_.pending_pages(t); ++p) {
            uint32_t phys = 0;
            check(pool_.pending_page(t, p, phys) && phys < pool_.physical_page_count(), "pending page outside backing");
            staging_[p] = static_cast<int32_t>(phys);
        }
        check(pool_.acknowledge_reservation(t) && pool_.submitted(t), "map transaction invalid");
        // Deliberate device drain, a synchronous map write, and another fence:
        // old readers cannot race with remaps, and a failed transfer cannot publish.
        auto fence = [&](cudaError_t e, const char* at) {
            if (e == cudaSuccess) return;
            pool_.device_failure(t); unsafe(e, at);
        };
        fence(cudaDeviceSynchronize(), "pre-map device fence");
        fence(cudaMemcpy(dev, staging_.data(), MapPages * sizeof(int32_t), cudaMemcpyHostToDevice), "update stable device map");
        fence(cudaDeviceSynchronize(), "post-map device fence");
        fence(cudaMemcpy(roundtrip_.data(), dev, MapPages * sizeof(int32_t), cudaMemcpyDeviceToHost), "read back device page map");
        if (roundtrip_ != staging_) {
            pool_.device_failure(t);
            unsafe(cudaErrorUnknown, "map readback mismatch");
        }
        check(pool_.fence_success(t), "could not commit fenced device map");
    }
    void acquire(uint32_t i, uint32_t cells) {
        Pool::Ticket t;
        check(pool_.acquire(i, cells, t, handles_[i]), "acquire refused"); publish(t);
    }
    void grow(uint32_t i, uint32_t cells) {
        Pool::Ticket t;
        check(pool_.grow(handles_[i], cells, t), "grow refused"); publish(t);
    }
    void release(uint32_t i) {
        Pool::Ticket t;
        check(pool_.release(handles_[i], t), "release refused"); publish(t);
    }
    uint32_t physical(uint32_t i, uint32_t pos) {
        uint32_t p = 0;
        check(pos < pool_.cells(handles_[i]) && pool_.page(handles_[i], pos / Pool::block_cells, p) &&
              p < pool_.physical_page_count(), "probe read/write of unassigned cell");
        return p;
    }
    void select(uint32_t i, uint32_t pos) {
        (void)physical(i, pos);
        const int32_t id = static_cast<int32_t>(pos);
        int32_t step[kStepCount]{};
        step[kStepPos] = id; step[kStepWidth] = 1;
        gpu(cudaMemcpy(slots_[i].step, step, sizeof(step), cudaMemcpyHostToDevice), "write stable graph step");
        gpu(cudaMemcpy(slots_[i].id, &id, sizeof(id), cudaMemcpyHostToDevice), "write stable graph selection");
    }
    static float value(size_t index, unsigned tag, bool v) {
        // Multiples of 127 using exactly representable FP16 scales. The full
        // expected result is bitwise (signs, per-head/per-group and per-layer variation).
        static constexpr float magnitudes[4] = {127.0f, 63.5f, 31.75f, 15.875f};
        const size_t group = index / KV_Q8_GROUP;
        const float mag = magnitudes[(group + tag + (v ? 2 : 0)) % 4];
        return ((tag >> (group % 6)) ^ index ^ (v ? 1 : 0)) & 1 ? -mag : mag;
    }
    void write_check(uint32_t i, uint32_t pos, unsigned tag) {
        select(i, pos);
        auto& slot = slots_[i];
        for (size_t j = 0; j < kh_.size(); ++j) { kh_[j] = value(j,tag,false); vh_[j] = value(j,tag,true); }
        gpu(cudaMemcpy(slot.k, kh_.data(), kh_.size()*sizeof(float), cudaMemcpyHostToDevice), "write K input");
        gpu(cudaMemcpy(slot.v, vh_.data(), vh_.size()*sizeof(float), cudaMemcpyHostToDevice), "write V input");
        gpu(cudaDeviceSynchronize(), "publish inputs before nonblocking append stream");
        run_graph(slot.write, "append", i, pos);
        read_check(i, pos, tag);
        // Check actual code and scale addresses independently of gather. A matching
        // bug in append and gather cannot make the expected physical byte move pass.
        const auto p = physical(i,pos);
        for (size_t l = 0; l < Layers; ++l) for (size_t h = 0; h < static_cast<size_t>(Geo.n_head_kv); ++h) {
            const size_t row = (size_t(p) * Geo.n_head_kv + h) * Pool::block_cells + pos % Pool::block_cells;
            for (bool v : {false,true}) {
                int8_t code = 0; uint16_t scale = 0;
                const auto& a = layers_[l];
                gpu(cudaMemcpy(&code, (v ? a.v : a.k) + row*Geo.head_dim, sizeof(code), cudaMemcpyDeviceToHost), "read physical code");
                gpu(cudaMemcpy(&scale, (v ? a.vs : a.ks) + row*(Geo.head_dim/KV_Q8_GROUP), sizeof(scale), cudaMemcpyDeviceToHost), "read physical scale");
                const float expected = value(l*Values+h*Geo.head_dim,tag,v);
                check(code == (expected < 0 ? -127 : 127) && scale == f16_from_f32((expected < 0 ? -expected : expected)/127),
                      "append did not write the expected pool code/scale address");
            }
        }
    }
    void read_check(uint32_t i, uint32_t pos, unsigned tag) {
        select(i, pos);
        const auto& slot = slots_[i];
        gpu(cudaDeviceSynchronize(), "publish selection before nonblocking gather stream");
        run_graph(slot.read, "gather", i, pos);
        gpu(cudaMemcpy(kr_.data(), slot.out_k, kr_.size()*sizeof(uint16_t), cudaMemcpyDeviceToHost), "read K output");
        gpu(cudaMemcpy(vr_.data(), slot.out_v, vr_.size()*sizeof(uint16_t), cudaMemcpyDeviceToHost), "read V output");
        for (size_t j = 0; j < kr_.size(); ++j)
            check(kr_[j] == f16_from_f32(value(j,tag,false)) && vr_[j] == f16_from_f32(value(j,tag,true)),
                  "readback mismatch after append or slot handoff");
        ++checks_;
    }
    void run_graph(cudaGraphExec_t graph, const char* op, uint32_t slot, uint32_t pos) {
        char where[100];
        std::snprintf(where, sizeof(where), "launch %s graph slot=%u pos=%u", op, slot, pos);
        gpu(cudaGraphLaunch(graph, stream_), where);
        std::snprintf(where, sizeof(where), "fence %s graph slot=%u pos=%u", op, slot, pos);
        gpu(cudaStreamSynchronize(stream_), where);
    }
    QsaShapes s_ = strata::core::qsa_shapes(Geo);
    Pool pool_;
    uint8_t *backing_ = nullptr, *io_ = nullptr;
    cudaStream_t stream_ = nullptr;
    std::array<Slot, Pool::slot_count> slots_{};
    std::array<Q8Layer, Layers> layers_{};
    std::array<Pool::Handle, Pool::slot_count> handles_{};
    std::vector<int32_t> staging_ = std::vector<int32_t>(MapPages), roundtrip_ = std::vector<int32_t>(MapPages);
    std::array<float, Layers * Values> kh_{}, vh_{};
    std::array<uint16_t, Layers * Values> kr_{}, vr_{};
    unsigned checks_ = 0, captures_ = 0;
};
} // namespace

int main() {
    // Keep the last completed stage before any fail-stop diagnostic in the log.
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        Probe p;
        p.open(); p.exercise(); p.close();
        std::printf("DYNAMIC_KV_SMOKE_OK checks=%u physical_cells=1048576 graph_recaptures=0 clean=1 scope=kv_primitive_only\n", p.checks());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "shared KV smoke refused: %s\n", e.what());
        return 1;
    }
}
