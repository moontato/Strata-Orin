#include "strata/platform/linux_cpu_identity.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>
#include <unistd.h>
#include <cstdio>

// Keep checks active in release builds as well.
#undef assert
#define assert(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

namespace fs = std::filesystem;
namespace id = strata::platform::linux_cpu_identity;
namespace cpu = strata::kernels::cpu;
namespace aux = strata::aux_cpus;

int main() {
    std::vector<int> parsed;
    assert(id::parse_list("0-3,8\n", parsed) && parsed.size() == 5);
    for (const char* bad : {"", "0,,1", "1-0", "0,0", "1x", "-1", "0 1"}) assert(!id::parse_list(bad, parsed));
    const fs::path root = fs::temp_directory_path() / ("strata-cpu-id-" + std::to_string((long)getpid()));
    fs::create_directories(root);
    auto file = [&](int c, const char* name, const std::string& value) {
        auto dir = root / ("cpu" + std::to_string(c)) / "topology";
        fs::create_directories(dir); std::ofstream(dir / name) << value << '\n';
    };
    for (int i = 0; i < 12; ++i) {
        file(i, "physical_package_id", "0"); file(i, "core_id", std::to_string(i % 4));
        file(i, "cluster_id", std::to_string(i / 4)); file(i, "thread_siblings_list", std::to_string(i));
    }
    std::vector<int> all(12); std::iota(all.begin(), all.end(), 0);
    auto layout = id::read(root.string(), all);
    assert(layout.known && layout.legacy_cap == 3 && layout.cpus.size() == 12);
    for (int i = 0; i < 12; ++i) for (int j = 0; j < i; ++j) assert(layout.cpus[i].identity != layout.cpus[j].identity);
    assert(id::sibling(layout, 0) == -1);
    std::vector<cpu::LogicalCpuInfo> descriptions;
    for (const auto& c : layout.cpus) descriptions.push_back({c.cpu, c.identity});
    assert(cpu::check_pool_cores({4,8}, descriptions, 0).warnings.empty());
    cpu::PoolPlanInput plan; plan.logical = 12; plan.cores_per_package = {12}; plan.legacy_worker_cap = layout.legacy_cap;
    assert(cpu::plan_pool_workers(plan).workers == 3 && cpu::plan_pool_workers(plan).cores == 12);
    plan.cpu_quota = 2.0; assert(cpu::plan_pool_workers(plan).workers == 1); plan.cpu_quota = 0;
    std::vector<aux::LogicalCpu> ap;
    for (const auto& c : layout.cpus) ap.push_back({c.cpu, 0, c.identity});
    assert(aux::derive(ap, 0, {1,2,3}) == (std::vector<int>{4,5,6,7,8,9,10,11}));
    assert(aux::derive(ap, 0, {1,2,3,4,5,6,7,8,9,10,11}).empty());
    cpu::CpuTopology t; t.host_core = 0; t.host_sibling = -1; t.worker_cores = {1,2,3,4,5,6,7,8,9,10,11};
    auto first = t; cpu::apply_host_core(first, true, cpu::HostCore::First); assert(first.host_core == 0);
    auto last = t; cpu::apply_host_core(last, true, cpu::HostCore::Last); assert(last.host_core == 11 && last.worker_cores.front() == 0);
    auto sibling = t; cpu::apply_host_core(sibling, true, cpu::HostCore::Sibling); assert(sibling.host_core == 0);
    file(0, "thread_siblings_list", "0,4"); file(4, "thread_siblings_list", "0,4");
    layout = id::read(root.string(), {0,4,1}); assert(layout.known && layout.legacy_cap == 0 && layout.cpus[0].identity == layout.cpus[1].identity);
    assert(id::sibling(layout, 0) == 4);
    descriptions.clear(); for (const auto& c : layout.cpus) descriptions.push_back({c.cpu, c.identity});
    assert(!cpu::check_pool_cores({4}, descriptions, 0).warnings.empty());
    layout = id::read(root.string(), {4,1}); assert(layout.known && layout.cpus[0].identity != layout.cpus[1].identity);
    assert(id::sibling(layout, 4) == -1);
    cpu::CpuTopology smt; smt.host_core = 0; smt.host_sibling = 4; smt.worker_cores = {1};
    cpu::apply_host_core(smt, true, cpu::HostCore::Sibling); assert(smt.host_core == 4);
    // Inconsistent and malformed lists use the complete hierarchy, not a guessed package/core pair.
    file(4, "thread_siblings_list", "4");
    layout = id::read(root.string(), {0,4,1}); assert(layout.known && layout.cpus[0].identity != layout.cpus[1].identity);
    file(4, "thread_siblings_list", "4,x");
    layout = id::read(root.string(), {0,4,1}); assert(layout.known && layout.cpus[0].identity != layout.cpus[1].identity);
    file(4, "thread_siblings_list", "4"); file(4, "cluster_id", "0");
    layout = id::read(root.string(), {0,4,1}); assert(!layout.known);
    file(4, "cluster_id", "1");
    fs::remove(root / "cpu4/topology/thread_siblings_list");
    layout = id::read(root.string(), {0,4,1}); assert(layout.known);
    fs::remove(root / "cpu4/topology/cluster_id");
    layout = id::read(root.string(), {0,4,1}); assert(!layout.known && layout.legacy_cap == 1);
    for (const auto& c : layout.cpus) assert(c.identity == -1);
    fs::remove_all(root);
}
