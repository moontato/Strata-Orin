// Host-only checks of owned and legacy RoPE registry lifetime rules.
#include "strata/kernels/rope_registry.hpp"
#include <cstdio>

struct TestTable { const float* cos = nullptr; };
struct TestScaling { int id = 0; };

int main() {
    strata::kernels::RopeRegistry<TestTable, TestScaling, 2> registry;
    const auto same = [](TestScaling a, TestScaling b) { return a.id == b.id; };
    float a = 0, b = 0;
    const auto older = registry.set(0, {&a}, {1}, false);
    const auto newer = registry.set(0, {&a}, {1}, false);
    registry.release(older);
    registry.release_legacy(&a);
    if (!older || !newer || registry.get(0, {1}, same).cos != &a) return 1;
    registry.release(newer);
    registry.release(newer);
    if (registry.get(0, {1}, same).cos) return 2;
    registry.set(1, {&b}, {2}, true);
    if (registry.get(1, {1}, same).cos) return 3;
    registry.release_legacy(&b);
    if (registry.get(1, {2}, same).cos || registry.set(2, {&a}, {1}, false)) return 4;
    std::puts("orin_rope_registry_test: passed");
}
