// Linux physical-core identity shared by pool, explicit placement and aux planning.
#pragma once
#include <algorithm>
#include <cctype>
#include <climits>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace strata::platform::linux_cpu_identity {
struct Cpu { int cpu; long package; long core; long identity; };
struct Layout { std::vector<Cpu> cpus; bool known = false; int legacy_cap = 0; };

inline bool parse_list(const std::string& raw, std::vector<int>& out) {
    out.clear();
    size_t a = 0, z = raw.size();
    while (a < z && std::isspace((unsigned char)raw[a])) ++a;
    while (z > a && std::isspace((unsigned char)raw[z-1])) --z;
    if (a == z) return false;
    auto number = [&](int& n) {
        if (a == z || !std::isdigit((unsigned char)raw[a])) return false;
        long v = 0;
        while (a < z && std::isdigit((unsigned char)raw[a])) {
            v = v * 10 + raw[a++] - '0';
            if (v > 1048575) return false;
        }
        n = (int)v; return true;
    };
    while (a < z) {
        int lo, hi;
        if (!number(lo)) { out.clear(); return false; }
        hi = lo;
        if (a < z && raw[a] == '-') { ++a; if (!number(hi) || hi < lo) { out.clear(); return false; } }
        if (hi - lo > 65535 || out.size() + (size_t)(hi - lo + 1) > 65536) { out.clear(); return false; }
        for (int i = lo; i <= hi; ++i) out.push_back(i);
        if (a == z) break;
        if (raw[a++] != ',' || a == z) { out.clear(); return false; }
    }
    std::sort(out.begin(), out.end());
    if (std::adjacent_find(out.begin(), out.end()) != out.end()) { out.clear(); return false; }
    return true;
}
inline bool read_file(const std::string& path, std::string& value) {
    std::ifstream f(path); if (!f) return false;
    std::ostringstream s; s << f.rdbuf(); if (f.bad()) return false;
    value = s.str(); return true;
}
inline long read_id(const std::string& root, int cpu, const char* name) {
    std::string s;
    if (!read_file(root + "/cpu" + std::to_string(cpu) + "/topology/" + name, s)) return -1;
    std::istringstream in(s); long v; char extra;
    if (!(in >> v) || v < 0 || (in >> extra)) return -1;
    return v;
}
// root is /sys/devices/system/cpu or a synthetic sysfs fixture. Any bad
// sibling description switches the entire snapshot to the hierarchical fallback.
inline Layout read(const std::string& root, const std::vector<int>& allowed) {
    Layout out;
    if (allowed.empty()) return out;
    std::map<int, std::vector<int>> lists;
    bool siblings_ok = true, all_single = true;
    for (int cpu : allowed) {
        std::string s; std::vector<int> v;
        const auto path = root + "/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list";
        if (!read_file(path, s) || !parse_list(s, v) || !std::binary_search(v.begin(), v.end(), cpu)) {
            siblings_ok = false; continue;
        }
        all_single = all_single && v.size() == 1;
        lists[cpu] = v;
        for (int peer : v) {
            std::string p; std::vector<int> pv;
            const auto peerpath = root + "/cpu" + std::to_string(peer) + "/topology/thread_siblings_list";
            if (read_file(peerpath, p) && (!parse_list(p, pv) || pv != v)) siblings_ok = false;
        }
    }
    std::map<std::tuple<long,long,long,long>, long> fallback;
    std::map<std::vector<int>, long> sibling_ids;
    bool hierarchy_ok = true, legacy_known = true, cluster_known = true, any_die = false, any_missing_die = false;
    std::set<std::pair<long,long>> legacy;
    std::set<long> packages;
    for (int cpu : allowed) {
        const long pkg = read_id(root, cpu, "physical_package_id");
        const long core = read_id(root, cpu, "core_id");
        const long die = read_id(root, cpu, "die_id");
        const long cluster = read_id(root, cpu, "cluster_id");
        if (pkg < 0 || core < 0 || cluster < 0) hierarchy_ok = false;
        if (pkg < 0 || core < 0) legacy_known = false;
        if (cluster < 0) cluster_known = false;
        if (pkg >= 0) packages.insert(pkg);
        if (die < 0) any_missing_die = true; else any_die = true;
        if (pkg >= 0 && core >= 0) legacy.emplace(pkg, core);
        long id = -1;
        if (siblings_ok) {
            auto [it, inserted] = sibling_ids.emplace(lists.at(cpu), (long)sibling_ids.size());
            id = it->second;
        } else if (pkg >= 0 && core >= 0 && cluster >= 0) {
            auto [it, inserted] = fallback.emplace(std::make_tuple(pkg, die, cluster, core), (long)fallback.size());
            id = it->second;
        }
        out.cpus.push_back({cpu, pkg, core, id});
    }
    out.known = siblings_ok || (hierarchy_ok && !(any_die && any_missing_die));
    if (!siblings_ok && out.known) {
        for (size_t i = 0; i < out.cpus.size(); ++i) for (size_t j = 0; j < i; ++j) {
            const auto a = lists.find(out.cpus[i].cpu), b = lists.find(out.cpus[j].cpu);
            if (a != lists.end() && b != lists.end() &&
                ((a->second == b->second) != (out.cpus[i].identity == out.cpus[j].identity))) out.known = false;
        }
    }
    if (!out.known) for (auto& c : out.cpus) c.identity = -1;
    // Preserve the old single-package default when corrected identity increases
    // the count, or when identity is unknown. This is a policy cap, not identity.
    // Explicit worker counts and CPU lists bypass this temporary policy guard.
    if (legacy_known && packages.size() == 1 && legacy.size() > 0 && legacy.size() < allowed.size() &&
        ((!out.known) || (siblings_ok && all_single && cluster_known) ||
         (!siblings_ok && out.known && fallback.size() > legacy.size())))
        out.legacy_cap = std::max(1, (int)legacy.size() - 1);
    return out;
}
inline int sibling(const Layout& layout, int cpu) {
    for (const auto& c : layout.cpus) if (c.cpu == cpu && c.identity >= 0)
        for (const auto& peer : layout.cpus)
            if (peer.cpu != cpu && peer.identity == c.identity) return peer.cpu;
    return -1;
}
} // namespace strata::platform::linux_cpu_identity
