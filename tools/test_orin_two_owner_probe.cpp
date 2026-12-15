#include "strata/program/orin_two_owner_probe.hpp"
#include <cassert>
#include <iostream>
using namespace strata::program::orin_two_owner;
struct Fake {
    std::vector<int64_t> tokens;
    uint32_t state = 0;
    int resets = 0, calls = 0;
    bool fail = false;
    bool reset() { ++resets; tokens.clear(); state = 0; return true; }
    void append(int64_t t) { state = (state * 33u + (uint32_t)t + 1u) % 100003u; tokens.push_back(t); }
    bool prefix(const int64_t* t, int64_t n, int64_t pos) {
        ++calls; assert(pos == (int64_t)tokens.size());
        if (fail) return false;
        for (int64_t i=0; i<n; ++i) append(t[i]);
        return true;
    }
    bool step(int32_t t, int64_t pos, int32_t& next) {
        ++calls; assert(pos == (int64_t)tokens.size());
        if (fail) return false;
        append(t); next = (int32_t)(state % 1000); return true;
    }
};
int main() {
    for (auto name : {"STRATA_DBG_ROUTE_OVERRIDE", "STRATA_DBG_FEAT", "STRATA_NAN_INJECT", "STRATA_TEST_HANDOFF_DROP"})
        for (auto value : {"", "0", "1"})
            assert(!environment_entry_allowed(std::string(name) + "=" + value));
    assert(environment_entry_allowed("STRATA_MEM_ADMIT=strict"));
    assert(environment_entry_allowed("STRATA_PREFILL_CPU_SHARE=0"));
    assert(environment_entry_allowed("STRATA_MEM_RESERVE_GIB=8"));
    assert(!environment_entry_allowed("STRATA_MEM_ADMIT=0"));
    assert(!environment_entry_allowed("CUDA_LAUNCH_BLOCKING=0"));
    assert(environment_entry_allowed("CUDA_VISIBLE_DEVICES=0"));
    constexpr uint64_t floor = 8ull << 30;
    constexpr uint64_t init_bytes = 32ull << 20;
    constexpr uint64_t two_verifiers = 2 * (init_bytes + kBackendAllowance);
    assert(!has_room(floor + 1, floor + two_verifiers, floor, two_verifiers));
    assert(!has_room(floor + two_verifiers, floor + two_verifiers - 1, floor, two_verifiers));
    assert(has_room(floor + two_verifiers, floor + two_verifiers, floor, two_verifiers));
    assert(!has_room(floor - 1, floor, floor, 0));
    assert(within_spend(floor + two_verifiers, floor, two_verifiers));
    assert(!within_spend(floor + two_verifiers + 1, floor, two_verifiers));
    assert(within_spend(floor, floor + 1, 0));
    // Overflow is rejected by the wire parser, before execute() can touch state.
    Request r;
    assert(!parse("OWN 0 1 1,2,3,4", 4, 1000, r));
    assert(parse("OWN 0 1 1,2,3", 4, 1000, r));
    constexpr int64_t cap=262144, vocab=1000;
    History h[2]; Fake f[2]; Result result;
    std::vector<int64_t> emitted;
    auto run = [&](int b, const Request& req) {
        return execute(h[b],req,cap,vocab,[&]{return f[b].reset();},
            [&](const int64_t* p,int64_t n,int64_t pos){return f[b].prefix(p,n,pos);},
            [&](int32_t t,int64_t pos,int32_t& next){return f[b].step(t,pos,next);},
            [&](int32_t t){emitted.push_back(t); assert(h[b].committed.back()==t && f[b].tokens.back()==t);},result);
    };
    assert(parse("OWN 0 2 1,2,3",cap,vocab,r));
    assert(run(0,r) && result.reused==0 && result.generated==2 && h[0].committed.size()==5);
    const auto a=h[0].committed; const auto a_next=h[0].next;
    assert(parse("OWN 1 1 5,6,7",cap,vocab,r));
    assert(run(1,r) && h[0].committed==a && h[0].next==a_next);
    r={0,1,a}; assert(run(0,r) && result.reused==5 && result.generated==1);
    assert(h[0].committed.back()==a_next && f[0].resets==1);
    const auto b=h[1].committed; const auto b_next=h[1].next;
    r={0,0,{9,8}}; assert(run(0,r) && f[0].resets==2 && result.reused==0);
    assert(h[1].committed==b && h[1].next==b_next);
    for (auto s : {"OWN 2 0 1", "OWN -1 0 1", "OWN 0 1", "OWN 0 0 1,", "OWN 0 0 1000", "OWN 0 262144 1", "OWN 0 0 1,,2", "OWN 0 -1 1", "OWN 0 0 1 x", "OWN 0 0 +1"})
        assert(!parse(s,cap,vocab,r));
    // Fill both owners to 262144, interleave and reject overflow without backend calls.
    for (int i=0;i<2;++i) {
        r={i,i,{}}; r.prompt.resize(cap - i); // owner 1 commits its last cell through generation
        for (int64_t j=0;j<cap-i;++j) r.prompt[j]=(j*17+i)%vocab;
        assert(run(i,r) && h[i].committed==f[i].tokens && result.prompt==cap-i && result.generated==i);
        assert(h[i].committed.size()==cap);
    }
    for (int i=0;i<2;++i) {
        r={i,0,h[i].committed}; const int calls=f[i].calls;
        assert(run(i,r) && result.reused==cap && calls==f[i].calls);
        r.new_tokens=1; assert(!run(i,r) && calls==f[i].calls && !h[i].poisoned);
        r.new_tokens=0; r.prompt.push_back(1); assert(!run(i,r) && calls==f[i].calls);
    }
    // Failure is fail-closed: no emitted token, no future execution on the poisoned owner.
    f[0].fail=true; r={0,1,{3}}; const auto n=emitted.size();
    assert(!run(0,r) && h[0].poisoned && emitted.size()==n);
    const int calls=f[0].calls; assert(!run(0,r) && calls==f[0].calls);
    assert(h[1].committed.size()==cap && h[1].committed==f[1].tokens);
    std::cout << "two-owner probe host tests passed (environment, admission, parser, interleaving, exact continuation, reset, capacity, failure)\n";
}
