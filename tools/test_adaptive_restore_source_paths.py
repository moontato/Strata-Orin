#!/usr/bin/env python3
"""Compile the actual generate.cpp slot/borrow blocks with host stand-ins, not a GPU integration test."""
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent.parent
source = (ROOT / "engine/src/program/generate.cpp").read_text()

def part(start, end):
    i = source.index(start)
    return source[i:source.index(end, i)]

depth_fn = part('auto adaptive_depth =', '            std::optional<strata::core::SavedConversation> incoming;')
capture = part('            int64_t deepest_before_resume = 0;', '            bool borrow = !from_ssd')
slot = part('            if (slot_source >= 0) {\n                lent_slot = -1;',
            '            // the elastic K/V: a parked conversation')
borrow = part('            if (borrow) {\n                const auto t0 = Clock::now();',
              '            if (incoming) {\n                const auto t0 = swapped_parked')
learn = part('            if (ckpt_adaptive && (!adaptive_owner_continuation || pin_sibling || (req_pin > 0 && resume == req_pin)))',
             '            pp_total = n;')

preamble = r'''
#include "strata/core/checkpoint_policy.hpp"
#include <algorithm>
#include <chrono>
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
using Clock=std::chrono::steady_clock;
struct ConvCheckpoint {
  std::vector<int> ids, imgs;
  uint64_t used=0;
  struct PromptPlan { int64_t to=0; } plan;
};
struct Slot {
  std::vector<ConvCheckpoint> checks;
  std::vector<int> ids;
  strata::core::checkpoint_policy::LearnedPlain policy_learned;
  bool partial=false, partial_from0=false;
  ConvCheckpoint::PromptPlan partial_plan;
};
struct Saved { std::vector<ConvCheckpoint> checkpoints; bool cvec=true; };
struct Cache {
  Saved donor; bool present=true;
  const Saved* find(uint64_t) {return present ? &donor : nullptr;}
  void count_borrow() {}
  size_t size() {return 1;} size_t bytes() {return 0;} size_t borrowed() {return 1;}
};
namespace strata::core {
using SavedConversation = ::Saved;
enum class ConversationRestore { restored, failed };
template<class... T> ConversationRestore conversation_snapshot_restore_prefix(T&&...) {return ConversationRestore::restored;}
}
static ConvCheckpoint ck(int n) { ConvCheckpoint c; c.ids.resize(n,7); return c; }
struct Opt {int prompt_cache_every=4096, prompt_cache=6, prompt_cache_root=2048;};
int main(int argc, char** argv) {
  std::string mode=argc>1 ? argv[1] : "slot";
  bool ckpt_adaptive=mode!="fixed", from_ssd=false, from_live=false, borrow=false;
  int64_t resume=4096, n=20000, slot_tokens=8192, moved_in=-1, resume_plan_at=-1, resume_plan_end=-1;
  int lent_slot=-1, slot_source=0, admit_slot=-1; bool resumed_from0=false;
  std::vector<Slot> bs(1); bs[0].ids.resize(20000,7); bs[0].checks={ck(8192),ck(16000)};
  strata::core::checkpoint_policy::Learned donor_learn; donor_learn.observe(12000,2048);
  bs[0].policy_learned=donor_learn.to_plain();
  std::vector<ConvCheckpoint> checks{ck(4096)}; std::vector<int> live,live_imgs;
  ConvCheckpoint* slot_ck=&bs[0].checks[0]; ConvCheckpoint::PromptPlan resume_plan;
  Cache conversations; conversations.donor.checkpoints={ck(8192),ck(16000)};
  struct { uint64_t serial=1; int64_t tokens=8192; } parked;
  std::optional<Saved> incoming; int ss=0,g=0; bool use_mtp=false,cvec_cached=true;
  struct Mtp { int& kv_state() {static int x;return x;} } mtp;
  std::string err; uint64_t check_clock=0;
  auto starts_with=[](const auto&,const auto&) {return true;};
  auto copy_from_slot=[&](int,const ConvCheckpoint*,std::string&) {return mode!="slot-failure";};
  auto slot_ckpt_move_env=[&] {return mode=="slot-move";};
  struct Pool {bool on(){return false;} void give(ConvCheckpoint&&) {}} ckpt_pool;
  strata::core::checkpoint_policy::Learned ckpt_learn;
  Opt o;
  bool pin_sibling=false; int64_t req_pin=0;
  if (mode=="slot-continuation" || mode=="pinned-sibling") {
    slot_ck=nullptr; slot_tokens=20000; n=26000;
    if (mode=="pinned-sibling") req_pin=slot_tokens;
  }
  if (mode=="slot-deepest") {slot_ck=&bs[0].checks[1]; slot_tokens=16000; n=24000;}
  if (mode=="slot-move") admit_slot=0;
  if (mode=="borrow" || mode=="donor-gone") {
    slot_source=-1; slot_tokens=0; borrow=true;
  }
'''
post_capture = r'''
  if (mode=="donor-gone") conversations.present=false;
  if (!borrow) {
'''
between = r'''
  } else {
'''
check = r'''
  }
  if (mode=="fixed") {
    assert(deepest_before_resume==0 && resume==8192);
    assert(ckpt_learn.targets.size()==1 && ckpt_learn.targets[0]==12000);
    return 0;
  }
  if (mode=="slot-failure" || mode=="donor-gone") {
    assert(deepest_before_resume==0);
    if (mode=="slot-failure") assert(resume==0);
    return 0;
  }
  assert(deepest_before_resume==16000);
  if (mode=="slot-continuation" || mode=="pinned-sibling") {
    assert(resume==20000 && adaptive_owner_continuation);
  } else if (mode=="slot-deepest") {
    assert(resume==16000 && adaptive_owner_continuation);
  } else {
    assert(resume==8192);
    assert(checks.size()==1 && checks[0].ids.size()==8192);
  }
'''
finish = r'''
  if (mode=="slot-continuation" || mode=="slot-deepest") {
    assert(ckpt_learn.targets.size()==1 && ckpt_learn.targets[0]==12000);
  } else if (mode=="pinned-sibling") {
    assert(ckpt_learn.targets.empty());
  } else {
    assert(ckpt_learn.targets.size()==1 && ckpt_learn.targets[0]==8192);
    assert(ckpt_learn.targets[0]!=12000);
  }
  return 0;
}
'''
with tempfile.TemporaryDirectory() as td:
    cpp=Path(td)/"restore.cpp"
    exe=Path(td)/"restore"
    cpp.write_text(preamble+depth_fn+capture+post_capture+slot+between+borrow+check+learn+finish)
    subprocess.run([os.environ.get("CXX","g++"), "-std=c++17", "-I"+str(ROOT/"engine/include"),
                    str(cpp), "-o", str(exe)], check=True)
    for mode in ("slot", "slot-move", "slot-continuation", "slot-deepest", "pinned-sibling",
                 "slot-failure", "borrow", "donor-gone", "fixed"):
        subprocess.run([str(exe), mode], check=True)
print("source-block slot and borrowed-prefix restore tests passed (host stand-ins; no device execution)")
