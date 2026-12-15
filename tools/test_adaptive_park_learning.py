#!/usr/bin/env python3
"""Compile the real park publication block with a snapshot-replacing stand-in."""
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
text = (ROOT / 'engine/src/program/generate.cpp').read_text()
a = text.index('                const bool saved = strata::core::conversation_snapshot_save(image, view, src.session')
b = text.index('                pool_topup();', a)
block = text[a:b]
head = r'''
#include "strata/core/checkpoint_policy.hpp"
#include <cassert>
#include <string>
#include <utility>
#include <vector>
using strata::core::checkpoint_policy::Learned;
using strata::core::checkpoint_policy::LearnedPlain;
struct ConvCheckpoint {};
namespace strata::core {
struct SavedConversation {checkpoint_policy::LearnedPlain policy_learned;};
static bool fail=false;
template<class... A> bool conversation_snapshot_save(SavedConversation& image,A&&...) {
  if(fail) return false;
  image = SavedConversation{}; // production capture publishes a fresh object
  return true;
}
}
struct Source {LearnedPlain policy_learned; int session=0;};
struct Pool {void give(ConvCheckpoint&&) {}};
bool park(Source& src, strata::core::SavedConversation& image) {
 int view=0,g=0,draft0=0,reuse=0; size_t reused_bytes=0; std::string err;
 std::vector<ConvCheckpoint> storage, moved; Pool ckpt_pool;
'''
tail = r'''
 return true;
}
int main() {
 Learned initial; initial.observe(8192,2048); Source src{initial.to_plain()};
 strata::core::SavedConversation image;
 assert(park(src,image)); auto restored=Learned::from_plain(image.policy_learned);
 assert(restored.targets.size()==1 && restored.targets[0]==8192);
 restored.keep_through(16384); assert(restored.targets.size()==1);
 strata::core::SavedConversation failed; strata::core::fail=true;
 assert(!park(src,failed)); assert(Learned::from_plain(failed.policy_learned).targets.empty());
}
'''
with tempfile.TemporaryDirectory() as td:
    cpp=Path(td)/'test.cpp'; exe=Path(td)/'test'; cpp.write_text(head+block+tail)
    subprocess.run([os.environ.get('CXX','c++'),'-std=c++17','-Wall','-Wextra','-Werror',
                    '-I',str(ROOT/'engine/include'),str(cpp),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
print('park publication preserves learned targets after snapshot replacement (host stand-in)')
