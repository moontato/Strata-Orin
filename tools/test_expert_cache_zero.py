#!/usr/bin/env python3
"""Host checks for the explicit zero-slot configuration, not GPU execution."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "engine/src/program/generate.cpp"


class ExpertCacheZero(unittest.TestCase):
    def test_configuration_rules_compile(self):
        code = r'''
#include "strata/core/expert_cache_config.hpp"
using namespace strata::core;
static_assert(expert_cache_requested_slots(0, false) == 0);
static_assert(expert_cache_requested_slots(-1, false) == -1);
static_assert(expert_cache_requested_slots(42, false) == 42);
static_assert(expert_cache_requested_slots(-1, true) == 0);
static_assert(expert_cache_requested_slots(42, true) == 0);
static_assert(expert_cache_profile_slots(0, false) == -1);
static_assert(expert_cache_profile_slots(-1, false) == -1);
static_assert(expert_cache_profile_slots(42, false) == 42);
static_assert(expert_cache_profile_slots(0, true) == 0);
static_assert(expert_cache_profile_slots(-1, true) == 0);
static_assert(expert_cache_profile_slots(42, true) == 0);
int main() {}
'''
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "test.cpp"
            src.write_text(code)
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-Wall", "-Wextra", "-Werror",
                            "-I", str(ROOT / "engine/include"), str(src), "-o", str(Path(d) / "test")], check=True)
            subprocess.run([str(Path(d) / "test")], check=True)

    def test_engine_wiring(self):
        s = SOURCE.read_text()
        self.assertIn('else if (a == "--expert-cache-zero") o.expert_cache_zero = true;', s)
        self.assertIn('expert_cache_requested_slots(o.expert_cache, true)', s)
        self.assertIn('expert_cache_profile_slots(o.expert_cache, o.expert_cache_zero)', s)
        self.assertLess(s.index('read_expert_profile(o.expert_profile'), s.index('expert_cache_profile_slots(o.expert_cache'))
        self.assertLess(s.index('expert_cache_profile_slots(o.expert_cache'), s.index('const bool auto_cache = o.expert_cache < 0;'))
        self.assertIn('o.expert_cache != 0 || xcache.slots() != 0 || xcache.bytes() != 0', s)
        self.assertIn('0 dedicated expert-cache slots, 0 bytes', s)
        self.assertIn('!o.layer_split.empty() || o.peer_device >= 0 || o.remote_expert_opt', s)


if __name__ == "__main__":
    unittest.main()
