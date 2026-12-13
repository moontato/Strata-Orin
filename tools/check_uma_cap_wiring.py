#!/usr/bin/env python3
"""What the shared-RAM cap of an integrated CUDA device may and may not do (no GPU, no build).

src/program/generate.cpp sizes the auto expert cache from device_free_bytes().  On a board whose graphics
memory IS the system RAM that figure is an aperture: it does not subtract what other processes hold or what
this process has already pinned, and device_free_bytes() only ever RAISES it.  STRATA_UMA_CAP_FREE=1 caps it
with the RAM the OS says is available (uma_cap_free_bytes, include/strata/core/uma_cache.hpp).

This guard checks the wiring around that decision, on the source, because the file it lives in is a CUDA
translation unit and this check runs where there is no CUDA toolkit:

  * the cap is behind the opt-in variable and the default path is untouched;
  * it is compiled only for Linux non-HIP builds, so the HIP APU block that already counts that RAM once is
    not changed and Windows/macOS builds do not see it;
  * the free figure is lowered only where the cap is the binding number;
  * the reading goes through the runtime's integrated attribute and the cgroup-aware host-memory read, and a
    failed query is taken off the thread's last-error state as the neighbouring code does;
  * device_free_bytes() itself - the raise, every other caller - is unchanged.
"""
import re
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent / "engine"      # tools/ -> the repo root -> engine/
fails = []


def check(cond, what):
    if not cond:
        fails.append(what)


def read(rel):
    p = ENGINE / rel
    if not p.is_file():
        print(f"SKIPPED: {rel} is not in this tree")
        sys.exit(77)
    return p.read_text(encoding="utf-8")


def block_after(text, anchor):
    """The text from `anchor` to the closing brace of the block that starts after it.  "" when the anchor is not there."""
    i = text.find(anchor)
    if i < 0:
        return "", -1, -1
    j = text.find("{", i)
    if j < 0:
        return "", i, i
    depth, k = 0, j
    while k < len(text):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j:k + 1], j, k
        k += 1
    return "", j, len(text)


gen = read("src/program/generate.cpp")
ec = read("src/core/expert_cache.cpp")
hdr = read("include/strata/core/uma_cache.hpp")

# ---- 1. the cap sits in the AUTO cache sizing, after the HIP block, before the prompt-path reservation ----
hip_at = gen.find("#if defined(STRATA_USE_HIP) && !defined(_WIN32)")
cap_at = gen.find("{   // STRATA_UMA_CAP_FREE=1 (opt-in):")   # the block's own marker, not the first mention of the name
p5_at = gen.find("// Plan v0.3 P5: the batched prompt path's chunk buffers")
check(hip_at > 0, "the HIP integrated-GPU block of the auto cache sizing is gone")
check(cap_at > 0, "STRATA_UMA_CAP_FREE is not in generate.cpp")
check(hip_at < cap_at < p5_at, "the cap is not between the HIP block and the prompt path's reservation")
check(gen.count("getenv(\"STRATA_UMA_CAP_FREE\")") == 1,
      "STRATA_UMA_CAP_FREE is read more than once (one gate is enough, and two would be two defaults)")

# ---- 2. compiled only where the runtime is CUDA on Linux ----
pre = gen[max(0, cap_at - 1600):cap_at]
guard = [m.start() for m in re.finditer(r"#if[^\n]*\n", pre)]
check(any("#if defined(__linux__) && !defined(STRATA_USE_HIP)" in pre[m:m + 60] for m in guard),
      "the cap is not guarded by '#if defined(__linux__) && !defined(STRATA_USE_HIP)'")
# the HIP block itself is verbatim as it was: the cap is a second block, not an edit of that one
check("An integrated GPU's \"free VRAM\" is system RAM" in gen, "the HIP block's own wording changed")
check("free_b = (size_t) room;" in gen, "the HIP block no longer caps with its own figure")

# ---- 3. opt-in: with the variable unset the whole block does nothing ----
gate_at = gen.find("const char* cap_on = std::getenv(\"STRATA_UMA_CAP_FREE\");")
check(gate_at > 0, "the cap does not read STRATA_UMA_CAP_FREE into a local")
gate_block = ""
if gate_at > 0:
    gate_block, _, _ = block_after(gen[gate_at:], "if (cap_on != nullptr && cap_on[0] == '1')")
check(gate_block != "", "the cap is not inside 'if (cap_on != nullptr && cap_on[0] == '1')'")
check("if (cap_on != nullptr && cap_on[0] == '1') {" in gen[gate_at:gate_at + 200],
      "the gate does not require the value 1")
check("free_b = (size_t) capped;" in gate_block, "the cap's figure is not what the cache is sized from")
check(gen.count("free_b = (size_t) capped;") == 1,
      "'free_b = (size_t) capped;' appears more than once in generate.cpp")

# ---- 4. the lowering happens only where the cap is the smaller number ----
bind_at = gate_block.find("uma_cap_binds")
low_at = gate_block.find("free_b = (size_t) capped;")
check(0 <= bind_at < low_at, "the free figure is lowered without asking whether the cap binds")
check("uma_cap_free_bytes" in gate_block, "the cap does not come from uma_cap_free_bytes")
check("if (reserve > 0 && strata::core::uma_cap_binds(" in gate_block,
      "the cap ignores STRATA_UMA_RESERVE_GIB=0: no reserve is the old sizing, here and in the HIP block")
check("uma_desktop_reserve_bytes" in gate_block, "the cap does not use the same reserve as the HIP block")

# ---- 5. the queries: the runtime's integrated attribute, the cgroup-aware host read, the error taken off ----
check("cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, cd)" in gate_block,
      "the integrated test is not the runtime's cudaDevAttrIntegrated")
check("strata::core::detail::host_available_memory(ch)" in gate_block,
      "the host RAM is not read through the cgroup-aware host_available_memory")
check("cudaGetLastError();" in gate_block, "a failed query is not taken off the thread's last-error state")
check("std::exit" not in gate_block and "abort(" not in gate_block and "o.expert_cache =" not in gate_block,
      "the cap does more than size the auto cache (it must not exit, abort, or set --expert-cache)")
check("--expert-cache N sets the cache" in gate_block,
      "the message does not say that an explicit --expert-cache is kept as asked")

# ---- 6. device_free_bytes() is unchanged: the raise stays a raise, no cap smuggled into it ----
check("if (avail > head && avail - head > free_b) free_b = (size_t) (avail - head);" in ec,
      "device_free_bytes()'s raise changed - every other caller of it reads this figure")
check("uma_cap_free_bytes" not in ec, "the cap moved into device_free_bytes(): it would apply to all 21 call sites (4 files) at once")
check(ec.count("cudaDevAttrIntegrated") >= 1, "device_free_bytes() no longer detects the integrated device")

# ---- 7. the header's arithmetic: the cap is a min, the slot estimate saturates ----
check("return gpu_free < room ? gpu_free : room;" in hdr, "uma_cap_free_bytes is not min(gpu_free, available - reserve)")
check("uma_cache_room_bytes(host_available, reserve)" in hdr, "the cap does not reuse the reserve rule of the HIP path")
check("if (bytes_per_token > kMax / max_context) { b.wrapped = true; return b; }" in hdr,
      "uma_slot_budget does not guard the multiplication that would wrap")
check("if (b.bytes_per_session > kMax / sessions) { b.wrapped = true;" in hdr,
      "uma_slot_budget does not guard the session count that would wrap")
check("uma_slot_budget" not in gen or "uma_slot_budget" in hdr, "uma_slot_budget used without being declared")

if fails:
    for f in fails:
        print("FAIL:", f)
    print(f"check_uma_cap_wiring: {len(fails)} problem(s)")
    sys.exit(1)
print("check_uma_cap_wiring: the cap is opt-in, Linux-CUDA-only, applied to the auto cache figure alone; "
      "the HIP block and device_free_bytes() are unchanged")
