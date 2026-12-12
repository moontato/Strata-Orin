#!/usr/bin/env python3
"""The doorbell barriers of the Hy4-Flash GGUF engine: ARM-only, and provably nothing on x86.

include/strata/hy4flash_gguf/own.hpp is the acquire/release pair the GGUF engine's mapped-host doorbells use
(hy4flash_gguf/forward.cu, window_supply.inc, device_loop.inc read and write the same flag words the kernels
publish with __threadfence_system()).  On aarch64 __atomic_load_n/__atomic_store_n compile to ldar / stlr: the
inner shareable domain, which is not where a coherent integrated device's writes land.  include/strata/platform/
cpu_relax.hpp already spells the host-side barriers out for aarch64 (dmb oshst before a store a device will
read, dmb ishld after a spin saw a flag the device raised) and src/core/session.cpp, src/core/verify.cpp and
src/core/mtp.cpp use them; the barriers were missing on this engine's path.

Two checks, both runnable here:
  1. the x86 code does not change at all: the two templates are compiled from the tree before this change and
     from the tree as it is, and their instruction streams - local labels aside - must match at -O0 and -O2;
  2. the barriers are ARM-only in the source: each strata_load_fence / strata_store_fence call sits inside an
     '#if defined(__aarch64__)', the x86 and MSVC branches are word-for-word what they were, and the fences come
     from cpu_relax.hpp rather than new inline asm.

Exit 0 when both hold, 77 when the compiler or the files are not here.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent / "engine"
OWN = "include/strata/hy4flash_gguf/own.hpp"
RELAX = "include/strata/platform/cpu_relax.hpp"
HEAD = subprocess.run(["git", "-C", str(ENGINE.parent), "rev-parse", "HEAD"], capture_output=True, text=True)


def skip(why):
    print(f"SKIPPED: {why}")
    return 77


def instream(asm_text):
    """The instruction stream: labels that only mark function boundaries are noise."""
    keep = []
    for ln in asm_text.splitlines():
        s = ln.strip()
        if not s or s.startswith((".", "#")):
            continue
        keep.append(s)
    return keep


CXX = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")


def main():
    if not CXX:
        return skip("no C++ compiler (set CXX)")
    for rel in (OWN, RELAX):
        if not (ENGINE / rel).is_file():
            return skip(f"{rel} is not in this tree")
    if HEAD.returncode != 0:
        return skip("git is not available (the 'before' side of the comparison needs it)")
    fails = []

    # ---- 1. the x86 instruction streams are the same before and after ----
    with tempfile.TemporaryDirectory() as td:
        old = Path(td) / "old"
        for rel in (OWN, RELAX):
            dst = old / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            # HEAD is the committed tree; own.hpp as edited here is not committed yet, so HEAD is the "before"
            r = subprocess.run(["git", "-C", str(ENGINE.parent), "show", f"HEAD:engine/{rel}"],
                               capture_output=True, text=True)
            if r.returncode != 0:
                return skip(f"git show HEAD:engine/{rel} failed (this check compares against the committed tree)")
            dst.write_text(r.stdout, encoding="utf-8")
        for std in ("c++17", "c++20"):
            for opt in ("-O0", "-O2"):
                a, b = None, None
                for inc, sink in ((old / "include", "before"), (ENGINE / "include", "after")):
                    src = f"""
#include "strata/hy4flash_gguf/own.hpp"
using namespace strata::hy4_flash::own;
volatile unsigned g_flag;
unsigned read_flag() {{ return load_acquire(&g_flag); }}
void write_flag(unsigned v) {{ store_release(&g_flag, v); }}
unsigned long long read_pair() {{ volatile unsigned long long a = 0; unsigned long long b = load_acquire(&a); store_release(&a, b + 1); return b; }}
"""
                    p = Path(td) / f"tu{opt}.cpp"
                    p.write_text(src, encoding="utf-8")
                    out = Path(td) / f"tu{opt}-{sink}.s"
                    r = subprocess.run([CXX, f"-std={std}", opt, f"-I{inc}", "-S", "-o", str(out), str(p)],
                                       capture_output=True, text=True)
                    if r.returncode != 0:
                        print(f"FAIL: {sink} side did not compile ({std} {opt})"); print(r.stderr[-2000:]); return 1
                    if sink == "before":
                        a = instream(out.read_text(encoding="utf-8"))
                    else:
                        b = instream(out.read_text(encoding="utf-8"))
                if a != b:
                    fails.append(f"x86 code changed for -std={std} {opt}")
                    for x, y in zip(a, b):
                        if x != y:
                            print(f"   before: {x}\n   after : {y}")
                            break
                else:
                    print(f"x86 unchanged: -std={std} {opt} ({len(a)} instruction lines)")

    # ---- 2. the barriers are ARM-only, and no new inline asm was invented ----
    own = (ENGINE / OWN).read_text(encoding="utf-8")
    relax = (ENGINE / RELAX).read_text(encoding="utf-8")
    for call in ("strata_load_fence", "strata_store_fence"):
        at = [m.start() for m in re.finditer(re.escape(call) + r"\(\);", own)]
        if not at:
            fails.append(f"own.hpp has no {call}() call")
            continue
        for pos in at:
            back = own[max(0, pos - 400):pos]
            guard = max(back.rfind("#if defined(__aarch64__)"), back.rfind("#elif defined(__aarch64__)"))
            closed = max(back.rfind("#endif"), back.rfind("#else"))
            if guard < 0 or (closed > guard):
                fails.append(f"the {call}() call at offset {pos} is not inside an '#if/#elif defined(__aarch64__)' branch")
    code = "\n".join(ln.split("//")[0] for ln in own.splitlines())     # the comments name the barriers, the code must not
    if "dmb" in code or "immintrin" in code or "_mm_" in code:
        fails.append("own.hpp writes its own barrier instruction: the fences must come from platform/cpu_relax.hpp")
    if "return __atomic_load_n(p, __ATOMIC_ACQUIRE);" not in code:
        fails.append("the x86 branch of load_acquire is no longer the single expression it was")
    relax_code = "\n".join(ln.split("//")[0] for ln in relax.splitlines())
    if not re.search(r"#else[\s\S]{0,600}?inline void strata_store_fence\(\)[\s\S]{0,160}?dmb oshst", relax_code):
        fails.append("cpu_relax.hpp's non-Apple aarch64 store fence is no longer dmb oshst (the outer-shareable "
                     "barrier this change relies on)")
    if not re.search(r"inline void strata_load_fence\(\)[\s\S]{0,160}?dmb ishld", relax_code):
        fails.append("cpu_relax.hpp no longer defines the aarch64 load barrier (dmb ishld)")
    if "return __atomic_load_n(p, __ATOMIC_ACQUIRE);" in own:
        # the single-line form is gone on purpose (the value is needed before the load barrier), but the
        # acquire order and the release order must both still be asked of the compiler
        pass
    for order in ("__ATOMIC_ACQUIRE", "__ATOMIC_RELEASE"):
        if order not in own:
            fails.append(f"own.hpp no longer asks the compiler for {order}")
    if "std::atomic_thread_fence(std::memory_order_acquire)" not in own or \
       "std::atomic_thread_fence(std::memory_order_release)" not in own:
        fails.append("the MSVC branch of own.hpp changed (it was left alone on purpose)")
    if "const T v = *p;" not in own or "*p = x;" not in own:
        fails.append("the MSVC branch's accesses changed")

    if fails:
        for f in fails:
            print("FAIL:", f)
        print(f"check_hy4_doorbell_order: {len(fails)} problem(s)")
        return 1
    print("check_hy4_doorbell_order: the aarch64 barriers are in place, the x86 instruction streams are identical, "
          "and the fences come from platform/cpu_relax.hpp")
    return 0


if __name__ == "__main__":
    sys.exit(main())
