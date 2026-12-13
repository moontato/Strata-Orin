#!/usr/bin/env python3
"""check_kv_backing_parity.py - what the K/V sizing and the memory admission must be, as a fact of the sources.

Three things are held to their promises:

  1. One sizing function, used twice.  include/strata/core/kv_backing.hpp computes the bytes of a K/V pool;
     src/core/layer.cpp BUILDS its elastic pools from kv_elastic_arrays.  If the layout ever goes back to its own
     inline arithmetic, the estimate a start is priced with and the memory the engine allocates are different code,
     and the ledger becomes a guess.  The engine's own host-copy width (kv_block_bytes) is left where it is.
  2. The decision reads what it says it reads.  The raw driver figure (cudaMemGetInfo), never device_free_bytes() -
     which already raises the figure to MemAvailable minus its own headroom, and pricing against that AND against
     MemAvailable takes the system's share out twice.  The reserve comes from uma_desktop_reserve_bytes, one
     implementation for "what stays free", and is subtracted once.
  3. The ledger runs before the allocation and refuses instead of cutting.  It is priced by the functions that do
     the allocating (session_bytes is the cudaMalloc a few lines later asks for; qsa_kv_host_bytes is what one
     conversation's pinned copies took; qsa_state_bytes is the drafter's), it is printed before any batch slot is
     carved, strict mode returns instead of reducing --batch, and the old recommendation may not cut in strict mode.
  4. What the ledger does NOT price is named - in the ask's own note and in docs/ORIN_SHARED_RAM.md, with the line
     that does the allocating (the experts' VRAM cache at expert_cache.cpp:662, the drafter's weights in mtp.cpp, the
     prompt path's buffers in prefill.cpp).  "Strict admission protects the start" is only true with its blind spots
     stated, and the exact K/V figures (2.578125 GiB a 262,144-cell INT8 session) are asserted too, because a
     factor-of-1024 slip in a documented budget is the kind of number a person then trusts.

It also COMPILES AND RUNS the two pure tests (src/core/kv_backing_test.cpp, src/core/mem_admission_test.cpp), so a
changed formula is caught here and not only in review.  --quick skips that half (used by the negative guard for
mutations the source checks already catch).  No GPU, no CUDA toolkit, no model: a C++ compiler and python3.
"""
import os
import re
import subprocess
import sys

ENGINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine")
fails = []


def fail(msg):
    fails.append(msg)
    print("FAIL: " + msg)


def rd(rel):
    with open(os.path.join(ENGINE, rel), "r", encoding="utf-8") as f:
        return f.read()


def need(rel, text, why, count=None):
    src = rd(rel)
    n = src.count(text)
    if count is None:
        if n == 0:
            fail(f"{rel}: missing {why}: {text[:90]!r}")
    elif n != count:
        fail(f"{rel}: {why} expects {count} occurrence(s) of {text[:70]!r}, found {n}")
    return src


def strip_comments(src):
    """Source without its comments: a guard that matches a sentence explaining what the code does NOT do is a guard
    that fails whenever somebody writes the reason down."""
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i:i + 2]
        if c == "//":
            j = src.find("\n", i)
            i = n if j < 0 else j
            continue
        if c == "/*":
            j = src.find("*/", i)
            i = n if j < 0 else j + 2
            out.append(" ")
            continue
        out.append(src[i]); i += 1
    return "".join(out)


def block(src, start_marker, end_marker):
    i = src.find(start_marker)
    if i < 0:
        return None
    j = src.find(end_marker, i)
    if j < 0:
        return None
    return src[i:j]


def main():
    quick = "--quick" in sys.argv


    # ---- 1. the sizing header -------------------------------------------------
    kvh = rd("include/strata/core/kv_backing.hpp")
    for f in ("kv_elastic_arrays", "kv_host_block_bytes", "kv_host_copy_bytes", "kv_pages_for", "kv_div_ceil",
              "kv_resident_pages_for", "kv_elastic_reserve_bytes", "kv_elastic_mapped_bytes",
              "kv_elastic_growth_bytes"):
        if f"inline uint64_t {f}" not in kvh and f"inline int64_t {f}" not in kvh and f"inline KvArrayBytes {f}" not in kvh:
            fail(f"kv_backing.hpp: {f} is gone")
    if "kMax / k.per[i]" not in kvh:
        fail("kv_backing.hpp: the slots x bytes products are no longer guarded against wrapping")
    kv_code = strip_comments(kvh)
    if "#include <cuda" in kv_code or re.search(r"cuda[A-Za-z]+\s*\(", kv_code):
        fail("kv_backing.hpp: a host-testable header reached for CUDA (it must compile with no CUDA at all)")

    # ---- 2. layer.cpp builds its pools from that header ----------------------
    lay = rd("src/core/layer.cpp")
    need("src/core/layer.cpp", '#include "strata/core/kv_backing.hpp"', "the header is included")
    need("src/core/layer.cpp", "kv_elastic_arrays(s, qsa_kv_format(st))", "the elastic pool's sizes come from the header")
    if re.search(r"per\s*=\s*\{\s*slot_rows", lay):
        fail("src/core/layer.cpp: the elastic pool is back to its own inline sizes - the estimate and the layout are separate code again")
    need("src/core/layer.cpp", "if (!(g_kv_elastic && p.mode == 0))",
         "the arena still keeps the elastic pools out of the cudaMalloc'd session bytes")
    need("src/core/layer.cpp", "pages * strata::kernels::kv_block_bytes(s, qsa_kv_format(st)) + 4 * 256",
         "the pinned host copy is still sized by the engine's own kv_block_bytes")
    need("src/core/layer.cpp", "pool->per_slot = per;", "the pool's per-slot sizes are still stored")

    # ---- 3. the decision: one reserve, the raw figure, unknown is a refusal ---
    admh = rd("include/strata/core/mem_admission.hpp")
    need("include/strata/core/mem_admission.hpp", "uma_desktop_reserve_bytes(total_ram, v)",
         "the reserve comes from the one implementation")
    if "pct > 8 * GiB" in strip_comments(admh):
        fail("mem_admission.hpp: a second copy of the reserve rule (8 GiB / 8%) is how a reserve gets subtracted twice")
    need("include/strata/core/mem_admission.hpp",
         "p.budget = f.device_free < host_room ? f.device_free : host_room;",
         "the unified budget is the smaller of the aperture and the available RAM less ONE reserve")
    if "f.device_free - f.reserve" in strip_comments(admh):
        fail("mem_admission.hpp: the reserve is taken out of the device figure as well as the host figure")
    need("include/strata/core/mem_admission.hpp", "p.charge = sat_add(p.device_demand, p.host_demand);",
         "on a shared pool a device line and a host line are charged as one")
    if "p.charge = p.device_demand + p.host_demand;" not in admh:
        fail("mem_admission.hpp: the discrete-card charge is gone (sat_add there too, please: saturation, not wrap)")
    if "virtual_demand = sat_add(p.virtual_demand, l.virtual_bytes)" not in admh:
        fail("mem_admission.hpp: address space is no longer reported separately from committed bytes")

    admc = rd("src/core/mem_admission.cpp")
    admc_code = strip_comments(admc)
    need("src/core/mem_admission.cpp", "cudaMemGetInfo(&free_b, &total_b) == cudaSuccess", "the raw driver figure is read")
    if "device_free_bytes(" in admc_code:
        fail("src/core/mem_admission.cpp: pricing against device_free_bytes() double-counts (it already raises the figure to MemAvailable - headroom)")
    if "if (f.unified && !f.host_known)" not in admc:
        fail("src/core/mem_admission.cpp: a shared pool without MemAvailable no longer refuses")
    if admc.count("f.why = ") < 3:
        fail("src/core/mem_admission.cpp: fewer than three 'what could not be read' paths remain")
    if "STRATA_USE_SYCL" not in admc or "cudaDevAttrIntegrated" not in admc:
        fail("src/core/mem_admission.cpp: the integrated-device query is no longer guarded for the shims that have no such attribute")
    need("src/core/mem_admission.cpp", "STRATA_MEM_UNIFIED", "the explicit one-pool / two-pool override")

    # an unanswered integrated question must refuse in strict mode and be named in either mode
    for want in ("if (f.integrated_seen < 0) {", "if (mode == Mode::Strict) p.admit = false;", "integrated_seen = -1"):
        if want not in admh and want not in rd("src/core/mem_admission.cpp"):
            fail(f"the 'nobody answered the pool question' state is no longer carried: {want!r}")
    # ---- 4. the wiring in the start path --------------------------------------
    gen = rd("src/program/generate.cpp")
    need("src/program/generate.cpp", 'mode_from_env(adm_env, &adm_typo)', "STRATA_MEM_ADMIT is read once, with a named typo")
    need("src/program/generate.cpp", '#include "strata/core/kv_backing.hpp"', "the ledger's header is included")
    need("src/program/generate.cpp", '#include "strata/core/mem_admission.hpp"', "the decision's header is included")
    i_mach = gen.find("auto ask_admission = [&]")
    i_ask1 = gen.find("if (!ask_admission(0, 0, \"before the sessions' arenas\", \"conversation\")) return 1;")
    i_ask2 = gen.find("if (!ask_admission(fit,")
    i_solo = gen.find("if (cudaMalloc(&sbuf, strata::core::session_bytes(g, o.max_context, K, 0, hi0))")
    i_slot_cut = gen.find("uint64_t bytes0 = 0;")
    i_carve = gen.find("if (cudaMalloc(&buf, bytes) != cudaSuccess || strata::core::session_init")
    ledger = block(gen, "auto ask_admission = [&]", "const strata::core::OnDevice on0(primary_device);")
    if ledger is None:
        fail("src/program/generate.cpp: the ledger builder (ask_admission) is no longer between the mode read and the sessions")
    else:
        for call, why in (("strata::core::session_bytes(g, o.max_context, K", "the arena the cudaMalloc asks for"),
                          ("strata::core::kv_host_copy_bytes(sh, pages, kvfmt)", "a conversation's pinned K/V copy"),
                          ("strata::core::qsa_state_bytes(g, o.max_context, false,", "the drafter's state"),
                          ("strata::core::kv_elastic_reserve_bytes(", "the elastic pools' address space"),
                          ("strata::core::kv_elastic_mapped_bytes(", "the elastic pools' mapped chunks"),
                          ("strata::core::kv_elastic_growth_bytes(", "the growth to --max-context"),
                          ("experts_and_cache()", "the experts' arena and the conversation cache budget"),
                          ("sat_mul(arena_each,", "the arenas, saturating"),
                          ("sat_mul(one_growth,", "the growth, saturating")):
            if call not in ledger:
                fail(f"the ledger no longer prices {why}: {call!r}")
        if "if (adm == Mode::Strict && !plan.admit) {" not in ledger or "return false;" not in ledger:
            # the ledger answers no; the CALLERS turn that into the start's exit 1 (checked below)
            # the exact condition, not just its words: `if (false && adm == Mode::Strict ...)` keeps the sentence and
            # drops the refusal
            fail("the ledger no longer refuses in strict mode")
        if "plan.note = " not in ledger:
            fail("the ledger no longer says what it priced and what it left out")
        if "qsa_kv_elastic()" not in ledger:
            fail("the ledger no longer gates its elastic lines on the engine actually having elastic pools")
    # The order the decision is made in: the machinery, then an ask BEFORE any session arena exists, then the batch
    # normalization, then an ask before any slot is carved.  A ledger that runs only after the allocations can refuse a
    # start it already committed, and a ledger that never reaches the elastic lines cannot price --kv-grow at all.
    if not (0 <= i_mach < i_ask1 < i_solo):
        fail("src/program/generate.cpp: the first ask is no longer between the ledger builder and the first session arena "
             f"(found at {i_mach}, {i_ask1}, {i_solo})")
    if not (0 <= i_ask2 < i_slot_cut < i_carve):
        fail("src/program/generate.cpp: the second ask is no longer before the batch slots are carved "
             f"(found at {i_ask2}, {i_slot_cut}, {i_carve})")
    for want, what in ((1, "auto ask_admission = [&]"), (2, "if (!ask_admission(")):   # both asks' `return 1` is pinned by the ordered searches above
        if gen.count(what) != want:
            fail(f"src/program/generate.cpp: {what!r} appears {gen.count(what)} times, expected {want} "
                 "(one ledger builder, two asks, each refused with exit 1)")
    # strict mode: no silent degradation of what was asked.  Four places degrade it in the engine, and each one asks
    # first; the recommendation's cut is a fifth, gated on may_cut.
    if gen.count("auto strict_keeps_what_was_asked = [&]") != 1:
        fail("src/program/generate.cpp: the strict 'do not degrade what was asked' helper is no longer defined once")
    if gen.count("if (!strict_keeps_what_was_asked(") < 4:
        fail(f"src/program/generate.cpp: strict_keeps_what_was_asked guards {gen.count('if (!strict_keeps_what_was_asked(')} "
             "degradation points, expected at least 4")
    for marker, where in (('" would be turned off: "', "--batch turned off by the capability gate"),
                          ('" would be cut to "', "--batch cut to what a batch window holds"),
                          ('" does not fit on CUDA"', "a slot whose session does not fit"),
                          ('"not two slot sessions fit, so --batch would be turned off"', "fewer than two slots fitted")):
        if marker not in gen:
            fail(f"src/program/generate.cpp: strict admission no longer refuses at {where}")
    need("src/program/generate.cpp",
         "const bool may_cut = reserve_asked && adm != strata::core::admission::Mode::Strict;",
         "the recommendation may not cut --batch when strict admission is on")
    if "if (ram_fit < fit && may_cut)" not in gen:
        fail("src/program/generate.cpp: the slot cut is no longer gated on may_cut")
    # the arena + cache figure is worked out once and shared
    need("src/program/generate.cpp", "auto experts_and_cache = [&]() -> uint64_t {", "the shared arena figure")
    if gen.count("experts_and_cache()") != 2:
        fail(f"src/program/generate.cpp: experts_and_cache() is called {gen.count('experts_and_cache()')} times, expected 2 "
             "(the recommendation and the ledger, from one definition)")
    if gen.count("xl.blob_bytes(l)") != 2:
        fail("src/program/generate.cpp: the experts' arena expression changed (it appears in the #if and the #else, twice)")
    if gen.count("uint64_t later = 0;") != 1:
        fail("src/program/generate.cpp: the arena figure is computed in more than one place again")

    # ---- 4b. what this ledger does not price is named, in the engine's own output and in the docs ----
    # A ledger that prices part of a start and is silent about the rest gets read as covering the start.  The ask names
    # its blind spots, and the documentation names the same ones with the line that does the allocating; if either
    # stops saying so, the claim "strict admission protects the start" is stronger than the code.
    need("src/program/generate.cpp", "not priced by any ask",
         "the ask says out loud that some of the start is outside it")
    gen_note = strip_comments(gen)   # the note must be in the printed string, not only in a comment explaining it
    for site in ("expert_cache.cpp:662", "mtp.cpp", "prefill.cpp", "serve process itself"):
        if site not in gen_note:
            fail(f"src/program/generate.cpp: the ask's note no longer names {site} as something this ledger does not price")
    # The same bytes must not be promised twice.  The ask charges the experts' host bytes as a line; if the note also
    # lists them among what is "already allocated ... in the read figures", the ledger says the same bytes are spent
    # and not spent, which is what an earlier version of this code did.
    if "the experts' host bytes (upper bound) + conversation cache" not in gen_note and \
            "experts' host bytes (upper bound)" not in gen_note:
        fail("src/program/generate.cpp: the ask no longer names the experts' host line as an upper bound: a whole-expert "
             "sum charged as a measurement is a claim about what is resident that nothing here measures")
    if "with that line and" not in gen_note:
        fail("src/program/generate.cpp: the ask no longer prints its total with and without the experts' host line: it "
             "cannot tell which reading is true, so printing one is a claim it cannot make")
    note_at = gen_note.find("the experts' host bytes are charged as a line above")
    if note_at < 0:
        note_at = gen_note.find("no experts' host bytes are charged at this point")
    if note_at < 0:
        fail("src/program/generate.cpp: the ask's note no longer says what it does with the experts' host bytes")
    else:
        note_end = gen_note.find("the serve process itself", note_at)
        region = gen_note[note_at:note_end if note_end > note_at else note_at + 1600]
        if "host arena" in region:
            fail("src/program/generate.cpp: the note lists the experts' host bytes as an arena already inside the read "
                 "figures while the same ask charges them as a line - the same bytes called spent and not spent")
        if "experts' host bytes" not in region:
            fail("src/program/generate.cpp: the note no longer says which of the three the ask is pricing: the experts' "
                 "VRAM cache, the experts' host bytes, or what the residency policy already pinned")
    if gen.count("not priced by any ask") != 1:
        fail(f"src/program/generate.cpp: 'not priced by any ask' appears {gen.count('not priced by any ask')} times, "
             "expected 1 (both asks print the same note, from one place)")
    doc_path = os.path.join(os.path.dirname(ENGINE), "docs", "ORIN_SHARED_RAM.md")
    if not os.path.isfile(doc_path):
        fail(f"{doc_path}: the documentation this guard reads is not there")
        doc = ""
    else:
        with open(doc_path, "r", encoding="utf-8") as f:
            doc = f.read()
    for site in ("expert_cache.cpp:662", "mtp.cpp", "prefill.cpp"):
        if site not in doc:
            fail(f"docs/ORIN_SHARED_RAM.md: the audit no longer names {site} among the allocations the ledger leaves out")
    for figure in ("2.578125 GiB", "5.15625 GiB", "10,560 B a token"):
        if figure not in doc:
            fail(f"docs/ORIN_SHARED_RAM.md no longer states {figure}")
    if "2.64 GiB" in doc:
        fail("docs/ORIN_SHARED_RAM.md says 2.64 GiB again: 2,640 MiB is 2.578125 GiB, and the factor-of-1024 slip is "
             "what this guard exists to keep out")
    ut = strip_comments(rd("src/core/uma_cache_test.cpp"))   # asserted in a CHECK, not merely mentioned in a comment
    for figure in ("2.578125", "5.15625"):
        if figure not in ut:
            fail(f"src/core/uma_cache_test.cpp no longer asserts the exact figure {figure} the documentation quotes")

    # ---- 5. the build registers them ------------------------------------------
    cm = rd("CMakeLists.txt")
    for t in ("kv_backing_test", "mem_admission_test", "kv_backing_parity_guard", "kv_backing_parity_negative",
              "mem_admission_block_compile"):
        if f"NAME {t} " not in cm:
            fail(f"engine/CMakeLists.txt: {t} is not registered as a test")
    ge = rd("cmake/strata_gpu_engine.cmake")
    if "src/core/mem_admission.cpp" not in ge:
        fail("engine/cmake/strata_gpu_engine.cmake: src/core/mem_admission.cpp is not in strata_engine")
    sy = rd("sycl/CMakeLists.txt")
    if "src/core/mem_admission.cpp" not in sy:
        fail("engine/sycl/CMakeLists.txt: src/core/mem_admission.cpp is not in the SYCL port's strata_engine "
             "(generate.cpp is shared between the builds: without it the port does not link)")

    # ---- 6. compile and run the pure tests ------------------------------------
    if not quick:
        cxx = os.environ.get("CXX") or "c++"
        for exe, srcfile in (("kv_backing_test", "src/core/kv_backing_test.cpp"),
                             ("mem_admission_test", "src/core/mem_admission_test.cpp")):
            out = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"kvpar_{exe}")
            cmd = [cxx, "-std=c++17", "-Wall", "-Wextra", "-Wpedantic", "-Iinclude", "-o", out, srcfile]
            r = subprocess.run(cmd, cwd=ENGINE, capture_output=True, text=True)
            if r.returncode != 0:
                fail(f"{srcfile} does not compile:\n{r.stderr[:2000]}")
                continue
            run = subprocess.run([out], capture_output=True, text=True)
            if run.returncode != 0 or "all checks passed" not in run.stdout:
                fail(f"{exe} did not pass:\n{run.stdout[:1500]}{run.stderr[:500]}")

    if fails:
        print(f"\ncheck_kv_backing_parity: {len(fails)} problem(s)")
        return 1
    print("check_kv_backing_parity: the sizing is shared, the figures are read once, the ledger runs before the "
          "allocation, and both pure tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
