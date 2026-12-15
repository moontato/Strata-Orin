#!/usr/bin/env python3
"""check_kv_backing_parity.py's own teeth: each way the K/V sizing or the admission could be wrong, applied to a
copy of the tree, must be reported by the guard.

A guard that always passes proves nothing.  Each mutation below is a way the code could drift - the layout going
back to its own arithmetic, the reserve taken out twice, the raw driver figure replaced by the raised one, a missing
figure treated as a pass, strict mode cutting --batch instead of refusing, the ledger moved after the allocation -
applied to a copy in a temporary directory, with the guard required to name it.  Mutations that only a compiled run
would catch (a changed width, a mapped/reserve mix-up) run the guard WITH its test half.  Nothing here touches the
repository.  Exit 0 when every mutation is caught and the unmutated copy passes.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent                    # tools/ -> the repo root
ENGINE = ROOT / "engine"
GUARD = ROOT / "tools" / "check_kv_backing_parity.py"

# The files the guard reads, plus everything the two pure tests include, plus the documentation the audit is written in
# (the guard compares the ask's note against docs/ORIN_SHARED_RAM.md, so a copy without it is a copy the guard cannot
# judge).
FILES = ["src/program/generate.cpp", "src/core/layer.cpp", "src/core/mem_admission.cpp",
         "src/core/kv_backing_test.cpp", "src/core/mem_admission_test.cpp", "src/core/uma_cache_test.cpp",
         "include/strata/core/kv_backing.hpp", "include/strata/core/mem_admission.hpp",
         "include/strata/core/uma_cache.hpp", "CMakeLists.txt", "cmake/strata_gpu_engine.cmake",
         "sycl/CMakeLists.txt"]
DOCS = ["docs/ORIN_SHARED_RAM.md"]

LEDGER_START = "    // The admission ledger."
LEDGER_END = "        uint64_t bytes0 = 0;"
ELASTIC_NEW = """        const strata::core::KvArrayBytes ka = strata::core::kv_elastic_arrays(s, qsa_kv_format(st));
        std::vector<uint64_t> per(ka.per, ka.per + ka.n);"""
ELASTIC_OLD = """        const uint64_t slot_rows = (uint64_t) s.n_head_kv * s.page_size;
        const uint64_t scale_row = (uint64_t) (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2;
        std::vector<uint64_t> per;
        if (st.kv_hybrid) per = {slot_rows * s.head_dim, slot_rows * scale_row, slot_rows * q4_row};
        else if (st.kv_q4) per = {slot_rows * q4_row, slot_rows * q4_row};
        else if (st.kv_int8) per = {slot_rows * s.head_dim, slot_rows * s.head_dim, slot_rows * scale_row, slot_rows * scale_row};
        else per = {slot_rows * s.head_dim * 2, slot_rows * s.head_dim * 2};"""

# (name, file, old, new, expect-in-the-guard's-output, full_or_quick)
MUTATIONS = [
    ("the elastic pool built from its own inline sizes again", "src/core/layer.cpp", ELASTIC_NEW, ELASTIC_OLD,
     "inline sizes", "quick"),
    ("the INT8 host copy's scale runs dropped from the width", "include/strata/core/kv_backing.hpp",
     "rows * (uint64_t) s.head_dim * 2 + rows * (uint64_t) (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2 * 2",
     "rows * (uint64_t) s.head_dim * 2", "did not pass", "full"),
    ("mapped chunks reporting the reservation instead of what is mapped", "include/strata/core/kv_backing.hpp",
     "const int64_t slots = std::min<int64_t>(n_slots, std::max<int64_t>(kv_div_ceil(cells, s.page_size), 1));",
     "const int64_t slots = n_slots;", "did not pass", "full"),
    ("the slots x bytes overflow guard removed", "include/strata/core/kv_backing.hpp",
     "if (k.per[i] && (uint64_t) slots > kMax / k.per[i]) { if (wrapped) *wrapped = true; return kMax; }",
     "if (false) { }", "guarded against wrapping", "quick"),
    ("the decision priced against device_free_bytes() (the figure already raised to MemAvailable - headroom)",
     "src/core/mem_admission.cpp", "cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0",
     "(free_b = (size_t) strata::core::device_free_bytes(), total_b = free_b) != 0 && total_b > 0", "double-counts", "quick"),
    ("the reserve taken out of the device figure as well as the host figure", "include/strata/core/mem_admission.hpp",
     "p.budget = f.device_free < host_room ? f.device_free : host_room;",
     "const uint64_t dev_room = f.device_free > f.reserve ? f.device_free - f.reserve : 0;\n        "
     "p.budget = dev_room < host_room ? dev_room : host_room;", "reserve is taken out of the device figure", "quick"),
    ("a shared pool with no MemAvailable read treated as a pass", "src/core/mem_admission.cpp",
     "if (f.unified && !f.host_known) {", "if (false && f.unified && !f.host_known) {", "no longer refuses", "quick"),
    ("strict mode cutting --batch instead of refusing", "src/program/generate.cpp",
     "const bool may_cut = reserve_asked && adm != strata::core::admission::Mode::Strict;",
     "const bool may_cut = reserve_asked;", "may not cut --batch", "quick"),
    ("the strict refusal removed", "src/program/generate.cpp", "if (adm == Mode::Strict && !plan.admit) {",
     "if (false && adm == Mode::Strict && !plan.admit) {", "no longer refuses in strict mode", "quick"),
    ("the second ask dropped, so the batch slots are carved with no ledger", "src/program/generate.cpp",
     "if (!ask_admission(fit,", "if (true || ask_admission(fit,", "if (!ask_admission(", "quick"),
    ("the slot that does not fit stops refusing in strict mode", "src/program/generate.cpp",
     '" does not fit on CUDA" + std::to_string(dev)', '" would not fit on CUDA" + std::to_string(dev)',
     "strict admission no longer refuses at a slot", "quick"),
    ("the elastic lines printed whether or not the engine has elastic pools", "src/program/generate.cpp",
     "if (strata::core::qsa_kv_elastic() && n_qsa > 0) {", "if (n_qsa > 0) {",
     "gates its elastic lines", "quick"),
    ("an unanswered integrated question answering itself as 'two pools'", "include/strata/core/mem_admission.hpp",
     "if (mode == Mode::Strict) p.admit = false;", "if (false) p.admit = false;",
     "the 'nobody answered the pool question' state", "quick"),
    ("the experts' host sum computed in two places again", "src/program/generate.cpp",
     "        const uint64_t experts_host = experts_host_bytes();",
     """        const uint64_t experts_host = [&]() -> uint64_t {
            const strata::kernels::cpu::ExpertLayout& xl = strata::kernels::cpu::expert_layout();
            uint64_t s = 0;
            for (int64_t l = 0; l < g.n_layers; ++l)
                s += (uint64_t) g.n_expert * (!xl.native || (size_t) l < xl.bytes.size() ? xl.blob_bytes(l) : xl.max_blob);
            return s;
        }();""", "the experts' arena expression changed", "quick"),
    ("the note calling the experts' host bytes already held while the ask charges them as a line", "src/program/generate.cpp",
     "\"pinned n-gram table) is in the read figures, not here; not priced by any ask: the experts' VRAM cache \"",
     "\"pinned n-gram table, the experts' host arena) is in the read figures, not here; not priced by any ask: the experts' VRAM cache \"",
     "the same bytes called spent and not spent", "quick"),
    ("the ask printing one total instead of both readings of the experts' host line", "src/program/generate.cpp",
     "both += \"; this ask's total is \" + std::to_string(plan.charge >> 20) + \" MiB with that line and \"",
     "both += \"; this ask's total is \" + std::to_string(plan.charge >> 20) + \" MiB \"",
     "prints its total with and without", "quick"),
    ("the whole-expert sum named as if it were what the engine holds", "src/program/generate.cpp",
     "if (later) add(\"experts' host bytes (upper bound) + conversation cache\", 0, later, 0, false);",
     "if (later) add(\"experts' host arena\", 0, later, 0, false);",
     "as an upper bound", "quick"),
    ("the ask's note stopped naming the experts' VRAM cache as something it does not price", "src/program/generate.cpp",
     "slots (expert_cache.cpp:662, sized after this ask)", "slots (sized after this ask)",
     "expert_cache.cpp:662", "quick"),
    ("the documentation quoting 2.64 GiB where 2,640 MiB is 2.578125 GiB", "docs/ORIN_SHARED_RAM.md",
     "**2.578125 GiB** (2,768,238,336 B)", "**2.64 GiB** (2,768,238,336 B)", "2.64 GiB", "quick"),
    ("the pure test asserting a rounded figure instead of the exact one", "src/core/uma_cache_test.cpp",
     "== 2.578125);", "== 2.58);", "no longer asserts the exact figure 2.578125", "quick"),
]

# A mutation that is a move: the first ask made after the arena it was meant to protect is already cudaMalloc'd.
MOVE = ("the first ask made after the session arena it was meant to protect", "src/program/generate.cpp", "move-after-alloc",
        "the first ask is no longer between", "quick")


def copy_tree(root):
    for rel in FILES:
        src = ENGINE / rel
        if not src.is_file():
            print(f"SKIPPED: {rel} is not in this tree")
            return False
        dst = root / "engine" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    for rel in DOCS:
        src = ROOT / rel
        if not src.is_file():
            print(f"SKIPPED: {rel} is not in this tree, and the parity guard reads it")
            return False
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    shutil.copytree(ENGINE / "include", root / "engine" / "include", dirs_exist_ok=True)
    shutil.copytree(ROOT / "tools", root / "tools", dirs_exist_ok=True)
    return True


def run_guard(root, full):
    cmd = [sys.executable, str(root / "tools" / "check_kv_backing_parity.py")]
    if not full:
        cmd.append("--quick")
    return subprocess.run(cmd, capture_output=True, text=True, cwd=str(root))


def main():
    if not GUARD.is_file():
        print("SKIPPED: check_kv_backing_parity.py is not in this tree")
        return 77
    problems = 0
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        if not copy_tree(root):
            return 77

        # the baseline: the unmutated copy must pass, with the compiled tests
        base = run_guard(root, full=True)
        if base.returncode != 0:
            print("FAIL: the guard reports problems in the UNMUTATED copy:\n" + base.stdout[:2500] + base.stderr[:600])
            problems += 1
        else:
            print("baseline: the unmutated copy passes (both pure tests compiled and run)")

        for name, rel, old, new, expect, mode in MUTATIONS:
            path = (root / rel) if rel.startswith("docs/") else (root / "engine" / rel)
            src = path.read_text(encoding="utf-8")
            if old not in src:
                print(f"FAIL: mutation {name!r} could not be applied: {rel} no longer contains the text it targets")
                problems += 1
                continue
            path.write_text(src.replace(old, new, 1), encoding="utf-8")
            r = run_guard(root, full=(mode == "full"))
            out = r.stdout + r.stderr
            if r.returncode == 0:
                print(f"MISSED: {name} - the guard passed a tree where it is wrong")
                problems += 1
            elif expect not in out:
                print(f"UNCALLED: {name} - the guard failed but did not name it (looked for {expect!r}):\n{out[:1200]}")
                problems += 1
            else:
                print(f"caught: {name}")
            path.write_text(src, encoding="utf-8")

        # the move: the first ask made after the session arena it was meant to protect is already cudaMalloc'd
        name, rel, _kind, expect, mode = MOVE
        path = root / "engine" / rel
        src = path.read_text(encoding="utf-8")
        ask = '        if (!ask_admission(0, 0, "before the sessions\' arenas", "conversation")) return 1;\n'
        # The solo arena allocation sits inside the `else` of the shared-probe branch since
        # d4f1dedef, so its block is indented one level deeper than the ask it follows.
        arena = ('            if (cudaMalloc(&sbuf, strata::core::session_bytes(g, o.max_context, K, 0, hi0)) != cudaSuccess) {\n'
                 '                std::fprintf(stderr, "strata generate: session state allocation failed\\n");\n'
                 '                return 1;\n'
                 '            }\n')
        i2 = src.find(ask)
        j2 = src.find(arena, i2) if i2 >= 0 else -1
        if i2 < 0 or j2 < 0:
            print("FAIL: the move mutation could not be applied (the first ask or the solo arena allocation moved)")
            problems += 1
        else:
            path.write_text(src[:i2] + arena + ask + src[j2 + len(arena):], encoding="utf-8")
            r = run_guard(root, full=False)
            out = r.stdout + r.stderr
            if r.returncode == 0:
                print(f"MISSED: {name} - the guard passed a tree where it is wrong")
                problems += 1
            elif expect not in out:
                print(f"UNCALLED: {name} - the guard failed but did not name it (looked for {expect!r}):\n{out[:1200]}")
                problems += 1
            else:
                print(f"caught: {name}")
            path.write_text(src, encoding="utf-8")

    if problems:
        print(f"\ncheck_kv_backing_parity_negative: {problems} problem(s)")
        return 1
    print(f"check_kv_backing_parity_negative: all {len(MUTATIONS) + 1} mutations caught")
    return 0


if __name__ == "__main__":
    sys.exit(main())
