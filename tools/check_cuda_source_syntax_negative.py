#!/usr/bin/env python3
"""tools/check_cuda_source_syntax_negative.py - show that check_cuda_source_syntax.py actually catches the
class of defect it exists for, by breaking the production start path on purpose.

Every mutation is applied to a copy of engine/src/program/generate.cpp in a temporary directory and compiled through
check_cuda_source_syntax.py --only, so the tree is never touched.  Each mutation is a real mistake of the kind that a
pure-arithmetic test cannot see because the file was never compiled; two of them are the ones this round found in the
committed code (the quoting of the STRATA_MEM_ADMIT diagnostic, and calling read_facts, which was defined in
src/core/mem_admission.cpp and never declared in include/strata/core/mem_admission.hpp).

Exit 0 when every mutation is caught and the unmutated copy compiles; 1 when a mutation slips through.
"""
from __future__ import annotations
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent / "engine"
GEN = ENGINE / "src" / "program" / "generate.cpp"
TOOL = Path(__file__).resolve().parent / "check_cuda_source_syntax.py"

MUTATIONS = [
    ("the Orin page-table reset passes an untyped stream to CUDA",
     "cudaMemsetAsync(q.page_table, 0xff, map.size()*sizeof(int32_t), static_cast<cudaStream_t>(main_cs))",
     "cudaMemsetAsync(q.page_table, 0xff, map.size()*sizeof(int32_t), main_cs)"),
    ("the diagnostic's quotes as they were committed (a string literal closes early and the rest leaks into the expression)",
     'std::fprintf(stderr, "strata generate: STRATA_MEM_ADMIT=\'%s\' is neither \'strict\' nor \'advisory\': no memory admission runs\\n", adm_env);',
     'std::fprintf(stderr, "strata generate: STRATA_MEM_ADMIT="%s" is neither "strict" nor "advisory": no memory admission runs\\n", adm_env);'),
    ("a call to the admission figure reader with no declaration anywhere (what read_facts was)",
     "Facts facts = read_facts(adm_dev);",
     "Facts facts = read_facts_nobody_declared(adm_dev);"),
    ("a member of the plan that does not exist",
     "if (adm == Mode::Strict && !plan.admit) {",
     "if (adm == Mode::Strict && !plan.admits) {"),
    ("the ledger's refusal sentence left unterminated",
     '                                 "(STRATA_MEM_RESERVE_GIB=<GiB>, 0 prices against everything available), or run with "',
     '                                 "(STRATA_MEM_RESERVE_GIB=<GiB>, 0 prices against everything available), or run with ' + "\n"),
    ("a line of the slot guard deleted, so `fit` is used before it is declared",
     "            const uint64_t slot_host = (uint64_t) strata::core::qsa_kv_host_bytes();",
     ""),
    ("the ledger builder's opening brace removed",
     "auto ask_admission = [&](int extra_slots, uint64_t measured_host_each, const char* point, const char* unit) -> bool {",
     "auto ask_admission = [&](int extra_slots, uint64_t measured_host_each, const char* point, const char* unit) -> bool"),
]


def compile_copy(path: Path) -> bool:
    r = subprocess.run([sys.executable, str(TOOL), "--only", str(path)], capture_output=True, text=True)
    return r.returncode == 0, r.stdout + r.stderr


def main() -> int:
    for f in (GEN, TOOL):
        if not f.is_file():
            print(f"SKIPPED: {f} is not here")
            return 77
    src = GEN.read_text(encoding="utf-8", errors="ignore")
    with tempfile.TemporaryDirectory() as td:
        base = Path(td) / "generate.cpp"
        base.write_text(src, encoding="utf-8")
        ok, out = compile_copy(base)
        if not ok:
            print("FAIL: the unmutated copy does not compile, so the mutations prove nothing")
            print(out[-3000:])
            return 1
        print("baseline: the copy of the production start path compiles (both configurations)")
        missed = 0
        for i, (what, old, new) in enumerate(MUTATIONS):
            if src.count(old) != 1:
                print(f"FAIL: mutation {i + 1} does not match exactly one place in generate.cpp "
                      f"({src.count(old)} matches) - the mutation is stale")
                missed += 1
                continue
            p = Path(td) / f"mut{i}.cpp"
            p.write_text(src.replace(old, new, 1), encoding="utf-8")
            ok, out = compile_copy(p)
            first = next((ln.strip() for ln in out.splitlines() if " error: " in ln), "(no error line captured)")
            if ok:
                print(f"  MISSED  {what}")
                missed += 1
            else:
                print(f"  caught  {what}")
                print(f"          {first[:170]}")
        if missed:
            print(f"\ncheck_cuda_source_syntax_negative: {missed} of {len(MUTATIONS)} mutations were not caught")
            return 1
    print(f"\ncheck_cuda_source_syntax_negative: all {len(MUTATIONS)} mutations of the production start path caught")
    return 0


if __name__ == "__main__":
    sys.exit(main())
