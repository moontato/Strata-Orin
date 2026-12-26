#!/usr/bin/env python3
"""check_guard_tools_parse.py - every script this branch added or changed parses as Python before it can claim anything.

The class of defect this exists for: a guard script with a broken line in it.  A script that does not parse does not
fail a test - it is never reached, and a suite that runs it with `SKIP_RETURN_CODE` reports nothing.  One such script
was written in this branch (a C++ `//` comment typed into Python) and only a run of the script itself found it.

Every file listed in KNOWN is checked with `compile()`: a syntax error names the file and the line.  Files that are
absent are reported as absent, not skipped in silence - a guard whose script went missing is a guard that is not running.

Exit 0 when all of them parse.  No GPU, no CUDA, no model, no compiler, no download.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The scripts this branch added or changed, plus the ones it depends on.  A new guard belongs here.
KNOWN = [
    "tools/check_kv_backing_parity.py",
    "tools/check_kv_backing_parity_negative.py",
    "tools/check_hy4_doorbell_order.py",
    "tools/check_hy4_doorbell_order_negative.py",
    "tools/check_uma_cap_block_compile.py",
    "tools/check_uma_cap_wiring.py",
    "tools/check_uma_cap_wiring_negative.py",
    "tools/check_checkpoint_policy_block_compile.py",
    "tools/check_checkpoint_policy_block_compile_negative.py",
    "tools/check_uma_reserve_single_count.py",
    "tools/check_uma_reserve_single_count_negative.py",
    "tools/check_cuda_source_syntax.py",
    "tools/check_cuda_source_syntax_negative.py",
    "tools/check_mem_admission_block_compile.py",
    "tools/check_mem_admission_block_compile_negative.py",
    "tools/check_orin_probe_rules.py",
    "tools/check_orin_probe_rules_negative.py",
    "tools/check_orin_sampled_mtp_charge_windows.py",
    "tools/check_orin_sampled_mtp_charge_windows_negative.py",
    "tools/check_orin_sampled_mtp_refusal_diagnostics.py",
    "tools/check_orin_sampled_mtp_refusal_diagnostics_negative.py",
    "tools/check_orin_sampled_mtp_prefill_order.py",
    "tools/check_orin_sampled_mtp_prefill_order_negative.py",
    "tools/check_orin_sampled_mtp_wave_capacity.py",
    "tools/check_orin_sampled_mtp_wave_capacity_negative.py",
    "tools/check_orin_sampled_mtp_expert_route.py",
    "tools/check_orin_sampled_mtp_expert_route_negative.py",
    "tools/check_orin_sampled_mtp_sampling_contract.py",
    "tools/check_orin_sampled_mtp_sampling_contract_negative.py",
    "tools/check_orin_sampled_mtp_launch_environment.py",
    "tools/check_orin_sampled_mtp_launch_environment_negative.py",
    "tools/check_orin_serving_checkpoint_accounting.py",
    "tools/check_orin_serving_checkpoint_accounting_negative.py",
]


def main():
    missing, broken, ok = [], [], 0
    for rel in KNOWN:
        path = os.path.join(ROOT, rel)
        if not os.path.isfile(path):
            # An absent guard is not a passing guard.  The engine/tools/ copies are the ones CMake runs; the tools/
            # copies are the ones the package runs.  A tree with neither is reported.
            missing.append(rel)
            continue
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        try:
            compile(text, path, "exec")
        except SyntaxError as e:
            broken.append(f"{rel}:{e.lineno}: {e.msg}")
            continue
        except Exception as e:                                  # a file that cannot even be read is a broken guard too
            broken.append(f"{rel}: unreadable: {e}")
            continue
        ok += 1
    for line in broken:
        print(f"FAIL: {line}")
    if missing:
        print("FAIL: these guard scripts are not in this tree: " + ", ".join(missing))
    if broken or missing:
        print(f"\ncheck_guard_tools_parse: {len(broken)} broken, {len(missing)} missing, {ok} parse")
        return 1
    print(f"check_guard_tools_parse: all {ok} guard scripts parse")
    return 0


if __name__ == "__main__":
    sys.exit(main())
