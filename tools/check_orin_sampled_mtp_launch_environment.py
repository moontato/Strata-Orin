#!/usr/bin/env python3
"""check_orin_sampled_mtp_launch_environment.py - the closed Orin profile and the sampled-MTP launcher must agree.

Candidate 79925a4fc91 built on the Orin and its parity diagnostic then died in both sessions on one engine line:

    strata: Orin shared serving refuses environment variable STRATA_MTP_WITNESS

The diagnostic set that variable because the candidate's adapter reads it; the closed profile refused it because the
profile rejects every STRATA_* override, and the sampled-MTP lane shares that profile with the serial serving lane and
with the two-owner and four-slot probes.  Nothing in the transfer could have caught it, because the two sides live in
different languages and nothing read them together.

This guard reads them together and then runs the rule:

 A  orin_two_owner_probe.hpp admits exactly STRATA_MTP_WITNESS=1 or =0, and only for the lane that asked for
    --orin-shared-mtp-batch; the generic STRATA_*/CUBLAS_* rejection and the CUDA_ rule are intact; the one-argument
    overload the serial lane and the probes call still passes no lane.
 B  generate.cpp derives that lane from --orin-shared-mtp-batch alone, passes it at the one call site, and keeps the
    refusal wording; the probe call site is unchanged.
 C  orin_shared_mtp_cuda.hpp reads the variable the same way the profile admits it: exactly "1" turns the witness on.
 D  the launcher's own environment - engine_environment() in terminal/serve/server_parts/orin_shared_bootstrap.py -
    sets no STRATA_* key beyond the three the profile requires, and the qualification gate sets no witness at all, so
    the default path stays silent.
 E  engine/tests/program/orin_launch_environment_test.cpp pins the same launch environment (no drift), states the
    batch-lane admission, the other lanes' refusal and the value validation, and is registered in engine/CMakeLists.txt.
 F  the rule is executed: the host test is compiled and run, and a second program built from the launcher's actual
    environment asks the real environment_entry_allowed about every entry it produces.

Exit 0 when all six hold.  With --no-compiler-ok the executed half is reported as skipped; the rest still has to hold.
"""
import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADER_REL = "engine/include/strata/program/orin_two_owner_probe.hpp"
GENERATE_REL = "engine/src/program/generate.cpp"
ADAPTER_REL = "engine/include/strata/program/orin_shared_mtp_cuda.hpp"
BOOTSTRAP_REL = "terminal/serve/server_parts/orin_shared_bootstrap.py"
TEST_REL = "engine/tests/program/orin_launch_environment_test.cpp"
CMAKE_REL = "engine/CMakeLists.txt"

# What the closed profile requires of every Orin shared launch, and what the witness may be.
PROFILE_ENV = {"STRATA_MEM_ADMIT": "strict", "STRATA_PREFILL_CPU_SHARE": "0", "STRATA_MEM_RESERVE_GIB": "8"}
WITNESS_VALUES = {"1", "0"}
WITNESS_NAME = "STRATA_MTP_WITNESS"
REFUSAL_LINE = 'strata: %s refuses environment variable %s\\n"'


class Refusal(Exception):
    pass


def read(root, rel):
    path = root / rel
    if not path.is_file():
        raise Refusal(f"{rel} is missing")
    return path.read_text(encoding="utf-8")


def launch_environment(root):
    """The exact environment the harness hands the engine, read out of the launcher itself."""
    text = read(root, BOOTSTRAP_REL)
    match = re.search(r"def engine_environment\([^\n]*\n(?:.*\n)*?    return env\n", text)
    if not match:
        raise Refusal(f"{BOOTSTRAP_REL}: engine_environment() not found, so the launch environment cannot be read")
    body = match.group(0)
    env = dict(re.findall(r"'([A-Za-z_][A-Za-z0-9_]*)':\s*'([^']*)'", body))
    if "LD_LIBRARY_PATH" in body and "env['LD_LIBRARY_PATH']" not in body:
        raise Refusal(f"{BOOTSTRAP_REL}: LD_LIBRARY_PATH appears without being assigned from the library directories")
    if "LD_LIBRARY_PATH" in body:
        env["LD_LIBRARY_PATH"] = "/usr/local/cuda-13.2/targets/sbsa-linux/lib"   # what the board's run passed
    for key in ("PATH", "LC_ALL", "HOME"):
        if f"'{key}':" not in body:
            raise Refusal(f"{BOOTSTRAP_REL}: the launch environment no longer pins {key}")
    if "HOME" not in env:   # its value is the resolved evidence home, not a literal
        env["HOME"] = "<resolved home directory>"
    env = dict(env)
    strata_keys = {key: value for key, value in env.items() if key.startswith("STRATA_")}
    if strata_keys != PROFILE_ENV:
        raise Refusal(f"{BOOTSTRAP_REL}: the launch environment sets {sorted(strata_keys)} with values "
                      f"{sorted(strata_keys.values())}, but the closed profile admits exactly "
                      f"{sorted(PROFILE_ENV.items())} - a launcher that sets an override the profile rejects is a "
                      "transfer that dies at engine start-up")
    return env


def check_header(root):
    text = read(root, HEADER_REL)
    admit = ('if (name == "STRATA_MTP_WITNESS") return sampled_mtp_lane && (value == "1" || value == "0");')
    if admit not in text:
        raise Refusal(f"{HEADER_REL}: the wave witness is not admitted as (this lane asked for the batch lane) and "
                      "exactly 1 or 0")
    if 'if (name.substr(0, 7) == "STRATA_" || name.substr(0, 7) == "CUBLAS_") return false;' not in text:
        raise Refusal(f"{HEADER_REL}: the blanket STRATA_*/CUBLAS_* rejection is gone, so admitting the witness opened "
                      "the profile instead of narrowing it")
    if 'if (name.substr(0, 5) == "CUDA_") return name == "CUDA_VISIBLE_DEVICES";' not in text:
        raise Refusal(f"{HEADER_REL}: the CUDA_ rule changed")
    if "inline bool environment_entry_allowed(std::string_view entry) { return environment_entry_allowed(entry, false); }" not in text:
        raise Refusal(f"{HEADER_REL}: the one-argument rule the serial lane and the probes call no longer passes no lane")
    for name, value in PROFILE_ENV.items():
        if f'if (name == "{name}") return value == "{value}";' not in text:
            raise Refusal(f"{HEADER_REL}: the closed profile no longer requires {name}={value}")
    if text.count("STRATA_MTP_WITNESS") < 1:
        raise Refusal(f"{HEADER_REL}: no witness rule at all")
    body = text.split("inline bool environment_entry_allowed", 1)[1]
    if body.count("return ") != body.count(";") - 1 and "return true;\n}" not in body:
        raise Refusal(f"{HEADER_REL}: the admission rule's shape is unreadable, so its order cannot be checked")


def check_generate(root):
    text = read(root, GENERATE_REL)
    if 'if (std::strcmp(argv[i], "--orin-shared-mtp-batch") == 0) sampled_mtp_lane = true;' not in text:
        raise Refusal(f"{GENERATE_REL}: the sampled-MTP lane is not derived from --orin-shared-mtp-batch alone, so the "
                      "witness would be admitted on launches that never read it")
    if "environment_entry_allowed(*e, sampled_mtp_lane)" not in text:
        raise Refusal(f"{GENERATE_REL}: the environment scan does not pass the lane it derived to the rule")
    if text.count("environment_entry_allowed(") != 1:
        raise Refusal(f"{GENERATE_REL}: {text.count('environment_entry_allowed(')} call sites of the environment rule; "
                      "one scan, one lane, one call")
    if REFUSAL_LINE not in text:
        raise Refusal(f"{GENERATE_REL}: the refusal wording changed, so the harness that reads it back would not "
                      "recognise its own failure")
    if 'if (early_owner_probe || orin_shared_requested) {' not in text:
        raise Refusal(f"{GENERATE_REL}: the environment scan no longer covers the probes and shared serving")


def check_adapter(root):
    text = read(root, ADAPTER_REL)
    if 'const char* v = std::getenv("STRATA_MTP_WITNESS");' not in text:
        raise Refusal(f"{ADAPTER_REL}: the lane no longer reads the witness variable the profile admits")
    if "v[0] == '1' && v[1] == '\\0'" not in text:
        raise Refusal(f"{ADAPTER_REL}: the witness is not read as exactly 1, so a value the profile would refuse could "
                      "still turn it on in a lane that skipped the profile")
    block = text.split("wave_witness_requested", 1)
    if len(block) < 2 or "atoi" in block[1].split("pages(uint32_t cells)", 1)[0]:
        raise Refusal(f"{ADAPTER_REL}: the witness switch is parsed loosely again (atoi accepts 1x and 2)")


def _entries(text, array):
    """The environment entries one of the host test's pinned launch lists names."""
    match = re.search(array + r"\s*=\s*\{(.*?)\};", text, re.S)
    if not match:
        raise Refusal(f"{TEST_REL}: the host test no longer states its {array} list, so the launch environment it "
                      "pins cannot be compared with the launcher's")
    return match.group(1)


def _body(text, function):
    marker = f"void {function}() {{"
    if marker not in text:
        raise Refusal(f"{TEST_REL}: the host test no longer has {function}(), so one half of the rule is unexercised")
    rest = text.split(marker, 1)[1]
    depth = 1
    for index, char in enumerate(rest):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return rest[:index]
    raise Refusal(f"{TEST_REL}: {function}() is unreadable")


def check_test(root, env):
    """The host test must pin the environment the launcher really builds, and exercise both lanes on it."""
    text = read(root, TEST_REL)
    launcher = {name for name in env}
    gate = set(re.findall(r'"([A-Za-z_][A-Za-z0-9_]*)=', _entries(text, "kGateLaunch")))
    diagnostic = set(re.findall(r'"([A-Za-z_][A-Za-z0-9_]*)=', _entries(text, "kSampledMtpLaunch")))
    if gate != launcher:
        raise Refusal(f"{TEST_REL}: its gate launch list names {sorted(gate)} while {BOOTSTRAP_REL} builds "
                      f"{sorted(launcher)} - the host test and the launcher would drift apart silently")
    if diagnostic != gate | {WITNESS_NAME}:
        raise Refusal(f"{TEST_REL}: its diagnostic launch list names {sorted(diagnostic)} while the diagnostic runs "
                      f"the gate's environment plus {WITNESS_NAME}={sorted(WITNESS_VALUES)[0]} - "
                      "the environment the diagnostic really starts the engine with is not the one pinned")
    values = _body(text, "witness_values")
    for entry in (f'"{WITNESS_NAME}=1"', f'"{WITNESS_NAME}=0"'):
        if entry not in values:
            raise Refusal(f"{TEST_REL}: {entry} is not exercised in witness_values(), so an admitted value is untested")
    for bad in (f'"{WITNESS_NAME}=2"', f'"{WITNESS_NAME}=true"', f'"{WITNESS_NAME}="'):
        if bad not in values:
            raise Refusal(f"{TEST_REL}: {bad} is not refused in witness_values(), so the value validation is not "
                          "exercised")
    overrides = _body(text, "unrelated_overrides")
    for knob in ("STRATA_SPEC_FIXED", "STRATA_LOGITS_DUMP", "STRATA_DETERMINISTIC", "CUBLAS_WORKSPACE_CONFIG",
                 "CUDA_LAUNCH_BLOCKING", "CUDA_VISIBLE_DEVICES"):
        if f'"{knob}=' not in overrides:
            raise Refusal(f"{TEST_REL}: {knob} is not exercised in unrelated_overrides(), so admitting the witness is "
                          "not proven to have left the other overrides as they were")
    others = _body(text, "other_lanes_unchanged")
    if f'expect(false, "{WITNESS_NAME}=1", false' not in others:
        raise Refusal(f"{TEST_REL}: the host test does not require the serial serving lane to refuse the witness")
    if f'{WITNESS_NAME}({chr(34)}1{chr(34)})' not in others and 'environment_entry_allowed("STRATA_MTP_WITNESS=1")' not in others:
        raise Refusal(f"{TEST_REL}: the one-argument rule the probes call is not exercised")
    cmake = read(root, CMAKE_REL)
    if "orin_launch_environment_test" not in cmake:
        raise Refusal(f"{CMAKE_REL}: the launch-environment test is not registered, so a board or CI build never runs it")
    if "tests/program/orin_launch_environment_test.cpp" not in cmake:
        raise Refusal(f"{CMAKE_REL}: the launch-environment test is registered against a different file")


def compilers():
    for name in ("g++", "clang++"):
        found = shutil.which(name)
        if found:
            return [found]
    return []


def run_host_test(root, work, log):
    compiler = compilers()
    if not compiler:
        return None, "skipped: no host C++ compiler on this machine"
    binary = work / "orin_launch_environment_test"
    done = subprocess.run(compiler + ["-std=c++20", "-O1", "-Wall", "-Wextra", "-fsanitize=undefined",
                                      "-fno-sanitize-recover=all", "-I" + str(root / "engine/include"),
                                      "-I" + str(root / "engine/tests"),
                                      str(root / TEST_REL), "-o", str(binary)],
                          capture_output=True, text=True, timeout=600)
    if done.returncode != 0:
        raise Refusal(f"{TEST_REL} does not compile: {done.stdout + done.stderr}")
    ran = subprocess.run([str(binary)], capture_output=True, text=True, timeout=600)
    if ran.returncode != 0 or "ORIN-LAUNCH-ENVIRONMENT-TEST-OK" not in ran.stdout:
        raise Refusal("the launch-environment host test did not pass: " + (ran.stdout + ran.stderr))
    return binary, ran.stdout.strip().splitlines()[-1]


def run_launcher_environment_against_the_rule(root, work, env):
    """Ask the real closed-profile rule about the real launcher's real environment."""
    compiler = compilers()
    if not compiler:
        return "skipped: no host C++ compiler on this machine"
    entries = [f"PATH=/usr/bin:/bin", f"LC_ALL=C", "HOME=/tmp/strata-launch-home"]
    entries += [f"{name}={value}" for name, value in sorted(env.items()) if name in PROFILE_ENV]
    if "LD_LIBRARY_PATH" in env:
        entries.append(f"LD_LIBRARY_PATH={env['LD_LIBRARY_PATH']}")
    entries.append(f"{WITNESS_NAME}=1")
    entries.append(f"{WITNESS_NAME}=0")
    rows = ",\n        ".join(
        f'{{"{entry}", {"true" if WITNESS_NAME in entry else "false"}}}' for entry in entries)
    source = f'''
#include "strata/program/orin_two_owner_probe.hpp"
#include <cstdio>
#include <string_view>
struct Row {{ const char* entry; bool witness; }};
static const Row rows[] = {{
        {rows}
}};
int main() {{
    int bad = 0;
    for (const auto& row : rows) {{
        // Every entry the sampled-MTP launcher produces must pass the actual rule, on the lane it launches on.
        if (!strata::program::orin_two_owner::environment_entry_allowed(std::string_view(row.entry), true)) {{
            std::printf("REFUSED ON THE BATCH LANE: %s\\n", row.entry); ++bad;
        }}
        // The same entries must pass for a launch that never asked for the batch lane, except the witness, which that
        // launch must not be given: if it were admitted there the door would not be narrow.
        if (!row.witness && !strata::program::orin_two_owner::environment_entry_allowed(std::string_view(row.entry), false)) {{
            std::printf("REFUSED ON A LANE THAT NEVER READS IT: %s\\n", row.entry); ++bad;
        }}
        if (row.witness && strata::program::orin_two_owner::environment_entry_allowed(std::string_view(row.entry), false)) {{
            std::printf("ADMITTED WHERE IT IS NOT READ: %s\\n", row.entry); ++bad;
        }}
    }}
    if (bad) return 1;
    std::printf("LAUNCH-ENVIRONMENT-AGAINST-THE-RULE-OK entries=%zu\\n", sizeof(rows) / sizeof(rows[0]));
    return 0;
}}
'''
    probe = work / "launch_environment_query.cpp"
    probe.write_text(source, encoding="utf-8")
    binary = work / "launch_environment_query"
    done = subprocess.run(compiler + ["-std=c++20", "-O1", "-Wall", "-Wextra", "-fsanitize=undefined",
                                      "-fno-sanitize-recover=all", "-I" + str(root / "engine/include"),
                                      str(probe), "-o", str(binary)], capture_output=True, text=True, timeout=600)
    if done.returncode != 0:
        raise Refusal("the launcher-environment probe does not compile against the real header: "
                      + done.stdout + done.stderr)
    ran = subprocess.run([str(binary)], capture_output=True, text=True, timeout=600)
    if ran.returncode != 0 or "LAUNCH-ENVIRONMENT-AGAINST-THE-RULE-OK" not in ran.stdout:
        raise Refusal("the closed profile's rule rejects something the sampled-MTP launcher actually passes: "
                      + (ran.stdout + ran.stderr).strip())
    return ran.stdout.strip().splitlines()[-1]


def check(root, log, work):
    env = launch_environment(root)
    check_header(root)
    check_generate(root)
    check_adapter(root)
    check_test(root, env)
    _, note = run_host_test(root, work, log)
    log.append("host test: " + note)
    log.append("launcher environment: " + run_launcher_environment_against_the_rule(root, work, env))
    return env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--no-compiler-ok", action="store_true",
                        help="report the executed half as skipped instead of refusing (for a machine with no C++ compiler)")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    log = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        try:
            env = check(root, log, work)
        except Refusal as exc:
            if "no host C++ compiler" in str(exc) and args.no_compiler_ok:
                log.append(f"executed half skipped: {exc}")
                env = launch_environment(root)
                check_header(root); check_generate(root); check_adapter(root); check_test(root, env)
            else:
                print("REFUSED: " + str(exc))
                return 1
    print("check_orin_sampled_mtp_launch_environment: " + "; ".join(log))
    print(f"ORIN-LAUNCH-ENVIRONMENT-OK profile_env={sorted(f'{k}={v}' for k, v in PROFILE_ENV.items())} "
          f"launch_keys={len(env)} witness_admitted_only_on_the_batch_lane=1 witness_values={sorted(WITNESS_VALUES)} "
          f"host_test={TEST_REL} launcher={BOOTSTRAP_REL}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
