#!/usr/bin/env python3
"""Host-only tests for the Orin shared-serve memory watchdog."""
import pathlib
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]

CPP = r'''
#include "strata/program/orin_shared_serve_guard.hpp"
#include <chrono>
#include <memory>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
using namespace std::chrono_literals;
using strata::program::orin_shared_serve_guard::HostWatchdog;
using strata::program::orin_shared_serve_guard::parse_memavailable_kib;
using strata::program::orin_shared_serve_guard::runtime_min_kib;
using strata::program::orin_shared_serve_guard::startup_min_kib;
static const char* marker;
static void at_exit_marker() { if (marker) { FILE* f = std::fopen(marker, "w"); if (f) { std::fputs("atexit", f); std::fclose(f); } } }
int main(int argc, char** argv) {
    uint64_t n = 123;
    if (argc == 1) {
        if (!parse_memavailable_kib("MemTotal: 1 kB\n MemAvailable: 33554432 kB\n", n) || n != startup_min_kib) return 1;
        const char* invalid[] = {
            "MemTotal: 2 kB\n", "MemAvailable: 1 MB\n", "MemAvailable: kB\n",
            "MemAvailable: 1 kB junk\n", "MemAvailable: 1x kB\n",
            "MemAvailable: 18446744073709551616 kB\n",
            "MemAvailable: 1 kB\nMemAvailable: 1 kB\n",
            "MemAvailable: 12"
        };
        for (auto text : invalid) { n = 123; if (parse_memavailable_kib(text, n) || n != 123) return 2; }
        if (!parse_memavailable_kib("MemAvailable: 18446744073709551615 kB\n", n) || n != UINT64_MAX) return 3;
        if (!parse_memavailable_kib("MemAvailable: 8388608 kB\n", n) || n != runtime_min_kib) return 4;
        { HostWatchdog guard([](uint64_t&) { return false; }, 10ms); if (guard.start()) return 5; }
        { HostWatchdog guard([](uint64_t& v) { v = startup_min_kib - 1; return true; }, 10ms); if (guard.start()) return 6; }
        { HostWatchdog guard([](uint64_t& v) { v = startup_min_kib; return true; }, 10ms); if (!guard.start()) return 7; }
        { auto count = std::make_shared<std::atomic<int>>(0); HostWatchdog guard([count](uint64_t& v) { v = ++*count == 1 ? startup_min_kib : runtime_min_kib; return true; }, 10ms); if (!guard.start()) return 8; std::this_thread::sleep_for(35ms); }
        // The armed interval is reportable, so a start-up line can state the poll the process really runs with.
        { HostWatchdog guard([](uint64_t& v) { v = startup_min_kib; return true; }, 25ms); if (!guard.start()) return 10; if (guard.interval_ms() != 25) return 11; }
        { HostWatchdog guard; if (guard.interval_ms() != 500) return 12; }
        return 0;
    }
    marker = argv[2]; std::atexit(at_exit_marker);
    auto count = std::make_shared<std::atomic<int>>(0);
    HostWatchdog guard([count, mode=std::string(argv[1])](uint64_t& v) {
        const int call = ++*count;
        if (call == 1) { v = startup_min_kib; return true; }
        if (call == 2) { v = runtime_min_kib; return true; }
        if (mode == "low") { v = runtime_min_kib - 1; return true; }
        return false;
    }, 10ms);
    if (!guard.start()) return 8;
    std::this_thread::sleep_for(2s);
    return 9;
}
'''


def main():
    with tempfile.TemporaryDirectory(prefix="orin-shared-guard-") as temp:
        temp = pathlib.Path(temp)
        source = temp / "test.cpp"
        binary = temp / "test"
        source.write_text(CPP)
        subprocess.run([
            "c++", "-std=c++17", "-pthread", "-DSTRATA_ORIN_SHARED_SERVE_GUARD_TESTING",
            "-I", str(ROOT / "engine/include"), str(source), "-o", str(binary),
        ], check=True)
        subprocess.run([str(binary)], check=True, timeout=10)
        for mode in ("low", "missing"):
            marker = temp / f"{mode}.marker"
            result = subprocess.run([str(binary), mode, str(marker)], timeout=5)
            assert result.returncode == 86, (mode, result.returncode)
            assert not marker.exists(), f"{mode}: _Exit ran atexit destructor hook"
    # The serving start must state, in its own output, that the guard is armed with these floors - a board gate
    # records a witness line, and this anchor keeps the line from disappearing silently.
    gen = (ROOT / "engine/src/program/generate.cpp").read_text()
    assert gen.count("Orin shared serving watchdog armed") == 1, "the watchdog witness line is missing or duplicated"
    assert "orin_shared_serve_guard::startup_min_kib" in gen and "orin_shared_serve_guard::runtime_min_kib" in gen, \
        "the witness must quote the guard's own floors, not literals"
    armed = gen.index("Orin shared serving watchdog armed")
    assert gen.index("orin_host_guard->start()") < armed < gen.index("orin_wire.open()"), \
        "the witness must follow a successful start and precede the protocol pipe"
    print("orin shared serve guard tests passed")


if __name__ == "__main__":
    main()
