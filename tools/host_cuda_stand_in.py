#!/usr/bin/env python3
"""Shared host stand-in for the four-slot probe's host-only checks.

WHAT THIS IS.  `engine/include/strata/program/orin_four_slot_cuda.hpp` is host code
that calls the CUDA runtime.  A machine with no CUDA toolkit cannot compile it at
all, so the same trick tools/check_cuda_source_syntax.py uses applies here: declare
the CUDA names the wrapper uses, with no behaviour, and compile the wrapper against
them with plain g++.  Two things then become testable without a GPU:

  * `verify_shared_binding` - pure pointer/size bookkeeping over the initialized
    session views, which is testable exactly (it never dereferences the payload).
  * `MapTransaction` - the reservation/fence ordering, which needs an injectable
    `cudaDeviceSynchronize` and `cudaMemcpy` to show its fail-stop paths.

WHAT IT CANNOT DO.  No kernel is compiled, no device is touched, no allocation
happens, and a stand-in that returns cudaSuccess for every call says nothing about
whether the code handles a real refusal.  These checks are host simulation: they
prove the bookkeeping and the ordering, never Orin behaviour.  Device pointers are
fake integers, which is honest - a real device pointer cannot be dereferenced on
the host either.
"""
from __future__ import annotations
import os
import subprocess
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1] / "engine"

SHIM = r'''
// Written by tools/host_cuda_stand_in.py: declarations of the CUDA names the
// four-slot wrapper uses, with no behaviour.  Not a CUDA build; nothing is linked
// with it, and no CUDA behaviour is asserted by it.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdio>
using cudaError_t = int;
using cudaStream_t = void*; using cudaEvent_t = void*;
using cudaGraph_t = void*; using cudaGraphExec_t = void*; using cudaGraphNode_t = void*;
constexpr int cudaSuccess = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3;
// Injectable failures: the Nth call of kind K returns an error instead of success.
inline int fake_fences, fake_copies, bad_fence, bad_copy;
inline int cudaDeviceSynchronize() { return ++fake_fences == bad_fence; }
inline int cudaMemcpy(void* dst, const void* src, size_t n, int kind) {
    if (++fake_copies == bad_copy) return 1;
    if (kind == cudaMemcpyDeviceToHost) { std::memset(dst, 0, n); return 0; }   // the stand-in never reads a device
    std::memcpy(dst, src, n); return 0;
}
inline const char* cudaGetErrorString(int) { return "injected CUDA failure"; }
inline int cudaMalloc(void** out, size_t) { *out = nullptr; return 1; }   // no host allocation is offered
inline int cudaFree(void*) { return 0; }
inline int cudaMemsetAsync(void*, int, size_t, void*) { return 0; }
inline int cudaMemcpyAsync(void*, const void*, size_t, int, void*) { return 0; }
'''


def build(sources: dict[str, str], work: Path, main_source: str) -> Path:
    """Write `sources` (file name -> text) plus the CUDA stand-in, compile `main_source`."""
    assert main_source in sources, 'the main source must be one of the sources written'
    work.mkdir(parents=True, exist_ok=True)
    (work / 'cuda_runtime.h').write_text(SHIM, encoding='utf-8')
    for name, text in sources.items():
        (work / name).write_text(text, encoding='utf-8')
    binary = work / main_source.removesuffix('.cpp')
    subprocess.run([os.environ.get('CXX') or 'g++', '-std=c++17', '-Wall', '-Wextra', '-Werror',
                    '-I', work, '-I', ENGINE / 'include', work / main_source, '-o', binary],
                   check=True, timeout=120)
    return binary
