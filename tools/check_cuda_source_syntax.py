#!/usr/bin/env python3
"""tools/check_cuda_source_syntax.py - compile the engine's host sources, on a machine with no CUDA.

WHAT THIS IS.  `engine/src/program/generate.cpp`, `src/core/layer.cpp`, `src/core/session.cpp`, `src/core/conversation_state.cpp`,
`src/core/mtp.cpp`, `src/core/expert_cache.cpp` and `src/core/mem_admission.cpp` are compiled by the CUDA build as ordinary C++: they are
host code that calls the CUDA API.  A development box with no CUDA toolkit cannot configure them at all, and that is
how a start path with a broken string literal - `"STRATA_MEM_ADMIT="%s" is neither ...` , which is not C++ - sits
committed for a whole round while every pure test on the box passes.

This screen closes that gap for the syntax half of the job.  It writes stand-in headers for the CUDA runtime and
driver API - declarations of the `cuda*` / `cu*` names the engine's host sources use, with no behaviour - and runs
`g++ -fsyntax-only` over each source in both configurations a real build uses:

    q4_lite    STRATA_WITH_LOOP, STRATA_Q4_OPT, STRATA_Q4_PLE_BATCH_BUILD, STRATA_HAVE_Q4S, STRATA_KV_FP8
               (engine/cmake/strata_geometry.cmake lines 39-70) and the geometry header
               include/strata/core/geometries/q4_lite.hpp, which is what -DSTRATA_GEOMETRY=q4_lite installs
    flash_next no geometry flag and no geometry header, which is what a build with no -DSTRATA_GEOMETRY compiles

plus STRATA_HAVE_DFLASH2 (cmake/strata_gpu_engine.cmake line 13) and STRATA_VERSION (CMakeLists.txt line 39), at
-std=c++20 (CMakeLists.txt line 90).  Both are run; a file that fails either one fails the screen.

WHAT IT CATCHES.  The whole file's syntax and name resolution: a diagnostic string that closes early and leaks its
rest into the expression, a call to a function no header declares (read_facts, which was defined in
src/core/mem_admission.cpp and never declared in include/strata/core/mem_admission.hpp: the ledger could not compile),
a name used before it exists, a member that is not there, a wrong number of arguments, a template argument list the
compiler cannot form.  These are exactly the defects that no amount of pure-arithmetic testing finds, because the file
was never compiled.

WHAT IT CANNOT DO, and no stand-in header changes this:
  * it is not a CUDA build.  Nothing is compiled or linked against a CUDA toolkit, no kernel is compiled, no PTX, no
    sm_87 code, no cublas.  A CUDA toolchain on the board is still the only check of what the device code means.
  * the stand-in headers only declare.  `cudaMalloc` returning cudaSuccess for every call means nothing about whether
    the code handles a refusal; a struct's fields exist with the names the scan found, not with the driver's semantics.
  * code behind `#if defined(__CUDACC__)` / `__HIPCC__` (device-side branches inside these files) is not compiled here:
    plain g++ is not nvcc.  `CUDART_VERSION` is defined so host-side guards take the CUDA branch, but a branch the
    compiler only takes when compiling a .cu with nvcc stays unchecked.
  * it says nothing about behaviour: no allocation happens, no memory figure is read, no model is loaded.
  * an engine source that uses a CUDA name this scan has not seen fails with "not declared", which is a gap in this
    tool, not a bug in the engine.  The message names the missing name so it can be added to the list below.

Exit 0 when every file passes every configuration, 1 when any does not, 77 when there is no C++ compiler to run.
"""
from __future__ import annotations
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent / "engine"
SOURCES = ["src/program/generate.cpp", "src/core/layer.cpp", "src/core/session.cpp", "src/core/conversation_state.cpp",
           "src/core/verify.cpp", "src/core/mtp.cpp", "src/core/expert_cache.cpp", "src/core/mem_admission.cpp"]
SCAN_DIRS = ["include", "src/program", "src/core"]
CXX = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")

CONFIGS = {
    "flash_next": {"defines": [], "geometry_include": None},
    "q4_lite": {"defines": ["STRATA_WITH_LOOP=1", "STRATA_Q4_OPT=1", "STRATA_Q4_PLE_BATCH_BUILD=1",
                            "STRATA_HAVE_Q4S=1", "STRATA_KV_FP8=1"],
                "geometry_include": "geometries/q4_lite.hpp"},
}
COMMON_DEFINES = ["STRATA_HAVE_DFLASH2=1", 'STRATA_VERSION="0.1.78-screen"']

# The CUDA names that are types or functions rather than enumerators: everything else the scan finds becomes an
# enumerator of a stand-in enum.  A cudaError* name is always an enumerator - the scan sees
# "cudaErrorMemoryAllocation(" in a comment and would otherwise make it a function, and then the engine's own
# comparison against it fails to compile.
NON_ENUM = {"cudaDeviceProp", "cudaKernelNodeParams", "cudaMemcpyAttributes", "cudaPointerAttributes",
            "cudaGraphEdgeData", "cudaLaunchAttribute", "cudaFuncAttributes", "cudaDeviceAttr", "cudaMemcpyKind",
            "cudaMemoryType", "cudaFuncAttribute", "cudaStreamCaptureStatus", "cudaGraphNodeType",
            "cudaLaunchAttributeID", "cudaMemAdvise", "cudaMemHandleType", "cudaGraphInstantiate_t", "cudaLimit",
            "cudaDeviceCmap", "cudaDeviceSchedule", "cudaComputeMode", "cudaGraphKernelNodePort", "cudaMemPoolAttr",
            "cudaMemOperationType", "cudaGraphTransition", "cudaReserved", "cudaSpecialStreams", "cudaDriverEntry",
            "cudaMemOps_s", "cudaKernelNodeAttrValue", "cudaSharedmemCarveout", "cudaDeviceCreateFlag",
            "cudaGraphDependencyType", "cudaStreamCaptureMode", "cudaKernelNodeAttrID", "cuBLAS", "cuBLASLt"}

ENUM_GROUPS = [
    ("cudaMemcpyKind", ["cudaMemcpyHostToDevice", "cudaMemcpyDeviceToHost", "cudaMemcpyHostToHost",
                        "cudaMemcpyDeviceToDevice", "cudaMemcpyDefault", "cudaMemcpySrcAccessOrderStream",
                        "cudaMemcpySrcAccessOrderInvalid"]),
    ("cudaMemoryType", ["cudaMemoryTypeUnregistered", "cudaMemoryTypeHost", "cudaMemoryTypeDevice",
                        "cudaMemoryTypeManaged"]),
    ("cudaFuncAttribute", ["cudaFuncAttributeMaxDynamicSharedMemorySize",
                           "cudaFuncAttributePreferredSharedMemoryCarveout",
                           "cudaFuncAttributeRequiredClusterWidth", "cudaFuncAttributeRequiredClusterHeight"]),
    ("cudaStreamCaptureStatus", ["cudaStreamCaptureStatusNone", "cudaStreamCaptureStatusActive",
                                 "cudaStreamCaptureStatusInvalidated"]),
    ("cudaStreamCaptureMode", ["cudaStreamCaptureModeGlobal", "cudaStreamCaptureModeThreadLocal",
                               "cudaStreamCaptureModeRelaxed"]),
    ("cudaGraphNodeType", ["cudaGraphNodeTypeKernel", "cudaGraphNodeTypeMemcpy", "cudaGraphNodeTypeMemset",
                           "cudaGraphNodeTypeCount"]),
    ("cudaLaunchAttributeID", ["cudaLaunchAttributeProgrammaticStreamSerialization", "cudaLaunchAttributePriority",
                               "cudaLaunchAttributeCooperative", "cudaLaunchAttributeClusterDimension"]),
    ("cudaHostAllocFlags", ["cudaHostAllocDefault", "cudaHostAllocPortable", "cudaHostAllocMapped",
                            "cudaHostAllocWriteCombined"]),
    ("cudaHostRegisterFlags", ["cudaHostRegisterDefault", "cudaHostRegisterPortable", "cudaHostRegisterMapped",
                               "cudaHostRegisterIoMemory", "cudaHostRegisterReadOnly"]),
    ("cudaEventFlags", ["cudaEventDefault", "cudaEventBlockingSync", "cudaEventDisableTiming",
                        "cudaEventInterprocess"]),
    ("cudaStreamFlags", ["cudaStreamDefault", "cudaStreamNonBlocking"]),
    ("cudaMemAdvise", ["cudaMemAdviseSetReadMostly", "cudaMemAdviseUnsetReadMostly",
                       "cudaMemAdviseSetPreferredLocation", "cudaMemAdviseUnsetPreferredLocation",
                       "cudaMemAdviseSetAccessedBy", "cudaMemAdviseUnsetAccessedBy"]),
    ("cudaMemHandleType", ["cudaMemHandleTypeNone", "cudaMemHandleTypePosixFileDescriptor", "cudaMemHandleTypeWin32"]),
    ("cudaGraphInstantiateFlags", ["cudaGraphInstantiateFlagAutoFreeOnLaunch",
                                   "cudaGraphInstantiateFlagUseNodePriority", "cudaGraphInstantiateFlagDeviceLaunch"]),
    ("cudaGraphCopyAttributes", ["cudaGraphCopyAttributeDefault", "cudaGraphCopyAttributeExact"]),
    ("cudaDriverEntryPointQueryResult", ["cudaDriverEntryPointSuccess", "cudaDriverEntryPointSymbolNotFound",
                                         "cudaDriverEntryPointVersionNotSufficent"]),
    ("cudaLimit", ["cudaLimitStackSize", "cudaLimitPrintfFifoSize", "cudaLimitMallocHeapSize",
                   "cudaLimitPersistingL2CacheSize", "cudaLimitMaxL2FetchGranularity"]),
    ("cudaDeviceCmap", ["cudaDeviceMapHost", "cudaDeviceLmemResizeToMax16", "cudaDeviceLmemResizeToMax32"]),
    ("cudaDeviceSchedule", ["cudaDeviceScheduleAuto", "cudaDeviceScheduleSpin", "cudaDeviceScheduleYield",
                            "cudaDeviceScheduleBlockingSync"]),
    ("cudaComputeMode", ["cudaComputeModeDefault", "cudaComputeModeExclusive", "cudaComputeModeProhibited",
                         "cudaComputeModeExclusiveProcess"]),
    ("cudaGraphKernelNodePort", ["cudaGraphKernelNodePortDefault", "cudaGraphKernelNodePortProgrammatic",
                                 "cudaGraphKernelNodePortLegacy"]),
    ("cudaSpecialStreams", ["cudaStreamLegacy", "cudaStreamPerThread", "cudaStreamNull", "cudaEventLegacy"]),
    ("cudaMemOperationType", ["cudaMemOperationTypeFree", "cudaMemOperationTypeAlloc"]),
    ("cudaMemPoolAttr", ["cudaMemPoolReuseFollowEventDependencies", "cudaMemPoolReuseAllowOpportunistic",
                         "cudaMemPoolReuseAllowInternalDependencies", "cudaMemPoolAttrReleaseThreshold"]),
    ("cudaGraphTransition", ["cudaGraphTransitionPaste", "cudaGraphTransitionUpdate"]),
    ("cudaGraphDependencyType", ["cudaGraphDependencyTypeProgrammatic", "cudaGraphDependencyTypeDefault"]),
    ("cudaKernelNodeAttrID", ["cudaKernelNodeAttributePriority", "cudaKernelNodeAttributeClusterDimension"]),
    ("cudaSharedmemCarveout", ["cudaSharedmemCarveoutDefault", "cudaSharedmemCarveoutMaxL1",
                               "cudaSharedmemCarveoutMaxShared"]),
    ("cudaDeviceCreateFlags", ["cudaEnableDefault", "cudaEnableLegacyStream", "cudaEnableRunAndTrace"]),
    ("cudaReserved", ["cudaReserved0"]),
]

RUNTIME_HEADER_HEAD = """#pragma once
// Written by tools/check_cuda_source_syntax.py.  Declarations of the CUDA runtime names the engine's host
// sources use, with no behaviour: the screen it serves is g++ -fsyntax-only.  It is not a CUDA build, nothing is
// linked with it, and no CUDA behaviour is asserted by it.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <atomic>
#include <memory>
#include <string>
#include <vector>
#include <mutex>
#include <unordered_map>
#include <chrono>
#include <algorithm>
#include <cmath>

#define CUDART_VERSION 13020
#define CUDA_VERSION 13020

struct dim3 { unsigned x = 1, y = 1, z = 1; dim3() {} dim3(unsigned a, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
typedef struct CUstream_st* cudaStream_t; typedef void* cudaEvent_t; typedef void* cudaGraph_t; typedef void* cudaGraphExec_t;
typedef void* cudaGraphNode_t; typedef void* cudaSurfaceObject_t; typedef void* cudaArray_t;
typedef void* cudaMipmappedArray_t; typedef void* cudaMemPool_t; typedef void* cudaContext_t;
typedef unsigned long long cudaDeviceptr_t;
typedef void (*cudaHostFn_t)(void*);
"""

DRIVER_HEADER = """#pragma once
// Driver-API stand-ins for the same screen: declarations, no behaviour (see cuda_runtime.h).
#include "cuda_runtime.h"
#define CUDAAPI
enum CUresult { CUDA_SUCCESS = 0, CUDA_ERROR_INVALID_VALUE = 1, CUDA_ERROR_OUT_OF_MEMORY = 2,
    CUDA_ERROR_NOT_INITIALIZED = 3, CUDA_ERROR_DEINITIALIZED = 4, CUDA_ERROR_INVALID_DEVICE = 101,
    CUDA_ERROR_INVALID_CONTEXT = 200 };
enum CUdevice_attribute { CU_DEVICE_ATTRIBUTE_MAX, CU_DEVICE_ATTRIBUTE_INTEGRATED = 109,
    CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 102,
    CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED = 103 };
enum CUmemAllocationType { CU_MEM_ALLOCATION_TYPE_INVALID = 0, CU_MEM_ALLOCATION_TYPE_PINNED = 1 };
enum CUmemLocationType { CU_MEM_LOCATION_TYPE_INVALID = 0, CU_MEM_LOCATION_TYPE_DEVICE = 1 };
typedef unsigned long long CUdeviceptr; typedef int CUdevice;
typedef struct CUmemGenericAllocationHandle_st* CUmemGenericAllocationHandle;
struct CUmemAllocationProp { int type = 0; int requestedAllocationType = 0;
    struct { int type = 0; int id = 0; } location; struct { int handleType = 0; int compressionType = 0; } allocFlags; };
struct CUmemAccessDesc { struct { int type = 0; int id = 0; } location; int flags = 0; };
struct CUmemAllocationGranularity { size_t granularity = 0; };
enum CUmemAllocationGranularity_flags { CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED = 1 };
enum CUmemAllocationHandleType { CU_MEM_HANDLE_TYPE_NONE = 0, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR = 1,
    CU_MEM_HANDLE_TYPE_WIN32 = 2 };
enum CUmemCreateFlag { CU_MEM_CREATE_USAGE_FACTORY = 1 };
enum CUmemAccess_flags { CU_MEM_ACCESS_FLAGS_PROT_NONE = 0, CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3 };
static inline CUresult cuInit(unsigned) { return CUDA_SUCCESS; }
static inline CUresult cuDeviceGetCount(int* n) { if (n) *n = 1; return CUDA_SUCCESS; }
static inline CUresult cuDeviceGet(CUdevice* d, int i) { if (d) *d = 0; (void) i; return CUDA_SUCCESS; }
static inline CUresult cuDeviceGetAttribute(int* v, CUdevice_attribute a, CUdevice d) { if (v) *v = 0; (void) a; (void) d; return CUDA_SUCCESS; }
static inline CUresult cuDevicePrimaryCtxRetain(void**, CUdevice) { return CUDA_SUCCESS; }
static inline CUresult cuDevicePrimaryCtxRelease(CUdevice) { return CUDA_SUCCESS; }
static inline CUresult cuCtxSetCurrent(void*) { return CUDA_SUCCESS; }
static inline CUresult cuCtxGetCurrent(void** c) { if (c) *c = nullptr; return CUDA_SUCCESS; }
static inline CUresult cuCtxGetDevice(CUdevice* d) { if (d) *d = 0; return CUDA_SUCCESS; }
static inline CUresult cuDeviceGetUuid(void*, CUdevice) { return CUDA_SUCCESS; }
static inline CUresult cuMemGetInfo(size_t* f, size_t* t) { if (f) *f = 0; if (t) *t = 0; return CUDA_SUCCESS; }
static inline CUresult cuMemAddressReserve(CUdeviceptr* p, size_t s, size_t a, CUdeviceptr h, unsigned long long) {
    if (p) *p = 0; (void) s; (void) a; (void) h; return CUDA_SUCCESS; }
static inline CUresult cuMemAddressFree(CUdeviceptr, size_t) { return CUDA_SUCCESS; }
static inline CUresult cuMemCreate(CUmemGenericAllocationHandle* h, size_t, const CUmemAllocationProp*, unsigned long long) {
    if (h) *h = nullptr; return CUDA_SUCCESS; }
static inline CUresult cuMemRelease(CUmemGenericAllocationHandle) { return CUDA_SUCCESS; }
static inline CUresult cuMemRetainAllocationHandle(CUmemGenericAllocationHandle*, void*) { return CUDA_SUCCESS; }
static inline CUresult cuMemMap(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) { return CUDA_SUCCESS; }
static inline CUresult cuMemUnmap(CUdeviceptr, size_t) { return CUDA_SUCCESS; }
static inline CUresult cuMemSetAccess(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) { return CUDA_SUCCESS; }
static inline CUresult cuMemGetAllocationGranularity(size_t* g, const CUmemAllocationProp* p, int f) {
    if (g) *g = 2u << 20; (void) p; (void) f; return CUDA_SUCCESS; }
static inline CUresult cuMemGetAllocationPropertiesFromHandle(void*, CUmemGenericAllocationHandle) { return CUDA_SUCCESS; }
static inline CUresult cuDriverGetVersion(int* v) { if (v) *v = 0; return CUDA_SUCCESS; }
static inline CUresult cuGetErrorString(CUresult, const char** s) { if (s) *s = "stub"; return CUDA_SUCCESS; }
static inline CUresult cuGetErrorName(CUresult, const char** s) { if (s) *s = "CUDA_SUCCESS"; return CUDA_SUCCESS; }
static inline CUresult cuGetProcAddress_(const char*, void**, int, int, void**) { return CUDA_SUCCESS; }
#define cuGetProcAddress cuGetProcAddress_
"""


def scan_cuda_names(extra: list[Path]) -> tuple[set[str], set[str], set[str]]:
    """Every cuda*/cu* identifier in the sources and headers on the include path, split into the three kinds."""
    texts = {}
    for d in SCAN_DIRS:
        for f in (ENGINE / d).rglob("*"):
            if f.suffix in (".cpp", ".hpp", ".h"):
                try:
                    texts[str(f)] = f.read_text(errors="ignore")
                except OSError:
                    pass
    for f in extra:
        texts[str(f)] = f.read_text(errors="ignore")
    names = set()
    for t in texts.values():
        names |= set(re.findall(r"\b(?:cuda|cu)[A-Z][A-Za-z0-9_]*\b", t))
    joined = "\n".join(texts.values())
    called = {n for n in names if re.search(r"\b" + re.escape(n) + r"\s*\(", joined)}
    types = {n for n in names if n.endswith("_t")}
    other = names - called - types
    return called, types, other


def write_headers(dst: Path, sources: list[Path]) -> None:
    called, types, other = scan_cuda_names(sources)
    enum_all = {n for n in other if n.startswith("cudaError")} | {n for n in called if n.startswith("cudaError")}
    called = {n for n in called if not n.startswith("cudaError")}
    consts = sorted(n for n in other if n not in NON_ENUM and n not in enum_all)
    attrs = sorted(n for n in consts if n.startswith("cudaDevAttr") and not n.startswith("cudaDevP2PAttr"))
    p2p = sorted(n for n in consts if n.startswith("cudaDevP2PAttr"))
    consts = [n for n in consts if n not in attrs and n not in p2p and n not in called and n not in types]

    out = [RUNTIME_HEADER_HEAD]
    declared = {"cudaSuccess"}
    out.append("enum cudaError_t { cudaSuccess = 0, __e0 = -1, __e2 = -2"
               + "".join(", " + n for n in sorted(enum_all) if n != "cudaSuccess") + " };")
    declared |= enum_all
    for enum, members in ENUM_GROUPS:
        keep = [n for n in members if n not in declared]
        out.append(f"enum {enum} {{ __{enum}_0" + "".join(", " + n for n in keep) + " };")
        declared |= {n for n in keep}
    out.append("enum cudaDeviceAttr { __attr0" + "".join(", " + n for n in attrs) + " };")
    declared |= set(attrs) | {"cudaDeviceAttr"}
    out.append("enum cudaP2PAttr { __p2p0" + "".join(", " + n for n in p2p) + " };")
    declared |= set(p2p)
    enum_names = {name for name, _ in ENUM_GROUPS} | {"cudaError_t", "cudaDeviceAttr", "cudaP2PAttr"}
    leftover = [n for n in consts if n not in declared and n not in enum_names and not n.startswith("cu")]
    if leftover:
        out.append("enum cudaMiscConstants { __misc0" + "".join(", " + n for n in leftover) + " };")
    out.append("""struct cudaDeviceProp { int deviceID = 0; size_t totalGlobalMem = 0; size_t sharedMemPerBlock = 0;
    char name[128] = "stub"; int regsPerBlock = 0; int warpSize = 32; size_t memPitch = 0; int maxThreadsPerBlock = 0;
    int maxThreadsPerMultiProcessor = 0; int clockRate = 0; int memoryClockRate = 0; int memoryBusWidth = 0;
    int multiProcessorCount = 0; int l2CacheSize = 0; int maxThreadsPerSM = 0; int major = 0; int minor = 0;
    int integrated = 0; int concurrentKernels = 0; int pageableAccessAccessible = 0; int pciBusID = 0;
    int pciDeviceID = 0; int pciDomainID = 0; int canMapHostMemory = 0; int computeMode = 0; int architecture = 0;
    const char* cudaArchitectureString = "sm_stub"; int cudaMaxGraphExecs = 0; size_t accessPolicyMaxWindowSize = 0;
    int reservedSharedMemoryPerBlockPerSM = 0; int sharedMemPerBlockOptin = 0; size_t sharedMemPerMultiprocessor = 0;
    int clusterSizeMax = 0; int universeSyncCountMax = 0; int impls = 0; int persistingL2CacheMaxSize = 0; };
struct cudaKernelNodeParams { void* func = nullptr; dim3 blockDim, gridDim; void** kernelParams = nullptr;
    unsigned extra = 0; size_t sharedMemBytes = 0; cudaStream_t stream = nullptr; };
struct cudaMemcpyAttributes { int srcAccessOrder = 0; int dstAccessOrder = 0; unsigned flags = 0; };
struct cudaPointerAttributes { int type = 0; int device = 0; void* devicePointer = nullptr; void* hostPointer = nullptr; };
struct cudaGraphEdgeData { unsigned int value = 0; unsigned int pad = 0; unsigned char type = 0; cudaGraphKernelNodePort port = cudaGraphKernelNodePortDefault; };
struct cudaLaunchAttribute { int id = 0; union { int pad; void* ptr; long long l; unsigned u; dim3 dim; } val; };
struct cudaFuncAttributes { size_t sharedSizeBytes = 0; size_t constSizeBytes = 0; size_t localSizeBytes = 0;
    int maxThreadsPerBlock = 0; int numRegs = 0; int binaryVersion = 0; int id = 0; int maxDynamicSharedSizeBytes = 0;
    int preferredSharedMemoryCarveout = 0; int clusterWidth = 0; int requiredClusterWidth = 0; };
struct cudaKernelNodeAttrValue { union { int pad; dim3 dim; long long l; void* ptr; } value; int priority = 0; };
struct cudaMemOps_s { }; typedef cudaMemOps_s* cudaMemOps_t;""")
    typed = {"cudaLaunchKernel": "cudaError_t cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t)",
             "cudaLaunchKernelEx": "cudaError_t cudaLaunchKernelEx(const cudaLaunchAttribute*, const void*, dim3, dim3, void**, size_t, cudaStream_t)",
             "cudaMemcpyAsync": "cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t = nullptr)",
             "cudaMemcpy": "cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind)",
             "cudaMemcpyToSymbolAsync": "cudaError_t cudaMemcpyToSymbolAsync(const void*, const void*, size_t, size_t = 0, cudaMemcpyKind = cudaMemcpyDeviceToDevice, cudaStream_t = nullptr)",
             "cudaMemsetAsync": "cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t = nullptr)",
             "cudaMemset": "cudaError_t cudaMemset(void*, int, size_t)",
             "cudaStreamWaitEvent": "cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned = 0)",
             "cudaEventRecord": "cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t = nullptr)",
             "cudaGraphLaunch": "cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t = nullptr)",
             "cudaGetErrorString": "const char* cudaGetErrorString(cudaError_t)",
             "cudaGetErrorName": "const char* cudaGetErrorName(cudaError_t)",
             "cudaFuncGetAttributes": "cudaError_t cudaFuncGetAttributes(cudaFuncAttributes*, const void*)",
             "cudaDeviceGetAttribute": "cudaError_t cudaDeviceGetAttribute(int*, cudaDeviceAttr, int)",
             "cudaDeviceGetStreamPriorityRange": "cudaError_t cudaDeviceGetStreamPriorityRange(int*, int*, int = 0, unsigned = 0)",
             "cudaLaunchHostFunc": "cudaError_t cudaLaunchHostFunc(cudaStream_t, cudaHostFn_t, void*)",
             "cudaDeviceGetLimit": "cudaError_t cudaDeviceGetLimit(size_t*, cudaLimit)",
             "cudaDeviceSetLimit": "cudaError_t cudaDeviceSetLimit(cudaLimit, size_t)",
             "cudaStreamCreateWithPriority": "cudaError_t cudaStreamCreateWithPriority(cudaStream_t*, unsigned, int)",
             "cudaDeviceGetP2PAttribute": "cudaError_t cudaDeviceGetP2PAttribute(int*, cudaP2PAttr, int, int)"}
    for n in sorted(called):
        if n in typed:
            continue
        out.append(f"static inline cudaError_t {n}(...) {{ return cudaSuccess; }}")
    for sig in typed.values():
        out.append(f"static inline {sig} {{ return cudaSuccess; }}" if not sig.startswith("const char*")
                   else f"static inline {sig} {{ return \"stub\"; }}")
    (dst / "cuda_runtime.h").write_text("\n".join(out) + "\n", encoding="utf-8")
    (dst / "cuda_runtime_api.h").write_text('#pragma once\n#include "cuda_runtime.h"\n', encoding="utf-8")
    (dst / "cuda.h").write_text(DRIVER_HEADER, encoding="utf-8")
    (dst / "cuda_fp16.h").write_text('''#pragma once
#include "cuda_runtime.h"
struct __half { float v = 0; };
struct __half2 { __half x, y; };
struct __nv_bfloat16 { float v = 0; };
struct __nv_bfloat162 { __nv_bfloat16 x, y; };
static inline __half __float2half(float f) { return __half{f}; }
static inline float __half2float(__half h) { return h.v; }
static inline __nv_bfloat16 __float2bfloat16(float f) { return __nv_bfloat16{f}; }
static inline float __bfloat162float(__nv_bfloat16 h) { return h.v; }
''', encoding="utf-8")


def run(src: Path, cfg_name: str, cfg: dict, shim: Path, geo_dir: Path) -> tuple[bool, str]:
    cmd = [CXX, "-fsyntax-only", "-std=c++20",
           "-I" + str(shim), "-I" + str(ENGINE / "include"), "-I" + str(ENGINE / "src"), "-I" + str(ENGINE / "src" / "program")]
    for d in COMMON_DEFINES + cfg["defines"]:
        cmd.append("-D" + d)
    if cfg["geometry_include"]:
        cmd.append("-I" + str(geo_dir))
    r = subprocess.run(cmd + [str(src)], capture_output=True, text=True)
    errs = [ln for ln in r.stderr.splitlines() if " error: " in ln or ": error:" in ln or ln.startswith("fatal error:")]
    if r.returncode == 0 and not errs:
        return True, ""
    hint = ""
    missing = sorted({m for ln in errs for m in re.findall(r"'\b(?:cuda|cu)[A-Za-z0-9_]+\b'", ln)})
    if any("not declared" in ln or "not a type" in ln or "was not declared" in ln for ln in errs) and missing:
        hint = ("\n   (this tool's stand-in headers may be missing one of: " + ", ".join(missing[:8])
                + " - a CUDA name the scan did not classify.  Add it to NON_ENUM / ENUM_GROUPS here.)")
    return False, "\n".join(errs[:12]) + hint


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="check one source file (a path relative to engine/)")
    ap.add_argument("--config", default="", help="flash_next or q4_lite (default: both)")
    args = ap.parse_args()
    if not CXX:
        print("SKIPPED: no C++ compiler (set CXX).  This screen needs g++ or c++, not a CUDA toolkit.")
        return 77
    sources = [Path(args.only)] if args.only else [ENGINE / s for s in SOURCES]
    for s in sources:
        if not s.is_file():
            print(f"SKIPPED: {s} is not here")
            return 77
    configs = [args.config] if args.config else list(CONFIGS)
    for c in configs:
        if c not in CONFIGS:
            print(f"unknown configuration {c} (have: {', '.join(CONFIGS)})")
            return 2
    with tempfile.TemporaryDirectory() as td:
        shim = Path(td) / "cuda_stand_in"
        shim.mkdir()
        geo = Path(td) / "geometry"
        (geo / "strata" / "core").mkdir(parents=True)
        write_headers(shim, sources)
        fails = 0
        for name in configs:
            cfg = CONFIGS[name]
            if cfg["geometry_include"]:
                header = ENGINE / "include" / "strata" / "core" / cfg["geometry_include"]
                if not header.is_file():
                    print(f"SKIPPED: the {name} configuration needs {header}")
                    return 77
                (geo / "strata" / "core" / "geometry_selected.hpp").write_text(
                    '#pragma once\n#include "' + str(header) + '"\n', encoding="utf-8")
            print(f"--- configuration {name} ({', '.join(cfg['defines']) or 'no geometry flag'}) ---")
            for src in sources:
                ok, errs = run(src, name, cfg, shim, geo)
                rel = src.relative_to(ENGINE) if str(src).startswith(str(ENGINE)) else src
                print(f"  {'ok  ' if ok else 'FAIL'}  {rel}")
                if not ok:
                    fails += 1
                    print("   " + errs.replace("\n", "\n   "))
        if fails:
            print(f"\ncheck_cuda_source_syntax: {fails} source/configuration pair(s) did not compile")
            print("(a stand-in header, no CUDA toolkit, -fsyntax-only: the syntax half of a real build - see this file's header)")
            return 1
    total = len(sources) * len(configs)
    print(f"\ncheck_cuda_source_syntax: {total} compilations of the engine's host sources, all clean")
    print("not a CUDA build: no kernel compiled, no sm_87 code, no allocation, nothing about behaviour - see this file's header")
    return 0


if __name__ == "__main__":
    sys.exit(main())
