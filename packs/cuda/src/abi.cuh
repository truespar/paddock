// abi.cuh (formerly 01_abi.cuh) - CUDA/toolkit includes, PD_EXPORT, pack ABI structs (PackInfo / KernelTableV1 types)
// Textually-included segment of the single pack translation unit.
// Not standalone-compilable: include order is defined by ../pack.cu.
// Paddock CUDA kernel pack. Arch-agnostic CUDA C - build.ps1 emits a multi-arch
// fatbin (Ampere/Ada/Hopper/Blackwell); nothing here assumes a specific SM. Shared
// use stays < 48 KB/block (the guaranteed minimum on every arch), and occupancy is
// requested via the max-shared carveout preference, which adapts to each arch's
// capacity - do not hardcode per-SM sizes (they differ: sm_80 164 KB, sm_86/89
// 100 KB, sm_90 227 KB, sm_120 ...).
//
// All kernels in-house per the kernel policy: the
// LUT constants and bit patterns below are the GGUF/OCP format spec (verified
// against ggml source), not borrowed kernel code. Packs export C
// launchers; the engine owns streams and device memory - packs never allocate,
// never sync, never create streams.
//
// Build: see build.ps1 (nvcc --shared, requires MSVC env) on Windows, or
//   nvcc -O3 -gencode=arch=compute_XX,code=sm_XX -Xcompiler -fPIC --shared
// on Linux (produces a .so; the engine loads either).

#include <cuda.h>  // CUtensorMap types only - encode fn comes via
                   // cudaGetDriverEntryPoint, no libcuda link needed
#include "dev_state.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <mma.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

// Exported C launcher visibility: MSVC dllexport on Windows, default ELF
// visibility elsewhere (gcc/clang host compilers reject __declspec).
//
// EXCEPT in the static build (PD_STATIC, set by build.{ps1,sh} -Static), where
// exporting is not merely pointless but harmful. A shared pack has to publish
// these names - that is how the loader finds them. An archive does not: the
// linker resolves them at build time, by address. Leaving the attribute on
// republishes every launcher from paddock-runner.exe's own export table, and
// they are not neutral names - pd_attn_*, pd_*_gemm, pd_moe_*, pd_q8_0_*,
// pd_whisper_* hand a reader an operation-level map of the GPU surface and
// stable entry points to disassemble from. The first static build published
// 430 named exports this way.
//
// Nothing needs a name in this configuration, so nothing gets one.
#if defined(PD_STATIC)
#define PD_EXPORT extern "C"
#elif defined(_WIN32)
#define PD_EXPORT extern "C" __declspec(dllexport)
#else
#define PD_EXPORT extern "C" __attribute__((visibility("default")))
#endif

// Env reads for election/kill switches - pd_env, never getenv. On Windows
// this DLL links the STATIC CRT (nvcc /MT default; dumpbin shows KERNEL32
// only), whose env is a private snapshot taken at DLL load: every default
// the ENGINE elects at model load (SetEnvironmentVariable via Rust set_var)
// is invisible to getenv here, permanently. How it surfaced: the engine
// elected the DNC RS route while this side read nothing and refused with
// 801 on every >=128-row qwen35 prefill span - and every env-gated arm had
// silently been running its fallback on Windows since the elections began.
// GetEnvironmentVariableA reads the live process environment. The ring of
// per-thread buffers keeps pointers stable across the multi-read gate
// expressions (launchers latch results into function-local statics anyway);
// flag values are short - anything over the buffer reads as unset.
#if defined(_WIN32)
extern "C" __declspec(dllimport) unsigned long __stdcall GetEnvironmentVariableA(
    const char* name, char* buffer, unsigned long size);
static inline const char* pd_env(const char* name) {
    static thread_local char bufs[16][128];
    static thread_local unsigned slot = 0;
    char* b = bufs[slot++ & 15u];
    const unsigned long n = GetEnvironmentVariableA(name, b, 128ul);
    return (n == 0ul || n >= 128ul) ? nullptr : b;
}
#else
static inline const char* pd_env(const char* name) { return getenv(name); }
#endif

// Truthy election/kill read: set, non-empty, and not "0". The engine now
// FILLS some of these as tuned defaults (envset::set_env), so "the env always
// wins, FOO=0 reverts" needs a spelled opt-out - bare presence can't say off.
// Rust-side twin: envset::env_on.
static inline bool pd_env_on(const char* name) {
    const char* v = pd_env(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

// Host: can `fn` launch with `dyn` bytes of dynamic shared memory on this
// device? The opt-in cap bounds STATIC + dynamic, and a kernel's static
// arrays (its own and its inlined helpers') are invisible at the call site,
// so a guard on `dyn` alone admits a launch the driver refuses: pf7rp's
// 100,608 dynamic + 1,024 static bytes against GB10's 101,376 failed every
// hd256 fp8 prefill with cudaErrorInvalidValue (the attribute set had failed
// unchecked). Raises the kernel's dynamic limit when it fits; false = take
// the next arm. It never leaves a failed call of its own behind: a refused
// query or attribute set stays in the thread's last-error slot, and the next
// pd_launch_status (cudaGetLastError) reports it against whatever launch
// comes after - an arm that launched fine - so it consumes what it caused.
// Static here is what the IMAGE carries, not what the source declares: in
// the sm_120a/121a images every kernel's static section is aligned to 1 KB
// (a sibling's `extern __shared__ __align__(1024)` buffer sets it for the
// whole translation unit), so a 64-byte array reports 1,024 there.
// Lives in abi.cuh so every segment's launcher can guard with it.
static inline bool pd_smem_fits(const void* fn, uint32_t dyn) {
    int dev = 0, cap = 0;
    cudaFuncAttributes a;
    if (cudaGetDevice(&dev) != cudaSuccess
        || cudaDeviceGetAttribute(&cap, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev)
               != cudaSuccess
        || cudaFuncGetAttributes(&a, fn) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (a.sharedSizeBytes + (size_t)dyn > (size_t)cap) return false;
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn)
        != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}
// (No PD_BS_HOST guard: the launch guards call this on every build, and a
// single-arch pack - which defines no PD_BS_HOST - failed to compile with it
// hidden. It needs nothing but the CUDA runtime.)

// Host half of PD_BS_OK: does the RUNNING device have the block-scale
// (sm_120a feature-target) kernel bodies in this pack? The device gate is
// `__CUDA_ARCH__ >= 1200 && __CUDA_ARCH_FEAT_SM120_ALL`, which only the
// sm_120a pass satisfies - so the answer is an exact cc 12.0 match, never
// a major-only test. Every host election of a BS-bodied arm (the table
// resolution in exports.cuh, the lin kt3/ktz family, the nv4 tile arm)
// reads this one function, so the rule cannot drift per launcher again.
//
// Probed 2026-09-07 on a DGX Spark (GB10, cc 12.1, plain sm_121 SASS in
// the fatbin): the table resolution already matched exactly, but the kt3
// election in f8_lin.cuh tested `cma == 12` alone, elected kt3, and every
// tile-linear fp8 prefill GEMM launched a stub body - no fault, no error,
// untouched output planes, garbage logits from the first token. A minor
// revision must fall back to the portable arm, not no-op.
//
// The widening (same day): build.sh adds the sm_121a feature target beside
// plain sm_121 and defines PD_BS_SM121, PD_BS_OK accepts
// __CUDA_ARCH_FEAT_SM121_ALL, and 12.1 answers true here only under that
// define - a pack built without 121a keeps GB10 on the portable arms. The
// fatbin picks the most specific image (probed: sm_120a does not load on
// 12.1 at all; sm_121a does, with its feature macro), so the bodies the
// host elects are the bodies the device runs.
// Host half of the e4m3 gates (PD_F8W8_OK and the like): is the RUNNING
// device cc 8.9 or newer, where e4m3 converts and e4m3 x e4m3 mma.sync have
// bodies? The table resolution NULLs those families below 8.9, but only in a
// PD_BS_HOST pack; a single-arch Ampere pack exports them with empty bodies,
// so their launchers decline (-1) through this too - an empty kernel is a
// silent no-op, a decline is an error the engine sees.
static inline bool pd_dev_cc89() {
    static const bool v = [] {
        int dev = 0, cma = 0, cmi = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&cma, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&cmi, cudaDevAttrComputeCapabilityMinor, dev);
        return cma > 8 || (cma == 8 && cmi >= 9);
    }();
    return v;
}

static inline bool pd_dev_bs_sass() {
    static const bool v = [] {
        int dev = 0, cma = 0, cmi = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&cma, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&cmi, cudaDevAttrComputeCapabilityMinor, dev);
#ifdef PD_BS_SM121
        if (cma == 12 && cmi == 1) return true;
#endif
        return cma == 12 && cmi == 0;
    }();
    return v;
}

namespace wmma = nvcuda::wmma;

// Configurable KV cache element type for the (unified) batched attention path.
// fp16 is the greedy-exact default; fp8 E4M3 (1 byte) is an opt-in throughput/
// memory mode (lossy - 3 mantissa bits - but valuable on fp8-hardware arches).
// The batched kernels are templated on the element type; the launcher picks the
// instantiation from a kv_dtype flag. load/store are overloaded per type.
#define PD_KV_FP16 0u
#define PD_KV_FP8_E4M3 1u
__device__ __forceinline__ float pd_kv_load(__half x) { return __half2float(x); }
__device__ __forceinline__ float pd_kv_load(__nv_fp8_e4m3 x) { return float(x); }
// 4-wide KV loads for the tiled attention staging: one 8 B (f16) / 4 B (fp8)
// transaction per thread instead of four scalar loads - scalar 2 B loads use
// only half of every 32 B sector and cap the stage at ~granularity/2. Caller
// guarantees 4-element alignment (head_dim is a multiple of 32).
__device__ __forceinline__ float4 pd_kv_load4(const __half* p) {
    uint2 raw = *reinterpret_cast<const uint2*>(p);
    __half2 h01 = *reinterpret_cast<const __half2*>(&raw.x);
    __half2 h23 = *reinterpret_cast<const __half2*>(&raw.y);
    float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
    return make_float4(f01.x, f01.y, f23.x, f23.y);
}
__device__ __forceinline__ float4 pd_kv_load4(const __nv_fp8_e4m3* p) {
    unsigned int raw = *reinterpret_cast<const unsigned int*>(p);
    const __nv_fp8_e4m3* b = reinterpret_cast<const __nv_fp8_e4m3*>(&raw);
    return make_float4(float(b[0]), float(b[1]), float(b[2]), float(b[3]));
}
__device__ __forceinline__ void pd_kv_store(__half* p, float f) { *p = __float2half(f); }
__device__ __forceinline__ void pd_kv_store(__nv_fp8_e4m3* p, float f) { *p = __nv_fp8_e4m3(f); }

// DeltaNet recurrent-state storage class (PADDOCK_DN_STATE_BF16): kernels
// compute f32 always; ST = float (exact, the default) or __nv_bfloat16 (half
// the state DRAM; the per-step round COMPOUNDS through the recurrence - a
// long-context-PPL-gated quality trade). Element indices are dtype-agnostic;
// only the byte stride shrinks. 4-elem group ops stay one memory transaction
// (16B f32 / 8B bf16); callers guarantee 4-element alignment.
__device__ __forceinline__ float pd_dns_ld(const float* p) { return *p; }
__device__ __forceinline__ float pd_dns_ld(const __nv_bfloat16* p) {
    return __bfloat162float(*p);
}
__device__ __forceinline__ void pd_dns_st(float* p, float v) { *p = v; }
__device__ __forceinline__ void pd_dns_st(__nv_bfloat16* p, float v) {
    *p = __float2bfloat16(v);
}
__device__ __forceinline__ float4 pd_dns_ld4(const float* p) {
    return *reinterpret_cast<const float4*>(p);
}
__device__ __forceinline__ float4 pd_dns_ld4(const __nv_bfloat16* p) {
    const uint2 r = *reinterpret_cast<const uint2*>(p);
    const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&r.x);
    const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&r.y);
    return make_float4(__bfloat162float(lo.x), __bfloat162float(lo.y),
                       __bfloat162float(hi.x), __bfloat162float(hi.y));
}
__device__ __forceinline__ void pd_dns_st4(float* p, float4 v) {
    *reinterpret_cast<float4*>(p) = v;
}
__device__ __forceinline__ void pd_dns_st4(__nv_bfloat16* p, float4 v) {
    uint2 r;
    *reinterpret_cast<__nv_bfloat162*>(&r.x) = __floats2bfloat162_rn(v.x, v.y);
    *reinterpret_cast<__nv_bfloat162*>(&r.y) = __floats2bfloat162_rn(v.z, v.w);
    *reinterpret_cast<uint2*>(p) = r;
}
// f16 state twin: same 2 bytes as bf16 (identical DRAM halving)
// with 10 mantissa bits instead of 7 - 8x finer per-step rounding against the
// depth-compounding that put bf16 2-4x outside the DN PPL band.
// Range is safe for the delta rule's bounded states (k is
// L2-normalized, decay < 1, |S| ~ O(|v|) << 65504). PPL-gated like every
// state-class change.
__device__ __forceinline__ float pd_dns_ld(const __half* p) {
    return __half2float(*p);
}
__device__ __forceinline__ void pd_dns_st(__half* p, float v) {
    *p = __float2half_rn(v);
}
__device__ __forceinline__ float4 pd_dns_ld4(const __half* p) {
    const uint2 r = *reinterpret_cast<const uint2*>(p);
    const __half2 lo = *reinterpret_cast<const __half2*>(&r.x);
    const __half2 hi = *reinterpret_cast<const __half2*>(&r.y);
    return make_float4(__half2float(lo.x), __half2float(lo.y),
                       __half2float(hi.x), __half2float(hi.y));
}
__device__ __forceinline__ void pd_dns_st4(__half* p, float4 v) {
    uint2 r;
    *reinterpret_cast<__half2*>(&r.x) = __floats2half2_rn(v.x, v.y);
    *reinterpret_cast<__half2*>(&r.y) = __floats2half2_rn(v.z, v.w);
    *reinterpret_cast<uint2*>(p) = r;
}
// e4m3 state quarter-width twin (fp8 door): 3 mantissa bits - the
// granularity scaling that separated f16 (+0.09%) from bf16 (+1.47%) predicts
// this fails the PPL band, but the door gets probed with numbers, not
// extrapolation. Conversions saturate to +-448 (the fp8 ctor is SATFINITE) so
// range overflow degrades instead of poisoning with inf/NaN.
__device__ __forceinline__ float pd_dns_ld(const __nv_fp8_e4m3* p) {
    return float(*p);
}
__device__ __forceinline__ void pd_dns_st(__nv_fp8_e4m3* p, float v) {
    *p = __nv_fp8_e4m3(v);
}
__device__ __forceinline__ float4 pd_dns_ld4(const __nv_fp8_e4m3* p) {
    const uint32_t r = *reinterpret_cast<const uint32_t*>(p);
    const __nv_fp8_e4m3* b = reinterpret_cast<const __nv_fp8_e4m3*>(&r);
    return make_float4(float(b[0]), float(b[1]), float(b[2]), float(b[3]));
}
__device__ __forceinline__ void pd_dns_st4(__nv_fp8_e4m3* p, float4 v) {
    uint32_t r;
    __nv_fp8_e4m3* b = reinterpret_cast<__nv_fp8_e4m3*>(&r);
    b[0] = __nv_fp8_e4m3(v.x);
    b[1] = __nv_fp8_e4m3(v.y);
    b[2] = __nv_fp8_e4m3(v.z);
    b[3] = __nv_fp8_e4m3(v.w);
    *reinterpret_cast<uint32_t*>(p) = r;
}
static inline bool pd_dns_bf16_env() { return pd_env("PADDOCK_DN_STATE_BF16") != nullptr; }
// State storage class: 0 = f32 (exact), 1 = bf16 (probe-only, falsified),
// 2 = f16, 3 = e4m3 (probe-only). PADDOCK_DN_STATE_F16 is VALUE-aware: "0"
// pins f32, any other value elects f16 - the qwen35 engine sets =1 as its
// model default (gates: PPL +0.09% prefix=1 / -0.07% prefix=1024,
// coherence 32/32); models that have not gated the class simply
// never set the env and stay f32. Probe precedence: F8 > F16 > BF16.
// Launchers that SWITCH kernels use this; route-gates that only need "state
// is not raw f32" use pd_dns_nonf32_env so a new narrow class can never
// slip past. Every switch site must name class 3 explicitly - falling to an
// else-float arm with a 1-byte state buffer is silent corruption.
static inline int pd_dns_state_class() {
    const char* f8 = pd_env("PADDOCK_DN_STATE_F8");
    if (f8 && atoi(f8) != 0) return 3;
    const char* f16 = pd_env("PADDOCK_DN_STATE_F16");
    if (f16 && atoi(f16) != 0) return 2;
    return pd_dns_bf16_env() ? 1 : 0;
}
static inline bool pd_dns_nonf32_env() { return pd_dns_state_class() != 0; }
// streaming (evict-first) twins for the per-tick single-use state walk: the
// recurrent state is read once and rewritten once per tick, but its ~100MB/
// layer of dirty L2 lines writeback into the next GEMMs' read streams
// (measured: gu 130.3us clean -> 171.6 after an emulated state
// stream). ld/st.global.cs keeps the state out of the
// dirty set. Same values, cache-op only - bit-identical by construction.
__device__ __forceinline__ float4 pd_dns_ld4_cs(const float* p) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ float4 pd_dns_ld4_cs(const __nv_bfloat16* p) {
    uint2 r;
    asm volatile("ld.global.cs.v2.b32 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y) : "l"(p));
    const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&r.x);
    const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&r.y);
    return make_float4(__bfloat162float(lo.x), __bfloat162float(lo.y),
                       __bfloat162float(hi.x), __bfloat162float(hi.y));
}
__device__ __forceinline__ void pd_dns_st4_cs(float* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ void pd_dns_st4_cs(__nv_bfloat16* p, float4 v) {
    uint2 r;
    *reinterpret_cast<__nv_bfloat162*>(&r.x) = __floats2bfloat162_rn(v.x, v.y);
    *reinterpret_cast<__nv_bfloat162*>(&r.y) = __floats2bfloat162_rn(v.z, v.w);
    asm volatile("st.global.cs.v2.b32 [%0], {%1,%2};"
                 :: "l"(p), "r"(r.x), "r"(r.y) : "memory");
}
__device__ __forceinline__ float4 pd_dns_ld4_cs(const __half* p) {
    uint2 r;
    asm volatile("ld.global.cs.v2.b32 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y) : "l"(p));
    const __half2 lo = *reinterpret_cast<const __half2*>(&r.x);
    const __half2 hi = *reinterpret_cast<const __half2*>(&r.y);
    return make_float4(__half2float(lo.x), __half2float(lo.y),
                       __half2float(hi.x), __half2float(hi.y));
}
__device__ __forceinline__ void pd_dns_st4_cs(__half* p, float4 v) {
    uint2 r;
    *reinterpret_cast<__half2*>(&r.x) = __floats2half2_rn(v.x, v.y);
    *reinterpret_cast<__half2*>(&r.y) = __floats2half2_rn(v.z, v.w);
    asm volatile("st.global.cs.v2.b32 [%0], {%1,%2};"
                 :: "l"(p), "r"(r.x), "r"(r.y) : "memory");
}
__device__ __forceinline__ float4 pd_dns_ld4_cs(const __nv_fp8_e4m3* p) {
    uint32_t r;
    asm volatile("ld.global.cs.b32 %0, [%1];" : "=r"(r) : "l"(p));
    const __nv_fp8_e4m3* b = reinterpret_cast<const __nv_fp8_e4m3*>(&r);
    return make_float4(float(b[0]), float(b[1]), float(b[2]), float(b[3]));
}
__device__ __forceinline__ void pd_dns_st4_cs(__nv_fp8_e4m3* p, float4 v) {
    uint32_t r;
    __nv_fp8_e4m3* b = reinterpret_cast<__nv_fp8_e4m3*>(&r);
    b[0] = __nv_fp8_e4m3(v.x);
    b[1] = __nv_fp8_e4m3(v.y);
    b[2] = __nv_fp8_e4m3(v.z);
    b[3] = __nv_fp8_e4m3(v.w);
    asm volatile("st.global.cs.b32 [%0], %1;" :: "l"(p), "r"(r) : "memory");
}

// ---------------------------------------------------------------- ABI structs
// Layouts mirror crates/paddock-kernels/src/abi.rs exactly. The Rust layout
// tests are the tripwire; change either side only with an ABI version bump.

extern "C" {

struct PackInfo {
    uint32_t magic;
    uint32_t abi_version;
    uint8_t  arch[16];
    uint32_t pack_version[3];
};

struct KernelTableV1 {
    uint32_t size;
    uint32_t reserved;
    int (*mxfp4_dequant_f32)(const void*, void*, uint64_t, void*);
    int (*q8_0_dequant_f32)(const void*, void*, uint64_t, void*);
    int (*rmsnorm_f32)(const void*, const void*, void*, uint32_t, float, void*);
    int (*rope_yarn_f32)(void*, uint32_t, uint32_t, uint32_t, float, float, float, float, float, float, void*);
    int (*softmax_sink_f32)(void*, uint32_t, float, void*);
    int (*swiglu_oai_f32)(void*, const void*, uint32_t, float, float, void*);
    int (*add_inplace_f32)(void*, const void*, uint32_t, void*);
    int (*scale_add_f32)(void*, const void*, float, uint32_t, void*);
    int (*attn_decode_f32)(const void*, const void*, const void*, const void*, void*,
                           uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, void*);
    int (*moe_topk)(const void*, uint32_t, uint32_t, void*, void*, void*);
    int (*mxfp4_gemv_indexed)(const void*, const void*, const void*, uint32_t,
                              const void*, void*, uint32_t, uint32_t, void*);
    int (*scale_add_dev)(void*, const void*, const void*, uint32_t, uint32_t, void*);
    int (*q8_0_gemv)(const void*, const void*, const void*, void*, uint32_t, uint32_t, void*);
    int (*attn_decode_partial)(const void*, const void*, const void*, void*, void*,
                               uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                               uint32_t, float, void*);
    int (*attn_decode_combine)(const void*, const void*, const void*, void*,
                               uint32_t, uint32_t, uint32_t, void*);
    int (*mxfp4_moe_gate_up)(const void*, const void*, const void*, const void*, const void*,
                             const void*, const void*, const void*, void*, uint32_t, uint32_t,
                             uint32_t, float, float, void*);
    int (*mxfp4_moe_down)(const void*, const void*, const void*, const void*, const void*,
                          const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    int (*q8_0_gemm)(const void*, const void*, const void*, void*,
                     uint32_t, uint32_t, uint32_t, void*);
    int (*quantize_q8)(const void*, void*, void*, uint32_t, void*);
    int (*q8_0_gemv_dp4a)(const void*, const void*, const void*, const void*,
                          void*, uint32_t, uint32_t, void*);
    int (*mxfp4_gemv_indexed_dp4a)(const void*, const void*, const void*, uint32_t,
                                   const void*, const void*, void*, uint32_t, uint32_t, void*);
    int (*mxfp4_moe_gate_up_dp4a)(const void*, const void*, const void*, const void*, const void*,
                                  const void*, const void*, const void*, const void*, void*,
                                  uint32_t, uint32_t, uint32_t, float, float, void*);
    int (*mxfp4_moe_down_dp4a)(const void*, const void*, const void*, const void*, const void*,
                               const void*, const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    int (*attn_decode_batch)(const void*, const void*, const void*, const void*, void*,
                             const void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t,
                             uint32_t, uint32_t, uint32_t, float, uint32_t, void*);
    int (*rmsnorm_batch)(const void*, const void*, void*, uint32_t, float, uint32_t, void*);
    int (*rope_yarn_batch)(void*, const void*, uint32_t, uint32_t, float, float, float, float,
                           float, float, uint32_t, void*);
    int (*kv_append_batch)(const void*, void*, const void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*mxfp4_moe_gate_up_batch)(const void*, const void*, const void*, const void*,
                                   const void*, const void*, void*, uint32_t, uint32_t,
                                   uint32_t, uint32_t, float, float, void*);
    int (*mxfp4_moe_down_batch)(const void*, const void*, const void*, const void*,
                                const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*moe_topk_batch)(const void*, const void*, uint32_t, uint32_t, void*, void*, uint32_t, void*);
    int (*moe_slot_map)(const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    int (*mxfp4_moe_gate_up_grouped)(const void*, const void*, const void*, const void*, const void*,
                                     const void*, const void*, const void*, void*, uint32_t,
                                     uint32_t, uint32_t, uint32_t, uint32_t, float, float, void*);
    int (*mxfp4_moe_down_grouped)(const void*, const void*, const void*, const void*, const void*,
                                  const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                  uint32_t, void*);
    int (*mxfp4_moe_gate_up_gemm)(const void*, const void*, const void*, const void*,
                                  const void*, const void*, void*, uint32_t, uint32_t,
                                  uint32_t, uint32_t, uint32_t, float, float, void*);
    int (*moe_align)(const void*, void*, void*, void*, uint32_t, uint32_t, uint32_t,
                     uint32_t, void*);
    int (*mxfp4_moe_gate_up_gemm_sorted)(const void*, const void*, const void*, const void*,
                                         const void*, const void*, const void*, const void*,
                                         const void*, void*, uint32_t, uint32_t, uint32_t, float,
                                         float, uint32_t, void*);
    int (*mxfp4_moe_down_gemm_sorted)(const void*, const void*, const void*, const void*,
                                      const void*, const void*, const void*, const void*, void*,
                                      uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*mxfp4_repack)(const void*, void*, void*, uint64_t, void*);
    int (*convert_f32_f16)(const void*, void*, uint64_t, void*);
    int (*attn_decode_batch_partial)(const void*, const void*, const void*, void*, void*,
                                     const void*, const void*, uint32_t, uint32_t, uint32_t,
                                     uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float,
                                     uint32_t, void*);
    int (*attn_decode_batch_combine)(const void*, const void*, const void*, void*,
                                     uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*gated_delta_recurrent)(const void*, const void*, const void*, const void*,
                                 const void*, void*, void*, uint32_t, uint32_t, uint32_t, void*);
    int (*causal_conv1d_silu)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    int (*delta_gate)(const void*, const void*, const void*, const void*, void*, void*,
                      uint32_t, uint32_t, void*);
    int (*gated_rmsnorm)(const void*, const void*, const void*, void*, uint32_t, uint32_t, float, void*);
    int (*deltanet_split_gqa)(const void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*mrope)(void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t,
                 float, float, float, float, float, float,
                 uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*mul_sigmoid)(void*, const void*, uint32_t, void*);
    int (*swiglu)(void*, const void*, uint32_t, void*);
    int (*split_qg)(const void*, void*, void*, uint32_t, uint32_t, uint32_t, void*);
    int (*conv_step)(void*, const void*, const void*, void*, uint32_t, uint32_t, void*);
    int (*q8_0_repack)(const void*, void*, void*, uint64_t, void*);
    int (*q8_0_gemv_repacked)(const void*, const void*, const void*, const void*, void*,
                              uint32_t, uint32_t, void*);
    int (*embed_gather)(const void*, const void*, void*, uint32_t, void*);
    int (*argmax_advance)(const void*, uint32_t, void*, void*, uint32_t, void*, void*,
                          void*, void*, void*, void*);
    int (*q8_0_ffn_gate_up_swiglu)(const void*, const void*, const void*, const void*,
                                   const void*, void*, uint32_t, uint32_t, void*);
    int (*deltanet_alpha_beta_gate)(const void*, const void*, const void*, const void*,
                                    const void*, const void*, const void*, void*, void*,
                                    uint32_t, uint32_t, void*);
    int (*q8_0_gemm_repacked)(const void*, const void*, const void*, const void*, void*,
                              uint32_t, uint32_t, uint32_t, void*);
    int (*embed_gather_batch)(const void*, const void*, void*, uint32_t, uint32_t, void*);
    int (*q8_0_repacked_to_f16)(const void*, const void*, void*, uint64_t, void*);
    int (*gated_delta_recurrent_snap)(const void*, const void*, const void*, const void*,
                                      const void*, void*, void*, void*, uint32_t, uint32_t,
                                      uint32_t, void*);
    int (*q8_0_gemm_repacked_mt)(const void*, const void*, const void*, const void*, void*,
                                 uint32_t, uint32_t, uint32_t, void*);
    int (*q8_0_gemm_mt_dp4a)(const void*, const void*, const void*, const void*, void*,
                             uint32_t, uint32_t, uint32_t, void*);
    int (*layernorm)(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                     float, void*);
    int (*gelu)(void*, uint64_t, void*);
    int (*bias_add)(void*, const void*, uint32_t, uint32_t, void*);
    int (*mrope_vision)(void*, const void*, uint32_t, uint32_t, uint32_t, float, void*);
    int (*vision_attn)(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                       uint32_t, float, void*);
    int (*gated_delta_recurrent_slots)(const void*, const void*, const void*, const void*,
                                       const void*, const void*, void*, void*, uint32_t,
                                       uint32_t, uint32_t, void*);
    int (*conv_step_slots)(void*, const void*, const void*, void*, const void*, uint32_t,
                           uint32_t, uint32_t, void*);
    int (*q8_0_gemv_dp4a_nc)(const void*, const void*, const void*, const void*, void*,
                             uint32_t, uint32_t, uint32_t, void*);
    int (*q8_0_gemm_mt_dp4a_wide)(const void*, const void*, const void*, const void*, void*,
                                  uint32_t, uint32_t, uint32_t, void*);
    int (*deltanet_split_gqa_norm)(const void*, void*, void*, void*, uint32_t, uint32_t,
                                   uint32_t, uint32_t, void*);
    int (*gated_delta_recurrent_v2)(const void*, const void*, const void*, const void*,
                                    const void*, const void*, void*, void*, void*,
                                    uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*argmax_rows)(const void*, void*, uint32_t, uint32_t, void*);
    int (*conv_ext_build_slots)(const void*, const void*, const void*, void*, uint32_t,
                                uint32_t, uint32_t, uint32_t, void*);
    int (*conv_chunk_ext)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t,
                          uint32_t, uint32_t, void*);
    int (*state_restore_slots)(void*, const void*, const void*, const void*, uint32_t,
                               uint32_t, uint32_t, uint32_t, void*);
    int (*conv_commit_slots)(const void*, void*, const void*, const void*, uint32_t,
                             uint32_t, uint32_t, uint32_t, void*);
    int (*bump_rows_u32)(void*, void*, uint32_t, void*);
    int (*q8_0_gemm_mma)(const void*, const void*, const void*, const void*, void*,
                         uint32_t, uint32_t, uint32_t, void*);
    int (*quantize_q8_mmq)(const void*, void*, uint32_t, uint32_t, void*);
    int (*q8_0_gemm_mmq)(const void*, const void*, const void*, void*, void*,
                         uint32_t, uint32_t, uint32_t, void*);
    int (*attn_prefill)(const void*, const void*, const void*, const void*, void*,
                        const void*, const void*, uint32_t, uint32_t, uint32_t,
                        uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t, void*);
    int (*attn_prefill_f16)(const void*, const void*, const void*, const void*, void*,
                            const void*, const void*, uint32_t, uint32_t, uint32_t,
                            uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t, void*);
    int (*quantize_q8_mmq_swiglu)(const void*, const void*, void*, uint32_t, uint32_t, void*);
    int (*add_rmsnorm_quant_mmq)(void*, const void*, const void*, void*, void*,
                                 uint32_t, uint32_t, float, void*);
    int (*gated_delta_chunked)(const void*, const void*, const void*, const void*,
                               const void*, void*, void*, void*, void*, void*, void*,
                               uint32_t, uint32_t, uint32_t, void*);
    int (*mxfp4_moe_gate_up_mmq)(const void*, const void*, const void*, const void*,
                                 const void*, const void*, const void*, const void*,
                                 const void*, const void*, void*, void*, uint32_t,
                                 uint32_t, uint32_t, float, float, float, void*);
    int (*mxfp4_moe_down_mmq)(const void*, const void*, const void*, const void*,
                              const void*, const void*, const void*, const void*,
                              const void*, void*, uint32_t, uint32_t, uint32_t,
                              uint32_t, void*);
    int (*batched_copy)(const void*, uint32_t, void*);
    int (*moe_slot_combine)(const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    int (*mxfp4_moe_gate_up_dp4a_b)(const void*, const void*, const void*, const void*,
                                    const void*, const void*, const void*, const void*,
                                    const void*, void*, uint32_t, uint32_t, uint32_t,
                                    uint32_t, float, float, void*);
    int (*mxfp4_moe_down_dp4a_b)(const void*, const void*, const void*, const void*,
                                 const void*, const void*, const void*, void*, uint32_t,
                                 uint32_t, uint32_t, uint32_t, void*);
    int (*matvec_f32_batch)(const void*, const void*, void*, uint32_t, uint32_t,
                            uint32_t, void*);
    int (*q8_0_gemv_dp4a_nc_b)(const void*, const void*, const void*, const void*,
                               const void*, void*, uint32_t, uint32_t, uint32_t,
                               void*);
    int (*quantize_e4m3)(const void*, void*, void*, uint32_t, void*);
    int (*mxfp4_moe_gate_up_bs)(const void*, const void*, const void*, const void*,
                                const void*, const void*, const void*, const void*,
                                const void*, const void*, void*, void*, uint32_t,
                                uint32_t, uint32_t, uint32_t, float, float, float, void*);
    int (*mxfp4_moe_down_bs)(const void*, const void*, const void*, const void*,
                             const void*, const void*, const void*, const void*,
                             const void*, void*, uint32_t, uint32_t, uint32_t,
                             uint32_t, uint32_t, void*);
    int (*q8_0_gemm_mma_ks)(const void*, const void*, const void*, const void*,
                            void*, void*, uint32_t, uint32_t, uint32_t, void*);
    int (*q8_0_moe_gate_up_dp4a)(const void*, const void*, const void*, const void*,
                                 const void*, const void*, const void*, void*, uint32_t,
                                 uint32_t, uint32_t, uint32_t, void*);
    int (*q8_0_moe_down_dp4a)(const void*, const void*, const void*, const void*,
                              const void*, const void*, void*, uint32_t, uint32_t,
                              uint32_t, uint32_t, void*);
    int (*shexp_gate_add)(void*, const void*, const void*, const void*, uint32_t,
                          uint32_t, uint32_t, void*);
    int (*q8_0_moe_gate_up_sorted)(const void*, const void*, const void*, const void*,
                                   const void*, const void*, const void*, const void*,
                                   void*, uint32_t, uint32_t, uint32_t, void*);
    int (*q8_0_moe_down_sorted)(const void*, const void*, const void*, const void*,
                                const void*, const void*, const void*, const void*,
                                void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*q8_0_moe_gate_up_mma)(const void*, const void*, const void*, const void*,
                                const void*, const void*, const void*, const void*,
                                void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                void*);
    int (*q8_0_moe_down_mma)(const void*, const void*, const void*, const void*,
                             const void*, const void*, const void*, const void*,
                             void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                             void*);
    int (*add_rmsnorm_batch)(void*, const void*, const void*, void*, uint32_t, float,
                             uint32_t, void*);
    int (*q8_0_gemm_mmq_hi)(const void*, const void*, const void*, void*,
                            uint32_t, uint32_t, uint32_t, void*);
    int (*q8_0_gemm_mmq_pipe)(const void*, const void*, const void*, const void*,
                              void*, uint32_t, uint32_t, uint32_t, void*);
    int (*attn_prefill_batch)(const void*, const void*, const void*, const void*, void*,
                              const void*, const void*, const void*, const void*, uint32_t,
                              uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                              uint32_t, float, uint32_t, void*);
    int (*q8_0_to_mxfp4)(const void*, const void*, void*, void*, uint64_t, void*);
    int (*mxfp4_gemm_bs)(const void*, const void*, const void*, const void*, void*,
                         uint32_t, uint32_t, uint32_t, void*);
    int (*quantize_e4m3_swiglu)(const void*, const void*, void*, void*, uint32_t, void*);
    int (*q8_0_to_fp4p)(const void*, const void*, void*, void*, uint64_t, void*);
    int (*quantize_e2m1)(const void*, void*, void*, uint32_t, void*);
    int (*quantize_e2m1_swiglu)(const void*, const void*, void*, void*, uint32_t, void*);
    int (*mxfp4_gemm_f4)(const void*, const void*, const void*, const void*, void*,
                         uint32_t, uint32_t, uint32_t, void*);
    int (*q8_0_to_nvf4)(const void*, const void*, void*, void*, uint64_t, void*);
    int (*quantize_nvf4)(const void*, void*, void*, uint32_t, void*);
    int (*quantize_nvf4_swiglu)(const void*, const void*, void*, void*, uint32_t, void*);
    int (*mxfp4_gemm_nv4)(const void*, const void*, const void*, const void*, void*,
                          uint32_t, uint32_t, uint32_t, void*);
    int (*q8_0_to_nvf4_rot)(const void*, const void*, void*, void*, uint64_t, void*);
    int (*quantize_nvf4_rot)(const void*, void*, void*, uint32_t, void*);
    int (*mxfp4_gemm_bs_gu)(const void*, const void*, const void*, const void*,
                            const void*, const void*, void*, void*, uint32_t,
                            uint32_t, uint32_t, void*);
    int (*col_absmax)(const void*, void*, uint32_t, uint32_t, void*);
    int (*q8_0_col_absmax)(const void*, const void*, void*, uint32_t, uint32_t, void*);
    int (*quantize_nvf4_smooth)(const void*, const void*, void*, void*, uint32_t,
                                uint32_t, void*);
    int (*q8_0_to_nvf4_smooth)(const void*, const void*, const void*, void*, void*,
                               uint64_t, uint32_t, void*);
    int (*quantize_nvf4_swiglu_smooth)(const void*, const void*, const void*, void*,
                                       void*, uint32_t, uint32_t, void*);
    int (*quantize_e4m3_smooth)(const void*, const void*, void*, void*, uint32_t,
                                uint32_t, void*);
    int (*quantize_e4m3_swiglu_smooth)(const void*, const void*, const void*, void*,
                                       void*, uint32_t, uint32_t, void*);
    int (*q8_0_to_mxfp4_smooth)(const void*, const void*, const void*, void*, void*,
                                uint64_t, uint32_t, void*);
    int (*attn_prefill_batch_f16)(const void*, const void*, const void*, const void*,
                                  void*, const void*, const void*, const void*,
                                  const void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                  uint32_t, uint32_t, uint32_t, uint32_t, float,
                                  uint32_t, void*);
    int (*q_norm_rope)(const void*, const void*, void*, const void*, uint32_t,
                       uint32_t, float, float, float, float, float, float, float,
                       uint32_t, void*);
    int (*k_norm_rope_append)(const void*, const void*, void*, const void*,
                              const void*, uint32_t, uint32_t, uint32_t, float,
                              float, float, float, float, float, float, uint32_t,
                              uint32_t, void*);
    int (*q8_0_to_f8w)(const void*, const void*, void*, void*, uint64_t, void*);
    int (*f8_gemm_w8)(const void*, const void*, const void*, const void*, void*,
                      uint32_t, uint32_t, uint32_t, void*);
    int (*qkv_norm_rope_append)(const void*, const void*, const void*, void*, void*,
                                void*, const void*, const void*, uint32_t, uint32_t,
                                uint32_t, uint32_t, float, float, float, float,
                                float, float, float, uint32_t, uint32_t, void*);
    int (*q8_0_gemm_mmq_pipe64)(const void*, const void*, const void*, void*,
                                uint32_t, uint32_t, uint32_t, void*);
    int (*q8_0_gemm_mmq_pipe_sk)(const void*, const void*, const void*, void*, void*,
                                 uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*sample_rows)(const void*, const void*, void*, uint32_t, uint32_t, void*);
    int (*q8_0_gemm_mt_dp4a_b)(const void*, const void*, const void*, const void*,
                               const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    int (*q8_0_gemm_mma_ks_b)(const void*, const void*, const void*, const void*,
                              const void*, void*, void*, uint32_t, uint32_t, uint32_t,
                              void*);
    int (*q8_0_gemm_mmq_b)(const void*, const void*, const void*, const void*, void*,
                           void*, uint32_t, uint32_t, uint32_t, void*);
    int (*mxfp4_moe_down_bs_res)(const void*, const void*, const void*, const void*,
                                 const void*, const void*, const void*, const void*,
                                 const void*, void*, void*, void*, uint32_t, uint32_t,
                                 uint32_t, uint32_t, uint32_t, void*);
    int (*moe_align_bm)(const void*, void*, void*, void*, uint32_t, uint32_t,
                        uint32_t, uint32_t, uint32_t, void*);
    int (*mxfp4_moe_gate_up_bs64)(const void*, const void*, const void*, const void*,
                                  const void*, const void*, const void*, const void*,
                                  const void*, const void*, void*, void*, uint32_t,
                                  uint32_t, uint32_t, uint32_t, float, float, float, void*);
    int (*mxfp4_moe_down_bs64)(const void*, const void*, const void*, const void*,
                               const void*, const void*, const void*, const void*,
                               const void*, void*, uint32_t, uint32_t, uint32_t,
                               uint32_t, uint32_t, void*);
    int (*qkv_rope_append_batch)(const void*, void*, void*, void*, const void*,
                                 const void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                 float, float, float, float, float, float, uint32_t,
                                 uint32_t, void*);
    int (*pipe_advance)(const void*, void*, void*, uint32_t, void*);
    int (*rmsnorm_quant_q8_batch)(const void*, const void*, void*, void*, void*,
                                  uint32_t, float, uint32_t, void*);
    int (*add_rmsnorm_quant_e4m3_batch)(void*, const void*, const void*, void*,
                                        void*, void*, uint32_t, float, uint32_t,
                                        void*);
    int (*q8_0_gemm_mma_ks_qkv_rope)(const void*, const void*, const void*,
                                     const void*, const void*, void*, void*,
                                     void*, void*, const void*, const void*,
                                     uint32_t, uint32_t, uint32_t, uint32_t,
                                     uint32_t, float, float, float, float,
                                     float, float, uint32_t, uint32_t, void*);
    int (*moe_combine_rmsnorm_quant_q8)(void*, const void*, const void*, void*,
                                        void*, void*, uint32_t, uint32_t, float,
                                        uint32_t, void*);
    int (*mxfp4_gu_interleave)(const void*, const void*, void*, uint32_t,
                               uint64_t, void*);
    // Paged KV: decode + append reading a shared block pool [n_blocks, 16,
    // kv_dim] through per-slot block tables (page = 16 tokens). Pure append -
    // no PD_ABI_VERSION bump.
    int (*attn_decode_batch_paged)(const void*, const void*, const void*, const void*, void*,
                                   const void*, const void*, const void*, uint32_t,
                                   uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                   uint32_t, float, uint32_t, void*);
    int (*kv_append_batch_paged)(const void*, void*, const void*, const void*, const void*,
                                 uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // Paged FlashDecoding partial (P3b) - split decode over the block pool, for
    // ≥128-SM dies. Pure append; no PD_ABI_VERSION bump.
    int (*attn_decode_batch_partial_paged)(const void*, const void*, const void*, void*, void*,
                                           const void*, const void*, const void*, uint32_t,
                                           uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                           uint32_t, uint32_t, float, uint32_t, void*);
    // Paged tiled prefill (P4b) - the tiled flash-prefill over the block pool, so
    // paged prefill gets the tiled perf class not the decode-class fallback.
    int (*attn_prefill_paged)(const void*, const void*, const void*, const void*, void*,
                              const void*, const void*, const void*, uint32_t, uint32_t,
                              uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float,
                              uint32_t, void*);
    // Paged f16 WMMA prefill (P4b-2) - full prefill perf parity (qwen35's dense
    // default class) over the block pool. page=16 aligns with the WMMA tile.
    int (*attn_prefill_f16_paged)(const void*, const void*, const void*, const void*, void*,
                                  const void*, const void*, const void*, uint32_t, uint32_t,
                                  uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float,
                                  uint32_t, void*);
    // gpt-oss paged fused-append (G1): block-table twins of the fused QKV
    // rope+append kernels. b>64 mixed/prefill append, then b<=64 fused
    // GEMM-combine+rope+append. Bit-exact vs their dense twins.
    int (*qkv_rope_append_batch_paged)(const void*, void*, void*, void*, const void*,
                                       const void*, uint32_t, uint32_t, uint32_t, float,
                                       float, float, float, float, float, uint32_t,
                                       const void*, uint32_t, uint32_t, void*);
    int (*q8_0_gemm_mma_ks_qkv_rope_paged)(const void*, const void*, const void*, const void*,
                                           const void*, void*, void*, void*, void*, const void*,
                                           const void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                           float, float, float, float, float, float, uint32_t,
                                           const void*, uint32_t, uint32_t, void*);
    // two-weight fused repacked GEMM (alpha/beta pair): x staged once per
    // batch tile instead of once per output - bit-exact per output
    int (*q8_0_gemm_repacked_x2)(const void*, const void*, const void*, const void*,
                                 const void*, void*, void*, uint32_t, uint32_t,
                                 uint32_t, uint32_t, void*);
    // DeltaNet decay gate over the fused alpha||beta activation layout
    // (x2-v3: [n_tokens, 2*n_heads] rows from the one-call f32-plane GEMM)
    int (*delta_gate_ab)(const void*, const void*, const void*, void*, void*,
                         uint32_t, uint32_t, void*);
    // slot_combine over bf16 partials (PADDOCK_MOE_PART_BF16 prefill trade)
    int (*moe_slot_combine_bf16)(const void*, void*, uint32_t, uint32_t,
                                 uint32_t, void*);
    // gate = gelu_tanh(gate) * up, ggml-exact GELU (gemma4 GEGLU FFN)
    int (*geglu)(void*, const void*, uint32_t, void*);
    // batched NEOX rope with per-pair frequency divisors (gemma4 global
    // layers: rope_freqs 1e30 entries freeze those pairs = partial rotary)
    int (*rope_factors_batch)(void*, const void*, const void*, uint32_t,
                              uint32_t, float, float, float, float, float,
                              float, uint32_t, void*);
    // gemma4 vision 2D rope: independent NEOX blocks per half (x then y)
    int (*rope2d_neox)(void*, const void*, const void*, uint32_t, uint32_t,
                       uint32_t, float, void*);
    // in-place final-logit softcap: x = cap * tanh(x / cap)
    int (*softcap)(void*, uint32_t, float, void*);
    // Q8_0 embedding gather with fused scale (graph-capturable decode input)
    int (*embed_gather_q8)(const void*, const void*, void*, uint32_t, uint32_t,
                           float, void*);
    // x = (x + y) * s (gemma4 layer tail: residual + layer_output_scale)
    int (*add_scale)(void*, const void*, float, uint32_t, void*);
    // GEGLU over the concatenated gate|up row layout [rows, 2*ff]
    int (*geglu_pair)(void*, uint32_t, uint32_t, void*);
    // gemma4 fused decode QKV epilogue: per-head norms (V weightless) + rope
    // (optional factors) + K/V cache append (dense or ring-paged)
    int (*gemma_qkv_nra)(void*, void*, void*, const void*, const void*, void*,
                         void*, void*, const void*, const void*, const void*,
                         const void*, uint32_t, uint32_t, uint32_t, uint32_t,
                         uint32_t, uint32_t, float, float, void*);
    // x = (x + rmsnorm(proj)·w) · s per row (gemma4 layer-half tail)
    int (*rmsnorm_add_scale)(void*, const void*, const void*, uint32_t, float,
                             float, uint32_t, void*);
    // GEGLU fused into the mmq quantize (gemma4 FFN-down feed):
    // yq = mmq-quantize(gelu_tanh(gate)·up)
    int (*quantize_q8_mmq_geglu)(const void*, const void*, void*, uint32_t,
                                 uint32_t, void*);
    // wide-batch spec-verify attention: k1-deep GQA walk over padded
    // slot-major verify chunks (one KV walk per chunk, per-row causal/window
    // masks). Partial (o, m, l) layout matches attn_decode_batch_combine.
    int (*attn_spec_batch_paged)(const void*, const void*, const void*, void*, void*,
                                 const void*, const void*, const void*, uint32_t,
                                 uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                 uint32_t, uint32_t, uint32_t, float, uint32_t, void*);
    // kv_dtype-aware gemma qkv epilogue (fp8 KV appends; f16 delegates to
    // the original)
    int (*gemma_qkv_nra2)(void*, void*, void*, const void*, const void*, void*,
                          void*, void*, const void*, const void*, const void*,
                          const void*, uint32_t, uint32_t, uint32_t, uint32_t,
                          uint32_t, uint32_t, float, float, uint32_t, void*);
    // e4m3 decode-lane GEMV over f8w planes (bandwidth-floor parity w/ q8)
    int (*f8_gemv)(const void*, const void*, const void*, const void*, void*,
                   uint32_t, uint32_t, void*);
    // batched twin, 2..16 rows: weights once, per-row accumulators
    int (*f8_gemv_batch)(const void*, const void*, const void*, void*,
                         uint32_t, uint32_t, uint32_t, void*);
    // f8 mma_ks twin: K-split block-scale MMA GEMM over f8w planes for the
    // 4..64-row serving band (data, scale, xq, xs, part, y, in, out, batch)
    int (*f8_gemm_mma_ks)(const void*, const void*, const void*, const void*,
                          void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // fused GEGLU (gelu_tanh) + e4m3 quantize - gemma4 twin of
    // quantize_e4m3_swiglu, bit-identical to geglu -> quantize_e4m3
    int (*quantize_e4m3_geglu)(const void*, const void*, void*, void*,
                               uint32_t, void*);
    // per-ROW-scaled e4m3 prefill class (sm_100): requant, activation
    // row-quant, and the fold-free GEMM (scales applied in the epilogue only)
    int (*q8_0_to_f8row)(const void*, const void*, void*, void*, uint32_t,
                         uint32_t, void*);
    int (*quantize_e4m3_row)(const void*, void*, void*, uint32_t, uint32_t,
                             void*);
    int (*f8row_gemm)(const void*, const void*, const void*, const void*,
                      void*, uint32_t, uint32_t, uint32_t, void*);
    // v4 decode class: pre-swizzled SW128 tile-image W plane + the
    // rowwise tcgen05 GEMM for the r<=64 decode band. repack: (rowmajor e4m3,
    // tiles, in, out); gemm: (wtiles, wrs, xq, xrs, part, y, in, out, batch)
    // - xq must be a >=64-row buffer (64-row TMA boxes). cc 10 only.
    int (*f8_repack_tiles)(const void*, void*, uint32_t, uint32_t, void*);
    int (*f8t_gemm)(const void*, const void*, const void*, const void*,
                    void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // fused-plane GEGLU quantize: (gu [rows][2*n_ff], q, scale, n_ff, rows)
    int (*quantize_e4m3_geglu2)(const void*, void*, void*, uint32_t, uint32_t,
                                void*);
    // qkv-concat nra epilogue: nra2 + a shared row stride (f16 caches only)
    int (*gemma_qkv_nra2s)(void*, void*, void*, const void*, const void*,
                           void*, void*, void*, const void*, const void*,
                           const void*, const void*, uint32_t, uint32_t,
                           uint32_t, uint32_t, uint32_t, uint32_t, float,
                           float, uint32_t, uint32_t, void*);
    // fused-plane GEGLU + per-ROW e4m3 quant, COMPACT [rows][n_ff] output:
    // (gu [rows][2*n_ff], q, rscale, n_ff, rows) - the f8t gu decode epilogue
    int (*quantize_e4m3_geglu2_row)(const void*, void*, void*, uint32_t,
                                    uint32_t, void*);
    // fused batched rmsnorm -> e4m3 quantize: (x, w, q, scale, n, batch, eps)
    int (*rmsnorm_e4m3_batch)(const void*, const void*, void*, void*, uint32_t,
                              uint32_t, float, void*);
    // fp4 GEMV: (data, scale, bias, x, y, in_dim, out_dim) - e2m1 weights
    int (*fp4_gemv)(const void*, const void*, const void*, const void*, void*,
                    uint32_t, uint32_t, void*);
    // fp4 mma_ks twin: (data, scale, xq, xs, part, y, in, out, batch)
    int (*fp4_gemm_mma_ks)(const void*, const void*, const void*, const void*,
                           void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // fused rmsnorm -> per-32 e4m3 quantize: (x, norm_w, q, scale, n, eps,
    // rows)
    int (*rmsnorm_e4m3)(const void*, const void*, void*, void*, uint32_t,
                        float, uint32_t, void*);
    // fused rmsnorm -> ROW-scale e4m3 (the f8t decode band's format):
    // (x, norm_w, q, row_scale_f32, n, eps, rows)
    int (*rmsnorm_e4m3_row)(const void*, const void*, void*, void*, uint32_t,
                            float, uint32_t, void*);
    // band-boundary fusion: residual-add + post-norm + next pre-norm +
    // row-scale e4m3: (x_inout, proj, post_w, pre_w, q, row_scale, n, eps,
    // stream_scale, rows)
    int (*addnorm_e4m3_row)(void*, const void*, const void*, const void*,
                            void*, void*, uint32_t, float, float, uint32_t,
                            void*);
    // fused FlashDecoding combine + per-ROW e4m3 quant (the wo input):
    // (in_o, in_ml, sinks, q, row_scale, n_heads, head_dim, n_splits, batch)
    int (*attn_combine_e4m3_row)(const void*, const void*, const void*, void*,
                                 void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                 void*);
    // fused prefill QKV epilogue norms + rope (appends stay separate):
    // (q, k, v, q_norm, k_norm, qn, kn, vn, positions, factors, n_head,
    //  n_kv, head_dim, eps, theta_scale, freq_scale, corr_low, corr_high,
    //  ext_factor, mscale, rows)
    int (*qkv_norm_rope_batch)(const void*, const void*, const void*,
                               const void*, const void*, void*, void*, void*,
                               const void*, const void*, uint32_t, uint32_t,
                               uint32_t, float, float, float, float, float,
                               float, float, uint32_t, void*);
    /// element-wise += k on a u32 buffer (device-side chain-step position
    /// advance; lets the MTP draft graph carry its own rope-pos increment
    /// instead of a host memcpy per step): (buf, n, k, stream)
    int (*u32_addk)(void*, uint32_t, uint32_t, void*);
    ///  consumer-side K-split absorption (append-only tail):
    /// f8t GEMM leaving nz partial planes in part (reports nz via out ptr):
    /// (wtiles, wrs, xq, xrs, part, y, in, out, batch, no_combine, out_nz, stream)
    int (*f8t_gemm2)(const void*, const void*, const void*, const void*, void*,
                     void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t*, void*);
    /// nz-aware addnorm (proj = nz partial planes):
    /// (x, proj, postw, prew, q, rscale, n, eps, s, rows, nzp, stream)
    int (*addnorm_e4m3_nz)(void*, const void*, const void*, const void*, void*,
                           void*, uint32_t, float, float, uint32_t, uint32_t, void*);
    /// nz-aware fused geglu2 quant (gu = nz partial planes):
    /// (gu, q, rscale, n_ff, rows, nzp, stream)
    int (*quantize_e4m3_geglu2_nz)(const void*, void*, void*, uint32_t, uint32_t,
                                   uint32_t, void*);
    /// GGUF k-quant family (Q4_K/Q5_K/Q6_K; dtype = GGUF raw id 12/13/14 -
    /// see quant/kquant.cuh, append-only tail). Full-tensor dequant to f32:
    /// (src, dst, n_super, dtype, stream)
    int (*kquant_dequant)(const void*, void*, uint64_t, uint32_t, void*);
    /// load-time repack -> aligned data stream + 24B scale records:
    /// (src, dst_data, dst_scales, n_super, dtype, stream)
    int (*kquant_repack)(const void*, void*, void*, uint64_t, uint32_t, void*);
    /// exact fused decode GEMV over the repacked streams:
    /// (data, scales, x, y, in_dim, out_dim, dtype, stream)
    int (*kquant_gemv)(const void*, const void*, const void*, void*, uint32_t,
                       uint32_t, uint32_t, void*);
    /// embedding row-gather from the repacked streams:
    /// (data, scales, tokens, out, embd, n_tokens, dtype, stream)
    int (*kquant_gather)(const void*, const void*, const void*, void*, uint32_t,
                         uint32_t, uint32_t, void*);
    /// dequant a whole repacked k-quant weight to f32 (batch-GEMM interim):
    /// (data, scales, dst, n_super, dtype, stream)
    int (*kquant_dequant_rp)(const void*, const void*, void*, uint64_t, uint32_t,
                             void*);
    /// unconditionally-tiled f32 GEMM (k-quant interim compute stage):
    /// (w [out,in], x [batch,in], out [batch,out], in_dim, out_dim, batch, stream)
    int (*gemm_f32)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t,
                    void*);
    /// per-32-block activation sums off the mmq layout (W4A8 min-term operand):
    /// (yq, sums [chunk][col_pad][4] f32, in_dim, batch, stream)
    int (*mmq_sums)(const void*, void*, uint32_t, uint32_t, void*);
    /// stage-2 W4A8 GEMM off the k-quant repacked streams (int8 tensor cores):
    /// (data, scales, yq mmq-layout, xsums (Q4K/Q5K, else NULL), y [batch,out],
    ///  in_dim, out_dim, batch, dtype, stream)
    int (*kquant_gemm_w4a8)(const void*, const void*, const void*, const void*,
                            void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    /// per-16 activation sums off the STRIDED int8 layout (dp4a decode ladder):
    /// (xq, sums [batch][in/16] f32, in_dim, batch, stream)
    int (*q8_sums_strided)(const void*, void*, uint32_t, uint32_t, void*);
    /// W4A8 dp4a batch GEMM (decode-batch shape, strided int8 activations):
    /// (data, scales, xq, xs, xsums (Q4K/Q5K, else NULL), y [batch,out],
    ///  in_dim, out_dim, batch, dtype, stream)
    int (*kquant_gemm_dp4a)(const void*, const void*, const void*, const void*,
                            const void*, void*, uint32_t, uint32_t, uint32_t,
                            uint32_t, void*);
    /// K-split W4A8 mma GEMM (the 17..64 decode-batch rung; strided int8
    /// activations, partial planes + fixed-order combine like q8_0_gemm_mma_ks):
    /// (data, scales, xq, xs, xsums (Q4K/Q5K, else NULL), part (>= 8*out*batch
    ///  f32), y [batch,out], in_dim, out_dim, batch, dtype, stream)
    int (*kquant_gemm_mma_ks)(const void*, const void*, const void*, const void*,
                              const void*, void*, void*, uint32_t, uint32_t,
                              uint32_t, uint32_t, void*);
    /// k-quant routed-expert MoE, token-batched (decode class; the sorted
    /// mma family is the follow-up). gate/up/down may be different k-quant
    /// types (per-tensor dispatch):
    /// gate_up: (gate_data, gate_scales, up_data, up_scales, idx, xq, xs,
    ///  xsums (mu types, else NULL), out [B,n_active,ff], in_dim, ff,
    ///  n_active, batch, gate_dtype, up_dtype, stream)
    int (*kquant_moe_gate_up)(const void*, const void*, const void*, const void*,
                              const void*, const void*, const void*, const void*,
                              void*, uint32_t, uint32_t, uint32_t, uint32_t,
                              uint32_t, uint32_t, void*);
    /// down+combine: (down_data, down_scales, idx, topk_w, fq, fs,
    ///  fsums (mu, else NULL), out [B,embd], ff, embd, n_active, batch,
    ///  down_dtype, stream)
    int (*kquant_moe_down)(const void*, const void*, const void*, const void*,
                           const void*, const void*, const void*, void*,
                           uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                           void*);
    /// sorted k-quant MoE mma gate_up (prefill/serving class; BM=32
    ///  moe_align layout, single dtype for the pair): (gate_data,
    ///  gate_scales, up_data, up_scales, sorted_row, block_expert, xq, xs,
    ///  xsums (mu types, else NULL), fq, fs [sorted rows], in_dim, ff,
    ///  max_blocks, dtype, stream)
    int (*kquant_moe_gate_up_mma)(const void*, const void*, const void*,
                                  const void*, const void*, const void*,
                                  const void*, const void*, const void*,
                                  void*, void*, uint32_t, uint32_t, uint32_t,
                                  uint32_t, void*);
    /// sorted k-quant MoE mma down (deterministic (token, slot) partials for
    ///  moe_slot_combine): (down_data, down_scales, sorted_row, sorted_slot,
    ///  block_expert, topk_w, fq, fs, fsums (mu, else NULL), part, ff, embd,
    ///  n_active, max_blocks, dtype, stream)
    int (*kquant_moe_down_mma)(const void*, const void*, const void*,
                               const void*, const void*, const void*,
                               const void*, const void*, const void*, void*,
                               uint32_t, uint32_t, uint32_t, uint32_t,
                               uint32_t, void*);
    /// W4A8 b=1 decode GEMV (the mmvq-class serving default; the exact-f32
    ///  kquant_gemv stays the oracle): (data, scales, xq, xs, xsums (mu
    ///  formats, else NULL), y, in_dim, out_dim, dtype, stream)
    int (*kquant_gemv_w4a8)(const void*, const void*, const void*, const void*,
                            const void*, void*, uint32_t, uint32_t, uint32_t,
                            void*);
    /// fused activation quantize + per-16 int8 sums - one node where the b=1
    ///  kq tick launched quantize_q8 then q8_sums_strided; outputs
    ///  bit-identical to that pair: (x, q, scale, sums, n, stream)
    int (*quantize_q8_sums)(const void*, void*, void*, void*, uint32_t, void*);
    /// GEGLU twin of q8_0_moe_gate_up_dp4a (gemma4-A4B hybrid MoE): same
    ///  signature/layout, epilogue is gelu_tanh(gate)*up with pd_geglu's
    ///  constants.
    int (*q8_0_moe_gate_up_geglu)(const void*, const void*, const void*, const void*,
                                  const void*, const void*, const void*, void*,
                                  uint32_t, uint32_t, uint32_t, uint32_t, void*);
    /// fold per-expert scalars into routed top-k weights: w[i] *= scale[idx[i]]
    ///  (gemma4-A4B ffn_down_exps.scale): (w, idx, scale, n, stream)
    int (*moe_scale_w)(void*, const void*, const void*, uint32_t, void*);
    /// GEGLU twin of q8_0_moe_gate_up_mma (same signature/sorted layout;
    ///  gelu_tanh epilogue) - the gemma4-A4B sorted expert class.
    int (*q8_0_moe_gate_up_mma_geglu)(const void*, const void*, const void*, const void*,
                                      const void*, const void*, const void*, const void*,
                                      void*, void*, uint32_t, uint32_t, uint32_t,
                                      uint32_t, void*);
    /// Q8_0 -> per-32 e4m3 planes with K-tail padding (zero blocks):
    ///  (q8_data, q8_scale, f8_data, f8_scale, rows, bpr, bpr_pad, stream)
    int (*q8_0_to_f8w_pad)(const void*, const void*, void*, void*, uint64_t,
                           uint32_t, uint32_t, void*);
    /// sorted gather of e4m3 activations + ue8m0 scales (PAD -> zeros):
    ///  (xq, xs, srow, xg, sg, in_dim, srows, stream)
    int (*moe_gather_e4m3)(const void*, const void*, const void*, void*, void*,
                           uint32_t, uint32_t, void*);
    /// fused-plane GEGLU quantize, PADDED output stride (zero K-tail owned
    ///  by the caller's plane): (gu, q, scale, n_ff, n_ff_pad, rows, stream)
    int (*quantize_e4m3_geglu2_pad)(const void*, void*, void*, uint32_t, uint32_t,
                                    uint32_t, void*);
    /// tcgen05 e4m3 grouped MoE gate_up (fused [gate|up] expert planes,
    ///  sorted-dense out): (wdata, wsc, xg, sg, bexp, y, in_dim, rows_per_e,
    ///  n_expert, srows_pad, max_blocks, stream)
    int (*f8bs_moe_gemm_gu)(const void*, const void*, const void*, const void*,
                            const void*, void*, uint32_t, uint32_t, uint32_t,
                            uint32_t, uint32_t, void*);
    /// tcgen05 e4m3 grouped MoE down (scattered topk_w epilogue into the
    ///  slot-partials layout): (wdata, wsc, xg, sg, bexp, srow, sslot,
    ///  topk_w, part, in_dim, rows_per_e, n_expert, srows_pad, max_blocks,
    ///  n_active, stream)
    int (*f8bs_moe_gemm_dn)(const void*, const void*, const void*, const void*,
                            const void*, const void*, const void*, const void*,
                            void*, uint32_t, uint32_t, uint32_t, uint32_t,
                            uint32_t, uint32_t, void*);
    /// decode-band expert pair, intensity rebuild (4 rows/block, warp-per-
    ///  row streams; REORDER class vs the dp4a originals - separate exports
    ///  so qwen's pinned launchers keep exact numerics). Same signatures as
    ///  q8_0_moe_gate_up_dp4a / q8_0_moe_down_dp4a.
    int (*q8_0_moe_gu_dec2_geglu)(const void*, const void*, const void*, const void*,
                                  const void*, const void*, const void*, void*,
                                  uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*q8_0_moe_dn_dec2)(const void*, const void*, const void*, const void*,
                            const void*, const void*, void*, uint32_t, uint32_t,
                            uint32_t, uint32_t, void*);
    /// MoE tail fusions (serial-chain depth cuts): dual-weight head norm+q8
    ///  (x, gamma, pre2, rn, pn, q, qs, n, eps, batch, stream); topk+scale
    ///  fold (logits, scale, n_expert, k, idx, w, batch, stream); combine
    ///  trailer (x, proj, dn, pn1, pn2, postw, n, eps, os, batch, stream).
    int (*moe_head)(const void*, const void*, const void*, void*, void*, void*,
                    void*, uint32_t, float, uint32_t, void*);
    int (*moe_topk_scaled)(const void*, const void*, uint32_t, uint32_t, void*,
                           void*, uint32_t, void*);
    int (*moe_tail)(void*, const void*, const void*, const void*, const void*,
                    const void*, uint32_t, float, float, uint32_t, void*);
    /// W4A8 multi-column decode GEMV (spec-verify r-class, ncols 2..5):
    ///  same weight walk as kquant_gemv_w4a8, weight windows unpacked once
    ///  and dotted against ncols STRIDED activation rows (pd_quantize_q8
    ///  layout): (data, scales, xq, xs, xsums (mu formats, else NULL), y
    ///  [ncols x out_dim], in_dim, out_dim, ncols, dtype, stream)
    int (*kquant_gemv_w4a8_nc)(const void*, const void*, const void*,
                               const void*, const void*, void*, uint32_t,
                               uint32_t, uint32_t, uint32_t, void*);
    /// fused alpha/beta matvec + delta gate - one launch for the
    ///  matvec_f32_batch + delta_gate_ab pair, bit-identical outputs:
    ///  (ab_w [2*n_heads, in_dim] f32, x, ssm_a, dt_bias, g, beta, in_dim,
    ///  n_heads, batch, stream)
    int (*matvec_ab_gate)(const void*, const void*, const void*, const void*,
                          void*, void*, uint32_t, uint32_t, uint32_t, void*);
    /// dec3 bulk-streamed decode-band expert pair: per touched
    ///  expert, slab rows stream once through a cp.async.bulk ring and apply
    ///  to the moe_align BM=8 block's routed rows. gu is bitwise dec2; dn is
    ///  a reorder class (per-pair partials + fixed-order combine). sm_90+
    ///  SASS only - per-device NULL below cc 9.
    ///  gu: (gate_data, gate_scale, up_data, up_scale, bexp, srow, sslot,
    ///  xq, xs, out, in_dim, ff, n_active, max_blocks, pairs, stream) -
    ///  `pairs` (routed pair count) sizes the adaptive out-row tiling
    int (*q8_0_moe_gu_dec3_geglu)(const void*, const void*, const void*,
                                  const void*, const void*, const void*,
                                  const void*, const void*, const void*, void*,
                                  uint32_t, uint32_t, uint32_t, uint32_t,
                                  uint32_t, void*);
    ///  dn: (down_data, down_scale, bexp, srow, sslot, topk_w, fq, fs, part,
    ///  ff, embd, n_active, max_blocks, pairs, stream)
    int (*q8_0_moe_dn_dec3)(const void*, const void*, const void*, const void*,
                            const void*, const void*, const void*, const void*,
                            void*, uint32_t, uint32_t, uint32_t, uint32_t,
                            uint32_t, void*);
    ///  combine: (part, out, n, n_active, batch, stream) - dec2's slot-half
    ///  sum order, plain write (no memset needed)
    int (*moe_combine_dec3)(const void*, void*, uint32_t, uint32_t, uint32_t,
                            void*);
    // decode-band f8 expert shapes (BM=32 tc5 gu, Y-resident dn,
    // PAD-block-aware geglu quant)
    int (*f8bs_moe_gemm_gu_d32)(const void*, const void*, const void*, const void*,
                                const void*, void*, uint32_t, uint32_t, uint32_t,
                                uint32_t, uint32_t, void*);
    int (*f8bs_moe_gemm_dn_d32)(const void*, const void*, const void*, const void*,
                                const void*, const void*, const void*, const void*,
                                void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                uint32_t, uint32_t, void*);
    int (*quantize_e4m3_geglu2_pad_b)(const void*, void*, void*, const void*,
                                      uint32_t, uint32_t, uint32_t, uint32_t,
                                      void*);
    ///  uniq-routing diagnostic: histogram accumulate of unique
    /// experts per (tick, layer) into a persistent 4x260-u32 device buffer
    /// (pairs-banded regions picked device-side; graph-capture-safe).
    /// (idx, pairs, n_expert (<= 128), out_accum, stream)
    int (*moe_uniq_hist)(const void*, uint32_t, uint32_t, void*, void*);
    // 242: fusion-program swiglu_fused (fused, out, ff, n_rows, stream)
    int (*swiglu_fused)(const void*, void*, uint32_t, uint32_t, void*);
    // 243: packed row-slice from a fused GEMM landing
    // (src, dst, src_stride, col_off, width, rows, stream)
    int (*row_slice)(const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 244: e4m3 decode-band ks GEMM (f8w weights + e4m3 acts, b <= 64)
    // (data, scale, xq, xs, part, y, in_dim, out_dim, batch, stream)
    int (*f8d_gemm_mma_ks)(const void*, const void*, const void*, const void*,
                           void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // 245: bf16-out f8 prefill GEMM (tma route only; NotSupported elsewhere)
    int (*f8_gemm_w8_o16)(const void*, const void*, const void*, const void*,
                          void*, uint32_t, uint32_t, uint32_t, void*);
    // 246: bf16-input swiglu+e4m3 quant (the o16 epilogue's consumer)
    int (*quantize_e4m3_swiglu_b16)(const void*, const void*, void*, void*,
                                    uint32_t, void*);
    // 247: bf16-residual add+rmsnorm+quant (o16 down-GEMM consumer)
    int (*add_rmsnorm_quant_mmq_b16)(void*, const void*, const void*, void*,
                                     void*, uint32_t, uint32_t, float, void*);
    // 248: x (f32) += y (bf16) - the loop-tail residual consumer
    int (*add_inplace_b16)(void*, const void*, uint32_t, void*);
    // 249: native-bf16 -> f8w conversion (fp8 ingestion; no Q8 double-quant)
    int (*bf16_to_f8w)(const void*, void*, void*, uint64_t, void*);
    // 250: native-bf16 -> f8r (per-ROW e8m0 scale - the scale-free stream)
    int (*bf16_to_f8r)(const void*, void*, void*, uint32_t, uint32_t, void*);
    // 251: per-row-scale e4m3 decode ks GEMM (f8r planes, b <= 64)
    int (*f8r_gemm_mma_ks)(const void*, const void*, const void*, const void*,
                           void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // 252: fused-landing swiglu + e4m3 quant (one kernel, no f32 round trip)
    int (*swiglu_fused_e4m3)(const void*, void*, void*, uint32_t, uint32_t, void*);
    // 253: add+rmsnorm with xn AND e4m3 staging out (decode norm+quant fuse)
    int (*add_rmsnorm_e4m3_xn)(void*, const void*, const void*, void*, void*,
                               void*, uint32_t, uint32_t, float, void*);
    // 254: f8w row-major -> tile-linear box repack (load-time, one pass)
    int (*f8w_repack_lin)(const void*, const void*, void*, uint32_t, uint32_t,
                          void*);
    // 255: tile-linear e4m3 decode GEMM (b <= 64; contiguous per-CTA stream)
    int (*f8_gemm_lin)(const void*, const void*, const void*, void*, void*,
                       uint32_t, uint32_t, uint32_t, void*);
    // 256: tile-linear prefill GEMM (tma_kt twin; o16 flag picks bf16 out)
    int (*f8_gemm_lin_kt)(const void*, const void*, const void*, void*,
                          uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 257: add+rmsnorm+e4m3 with a BF16 residual (o16 prefill post-norm)
    int (*add_rmsnorm_e4m3_xn_b16)(void*, const void*, const void*, void*,
                                   void*, void*, uint32_t, uint32_t, float,
                                   void*);
    // 258: gated rmsnorm + e4m3 quant (DN out_proj prefill glue)
    int (*gated_rmsnorm_e4m3)(const void*, const void*, const void*, void*,
                              void*, void*, uint32_t, uint32_t, float, void*);
    // 259: raw e4m3 -> data-only lin box repack (official-FP8 passthrough)
    int (*f8w_repack_lin_bs)(const void*, void*, uint32_t, uint32_t, void*);
    // 260: block-scale tile-linear decode GEMM (data-only boxes + f32
    // [out/128][in/128] scale plane)
    int (*f8_gemm_lin_bs)(const void*, const void*, const void*, const void*,
                          void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // 261: fused gate|up-layout bf16 swiglu + e4m3 quant (single-GEMM
    // prefill FFN epilogue)
    int (*quantize_e4m3_swiglu_b16_gu)(const void*, void*, void*, uint32_t,
                                       uint32_t, void*);
    // 262: fused conv1d+SiLU+split+GQA+q/k-norm (DN prefill glue; _at
    // fresh-prompt zero-pad semantics)
    int (*causal_conv1d_silu_qkv)(const void*, const void*, void*, void*,
                                  void*, uint32_t, uint32_t, uint32_t,
                                  uint32_t, uint32_t, void*);
    // 263: bf16-out twin of 262 (the DN bf16-operand chain entry)
    int (*causal_conv1d_silu_qkv_b16)(const void*, const void*, void*, void*,
                                      void*, uint32_t, uint32_t, uint32_t,
                                      uint32_t, uint32_t, void*);
    // 264: chunked DN with bf16 v operand (per-call route; q/k/dw/du f32)
    int (*gated_delta_chunked_vb16)(const void*, const void*, const void*,
                                    const void*, const void*, void*, void*,
                                    void*, void*, void*, void*, uint32_t,
                                    uint32_t, uint32_t, void*);
    // 265: per-32 twin of addnorm_e4m3_row (the f8a/f8r wide-decode band):
    // residual-add + post-norm + pre-norm + per-32 e4m3, bit-identical to
    // rmsnorm_add_scale -> rmsnorm_e4m3_batch
    int (*addnorm_e4m3_b32)(void*, const void*, const void*, const void*,
                            void*, void*, uint32_t, float, float, uint32_t,
                            void*);
    // 266: spec-verify FIN - FA route at n_splits==1 with in-kernel finalize
    // (bit-identical to walk + -inf-sink combine); -2 = geometry can't
    // engage, caller keeps partial+combine
    int (*attn_spec_batch_fin)(const void*, const void*, const void*, void*,
                               void*, const void*, const void*, const void*,
                               uint32_t, uint32_t, uint32_t, uint32_t,
                               uint32_t, uint32_t, uint32_t, uint32_t, float,
                               uint32_t, void*);
    // 267: gu-interleave lin repack (gate/up pair p -> tile rows
    // (p>>3)*16+(p&7) / +8 - the fused-epilogue layout); same params as
    // f8w_repack_lin, additionally requires out_dim % 16 == 0
    int (*f8w_repack_lin_gui)(const void*, const void*, void*, uint32_t,
                              uint32_t, void*);
    // 268: interleaved-plane geglu2 twin (same formula/scale/cvt, pair
    // addressing) - the interleaved plane's non-fused consumers
    int (*quantize_e4m3_geglu2i)(const void*, void*, void*, uint32_t,
                                 uint32_t, void*);
    // 269: fused gu GEMM + geglu + per-32 e4m3 quant on the interleaved
    // plane (wlin, xq, xs, q, qscale, in_dim, out_dim, batch, stream);
    // bit-identical to lin_kt -> geglu2i; returns -2 when the route can't
    // engage (caller keeps the 2-launch chain)
    int (*f8_gemm_lin_gu)(const void*, const void*, const void*, void*,
                          void*, uint32_t, uint32_t, uint32_t, void*);
    // 270: spec-verify LCO - krs spec-FA with in-kernel last-CTA-out combine
    // (bit-identical to partial + -inf-sink combine; out_f receives the
    // combined batch-major rows, out_o/out_ml stay partial scratch);
    // -2 = geometry not covered, caller keeps the partial+combine chain.
    // (q, pool_k, pool_v, out_o, out_ml, sinks, out_f, tickets, positions,
    // slots, block_tables, bps, n_heads, n_kv, head_dim, kv_dim, swa_window,
    // n_splits, rows, k1, scale, kv_dtype, stream)
    int (*attn_spec_lco_paged)(const void*, const void*, const void*, void*,
                               void*, const void*, void*, void*, const void*,
                               const void*, const void*, uint32_t, uint32_t,
                               uint32_t, uint32_t, uint32_t, uint32_t,
                               uint32_t, uint32_t, uint32_t, float, uint32_t,
                               void*);
    // 271: per-channel gu GEMM (kt4a scale-free mainloop):
    // (wlin, xq, as_row f32[batch], ws f32[out_dim] gate|up halves, q, qs,
    // in_dim, out_dim, batch, stream); -2 = route not covered
    int (*f8_gemm_lin_gu_pc)(const void*, const void*, const void*,
                             const void*, void*, void*, uint32_t, uint32_t,
                             uint32_t, void*);
    // 272: pc lin GEMM for the qkv/wo classes (kt4 scale-free twin):
    // (wlin, row_off, xq, as_row f32[batch], ws f32[out_dim] segment-sliced,
    // y, in_dim, out_dim, batch, o16, stream); -2 = route not covered
    int (*f8_gemm_w8_pc)(const void*, uint32_t, const void*, const void*,
                         const void*, void*, uint32_t, uint32_t, uint32_t,
                         uint32_t, void*);
    // 273: down twin (kt4d): weights per-channel, activations per-32 in-loop
    // (wlin, row_off, xq, xs, ws, y, in_dim, out_dim, batch, o16, stream)
    int (*f8_gemm_w8_pcd)(const void*, uint32_t, const void*, const void*,
                          const void*, void*, uint32_t, uint32_t, uint32_t,
                          uint32_t, void*);
    // 274: async spec round token assembly: build the verify
    // tick's slot-major token rows on device from the drafter chain's
    // step-major output plane. (meta[5n], drafts, dst, n, cmax, rr, stream)
    int (*spec_toks)(const void*, const void*, void*, uint32_t, uint32_t,
                     uint32_t, void*);
    // 275: device-side spec accept (rung B1): the accept-while-
    // match walk on device, emitting one compact per-slot strip
    // {accepted, p_final, final_row, new_pending, tokens...}.
    // (sampled, drafts, meta[5n], pos, strip, n, rr, stride, stream)
    int (*spec_accept)(const void*, const void*, const void*, const void*,
                       void*, uint32_t, uint32_t, uint32_t, void*);
    // 276: accept + next-round device prep (rung B2): the strip
    // walk plus everything round N+1's chain and verify need (chain
    // tok/rope/bound, meta pend lane, next verify positions).
    // (sampled, drafts, meta, pos, strip, m_tok, m_pos, m_attn, n, rr,
    //  stride, hold2, stream)
    int (*spec_prep)(const void*, const void*, void*, void*, void*, void*,
                     void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                     void*);
    // 277: accepted-final hidden gather into the chain's h input (rung B2).
    // (normed, strip, meta, h, n, n_main, stride, stream)
    int (*spec_hgather)(const void*, const void*, const void*, void*,
                        uint32_t, uint32_t, uint32_t, void*);
    // fused K/V norm+rope+append (kv-epilogue fold): raw k/v planes ->
    // paged cache, kn/vn intermediates never land
    int (*kv_nra_rows)(const void*, const void*, const void*, void*, void*,
                       const void*, const void*, const void*, const void*,
                       uint32_t, uint32_t, uint32_t, float, float, float,
                       float, float, float, float, uint32_t, uint32_t, void*);
    // canonical spec rejection sampling: sampled draft draw +
    // q-store write (logits, invt, uplane, step, qstore, qsum, tok, rows,
    // n, rmax, stream)
    int (*draft_rs)(const void*, const void*, const void*, const void*,
                    void*, void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // RS verify resolve (logits, drafts, qstore, qsum, par, out, nrs, rr,
    // n, rmax, stream)
    int (*spec_rs_resolve)(const void*, const void*, const void*, const void*,
                           const void*, void*, uint32_t, uint32_t, uint32_t,
                           uint32_t, void*);
    // drafter xh stitch (emb, h, xh, r, n_main, stream)
    int (*spec_xh_stitch)(const void*, const void*, void*, uint32_t, uint32_t,
                          void*);
    // host-indexed f32 row gather (src, idx, dst, n, n_main, stream)
    int (*hrow_gather)(const void*, const void*, void*, uint32_t, uint32_t,
                       void*);
    // ---- rowwise (strip-free) pc plane lane ----
    // pc planes quantize per-row pow2, so the in-box per-32 strip was the
    // row exponent repeated - 3.03% dead weight bytes. This lane serves the
    // same logical plane from data-only 16,384B boxes + a per-row ue8m0
    // byte vector (wse, PADDED to the 128-row tail). Bit-exact vs the strip
    // lane. cc12-only (block-scale mma SASS).
    // gu-interleaved data-only repack (data, dst, in_dim, out_dim, stream)
    int (*f8w_repack_lin_bs_gui)(const void*, void*, uint32_t, uint32_t,
                                 void*);
    // decode-band rowwise GEMM (wlin, wse, xq, xs, part, y, in_dim,
    // out_dim, batch, stream) - b <= 64 like f8_gemm_lin
    int (*f8_gemm_lin_r)(const void*, const void*, const void*, const void*,
                         void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // kt3-band rowwise GEMM (wlin, wse, xq, xs, y, in_dim, out_dim, batch,
    // o16, stream) - default kt3+ktz route only
    int (*f8_gemm_lin_kt_r)(const void*, const void*, const void*,
                            const void*, void*, uint32_t, uint32_t, uint32_t,
                            uint32_t, void*);
    // fused gu rowwise (wlin, wse, xq, xs, q, qs, in_dim, out_dim, batch,
    // stream); -2 = route not covered. wse in BOX ROW (interleaved) order.
    int (*f8_gemm_lin_gu_r)(const void*, const void*, const void*,
                            const void*, void*, void*, uint32_t, uint32_t,
                            uint32_t, void*);
    // pc chunk twins on rowwise planes (signatures = the strip pc entries;
    // no wse - their mainloops never read the strip)
    int (*f8_gemm_lin_gu_pc_r)(const void*, const void*, const void*,
                               const void*, void*, void*, uint32_t, uint32_t,
                               uint32_t, void*);
    int (*f8_gemm_w8_pc_r)(const void*, uint32_t, const void*, const void*,
                           const void*, void*, uint32_t, uint32_t, uint32_t,
                           uint32_t, void*);
    int (*f8_gemm_w8_pcd_r)(const void*, uint32_t, const void*, const void*,
                            const void*, void*, uint32_t, uint32_t, uint32_t,
                            uint32_t, void*);
    // fused qkv single-launch on the rowwise plane: `(wlin, xq,
    // as_row, ws, yq, yk, yv, in_dim, q_dim, kv_dim, batch, stream)`.
    // Pure append - no PD_ABI_VERSION bump.
    int (*f8_gemm_w8_pc_qkv_r)(const void*, const void*, const void*,
                               const void*, void*, void*, void*, uint32_t,
                               uint32_t, uint32_t, uint32_t, void*);
    // chunk-band 16-bit streams (pure appends, 291..295): the o16
    // fused-qkv twin (+o16 flag before stream) and the four bf16-in consumer
    // twins (+input-class flag before stream).
    int (*f8_gemm_w8_pc_qkv_r2)(const void*, const void*, const void*,
                                const void*, void*, void*, void*, uint32_t,
                                uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*qkv_norm_rope_batch2)(const void*, const void*, const void*,
                                const void*, const void*, void*, void*, void*,
                                const void*, const void*, uint32_t, uint32_t,
                                uint32_t, float, float, float, float, float,
                                float, float, uint32_t, uint32_t, void*);
    int (*kv_nra_rows2)(const void*, const void*, const void*, void*, void*,
                        const void*, const void*, const void*, const void*,
                        uint32_t, uint32_t, uint32_t, float, float, float,
                        float, float, float, float, uint32_t, uint32_t,
                        uint32_t, void*);
    int (*addnorm_e4m3_row2)(void*, const void*, const void*, const void*,
                             void*, void*, uint32_t, float, float, uint32_t,
                             uint32_t, void*);
    int (*rmsnorm_add_scale2)(void*, const void*, const void*, uint32_t,
                              float, float, uint32_t, uint32_t, void*);
    // attention streams (pure appends, 296..303): f16 pf_qn/pf_attn
    // planes on the mixed-tick route - nr gains an o16-out flag, the
    // prefill/spec/walk/combine attention entries gain an a16 flag, and the
    // two e4m3 quantizers gain f16-in twins.
    int (*qkv_norm_rope_batch3)(const void*, const void*, const void*,
                                const void*, const void*, void*, void*, void*,
                                const void*, const void*, uint32_t, uint32_t,
                                uint32_t, float, float, float, float, float,
                                float, float, uint32_t, uint32_t, uint32_t,
                                void*);
    int (*attn_prefill_f16_paged2)(const void*, const void*, const void*,
                                   const void*, void*, const void*, const void*,
                                   const void*, uint32_t, uint32_t, uint32_t,
                                   uint32_t, uint32_t, uint32_t, uint32_t,
                                   float, uint32_t, uint32_t, void*);
    int (*attn_spec_batch_paged2)(const void*, const void*, const void*, void*,
                                  void*, const void*, const void*, const void*,
                                  uint32_t, uint32_t, uint32_t, uint32_t,
                                  uint32_t, uint32_t, uint32_t, uint32_t,
                                  uint32_t, float, uint32_t, uint32_t, void*);
    int (*attn_decode_batch_paged2)(const void*, const void*, const void*,
                                    const void*, void*, const void*, const void*,
                                    const void*, uint32_t, uint32_t, uint32_t,
                                    uint32_t, uint32_t, uint32_t, uint32_t,
                                    float, uint32_t, uint32_t, void*);
    int (*attn_decode_batch_partial_paged2)(const void*, const void*, const void*,
                                            void*, void*, const void*, const void*,
                                            const void*, uint32_t, uint32_t,
                                            uint32_t, uint32_t, uint32_t, uint32_t,
                                            uint32_t, uint32_t, float, uint32_t,
                                            uint32_t, void*);
    int (*attn_decode_batch_combine2)(const void*, const void*, const void*,
                                      void*, uint32_t, uint32_t, uint32_t,
                                      uint32_t, uint32_t, void*);
    int (*quantize_e4m3_i16)(const void*, void*, void*, uint32_t, uint32_t,
                             void*);
    int (*quantize_e4m3_row_i16)(const void*, void*, void*, uint32_t, uint32_t,
                                 uint32_t, void*);
    // Laguna lane (pure appends, 304..306; the gemma4 slots ahead of them
    // stay put). Per-head softplus gate (x, gate, n_heads, head_dim, rows, stream)
    int (*mul_softplus_head)(void*, const void*, uint32_t, uint32_t, uint32_t,
                             void*);
    // Laguna sigmoid MoE router (logits, bias, routed_scale, n_expert, k,
    // out_idx, out_w, batch, stream)
    int (*moe_topk_sigmoid_batch)(const void*, const void*, float, uint32_t,
                                  uint32_t, void*, void*, uint32_t, void*);
    // Laguna decode-tick epilogue fold: q/k norm + rope (yarn or sectioned
    // mrope via mpos != null) + paged k/v append in one launch (q_src, q_off,
    // q_stride, k_src, k_off, k_stride, v_src, v_stride, qw, kw, q_out,
    // k_pool, v_pool, positions, slots, mpos, block_tables, bps, n_head,
    // n_kv, head_dim, n_rot, eps, theta_scale, freq_scale, corr_low,
    // corr_high, ext_factor, mscale, s0..s3, rows, kv_dtype, stream)
    int (*lag_qk_nra_rows)(const void*, uint32_t, uint32_t, const void*,
                           uint32_t, uint32_t, const void*, uint32_t,
                           const void*, const void*, void*, void*, void*,
                           const void*, const void*, const void*, const void*,
                           uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                           float, float, float, float, float, float, float,
                           uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                           uint32_t, void*);
    // Standalone scalar multiply x[..n] *= s (ggml_scale's shape) - granite's
    // embedding/logit multipliers; its residual multiplier uses scale_add_f32
    // (x += w*y) instead. (x, s, n, stream)
    int (*scale_f32)(void*, float, uint32_t, void*);
    // NORM-convention rope (llama.cpp ROPE_TYPE_NORM): interleaved (2k, 2k+1)
    // pairs. Same signature as rope_yarn_batch. (x, positions, n_heads,
    // head_dim, theta_scale, freq_scale, corr_low, corr_high, ext_factor,
    // mscale, batch, stream)
    int (*rope_yarn_batch_norm)(void*, const void*, uint32_t, uint32_t, float,
                                float, float, float, float, float, uint32_t,
                                void*);
    // Qwen3.5-family fused-plane prefill consumer (309): the
    // one-GEMM [q|gate interleaved | k | v] plane -> q norm+mrope -> q_out,
    // raw gate -> gate_out, k norm+mrope + v raw -> paged pools. (qkg, q_off,
    // row_stride, k_off, v_off, qw, kw, q_out, gate_out, k_pool, v_pool,
    // positions, slots, mpos, block_tables, bps, n_head, n_kv, head_dim,
    // n_rot, eps, theta_scale, freq_scale, corr_low, corr_high, ext_factor,
    // mscale, s0..s3, rows, kv_dtype, stream)
    int (*q36_qkg_nra_rows)(const void*, uint32_t, uint32_t, uint32_t,
                            uint32_t, const void*, const void*, void*, void*,
                            void*, void*, const void*, const void*,
                            const void*, const void*, uint32_t, uint32_t,
                            uint32_t, uint32_t, uint32_t, float, float, float,
                            float, float, float, float, uint32_t, uint32_t,
                            uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 310: q36 DN rung-3 two-buffer kt3 GEMM over a fused lin plane
    // `(wlin, xq, xs, y, y2, ncut, in_dim, out_dim, batch, stream)`;
    // rows [0,ncut) -> y, [ncut,out) -> y2, each at its own stride.
    // -2 = route not covered (caller keeps its two-launch pair).
    // Pure append - no PD_ABI_VERSION bump.
    int (*f8_gemm_lin_kt_split)(const void*, const void*, const void*, void*,
                                void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                void*);
    // 311: batched cross/self attention for granite-vision's windowed Q-Former
    // `(q, k, v, out, nq, nkv, n_heads, head_dim, n_batch, scale, stream)`.
    int (*vision_attn_x)(const void*, const void*, const void*, void*, uint32_t,
                         uint32_t, uint32_t, uint32_t, uint32_t, float, void*);
    // 312: row gather with averaging fan-in - window/unwindow permutations
    // (k=1) and the 2x2 area-interpolate downsampler (k=4)
    // `(src, idx, out, rows, k, width, stream)`.
    int (*gather_rows_avg)(const void*, const void*, void*, uint32_t, uint32_t,
                           uint32_t, void*);
    // 313: exact-erf GELU in place - Not the tanh `gelu` `(x, n, stream)`.
    int (*gelu_erf)(void*, uint64_t, void*);
    // 314: broadcast row add `x[r] += src[r % src_rows]`
    // `(x, src, rows, src_rows, width, stream)`.
    int (*add_rows_bcast)(void*, const void*, uint32_t, uint32_t, uint32_t, void*);
    // 315: pipelined sibling of kquant_gemm_w4a8 - same signature/numerics,
    // the >64-batch rung's raw weight+scale bytes ride cp.async into a
    // shared buffer instead of a synchronous global load, with the next
    // super-block's fetch overlapping this one's MMA compute (ports
    // kquant_gemm_mma_ks's proven cp.async technique onto the 128x128 tile).
    int (*kquant_gemm_w4a8_pipe)(const void*, const void*, const void*, const void*,
                                 void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 316: kquant_gemm_w4a8_pipe's genuinely-double-buffered sibling - same
    // signature/numerics, a real 2-deep raw byte ring (half-width tile_x to
    // afford the second copy) so the next super-block's load overlaps
    // both build+compute of the current one, not just compute like the
    // single-buffer pipe kernel. Stays __launch_bounds__(256,1): a 2
    // blocks/SM attempt (kquant_gemm_w4a8_pipe_hi) hit its register target
    // but sm_120's SM shared-memory budget (102,400 B, barely above its own
    // 101,376 B single-block opt-in max) blocked occupancy from actually
    // rising - so that attempt was reverted.
    int (*kquant_gemm_w4a8_pipe2)(const void*, const void*, const void*, const void*,
                                   void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 317: multi-segment q8_0_gemv_repacked - One launch over up to three
    // same-in_dim planes sharing one activation (decode QKV / FFN gate|up
    // merge; small-grid launches waste ramp/drain, see the kernel note).
    // Bit-identical per row to the split launches. (d0,s0,b0,y0,rows0,
    // d1,s1,b1,y1,rows1, d2,s2,b2,y2,rows2, x, in_dim, n_segs, stream)
    int (*q8_0_gemv_repacked_multi)(const void*, const void*, const void*, void*, uint32_t,
                                    const void*, const void*, const void*, void*, uint32_t,
                                    const void*, const void*, const void*, void*, uint32_t,
                                    const void*, uint32_t, uint32_t, void*);
    // 318: fused NORM-rope(q in place) + NORM-rope(k)->paged append + v paged
    // append - granite's 4-launch rope/append band as one kernel, cache and q
    // bytes bit-identical. (q, k, v, pool_k, pool_v, positions, slots,
    // block_tables, bps, n_heads, n_kv, head_dim, theta_scale, freq_scale,
    // corr_low, corr_high, ext_factor, mscale, batch, kv_dtype, stream)
    int (*rope_norm_qk_append_paged)(void*, void*, const void*, void*, void*,
                                     const void*, const void*, const void*, uint32_t,
                                     uint32_t, uint32_t, uint32_t, float, float, float,
                                     float, float, float, uint32_t, uint32_t, void*);
    // 319: W4A8 k-quant multi-segment decode GEMV - up to 3 same-in_dim
    // planes (mixed k-quant dtypes allowed) sharing one staged int8
    // activation, one launch (granite-30b QKV / gate|up merge; entry 317's
    // launch economics on the k-quant family). xsums may be null when no
    // segment is Q4_K/Q5_K. (d0,s0,y0,out0,dt0, d1,s1,y1,out1,dt1,
    // d2,s2,y2,out2,dt2, xq,xs,xsums, in_dim, n_segs, stream)
    int (*kquant_gemv_w4a8_multi)(const void*, const void*, void*, uint32_t, uint32_t,
                                  const void*, const void*, void*, uint32_t, uint32_t,
                                  const void*, const void*, void*, uint32_t, uint32_t,
                                  const void*, const void*, const void*,
                                  uint32_t, uint32_t, void*);
    // 320: multi-segment nc GEMV - up to four same-in_dim Q8_0 planes sharing
    // one staged int8 activation (ncols = 1..8 columns each), one launch (the
    // r=2..4 batched-decode q|k|v|g and shexp gate|up merges; entry 317's
    // launch economics on the multi-column class). Per-segment nullable bias.
    // (d0,s0,b0,y0,out0, d1,s1,b1,y1,out1, d2,s2,b2,y2,out2, d3,s3,b3,y3,out3,
    // xq, xs, in_dim, n_segs, ncols, stream)
    int (*q8_0_gemv_dp4a_nc_multi)(const void*, const void*, const void*, void*, uint32_t,
                                   const void*, const void*, const void*, void*, uint32_t,
                                   const void*, const void*, const void*, void*, uint32_t,
                                   const void*, const void*, const void*, void*, uint32_t,
                                   const void*, const void*, uint32_t, uint32_t,
                                   uint32_t, void*);
    // 321: packed multi-span gated delta recurrence - decode rows (len-1
    // items), independent short span walks, and same-slot FUSED CKPT TAIL
    // chains (one item per chain, contiguous rows) in one launch via u32
    // descriptors of stride 8 (row0, len, slot, snapA_t, snapA_sel, snapB_t,
    // snapB_sel, pad). Internal chain seams write in-kernel state snapshots
    // to snap0/snap1 (per-layer pre-offset stage-blob state regions; sel
    // picks the blob, t==0 = none). Rows addressed absolutely, distinct
    // slots per item. (q, k, v, g, beta, items, states, out, snap0, snap1,
    // n_items, n_heads, head_dim, stream)
    int (*gated_delta_recurrent_v2_packed)(const void*, const void*, const void*,
                                           const void*, const void*, const void*,
                                           void*, void*, void*, void*, uint32_t,
                                           uint32_t, uint32_t, void*);
    // 322: pf7 varlen packed prefill attention (AF3) - one launch
    // per layer covering every eligible prefill span of the tick. vl_items
    // is stride-4 u32 per 64-head-row tile: (q_row0, span_rows,
    // tile_flat_row0, slot); tiles never cross spans so each packed CTA is
    // bit-identical to its per-span pf7 twin. fp8 pools, hd256, G 4/6/8
    // only - anything else returns an error (the engine pre-checks and the
    // per-span path stays the fallback). (q, pool_k, pool_v, sinks, out,
    // positions, vl_items, n_tiles, block_tables, blocks_per_slot, n_heads,
    // n_kv_heads, head_dim, kv_dim, swa_window, scale, kv_dtype, stream)
    int (*attn_prefill_f16_paged_vl)(const void*, const void*, const void*,
                                     const void*, void*, const void*,
                                     const void*, uint32_t, const void*,
                                     uint32_t, uint32_t, uint32_t, uint32_t,
                                     uint32_t, uint32_t, float, uint32_t,
                                     void*);
    // 323: varlen chunked-GDN (GDN formulation band) - One
    // stage1 + register-state-walk launch pair covers every eligible span
    // of the tick. chunk_items: stride-2 u32 (global row0, chunk len) per
    // launch chunk; span_items: stride-4 u32 (first launch chunk, span
    // rows, state f32 offset, out row0) per span. Per-span math identical
    // to the per-span RS calls; RS-route env gates mirrored inside, any
    // other elected arm returns cudaErrorNotSupported (engine falls back
    // per-span). (q, k, v, g, beta, states, out, dw, du, aqk, cg,
    // chunk_items, n_chunks, span_items, n_spans, n_tokens, n_heads,
    // head_dim, stream)
    int (*gated_delta_chunked_rs_vl)(const void*, const void*, const void*,
                                     const void*, const void*, void*, void*,
                                     void*, void*, void*, void*, const void*,
                                     uint32_t, const void*, uint32_t,
                                     uint32_t, uint32_t, uint32_t, void*);
    // 324: fused-GLU W4A8 decode GEMV  - gate+up+SwiGLU as one
    // launch: each block walks the gate row and the matching up row over
    // one staged activation and writes silu(g)*u directly. Bit-exact vs
    // the multi<4,128>+swiglu split path (identical row walks, identical
    // epilogue expression). (gate_data, gate_scales, up_data, up_scales,
    // xq, xs, xsums, y, in_dim, out_dim, gate_dtype, up_dtype, stream)
    int (*kquant_gemv_w4a8_glu)(const void*, const void*, const void*,
                                const void*, const void*, const void*,
                                const void*, void*, uint32_t, uint32_t,
                                uint32_t, uint32_t, void*);
    // 325: qwen twin of addnorm_e4m3_row -- PLAIN residual add (no post-norm,
    // no stream scale) + pre-norm + row-e4m3 in one launch. Bit-identical to
    // add_rmsnorm_batch + quantize_e4m3_row.
    // (x_inout, proj, pre_w, q, row_scale, n, eps, rows, stream)
    int (*add_rmsnorm_e4m3_row)(void*, const void*, const void*, void*, void*,
                                uint32_t, float, uint32_t, void*);
    // 326: up-to-4 slices of one fused landing in a single launch.
    // (src, src_stride, rows, d0,o0,w0, d1,o1,w1, d2,o2,w2, d3,o3,w3, stream)
    int (*row_slice4)(const void*, uint32_t, uint32_t,
                      void*, uint32_t, uint32_t, void*, uint32_t, uint32_t,
                      void*, uint32_t, uint32_t, void*, uint32_t, uint32_t, void*);
    // 327: swiglu of a fused gate|up landing -> per-ROW e4m3, one launch.
    // (fused, q, row_scale, ff, rows, stream)
    int (*swiglu_e4m3_row)(const void*, void*, void*, uint32_t, uint32_t, void*);
    // ---- whisper decode lane  -------------------------------
    // 328: batched single-query flash-decoding attention over the slot K/V
    // planes, f16 or fp8-e4m3 per kv_dtype.
    // (q, qbias, k, v, slots, lens, out, part, kv_stride, kv_len_def,
    //  len_bias, n_heads, hd, batch, scale, kv_dtype, stream)
    int (*whisper_dec_attn)(const void*, const void*, const void*, const void*, const void*,
                            const void*, void*, void*, uint32_t, uint32_t, uint32_t,
                            uint32_t, uint32_t, uint32_t, float, uint32_t, void*);
    // 329: token embedding row + LEARNED position row, per slot.
    // (tok, postab, tokens, pos, x, d, batch, stream)
    int (*whisper_embed_pos)(const void*, const void*, const void*, const void*, void*,
                             uint32_t, uint32_t, void*);
    // 330: split a merged q|k|v landing, append K/V to the slot self-caches
    // at kv_dtype.
    // (qkv, bq, bv, q, kc, vc, slots, pos, d, ctx, batch, kv_dtype, stream)
    int (*whisper_qkv_split)(const void*, const void*, const void*, void*, void*, void*,
                             const void*, const void*, uint32_t, uint32_t, uint32_t,
                             uint32_t, void*);
    // 331: store a window's cross K or V into its slot plane at kv_dtype,
    // bias folded. (src, bias, dst, slots, rows, d, stride, batch, kv_dtype, stream)
    int (*whisper_kv_store)(const void*, const void*, void*, const void*, uint32_t, uint32_t,
                            uint32_t, uint32_t, uint32_t, void*);
    // 332: LayerNorm -> f16 landing. (x, w, b, out, rows, n, eps, stream)
    int (*whisper_ln_f16)(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                          float, void*);
    // 333: x += proj + bias, then the next pre-norm out of it, at f16.
    // (x, proj, bias, w, b, out, rows, n, eps, stream)
    int (*whisper_res_ln_f16)(void*, const void*, const void*, const void*, const void*,
                              void*, uint32_t, uint32_t, float, void*);
    // 334: bias + erf-GELU + f16 cast on the fc1 landing.
    // (x, bias, out, rows, n, stream)
    int (*whisper_bias_gelu_f16)(const void*, const void*, void*, uint32_t, uint32_t, void*);
    // 335: bias + SiLU + f16 cast on a macaron FFN landing.
    // (x, bias, out, rows, n, stream)
    int (*gs_bias_silu_f16)(const void*, const void*, void*, uint32_t, uint32_t, void*);
    // 336: bias + sigmoid-GLU over a [rows, 2*d] channel split -> [rows, d].
    // (x, bias, out, rows, d, stream)
    int (*gs_bias_glu)(const void*, const void*, void*, uint32_t, uint32_t, void*);
    // 337: centered depthwise conv over time + folded BatchNorm + SiLU, f16 out.
    // (x, w, bnw, bnb, out, rows, d, k, stream)
    int (*gs_dwconv_bn_silu_f16)(const void*, const void*, const void*, const void*, void*,
                                 uint32_t, uint32_t, uint32_t, void*);
    // 338: conformer blockwise attention with Shaw relative position embeddings.
    // (qkv, out, rel, rows, ctx, n_heads, hd, max_pos, scale, stream)
    int (*gs_conf_attn)(const void*, void*, const void*, uint32_t, uint32_t, uint32_t,
                        uint32_t, uint32_t, float, void*);
    // 339: bias + row softmax + f16 cast (the CTC branch head).
    // (x, bias, out, rows, n, stream)
    int (*gs_bias_softmax_f16)(const void*, const void*, void*, uint32_t, uint32_t, void*);
    // 340: x += s*(proj + bias), then the next pre-norm out of it, at f16.
    // (x, proj, bias, w, b, out, rows, n, s, eps, stream)
    int (*gs_res_ln_f16)(void*, const void*, const void*, const void*, const void*, void*,
                         uint32_t, uint32_t, float, float, void*);
    // 341: x = LN(x + s*(proj + bias)) in place, plus an f16 landing.
    // (x, proj, bias, w, b, out, rows, n, s, eps, stream)
    int (*gs_post_ln_f16)(void*, const void*, const void*, const void*, const void*, void*,
                          uint32_t, uint32_t, float, float, void*);
    // 342: gated rmsnorm + per-ROW e4m3 (DN out_proj decode arm).
    // d == 128, n_heads % 16 == 0; out nullable; bit-identical to
    // gated_rmsnorm + quantize_e4m3_row.
    // (x, z, w, out, q, rscale, batch, n_heads, d, eps, stream)
    int (*gated_rmsnorm_e4m3_row)(const void*, const void*, const void*, void*,
                                  void*, void*, uint32_t, uint32_t, uint32_t,
                                  float, void*);
    // 343: argmax + the runner-up + {log p(top1), p(probe), log p(top2), H2},
    // one pass. WIDENED in PLACE (was argmax_logprob_rows, a u32
    // out plus a [rows,2] stats): the slot keeps its position, but its name
    // and arity changed so every in-tree caller fails to COMPILE rather than
    // silently passing the old argument list - the whole consumer set is in
    // this repo (whisper's decode tick and its parity gate), so a rename is
    // cheaper than a second near-identical reduction to keep in parity.
    // WIDENED in PLACE again for the suppress list (mask_u32, n_mask <= 8):
    // ids the pick and the normaliser skip, the reference's SuppressTokens;
    // the probe still reads the unsuppressed distribution. Same rule: every
    // in-tree caller changes arity and fails to compile until updated.
    // (logits, out_u32, alt_u32, stats_f32, probe, mask_u32, n_mask, rows, n, stream)
    int (*argmax_top2_rows)(const void*, void*, void*, void*, uint32_t, const void*, uint32_t,
                            uint32_t, uint32_t, void*);
    // 344: whisper's ApplyTimestampRules over a logits block, in place.
    // (logits, state_u32, rows, vocab, eot, no_ts, ts_begin, max_init, stream)
    int (*whisper_ts_rules)(void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t,
                            uint32_t, uint32_t, void*);
    // 345: row_slice4's DN split with delta_gate folded into the ab parts -
    // slots 0/1 copy (mixed, z), the 2*n_heads ab cols at ab_off become
    // g/beta directly. Bit-identical to row_slice4 + delta_gate.
    // (src, stride, rows, d0, o0, w0, d1, o1, w1, ab_off, n_heads,
    //  ssm_a, dt_bias, g, beta, stream)
    int (*row_slice2_gate)(const void*, uint32_t, uint32_t, void*, uint32_t,
                           uint32_t, void*, uint32_t, uint32_t, uint32_t,
                           uint32_t, const void*, const void*, void*, void*,
                           void*);
    // flat-scale e4m3 expert lane: f32 -> e4m3 + per-32 f32 scale
    // (x, q, scale, n), and the sorted gate_up GEMM over per-ROW-scaled e4m3
    // weight planes (gate_data, gate_rs, up_data, up_rs, sorted_row,
    // block_expert, xq, xs, fq, fs, in_dim, ff, max_blocks, bm)
    int (*quantize_e4m3_b32f)(const void*, void*, void*, uint32_t, void*);
    int (*f8row_moe_gate_up_mma_geglu)(const void*, const void*, const void*,
                                       const void*, const void*, const void*,
                                       const void*, const void*, void*, void*,
                                       uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // same signature; epilogue emits e4m3 per-32 for the flat-scale down half
    int (*f8row_moe_gate_up_mma_geglu_f8)(const void*, const void*, const void*,
                                          const void*, const void*, const void*,
                                          const void*, const void*, void*, void*,
                                          uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // (down_data, down_rs, sorted_row, sorted_slot, block_expert, topk_w, fq,
    //  fs, part, ff, embd, n_active, max_blocks, bm)
    int (*f8row_moe_down_mma)(const void*, const void*, const void*, const void*,
                              const void*, const void*, const void*, const void*,
                              void*, uint32_t, uint32_t, uint32_t, uint32_t,
                              uint32_t, void*);
    // 350: conv-window VL store - each fresh span's last (k-1) pre-conv rows
    // into its slot's conv window, span (row0, take, slot, _) quads read from
    // device contents (chunk-tick graph capture).
    // (src, spans, win, n_spans, km1, conv_dim, stream)
    int (*conv_win_store_vl)(const void*, const void*, void*, uint32_t,
                             uint32_t, uint32_t, void*);
    // 351-354: BF16 dense weight planes - per-TENSOR quant dispatch for mixed
    // UD files (muse-glimmer ships token_embd/output/attn_k/attn_v
    // at bf16 next to Q8_0 everything else). Weights stay bf16 in DRAM,
    // activations f32, accumulation f32 - same class as the Q8_0 lane and
    // strictly more precise, so the same-weights parity target survives.
    // Layout matches the repacked Q8_0 planes: out rows of in_dim contiguous.
    // (w, bias, x, y, in_dim, out_dim, stream)
    int (*bf16_gemv_f32)(const void*, const void*, const void*, void*,
                         uint32_t, uint32_t, void*);
    // (w, bias, x, y, in_dim, out_dim, batch, stream)
    int (*bf16_gemm_f32)(const void*, const void*, const void*, void*,
                         uint32_t, uint32_t, uint32_t, void*);
    // bf16 -> f32 widen in the DequantF32Fn shape (32 elems/"block") so it
    // slots into the engine's dequant_for table
    int (*bf16_dequant_f32)(const void*, void*, uint64_t, void*);
    // bf16 twin of embed_gather_q8 (fused output scale, device token ids)
    int (*embed_gather_bf16)(const void*, const void*, void*, uint32_t,
                             uint32_t, float, void*);
    // 355-363: SiLU twins of the whole gated-FFN carrier set (-
    // muse-glimmer's FFN is SwiGLU where gemma4's is GeGLU). Each is the same
    // kernel instantiated on pd_glu_act<PD_ACT_SILU>; the GELU entries above
    // are untouched and still byte-for-byte what shipped. Separate slots
    // rather than an act argument because the table's growth rule is
    // append-only - an existing signature may never move.
    // (x, ff, rows, stream) - in-place fold over a [rows, 2*ff] concat row
    int (*swiglu_pair)(void*, uint32_t, uint32_t, void*);
    // (gu, q, scale, n_ff, rows, stream) - per-32 e4m3, concat plane
    int (*quantize_e4m3_swiglu2)(const void*, void*, void*, uint32_t, uint32_t,
                                 void*);
    // same, on the gu-INTERLEAVED plane (f8w_repack_lin_gui's layout)
    int (*quantize_e4m3_swiglu2i)(const void*, void*, void*, uint32_t, uint32_t,
                                  void*);
    // (gu, q, rscale, n_ff, rows, stream) - per-ROW e4m3 into a compact plane
    int (*quantize_e4m3_swiglu2_row)(const void*, void*, void*, uint32_t,
                                     uint32_t, void*);
    // nz-aware twin: gu is the fused GEMM's nz partial planes
    // (gu, q, rscale, n_ff, rows, nzp, stream)
    int (*quantize_e4m3_swiglu2_nz)(const void*, void*, void*, uint32_t,
                                    uint32_t, uint32_t, void*);
    // fused gu GEMM + SiLU-glu + per-32 e4m3 quant, the four plane classes:
    // strip/rowwise x per-32/per-channel. -2 = route not covered (caller
    // keeps the 2-launch chain), exactly the GELU entries' convention.
    // (wlin, xq, xs, q, qs, in_dim, out_dim, batch, stream)
    int (*f8_gemm_lin_gu_silu)(const void*, const void*, const void*, void*,
                               void*, uint32_t, uint32_t, uint32_t, void*);
    // (wlin, wse, xq, xs, q, qs, in_dim, out_dim, batch, stream)
    int (*f8_gemm_lin_gu_r_silu)(const void*, const void*, const void*,
                                 const void*, void*, void*, uint32_t, uint32_t,
                                 uint32_t, void*);
    // (wlin, xq, as_row, ws, q, qs, in_dim, out_dim, batch, stream)
    int (*f8_gemm_lin_gu_pc_silu)(const void*, const void*, const void*,
                                  const void*, void*, void*, uint32_t, uint32_t,
                                  uint32_t, void*);
    int (*f8_gemm_lin_gu_pc_r_silu)(const void*, const void*, const void*,
                                    const void*, void*, void*, uint32_t,
                                    uint32_t, uint32_t, void*);
    // 364-365: ROPE_TYPE_NORM twins of the two rope carriers this engine's
    // gemma4-shaped families use. muse-glimmer ropes NORM -
    // interleaved (2k, 2k+1) pairs - where gemma4, whose graph it shares,
    // ropes NEOX's half-split (k, k+half). Same angles either way; only the
    // pairing differs, and getting it wrong scrambles position on every
    // roped layer while still producing fluent-looking text.
    // (x, positions, factors, n_heads, head_dim, theta_scale, freq_scale,
    //  corr_low, corr_high, ext_factor, mscale, batch, stream)
    int (*rope_factors_batch_norm)(void*, const void*, const void*, uint32_t,
                                   uint32_t, float, float, float, float, float,
                                   float, uint32_t, void*);
    // fused QK-norm + rope, superset of batch3: `neox` joins i16/o16 as a
    // shape bit (1 = the half-split layout every earlier caller assumes).
    // (q, k, v, qw, kw, qn, kn, vn, positions, factors, n_head, n_kv,
    //  head_dim, eps, theta_scale, freq_scale, corr_low, corr_high,
    //  ext_factor, mscale, rows, i16, o16, neox, stream)
    int (*qkv_norm_rope_batch4)(const void*, const void*, const void*,
                                const void*, const void*, void*, void*, void*,
                                const void*, const void*, uint32_t, uint32_t,
                                uint32_t, float, float, float, float, float,
                                float, float, uint32_t, uint32_t, uint32_t,
                                uint32_t, void*);
    // fused QK-norm + rope, superset of batch4: `vnorm` says whether the V
    // slots get the weightless per-head RMS norm. gemma4 does (its reference
    // graph runs ggml_rms_norm on Vcur); muse-glimmer hands the raw Vcur to
    // build_attn and must not. Carried by the architecture, in no metadata key.
    // (q, k, v, qw, kw, qn, kn, vn, positions, factors, n_head, n_kv,
    //  head_dim, eps, theta_scale, freq_scale, corr_low, corr_high,
    //  ext_factor, mscale, rows, i16, o16, neox, vnorm, stream)
    int (*qkv_norm_rope_batch5)(const void*, const void*, const void*,
                                const void*, const void*, void*, void*, void*,
                                const void*, const void*, uint32_t, uint32_t,
                                uint32_t, float, float, float, float, float,
                                float, float, uint32_t, uint32_t, uint32_t,
                                uint32_t, uint32_t, void*);
    // kv_nra_rows2 + the same two arch constants (this kernel is batch5's
    // K/V half folded into the paged append, so it needs both).
    // (kp, vp, kw, k_pool, v_pool, positions, slots, factors, block_tables,
    //  blocks_per_slot, n_kv, head_dim, eps, theta_scale, freq_scale,
    //  corr_low, corr_high, ext_factor, mscale, rows, kv_dtype, i16, neox,
    //  vnorm, stream)
    int (*kv_nra_rows3)(const void*, const void*, const void*, void*, void*,
                        const void*, const void*, const void*, const void*,
                        uint32_t, uint32_t, uint32_t, float, float, float,
                        float, float, float, float, uint32_t, uint32_t,
                        uint32_t, uint32_t, uint32_t, void*);
    // gemma_qkv_nra2s + the three architecture constants its epilogue used to
    // hardcode: freq_scale (0 = NoPE, a bit-exact identity rotation), neox
    // (pair layout), vnorm (whether V is RMS-normed). This is the BATCHED
    // DECODE epilogue - prefill rides qkv_norm_rope_batch5 / kv_nra_rows3, so
    // a model whose graph disagreed with the old constants came out correct on
    // the prompt and wrong on every generated token.
    // (qp, kp, vp, wq_norm, wk_norm, q_out, kc, vc, positions, slots, factors,
    //  block_tables, bps, n_head, n_kv, head_dim, max_ctx, batch, eps,
    //  theta_scale, kv_dtype, qkv_stride, freq_scale, neox, vnorm, stream)
    int (*gemma_qkv_nra3)(void*, void*, void*, const void*, const void*,
                          void*, void*, void*, const void*, const void*,
                          const void*, const void*, uint32_t, uint32_t,
                          uint32_t, uint32_t, uint32_t, uint32_t, float, float,
                          uint32_t, uint32_t, float, uint32_t, uint32_t, void*);
    // 369: softmax(QK^T) over the encoder frames for NOMINATED cross-attention
    // heads - whisper's word-timing read-out. dec_attn is
    // flash-style and never materialises this; word timing is opt-in, so it
    // gets its own kernel rather than a cost on every decode.
    // (q, qbias, k, slots, heads, out, kv_stride, n_enc, n_heads, hd, n_sel,
    //  batch, scale, kv_dtype, stream)
    int (*whisper_xattn_probs)(const void*, const void*, const void*, const void*,
                               const void*, void*, uint32_t, uint32_t, uint32_t,
                               uint32_t, uint32_t, uint32_t, float, uint32_t, void*);
    // rope2d_neox plus the pair layout it used to hardcode. muse-glimmer's
    // vision tower ropes NORM (adjacent-element pairs) where gemma4v's ropes
    // NEOX - the ggml_rope_ext `mode` argument in the reference clip graph,
    // not a tuning knob and not in any GGUF key.
    // (x, pos_x, pos_y, n_tokens, n_heads, head_dim, theta_scale, neox, stream)
    int (*rope2d)(void*, const void*, const void*, uint32_t, uint32_t, uint32_t,
                  float, uint32_t, void*);
    // Pixel-shuffle merge: out[o][c*k + s] = src[idx[o*k + s]][c]. Distinct
    // from gather_rows_avg (which pools the k rows) and from a plain k-row
    // concat (which is spatial-outer, not channel-outer).
    // (src, idx, out, rows, k, width, stream)
    int (*pixel_shuffle_rows)(const void*, const void*, void*, uint32_t, uint32_t,
                              uint32_t, void*);
    //  (slot 374): (pool, vdim, positions, slots, block_tables,
    // blocks_per_slot, kv_dim, rows, stream)
    int (*vdim_sync)(const void*, void*, const void*, const void*, const void*,
                     uint32_t, uint32_t, uint32_t, void*);
    // slot 375: (vdim_base) -> registers the twin pool for the VD launcher
    int (*vdim_register)(void*);
    // slot 376: (run_offs, n_runs, max_n) -> arms the batched-runs prefill
    // attention for the current coalesced pass; null disarms
    int (*pf_runs_register)(const void*, unsigned int, unsigned int);
    // slot 378: bf16-in whole-row glu2 quantize (act: 0=gelu, 1=silu)
    int (*quantize_e4m3_glu2_row_b16)(const void*, void*, void*, unsigned int,
                                      unsigned int, unsigned int, void*);
    // slot 379: bf16 -> e4m3 + F32 per-row scale (bf16, f8_data, row_scale,
    // in_dim, out_dim, stream). The f32-scale sibling of bf16_to_f8r; what
    // lets a bf16 lm_head build an F8RowPlane and reach the f8t tile route.
    int (*bf16_to_f8row)(const void*, void*, void*, uint32_t, uint32_t, void*);
    // slot 380: SAM ViTDet attention with the decomposed relative-position
    // bias (DeepSeek-OCR's first tower). q/k/v/out are
    // [n_batch, side², heads, hd] f32; rh/rw are [side, side, hd] f32 host-
    // prepared per-geometry bias tables shared across the batch. Windowed
    // blocks pass n_batch = windows / side = 14, global blocks n_batch = views
    // / side = grid. -3 = shape not covered (hd or side over 64).
    // (q, k, v, rh, rw, out, n_batch, side, n_heads, hd, scale, stream)
    int (*sam_attn)(const void*, const void*, const void*, const void*,
                    const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                    float, void*);
    // slot 381: DeepSeek-greedy MoE router epilogue  - top-k
    // selection identical to moe_topk_batch, weights = full-softmax probs
    // (denominator over all n_expert, no renorm among the selected k).
    // -3 = shape not covered (n_expert > 256 or k > 16).
    // (logits [batch, n_expert], n_expert, k, out_idx, out_w, batch, stream)
    int (*moe_topk_softmax_all)(const void*, uint32_t, uint32_t, void*, void*,
                                uint32_t, void*);
    // slot 382: fused single-pass GQA-16 decode attention - FINAL
    // output, sink folded in-kernel, no partials/combine. Params =
    // attn_decode_batch_paged + pos_max:u32 after batch (host smem hint,
    // callers pass the kv_split_band ceiling). fp8/hd128/G16 only (rc -2),
    // rc -3 over the smem opt-in.
    int (*attn_decode_fused_gqa16)(const void*, const void*, const void*,
                                   const void*, void*, const void*, const void*,
                                   const void*, uint32_t, uint32_t, uint32_t,
                                   uint32_t, uint32_t, uint32_t, uint32_t,
                                   uint32_t, float, uint32_t, void*);
    // slot 383: in-house f16xf16->f32 tensor-core dense GEMM
    // (w, x, y, beta, in_dim, out_dim, batch, stream)
    int (*f16_gemm)(const void*, const void*, void*, float,
                    uint32_t, uint32_t, uint32_t, void*);
    // 384: ring twin of rope_norm_qk_append_paged - two position streams
    // (rope by true pos, append at the ring write slot) + a neox arg
    int (*rope_qk_append_paged_ring)(void*, void*, const void*, void*, void*,
                                     const void*, const void*, const void*,
                                     const void*, uint32_t, uint32_t, uint32_t,
                                     uint32_t, float, float, float, float,
                                     float, float, uint32_t, uint32_t,
                                     uint32_t, void*);
    // 385: residual-add + rmsnorm + Q8_0 quantize (dp4a-class e4m3 sibling)
    int (*add_rmsnorm_quant_q8_batch)(void*, const void*, const void*, void*,
                                      void*, void*, uint32_t, float, uint32_t,
                                      void*);
    // 386: swiglu + Q8_0 quantize, one warp per 32-block
    int (*swiglu_quant_q8)(const void*, const void*, void*, void*, uint32_t,
                           void*);
    // 387: OCR tower patch stem - u8 interleaved-RGB views to normalized f16
    // im2row rows in one gather
    // (pixels, out, mean0..2, std0..2, views, px, patch, stream)
    int (*ocr_patches_u8)(const void*, void*, float, float, float, float,
                          float, float, uint32_t, uint32_t, uint32_t, void*);
    // 388: split the encoder's fused q|k|v landing into three planes with
    // the q/v biases folded (- lets q,k,v run as one tc5p GEMM)
    // (qkv, bq|NULL, bv|NULL, q, k, v, d, rows, stream)
    int (*whisper_enc_qkv_split)(const void*, const void*, const void*, void*,
                                 void*, void*, uint32_t, uint32_t, void*);
    // 389: cross-K/V store off a layer-batched [rows, n_layer*d] landing -
    // dsts is a device array of n_layer plane pointers, bias the
    // concatenated [n_layer*d] plane or NULL
    // (src, bias|NULL, dsts, slots, rows, d, n_layer, stride, kv_dtype, stream)
    int (*whisper_kv_store_batch)(const void*, const void*, const void*,
                                  const void*, uint32_t, uint32_t, uint32_t,
                                  uint32_t, uint32_t, void*);
    // 390: decode-band multi-row bf16 GEMV, 2 <= batch <= 8. The
    // bf16 tile GEMM's grid is (out/64, batch/64) - at decode widths that is
    // out_dim/64 blocks TOTAL (4 for a 256-wide K/V plane), a latency-bound
    // serial K-loop on an idle machine. This is the GEMV-shaped twin: warp
    // per output row, 8 rows per block, acc[batch] against the [batch, in]
    // f32 activation rows. Params = bf16_gemm_f32; rc -2 outside the band.
    int (*bf16_gemv_mr_f32)(const void*, const void*, const void*, void*,
                            uint32_t, uint32_t, uint32_t, void*);
    // 391: bf16 tensor-core prefill GEMM, batch > 8. mma.sync
    // m16n8k16 with the f32 activations cast to bf16 in the smem stage - the
    // parity reference's own class (llama.cpp batched BF16 = cublasGemmEx
    // bf16xbf16, COMPUTE_32F). Params = bf16_gemm_f32; rc -2 outside the band
    // or on ragged in_dim (the f32-FMA tile stays the fallback there).
    int (*bf16_gemm_mma)(const void*, const void*, const void*, void*,
                         uint32_t, uint32_t, uint32_t, void*);
    // 392-396: PaddleOCR-VL tower elementwise fusions - each is
    // bit-identical to the 2-3 unfused ops it replaces (same IEEE order, one
    // final __float2half round); see vision.cuh's fusion header.
    // 392: LayerNorm writing f16 (params = layernorm, out is __half*)
    int (*layernorm_f16)(const void*, const void*, const void*, void*,
                         uint32_t, uint32_t, float, void*);
    // 393: bias + tanh-GELU + f16 store (x, bias, out_f16, rows, n, stream)
    int (*gelu_bias_f16)(const void*, const void*, void*, uint32_t, uint32_t, void*);
    // 394: erf twin of 393
    int (*gelu_erf_bias_f16)(const void*, const void*, void*, uint32_t, uint32_t, void*);
    // 395: residual + bias: x[r][i] += src[r][i] + bias[i]
    int (*add_bias_res)(void*, const void*, const void*, uint32_t, uint32_t, void*);
    // 396: mrope_vision with the q/k bias folded into the load
    // (x, bias, positions, n_tokens, n_heads, head_dim, theta_scale, stream)
    int (*mrope_vision_bias)(void*, const void*, const void*, uint32_t, uint32_t,
                             uint32_t, float, void*);
    // 397: modelopt NVFP4 checkpoint dequant - oracle/debug
    // primitive over the shipped triple (adjacent e2m1 nibbles, e4m3 per-16
    // scales, per-tensor f32 scale2), never a serving path
    // (data, scale, scale2, y_f32, in_dim, out_dim, stream)
    int (*nvf4_dequant)(const void*, const void*, float, void*, uint32_t,
                        uint32_t, void*);
    // 398: W4A16-class GEMV over a checkpoint NVFP4 plane -
    // f32 activations, prmt e2m1 decode, scale2 folded once post-reduction
    // (data, scale, bias|NULL, x, y, scale2, in_dim, out_dim, stream)
    int (*nvf4_gemv)(const void*, const void*, const void*, const void*,
                     void*, float, uint32_t, uint32_t, void*);
    // 399: GEMV over a checkpoint FP8 plane wrapped as a
    // per-row-f32-scale e4m3 image (nemotron mamba in/out_proj: the
    // per-TENSOR weight_scale broadcasts into the row array byte-exactly).
    // Warp-coherent 128-element steps, nvf4_gemv's geometry at 1 B/elem.
    // (data, rscale, x, y, in_dim, out_dim, stream)
    int (*f8r_gemv)(const void*, const void*, const void*, void*, uint32_t,
                    uint32_t, void*);
    // 400: mamba-2 decode conv step - pd_conv_step + a bias
    // term before the SiLU (nemotron's conv1d carries bias; GDN's does not)
    // (win, x_new, w, b, out, conv_dim, k, stream)
    int (*mamba_conv_step)(void*, const void*, const void*, const void*,
                           void*, uint32_t, uint32_t, void*);
    // 401: sequential mamba-2 SSD scan over a token span -
    // state [H, hd, S] f32 register-resident per thread-row, B/C group
    // broadcast is repeat_interleave (h / (H/G)), dt softplus + per-head
    // decay exp(dt*A) with A pre-transformed to -exp(A_log) at load,
    // D-skip fused into y. (state, xbc, dt, dt_stride, A, D, dt_bias, y,
    // n_tokens, n_heads, head_dim, d_state, n_groups, stream)
    int (*mamba2_scan_seq)(void*, const void*, const void*, uint32_t,
                           const void*, const void*, const void*, void*,
                           uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                           void*);
    // 402: grouped gated RMSNorm (Mixer2RMSNormGated): gate
    // first (x*silu(z), f32), variance per group of d/n_groups channels,
    // per-channel weight [d]. z rides a caller stride so it can live inside
    // the fused in_proj output rows. (x, z, z_stride, weight, out,
    // n_tokens, d, n_groups, eps, stream)
    int (*mamba_rmsnorm_gated_g)(const void*, const void*, uint32_t,
                                 const void*, void*, uint32_t, uint32_t,
                                 uint32_t, float, void*);
    // 403: token-batched NVFP4 MoE expert up GEMV + fused
    // squared-relu (nemotron experts have no gate matrix - relu(up)^2).
    // scale2 is a per-EXPERT f32 array; slots = batch*k, expert from idx.
    // Also serves the shared expert at k=1 with a constant zero idx.
    // (data, scale, scale2, idx, x, y, in_dim, ff, k, batch, stream)
    int (*nvf4_moe_up_relu2)(const void*, const void*, const void*,
                             const void*, const void*, void*, uint32_t,
                             uint32_t, uint32_t, uint32_t, void*);
    // 404: token-batched NVFP4 MoE expert down GEMV - combines
    // the k slots per token in fixed ascending order (deterministic), each
    // weighted topk_w[slot]*scale2[expert]; accumulate=1 adds onto y (the
    // shared-expert pass rides the same kernel with topk_w=1, k=1).
    // (data, scale, scale2, idx, topk_w, xr, y, ff, embd, k, batch,
    //  accumulate, stream)
    int (*nvf4_moe_down_acc)(const void*, const void*, const void*,
                             const void*, const void*, const void*, void*, void*,
                             uint32_t, uint32_t, uint32_t, uint32_t,
                             uint32_t, void*);
    // 405: slot 389's cross-K/V store off an audio-major batched
    // landing - row r -> slots[r / rows_per_slot]
    int (*whisper_kv_store_slots)(const void*, const void*, const void*,
                                  const void*, uint32_t, uint32_t, uint32_t,
                                  uint32_t, uint32_t, uint32_t, void*);
    // 406: bulk mamba-2 conv over a token span - the step
    // kernel's math with the window carried across T tokens in one launch,
    // reading the x|B|C span straight from the fused in_proj output rows
    // (x_off/x_stride). Bit-exact vs T serial steps. (Renumbered from 405
    // on rebase over the append - both sides appended.)
    // (win, xbc, x_off, x_stride, w, b, out, conv_dim, k, n_tokens, stream)
    int (*mamba_conv_seq)(void*, const void*, uint32_t, uint32_t,
                          const void*, const void*, void*, uint32_t,
                          uint32_t, uint32_t, void*);
    // 407: sorted-tile NVFP4 expert up + squared-relu ->
    // nvf4 requant over the moe_align BM=32 layout - the mxf4nvf4 MMA class
    // (W4A4 at prefill; decode stays on slot 403's GEMV). fq/fs are
    // sorted-position indexed, slot 408's direct B input.
    // (data, scale, scale2, sorted_row, block_expert, xq, xs, fq, fs,
    //  in_dim, ff, nb, stream)
    int (*nvf4_moe_up_relu2_bs)(const void*, const void*, const void*,
                                const void*, const void*, const void*,
                                const void*, void*, void*, uint32_t, uint32_t,
                                uint32_t, void*);
    // 408: sorted-tile NVFP4 expert down -> weighted
    // per-(token, slot) f32 partials at part[(tok*np + slt + slot_off)*embd]
    // - fold with moe_slot_combine (fixed slot order). topk_w NULL = 1.0
    // (the shared-expert pass); kw is topk_w's row stride.
    // (data, scale, scale2, sorted_row, sorted_slot, block_expert, topk_w,
    //  fq, fs, part, ff, embd, kw, np, slot_off, nb, stream)
    int (*nvf4_moe_down_bs)(const void*, const void*, const void*,
                            const void*, const void*, const void*,
                            const void*, const void*, const void*, void*,
                            uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                            uint32_t, void*);
    // 409 (decode rung): decode multi-task NVFP4 expert up +
    // squared-relu - one wave-dense launch over all k routed slots AND the
    // shared expert (act layout [k*ff_r | ff_s]), per-row math verbatim from
    // slot 403 (bit-identical rows, fused launch shape).
    // (rdata, rscale, rscale2, sdata, sscale, sscale2, idx, x, act,
    //  in_dim, ff_r, ff_s, k, stream)
    int (*nvf4_moe_up_relu2_mt)(const void*, const void*, const void*,
                                const void*, const void*, const void*,
                                const void*, const void*, void*, uint32_t,
                                uint32_t, uint32_t, uint32_t, void*);
    // 410 (decode rung): decode slot-split NVFP4 expert down ->
    // pre-weighted f32 partials at part[slot*embd + r] (shared expert =
    // slot k) - fold with moe_slot_combine (fixed ascending slot order).
    // Rung 4b: CTA-per-task split-K x4 inside, deterministic fixed-order
    // sums but regrouped vs the k=1 slot-404 fold (rel-to-rms gated).
    // (rdata, rscale, rscale2, sdata, sscale, sscale2, idx, topk_w, act,
    //  part, ff_r, ff_s, embd, k, stream)
    int (*nvf4_moe_down_part)(const void*, const void*, const void*,
                              const void*, const void*, const void*,
                              const void*, const void*, const void*, void*,
                              uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 411: capture-time f16 mmaf election gate - 0 declines the
    // mmaf fine-tile arm at pd_f16_gemm dispatch (election falls through to
    // GEMV/tc5g), 1 restores it. Read at LAUNCH/CAPTURE time, so it bakes
    // into any graph captured while set. Whisper's overlap routing captures
    // its mmaf-off decode variant behind this (mmaf x tc5p is the one
    // overlap-poison pairing). Returns 0. (Renumbered from 409 on rebase
    // over the decode-rung pair - both sides appended.)
    int (*f16_mmaf_set)(int);
    // 412-414 (stage A): batched decode steps over slot
    // arenas - the continuous-batching tick's per-slot state advance.
    // 412: conv step, windows arena [n_slots, k-1, conv_dim], row r of x
    // (stride/offset like conv_seq) advances slot slots[r]; bit-exact per
    // row vs mamba_conv_step.
    // (win, x, x_off, x_stride, slots, w, b, out, conv_dim, k, batch, stream)
    int (*mamba_conv_step_batch)(void*, const void*, uint32_t, uint32_t,
                                 const void*, const void*, const void*, void*,
                                 uint32_t, uint32_t, uint32_t, void*);
    // 413: single-token SSD scan step, states arena [n_slots, H, hd, S];
    // bit-exact per row vs mamba2_scan_seq at n_tokens=1.
    // (state, xbc, dt_raw, dt_stride, slots, A, D, dt_bias, y, batch,
    //  n_heads, head_dim, d_state, n_groups, stream)
    int (*mamba2_scan_step_batch)(void*, const void*, const void*, uint32_t,
                                  const void*, const void*, const void*,
                                  const void*, void*, uint32_t, uint32_t,
                                  uint32_t, uint32_t, uint32_t, void*);
    // 414: row-batched nvf4 GEMV twin (x [B, in], y [B, out], grid.y = B);
    // bit-exact per row vs nvf4_gemv.
    // (data, scale, bias, x, y, scale2, in_dim, out_dim, batch, stream)
    int (*nvf4_gemv_batch)(const void*, const void*, const void*, const void*,
                           void*, float, uint32_t, uint32_t, uint32_t, void*);
    // 415-416: Q8_0 single-plane expert up + squared-relu - the
    // nemotron_h_moe class (no gate matrix). Token-batched dp4a twin of
    // q8_0_moe_gate_up and sorted twin of q8_0_moe_gate_up_sorted (the
    // sorted one K-tail-guarded: in_dim % 32, not % 256).
    // (up_data, up_scale, idx, xq, xs, out, in_dim, ff, n_active, batch, stream)
    int (*q8_0_moe_up_relu2)(const void*, const void*, const void*, const void*,
                             const void*, void*, uint32_t, uint32_t, uint32_t,
                             uint32_t, void*);
    // (up_data, up_scale, sorted_row, block_expert, xq, xs, fused, in_dim,
    //  ff, max_blocks, stream)
    int (*q8_0_moe_up_relu2_sorted)(const void*, const void*, const void*,
                                    const void*, const void*, const void*, void*,
                                    uint32_t, uint32_t, uint32_t, void*);
    // 417 (spec core): scan_seq twin with a per-row state snapshot
    // (spec verify rollback). (state, xbc, dt_raw, dt_stride, A, D, dt_bias,
    // y, snap, n_tokens, n_heads, head_dim, d_state, n_groups, stream)
    int (*mamba2_scan_seq_snap)(void*, const void*, const void*, uint32_t,
                                const void*, const void*, const void*, void*,
                                void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                uint32_t, void*);
    // 418: strided-rows copy (conv-input snapshots for the verify commit).
    // (src, src_off, src_stride, dst, len, rows, stream)
    int (*copy_rows_strided)(const void*, uint32_t, uint32_t, void*, uint32_t,
                             uint32_t, void*);
    // 419: multi-row W4A16 nvf4 GEMM - gemv_batch's signature,
    // weight fragments decoded once per 16-row group instead of per row.
    int (*nvf4_gemm_mr)(const void*, const void*, const void*, const void*,
                        void*, float, uint32_t, uint32_t, uint32_t, void*);
    // slot 420: moe_topk_sigmoid_batch writing k+ns-wide rows,
    // lanes k.. append the shared pseudo-expert ids sh0.. with weight 1.0
    // (the shared-expert fold-in). Arch-generic SIMT.
    int (*moe_topk_sigmoid_batch_sh)(const void*, const void*, float, uint32_t,
                                     uint32_t, uint32_t, uint32_t, void*,
                                     void*, uint32_t, void*);
    // 421: gemma_qkv_nra3 twin reading PACKED bf16 q/k/v GEMM
    // planes (the b16-D election's p16 convention - same element indexing,
    // half the bytes; q_out and the KV appends are unchanged). Same argument
    // list as gemma_qkv_nra3; plane byte offsets are the caller's to halve.
    int (*gemma_qkv_nra3_b16)(void*, void*, void*, const void*, const void*,
                              void*, void*, void*, const void*, const void*,
                              const void*, const void*, uint32_t, uint32_t,
                              uint32_t, uint32_t, uint32_t, uint32_t, float,
                              float, uint32_t, uint32_t, float, uint32_t,
                              uint32_t, void*);
    // slot 422: tensor-core NVFP4 GEMM - gemv_batch's
    // signature, exact-dequant bf16 weights on m16n8k16 mma. The batched
    // lm_head class; not bit-comparable to 419/414 (bf16 activation cast +
    // mma reassociation).
    int (*nvf4_gemm_tc)(const void*, const void*, const void*, const void*,
                        void*, float, uint32_t, uint32_t, uint32_t, void*);
    // 423: attn_spec_batch_fin twin quantizing the
    // finalized rows in-kernel - arg 4 is the e4m3 plane, arg 5 the f32
    // per-row scales (fin's dead ml slot). -2 = geometry not covered
    // (caller keeps the f32 fin + standalone row quantize).
    int (*attn_spec_batch_fin_e4)(const void*, const void*, const void*,
                                  void*, void*, const void*, const void*,
                                  const void*, uint32_t, uint32_t, uint32_t,
                                  uint32_t, uint32_t, uint32_t, uint32_t,
                                  uint32_t, float, uint32_t, void*);
    // 424 (thin-k/v rung): fused q|k|v decode-band bf16 GEMM -
    // one launch over the load-time-concatenated [q;k;v] plane, segmented
    // store into the three y planes. Per out-row bit-identical to
    // bf16_gemm_mma on the matching segment. (w, x, yq, yk, yv, in_dim,
    // oq, okv, batch, stream); -2 = batch<2 or ragged in_dim.
    int (*bf16_qkv_gemm_mma)(const void*, const void*, void*, void*, void*,
                             uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 425: attn_spec_batch_fin twin storing the finalized
    // rows as e4m3 at STATIC scale 1.0 - arg 4 is the i8 quantized plane
    // (pf_e4q); the caller feeds the GEMM a ones xrs vector. Same accept
    // envelope as fin (same impl, extra sentinel bit); -2 = caller keeps
    // the f32 fin + standalone row quantize.
    int (*attn_spec_batch_fin_e4s)(const void*, const void*, const void*,
                                   void*, void*, const void*, const void*,
                                   const void*, uint32_t, uint32_t, uint32_t,
                                   uint32_t, uint32_t, uint32_t, uint32_t,
                                   uint32_t, float, uint32_t, void*);
    // 426: checkpoint-plane W4A4 GEMM - mxfp4_gemm_nv4's fp4 x
    // fp4 block-scale mma with the Nvf4Plane epilogue (acc*scale2, +bias
    // when present). (data, scale, bias, xq, xs, y, scale2, in_dim,
    // out_dim, batch, stream); xq/xs from quantize_nvf4[_swiglu]. cc-gated
    // with 414 (block-scale SASS).
    int (*nvf4_gemm_f4)(const void*, const void*, const void*, const void*,
                        const void*, void*, float, uint32_t, uint32_t,
                        uint32_t, void*);
    // 427: v2 of 426 - async scale planes, one barrier
    // per K-step, ring depth `st` (2 or 3; probe elected 3). Same signature
    // plus st before stream. Requires in_dim % 128 == 0.
    int (*nvf4_gemm_f4b)(const void*, const void*, const void*, const void*,
                         const void*, void*, float, uint32_t, uint32_t,
                         uint32_t, uint32_t, void*);
    // 428: split-K twin for machine-starved tile grids
    // (decode down: 40 CTAs). (data, scale, bias, xq, xs, part, y, scale2,
    // in_dim, out_dim, batch, sk, stream); part >= sk*batch*out_dim f32,
    // deterministic two-pass reduce owns the epilogue.
    int (*nvf4_gemm_f4s)(const void*, const void*, const void*, const void*,
                         const void*, void*, void*, float, uint32_t, uint32_t,
                         uint32_t, uint32_t, void*);
    // 429: KC=256 arm - half the barriers, 2x per-stage
    // flight, one 16 B scale cp.async per row. Same signature as 428 (sk=1
    // runs unsplit and ignores part). Requires in_dim % 256 == 0; bit-exact
    // vs 426/427 (identical global K order).
    int (*nvf4_gemm_f4c)(const void*, const void*, const void*, const void*,
                         const void*, void*, void*, float, uint32_t, uint32_t,
                         uint32_t, uint32_t, void*);
    // 430: TMA + mbarrier ring (kt3 shape: 8 consumer +
    // 4 producer warps, 4 tensor maps over the PLAIN layouts). The prefill
    // band: gate b2048 457->345 us, down 496->333. (data, scale, bias, xq,
    // xs, y, scale2, in_dim, out_dim, batch, stream); in_dim % 256 == 0;
    // bit-exact vs 426/427/429 (identical global K order).
    int (*nvf4_gemm_f4t)(const void*, const void*, const void*, const void*,
                         const void*, void*, float, uint32_t, uint32_t,
                         uint32_t, void*);
    // 431: tcgen05/TMEM decode attention - FINAL output
    // (batch-major rows in `out`, no partials/out_ml/combine; the caller
    // skips the combine when rc == 0). Params = attn_decode_batch_paged
    // (`sinks` accepted and ignored - gemma's -inf sinks are a no-op).
    // fp8-e4m3 paged KV, head_dim 256, group 2, swa_window > 0 only:
    // rc -2 = shape/arch not covered, rc -3 = smem over the opt-in.
    int (*attn_decode_tc5_paged)(const void*, const void*, const void*,
                                 const void*, void*, const void*, const void*,
                                 const void*, uint32_t, uint32_t, uint32_t,
                                 uint32_t, uint32_t, uint32_t, uint32_t, float,
                                 uint32_t, void*);
    // 434: device top-K prefilter for HOST-HEAD sampling rows -
    // (logits, params [rows x PdSampleRow, mode 4 = selected], out
    // [rows x k x 2 u32 = (id, raw-logit bits)], rows, n, k, stream).
    // The host runs its nucleus pipeline over the K-head instead of a
    // full-vocab readback (qwen3.x top-k/top-p defaults were 21.3 ms of
    // host sampling per c32 round). k <= 64; rc -2 = k out of range.
    int (*topk_rows)(const void*, const void*, void*, uint32_t, uint32_t,
                     uint32_t, void*);
    // 435: full-device truncation sampling - (logits, params
    // [PdSampleRow, mode 5 rows], trunc_params [rows x {k, top_p f32,
    // min_p f32, pad}], out [rows token ids], rows, n, stream). The host
    // sample_trunc_head pipeline runs on device; rows become zero-host.
    int (*sample_rows_t)(const void*, const void*, const void*, void*,
                         uint32_t, uint32_t, void*);
    // 436 (truncation stage c): GENERAL truncation sampling, mode 6 - same
    // signature/planes as 435 but no top-k bound: top-p only (nemotron's
    // published profile), min-p only, and combinations sample exactly via
    // the histogram quantile walk (build_nucleus top_k==0 semantics).
    int (*sample_rows_p)(const void*, const void*, const void*, void*,
                         uint32_t, uint32_t, void*);
    // 437: DECODE gated-delta recurrence with the split+qk-L2-norm
    // fused in - (conv [B, conv_dim], g [B,HV], beta [B,HV], slots,
    // states, out [B,HV,D], batch, n_k_heads, n_v_heads, head_dim(=128),
    // stream). Byte-identical to split_gqa_norm + recurrent_v2 at
    // n_tokens=1/no-snap; kills one kernel + the dq/dk/dv plane round
    // trip per GDN layer per round.
    int (*gated_delta_recurrent_v2f)(const void*, const void*, const void*,
                                     const void*, void*, void*, uint32_t,
                                     uint32_t, uint32_t, uint32_t, void*);
    // 438: conv_step_slots with x_new strided out of the DN
    // in-proj fused plane (wins, x_new, w, out, slots, batch, conv_dim, k,
    // x_stride, stream); bit-identical to slice-then-conv.
    int (*conv_step_slots_s)(void*, const void*, const void*, void*,
                             const void*, uint32_t, uint32_t, uint32_t,
                             uint32_t, void*);
    // 439: gated_rmsnorm with z strided out of the fused plane
    // (x, z, weight, out, n_rows, d, eps, z_stride, z_rows_per_b, stream).
    int (*gated_rmsnorm_s)(const void*, const void*, const void*, void*,
                           uint32_t, uint32_t, float, uint32_t, uint32_t,
                           void*);
    // 440: v2f with g/beta computed in-kernel from the fused
    // plane's alpha/beta columns (conv, fused, ab_off, fused_stride, ssm_a,
    // dt_bias, slots, states, out, batch, n_k_heads, n_v_heads, head_dim,
    // stream).
    int (*gated_delta_recurrent_v2f_g)(const void*, const void*, uint32_t,
                                       uint32_t, const void*, const void*,
                                       const void*, void*, void*, uint32_t,
                                       uint32_t, uint32_t, uint32_t, void*);
    // 441: VL conv+silu+qkv over the wave pass's packed fresh spans
    // (x, w, row0s, q, k, v, n_rows, n_k_heads, n_v_heads, s, k, stream);
    // row0s = per-row span-start plane; bit-identical to the per-span
    // offset launches it replaces.
    int (*causal_conv1d_silu_qkv_vl)(const void*, const void*, const void*,
                                     void*, void*, void*, uint32_t, uint32_t,
                                     uint32_t, uint32_t, uint32_t, void*);
    // 442 (glue rung): residual-add + rmsnorm + nvf4 quantize in
    // one row-per-CTA launch, replacing add_inplace + rmsnorm_batch +
    // quantize_nvf4 in nemotron's 23 MoE prologues per decode tick. Still
    // emits the f32 normed row (the router reads it). BIT-EXACT to the
    // three-kernel chain at the same nth.
    // (x, proj, w, out, q, scale, n, eps, batch, stream)
    int (*add_rmsnorm_quant_nvf4_batch)(void*, const void*, const void*, void*,
                                        void*, void*, uint32_t, float,
                                        uint32_t, void*);
    // 443-445 (scan rung): the f16 SSM-state class - state STORED
    // f16, computed f32, the numeric class of vLLM's
    // --mamba-ssm-cache-dtype float16. Same signatures as their f32 twins
    // (slots 4xx); `state` and `snap` are __half planes, so the arena and
    // the snap blob are half the bytes. Pure appends.
    // (state, xbc, dt_raw, dt_stride, A, D, dt_bias, y, n_tokens, n_heads,
    //  head_dim, d_state, n_groups, stream)
    int (*mamba2_scan_seq_f16)(void*, const void*, const void*, uint32_t,
                               const void*, const void*, const void*, void*,
                               uint32_t, uint32_t, uint32_t, uint32_t,
                               uint32_t, void*);
    // (..., y, snap, n_tokens, n_heads, head_dim, d_state, n_groups, stream)
    int (*mamba2_scan_seq_snap_f16)(void*, const void*, const void*, uint32_t,
                                    const void*, const void*, const void*,
                                    void*, void*, uint32_t, uint32_t, uint32_t,
                                    uint32_t, uint32_t, void*);
    // (state, xbc, dt_raw, dt_stride, slots, A, D, dt_bias, y, batch,
    //  n_heads, head_dim, d_state, n_groups, stream)
    int (*mamba2_scan_step_batch_f16)(void*, const void*, const void*, uint32_t,
                                      const void*, const void*, const void*,
                                      const void*, void*, uint32_t, uint32_t,
                                      uint32_t, uint32_t, uint32_t, void*);
    // 446-447 (scan rung): f16 state <-> the f32 checkpoint blob.
    // The prefix-cache pool/stage layout stays f32 so the restore path is
    // untouched; these convert at the arena boundary. Lossless both ways -
    // widening is exact and the narrowing only sees values that came from
    // f16. (src, dst, n_elems, stream)
    int (*ssm_state_widen)(const void*, void*, uint32_t, void*);
    int (*ssm_state_narrow)(const void*, void*, uint32_t, void*);
    // 448-449: QKC compact-bf16 q/k pair (conv emitter + vl chunked-GDN
    // reader; one caller-side latch drives both).
    int (*causal_conv1d_silu_qkv_vl_qkc)(const void*, const void*, const void*,
                                         void*, void*, void*, uint32_t,
                                         uint32_t, uint32_t, uint32_t,
                                         uint32_t, void*);
    int (*gated_delta_chunked_rs_vl_qkc)(const void*, const void*, const void*,
                                         const void*, const void*, void*,
                                         void*, void*, void*, void*, void*,
                                         const void*, uint32_t, const void*,
                                         uint32_t, uint32_t, uint32_t,
                                         uint32_t, uint32_t, void*);
    // 450: single-plane relu^2 decode-band expert up - the dec2
    //  class for nemotron_h_moe. Down reuses q8_0_moe_dn_dec2 unchanged.
    //  (up_data, up_scale, idx, xq, xs, out, in_dim, ff, n_active, batch,
    //   rows_pb (0 = elected), stream)
    int (*q8_0_moe_up_relu2_dec2)(const void*, const void*, const void*,
                                  const void*, const void*, void*, uint32_t,
                                  uint32_t, uint32_t, uint32_t, uint32_t,
                                  void*);
    // 451: quantize_q8 with relu(x)^2 folded in front of the
    //  per-32 amax - lets a squared-relu dense FFN (nemotron's shared expert)
    //  run its up plane on the plain q8 GEMM ladder. Bit-identical to
    //  relu^2-to-f32 followed by quantize_q8. (x, q, scale, n, stream)
    int (*quantize_q8_relu2)(const void*, void*, void*, uint32_t, void*);
    // 452-454 (lm_head repack rung): tile-major NVFP4 plane
    //  twins - the loader repacks a plane to [row_tile 128][k_stage 128]
    //  [row] (out padded to 128 and zero-filled, in_dim % 128 == 0) and
    //  these read that layout. Each is bit-exact vs its row-major twin
    //  (414 / 419 / the tcp arm of 422); same gemv_batch signature.
    int (*nvf4_gemv_batch_tm)(const void*, const void*, const void*,
                              const void*, void*, float, uint32_t, uint32_t,
                              uint32_t, void*);
    int (*nvf4_gemm_mr_tm)(const void*, const void*, const void*,
                           const void*, void*, float, uint32_t, uint32_t,
                           uint32_t, void*);
    int (*nvf4_gemm_tc_tm)(const void*, const void*, const void*,
                           const void*, void*, float, uint32_t, uint32_t,
                           uint32_t, void*);
    // 455-457 (fragment rung): FRAGMENT-layout plane twins - the
    //  tile-major blocks additionally permuted to [w][k16][g][u32 of a0..a3
    //  fragment bytes per lane] (scales stay tile-major). Bit-exact per
    //  class vs the _tm twins; same gemv_batch signature.
    int (*nvf4_gemv_batch_tf)(const void*, const void*, const void*,
                              const void*, void*, float, uint32_t, uint32_t,
                              uint32_t, void*);
    int (*nvf4_gemm_mr_tf)(const void*, const void*, const void*,
                           const void*, void*, float, uint32_t, uint32_t,
                           uint32_t, void*);
    int (*nvf4_gemm_tc_tf)(const void*, const void*, const void*,
                           const void*, void*, float, uint32_t, uint32_t,
                           uint32_t, void*);
    // slot 458: Q16xKv128 tensor-core decode attention (attn/fmha16.cuh).
    // Same params as attn_decode_fused_gqa16 minus pos_max - this arm chunks
    // the KV walk so its shared memory is constant in context.
    int (*attn_decode_fmha16)(const void*, const void*, const void*,
                              const void*, void*, const void*, const void*,
                              const void*, uint32_t, uint32_t, uint32_t,
                              uint32_t, uint32_t, uint32_t, uint32_t, float,
                              uint32_t, void*);
    // slot 459: DFlash2 grouped dynamic convolution (dflash.cuh). Wraps one
    // drafter sublayer; `side` picks the before/after half of the base kernel
    // and of the shared projection row. `out` must not alias `h`.
    int (*dflash_conv)(const void*, void*, const void*, const void*, uint32_t,
                       uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                       uint32_t, void*);
    // slot 460: unpack pd_topk_rows' (id, logit-bits) pairs into a flat id
    // plane for pd_kquant_gather, anchors appended at the tail.
    int (*dflash_cand_ids)(const void*, const void*, void*, uint32_t, uint32_t,
                           uint32_t, uint32_t, void*);
    // slot 461: DFlash2 candidate-selector walk - greedy forward pass over the
    // bilinear edge scores, one CTA per block. Applies the drafter's own logit
    // epilogue to the unary term (it is ADDED to a bilinear score, so the
    // monotone argument that lets greedy drafting skip it does not hold).
    int (*dflash_select)(const void*, const void*, const void*, const void*,
                         void*, float, float, uint32_t, uint32_t, uint32_t,
                         uint32_t, void*);
    // slot 462: spec-verify twin of
    // gated_delta_recurrent_v2 that neither snapshots nor writes the state
    // back - the live state stays at ROUND-START; out[] values are
    // bit-identical to v2's. Args: q,k,v,g,beta,slots,states(const),out,
    // batch,n_tokens,n_heads,head_dim,stream.
    int (*gated_delta_verify_hold)(const void*, const void*, const void*,
                                   const void*, const void*, const void*,
                                   const void*, void*, uint32_t, uint32_t,
                                   uint32_t, uint32_t, void*);
    // slot 463: commit-time recompute - re-runs the recurrence from the
    // round-start state over each row's accepted prefix (committed[b],
    // device-staged, capture-safe) on the stashed split/gate planes, one
    // final state writeback. Same fixed op order as v2, so the result is
    // bit-exact vs the per-token snapshot the old restore path picked.
    // Replaces state_restore_slots (+ the b x k1 snapshot allocation) on
    // the qwen35 spec path. Args: k,v,g,beta,slots,committed,states,
    // batch,n_tokens,n_heads,head_dim,stream.
    int (*gated_delta_commit_walk)(const void*, const void*, const void*,
                                   const void*, const void*, const void*,
                                   void*, uint32_t, uint32_t, uint32_t,
                                   uint32_t, void*);
    // slot 464: dflash async round - copy the block-draft picks from the
    // draft graph's row-major d_out into the MTP chain's i-major d_draft
    // layout, device-side (no host round-trip in the round).
    // Args: out, draft, n, rows, k_use, stream.
    int (*dflash_chain_picks)(const void*, void*, uint32_t, uint32_t,
                              uint32_t, void*);
    // slot 469: dflash conditioning fold (rung C) - the append
    // that norms for the drafter ring: per written row, k-norm (rmsnorm
    // math verbatim, nth elected from norm_batch like the rmsnorm launcher)
    // + NEOX yarn rope + paged f16 K/V store; replaces the per-layer
    // norm + rope + 2 x cuts kv_append train (~340 eager launches/round at
    // 32 live) with one launch per layer, pool bytes bit-identical.
    // Args: fk,fv,kw,pool_k,pool_v,rows_w,positions,slots,block_tables,
    // blocks_per_slot,n_kv,head_dim,eps,theta_scale,freq_scale,corr_low,
    // corr_high,ext_factor,mscale,nw,norm_batch,stream.
    int (*dflash_cond_append)(const void*, const void*, const void*, void*,
                              void*, const void*, const void*, const void*,
                              const void*, uint32_t, uint32_t, uint32_t,
                              float, float, float, float, float, float,
                              float, uint32_t, uint32_t, void*);
    // slot 470: DFlash2 SAMPLED selector walk (rung G) - the
    // greedy walk's twin with per-block 1/T (0 = argmax) + u32 seed; writes
    // the chosen token AND the row's K-way draft distribution q16[row*k+c].
    // Args: topk,pred,succ,hs,invt,seeds,out,q16,scale,cap,rank,k,rows,r,stream.
    int (*dflash_select_rs)(const void*, const void*, const void*, const void*,
                            const void*, const void*, void*, void*, float, float,
                            uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // slot 471: K-candidate canonical rejection-sampling verify resolve,
    // truncation-aware (mode-7 PdSampleRow rows; head + nucleus are the
    // mode-5 kernel's). Args: logits,params,trunc,meta,toks,cand,q16,out,
    // rows,n_blocks,k1,drows,k,n,stream.
    int (*dflash_rs_resolve)(const void*, const void*, const void*, const void*,
                             const void*, const void*, const void*, void*,
                             uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                             uint32_t, void*);
    // slots 472-477: NVFP4 MoE consumers over the TILED expert-plane layout
    // (moe/nvf4_st.cuh,  - the skinny-tile pair). 472/473 =
    // the BM=8 decode pair (pd_moe_align_bm(8) blocks), 474/475 = the BM=32
    // prefill twins, 476/477 = the r=1 mt-class GEMV twins. All six cc12-only;
    // the engine's tiled-layout election requires the full set (a tiled plane
    // must never exist without every consumer class able to read it).
    int (*nvf4_moe_up_relu2_st)(const void*, const void*, const void*,
                                const void*, const void*, const void*,
                                const void*, void*, void*, uint32_t, uint32_t,
                                uint32_t, void*);
    int (*nvf4_moe_down_st)(const void*, const void*, const void*, const void*,
                            const void*, const void*, const void*, const void*,
                            const void*, void*, uint32_t, uint32_t, uint32_t,
                            uint32_t, uint32_t, uint32_t, void*);
    int (*nvf4_moe_up_relu2_stw)(const void*, const void*, const void*,
                                 const void*, const void*, const void*,
                                 const void*, void*, void*, uint32_t, uint32_t,
                                 uint32_t, void*);
    int (*nvf4_moe_down_stw)(const void*, const void*, const void*, const void*,
                             const void*, const void*, const void*, const void*,
                             const void*, void*, uint32_t, uint32_t, uint32_t,
                             uint32_t, uint32_t, uint32_t, void*);
    int (*nvf4_moe_up_relu2_mtt)(const void*, const void*, const void*,
                                 const void*, const void*, const void*,
                                 const void*, const void*, void*, uint32_t,
                                 uint32_t, uint32_t, uint32_t, void*);
    int (*nvf4_moe_down_part_tt)(const void*, const void*, const void*,
                                 const void*, const void*, const void*,
                                 const void*, const void*, const void*, void*,
                                 uint32_t, uint32_t, uint32_t, uint32_t, void*);
    /// Capability marker: non-null iff the kquant family serves PD_KQ_Q40
    /// (the QAT lineage's native format). Pure append.
    int (*kquant_q40)(void);
    // 479/480: KV tier extent gather/scatter (kv-offload,
    // tier/xfer.cuh). Pure appends at the tail; slot presence is the
    // engine's tier-transfer capability probe.
    int (*kv_gather_blocks)(const void*, const void*, void*,
                            unsigned long long, unsigned long long, uint32_t,
                            uint32_t, void*);
    int (*kv_scatter_blocks)(const void*, const void*, const void*,
                             unsigned long long, unsigned long long, uint32_t,
                             uint32_t, void*);
    // 481: b=1 GEMV over the tile-linear boxes (non-KV-overhead R2.2) - the
    // kernel that lets a plane class serve every width from one resident
    // format, so its Q8_0 twin can be reclaimed.
    // (wlin, x, part, y, ticket, in_dim, out_dim, stream)
    int (*f8lin_gemv)(const void*, const void*, void*, void*, void*, uint32_t,
                      uint32_t, void*);
    // 482: granite's f32/Q8 residual fusion -
    // scale_add + rmsnorm_batch + quantize_q8_sums in one launch, carrying
    // the residual_multiplier the existing fused norms have no room for.
    // Pure append at the tail; slot presence is the capability probe.
    // (x, proj, w, xn, q, scale, sums, n, batch, eps, res_scale, stream)
    int (*add_rmsnorm_q8_xn)(void*, const void*, const void*, void*, void*,
                             void*, void*, uint32_t, uint32_t, float, float,
                             void*);
    // 483/484: v2 ring twins of the sorted q8 MMA pair (S-stage cp.async
    // ring + live-quarter skip). Same
    // signatures as 480/481-era pair; bitwise on live outputs; bm must be
    // 32 (NotSupported otherwise), down additionally needs ff % 64.
    int (*q8_0_moe_gate_up_mma2_geglu)(const void*, const void*, const void*,
                                       const void*, const void*, const void*,
                                       const void*, const void*, void*, void*,
                                       uint32_t, uint32_t, uint32_t, uint32_t,
                                       void*);
    int (*q8_0_moe_down_mma2)(const void*, const void*, const void*,
                              const void*, const void*, const void*,
                              const void*, const void*, void*, uint32_t,
                              uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 485: write-out slot combine - bitwise the memset+combine chain
    int (*moe_slot_combine_init)(const void*, void*, uint32_t, uint32_t,
                                 uint32_t, void*);
    // 486: K-split decode router matvec (w, x, scratch, out, in, out, b, s)
    int (*matvec_f32_ks)(const void*, const void*, void*, void*, uint32_t,
                         uint32_t, uint32_t, void*);
    // 487: head+router+topk fusion (x, gamma, pre2, rw, dscale, pn, q, qs,
    // idx, w, n, n_expert, k, eps, batch, stream) - bit-identical chain
    int (*moe_head_router)(const void*, const void*, const void*, const void*,
                           const void*, void*, void*, void*, void*, void*,
                           uint32_t, uint32_t, uint32_t, float, uint32_t,
                           void*);
    // 488: v5 gate_up (small-CTA BM16/BN64 port; same signature class)
    int (*q8_0_moe_gate_up_mma3_geglu)(const void*, const void*, const void*,
                                       const void*, const void*, const void*,
                                       const void*, const void*, void*, void*,
                                       uint32_t, uint32_t, uint32_t, uint32_t,
                                       void*);
    // 489: pair map (srow32, sslot32, map, n_active, srp32, stream)
    int (*moe_pair_map)(const void*, const void*, void*, uint32_t, uint32_t,
                        void*);
    // 490: q8 GEGLU remap quantize (gu, srow128, sslot128, map, fq, fs,
    // n_ff, n_active, srp128, act, stream)
    int (*quantize_q8_geglu_remap)(const void*, const void*, const void*,
                                   const void*, void*, void*, uint32_t,
                                   uint32_t, uint32_t, uint32_t, void*);
    // 491: tail+combine fold (x, proj, part, pn1, pn2, postw, n, n_active,
    // eps, os, batch, stream)
    int (*moe_tail_combine)(void*, const void*, const void*, const void*,
                            const void*, const void*, uint32_t, uint32_t,
                            float, float, uint32_t, void*);
    // slot 492: merged q|k|v NVFP4 GEMV. One grid over up to three checkpoint
    // planes sharing one x -- the small-out_dim occupancy fix (granite k/v at
    // out 1024 are 128 CTAs on 188 SMs). Pure append at the tail; slot
    // presence is the capability probe.
    // (segs, x, in_dim, n_segs, stream)
    int (*nvf4_gemv_multi)(const void*, const void*, uint32_t, uint32_t, void*);
    int (*add_rmsnorm_scaled_batch)(void*, const void*, const void*, void*,
                                    uint32_t, float, uint32_t, void*, float);
    // hibatch lane M1: hb head+router+topk (8-token blocks, bf16 smem rows,
    // rw plane read once per 8 tokens). Signature == moe_head_router.
    int (*moe_head_router_hb)(const void*, const void*, const void*, const void*,
                              const void*, void*, void*, void*, void*, void*,
                              uint32_t, uint32_t, uint32_t, float, uint32_t,
                              void*);
    // P1-2: per-128 activation-scale pair (head producer + mma2g consumer)
    int (*moe_head_xg)(const void*, const void*, const void*, void*, void*,
                       void*, void*, uint32_t, float, uint32_t, void*);
    int (*q8_0_moe_gate_up_mma2g_geglu)(const void*, const void*, const void*,
                                        const void*, const void*, const void*,
                                        const void*, const void*, void*, void*,
                                        uint32_t, uint32_t, uint32_t, uint32_t,
                                        void*);
    // P1-1: bf16 partials pair
    int (*q8_0_moe_down_mma2_pbf16)(const void*, const void*, const void*,
                                    const void*, const void*, const void*,
                                    const void*, const void*, void*, uint32_t,
                                    uint32_t, uint32_t, uint32_t, uint32_t,
                                    void*);
    int (*moe_tail_combine_bf16)(void*, const void*, const void*, const void*,
                                 const void*, const void*, uint32_t, uint32_t,
                                 float, float, uint32_t, void*);
    // B3-1: cooperative router stage (matvec+topk in one kernel)
    int (*moe_router_stage)(const void*, const void*, void*, const void*,
                            void*, void*, uint32_t, uint32_t, uint32_t,
                            uint32_t, void*);
    // P1 dn64: per-64 Y-scale pair - gu GEGLU quantize at ff/64 scale
    // stride + down pair-grouped fold; the down fn takes a trailing pbf16
    // flag (P1-1 composition).
    int (*q8_0_moe_gate_up_mma2g_y64_geglu)(const void*, const void*, const void*,
                                            const void*, const void*, const void*,
                                            const void*, const void*, void*, void*,
                                            uint32_t, uint32_t, uint32_t, uint32_t,
                                            void*);
    int (*q8_0_moe_down_mma2_fs64)(const void*, const void*, const void*,
                                   const void*, const void*, const void*,
                                   const void*, const void*, void*, uint32_t,
                                   uint32_t, uint32_t, uint32_t, uint32_t,
                                   uint32_t, void*);
    // v3t: TMA-staged v2 ring twins - bitwise, sm_90+
    // (resolver NULLs below cc 9). gate_up: v2 sig + n_expert before
    // max_blocks; down: v2 sig + n_expert before n_active.
    int (*q8_0_moe_gate_up_mma2t_geglu)(const void*, const void*, const void*,
                                        const void*, const void*, const void*,
                                        const void*, const void*, void*, void*,
                                        uint32_t, uint32_t, uint32_t, uint32_t,
                                        uint32_t, void*);
    int (*q8_0_moe_down_mma2t)(const void*, const void*, const void*,
                               const void*, const void*, const void*,
                               const void*, const void*, void*, uint32_t,
                               uint32_t, uint32_t, uint32_t, uint32_t,
                               uint32_t, void*);
    // g2 (slot 504): token-major gate_up at bm=16, fq/fs written at bm32
    // rows via the pair map - bitwise to v2, decode widths only.
    int (*q8_0_moe_gate_up_g2_geglu)(const void*, const void*, const void*,
                                     const void*, const void*, const void*,
                                     const void*, const void*, const void*,
                                     const void*, void*, void*, uint32_t,
                                     uint32_t, uint32_t, uint32_t, uint32_t,
                                     uint32_t, void*);
    // dual-output align (slot 505): bm32 CSR + bm16 CSR + pair map in one
    // launch (g2 lane).
    int (*moe_align_dual)(const void*, void*, void*, void*, void*, void*,
                          void*, void*, uint32_t, uint32_t, uint32_t,
                          uint32_t, uint32_t, void*);
    // qwen4_exp family (slots 506-514) - Qwen3.8-Flash-Next new math. See
    // src/qwen4exp.cuh; ground truth is paddock-kernels reference::qwen4exp.
    // 506: grouped RMSNorm with the Gemma (1+w) FMA affine (hyper-connection
    // state: 4 streams normalized independently, weight spans the full width).
    int (*q4x_group_norm_1p)(const void*, const void*, void*, void*, uint32_t,
                             uint32_t, uint32_t, float, void*);
    // 507: hyper-connection mix reduce - Sum_s sigmoid(gate)*xn / hc.
    int (*q4x_hc_mix)(const void*, const void*, void*, void*, uint32_t, uint32_t,
                      uint32_t, void*);
    // 508: hyper-connection combine - H[s] += block_out * 2*sigmoid(inj/hc).
    int (*q4x_hc_combine)(void*, const void*, const void*, uint32_t, uint32_t,
                          uint32_t, void*);
    // 509: in-place silu after a scalar scale (the low-rank mix's /hc).
    int (*q4x_scale_silu)(void*, uint32_t, float, void*);
    // 510: PLE per-stream gate - sigmoid(signed_sqrt(K.Q/sqrt(hidden))) * V.
    int (*q4x_ple_gate)(const void*, const void*, const void*, void*, uint32_t,
                        uint32_t, uint32_t, void*);
    // 511: causal depthwise conv1d+silu with DILATION (PLE k=4 dilation 3).
    int (*q4x_conv_dil)(const void*, const void*, void*, uint32_t, uint32_t,
                        uint32_t, uint32_t, void*);
    // 512: one-token twin of 511 off a carried (k-1)*dil window.
    int (*q4x_conv_dil_step)(const void*, const void*, const void*, void*,
                             uint32_t, uint32_t, uint32_t, void*);
    // 513: GDN output gated norm, plain w and a SIGMOID gate (the pack's
    // pd_gated_rmsnorm is the qwen3.5 shape and gates with SILU).
    int (*q4x_gdn_gated_norm)(const void*, const void*, const void*, void*,
                              void*, uint32_t, uint32_t, float, void*);
    // 514: GDN conv-output split with REPEAT_INTERLEAVE key-head widening
    // (raw safetensors order; the pack's own split kernels use the GGUF
    // lane's %-mapping, which cannot express this map).
    int (*q4x_gdn_split_widen)(const void*, void*, void*, void*, uint32_t,
                               uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 515: shared-expert fold - y[r,:] += x[r,:] * sigmoid(s[r]) (a SCALAR
    // per-row gate; mul_sigmoid is the elementwise-gate op, not this).
    int (*q4x_add_gated_row)(void*, const void*, const void*, uint32_t,
                             uint32_t, void*);
    // 516: NVFP4 MoE gate+up GEMV with a fused swiglu - this family's experts
    // carry both planes; every other nvf4 expert consumer here is nemotron's
    // gate-matrix-free relu2.
    int (*q4x_moe_gu_swiglu)(const void*, const void*, const void*, const void*,
                             const void*, const void*, const void*, const void*,
                             void*, uint32_t, uint32_t, uint32_t, uint32_t,
                             void*);
    // 517: hyper-connection combine FUSED with the grouped (1+w) norm that
    // always follows it - one launch, one pass over the 4-stream state.
    int (*q4x_combine_norm)(void*, const void*, const void*, const void*, void*,
                            uint32_t, uint32_t, uint32_t, float, void*, void*);
    // granite fused wqkv (f8row class): one mma over the q|k|v-concat plane
    // into K-split partials, then combine + NORM-rope + paged append in one
    // kernel. (data, w_rowscale, xq, x_rowscale, part, q_out, k_pool, v_pool,
    // positions, slots, block_tables, blocks_per_slot, in_dim, n_heads,
    // n_kv, head_dim, 6x yarn, batch, kv_dtype, stream)
    int (*f8row_gemm_mma_qkv_norm_paged)(
        const void*, const void*, const void*, const void*, void*, void*,
        void*, void*, const void*, const void*, const void*, uint32_t,
        uint32_t, uint32_t, uint32_t, uint32_t, float, float, float, float,
        float, float, uint32_t, uint32_t, void*);
    // rope-only twin over an already-computed fused-qkv plane (pf-side rung):
    // (part, q_out, k_pool, v_pool, positions, slots, block_tables, bps,
    // n_heads, n_kv, head_dim, 6x yarn, batch, kv_dtype, stream)
    int (*f8row_qkv_rope_norm_from_y_paged)(
        const void*, void*, void*, void*, const void*, const void*,
        const void*, uint32_t, uint32_t, uint32_t, uint32_t, float, float,
        float, float, float, float, uint32_t, uint32_t, void*);
    // two-segment decode GEMM (gate|up as one grid): (d0, w0, d1, w1, xq, xrs,
    // y0, y1, in_dim, out_dim, batch, stream); returns 100 when it declines
    int (*f8row_gemm2)(const void*, const void*, const void*, const void*,
                       const void*, const void*, void*, void*, uint32_t, uint32_t,
                       uint32_t, void*);
    // prefill swiglu + e4m3-row quant: (gate, up, q, rscale, n_ff, batch, stream)
    int (*swiglu_quant_e4m3_row)(const void*, const void*, void*, void*, uint32_t,
                                 uint32_t, void*);
    // norm -> e4m3-row quant fusion: (x, w, xn, q, rscale, n, eps,
    // batch, stream); 100 = declined
    int (*rmsnorm_quant_e4m3_row)(const void*, const void*, void*, void*, void*, uint32_t,
                                  float, uint32_t, void*);
    // (x, proj, w, xn, q, rscale, n, eps, pscale, batch, stream); 100 = declined
    int (*add_rmsnorm_scaled_quant_e4m3_row)(void*, const void*, const void*, void*, void*,
                                             void*, uint32_t, float, float, uint32_t, void*);
    // 523: nvf4 split GEMM leaving RAW K-split partials (no fold, no epilogue):
    // (data, scale, xq, xs, part, in_dim, out_dim, batch, sk>=2, stream)
    int (*nvf4_gemm_f4c_raw)(const void*, const void*, const void*, const void*, void*,
                             uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 524: combine nz raw partial planes (+ part_scale after the fold) +
    // NORM-rope + paged K/V append: (part, nz, part_scale, q_out, k_pool,
    // v_pool, positions, slots, block_tables, bps, n_heads, n_kv, head_dim,
    // 6x yarn, batch, kv_dtype, stream)
    int (*qkv_rope_norm_from_parts_paged)(
        const void*, uint32_t, float, void*, void*, void*, const void*, const void*,
        const void*, uint32_t, uint32_t, uint32_t, uint32_t, float, float, float,
        float, float, float, uint32_t, uint32_t, void*);
    // 525: swiglu over a merged [rows, 2*ff] gate|up plane straight into the
    // nvf4 down-input staging: (fused, q, scale, ff, n_rows, stream)
    int (*swiglu_fused_nvf4)(const void*, void*, void*, uint32_t, uint32_t, void*);
    // 526: decode narrow-tile W4A4 GEMM (BN=32, 2 CTA/SM), batch<=32:
    // (data, scale, bias, xq, xs, part, y, scale2, in, out, batch, sk, stream)
    int (*nvf4_gemm_f4cn)(const void*, const void*, const void*, const void*,
                          const void*, void*, void*, float, uint32_t, uint32_t,
                          uint32_t, uint32_t, void*);
    // 527: f4cn raw-partials twin (no reduce) for the reduce-fold
    int (*nvf4_gemm_f4cn_raw)(const void*, const void*, const void*, const void*,
                              const void*, void*, float, uint32_t, uint32_t,
                              uint32_t, uint32_t, void*);
    // 528: add_rmsnorm_scaled from raw split-K partials
    int (*add_rmsnorm_scaled_from_parts)(void*, const void*, const void*, void*,
                                         const void*, uint32_t, float, uint32_t,
                                         float, float, uint32_t, void*);
    // 529 (nvf4 decode fold-2): residual fold of `nz` raw split-K
    // partials + rmsnorm + nvf4 quant in one launch. acc_sel 0 = the
    // add_rmsnorm family (f32 acc, f32 divide), 1 = the rmsnorm_batch family
    // (pd_norm_acc_mode(), double divide). `out` (f32 normed row) may be null.
    // (x, part, w, out, bias, q, scale, n, eps, batch, pscale, scale2, nz,
    //  acc_sel, stream)
    int (*add_rmsnorm_quant_nvf4_from_parts)(void*, const void*, const void*, void*,
                                             const void*, void*, void*, uint32_t,
                                             float, uint32_t, float, float, uint32_t,
                                             uint32_t, void*);
    // 530: gate|up raw partials fold + swiglu + nvf4 quant of the
    // down input: (part, bias, q, scale, ff, n_rows, scale2, nz, stream)
    int (*swiglu_quant_nvf4_from_parts)(const void*, const void*, void*, void*,
                                        uint32_t, uint32_t, float, uint32_t, void*);
    // 531: f4cn tile with a deep cp.async ring (st = 3|4) for
    // the small-out short-K decode shapes: (data, scale, bias, xq, xs, part,
    // y, scale2, in, out, batch, sk, st, rt, stream); sk == 1 unsplit -> y; rt 64|128 row tile
    int (*nvf4_gemm_f4cd)(const void*, const void*, const void*, const void*,
                          const void*, void*, void*, float, uint32_t, uint32_t,
                          uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 532: its raw-partials twin, sk >= 1 slices, no reduce, no scale2
    int (*nvf4_gemm_f4cd_raw)(const void*, const void*, const void*, const void*,
                              const void*, void*, float, uint32_t, uint32_t,
                              uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 533: f4t with the swiglu + nvf4-quant EPILOGUE over an
    // interleaved gate|up plane (rows 2j/2j+1 = gate_j/up_j): writes the down
    // GEMM's q [batch, ff/2] and qs [batch, ff/16] directly, no f32 landing.
    // (data, scale, xq, xs, q, qs, scale2, in, out = 2*ff, batch, stream)
    int (*nvf4_gemm_f4t_swq)(const void*, const void*, const void*, const void*,
                             void*, void*, float, uint32_t, uint32_t, uint32_t, void*);
    // 534-536: the interleaved-plane twins of swiglu_fused (f32),
    // swiglu_fused_nvf4, swiglu_quant_nvf4_from_parts -- same signatures
    int (*swiglu_fused_il)(const void*, void*, uint32_t, uint32_t, void*);
    int (*swiglu_fused_nvf4_il)(const void*, void*, void*, uint32_t, uint32_t, void*);
    int (*swiglu_quant_nvf4_from_parts_il)(const void*, const void*, void*, void*,
                                           uint32_t, uint32_t, float, uint32_t, void*);
    // 518: narrow-K arm of the bf16 GEMV - one warp per output row, 8 rows per
    // block. For planes whose in_dim is far below the stock kernel's 2048-wide
    // per-block walk (the hyper-connection up plane, in=320 out=10240).
    int (*bf16_gemv_nk_f32)(const void*, const void*, const void*, void*,
                            uint32_t, uint32_t, void*);
    // 519: batch-1 split-K f32 matvec, deterministic combine, caller-owned
    // partials/counters scratch. For skinny-out decode planes whose one-block-
    // per-row launch cannot fill the die.
    int (*matvec_f32_sk)(const void*, const void*, void*, void*, void*,
                         uint32_t, uint32_t, uint32_t, void*);
    // 520: bf16 GEMV with a fused `silu(v * inv)` epilogue over the first
    // `silu_rows` output rows; the tail passes through. Folds the qwen4_exp
    // hyper-connection scale+silu into the down projection.
    int (*bf16_gemv_silu_f32)(const void*, const void*, const void*, void*,
                              void*, uint32_t, uint32_t, uint32_t, float, void*);
    // 521: per-SLOT dilated conv window step (PLE). This was the only decode-walk
    // entry still single-sequence - pd_conv_step_slots,
    // pd_gated_delta_recurrent_slots, kv_append_batch and attn_decode_batch all
    // already took a slot vector.
    // 522: multi-row narrow-K GEMV - the batch>1 arm of slot 518.
    int (*bf16_gemv_nk_mr_f32)(const void*, const void*, const void*, void*,
                               uint32_t, uint32_t, uint32_t, void*);
    int (*q4x_conv_dil_step_slots)(const void*, const void*, const void*, void*,
                                   const void*, uint32_t, uint32_t, uint32_t,
                                   uint32_t, void*);
    // 529: one launch over a plane folding two projections, segmented store.
    // The q|k|v arm cannot serve a 2-segment plane: its launcher computes the
    // fused row count as oq + 2*okv and would read past the end.
    int (*bf16_seg2_gemm_mma)(const void*, const void*, void*, void*, uint32_t,
                              uint32_t, uint32_t, uint32_t, void*);
    // 530-531: the hyper-connection MIX tail folded into the up-GEMM epilogue.
    // 530 permutes the up plane once at load so the hc mean lands in registers;
    // 531 is the fused GEMM, which never materialises the gate plane.
    int (*bf16_hcmix_permute)(const void*, void*, uint32_t, uint32_t, uint32_t,
                              void*);
    int (*bf16_hcmix_gemm)(const void*, const void*, const void*, void*,
                           uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 532: PLE n-gram row gather off the device-resident 51.2 GB fp8 table.
    // The host twin is a random read over a 51.2 GB mmap (16 x 160 B per
    // token, uniform over 320M rows) and it is what made prefill ticks run
    // 0.9-48 s on the serve ladder. vLLM keeps the table device-resident.
    int (*q4x_ple_gather)(const void*, const void*, void*, float, uint32_t,
                          uint32_t, uint32_t, void*);
    // 533: per-slot dilated conv step over a POSITION-indexed ring window,
    // with the window advance fused in. Replaces 1 + 3*rows launches per tick
    // whose offsets came from the host slot set - which is what pinned the
    // captured decode graph to one slot set.
    int (*q4x_conv_dil_step_ring)(const void*, void*, const void*, void*,
                                  const void*, const void*, uint32_t, uint32_t,
                                  uint32_t, uint32_t, void*);
    // 534: n_runs INDEPENDENT sequences through the gated-delta recurrence in
    // one launch, each against its own slot's carried state. The single-run
    // kernel grids 48 blocks on a 148-SM die, so a serially-prefilled
    // admission wave pays a 32%-occupied 195.9 us launch per layer per prompt.
    int (*gated_delta_recurrent_runs)(const void*, const void*, const void*,
                                      const void*, const void*, void*, void*,
                                      const void*, const void*, const void*,
                                      uint32_t, uint32_t, uint32_t, void*);
    // 535: co-residency gate for the f16 tensor-core lane. 0 = "another kernel
    // may be resident" -> the tc5g/tc5gp K-split clamps to 1, which makes its
    // cross-CTA spin on pd_f16ks_flags unreachable, and the ::2 duo declines.
    // Read at DISPATCH time, so it bakes into a graph captured while clear.
    int (*f16_ksplit_set)(int);
    // 536: pd_attn_decode_batch with the parallel-score walk. Same signature.
    // A separate slot because the score's summation order differs, so it is
    // not bit-identical to the shipped walk every other family is gated on.
    int (*attn_decode_batch_ps)(const void*, const void*, const void*, const void*, void*,
                                const void*, const void*, uint32_t, uint32_t, uint32_t,
                                uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t,
                                void*);
    // 537: FMHA-style decode attention. Same signature as 536. Every warp
    // carries its own key stream and its own (m, l, acc) in registers, so the
    // tile walk's per-16-key barriers disappear and shared holds only the
    // final cross-warp merge. head_dim 128/256 only; other head_dims must
    // stay on the walk (the guard returns non-zero). Its own numeric class.
    int (*attn_decode_fmha)(const void*, const void*, const void*, const void*, void*,
                            const void*, const void*, uint32_t, uint32_t, uint32_t,
                            uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t,
                            void*);
    // slot 577
    int (*moe_topk_batch_s)(const void*, const void*, uint32_t, uint32_t, uint32_t, void*, void*, uint32_t, void*);
    // slot 578
    int (*q4x_add_gated_row_s)(void*, const void*, const void*, uint32_t, uint32_t, uint32_t, void*);
    // slot 579
    int (*gated_delta_recurrent_runs_pn)(const void*, const void*, const void*, const void*, const void*, void*, void*, const void*, const void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, void*, void*);
    // slot 542 (EXPERIMENT: cuBLASLt datapath-ceiling probe; stub in shipped packs)
    int (*exp_lt_gemm)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // slot 543: low-M cluster GEMM (pr4266-class decode kernel)
    int (*lowm_gemm)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // slot 544: its load-time cluster warmup
    int (*lowm_warmup)(const void*, const void*, void*, void*);
    // slot 545: split-KV fmha decode (S slices + sink-seeded merge pass)
    int (*attn_decode_fmha_sp)(const void*, const void*, const void*, const void*, void*, void*, const void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t, void*);
    // slot 546: dual-plane swiglu GEMV (sh gate|up + swiglu in one launch)
    int (*bf16_gemv2_swiglu)(const void*, const void*, const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // slot 548: f32 -> bf16 convert (TGV activation staging)
    int (*convert_f32_bf16)(const void*, void*, uint64_t, void*);
    // 562: HC up plane + hc_mix fused (bf16 narrow-K arm with the mix
    // epilogue) -- w, x, xn, out, out16, in_dim, hidden, hc, stream
    int (*bf16_gemv_up_hcmix)(const void*, const void*, const void*, void*,
                              void*, uint32_t, uint32_t, uint32_t, void*);
    // 563: GDN conv step with the q/k/v split+widen fused into its epilogue
    int (*conv_step_slots_split)(void*, const void*, const void*, void*, void*,
                                 void*, const void*, uint32_t, uint32_t,
                                 uint32_t, uint32_t, uint32_t, uint32_t,
                                 uint32_t, uint32_t, void*);
    // 564: GDN recurrence with the gated norm fused into its epilogue
    int (*gated_delta_recurrent_slots_gn)(const void*, const void*, const void*,
                                          const void*, const void*, const void*,
                                          void*, void*, const void*, const void*,
                                          void*, float, uint32_t, uint32_t,
                                          uint32_t, void*);
    // 565: batched block-per-row bf16 gemv (narrow-out decode planes)
    int (*bf16_gemv_mrow_f32)(const void*, const void*, const void*, void*,
                              void*, uint32_t, uint32_t, uint32_t, uint32_t,
                              float, void*, uint32_t, void*);
    // 568: bf16 -> f32 cast (the low-M dense GEMM emits bf16)
    int (*convert_bf16_f32)(const void*, void*, uint64_t, void*);
    // 569: strided bf16 -> f32 (unpads the low-M GEMM's padded N)
    int (*convert_bf16_f32_rows)(const void*, void*, uint32_t, uint32_t,
                                 uint32_t, uint32_t, void*);
    // 570: swiglu with a bf16 mirror of the result
    int (*swiglu_mir)(void*, const void*, void*, uint32_t, void*);
    // 573/574: weight prep for the HC island (row pad; gate-order permute+pad)
    int (*bf16_pad_rows)(const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    int (*bf16_hc_perm_pad)(const void*, void*, uint32_t, uint32_t, uint32_t,
                            uint32_t, void*);
    // 575: MoE expert-offload cache resolve - expert ids -> slot ids with
    // device-side LRU bookkeeping, emits the miss jobs. (idx, rows, n_slots,
    // slot_of[n_expert], expert_in[S], last_use[S], tick, idx_slot[rows],
    // jobs[2*rows], n_jobs, stats[2] (rows, misses accumulators), stream);
    // rows <= n_slots.
    int (*moe_cache_resolve)(const void*, uint32_t, uint32_t, void*, void*, void*,
                             void*, void*, void*, void*, void*, void*);
    // 576: MoE expert-offload cache fill - copy the resolve's miss jobs from
    // the host-mapped mirror into their slots, six streams (gate/up/down x
    // data/scales). (jobs, n_jobs (device), max_jobs, src[6], dst[6],
    // bytes[6] (host u64 arrays), stream).
    int (*moe_cache_fill)(const void*, const void*, uint32_t, const void*,
                          const void*, const void*, void*);
    // 577: kquant_iq - capability marker: the k-quant repack/dequant and the
    // token-batched MoE pair serve the ggml i-quant family + IQ4_NL.
    int (*kquant_iq)(void);
    // 578: kquant_iq_dense - capability marker: the dense k-quant entry points
    // (gemv, gather, the W4A8 gemv / nc / multi / glu, the dp4a and mma_ks
    // GEMMs) serve the i-quant family + IQ4_NL (quant/iquant_dense.cuh).
    int (*kquant_iq_dense)(void);
    // 579: q4x_gdn_split_widen_tiled - the GDN conv split with the GGUF
    // lane's tiled value-head order (key head vh % hk); same signature as
    // q4x_gdn_split_widen (slot for the interleave map).
    int (*q4x_gdn_split_widen_tiled)(const void*, void*, void*, void*, uint32_t,
                                     uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 580: expert-major prefill plan over the offload cache - mark the
    // experts a launch routes, enumerate them into waves of n_slots.
    // (idx, rows, n_expert, n_slots, n_waves, wave_of[n_expert],
    // wave_ids[n_waves*n_slots], wave_cnt[n_waves], stream).
    int (*moe_wave_plan)(const void*, uint32_t, uint32_t, uint32_t, uint32_t, void*,
                         void*, void*, void*);
    // 581: cache resolve over a device id list + device count (a wave):
    // (ids, n_ids (device), n_slots, slot_of, expert_in, last_use, tick,
    // jobs, n_jobs, stats, stream). Same LRU as slot 575, no idx_slot.
    int (*moe_cache_resolve_dev)(const void*, const void*, uint32_t, void*, void*, void*,
                                 void*, void*, void*, void*, void*);
    // 582: the wave's remapped routing + compaction: (idx, rows, n_active,
    // wave_of, slot_of, wave, absent, idx_slot[rows], pairs[rows], n_pairs,
    // rows_list[rows/n_active], n_rows, stream) - out-of-wave pairs take
    // `absent` (PD_MOE_CACHE_NONE); pairs/rows_list are the in-wave pair
    // indices and the tokens holding one, device-counted.
    int (*moe_wave_mask)(const void*, uint32_t, uint32_t, const void*, const void*,
                         uint32_t, uint32_t, void*, void*, void*, void*, void*, void*);
    // 583: kquant_moe_gate_up over a device-counted pair list (grid strides
    // over it): the plain arguments + (pairs, n_pairs) before the stream.
    int (*kquant_moe_gate_up_list)(const void*, const void*, const void*, const void*,
                                   const void*, const void*, const void*, const void*,
                                   void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                   uint32_t, uint32_t, const void*, const void*, void*);
    // 584: kquant_moe_down over a device-counted token list, ACCUMULATING
    // into out: the plain arguments + (rows, n_rows) before the stream.
    int (*kquant_moe_down_list)(const void*, const void*, const void*, const void*,
                                const void*, const void*, const void*, void*, uint32_t,
                                uint32_t, uint32_t, uint32_t, uint32_t, const void*,
                                const void*, void*);
    // 585: kquant_iq_tile - capability marker: kquant_gemm_w4a8_pipe2 (and
    // the v1 / pipe launchers, which forward) serve the i-quant family +
    // Q2_K / Q3_K / IQ4_NL - the >64-row prefill tile for dense i-quant planes.
    int (*kquant_iq_tile)(void);
    // 586: expert-GROUPED gate+up over a pd_moe_align_bm(bm = group) layout:
    // (gate_data, gate_scales, up_data, up_scales, sorted_row, sorted_slot,
    // block_expert, xq, xs, xsums, out, in_dim, ff, n_active, max_blocks,
    // group, gdt, udt, stream). One block per (expert group, out row) - the
    // window unpack happens once for the group instead of once per routed
    // row. Output layout and numerics are slot 494's exactly.
    int (*kquant_moe_gate_up_grp)(const void*, const void*, const void*, const void*,
                                  const void*, const void*, const void*, const void*,
                                  const void*, const void*, void*, uint32_t, uint32_t,
                                  uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                  void*);
    // 587: COLUMN-TILED routed down: slot 495's arguments plus `cols` (4, 8,
    // 16) before the dtype. One block owns `cols` output columns and reuses
    // each activation window across them, which is what gives the prefill's
    // dependent row loads something to overlap. Numerics are slot 495's.
    int (*kquant_moe_down_cols)(const void*, const void*, const void*, const void*,
                                const void*, const void*, const void*, void*, uint32_t,
                                uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 588: K-SPLIT Q8_0 GEMV/GEMM for narrow-out planes: (data, scale, bias,
    // x, y, partials, counters, in_dim, out_dim, batch, split). grid is
    // (out_dim, split, batch) - the row-per-block launch stops filling the die
    // long before the plane stops being big. Deterministic fold, counters
    // self-reset for graph replay. `partials` >= batch*out_dim*split floats,
    // `counters` >= batch*out_dim u32, zeroed once by the caller.
    int (*q8_0_gemv_sk)(const void*, const void*, const void*, const void*, void*,
                        void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 589: nvf4_gemm_f4t4 - the f4t TMA ring at four 128-K stages in the same
    // 72 KB (GB10 2026-09-07); slot 430's contract, NULL wherever 430 is NULL.
    int (*nvf4_gemm_f4t4)(const void*, const void*, const void*, const void*,
                          const void*, void*, float, uint32_t, uint32_t,
                          uint32_t, void*);
    // 590: expert-GROUPED routed down over one COLUMN CHUNK: (down_data,
    // down_scales, sorted_row, sorted_slot, block_expert, topk_w, fq, fs,
    // fsums, part, ff, embd, o0, ocols, n_active, max_blocks, group). Writes
    // one partial per (pair, column) - slot 591 folds them in slot order.
    int (*kquant_moe_down_grp)(const void*, const void*, const void*, const void*,
                               const void*, const void*, const void*, const void*,
                               const void*, void*, uint32_t, uint32_t, uint32_t,
                               uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                               void*);
    // 591: fold slot 590's chunk into out[token, o0 + c] in ASCENDING slot
    // order: (part, out, embd, o0, ocols, n_active, rows).
    int (*moe_part_fold_at)(const void*, void*, uint32_t, uint32_t, uint32_t,
                            uint32_t, uint32_t, void*);
    // 592: REGISTER-TILED grouped gate+up: (gate_data, gate_scales, up_data,
    // up_scales, sorted_row, sorted_slot, block_expert, xq, xs, xsums, out,
    // in_dim, ff, n_active, max_blocks, gdt, udt). BM x BN tile off a
    // moe_align_bm(16) CSR, both operands staged per BK slice, pair-major
    // output. in_dim must be a multiple of the kernel's BK (128).
    int (*kquant_moe_gate_up_tile)(const void*, const void*, const void*, const void*,
                                   const void*, const void*, const void*, const void*,
                                   const void*, const void*, void*, uint32_t, uint32_t,
                                   uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 593: the register-tiled down twin of 592, over one column chunk:
    // (down_data, down_scales, sorted_row, sorted_slot, block_expert, topk_w,
    // fq, fs, fsums, part, ff, embd, o0, ocols, n_active, max_blocks). Writes
    // slot 591's partials; `ff` must be a multiple of the tile's BK (128).
    int (*kquant_moe_down_tile)(const void*, const void*, const void*, const void*,
                                const void*, const void*, const void*, const void*,
                                const void*, void*, uint32_t, uint32_t, uint32_t,
                                uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 594/595: prefill-class add+rmsnorm+quantize with an e4m3 / nvf4
    // epilogue (2026-09-08): the mmq prenorm's norm phase verbatim, the
    // standalone quantizer's staging. (x, proj|NULL, w, xn|NULL, q, scale,
    // n, batch, eps, proj_b16, stream).
    int (*add_rmsnorm_quant_e4m3_pf)(void*, const void*, const void*, void*, void*,
                                     void*, uint32_t, uint32_t, float, uint32_t, void*);
    int (*add_rmsnorm_quant_nvf4_pf)(void*, const void*, const void*, void*, void*,
                                     void*, uint32_t, uint32_t, float, uint32_t, void*);
    // 596: the single-sequence GDN walk, P-SPLIT and PRE-NORMED: slot 533's
    // arguments plus caller-owned `rn` (n_tokens * n_heads * 2 floats). P
    // threads share a state column, the norms come from the companion pass,
    // and the token loop carries no barrier at all.
    int (*gated_delta_recurrent_pn)(const void*, const void*, const void*, const void*,
                                    const void*, void*, void*, uint32_t, uint32_t,
                                    uint32_t, void*, void*);
    // 597: nvf4_gemm_f4tn - the f4t TMA tile at DECODE width (32-column batch
    // tile, 2 CTA/SM; GB10 2026-09-10). Slot 430's contract with batch <= 32;
    // NULL wherever 430 is NULL.
    int (*nvf4_gemm_f4tn)(const void*, const void*, const void*, const void*,
                          const void*, void*, float, uint32_t, uint32_t,
                          uint32_t, void*);
    // 598: q8_0_gemv_repacked_rows - the batch-1 Q8_0 GEMV with a token axis,
    // grid (out_dim, batch): each (row, token) block is the batch-1 block
    // verbatim, so every token is the batch-1 call's bit for bit (row-exact
    // spec verify). (data, scale, bias|NULL, x [batch, in], y [batch, out],
    // in_dim, out_dim, batch, stream). Pure append.
    int (*q8_0_gemv_repacked_rows)(const void*, const void*, const void*, const void*,
                                   void*, uint32_t, uint32_t, uint32_t, void*);
    // 599: gated_delta_recurrent_runs_slots - slot 564's decode body (per-token
    // state load/store, fused gated norm) walked over each run's rows, grid
    // (n_heads, n_runs). gn_w NULL writes the plain output (replay form). -1 =
    // declined (non-f32 state, runtime-D, generic pin, 564's kill switch).
    // (q, k, v, g, beta, states, out, run_off, run_len, run_slot, gn_z|NULL,
    // gn_w|NULL, gn_eps, n_runs, n_heads, head_dim, stream). Pure append.
    int (*gated_delta_recurrent_runs_slots)(const void*, const void*, const void*,
                                            const void*, const void*, void*, void*,
                                            const void*, const void*, const void*,
                                            const void*, const void*, float, uint32_t,
                                            uint32_t, uint32_t, void*);
    // 600: kquant_flat32 - capability marker: the i-quant lanes (repack,
    // dequant, MoE pair/cols/grp/tile/list, dense) serve Q5_1 and Q8_0 as flat
    // 32-weight blocks. Pure append.
    int (*kquant_flat32)(void);
    // 601: moe_q8_rows_unsort - moe_align SORTED int8 activation rows
    // ([max_blocks][32][ff] + per-32 scales) to the PAIR-major layout
    // (token * n_active + slot); PAD blocks (block_expert) and PAD rows
    // skipped. (sq, ss, sorted_row, sorted_slot, block_expert, fq, fs, ff,
    // n_active, max_blocks, stream). Pure append.
    int (*moe_q8_rows_unsort)(const void*, const void*, const void*, const void*,
                              const void*, void*, void*, uint32_t, uint32_t, uint32_t,
                              void*);
    // 602: q4x_combine_norm_q8mmq - combine_norm that also emits the next
    // hyper-connection down's mmq activations from its norm pass, laid in
    // group_rows-row groups. (h, block_out, inj, norm_w, xn, xn16|NULL, yq,
    // rows, hc, hidden, eps, group_rows, stream). Pure append.
    int (*q4x_combine_norm_q8mmq)(void*, const void*, const void*, const void*, void*,
                                  void*, void*, uint32_t, uint32_t, uint32_t, float,
                                  uint32_t, void*);
    // 603: kquant_moe_down_mma_e - the routed down on the tensor cores,
    // expert-major, straight off the tensor-core gate/up's moe_align SORTED
    // rows (bm = 32, no unsort); flat 32-weight downs. Writes the tiled down's
    // per-(pair, column) partials for chunk [o0, o0 + ocols); emap is u32
    // [2 * n_expert] scratch. (down_data, down_scales, sorted_row, sorted_slot,
    // block_expert, topk_w, sfq, sfs, emap, part, ff, embd, o0, ocols,
    // n_active, n_expert, max_blocks, dtype, stream). Pure append.
    int (*kquant_moe_down_mma_e)(const void*, const void*, const void*, const void*,
                                 const void*, const void*, const void*, const void*,
                                 void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                 uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 604: gated_delta_recurrent_seg - slot 596's single-sequence walk
    // segment-tiled for head_dim 128 (8-lane segments of 2 state columns, 32
    // state floats a lane, 4 blocks an SM) behind a pre-pass of {exp(g), beta,
    // q norm, k norm} a (token, head); gp is caller scratch of
    // n_tokens * n_heads * 4 f32. (q, k, v, g, beta, state, out, n_tokens,
    // n_heads, head_dim, gp, stream). Pure append.
    int (*gated_delta_recurrent_seg)(const void*, const void*, const void*, const void*,
                                     const void*, void*, void*, uint32_t, uint32_t,
                                     uint32_t, void*, void*);
    // 605: q8_0_gemm_mmq_pipe_hcmix - the Q8_0 pipe tile over a [in -> 4 *
    // hidden] hyper-connection up plane with the gated mix folded into its
    // epilogue: out[rows][hidden] = (1/4) sum_s sigmoid(gate[s,d]) * xn[s,d],
    // byte-identical to pipe + q4x_hc_mix, and the gate plane never lands.
    // (data, scale, yq, xn, out, in_dim, hidden, batch, stream). Pure append.
    int (*q8_0_gemm_mmq_pipe_hcmix)(const void*, const void*, const void*, const void*,
                                    void*, uint32_t, uint32_t, uint32_t, void*);
    // 606: q4x_combine_norm_q8mmq_ns - slot 602 without the stored normalized
    // state: h, the next hc down's mmq rows and the per-(row, stream) 1/rms
    // ([rows][hc]). (h, block_out, inj, norm_w, nscale, yq, rows, hc, hidden,
    // eps, group_rows, stream). Pure append.
    int (*q4x_combine_norm_q8mmq_ns)(void*, const void*, const void*, const void*, void*,
                                     void*, uint32_t, uint32_t, uint32_t, float, uint32_t,
                                     void*);
    // 607: q4x_hc_inject_rn - the hc inject matvec over the normalized state
    // rebuilt from h and aux = [norm_w | 1/rms], byte-identical to
    // matvec_f32_batch over the stored state. (w, h, aux, out, hidden, hc,
    // out_dim, batch, stream). Pure append.
    int (*q4x_hc_inject_rn)(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                            uint32_t, uint32_t, void*);
    // 608: q8_0_gemm_mmq_pipe_hcmix_rn - slot 605 over the normalized state
    // rebuilt from h and aux = [norm_w | 1/rms], byte-identical to slot 605
    // over the stored state. (data, scale, yq, h, aux, out, in_dim, hidden,
    // batch, stream). Pure append.
    int (*q8_0_gemm_mmq_pipe_hcmix_rn)(const void*, const void*, const void*, const void*,
                                       const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // 609: q4x_combine_norm_q8mmq_nsi - slot 606 that also folds the next
    // mix's inject ([4][hc * hidden] f32) from its norm pass: (row, stream)
    // partials into ip [rows][hc][hc], summed over streams into inj_out
    // [rows][hc] (inj may alias inj_out). hc 4; a class change against the
    // matvec. (h, block_out, inj, norm_w, nscale, yq, w_inj, ip, inj_out, rows,
    // hc, hidden, eps, group_rows, stream). Pure append.
    int (*q4x_combine_norm_q8mmq_nsi)(void*, const void*, const void*, const void*, void*,
                                      void*, const void*, void*, void*, uint32_t, uint32_t,
                                      uint32_t, float, uint32_t, void*);
    // 610: dp_u8_patch_rows - dense-prediction patch stem: u8 HWC chips of ch
    // (<= 4) bands -> normalized f16 patch rows in im2row order, each chip owning
    // chip_rows rows with the tail past the patch grid zeroed (the class and
    // register token rows). (pixels, out, m0..m3, s0..s3, chips, px, patch, ch,
    // chip_rows, stream). Pure append.
    int (*dp_u8_patch_rows)(const void*, void*, float, float, float, float, float, float,
                            float, float, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                            void*);
    // 611: dp_qkv_split_rope - fused q|k|v landing -> q, k, v with the q/v
    // biases folded and a cos/sin TABLE rope ([n_rope][hd/2], rotate_half pairs)
    // on the first n_rope rows of every chip_rows-row chip. (qkv, bq, bv, cos,
    // sin, q, k, v, d, hd, rows, chip_rows, n_rope, stream). Pure append.
    int (*dp_qkv_split_rope)(const void*, const void*, const void*, const void*, const void*,
                             void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                             uint32_t, void*);
    // 612: dp_res_ls_ln_f16 - the LayerScale residual seam: x += ls * (proj +
    // bias), then out = f16(LayerNorm(x)). (x, proj, bias, ls, w, b, out, rows,
    // n, eps, stream). Pure append.
    int (*dp_res_ls_ln_f16)(void*, const void*, const void*, const void*, const void*,
                            const void*, void*, uint32_t, uint32_t, float, void*);
    // 613: dp_group_norm_gelu_f16 - torch GroupNorm over an NHWC plane (the
    // producing conv's bias xb folded at the load) + exact GELU + the f16
    // store. part: chips*ceil(P/64)*C f32 scratch, stat: 2*chips*G. (x, xb, w,
    // b, out, part, stat, chips, P, C, G, eps, stream). Pure append.
    int (*dp_group_norm_gelu_f16)(const void*, const void*, const void*, const void*, void*,
                                  void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, float,
                                  void*);
    // 614/615: dp_im2row3_f32 / _f16 - 3x3 stride-1 zero-pad-1 im2row over an
    // NHWC plane (f32 or f16 source) into f16 staging, TAP-outer columns; source
    // chips strided by src_chip_rows rows. (src, out, chips, H, W, C,
    // src_chip_rows, stream). Pure append.
    int (*dp_im2row3_f32)(const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                          uint32_t, void*);
    int (*dp_im2row3_f16)(const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                          uint32_t, void*);
    // 616: dp_convt2_skip - depth-to-space of a 2x2/stride-2 transposed conv's
    // GEMM landing [chips][h*w][4*C], + bias, + the hs x hs skip grid sampled
    // bilinearly (align_corners=False) at the 2h x 2w output. (g, bias, skip,
    // out, chips, h, w, C, hs, skip_chip_rows, stream). Pure append.
    int (*dp_convt2_skip)(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                          uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 617: dp_seg_heads - the stacked class + height 1x1 landing [rows][ncls+1]
    // -> u8 argmax raster, f32 regression raster, optional biased f16 logits.
    // (o, bias, cls, height, logits|NULL, rows, ncls, stream). Pure append.
    int (*dp_seg_heads)(const void*, const void*, void*, void*, void*, uint32_t, uint32_t,
                        void*);
    // ---- 618-623: the half activation interface (dinov3's backbone) ----
    // 618: f16_gemm_h - pd_f16_gemm with the landing narrowed to f16: y is
    // [batch][out_dim] halves, beta 0, in_dim % 8 == 0. Same ring, same K
    // order: bit-for-bit __float2half of the f32 landing. (w, x, y, in_dim,
    // out_dim, batch, stream). Pure append.
    int (*f16_gemm_h)(const void*, const void*, void*, unsigned int, unsigned int,
                      unsigned int, void*);
    // 619: f16_gemm_h_elected - 1 when the half landing is this device's
    // elected wide-batch route, 0 when the f32 entry owns an arm it has no
    // twin of (tcgen05 on cc 10.0). Asked once, at load. Pure append.
    int (*f16_gemm_h_elected)(void);
    // 620: vision_attn_h - pd_vision_attn_x on halves: q (pre-scaled), k, v
    // and out are [batch][row][head][dim] f16. (q, k, v, out, nq, nkv,
    // n_heads, head_dim, n_batch, stream). Pure append.
    int (*vision_attn_h)(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                         uint32_t, uint32_t, uint32_t, void*);
    // 621: dp_qkv_split_rope_h - 611 off a half qkv landing into half q/k/v,
    // 1/sqrt(hd) folded into q before its round. (qkv, bq, bv, cos, sin, q, k,
    // v, d, hd, rows, chip_rows, n_rope, qscale, stream). Pure append.
    int (*dp_qkv_split_rope_h)(const void*, const void*, const void*, const void*,
                               const void*, void*, void*, void*, uint32_t, uint32_t,
                               uint32_t, uint32_t, uint32_t, float, void*);
    // 622: dp_res_ls_ln_h - 612 off a half projection landing. (x, proj, bias,
    // ls, w, b, out, rows, n, eps, stream). Pure append.
    int (*dp_res_ls_ln_h)(void*, const void*, const void*, const void*, const void*,
                          const void*, void*, uint32_t, uint32_t, float, void*);
    // 623: dp_gelu_bias_h - bias + exact GELU on halves, in place.
    // (x, bias, rows, n, stream). Pure append.
    int (*dp_gelu_bias_h)(void*, const void*, uint32_t, uint32_t, void*);
    // 624: f16_gemm_h_gelu - 618 with a per-output-row bias and the exact GELU
    // folded into the landing, before its one round: y = f16(gelu(acc + b[m])).
    // Retires 623's pass over the plane. (w, x, y, bias, in_dim, out_dim,
    // batch, stream). Pure append.
    int (*f16_gemm_h_gelu)(const void*, const void*, void*, const void*, unsigned int,
                           unsigned int, unsigned int, void*);
    // 625: kquant_ternary - capability marker: the i-quant lanes serve PrismML's
    // ternary packings PTQ1_0 (GGUF raw id 143) and PQ2_0 (142). Pure append.
    int (*kquant_ternary)(void);
    // 626: hadamard_rows - blockwise Walsh-Hadamard rotation of rotated-basis
    // checkpoints: y = H(s * x) per `block`-wide strip, or y = s * H(x) with
    // mode bit 0 (a looked-up row of a rotated table); hd != 0 permutes GDN
    // value heads tiled -> grouped on the way in. (x, y, signs, rows, width,
    // block, mode, hd, nk, rep, stream). Pure append.
    int (*hadamard_rows)(const void*, void*, const void*, uint32_t, uint32_t, uint32_t,
                         uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 627: quantize_q8_b128 - int8 activations with ONE scale per 128 (the
    // ternary decode lane's class; sound on Hadamard-rotated rows only).
    // (x f32 [n], q int8 [n], scale f32 [n/128], n, stream). Pure append.
    int (*quantize_q8_b128)(const void*, void*, void*, uint32_t, void*);
    // 628: ternary_gemv_b128 - batch-1 PTQ1_0 GEMV off slot 627's
    // activations: one table read per weight byte, a warp per row, the
    // ternary class's fixed fold (quant/ternary.cuh). (data, scales, xq, xs,
    // y, in_dim, out_dim, dtype, stream). Pure append.
    int (*ternary_gemv_b128)(const void*, const void*, const void*, const void*, void*,
                             uint32_t, uint32_t, uint32_t, void*);
    // 629: hadamard_rows_q8_b128 - slot 626's forward rotation and slot 627's
    // quantize in one launch; y (nullable) also takes the f32 rotated rows.
    // (x, y, signs, xq, xs, rows, width, block, hd, nk, rep, stream). Pure append.
    int (*hadamard_rows_q8_b128)(const void*, void*, const void*, void*, void*, uint32_t,
                                 uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 630: ternary_gemv_b128_multi - slot 628 over up to three planes that
    // read the same staged row, or (glu) a gate|up pair folded with SwiGLU.
    // (d0, r0, d1, r1, d2, r2, xq, xs, y0, y1, y2, in_dim, o0, o1, o2,
    // n_planes, glu, stream). Pure append.
    int (*ternary_gemv_b128_multi)(const void*, const void*, const void*, const void*,
                                   const void*, const void*, const void*, const void*, void*,
                                   void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                   uint32_t, uint32_t, void*);
    // 631: sorted-tile NVFP4 routed gate+up+SwiGLU - slot 407's twin with a
    // SECOND weight plane and silu(g)*u where it squares a relu. This is the
    // qwen4exp routed pair's W4A4 arm; that family served its experts on the
    // W4A16 dot4 GEMV (slot 619) even though modelopt declares the routed
    // experts `input_activations` 4-bit, so the GEMV was paying GEMV cost for
    // precision the export was never quantized at. The MTP head's experts ARE
    // W4A16 and keep the GEMV, which is why this is an election.
    // fq/fs are sorted-position indexed, slot 408's direct B input.
    // (gdata, gscale, gscale2, udata, uscale, uscale2, sorted_row,
    //  block_expert, xq, xs, fq, fs, in_dim, ff, nb, stream). Pure append.
    int (*nvf4_moe_gu_swiglu_bs)(const void*, const void*, const void*, const void*,
                                 const void*, const void*, const void*, const void*,
                                 const void*, const void*, void*, void*, uint32_t,
                                 uint32_t, uint32_t, void*);
    // 632-640: diffusion-transformer glue (dit.cuh). Pure appends.
    // (x, pos, rows, n_heads, hd, d0, d1, d2, theta, stream)
    int (*dit_rope)(void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                    uint32_t, float, void*);
    // (out, seed_lo, seed_hi, offset, n_tokens, channels, stream)
    int (*dit_philox_randn)(void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // (x, y, g, rows, n, stream)
    int (*dit_gated_add)(void*, const void*, const void*, uint32_t, uint32_t, void*);
    // (x, n, stream)
    int (*dit_silu)(void*, uint32_t, void*);
    // (x, rows, n, scale, stream)
    int (*dit_softmax_rows)(void*, uint32_t, uint32_t, float, void*);
    // (src, dst, rows, cols, stream)
    int (*dit_transpose_f16)(const void*, void*, uint32_t, uint32_t, void*);
    // (src, q, k, v, rows, C, qscale, stream)
    int (*dit_split3_f16)(const void*, void*, void*, void*, uint32_t, uint32_t, float, void*);
    // (x, a, b, rows, n, stream)
    int (*dit_affine_cols)(void*, const void*, const void*, uint32_t, uint32_t, void*);
    // (x, out, n, stream)
    int (*dit_to_u8)(const void*, void*, uint32_t, void*);
    // 641-643: image VAE conv glue (conv/vae.cuh). Pure appends.
    // (x, gamma, out, rows, C, act, stream)
    int (*vae_norm_f16)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // (src, out, H, W, C, y0, ny, up2, stream)
    int (*vae_im2row3)(const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                       uint32_t, void*);
    // (out, in, H, W, C_in, C_out, ft, repeats, stream)
    int (*vae_dupup_add)(void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                         uint32_t, void*);
    // 644-646: the image VAE encoder's two pieces (conv/vae.cuh) and the
    // interleaved-section M-RoPE (deltanet/core.cuh). Pure appends.
    // (src, out, H, W, C, y0, ny, stream)
    int (*vae_im2row3_down)(const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                            uint32_t, void*);
    // (out, in, H, W, C_in, C_out, ft, fs, stream)
    int (*vae_avgdown_add)(void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                           uint32_t, void*);
    // pd_mrope's signature, interleaved sections
    int (*imrope)(void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, float, float,
                  float, float, float, float, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 647-650: block-diffusion canvas ops (diffusion/canvas.cuh). Pure appends.
    // (q8, dst, vocab, embd, stream) - Q8_0 [vocab][embd] -> bf16 [embd][vocab]
    int (*q8_embed_transpose_bf16)(const void*, void*, uint32_t, uint32_t, void*);
    // (logits in/out, inv_t, seed_lo, seed_hi, offset, out_sample, out_argmax,
    //  out_entropy, rows, vocab, stream)
    int (*canvas_sample)(void*, const void*, uint32_t, uint32_t, uint32_t, void*, void*, void*,
                         uint32_t, uint32_t, void*);
    // (entropy, sampled, argmax, canvas, hist, status, w, vocab, stab, step,
    //  bound, conf, seed_lo, seed_hi, offset, stream)
    int (*canvas_accept)(const void*, const void*, const void*, void*, void*, void*, uint32_t,
                         uint32_t, uint32_t, uint32_t, float, float, uint32_t, uint32_t,
                         uint32_t, void*);
    // (src, ids, out, rows, n, k, stream)
    int (*gather_cols)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // 651-654: the prefill attention entries + `win_pos` right after
    // `positions` (attn/prefill.cuh pd_pf_wp: the row's TRUE position, from
    // which a sliding layer's window floor is derived; null = positions).
    // Same parameter lists as attn_prefill / attn_prefill_f16 /
    // attn_prefill_f16_paged / attn_prefill_f16_paged2 otherwise.
    int (*attn_prefill_wp)(const void*, const void*, const void*, const void*, void*,
                           const void*, const void*, const void*, uint32_t, uint32_t,
                           uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float,
                           uint32_t, void*);
    int (*attn_prefill_f16_wp)(const void*, const void*, const void*, const void*, void*,
                               const void*, const void*, const void*, uint32_t, uint32_t,
                               uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float,
                               uint32_t, void*);
    int (*attn_prefill_f16_paged_wp)(const void*, const void*, const void*, const void*,
                                     void*, const void*, const void*, const void*,
                                     const void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                     uint32_t, uint32_t, uint32_t, float, uint32_t, void*);
    int (*attn_prefill_f16_paged2_wp)(const void*, const void*, const void*, const void*,
                                      void*, const void*, const void*, const void*,
                                      const void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                      uint32_t, uint32_t, uint32_t, float, uint32_t,
                                      uint32_t, void*);
    // 655: kquant_q50 - capability marker: the flat 32-weight lanes (slot
    // 600's set) also serve Q5_0 (GGUF raw id 6) - quant/iquant.cuh.
    int (*kquant_q50)(void);
    // 656: kq_embed_transpose_bf16 - E^T bf16 [embd][vocab] off a REPACKED
    // k-quant embedding plane: (data, scales, dst, vocab, embd, dtype, stream);
    // embd % 256 == 0 (diffusion/canvas.cuh).
    int (*kq_embed_transpose_bf16)(const void*, const void*, void*, uint32_t, uint32_t,
                                   uint32_t, void*);
    // 657-660: the GEGLU (gelu_tanh(gate) * up) instantiations of the k-quant
    // MoE gate+up kernels - the gemma-4 A4B's routed experts on k-quant seats.
    // Same parameter lists as kquant_moe_gate_up / _grp / _tile / _mma.
    int (*kquant_moe_gate_up_geglu)(const void*, const void*, const void*, const void*,
                                    const void*, const void*, const void*, const void*,
                                    void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                    uint32_t, uint32_t, void*);
    int (*kquant_moe_gate_up_grp_geglu)(const void*, const void*, const void*, const void*,
                                        const void*, const void*, const void*, const void*,
                                        const void*, const void*, void*, uint32_t, uint32_t,
                                        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                        void*);
    int (*kquant_moe_gate_up_tile_geglu)(const void*, const void*, const void*, const void*,
                                         const void*, const void*, const void*, const void*,
                                         const void*, const void*, void*, uint32_t, uint32_t,
                                         uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*kquant_moe_gate_up_mma_geglu)(const void*, const void*, const void*,
                                        const void*, const void*, const void*,
                                        const void*, const void*, const void*,
                                        void*, void*, uint32_t, uint32_t, uint32_t,
                                        uint32_t, void*);
    // 661-663: QSA indexer (attn/qsa.cuh). Pure append - no PD_ABI_VERSION bump.
    int (*q4x_idx_q)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t,
                     uint32_t, float, void*);
    int (*q4x_idx_pool)(const void*, const void*, const void*, const void*, const void*,
                        void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                        uint32_t, float, void*);
    int (*q4x_idx_store)(const void*, const void*, const void*, const void*, void*, void*,
                         uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                         uint32_t, void*);
    // 664-665: QSA selection (attn/qsa.cuh). Pure append - no PD_ABI_VERSION bump.
    int (*q4x_qsa_logits)(const void*, const void*, const void*, const void*, void*, uint32_t,
                          uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*q4x_qsa_topk)(const void*, const void*, void*, void*, uint32_t, uint32_t, uint32_t,
                        uint32_t, uint32_t, void*);
    // 666-667: QSA attention (attn/qsa.cuh). Pure append - no PD_ABI_VERSION bump.
    int (*q4x_qsa_attn)(const void*, const void*, const void*, const void*, const void*,
                        const void*, const void*, void*, void*, uint32_t, uint32_t, uint32_t,
                        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t, void*);
    int (*q4x_qsa_combine)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t,
                           uint32_t, uint32_t, void*);
    // 668: kquant_moe_down_mma_e_tail - capability marker: the expert-major
    // tensor-core down (slot 603) takes a flat down at any 32-multiple width
    // (a partial last 128-weight stage), not only whole stages - moe/kquant.cuh.
    int (*kquant_moe_down_mma_e_tail)(void);
    // 669: QSA attention on tensor cores (attn/qsa.cuh) - slot 666's
    // signature and contract. Pure append - no PD_ABI_VERSION bump.
    int (*q4x_qsa_attn_mma)(const void*, const void*, const void*, const void*, const void*,
                            const void*, const void*, void*, void*, uint32_t, uint32_t,
                            uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float,
                            uint32_t, void*);
    // 670: QSA block scores on tensor cores (attn/qsa.cuh) - slot 664's
    // signature and contract. Pure append - no PD_ABI_VERSION bump.
    int (*q4x_qsa_logits_mma)(const void*, const void*, const void*, const void*, void*,
                              uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                              uint32_t, void*);
    // 671: f16_gemm_h_relu - slot 618's landing with bias (nullable) + ReLU in
    // the epilogue (gemm/f16_dense.cuh). Pure append - no PD_ABI_VERSION bump.
    int (*f16_gemm_h_relu)(const void*, const void*, void*, const void*, unsigned int,
                           unsigned int, unsigned int, void*);
    // 672: f16_gemm_h_geglu - gelu(input) * gate, half the landing width, off a
    // 16-row-block re-laid weight (gemm/f16_dense.cuh). Pure append.
    int (*f16_gemm_h_geglu)(const void*, const void*, void*, unsigned int, unsigned int,
                            unsigned int, void*);
    // 673: enc_attn_h - packed varlen bidirectional attention off a fused qkv
    // landing: rope, window, qkv bias ride the staging (attn/varlen.cuh).
    int (*enc_attn_h)(const void*, const void*, const void*, uint32_t, const void*,
                      const void*, const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // 674-678: text-encoder seams (encoder.cuh). Pure appends.
    int (*enc_embed_ln)(const void*, const void*, const void*, const void*, void*, void*,
                        uint32_t, uint32_t, float, void*);
    int (*laya_head_entry)(void*, const void*, const void*, const void*, const void*,
                           const void*, void*, uint32_t, uint32_t, float, void*);
    int (*gather_rows)(const void*, const void*, void*, uint32_t, uint32_t, void*);
    int (*laya_rowdot)(const void*, const void*, float, void*, uint32_t, uint32_t, void*);
    int (*laya_act_head)(const void*, const void*, const void*, const void*, const void*,
                         const void*, const void*, void*, uint32_t, uint32_t, uint32_t,
                         uint32_t, void*);
    // 679: split-K decode attention over runs of one slot's query rows - a
    // spec verify chunk or a block drafter's rows, optionally windowed
    // (attn/rows.cuh). Pure append.
    int (*attn_rows_partial)(const void*, const void*, const void*, void*, void*,
                             const void*, const void*, const void*, uint32_t, const void*,
                             uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                             uint32_t, uint32_t, uint32_t, float, uint32_t, uint32_t, void*);
    // 680-681: the W16 decode class's experts - the checkpoint's W4A16 on
    // tensor cores over the tiled plane, batch-invariant (moe/nvf4_w16.cuh).
    int (*nvf4_moe_up_relu2_w16)(const void*, const void*, const void*, const void*,
                                 const void*, const void*, const void*, const void*,
                                 const void*, const void*, void*, uint32_t, uint32_t,
                                 uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*nvf4_moe_down_part_w16)(const void*, const void*, const void*, const void*,
                                  const void*, const void*, const void*, const void*,
                                  const void*, const void*, const void*, void*, uint32_t,
                                  uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 682: its dense half - bf16 / e4m3 / f16 weights (dtype 0 / 1 / 2) x 16-bit
    // activations over rows, batch-invariant (gemm/dense_w16.cuh). Pure append.
    int (*dense_w16)(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                     uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 683: the rows partial on fixed key splits (attn/rows.cuh) - 679's
    // arguments plus split_keys. Pure append.
    int (*attn_rows_partial_fixed)(const void*, const void*, const void*, void*, void*,
                                   const void*, const void*, const void*, uint32_t,
                                   const void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                   uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float,
                                   uint32_t, uint32_t, uint32_t, void*);
    // 684: 682 over a plane whose rows split into up to three outputs (a
    // fused q|k|v plane in one launch). Pure append.
    int (*dense_w16_seg)(const void*, const void*, const void*, void*, void*, void*,
                         uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                         uint32_t, void*);
    // 685: the W16 class's routing front - router matvec + sigmoid top-k +
    // bf16 activations + 32-row align in one launch (moe/nvf4_w16.cuh).
    // Pure append.
    int (*moe_route_w16)(const void*, const void*, void*, const void*, float, uint32_t,
                         uint32_t, uint32_t, void*, void*, void*, void*, void*, void*,
                         uint32_t, uint32_t, void*, void*);
    // 686: ternary_gemm_nb - slot 630 over NB activation columns (decode rows
    // sharing a tick, a verify round, a short prefill) on the int8 tensor
    // cores, one weight read, per column bit-identical to 628 / 630.
    // (d0, r0, d1, r1, d2, r2, xq, xs, y0, y1, y2, in_dim, o0, o1, o2,
    // n_planes, glu, cols, stream); every o_p a multiple of 16. Pure append.
    int (*ternary_gemm_nb)(const void*, const void*, const void*, const void*, const void*,
                           const void*, const void*, const void*, void*, void*, void*,
                           uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                           uint32_t, void*);
    // 687: matvec_f32_winv - slot matvec_f32_batch's batch body at every row
    // count (the launcher's tile / tiled-GEMM arms reorder K from 16 rows):
    // per row the bits of a 1-row call. (w, x, out, in_dim, out_dim, batch,
    // stream). Pure append.
    int (*matvec_f32_winv)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t,
                           void*);
    // 688-696: the paged address mode of the kernels Flash-Next still reads
    // off a dense slot-major strip - each is its dense twin with the strip
    // replaced by a block pool + table (block_tables, blocks_per_slot after
    // slots, max_ctx dropped), bit-identical over the same keys. Pure append.
    // 688: attn_prefill_batch_paged (q, pool_k, pool_v, sinks, out, positions,
    // slots, block_tables, bps, tile_row0, tile_slot, n_qtiles, n_heads,
    // n_kv_heads, head_dim, kv_dim, swa_window, n_rows, scale, kv_dtype, stream)
    int (*attn_prefill_batch_paged)(const void*, const void*, const void*, const void*, void*,
                                    const void*, const void*, const void*, uint32_t,
                                    const void*, const void*, uint32_t, uint32_t, uint32_t,
                                    uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t,
                                    void*);
    // 689: attn_decode_fmha_paged - attn_decode_batch_paged's arguments
    int (*attn_decode_fmha_paged)(const void*, const void*, const void*, const void*, void*,
                                  const void*, const void*, const void*, uint32_t, uint32_t,
                                  uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float,
                                  uint32_t, void*);
    // 690: attn_decode_fmha_sp_paged (q, pool_k, pool_v, sinks, out, part,
    // positions, slots, block_tables, bps, n_heads, n_kv_heads, head_dim,
    // kv_dim, swa_window, batch, split, scale, kv_dtype, stream)
    int (*attn_decode_fmha_sp_paged)(const void*, const void*, const void*, const void*, void*,
                                     void*, const void*, const void*, const void*, uint32_t,
                                     uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                     uint32_t, uint32_t, float, uint32_t, void*);
    // 691: attn_decode_batch_ps_paged - attn_decode_batch_paged's arguments
    int (*attn_decode_batch_ps_paged)(const void*, const void*, const void*, const void*,
                                      void*, const void*, const void*, const void*, uint32_t,
                                      uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                      uint32_t, float, uint32_t, void*);
    // 692: q4x_idx_store_paged (raw, stage, pos, slots, cache, ring,
    // block_tables, bps, rows, hd, ld, koff, ring_len, cr, stream)
    int (*q4x_idx_store_paged)(const void*, const void*, const void*, const void*, void*,
                               void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t,
                               uint32_t, uint32_t, uint32_t, void*);
    // 693-694: q4x_qsa_logits_paged / _mma_paged (q, cache, pos, slots,
    // block_tables, bps, scores, row0, rows, heads, hd, cap, cr, k, stream)
    int (*q4x_qsa_logits_paged)(const void*, const void*, const void*, const void*,
                                const void*, uint32_t, void*, uint32_t, uint32_t, uint32_t,
                                uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*q4x_qsa_logits_mma_paged)(const void*, const void*, const void*, const void*,
                                    const void*, uint32_t, void*, uint32_t, uint32_t,
                                    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 695-696: q4x_qsa_attn_paged / _mma_paged (q, pool_k, pool_v, pos, slots,
    // block_tables, bps, sel, cnt, part_o, part_ml, rows, nh, nkv, hd, k, cr,
    // splits, scale, kv_dtype, stream)
    int (*q4x_qsa_attn_paged)(const void*, const void*, const void*, const void*, const void*,
                              const void*, uint32_t, const void*, const void*, void*, void*,
                              uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                              uint32_t, float, uint32_t, void*);
    int (*q4x_qsa_attn_mma_paged)(const void*, const void*, const void*, const void*,
                                  const void*, const void*, uint32_t, const void*, const void*,
                                  void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                  uint32_t, uint32_t, uint32_t, float, uint32_t, void*);
    // 697: q4x_ple_rows (raw, out, fmt, scale, rows, width, row_bytes, stream) -
    // decode n-gram rows the host staged raw off the table's mapping (fmt:
    // qwen4exp.cuh). Pure append.
    int (*q4x_ple_rows)(const void*, void*, uint32_t, float, uint32_t, uint32_t, uint32_t,
                        void*);
    // 698-708: Kumo-Tabular, F32 throughout (kumo.cuh). Pure append.
    // 698: kumo_gemm (x, w, bias, y, y2, K, N, M, mode, batch, x_bs, w_bs, y_bs, stream)
    int (*kumo_gemm)(const void*, const void*, const void*, void*, void*, uint32_t, uint32_t,
                     uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, void*);
    // 699: kumo_norm (a, b, w, res, y, D, rows, len, stride, period, stream)
    int (*kumo_norm)(const void*, const void*, const void*, void*, void*, uint32_t, uint32_t,
                     uint32_t, uint32_t, uint32_t, void*);
    // 700: kumo_heads (x, freq, y, H, hd, seq, vecs, rope, stream)
    int (*kumo_heads)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                      uint32_t, void*);
    // 701: kumo_scale (q, head_scale, gate, n, hd, H, klen, stream)
    int (*kumo_scale)(void*, const void*, const void*, uint64_t, uint32_t, uint32_t, uint32_t,
                      void*);
    // 702: kumo_attention (q, k, v, out, H, hd, batch, qlen, klen, kvh, q_brows, qkvh, q0,
    // qcount, stream)
    int (*kumo_attention)(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                          uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                          uint32_t, void*);
    // 703: kumo_fourier (x, means, cat, num_freq, cat_freq, out, R, C, stream)
    int (*kumo_fourier)(const void*, const void*, const void*, const void*, const void*, void*,
                        uint32_t, uint32_t, void*);
    // 704: kumo_cell_weights (cat, nw, cw, out, C, D, stream)
    int (*kumo_cell_weights)(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                             void*);
    // 705: kumo_cell_bias (out, x, cat, nb, cb, missing, target, y, R, C, D, nc, cls, stream)
    int (*kumo_cell_bias)(void*, const void*, const void*, const void*, const void*, const void*,
                          const void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t,
                          uint32_t, void*);
    // 706: kumo_rows (cells, cls, rows, R, C, D, dir, stream)
    int (*kumo_rows)(void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 707: kumo_labels (x, y, target, D, nc, cls, stream)
    int (*kumo_labels)(void*, const void*, const void*, uint32_t, uint32_t, uint32_t, void*);
    // 708: kumo_copy (src, dst, rows, width, src_stride, dst_stride, period, stream)
    int (*kumo_copy)(const void*, void*, uint32_t, uint32_t, uint64_t, uint64_t, uint32_t, void*);
    // 709-713: Kumo's fused passes (kumo.cuh). Pure append.
    // 709: kumo_stats (a, b, res, inv, D, rows, period, stream)
    int (*kumo_stats)(const void*, const void*, void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // 710: kumo_gemm_fused (x, w, bias, y, y2, K, N, M, mode, ainv, aw, alen, astride, hd, seq,
    // rope, hs, klen, stream)
    int (*kumo_gemm_fused)(const void*, const void*, const void*, void*, void*, uint32_t, uint32_t,
                           uint32_t, uint32_t, const void*, const void*, uint32_t, uint32_t,
                           uint32_t, uint32_t, const void*, const void*, uint32_t, void*);
    // 711: kumo_qgate (q, g0w, g0b, g2w, g2b, head_scale, vecs, hd, H, klen, stream)
    int (*kumo_qgate)(void*, const void*, const void*, const void*, const void*, const void*,
                      uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 712: kumo_rows_stats (cells, cls, rows, inv, R, C, D, dir, stream)
    int (*kumo_rows_stats)(void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 713: kumo_rope_table (freq, table, half, seq, stream)
    int (*kumo_rope_table)(const void*, void*, uint32_t, uint32_t, void*);
    // 714-717: Kumo's ensemble members in one pass (kumo.cuh). Pure append.
    // 714: kumo_fourier_m (x, means, cat, num_freq, cat_freq, out, R, C, rpm, stream)
    int (*kumo_fourier_m)(const void*, const void*, const void*, const void*, const void*, void*,
                          uint32_t, uint32_t, uint32_t, void*);
    // 715: kumo_cell_weights_m (cat, nw, cw, out, C, D, E, stream)
    int (*kumo_cell_weights_m)(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                               uint32_t, void*);
    // 716: kumo_cell_bias_m (out, x, cat, nb, cb, missing, target, y, R, C, D, nc, cls, rpm, stream)
    int (*kumo_cell_bias_m)(void*, const void*, const void*, const void*, const void*, const void*,
                            const void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t,
                            uint32_t, uint32_t, void*);
    // 717: kumo_labels_m (x, y, target, D, nc, cls, rpm, E, stream)
    int (*kumo_labels_m)(void*, const void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t,
                         uint32_t, void*);
    // 718-723: Nemotron 3 Diarization, F32 class (diarization.cuh); the head's small
    // GEMMs are the Kumo one. Pure append.
    // 718: diar_frontend (pcm, window, fb, spans, twiddle, out, offset, total, start, count,
    // frames, stream)
    int (*diar_frontend)(const void*, const void*, const void*, const void*, const void*, void*,
                         uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 719: diar_norm (x, w, b, y, d, rows, stream)
    int (*diar_norm)(const void*, const void*, const void*, void*, uint32_t, uint32_t, void*);
    // 720: diar_conv_rows (p, rows, R, stream)
    int (*diar_conv_rows)(const void*, void*, uint32_t, void*);
    // 721: diar_act (x, n, op, stream)
    int (*diar_act)(void*, uint64_t, uint32_t, void*);
    // 722: diar_gemm (x, w, scale, bias, y, y2, rope, K, N, M, wtype, mode, stream) - the
    // projections on the stored BF16 / Q8_0 weights, the rope in the qkv epilogue
    int (*diar_gemm)(const void*, const void*, const void*, const void*, void*, void*, const void*,
                     uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 723: diar_attention (q, k, v, out, rows, klen, kvh, stream) - 3xTF32 flash attention,
    // 8 heads of 64
    int (*diar_attention)(const void*, const void*, const void*, void*, uint32_t, uint32_t, uint32_t,
                          void*);
    // 724-731: Clef's joint schema head, F32 (clef.cuh); its projections are 722. Pure
    // append.
    // 724: clef_norm (x, w, b, y, d, rows, eps, stream) - LayerNorm at any width
    int (*clef_norm)(const void*, const void*, const void*, void*, uint32_t, uint32_t, float, void*);
    // 725: clef_span_mean (x, ld, d, spans, n, out, stream)
    int (*clef_span_mean)(const void*, uint32_t, uint32_t, const void*, uint32_t, void*, void*);
    // 726: clef_lex_mean (table_bf16, d, ids, spans, n, out, stream)
    int (*clef_lex_mean)(const void*, uint32_t, const void*, const void*, uint32_t, void*, void*);
    // 727: clef_attention (q, ldq, k, ldk, v, ldv, out, ldo, ranges, nq, heads, scale, stream)
    int (*clef_attention)(const void*, uint32_t, const void*, uint32_t, const void*, uint32_t, void*,
                          uint32_t, const void*, uint32_t, uint32_t, float, void*);
    // 728: clef_route (opts, fields, qopts, nq, d, max_opts, out, stream)
    int (*clef_route)(const void*, const void*, const void*, uint32_t, uint32_t, uint32_t, void*,
                      void*);
    // 729: clef_gather_add (y, src, idx, rows, d, stream)
    int (*clef_gather_add)(void*, const void*, const void*, uint32_t, uint32_t, void*);
    // 730: clef_features (fields, opts, qof, nopt, d, out, stream)
    int (*clef_features)(const void*, const void*, const void*, uint32_t, uint32_t, void*, void*);
    // 731: clef_score (lex, qvec, glob, qof, rof, fields, opts, hid, w3, b3, dd, w, ps, joint,
    // gate, nopt, logits, stream)
    int (*clef_score)(const void*, const void*, const void*, const void*, const void*, const void*,
                      const void*, const void*, const void*, float, uint32_t, uint32_t, float, float,
                      float, uint32_t, void*, void*);
    // 732: clef_attn_tc (q, ldq, k, ldk, v, ldv, out, ldo, n, heads, kv_heads, scale, stream) -
    // causal 3xTF32 flash attention at head_dim 256, grouped, over one request's rows
    int (*clef_attn_tc)(const void*, uint32_t, const void*, uint32_t, const void*, uint32_t, void*,
                        uint32_t, uint32_t, uint32_t, uint32_t, float, void*);
    // 733: clef_gemm (x, w, bias, y, K, N, M, mode, stream) - the backbone's projections on
    // the stored BF16 rows, the activation split two ways (mode: 722's store / gelu / resid /
    // swiglu)
    int (*clef_gemm)(const void*, const void*, const void*, void*, uint32_t, uint32_t, uint32_t,
                     uint32_t, void*);
    // 734: clef_rope (x, heads, rows, pos, table, max_pos, hmask, wmask, stream) - the
    // backbone's rotary embedding from a (cos, sin) table, interleaved mrope axes
    int (*clef_rope)(void*, uint32_t, uint32_t, const void*, const void*, uint32_t, uint32_t,
                     uint32_t, void*);
    // 735: clef_resample_plan (in, out, taps, xmin, xsize, w, prec, stream) - one axis of
    // torch's uint8 antialiased bicubic: per output its taps and int16 weights
    int (*clef_resample_plan)(uint32_t, uint32_t, uint32_t, void*, void*, void*, void*, void*);
    // 736: clef_resample (src, dst, lines, in, out, horiz, xmin, xsize, w, taps, prec, stream) -
    // one separable pass of that resize over interleaved RGB8 rows
    int (*clef_resample)(const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, const void*,
                         const void*, const void*, uint32_t, const void*, void*);
    // 737: clef_patchify (img, h, w, out, stream) - the processor's normalized pixel rows
    // [patches][1536] in merge-window order
    int (*clef_patchify)(const void*, uint32_t, uint32_t, void*, void*);
    // 738: clef_vpos (x, table, info, rows, side, d, stream) - the vision tower's bilinear
    // position embedding added to the patch rows
    int (*clef_vpos)(void*, const void*, const void*, uint32_t, uint32_t, uint32_t, void*);
    // 739: clef_vrope (qkv, heads, rows, info, table, max_pos, stream) - the 2D vision rope on
    // q and k of the fused qkv rows
    int (*clef_vrope)(void*, uint32_t, uint32_t, const void*, const void*, uint32_t, void*);
    // 740: clef_vattn (qkv, out, cu, segs, max_len, heads, scale, stream) - bidirectional
    // 3xTF32 attention at head_dim 72 within each image
    int (*clef_vattn)(const void*, void*, const void*, uint32_t, uint32_t, uint32_t, float, void*);
    // 741: clef_gemm_q8 (x, w, scale, bias, y, K, N, M, mode, stream) - the GGUF backbone's
    // projections: 733's two-part split against Q8_0 as int8 rows + the file's f16 block scales
    int (*clef_gemm_q8)(const void*, const void*, const void*, const void*, void*, uint32_t, uint32_t,
                        uint32_t, uint32_t, void*);
    // 742: clef_lex_mean_q8 (table_q8_0, d, ids, spans, n, out, stream) - 726 over Q8_0 rows as stored
    int (*clef_lex_mean_q8)(const void*, uint32_t, const void*, const void*, uint32_t, void*, void*);
    // 743: q8_0_moe_up_relu2_mma (up_data, up_scale, sorted_row, block_expert, xq, xs, fq, fs,
    // in_dim, ff, max_blocks, bm, stream) - q8_0_moe_gate_up_mma's single-plane relu(up)^2 twin
    // (nemotron_h_moe), bitwise vs the dp4a up_relu2_sorted + quantize_q8 pair
    int (*q8_0_moe_up_relu2_mma)(const void*, const void*, const void*, const void*, const void*,
                                 const void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                 void*);
    // 744: attn_rows_partial_pow2 (683's arguments without split_keys) - 683's per-row law with
    // the split size max(256, next_pow2(ceil(n / n_splits))) from the row's own key count n
    int (*attn_rows_partial_pow2)(const void*, const void*, const void*, void*, void*,
                                  const void*, const void*, const void*, uint32_t, const void*,
                                  uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                  uint32_t, uint32_t, uint32_t, float, uint32_t, uint32_t, void*);
    // 745: attn_rows_partial_kh (683's arguments + max_rows) - the rows partial with every row's
    // keys split across two warps (f32 fold at the split end); e4m3 paged, <= 6 rows a group
    int (*attn_rows_partial_kh)(const void*, const void*, const void*, void*, void*, const void*,
                                const void*, const void*, uint32_t, const void*, uint32_t,
                                uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                uint32_t, uint32_t, float, uint32_t, uint32_t, uint32_t, uint32_t,
                                void*);
    // 746: mamba2_scan_seq_keep_f16 (state read-only, xbc, dt_raw, dt_stride, A, D, dt_bias, y,
    // keep, n_tokens, n_heads, head_dim, d_state, n_groups, stream) - 444's verify walk without
    // per-row snapshots: each row's x | B | raw dt kept for the replay
    int (*mamba2_scan_seq_keep_f16)(const void*, const void*, const void*, uint32_t, const void*,
                                    const void*, const void*, void*, void*, uint32_t, uint32_t,
                                    uint32_t, uint32_t, uint32_t, void*);
    // 747: mamba2_rescan_f16 (descs, n, n_heads, head_dim, d_state, n_groups, stream) - replay of
    // kept rows: six u64 words a descriptor {src, dst, keep, A, dt_bias, rows}
    int (*mamba2_rescan_f16)(const void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 748: moe_topk_logit_sigmoid_batch (moe_topk_sigmoid_batch's arguments) - Kolibri 1's
    // router: select on raw logits + bias, weights sigmoid(logit) * scale, no renormalization
    int (*moe_topk_logit_sigmoid_batch)(const void*, const void*, float, uint32_t, uint32_t,
                                        void*, void*, uint32_t, void*);
    // 749: kquant_moe_down_mma_b16 (kquant_moe_down_mma's arguments) - the sorted down with each
    // weighted partial rounded to bf16 at the store; fold with moe_slot_combine_bf16
    int (*kquant_moe_down_mma_b16)(const void*, const void*, const void*, const void*,
                                   const void*, const void*, const void*, const void*,
                                   const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                   uint32_t, void*);
    // 750: kquant_gemm_w4a8_pipe3 (kquant_gemm_w4a8_pipe2's arguments) - the Q4_K prefill tile with
    // its activation tile double-buffered on the cp.async ring; byte-identical to pipe2, which it
    // hands every other type to
    int (*kquant_gemm_w4a8_pipe3)(const void*, const void*, const void*, const void*, void*,
                                  uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 751: sam3_patch_rows (pixels, out, pics, side, patch, win, ch, kp, stream) - u8 RGB
    // pictures -> SAM 3's patch GEMM rows, window-major, K zero-padded to kp
    int (*sam3_patch_rows)(const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                           uint32_t, void*);
    // 752: sam3_qkv_split_rope_h (qkv, bq, bk, bv, cos, sin, q, k, v, d, hd, rows, chip_rows,
    // qscale, stream) - 621 with k's bias and every row roped off a chip_rows-row table
    int (*sam3_qkv_split_rope_h)(const void*, const void*, const void*, const void*, const void*,
                                 const void*, void*, void*, void*, uint32_t, uint32_t, uint32_t,
                                 uint32_t, float, void*);
    // 753: sam3_rows_to_raster_h (x, out, pics, g, win, d, stream) - window-major f32 rows ->
    // raster f16 rows, the trunk's exit to the necks
    int (*sam3_rows_to_raster_h)(const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                 void*);
    // 754: sam3_convt2_bias_h (g, bias, out, pics, h, w, C, gelu, stream) - 2x2/s2 convT
    // depth-to-space + bias (+ erf GELU) off the GEMM's f32 landing, f16 raster out
    int (*sam3_convt2_bias_h)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t,
                              uint32_t, uint32_t, void*);
    // 755: f16_gemm_h_gelu_tanh (624's arguments) - bias + tanh-approximate GELU epilogue
    int (*f16_gemm_h_gelu_tanh)(const void*, const void*, void*, const void*, unsigned int,
                                unsigned int, unsigned int, void*);
    // 756: bf16_gemm_pf (bf16_gemm_mma's arguments; x = the rows as bf16) - the prefill bf16
    // GEMM: grouped tile walk, both operands on the cp.async ring; bit-identical to the unsplit
    // plain tile; -2 on a ragged in_dim
    int (*bf16_gemm_pf)(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                        uint32_t, void*);
    // 757: bf16_qkv_gemm_pf (bf16_qkv_gemm_mma's arguments; x = bf16 rows) - its fused q|k|v twin
    int (*bf16_qkv_gemm_pf)(const void*, const void*, void*, void*, void*, uint32_t, uint32_t,
                            uint32_t, uint32_t, void*);
    // 758: nvf4_moe_down_bs_b16 (nvf4_moe_down_bs's arguments; part holds bf16) - the sorted
    // NVFP4 down with each weighted partial rounded to bf16 at the store; fold with
    // moe_slot_combine_bf16 onto a residual that already holds the shared expert
    int (*nvf4_moe_down_bs_b16)(const void*, const void*, const void*, const void*,
                                const void*, const void*, const void*, const void*,
                                const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                uint32_t, uint32_t, void*);
    // 759: sam3_text_attn_h (q, k, v, out, prompts, T, H, hd, stream) - causal self-attention
    // over SAM 3's 32-token prompts, f16 planes [prompts][T][H][hd], q pre-scaled
    int (*sam3_text_attn_h)(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                            uint32_t, uint32_t, void*);
    // 760: sam3_seam_h (x, proj, bias, w, b, pos, out, outq, rows, n, period, npos, eps, flags,
    // stream) - every detector residual seam: x (+ proj + bias), pre/post LayerNorm or none, f16
    // out and f16 out + pos[row % period], none past npos
    int (*sam3_seam_h)(void*, const void*, const void*, const void*, const void*, const void*,
                       void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t,
                       void*);
    // 761: sam3_box_attn_h (q, k, v, bx, by, out, nq, nk, H, hd, gh, gw, nbias, stream) - the
    // decoder's image cross-attention with the factorized box bias by[q][y][h] + bx[q][x][h] on its
    // scores; rows past nbias unbiased
    int (*sam3_box_attn_h)(const void*, const void*, const void*, const void*, const void*, void*,
                           uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                           void*);
    // 762: sam3_rpb_tables (ref, w1x, b1x, w2x, b2x, w1y, b1y, w2y, b2y, tx, ty, nq, gh, gw, hid,
    // H, stream) - the two box-bias tables (log mode) for the reference boxes, f32
    int (*sam3_rpb_tables)(const void*, const void*, const void*, const void*, const void*,
                           const void*, const void*, const void*, const void*, void*, void*,
                           uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 763: sam3_box_sine (boxes, out, n, npf, mode, ld, temperature, stream) - sine embeddings of
    // boxes, f16: mode 0 the decoder query position [y|x|w|h], mode 1 the geometry box encoding
    // [y|x|h|w raw]
    int (*sam3_box_sine)(const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, float, void*);
    // 764: sam3_box_refine (ref, delta, bias, n, ld, stream) - ref = sigmoid(delta + bias +
    // inverse_sigmoid(ref)) in place, Meta's inverse sigmoid (eps 1e-3)
    int (*sam3_box_refine)(void*, const void*, const void*, uint32_t, uint32_t, void*);
    // 765: sam3_roi_align (feat, boxes, out, n, H, W, C, pooled, stream) - torchvision roi_align,
    // aligned=False, adaptive sampling, NHWC f32 in, [n][C][p][p] f16 out
    int (*sam3_roi_align)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                          uint32_t, void*);
    // 766: sam3_gn_relu_f16 (x, xb, w, b, out, part, stat, chips, P, C, G, eps, stream) - slot 613
    // with ReLU in place of GELU
    int (*sam3_gn_relu_f16)(const void*, const void*, const void*, const void*, void*, void*, void*,
                            uint32_t, uint32_t, uint32_t, uint32_t, float, void*);
    // 767: sam3_up2_add_h (prev, skip, out, pics, h, w, C, stream) - the pixel decoder seam:
    // f16(skip + nearest x2 (prev))
    int (*sam3_up2_add_h)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                          void*);
    // 768: sam3_score (hp, pp, presence, logit, prob, nq, d, scale, clamp, stream) - the dot-
    // product scorer's clamp(scale * hp . pp) and sigmoid(logit) * sigmoid(presence)
    int (*sam3_score)(const void*, const void*, const void*, void*, void*, uint32_t, uint32_t,
                      float, float, void*);
    // 769: f16_gemm_h_bias (w, x, y, bias, in_dim, out_dim, batch, stream) - the f16 landing with
    // an optional bias added before its round
    int (*f16_gemm_h_bias)(const void*, const void*, void*, const void*, unsigned int, unsigned int,
                           unsigned int, void*);
    // 770: sam3_resize_aa_u8 (src, dst, H, W, OH, OW, C, stream) - torchvision's antialiased
    // bilinear resize of a u8 HWC picture, to the bit (f32, torch's weights and walk, round half to
    // even)
    int (*sam3_resize_aa_u8)(const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                             void*);
    // 771: sam3_mask_up (logits, out, side, nq, q, H, W, stream) - query q's 288^2 mask logits
    // bilinear to the picture, sigmoid > 0.5, u8 0/1 column-major [W][H]
    int (*sam3_mask_up)(const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                        void*);
    // 772: sam3_rle (mask, starts, counts, nruns, n, cap, stream) - COCO RLE of a column-major 0/1
    // mask: zeros first, alternating run lengths; nruns 0xffffffff past cap
    int (*sam3_rle)(const void*, void*, void*, void*, uint64_t, uint32_t, void*);
    // 773: bf16_qkv_gemv_mr (bf16_qkv_gemm_mma's arguments) - q|k|v off the fused plane in one
    // decode-band (2..=8 rows) multi-row GEMV launch, rows routed per segment; -2 outside the band
    int (*bf16_qkv_gemv_mr)(const void*, const void*, void*, void*, void*, uint32_t, uint32_t,
                            uint32_t, uint32_t, void*);
    // 774: sam3_box_attn_mma (q, k, v, bx, by, part, out, nq, H, hd, gh, gw, nbias, nsplit,
    // stream) - 761 on the tensor cores, keys split across nsplit row-pair runs and folded in
    // order; part [nsplit][nq][H][hd + 2] f32 scratch, unread at nsplit 1. hd 32, gw 72 only
    int (*sam3_box_attn_mma)(const void*, const void*, const void*, const void*, const void*,
                             void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                             uint32_t, uint32_t, void*);
    // 775: f16_conv3_gemm (w, src, y, bias, chips, H, W, C, out_dim, src_chip_rows, stream) - a
    // 3x3 / stride 1 / pad 1 conv as one GEMM, the im2row gathered in the stage (bit-identical to
    // pd_dp_im2row3 + pd_f16_gemm on cc 8.6); src f16 [chips][rows][C], y f32, bias optional
    int (*f16_conv3_gemm)(const void*, const void*, void*, const void*, uint32_t, uint32_t,
                          uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 776: f16_gemm_qkv_rope (w, x, q, k, v, bias, cs, sn, in_dim, d, hd, batch, chip_rows,
    // qscale, stream) - the q|k|v projection landed as three half planes with its three biases,
    // the rotate-half rope on q/k and q's scale (pd_sam3_qkv_split_rope_h on the accumulator)
    int (*f16_gemm_qkv_rope)(const void*, const void*, void*, void*, void*, const void*,
                             const void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t,
                             uint32_t, float, void*);
    // 777: rmsnorm_add_scale_norm (x, proj, w_post, w_pre, xn, x16, n, eps, s, rows, stream) - a
    // sandwich post-norm fused with the next norm (+ an optional bf16 copy of xn; xn may be null);
    // bit-identical to rmsnorm_add_scale + rmsnorm_batch; -2 outside rows >= 256 / vec4
    int (*rmsnorm_add_scale_norm)(void*, const void*, const void*, const void*, void*, void*,
                                  uint32_t, float, float, uint32_t, void*);
    // 778: sam3_point_pe (xy, labels, g, emb, nap, out, n, nf, stream) - random-Fourier point
    // features + the label's embedding (labels null = the plain pe, the dense image pe)
    int (*sam3_point_pe)(const void*, const void*, const void*, const void*, const void*, void*,
                         uint32_t, uint32_t, void*);
    // 779: sam3_mask_down (in, w, b, lw, lb, out, H, W, cin, cout, in_stride, in_off, clamp, eps,
    // out16, stream) - one Conv2d k2 s2 -> LayerNorm2d -> GELU stage of the mask prompt
    int (*sam3_mask_down)(const void*, const void*, const void*, const void*, const void*, void*,
                          uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, float,
                          uint32_t, void*);
    // 780: sam3_up_skip (g, bias, skip, lw, lb, out, h, w, C, eps, out16, stream) - convT 2x2/s2
    // depth-to-space + bias + skip (+ LayerNorm2d) + GELU, the mask decoder's upscaling seam
    int (*sam3_up_skip)(const void*, const void*, const void*, const void*, const void*, void*,
                        uint32_t, uint32_t, uint32_t, float, uint32_t, void*);
    // 781: sam3_mlp3_rows (x, w1, b1, w2, b2, w3, b3, out, out16, rows, in, hid, od, ws1, ws2,
    // ws3, wsb, wsb3, sig, stream) - a 3-layer ReLU MLP a row, each row its own weights
    int (*sam3_mlp3_rows)(const void*, const void*, const void*, const void*, const void*,
                          const void*, const void*, void*, void*, uint32_t, uint32_t, uint32_t,
                          uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                          void*);
    // 782: sam3_mask_stats (m, counts, px, nm, k, delta, stream) - #(v > delta), #(v > -delta)
    // over column k of a [px][nm] logits plane (the single-mask stability score)
    int (*sam3_mask_stats)(const void*, void*, uint32_t, uint32_t, uint32_t, float, void*);
    // 783: sam3_fill_holes (m, lab, area, side, nm, k, max_area, stream) - background components
    // (8-connected, logit <= 0) of at most max_area pixels become logit 10, in place
    int (*sam3_fill_holes)(void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 784: sam3_mem_down3 (in, w, b, lw, lb, out, nb, H, W, cin, cout, mode, sh, sw, eps, out16,
    // stream) - one small Conv2d(k3, s2, p1) -> LayerNorm2d -> GELU stage of the memory
    // encoder's mask downsampler; modes 1 / 2 read the objects' logits (sigmoid / binarized)
    int (*sam3_mem_down3)(const void*, const void*, const void*, const void*, const void*, void*,
                          uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                          uint32_t, float, uint32_t, void*);
    // 785: f16_conv3s2_gemm (w, src, y, bias, chips, H, W, C, out_dim, src_chip_rows, stream) -
    // slot 775 at stride 2: H x W the output grid of a 2H x 2W source
    int (*f16_conv3s2_gemm)(const void*, const void*, void*, const void*, uint32_t, uint32_t,
                            uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 786: sam3_dwconv7_ln_h (in, w, b, lw, lb, out, nb, H, W, C, eps, stream) - depthwise
    // Conv2d(k7, p3) + bias -> LayerNorm2d, f32 channel-last in, f16 out
    int (*sam3_dwconv7_ln_h)(const void*, const void*, const void*, const void*, const void*,
                             void*, uint32_t, uint32_t, uint32_t, uint32_t, float, void*);
    // 787: sam3_ln_gelu_h (in, lw, lb, out, rows, n, eps, stream) - LayerNorm2d -> GELU(erf)
    // over channel-last rows, f32 in, f16 out
    int (*sam3_ln_gelu_h)(const void*, const void*, const void*, void*, uint32_t, uint32_t, float,
                          void*);
    // 788: sam3_rope_rows_h (in, out, cs, sn, rows, in_stride, in_off, d, group, nrope, period,
    // scale, stream) - f32 rows -> f16 with rotate-half rope on the first nrope rows of each group
    // (table row (r % group) % period), then * scale; cs null = a plain convert
    int (*sam3_rope_rows_h)(const void*, void*, const void*, const void*, uint32_t, uint32_t,
                            uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, void*);
    // 789: sam3_mem_attn_h (q, k, v, out, nq, nk, ngroups, dv, ldv, ldo, stream) - one-head
    // attention, a 256-wide score (q pre-scaled) and a 64- or 128-wide value, per group
    int (*sam3_mem_attn_h)(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                           uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 790: sam3_bank_mem_rows (mem, pos, tpos, kin, v, rows, stream) - a memory frame's bf16
    // rows [rows][64] to the memory attention's f16 key input m + (pos + tpos) and value m
    int (*sam3_bank_mem_rows)(const void*, const void*, const void*, void*, void*, uint32_t,
                              void*);
    // 791: sam3_bank_ptr_rows (pool, meta, w, b, kin, v, np, tmax, stream) - np object pointers
    // (pool rows meta[0..np], distances meta[np..2np]) to 4 f16 tokens each, the key input with
    // Linear(256 -> 64) over the 1-D sine of distance / tmax added
    int (*sam3_bank_ptr_rows)(const void*, const void*, const void*, const void*, void*, void*,
                              uint32_t, float, void*);
    // 792: sam3_mask_bits (planes, bits, area, stride, n, px, stream) - n f32 planes as bitplanes (> 0) and their areas
    int (*sam3_mask_bits)(const void*, void*, void*, uint64_t, uint32_t, uint32_t, void*);
    // 793: sam3_mask_pairs (a, b, inter, words, na, nb, stream) - pairwise popcount intersections of two bitplane sets
    int (*sam3_mask_pairs)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // 794: sam3_mask_clean (planes, lab, area, tot, stride, side, n, max_area, hole_val, sprinkle_val, stream) - Meta's fill_holes_in_mask_scores, holes then sprinkles
    int (*sam3_mask_clean)(void*, void*, void*, void*, uint64_t, uint32_t, uint32_t, uint32_t, float, float, void*);
    // 795: sam3_mask_set (plane, n, val, mode, stream) - a plane set to val (0) or clamped to at most val (1)
    int (*sam3_mask_set)(void*, uint64_t, float, uint32_t, void*);
    // 796: sam3_mask_up2 (logits, out, side, nq, q, H, W, mode, stream) - 771 with a threshold mode: 0 sigmoid > 0.5, 1 logit > 0
    int (*sam3_mask_up2)(const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 797: sam3_mask_owner (masks, scores, n, px, stream) - each pixel kept by the highest-scoring covering mask only
    int (*sam3_mask_owner)(void*, const void*, uint32_t, uint32_t, void*);
    // 798: sam3_mask_boxes (masks, out, n, H, W, stream) - each column-major u8 mask's {x0, y0, x1, y1, area}
    int (*sam3_mask_boxes)(const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // 799: sam3_pil_coeffs (bounds, kk, in_size, out_size, ksize, stream) - Pillow's bilinear taps for one axis, 22-bit fixed point
    int (*sam3_pil_coeffs)(void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // 800: sam3_pil_pass (src, dst, bounds, kk, rows, in_size, out_size, ch, ksize, axis, stream) - one Pillow resample pass over u8 HWC
    int (*sam3_pil_pass)(const void*, void*, const void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 801: sam3_patch_rows_norm (pixels, out, pics, side, patch, win, ch, kp, norm, stream) - 751 with a normalization: 0 pictures, 1 Meta's video frames
    int (*sam3_patch_rows_norm)(const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 802: sam3_mask_pick (src, dst, px, nq, q, stream) - column q of a pixel-major plane as a plane of its own
    int (*sam3_mask_pick)(const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // 803: sam3_resize_f32 (src, dst, n, ih, iw, oh, ow, istride, ostride, aa, mode, thr, lo, hi, stream) - torch's bilinear (aa 0) or antialiased bilinear (aa 1), optionally binarized
    int (*sam3_resize_f32)(const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint32_t, uint32_t, float, float, float, void*);
    // 804: sam3_mask_down4 (src, dst, w, b, n, s, istride, ostride, stream) - Conv2d(1, 1, k4, s4) + bias, 4s -> s
    int (*sam3_mask_down4)(const void*, void*, const void*, const void*, uint32_t, uint32_t, uint64_t, uint64_t, void*);
    // 805: sam3_nonoverlap (planes, counts, stride, n, px, write, stream) - pixel-wise argmax across planes: counts before / after, optional clamp of the losers
    int (*sam3_nonoverlap)(void*, void*, uint64_t, uint32_t, uint32_t, uint32_t, void*);
    // 806: eg2_rms (x, w, out, yq, n_rows, ple_tokens, scale, eps, stream) - rmsnorm(x * scale)
    // * w over 512-wide rows into f32 and/or the mmq-quantized layout; ple_tokens > 0 lays the
    // PLE planes out layer-major
    int (*eg2_rms)(const void*, const void*, void*, void*, uint32_t, uint32_t, float, float,
                   void*);
    // 807: eg2_sandwich (x, proj, wpost, wnext, xn, yq, rows, s, eps, stream) - x = (x +
    // rmsnorm(proj) * wpost) * s, then xn = rmsnorm(x) * wnext when wnext is set; yq takes the
    // mmq-quantized xn (or x)
    int (*eg2_sandwich)(void*, const void*, const void*, const void*, void*, void*, uint32_t,
                        float, float, void*);
    // 808: eg2_heads (qkv, pos, qw, kw, q16, k16, v16, rows, stride, head_dim, theta_scale, eps,
    // stream) - q/k/v RMS norm + split-half rope off the fused landing, f16 out
    int (*eg2_heads)(const void*, const void*, const void*, const void*, void*, void*, void*,
                     uint32_t, uint32_t, uint32_t, float, float, void*);
    // 809: eg2_attn (q16, k16, v16, cu, tiles, n_tiles, out, head_dim, window, stream) -
    // bidirectional varlen attention, symmetric window, f32 out
    int (*eg2_attn)(const void*, const void*, const void*, const void*, const void*, uint32_t,
                    void*, uint32_t, uint32_t, void*);
    // 810: eg2_pool (tok, cu, n_seq, dims, out, stream) - mean pool + L2 norm over the dims prefix
    int (*eg2_pool)(const void*, const void*, uint32_t, uint32_t, void*, void*);
    // 811: eg2_gemm_rows (data, scale, yq, y, in_dim, out_dim, batch, stream) - the small-pass
    // Q8_0 GEMM, bit-identical per output to the mmq tile
    int (*eg2_gemm_rows)(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                         uint32_t, void*);
    // 812: eg2_geglu_q (gate, up, ld, yq, in_dim, batch, stream) - GEGLU of strided rows into
    // the mmq layout
    int (*eg2_geglu_q)(const void*, const void*, uint32_t, void*, uint32_t, uint32_t, void*);
    // 813: eg2a_mel (pcm, n, window, fb, spans, twiddle, out, frames, llama_floor, stream) - the audio
    // log-mel frontend
    int (*eg2a_mel)(const void*, uint32_t, const void*, const void*, const void*, const void*,
                    void*, uint32_t, uint32_t, void*);
    // 814: eg2a_sscp (in, w, nw, out, t_in, f_in, c_in, c_out, eps, stream) - conv 3x3 s2 + LayerNorm
    // + ReLU
    int (*eg2a_sscp)(const void*, const void*, const void*, void*, uint32_t, uint32_t, uint32_t,
                     uint32_t, float, void*);
    // 815: eg2a_rows (x, y, y_lo, y_hi, post_w, y_scale, out_w, next_norm, next_w, n_lo, n_hi, x16,
    // rows, eps, stream) - the residual seam
    int (*eg2a_rows)(void*, const void*, float, float, const void*, float, const void*, uint32_t,
                     const void*, float, float, void*, uint32_t, float, void*);
    // 816: eg2a_act (y, out, total, lo, hi, silu, lo2, hi2, stream) - clamp, SiLU, clamp, f16
    int (*eg2a_act)(const void*, void*, uint64_t, float, float, uint32_t, float, float, void*);
    // 817: eg2a_attn (qkv, rel, pds, out, rows, lims, q_scale, k_scale, cap, stream) - chunked local
    // attention
    int (*eg2a_attn)(const void*, const void*, const void*, void*, uint32_t, const float*, float,
                     float, float, void*);
    // 818: eg2a_conv (g, dw, nw, out, rows, g_lo, g_hi, n_lo, n_hi, eps, stream) - GLU + depthwise
    // conv + norm + SiLU
    int (*eg2a_conv)(const void*, const void*, const void*, void*, uint32_t, float, float, float,
                     float, float, void*);
    // 819: eg2a_out (y, bias, out, rows, n, eps, stream) - bias + weightless RMS norm, f16
    int (*eg2a_out)(const void*, const void*, void*, uint32_t, uint32_t, float, void*);
    // 820: g4v_patchify - pd_g4v_patchify
    int (*g4v_patchify)(const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // 821: g4v_pos_norm - pd_g4v_pos_norm
    int (*g4v_pos_norm)(void*, const void*, const void*, void*, uint32_t, uint32_t, uint32_t, float,
                        void*);
    // 822: g4v_heads - pd_g4v_heads
    int (*g4v_heads)(const void*, const void*, const void*, uint32_t, const void*, const void*,
                     const void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, float,
                     void*);
    // 823: g4v_post - pd_g4v_post
    int (*g4v_post)(void*, const void*, const void*, const void*, void*, uint32_t, uint32_t, float,
                    void*);
    // 824: g4v_geglu - pd_g4v_geglu
    int (*g4v_geglu)(const void*, const void*, uint32_t, void*, uint32_t, uint32_t, uint32_t,
                     void*);
    // 825: g4v_pool - pd_g4v_pool
    int (*g4v_pool)(const void*, const void*, const void*, void*, uint32_t, uint32_t, uint32_t,
                    float, float, void*);
    // 826: f16_gemm_h_geglu_g4 - the f16 landing with Gemma 4's vision GEGLU epilogue
    int (*f16_gemm_h_geglu_g4)(const void*, const void*, void*, unsigned int, unsigned int,
                               unsigned int, void*);
    // 827: g4v_rope_table - pd_g4v_rope_table
    int (*g4v_rope_table)(const void*, const void*, void*, uint32_t, uint32_t, float, void*);
    // 828: q8_0_gemm_mmq_s - pd_q8_0_gemm_mmq_s
    int (*q8_0_gemm_mmq_s)(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                           uint32_t, void*);
    // 829: eg2_attn_s - pd_eg2_attn_s
    int (*eg2_attn_s)(const void*, const void*, const void*, const void*, const void*, uint32_t,
                      void*, uint32_t, uint32_t, uint32_t, void*);
    // 830: nvf4_moe_gu_swiglu_ms (nvf4_moe_gu_swiglu_bs's arguments over moe_align_bm(64)
    // blocks) - the sorted NVFP4 gate|up on a 3-deep ring with L2 prefetch, bit-identical
    int (*nvf4_moe_gu_swiglu_ms)(const void*, const void*, const void*, const void*,
                                 const void*, const void*, const void*, const void*,
                                 const void*, const void*, void*, void*, uint32_t, uint32_t,
                                 uint32_t, void*);
    // 831: nvf4_moe_down_ms_b16 (nvf4_moe_down_bs_b16's arguments over moe_align_bm(64)
    // blocks) - the down with each block's columns resident, bit-identical bf16 partials
    int (*nvf4_moe_down_ms_b16)(const void*, const void*, const void*, const void*,
                                const void*, const void*, const void*, const void*,
                                const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                uint32_t, uint32_t, void*);
    // 832: embed_gather_q8r (data, scales, tokens, out, embd, n_tokens, scale, stream) - the Q8_0
    // row-gather over the repacked streams, bit-identical to embed_gather_q8 (tied heads)
    int (*embed_gather_q8r)(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                            float, void*);
    // 833: mrope_vision_qkv_h (q, k, v, bq, bk, bv, positions, q16, k16, v16, n_tokens,
    // n_heads, head_dim, theta_scale, q_mul, stream) - the qwen-family tower's three f32
    // projections landed as 620's halves: rope + bias + scale on q, rope + bias on k, bias on v
    int (*mrope_vision_qkv_h)(const void*, const void*, const void*, const void*, const void*,
                              const void*, const void*, void*, void*, void*, uint32_t, uint32_t,
                              uint32_t, float, float, void*);
    // 834: f16_gemm_h_gelu_tanhf (w, x, y16, bias, scratch, in_dim, out_dim, batch, stream) -
    // the tower FFN up landing f16(gelu(Wx + b)) in pd_gelu_bias_f16's form, bit-identical to
    // pd_f16_gemm + pd_gelu_bias_f16 (which it runs through the f32 scratch where not fusable)
    int (*f16_gemm_h_gelu_tanhf)(const void*, const void*, void*, const void*, void*, unsigned int,
                                 unsigned int, unsigned int, void*);
    // 835: f16_gemm_bias_res (w, x, y, bias, scratch, in_dim, out_dim, batch, stream) - y +=
    // Wx + b on an f32 residual stream, bit-identical to pd_f16_gemm + pd_add_bias_res
    int (*f16_gemm_bias_res)(const void*, const void*, void*, const void*, void*, unsigned int,
                             unsigned int, unsigned int, void*);
    // 836: f16_gemm_h_silu (w, x, y, bias, in_dim, out_dim, batch, stream) - the f16
    // landing with bias + SiLU
    int (*f16_gemm_h_silu)(const void*, const void*, void*, const void*, unsigned int,
                           unsigned int, unsigned int, void*);
    // 837: dl_u8_to_h (src, dst, n, stream) - u8 -> half / 255
    int (*dl_u8_to_h)(const void*, void*, uint32_t, void*);
    // 838: dl_im2row_h (src, dst, ih, iw, c, oh, ow, kh, kw, stride, pad_t, pad_l, kpad,
    // stream) - k x k im2row over NHWC halves, tap order (ky, kx, c)
    int (*dl_im2row_h)(const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                       uint32_t, uint32_t, uint32_t, int32_t, int32_t, uint32_t, void*);
    // 839: dl_dwconv_h (src, dst, w, b, ih, iw, c, oh, ow, k, stride, act, stream) -
    // depthwise k x k conv, NHWC halves, f32 folded weights
    int (*dl_dwconv_h)(const void*, void*, const void*, const void*, uint32_t, uint32_t,
                       uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 840: dl_maxpool2_h (src, dst, h, w, c, stream) - 2 x 2 / stride 1 max pool, zero
    // pad bottom / right
    int (*dl_maxpool2_h)(const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // 841: dl_concat_h (src, dst, rows, c, ctot, off, stream) - channel concat into a
    // wider NHWC plane
    int (*dl_concat_h)(const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 842: dl_up2_h (src, dst, add, h, w, c, mode, stream) - 2x upsample, nearest /
    // bilinear (align_corners=False), optional add
    int (*dl_up2_h)(const void*, void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t,
                    void*);
    // 843: dl_add_h (a, b, dst, n, act, stream) - a + b over halves, act 0 / ReLU / SiLU
    int (*dl_add_h)(const void*, const void*, void*, uint64_t, uint32_t, void*);
    // 844: dl_rowscale_h (x, scale, rows, cols, stream) - rows of halves times a per-row f32
    int (*dl_rowscale_h)(void*, const void*, uint32_t, uint32_t, void*);
    // 845: dl_gather_rows (src, dst, idx, n, words, stream) - row gather by u32 index, rows of
    // 32-bit words
    int (*dl_gather_rows)(const void*, void*, const void*, uint32_t, uint32_t, void*);
    // 846: dl_mask_ref (logits, ref, q, h, w, stream) - per-query mask box (logit > 0) as the
    // initial reference point
    int (*dl_mask_ref)(const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // 847: dl_msda (value, off, logit, ref, out, q, h0, w0, h1, w1, h2, w2, stream) - multi-scale
    // deformable attention, 8 x 32, 3 levels, 4 points
    int (*dl_msda)(const void*, const void*, const void*, const void*, void*, uint32_t, uint32_t,
                   uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 848: dl_ref_step (ref, delta, ref16, q, stream) - box refinement step + the 8-wide f16
    // query-pos input
    int (*dl_ref_step)(void*, const void*, void*, uint32_t, void*);
    // 849: dl_order_votes (s, votes, q, stream) - reading-order votes, sigmoid(s - s^T) column
    // sums
    int (*dl_order_votes)(const void*, void*, uint32_t, void*);
    // 850: stop_mask_rows (logits, par, flags, rows, n, stream) - the reasoning stop mask: active
    // rows get stop pressure in flags and their stop logits set to -inf before sampling
    int (*stop_mask_rows)(void*, const void*, void*, uint32_t, uint32_t, void*);
    // 851: kquant_gemm_w4a8_pipe4 (kquant_gemm_w4a8_pipe2's arguments) - the k-quant prefill tile
    // with no unpacked weight tile: ldmatrix off the raw strips, nibbles and scales unpacked in
    // registers, activations on the ring for every type; byte-identical to pipe2, which it hands
    // the i-quant family to
    int (*kquant_gemm_w4a8_pipe4)(const void*, const void*, const void*, const void*, void*,
                                  uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 852: kquant_gemm_w4a8_sb (kquant_gemm_mma_ks's arguments) - the k-quant SMALL-BATCH decode
    // GEMM (b <= 8): 16-row tiles whose 8 warps stream round-robin K slices straight into mma
    // fragments from global, no staging; hands b > 8 and the i-quant family to mma_ks
    int (*kquant_gemm_w4a8_sb)(const void*, const void*, const void*, const void*,
                               const void*, void*, void*, uint32_t, uint32_t,
                               uint32_t, uint32_t, void*);
    // 853-861: Nemotron 3.5 ASR (asr/nemotron_asr.cuh), F32 class.
    // 853: nasr_gemm (x, w, scale, bias, y, K, N, M, mode, stream) - slot 722's F32-class GEMM on
    // Q8_0 kept as stored (int8 rows + the file's f16 block scales) with the conformer epilogues
    // (0 store, 2 accumulate, 6 SiLU, 7 accumulate half, 8 interleaved GLU, 9 ReLU)
    int (*nasr_gemm)(const void*, const void*, const void*, const void*, void*, uint32_t, uint32_t,
                     uint32_t, uint32_t, void*);
    // 854: nasr_sub_stem (mel, base, rows, valid, w, b, out, first, count, stream) - the
    // subsampler's causal 3x3/2 stem conv + ReLU at absolute frame coordinates
    int (*nasr_sub_stem)(const void*, int64_t, uint32_t, int64_t, const void*, const void*, void*,
                         int64_t, uint32_t, void*);
    // 855: nasr_sub_dw (in, base, rows, valid, fin, w, b, out, first, count, relu_in, stream) - a
    // separable stage's causal depthwise 3x3/2 conv, ReLU on read optional
    int (*nasr_sub_dw)(const void*, int64_t, uint32_t, int64_t, uint32_t, const void*, const void*,
                       void*, int64_t, uint32_t, uint32_t, void*);
    // 856: nasr_sub_flatten (in, out, rows, stream) - ReLU + [t][17][256] -> [t][256 * 17]
    int (*nasr_sub_flatten)(const void*, void*, uint32_t, void*);
    // 857: nasr_attention (qkv, segs, nseg, chunks, layer, rel, bu, bv, out, scale, stream) -
    // Transformer-XL relative-position attention under chunked_limited over every segment of a
    // pass: each stream's K/V rings + its window's rows, one CTA a (chunk, head)
    int (*nasr_attention)(const void*, const void*, uint32_t, uint32_t, uint32_t, const void*,
                          const void*, const void*, void*, float, void*);
    // 858: nasr_ring_put (src, ld, col0, segs, nseg, layer, which0, count, stream) - each
    // segment's last rows into its rings (0 K, 1 V, 2 conv) at slot frame % slots
    int (*nasr_ring_put)(const void*, uint32_t, uint32_t, const void*, uint32_t, uint32_t, uint32_t,
                         uint32_t, void*);
    // 859: nasr_dwconv (g, segs, nseg, rows, layer, w, nw, nb, out, stream) - the convolution
    // module's causal kernel-9 depthwise conv + LayerNorm + SiLU over a pass's rows
    int (*nasr_dwconv)(const void*, const void*, uint32_t, uint32_t, uint32_t, const void*,
                       const void*, const void*, void*, void*);
    // 860: nasr_greedy (w[19], proj, jobs, B, tokens, frames, part, stream) - the batched RNN-T
    // greedy walk of up to 32 streams, frame-speculative, one cooperative grid
    int (*nasr_greedy)(const void* const*, const void*, void*, uint32_t, void*, void*, void*, void*);
    // 861: nasr_prompt_relu (y, n, rows, segs, nseg, table, stream) - y = ReLU(y + the row's
    // segment's prompt bias row)
    int (*nasr_prompt_relu)(void*, uint32_t, uint32_t, const void*, uint32_t, const void*, void*);
    // 862-864: Gemma 4 12B's encoder-free media embedders (gemma4u.cuh), F32 class; the
    // projections between them are slot 722.
    // 862: g4u_patches (rgb, w, gw, n, ln_w, ln_b, out, eps, stream) - a resized u8 picture's
    // 48 px patches as 6912-wide rows in the file's CHW order, x 1/255, then patch_ln1
    int (*g4u_patches)(const void*, uint32_t, uint32_t, uint32_t, const void*, const void*, void*,
                       float, void*);
    // 863: g4u_post (h, ln2_w, ln2_b, pos, pos_size, gw, ln3_w, ln3_b, n, dim, eps_ln, eps_rms,
    // stream) - in place: patch_ln2, + pos_x[col] + pos_y[row], pos_norm, weightless RMS norm
    int (*g4u_post)(void*, const void*, const void*, const void*, uint32_t, uint32_t,
                    const void*, const void*, uint32_t, uint32_t, float, float, void*);
    // 864: g4u_audio (samples, n_samples, n_tok, out, eps, stream) - 640-sample frames (the last
    // zero-padded) through the weightless RMS norm
    int (*g4u_audio)(const void*, uint32_t, uint32_t, void*, float, void*);
    // 865: q8_0_gemm_mmq_gu (gate_data, gate_scale, up_data, up_scale, yq, yo, in_dim, n_ff,
    // batch, act, stream) - the FFN's gate and up mmq GEMMs in one launch, landing
    // glu(gate) * up quantized in the mmq layout (the down GEMM's input); act PD_ACT_GELU or
    // PD_ACT_SILU
    int (*q8_0_gemm_mmq_gu)(const void*, const void*, const void*, const void*, const void*,
                            void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 866: rmsnorm_add_scale_norm_q8 (x, proj, wpost, wpre, xn, yq, n, eps, s, rows, stream) -
    // slot 777's sandwich post-norm + next norm with the next norm landed mmq-quantized in yq
    // (xn optional); rows >= 256 and n % 128, -2 elsewhere
    int (*rmsnorm_add_scale_norm_q8)(void*, const void*, const void*, const void*, void*, void*,
                                     uint32_t, float, float, uint32_t, void*);
    // 867: nvf4_gemm_tc5w (data, scale_tiled, bias, xq, xs, y, scale2, in, out, batch, part,
    // part_floats, stream) - the W4A4 GEMM on tcgen05 kind::mxf4nvf4 (gemm/dense_nvf4_tc5.cuh),
    // pd_nvf4_gemm_f4's contract with the weight scales pre-tiled by 868; cc 10.0 only
    int (*nvf4_gemm_tc5w)(const void*, const void*, const void*, const void*, const void*, void*,
                          float, uint32_t, uint32_t, uint32_t, void*, uint64_t, void*);
    // 868: nvf4_tc5_tile_scales (scale, tiled, in, out, stream) - load-time repack of a weight
    // plane's e4m3 scale cells into 867's canonical tile order
    int (*nvf4_tc5_tile_scales)(const void*, void*, uint32_t, uint32_t, void*);
    // 869: f8_gemm_tc5x (data, scale, xq, xs, y, in, out, batch, part, part_floats, stream) -
    // the W8 (e4m3 + ue8m0-per-32) GEMM on tcgen05 kind::mxf8f6f4 (dense_nvf4_tc5.cuh's F8
    // instantiation), f8d_gemm_mma_ks's contract; cc 10.0 only
    int (*f8_gemm_tc5x)(const void*, const void*, const void*, const void*, void*, uint32_t,
                        uint32_t, uint32_t, void*, uint64_t, void*);
    // 870: f8row_gemm_tc5x (data, w_rowscale, xq, x_rowscale, y, in, out, batch, stream) - the
    // per-row-scale e4m3 GEMM on the same tcgen05 pipeline (ROW instantiation), pd_f8row_gemm's
    // contract; cc 10.0 only
    int (*f8row_gemm_tc5x)(const void*, const void*, const void*, const void*, void*, uint32_t,
                           uint32_t, uint32_t, void*);
    // 871: qwv_patchify (rgb, out, m0, m1, m2, s0, s1, s2, tw, th, patch, batch, stream) - the
    // qwen tower's resized u8 pictures -> f16 patch rows in the merged 2x2 order, normalized
    int (*qwv_patchify)(const void*, void*, float, float, float, float, float, float, uint32_t,
                        uint32_t, uint32_t, uint32_t, void*);
    // 872: attn_prefill_tc5_vl - attn_prefill_f16_paged_vl's contract (same arguments) at 128-row
    // tiles with both GEMMs on tcgen05 (e4m3 class); hd 256 fp8 G 6, cc 10.0 only
    int (*attn_prefill_tc5_vl)(const void*, const void*, const void*, const void*, void*,
                               const void*, const void*, uint32_t, const void*, uint32_t,
                               uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t,
                               void*);
    // 873: causal_conv1d_silu_qkv_win_qkc (x, w, win, q, k, v, rows, HK, HV, s, k, stream) - slot
    // 446 for one RESUMED span: the taps before x come from the slot's conv window
    int (*causal_conv1d_silu_qkv_win_qkc)(const void*, const void*, const void*, void*, void*,
                                          void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                          uint32_t, void*);
    // 874: nvf4_gemm_tc5_swq (data, scale_tiled, xq, xs, q, qs, scale2, in, out = 2 ff, batch,
    // stream) - slot 533's interleaved gate|up SWQ contract on tcgen05 (tc5w's tiled weight
    // scales); cc 10.0 only
    int (*nvf4_gemm_tc5_swq)(const void*, const void*, const void*, const void*, void*, void*,
                             float, uint32_t, uint32_t, uint32_t, void*);
    // 875: conv_step_slots_qkvn (wins, x_new, w, q, k, v, slots, batch, x_stride, HK, HV, s, k,
    // stream) - the decode DeltaNet front (conv step + silu + split + q/k norms + GQA widening)
    // in one launch, bit-identical to conv_step_slots_s + deltanet_split_gqa_norm; k = 4 only
    int (*conv_step_slots_qkvn)(void*, const void*, const void*, void*, void*, void*, const void*,
                                uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 876: add_rmsnorm_nvf4_batch (x, proj, w, out, q, qs, n, eps, batch, stream) -
    // add_rmsnorm_batch + quantize_nvf4 in one launch, bit-identical to the pair; NotSupported
    // where add_rmsnorm_batch would not take its register-row kernel
    int (*add_rmsnorm_nvf4_batch)(void*, const void*, const void*, void*, void*, void*, uint32_t,
                                  float, uint32_t, void*);
    // 877: add_rmsnorm_e4m3_batch - 876 with quantize_e4m3's per-32 linear e4m3 planes
    int (*add_rmsnorm_e4m3_batch)(void*, const void*, const void*, void*, void*, void*, uint32_t,
                                  float, uint32_t, void*);
    // 878: gated_rmsnorm_e4m3_zs (x, z, z_bstride, heads, weight, out, q, scale, n_rows, d, eps,
    // stream) - gated_rmsnorm_e4m3 with row r's z at (r / heads) * z_bstride + (r % heads) * d;
    // d == 128 only (NotSupported otherwise)
    int (*gated_rmsnorm_e4m3_zs)(const void*, const void*, uint32_t, uint32_t, const void*, void*,
                                 void*, void*, uint32_t, uint32_t, float, void*);
    // 879: add_rmsnorm_nvf4_batch_sw - 876 with the scales in the tcgen05 GEMM's swizzled atom
    // layout (qs: ceil(batch / 128) * 128 rows' worth); n % 64 == 0
    int (*add_rmsnorm_nvf4_batch_sw)(void*, const void*, const void*, void*, void*, void*, uint32_t,
                                     float, uint32_t, void*);
    // 880: swiglu_fused_nvf4_il_sw - swiglu_fused_nvf4_il with the scales swizzled likewise
    int (*swiglu_fused_nvf4_il_sw)(const void*, void*, void*, uint32_t, uint32_t, void*);
    // 881: nvf4_gemm_tc5w_sw - nvf4_gemm_tc5w reading pre-swizzled activation scales (879 / 880)
    // with no swizzle launch; NotSupported at batch <= 64
    int (*nvf4_gemm_tc5w_sw)(const void*, const void*, const void*, const void*, const void*, void*,
                             float, uint32_t, uint32_t, uint32_t, void*, uint64_t, void*);
    // 882: f8_gemm_tc5x_t (data, scale_tiled, xq, xs, y, in, out, batch, part, part_floats, stream)
    // - f8_gemm_tc5x with the weight scales pre-tiled by 883, both operands' scale tiles by bulk
    // copy; NotSupported at batch <= 64
    int (*f8_gemm_tc5x_t)(const void*, const void*, const void*, const void*, void*, uint32_t,
                          uint32_t, uint32_t, void*, uint64_t, void*);
    // 883: f8_tc5_tile_scales (scale, tiled, in, out, stream) - a W8 plane's ue8m0 cells into 882's
    // tile order; tiled = ceil(out / 128) * (in / 128) * 512 bytes
    int (*f8_tc5_tile_scales)(const void*, void*, uint32_t, uint32_t, void*);
    // 884: add_rmsnorm_e4m3_batch_sw - 877 with the scales in the swizzled atom layout (qs holds
    // ceil(batch / 128) * 128 rows' worth) for 887; n % 128 == 0
    int (*add_rmsnorm_e4m3_batch_sw)(void*, const void*, const void*, void*, void*, void*, uint32_t, float,
                                     uint32_t, void*);
    // 885: gated_rmsnorm_e4m3_zs_sw (x, z, z_bstride, heads, weight, out, q, scale, n_rows, d, eps,
    // n_w, stream) - 878 with the scales swizzled for the out-proj GEMM (n_w = its in_dim / 128)
    int (*gated_rmsnorm_e4m3_zs_sw)(const void*, const void*, uint32_t, uint32_t, const void*, void*, void*,
                                    void*, uint32_t, uint32_t, float, uint32_t, void*);
    // 886: quantize_e4m3_sw (x, q, scale, n_row, rows, stream) - quantize_e4m3 with the scales
    // swizzled; n_row % 128 == 0
    int (*quantize_e4m3_sw)(const void*, void*, void*, uint32_t, uint32_t, void*);
    // 887: f8_gemm_tc5x_tsw - 882 with the activation scales already swizzled (884-886): no
    // swizzle launch; NotSupported at batch <= 64
    int (*f8_gemm_tc5x_tsw)(const void*, const void*, const void*, const void*, void*, uint32_t,
                            uint32_t, uint32_t, void*, uint64_t, void*);
    // 888: rmsnorm_e4m3_row_xn (x, w, xn, q, rscale, n, eps, rows, stream) - rmsnorm_e4m3_row also
    // landing the f32 normed row in xn
    int (*rmsnorm_e4m3_row_xn)(const void*, const void*, void*, void*, void*, uint32_t, float, uint32_t,
                               void*);
    // 889: add_rmsnorm_e4m3_row_xn (x, proj, w, xn, q, rscale, n, eps, rows, stream) - the same for
    // add_rmsnorm_e4m3_row
    int (*add_rmsnorm_e4m3_row_xn)(void*, const void*, const void*, void*, void*, void*, uint32_t, float,
                                   uint32_t, void*);
    // 890: np_patch_u8 (canvas, out16, h, w, mean0..2, std0..2, stream) - Nemotron 3.5 Parse's
    // pixels: an RGB8 h x w canvas (both % 16) -> /255, CLIP-normalized, one f16 row of 768 per
    // 16x16 patch in (c, ky, kx) order, patches raster over the canvas
    int (*np_patch_u8)(const void*, void*, uint32_t, uint32_t, float, float, float, float, float,
                       float, void*);
    // 891: np_pen_argmax (logits, seen, row_slot, extra, n_extra, penalty, vocab, words, rows,
    // write_back, out_ids, stream) - HF repetition penalty over a slot's seen-id bitmap plus
    // n_extra per-row ids (UINT32_MAX = none), then argmax (lowest id on ties); write_back != 0
    // leaves the penalized logits in place
    int (*np_pen_argmax)(void*, const void*, const void*, const void*, uint32_t, float, uint32_t,
                         uint32_t, uint32_t, uint32_t, void*, void*);
    // 892: np_seen_or (seen, slots, toks, n, words, stream) - set toks[i]'s bit in slot slots[i]'s
    // bitmap (words u32 a slot)
    int (*np_seen_or)(void*, const void*, const void*, uint32_t, uint32_t, void*);
    // 893: np_vit_attn (q, k, v, out, n, n_heads, in_stride, bq, bv, qscale, stream) - unmasked
    // self-attention over one page's n rows at head_dim 72 exactly: q/k/v rows in_stride halves
    // apart (the fused qkv landing works directly), bq non-null = q gets (q + bq) * qscale at its
    // load (else q arrives scaled by log2(e)/sqrt(72)), bv non-null = added in the epilogue;
    // out [row][head][72] f16; cc 8.0+
    int (*np_vit_attn)(const void*, const void*, const void*, void*, uint32_t, uint32_t, uint32_t,
                       const void*, const void*, float, void*);
    // 894: f16_gemm_ring (w, x, y, bias, in_dim, out_dim, batch, epi, stream) - the f32-landing
    // f16 GEMM on the unsplit mma rings only (never the GEMV band or the K-split), so a row's bits
    // do not depend on the call's row count; epi 0 = y = W x, 1 = y += W x + bias; in_dim % 8 == 0
    int (*f16_gemm_ring)(const void*, const void*, void*, const void*, uint32_t, uint32_t,
                         uint32_t, uint32_t, void*);
    // 895: f16_gemm_h_swiglu (w, x, y, in_dim, out_dim, batch, stream) - the f16 landing of
    // silu(gate) * up off a 16-row-block re-laid gate|up weight (gate rows first), y [batch][out/2];
    // the mma rings only, so a row's bits do not depend on the row count; out_dim % 16 == 0
    int (*f16_gemm_h_swiglu)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // 896: ne_patch_u8 (canvas, out16, h, w, m0..2, s0..2, stream) - Nemotron 3.5 Embed's pixels: an
    // RGB8 h x w canvas (both % 14) -> (u - m) / s (mean / std pre-multiplied by 255), one f16 row
    // of 592 (588 + zero pad) per 14x14 patch in (c, ky, kx) order, patches raster
    int (*ne_patch_u8)(const void*, void*, uint32_t, uint32_t, float, float, float, float, float,
                       float, void*);
    // 897: ne_rms_h (x, w, out16, rows, d, eps, stream) - f16(x * rsqrt(mean(x^2) + eps) * w) over
    // [rows][d] f32, d in {1024, 2048, 4096}, one fixed block shape a row
    int (*ne_rms_h)(const void*, const void*, void*, uint32_t, uint32_t, float, void*);
    // 898: ne_embed_rows (src, emb, pic, out, rows, d, stream) - out[r] = the bf16 embedding row
    // src[r] widened, or (top bit set) pic row src[r] & 0x7fffffff; d % 8 == 0
    int (*ne_embed_rows)(const void*, const void*, const void*, void*, uint32_t, uint32_t, void*);
    // 899: ne_rope_qk (qkv, pos, cos, sin, rows, nh, nkv, hd, stride, qscale, l4_beta, l4_orig,
    // stream) - in-place rotate-half rope on the q and k heads at each row's start (tables
    // [*][hd/2] f32 at row pos[r]), q then x qscale x (1 + l4_beta ln(1 + floor(pos / l4_orig)))
    int (*ne_rope_qk)(void*, const void*, const void*, const void*, uint32_t, uint32_t, uint32_t,
                      uint32_t, uint32_t, float, float, uint32_t, void*);
    // 900: ne_attn (qkv, cu, tiles, n_tiles, out, nh, nkv, hd, stream) - bidirectional packed-varlen
    // GQA attention off the fused landing [rows][(nh + 2 nkv) hd] (q pre-scaled in the log2
    // domain), one block a (query tile, kv head); out f16 [rows][nh][hd]; (hd, nh / nkv) in
    // {(128, 4), (64, 1)}; sm_80+
    int (*ne_attn)(const void*, const void*, const void*, uint32_t, void*, uint32_t, uint32_t,
                   uint32_t, void*);
    // 901: ne_pool (x, cu, score, mean_out, out, n_seq, d, dims, stream) - per sequence the f64
    // row-order mean of x [rows][d] f32 (mean_out optional), then out [n_seq][dims] = the first
    // dims components unit-normed (score null) or out [n_seq] = mean . score
    int (*ne_pool)(const void*, const void*, const void*, void*, void*, uint32_t, uint32_t,
                   uint32_t, void*);
    // 902: ne_add_rms_h (x, proj, w, out16, rows, d, eps, stream) - x += proj over [rows][d] f32,
    // then (w non-null) out16 = 897's RMSNorm of the updated rows; d in {1024, 2048, 4096}
    int (*ne_add_rms_h)(void*, const void*, const void*, void*, uint32_t, uint32_t, float, void*);
    // 903: moe_topk_sigmoid_batch_wide (moe_topk_sigmoid_batch's arguments) - the sigmoid +
    // correction-bias router past 256 experts / top-16: up to 512 experts, top-32 (Nemotron
    // 3.5 Super: 512, top-22); same picks and weights as moe_topk_sigmoid_batch where both fit
    int (*moe_topk_sigmoid_batch_wide)(const void*, const void*, float, uint32_t, uint32_t,
                                       void*, void*, uint32_t, void*);
    // 904: nvl_resample (src, dst, src_u8, lines, in, out, horiz, xmin, xsize, w, taps, ch,
    // stream) - one separable pass of torch's float antialiased bicubic over interleaved rows,
    // the per-output taps + f32 weights supplied (Nemotron 3.5 Super VL's processor)
    int (*nvl_resample)(const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                        const void*, const void*, const void*, uint32_t, uint32_t, void*);
    // 905: nvl_patchify_h (img, out, h, w, p, m0, m1, m2, s0, s1, s2, stream) - f32 HWC
    // (0..255) -> (v / 255 - mean) / std, p x p patches flattened (c, ky, kx), f16 rows
    int (*nvl_patchify_h)(const void*, void*, uint32_t, uint32_t, uint32_t, float, float, float,
                          float, float, float, void*);
    // 906: nvl_pos_add (x, grid, g, m, hp, wp, d, stream) - RADIO's cropped position field: the
    // g x g grid bilinearly resized to m x m (align_corners=False), its top-left hp x wp added
    int (*nvl_pos_add)(void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                       void*);
    // 907: nvl_relu2 (x, n, stream) - relu(x)^2 in place, f32
    int (*nvl_relu2)(void*, uint64_t, void*);
    // 908: ph_linear (x, ln_w, ln_b, mod, w, w_bf16, bias, res, gate, y, rows, in, out, eps, pro, epi, kc, vc, pos_dev, pos0, cap, esplit, hint, stream) - Phonon's one-row-class linear (GEMV): y = epi(W prologue(x) + b) over BF16 or F32 weights, F32 math; prologue none / LayerNorm / LayerNorm (+affine) with adaLN modulation, epilogue none / +res / GELU-erf / SiLU / res + gate * v / the qkv rope with K/V cache writes; outputs from esplit on take no epilogue; hint = the weights' L2 policy
    int (*ph_linear)(const void*, const void*, const void*, const void*, const void*, uint32_t, const void*, const void*, const void*, void*, uint32_t, uint32_t, uint32_t, float, uint32_t, uint32_t, void*, void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 909: ph_rope_kv (qkv, q, kc, vc, pos_dev, pos0, rows, cap, stream) - Phonon's RoPE (interleaved pairs, theta 1e4, 8 heads x 64) on q/k, k/v into ring caches [cap][512] at the device-held position
    int (*ph_rope_kv)(const void*, void*, void*, void*, const void*, uint32_t, uint32_t, uint32_t, void*);
    // 910: ph_attn (q, kc, vc, part, out, ctr, pos_dev, pos0, rows, cap, window, nsplit, stream) - Phonon's causal (optionally windowed) attention over the f32 ring caches, 64-key splits merged by each head's last block (ticket in ctr)
    int (*ph_attn)(const void*, const void*, const void*, void*, void*, void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 911: ph_layernorm (x, w, b, y, rows, d, eps, stream) - Phonon's LayerNorm rows (the wide passes' GEMM inputs)
    int (*ph_layernorm)(const void*, const void*, const void*, void*, uint32_t, uint32_t, float, void*);
    // 912: ph_point (a, b, y, n, period, mode, alpha, stream) - Phonon's elementwise ops: a + alpha * b (broadcast), ELU, SiLU(a + b), a * std + mean, cos/sin, y + b * a
    int (*ph_point)(const void*, const void*, void*, uint64_t, uint32_t, uint32_t, float, void*);
    // 913: ph_im2col (x, hist, y, rows, c, k, elu, stream) - Mimi's causal conv input rows for a GEMM: k taps side by side over [hist ; x], optional ELU
    int (*ph_im2col)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 914: ph_history (x, hist, rows, c, keep, stream) - the conv history update: the last `keep` raw rows of [hist ; x]
    int (*ph_history)(const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // 915: ph_upsample (x, hist, w, y, frames, stream) - Mimi's depthwise x16 upsample (conv_transpose1d, width 32, groups 512), streamed
    int (*ph_upsample)(const void*, const void*, const void*, void*, uint32_t, void*);
    // 916: ph_conv (x, hist, w, bias, y, rows, cin, n, k, elu, resid, stream) - Mimi's narrow causal conv straight from its input rows (no im2col plane): rows staged once a tile with their history, ELU applied; weights [n][k cin]; optional residual accumulate
    int (*ph_conv)(const void*, const void*, const void*, const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 917: ph_conv_gemm (x, w, bias, y, rows, cin, n, k, resid, stream) - Mimi's causal conv as the 3xTF32 GEMM (698) reading its im2col rows in place: x = [k - 1 history rows ; rows] at pitch cin, weights [n][k cin]; optional residual accumulate
    int (*ph_conv_gemm)(const void*, const void*, const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 918: nvf4_moe_gu_swiglu_w16r - the W16 expert pair's up over ROW-MAJOR
    // planes with a SwiGLU gate|up (moe/nvf4_w16r.cuh): routed gate/up +
    // their per-expert f32 factors, shared gate/up + theirs, the 32-row
    // sorting, bf16 x -> bf16 act [rows][k ff_r + ff_s]. Pure append.
    int (*nvf4_moe_gu_swiglu_w16r)(const void*, const void*, const void*, const void*,
                                   const void*, const void*, const void*, const void*,
                                   const void*, const void*, float, float, const void*,
                                   const void*, const void*, const void*, void*, uint32_t,
                                   uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 919: nvf4_moe_down_part_w16r - its down over row-major planes, per-slot
    // f32 partials [rows][k + 1][embd] (slot k = shared). Pure append.
    int (*nvf4_moe_down_part_w16r)(const void*, const void*, const void*, const void*,
                                   const void*, float, const void*, const void*,
                                   const void*, const void*, const void*, void*, uint32_t,
                                   uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 920-923: the W4A16 prefill tile (gemm/nvf4_pf.cuh) - NVFP4 row planes
    // x bf16 rows on m16n8k16 at prefill widths, the codes decoded once a
    // tile. 920 dense (f32 out, strided), 921 dense SwiGLU gate|up (bf16
    // out), 922 / 923 the routed gate|up / down (bf16 partials) over
    // moe_align_bm(64) blocks.
    // Pure append.
    int (*nvf4_pf_gemm)(const void*, const void*, float, const void*, uint32_t, uint32_t,
                        void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*nvf4_pf_gu)(const void*, const void*, float, const void*, const void*, float,
                      const void*, uint32_t, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                      uint32_t, void*);
    int (*nvf4_pf_moe_gu)(const void*, const void*, const void*, const void*, const void*,
                          const void*, const void*, const void*, const void*, const void*,
                          void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*nvf4_pf_moe_dn)(const void*, const void*, const void*, const void*, const void*,
                          const void*, const void*, const void*, uint32_t, void*, uint32_t,
                          uint32_t, uint32_t, uint32_t, void*);
    // 924: a prefill layer's residual tail + the next norm with its bf16
    // rows (norm/add_norm16.cuh): mode 0 add_rmsnorm, mode 1 the bf16
    // slot fold + add + rmsnorm_batch. 925: slot 653 with a bf16 output
    // plane (the f16 wide rung only). Pure append.
    int (*add_norm16)(void*, const void*, const void*, uint32_t, const void*, void*, void*,
                      uint32_t, float, uint32_t, uint32_t, void*);
    int (*attn_prefill_f16_paged_o16)(const void*, const void*, const void*, const void*,
                                      void*, const void*, const void*, const void*,
                                      const void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                      uint32_t, uint32_t, uint32_t, float, uint32_t, void*);
    // 926: 922 with the plane's expert count (its weight copy width election).
    // Pure append.
    int (*nvf4_pf_moe_gu_ne)(const void*, const void*, const void*, const void*, const void*,
                             const void*, const void*, const void*, const void*, const void*,
                             void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 927: up to three Row-plane W4A16 GEMVs over the same <= 8 rows in one
    // launch (moe/nvf4_expert.cuh). Pure append.
    int (*nvf4_gemm_mr3)(const void*, const void*, float, void*, uint32_t, const void*,
                         const void*, float, void*, uint32_t, const void*, const void*, float,
                         void*, uint32_t, const void*, uint32_t, uint32_t, void*);
    // 928: the router's exact-f32 tiles at any row count (gemm/f32_qkv.cuh).
    // Pure append.
    int (*gemm_f32_tiled)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // 929: the f32 norm + rope v3 arm with q landing f16 pre-scaled for the
    // f16 wide rung (elementwise.cuh). 930: slot 925 reading that q (batch 0
    // = readiness probe). Pure append.
    int (*qkv_norm_rope_batch_q16)(const void*, const void*, const void*, const void*,
                                   const void*, void*, void*, void*, const void*, uint32_t,
                                   uint32_t, uint32_t, float, float, float, float, float, float,
                                   float, uint32_t, float, void*);
    int (*attn_prefill_f16_paged_q16)(const void*, const void*, const void*, const void*,
                                      void*, const void*, const void*, const void*,
                                      const void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                      uint32_t, uint32_t, uint32_t, float, uint32_t, void*);
    // 931: up to three 920 planes (q|k|v) over the same rows in one launch
    // (gemm/nvf4_pf.cuh). Pure append.
    int (*nvf4_pf_gemm3)(const void*, const void*, float, void*, uint32_t, uint32_t,
                         const void*, const void*, float, void*, uint32_t, uint32_t,
                         const void*, const void*, float, void*, uint32_t, uint32_t,
                         const void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 932: the routed gate|up (926) and the shared expert's (921) in one grid;
    // 933: the routed down (923) and the shared down (920) in one grid
    // (gemm/nvf4_pf.cuh). Pure append.
    int (*nvf4_pf_moe_gu_sh)(const void*, const void*, const void*, const void*, const void*,
                             const void*, const void*, const void*, const void*, const void*,
                             void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                             const void*, const void*, float, const void*, const void*, float,
                             uint32_t, uint32_t, uint32_t, void*);
    int (*nvf4_pf_moe_dn_sh)(const void*, const void*, const void*, const void*, const void*,
                             const void*, const void*, const void*, uint32_t, void*, uint32_t,
                             uint32_t, uint32_t, uint32_t, const void*, const void*, float,
                             void*, uint32_t, uint32_t, uint32_t, void*);
    // 934: 931's q|k|v grid with the q / k norm + rope in its epilogues
    // (gemm/nvf4_pf.cuh). Pure append.
    int (*nvf4_pf_qkv_nr)(const void*, const void*, float, const void*, const void*, float,
                          const void*, const void*, float, void*, void*, void*, void*, uint32_t,
                          uint32_t, const void*, const void*, const void*, uint32_t, float,
                          const float*, float, const void*, uint32_t, uint32_t, void*);
    // 935-939: Unlimited-OCR-2's SR-SWA (attn/dash.cuh): the page-2D rope, the
    // router's block summaries and route / select, the sparse attention over the
    // paged f16 pool, and the page-count guard. Pure append.
    int (*dash_rope2d)(void*, void*, void*, void*, const void*, const void*, const void*,
                       const void*, uint32_t, uint32_t, uint32_t, float, void*);
    int (*dash_summary)(const void*, uint32_t, void*, void*, const void*, const void*,
                        uint32_t, uint32_t, void*);
    int (*dash_route)(const void*, uint32_t, const void*, uint32_t, const void*, void*, void*,
                      void*, uint32_t, uint32_t, uint32_t, uint32_t, float, float, float, void*);
    int (*dash_attn_f16)(const void*, const void*, const void*, void*, const void*, uint32_t,
                         const void*, const void*, const void*, const void*, uint32_t, uint32_t,
                         float, uint32_t, void*);
    int (*dash_guard)(void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*f16_gemm_h_act)(const void*, const void*, void*, const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*qkv_bias_split)(const void*, const void*, void*, void*, void*, uint32_t, uint32_t, void*);
    // 942-944: Nemotron 3.5 Transcribe's speech encoder glue (asr/transcribe.cuh):
    // per-feature mel normalization, per-head q/k LayerNorm + partial rope, the
    // speaker fusion. Pure append.
    int (*tr_mel_norm)(const void*, void*, uint32_t, uint32_t, void*);
    int (*tr_qk_norm_rope)(void*, const void*, const void*, const void*, const void*, const void*,
                           const void*, uint32_t, uint32_t, uint32_t, float, void*);
    int (*tr_fuse)(const void*, const void*, const void*, const void*, const void*, void*,
                   uint32_t, uint32_t, float, void*);
    // 945-946: the speech LM MTP block's FP8 expert GEMVs (asr/transcribe.cuh).
    int (*f8r_moe_up_relu2)(const void*, const void*, const void*, const void*, void*, uint32_t,
                            uint32_t, uint32_t, uint32_t, void*);
    int (*f8r_moe_down)(const void*, const void*, const void*, const void*, const void*, void*,
                        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 947-948: a mamba verify round's runs in one launch each (mamba/core.cuh).
    int (*mamba_conv_seq_runs)(const void*, void*, const void*, uint32_t, uint32_t, const void*,
                               const void*, void*, uint32_t, uint32_t, const void*, uint32_t,
                               uint32_t, void*);
    int (*mamba2_scan_seq_keep_runs_f16)(const void*, uint32_t, const void*, const void*,
                                         uint32_t, const void*, const void*, const void*, void*,
                                         void*, const void*, uint32_t, uint32_t, uint32_t,
                                         uint32_t, uint32_t, void*);
    // 949: the speech encoder's speaker activity codes on the device (asr/transcribe.cuh).
    int (*tr_codes)(const void*, void*, uint32_t, uint32_t, void*);
    // 950: the diarizer's attention over packed windows (diarization.cuh).
    int (*diar_attention_varlen)(const void*, const void*, const void*, void*, const void*,
                                 uint32_t, uint32_t, uint32_t, void*);
    // 951-953: the MTP block's FP8 experts over expert-sorted blocks (asr/transcribe.cuh).
    int (*f8r_moe_up_relu2_sorted)(const void*, const void*, const void*, const void*,
                                   const void*, const void*, void*, uint32_t, uint32_t, uint32_t,
                                   uint32_t, void*);
    int (*f8r_moe_down_sorted)(const void*, const void*, const void*, const void*, const void*,
                               const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*f8r_moe_combine)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t,
                           uint32_t, void*);
    // 954: a prompt walk's f16 seq scans over a run table (mamba/core.cuh).
    int (*mamba2_scan_seq_runs_f16)(void*, uint32_t, const void*, const void*, uint32_t,
                                    const void*, const void*, const void*, void*, const void*,
                                    const void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                    uint32_t, void*);
    // 955: slot 947's run walk chunked on grid.z, in place allowed (mamba/core.cuh).
    int (*mamba_conv_seq_runs_chunked)(const void*, void*, const void*, uint32_t, uint32_t,
                                       const void*, const void*, void*, uint32_t, uint32_t,
                                       const void*, uint32_t, uint32_t, uint32_t, void*);
    // 956-957: the skinny / wide tiled down twins, bf16 partials from row vf
    // on (moe/nvf4_st.cuh).
    int (*nvf4_moe_down_st_bf16)(const void*, const void*, const void*, const void*,
                                 const void*, const void*, const void*, const void*,
                                 const void*, void*, uint32_t, uint32_t, uint32_t,
                                 uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*nvf4_moe_down_stw_bf16)(const void*, const void*, const void*, const void*,
                                  const void*, const void*, const void*, const void*,
                                  const void*, void*, uint32_t, uint32_t, uint32_t,
                                  uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 958-960: Transcribe's CTC timestamp head (asr/transcribe.cuh).
    int (*tr_ctc_qk_norm_rope)(void*, const void*, const void*, const void*, const void*,
                               const void*, uint32_t, uint32_t, uint32_t, uint32_t, float,
                               void*);
    int (*tr_ctc_attention)(const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    int (*tr_ctc_lse_gather)(const void*, const void*, uint32_t, uint32_t, const void*,
                             uint32_t, void*, void*);
    // 961-963: Transcribe's W8A8 speech encoder (asr/transcribe_w8a8.cuh).
    int (*tr_w8a8_gemm)(const void*, const void*, void*, const void*, float, float, float,
                        uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*tr_ln_e4m3)(const void*, const void*, const void*, void*, uint32_t, uint32_t, float,
                      float, void*);
    int (*tr_quant_e4m3_h)(const void*, void*, uint64_t, float, void*);
    // 964: slot 722's GEMM with the activation's class (bf16 parts) as an
    // argument (diarization.cuh).
    int (*diar_gemm_p)(const void*, const void*, const void*, const void*, void*, void*,
                       const void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                       void*);
    // 965-967: the diarization encoder in the BF16 class (diar_bf16.cuh,
    // diarization.cuh).
    int (*diar_b16_gemm)(const void*, const void*, const void*, void*, void*, const void*,
                         uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*diar_norm_b16)(const void*, const void*, const void*, void*, uint32_t, uint32_t, void*);
    int (*diar_attention_b16)(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                              uint32_t, const void*, uint32_t, uint32_t, void*);
    // 968-969: Ripple-65B's elementwise glue (ripple.cuh)
    int (*ripple_swiglu_clamp)(void*, const void*, uint32_t, float, void*);
    int (*ripple_valres_mix)(void*, const void*, const void*, uint32_t, float, void*);
    // 970: the W4A16 prefill tile's gate|up with Ripple's clamp (gemm/nvf4_pf.cuh)
    int (*nvf4_pf_gu_clamp)(const void*, const void*, float, const void*, const void*, float,
                            const void*, uint32_t, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                            uint32_t, float, void*);
    // 971: nvf4 activation quantize against a static per-tensor scale (quant/nvf4.cuh)
    int (*quantize_nvf4_gs)(const void*, void*, void*, uint32_t, float, void*);
    // 972: the f4t tile at verify width - slot 597's contract over a 64-column
    // batch tile, batch <= 64 (quant/nvf4_f4tn.cuh)
    int (*nvf4_gemm_f4tn64)(const void*, const void*, const void*, const void*, const void*,
                            void*, float, uint32_t, uint32_t, uint32_t, void*);
    // 973: the bf16 dense GEMM's TMA arm at verify widths, (w, x f32, y f32,
    // in_dim, out_dim, batch, stream); -2 = declined (gemm/bf16_dense.cuh)
    int (*bf16_gemm_vb)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // 974: the DFlash2 selector's whole K x K edge lattice (dflash.cuh)
    int (*dflash_lattice)(const void*, const void*, const void*, const void*, void*, void*,
                          float, float, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 975: a draft tree's verify attention - one run on the pf7rp wide rung
    // with the ancestor mask (attn/prefill_tree.cuh)
    int (*attn_prefill_tree)(const void*, const void*, const void*, const void*, void*,
                             const void*, const void*, const void*, const void*, uint32_t,
                             const void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                             uint32_t, float, uint32_t, void*);
    // 976: the accepted paths' K/V rows to their true positions, all layers
    // in one launch (attn/prefill_tree.cuh)
    int (*kv_tree_move)(const void*, const void*, const void*, uint32_t, const void*, uint32_t,
                        const void*, uint32_t, const void*, uint32_t, uint32_t, uint32_t, void*);
    // 977-982: Inkling 2 Mini glue (inkling2.cuh)
    int (*inkling2_attn_res)(const void* const*, uint32_t, const void*, const void*, uint32_t,
                             void*, uint32_t, uint32_t, uint32_t, float, void*);
    int (*inkling2_msg_cat)(const void*, const void*, void*, uint32_t, uint32_t, float, void*);
    int (*inkling2_msg_mix)(const void*, const void*, const void*, const void*, const void*, void*,
                            uint32_t, uint32_t, uint32_t, void*);
    int (*inkling2_head_prep)(void*, uint32_t, uint32_t, uint32_t, uint32_t, const void*, float,
                              uint32_t, float, const void*, float, float, void*);
    int (*inkling2_sconv)(const void*, uint32_t, void*, uint32_t, uint32_t, const void*,
                          const void*, uint32_t, uint32_t, void*, const void*, const void*,
                          uint32_t, uint32_t, void*);
    int (*inkling2_swiglu_cap)(const void*, const void*, void*, uint32_t, float, float, void*);
    // 983-985: Inkling 2 Mini experts at decode widths (moe/inkling2_experts.cuh)
    int (*inkling2_quant)(const void*, uint32_t, const void*, uint32_t, uint32_t, void*, void*,
                          void*, uint32_t, uint32_t, void*);
    int (*inkling2_moe_gu)(const void*, const void*, const void*, const void*, const void*,
                           const void*, const void*, uint32_t, void*, uint32_t, uint32_t,
                           uint32_t, uint32_t, float, float, void*);
    int (*inkling2_moe_dn)(const void*, const void*, const void*, const void*, const void*,
                           const void*, const void*, uint32_t, void*, uint32_t, uint32_t,
                           uint32_t, uint32_t, void*);
    // 986: Inkling 2 Mini relative-bias attention (attn/inkling2_attn.cuh)
    int (*inkling2_attn)(const void*, uint32_t, const void*, uint32_t, const void*, uint32_t,
                         const void*, const void*, const void*, void*, uint32_t, uint32_t,
                         uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, void*);
    // 987-988: Inkling 2 Mini experts at prompt widths, over moe_align's blocks
    int (*inkling2_moe_gu_grp)(const void*, const void*, const void*, const void*, const void*,
                               const void*, const void*, const void*, const void*, uint32_t,
                               uint32_t, void*, uint32_t, uint32_t, uint32_t, float, float, void*);
    int (*inkling2_moe_dn_grp)(const void*, const void*, const void*, const void*, const void*,
                               const void*, const void*, const void*, const void*, uint32_t,
                               uint32_t, void*, uint32_t, uint32_t, uint32_t, void*);
    // 989-990: Inkling 2 Mini's serving K / V store and split attention (attn/inkling2_attn.cuh)
    int (*inkling2_kv_store)(const void*, uint32_t, const void*, const void*, void*, const void*,
                             uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*inkling2_attn_kv)(const void*, uint32_t, const void*, uint32_t, const void*, uint32_t,
                            void*, void*, const void*, uint32_t, uint32_t, uint32_t, const void*,
                            const void*, const void*, void*, void*, void*, uint32_t, uint32_t,
                            uint32_t, uint32_t, uint32_t, uint32_t, float, void*);
    // 991-992: Inkling 2 Mini's experts at prompt widths on the block-scale tensor cores
    // (moe/inkling2_experts_tc.cuh)
    int (*inkling2_moe_gu_tc)(const void*, const void*, const void*, const void*, const void*,
                              const void*, const void*, const void*, const void*, uint32_t,
                              uint32_t, void*, uint32_t, uint32_t, uint32_t, float, float, void*);
    int (*inkling2_moe_dn_tc)(const void*, const void*, const void*, const void*, const void*,
                              const void*, const void*, const void*, const void*, uint32_t,
                              uint32_t, void*, uint32_t, uint32_t, uint32_t, void*);
    // 993: Inkling 2 Mini's prompt-row attention on the tensor cores (attn/inkling2_attn.cuh)
    int (*inkling2_attn_tile)(const void*, uint32_t, const void*, uint32_t, const void*, uint32_t,
                              void*, void*, const void*, uint32_t, uint32_t, uint32_t, const void*,
                              uint32_t, const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                              float, void*);
    // 994-999: Inkling 2 Mini's DSpark draft (inkling2_draft.cuh)
    int (*inkling2_mix_norm)(const void*, uint32_t, uint32_t, const void*, const void*, void*,
                             uint32_t, uint32_t, float, void*);
    int (*inkling2_qk_rope)(void*, uint32_t, uint32_t, uint32_t, uint32_t, const void*,
                            const void*, const void*, float, void*);
    int (*inkling2_draft_attn)(const void*, uint32_t, const void*, uint32_t, void*, void*,
                               const void*, uint32_t, uint32_t, uint32_t, void*, uint32_t, void*,
                               void*, uint32_t, uint32_t, uint32_t, uint32_t, float, void*);
    int (*inkling2_markov_gate)(const void*, const void*, void*, uint32_t, void*, uint32_t,
                                uint32_t, void*);
    int (*inkling2_markov_argmax)(const void*, const void*, const void*, void*, void*, uint32_t,
                                  uint32_t, uint32_t, float, void*);
    int (*inkling2_copy2d)(const void*, uint64_t, uint32_t, void*, uint64_t, uint32_t, uint32_t,
                           uint32_t, uint32_t, void*);
    // 1000-1001: the short convs' rollback across speculative rounds (inkling2_draft.cuh)
    int (*inkling2_conv_stash)(const void*, uint32_t, uint32_t, const void*, const void*,
                               const void*, uint32_t, void*, void*);
    int (*inkling2_conv_restore)(const void*, void*, uint32_t, const void*, uint32_t, void*);
    // 1002-1003: Inkling 2 Mini's NVFP4 experts at prompt widths on 64-pair
    // blocks (moe/inkling2_experts_tc.cuh)
    int (*inkling2_moe_gu_ms)(const void*, const void*, const void*, const void*, const void*,
                              const void*, const void*, const void*, const void*, uint32_t,
                              uint32_t, void*, uint32_t, uint32_t, float, float, void*);
    int (*inkling2_moe_dn_ms)(const void*, const void*, const void*, const void*, const void*,
                              const void*, const void*, const void*, const void*, uint32_t,
                              uint32_t, void*, uint32_t, uint32_t, void*);
    // 1004: the branch tails' fold + conv + residual in one pass (inkling2.cuh)
    int (*inkling2_sconv_sum)(const void*, uint32_t, const void*, void*, uint32_t, const void*,
                              void*, const void*, const void*, uint32_t, uint32_t, void*);
    // 1005: slot 993 with the output gate folded in (attn/inkling2_attn.cuh)
    int (*inkling2_attn_tile_g)(const void*, uint32_t, const void*, uint32_t, const void*,
                                uint32_t, void*, void*, const void*, uint32_t, uint32_t, uint32_t,
                                const void*, uint32_t, const void*, void*, uint32_t, uint32_t,
                                uint32_t, uint32_t, float, const void*, uint32_t, uint32_t,
                                void*);
    // 1006: slot 1002 with bf16 act x the router weight (moe/inkling2_experts_tc.cuh)
    int (*inkling2_moe_gu_ms16)(const void*, const void*, const void*, const void*, const void*,
                                const void*, const void*, const void*, const void*, uint32_t,
                                uint32_t, void*, const void*, uint32_t, uint32_t, float, float,
                                void*);
    // 1007: rmsnorm_batch's rows rounded to bf16 on the way out (norm/add_norm16.cuh)
    int (*rmsnorm_batch_bf16)(const void*, const void*, void*, uint32_t, float, uint32_t, void*);
    // 1008: a loop controller's cat + down projection in one pass (inkling2.cuh)
    int (*inkling2_msg_down)(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                             uint32_t, float, void*);
    // 1009: slot 993 split over keys, folded by slot 990's combine (attn/inkling2_attn.cuh)
    int (*inkling2_attn_tile_split)(const void*, uint32_t, const void*, uint32_t, const void*,
                                    uint32_t, void*, void*, const void*, uint32_t, uint32_t,
                                    uint32_t, const void*, uint32_t, const void*, void*, void*,
                                    void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                    float, uint32_t, void*);
    // 1010: slot 996 on the tensor cores (inkling2_draft.cuh)
    int (*inkling2_draft_attn_tc)(const void*, uint32_t, const void*, uint32_t, void*, void*,
                                  const void*, uint32_t, uint32_t, uint32_t, void*, uint32_t,
                                  void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, float,
                                  void*);
    // 1011: the picture processor - pad, normalize, native patches (inkling2_vision.cuh)
    int (*inkling2_vis_patches)(const void*, uint32_t, uint32_t, uint32_t, uint32_t, void*, void*);
    // 1012: patch rows + the resampled position field, the class row, ln_pre, in place (inkling2_vision.cuh)
    int (*inkling2_vis_embed)(void*, const void*, const void*, const void*, const void*, uint32_t,
                              uint32_t, uint32_t, float, void*);
    // 1013: q | k | v split, biases, axial interleaved rope, q scale (inkling2_vision.cuh)
    int (*inkling2_vis_qkv_rope)(const void*, const void*, const void*, const void*, void*, void*,
                                 void*, uint32_t, uint32_t, uint32_t, float, float, void*);
    // 1014: a short conv's carried state at a cut inside a run (inkling2.cuh)
    int (*inkling2_conv_capture)(const void*, uint32_t, uint32_t, uint32_t, const void*,
                                 const void*, uint32_t, void*, uint32_t, void*);
    // 1015: NVFP4 rounding in place, groups of 16 (attn/kolibri11.cuh)
    int (*kolibri11_round_nvfp4)(void*, uint32_t, void*);
    // 1016-1020: Kolibri 1.1's selection - routing queries, block summaries, the indexer's
    // scores, the top-k select, the sparse attention (attn/kolibri11.cuh)
    int (*kolibri11_q_route)(const void*, void*, uint32_t, uint32_t, void*);
    int (*kolibri11_block_summary)(const void*, void*, const void*, const void*, const void*,
                                   uint32_t, uint32_t, uint32_t, void*);
    int (*kolibri11_index_scores)(const void*, const void*, uint32_t, const void*, const void*,
                                  const void*, uint32_t, uint32_t, const void*, uint32_t, float,
                                  void*, uint32_t, uint32_t, uint32_t, void*);
    int (*kolibri11_topk)(const void*, uint32_t, uint32_t, const void*, const void*, uint32_t,
                          uint32_t, void*, uint32_t, uint32_t, void*);
    int (*kolibri11_sparse_attn)(const void*, const void*, const void*, const void*, const void*,
                                 const void*, uint32_t, uint32_t, const void*, uint32_t, uint32_t,
                                 uint32_t, float, void*, void*, void*, uint32_t, uint32_t, void*);
    // 1021-1023: the prompt passes' fast arms - one slot's mode 0 scores 8 rows a key tile,
    // the 4-row key union and its attention (attn/kolibri11.cuh)
    int (*kolibri11_index_scores_rows)(const void*, const void*, const void*, const void*,
                                       const void*, uint32_t, uint32_t, float, void*, uint32_t,
                                       uint32_t, uint32_t, void*);
    int (*kolibri11_union)(const void*, const void*, const void*, uint32_t, const void*,
                           uint32_t, uint32_t, void*, void*, void*, void*);
    int (*kolibri11_union_attn)(const void*, const void*, const void*, uint32_t, const void*,
                                const void*, const void*, uint32_t, uint32_t, float, uint32_t,
                                void*, void*);
    // faces lane (slots 1024-1032); the conv argument structs live in face/conv.cuh
    int (*face_resize)(const void*, uint32_t, uint32_t, uint32_t, uint32_t, void*, uint32_t,
                       uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*face_warp)(const void*, uint32_t, uint32_t, uint32_t, uint32_t, const void*,
                     const void*, uint32_t, void*, uint32_t, uint32_t, uint32_t, void*);
    int (*face_similarity)(const void*, uint32_t, const void*, void*, uint32_t, void*);
    int (*face_conv)(const struct PdFaceConv*, void*);
    int (*face_dwconv)(const struct PdFaceConv*, void*);
    int (*face_stem)(const struct PdFaceConv*, const struct PdFaceStem*, void*);
    int (*face_retina_decode)(const void*, uint32_t, uint32_t, uint32_t, const void*, float,
                              void*, uint32_t, void*, uint32_t, void*);
    int (*face_nms)(const void*, uint32_t, const void*, void*, uint32_t, uint32_t, uint32_t,
                    float, void*, void*, void*, uint32_t, void*);
    int (*face_l2norm)(void*, uint32_t, uint32_t, void*);
    int (*face_quality)(const void*, uint32_t, uint32_t, uint32_t, uint32_t, const void*, uint32_t,
                        void*, uint32_t, void*);
    int (*video_nv12_rgb)(const void*, const void*, uint32_t, uint32_t, uint32_t,
                          const struct PdVideoColor*, void*, uint32_t, uint32_t, void*);
    int (*face_se_gate)(const void*, const void*, const void*, void*, uint32_t, uint32_t, uint32_t,
                        uint32_t, void*);
    int (*face_maxpool)(const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                        uint32_t, uint32_t, void*);
    int (*face_resize_at)(const void*, uint32_t, uint32_t, uint32_t, uint32_t, void*, uint32_t,
                          uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*face_conv_groups)(const struct PdFaceConv*, uint32_t, void*);
    int (*face_scale)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*face_pipnet)(const void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const void*,
                       uint32_t, float, void*, void*);
    int (*face_upsample)(const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                         const void*, const void*, uint32_t, uint32_t, void*);
    int (*face_seg_argmax)(const void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                           uint32_t, void*, void*);
    int (*face_conv_xs)(const struct PdFaceConv*, uint32_t, uint32_t, void*);
    int (*face_dwconv_xs)(const struct PdFaceConv*, uint32_t, void*);
    int (*face_layout)(const struct PdFaceLayout*, void*);
    int (*ctc_subset)(const float*, uint32_t, uint32_t, uint32_t, const uint32_t*, uint32_t, float*, void*);
    int (*vision_attn_x_f32)(const void*, const void*, const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                             uint32_t, float, void*);
    int (*kv_append_nvf4_paged)(const void*, void*, const void*, const void*, const void*, uint32_t, uint32_t,
                                uint32_t, uint32_t, void*);
    int (*q4x_qsa_attn_nvf4_paged)(const void*, const void*, const void*, const void*, const void*, const void*,
                                   uint32_t, const void*, const void*, void*, void*, uint32_t, uint32_t, uint32_t,
                                   uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t, void*);
    int (*q8_0_moe_gate_up_xm)(const void*, const void*, const void*, const void*, const void*, const void*,
                               const void*, const void*, const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                               uint32_t, uint32_t, void*);
    int (*q8_0_moe_down_xm)(const void*, const void*, const void*, const void*, const void*, const void*, const void*,
                            const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*conv_runs_silu)(void*, const void*, const void*, void*, const void*, const void*, const void*, uint32_t,
                          uint32_t, uint32_t, void*);
    int (*q8_0_moe_gate_up_pm)(const void*, const void*, const void*, const void*, const void*, const void*,
                               const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*q8_0_moe_down_pm)(const void*, const void*, const void*, const void*, const void*, const void*, const void*,
                            void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*q4x_qsa_attn_pair_paged)(const void*, const void*, const void*, const void*, const void*, const void*,
                                   uint32_t, const void*, const void*, void*, uint32_t, uint32_t, uint32_t,
                                   uint32_t, uint32_t, uint32_t, float, uint32_t, void*);
    int (*f8g_quant)(const void*, void*, uint32_t, uint32_t, void*);
    int (*f8g_moe_gate_up)(const void*, const void*, const void*, const void*, const void*, const void*,
                           const void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*f8g_moe_down)(const void*, const void*, const void*, const void*, const void*, const void*,
                        const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*bf16_gemv_mrow_exact_f32)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    int (*q4x_gdn_inpass)(const void*, const void*, const void*, const void*, const void*, void*, void*,
                          void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                          uint32_t, void*);
    int (*gated_delta_recurrent_seg_gp)(const void*, const void*, const void*, const void*, void*, void*,
                                        uint32_t, uint32_t, uint32_t, void*);
    // 1062-1072: the hc state passes over an f16 state (a prompt walk's), each
    // its f32 slot's arguments; 1065 the embedding broadcast, 1066 h += x,
    // 1072 the state widened into f32
    int (*q4x_group_norm_1p_h16)(const void*, const void*, void*, void*, uint32_t, uint32_t, uint32_t,
                                 float, void*);
    int (*q4x_hc_inject_rn_h16)(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                                uint32_t, uint32_t, void*);
    int (*q4x_hc_combine_h16)(void*, const void*, const void*, uint32_t, uint32_t, uint32_t, void*);
    int (*q4x_hc_bcast_h16)(const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    int (*q4x_hc_add_h16)(void*, const void*, uint64_t, void*);
    int (*q4x_combine_norm_h16)(void*, const void*, const void*, const void*, void*, uint32_t, uint32_t,
                                uint32_t, float, void*, void*);
    int (*q4x_combine_norm_q8mmq_h16)(void*, const void*, const void*, const void*, void*, void*, void*,
                                      uint32_t, uint32_t, uint32_t, float, uint32_t, void*);
    int (*q4x_combine_norm_q8mmq_ns_h16)(void*, const void*, const void*, const void*, void*, void*,
                                         uint32_t, uint32_t, uint32_t, float, uint32_t, void*);
    int (*q4x_combine_norm_q8mmq_nsi_h16)(void*, const void*, const void*, const void*, void*, void*,
                                          const void*, void*, void*, uint32_t, uint32_t, uint32_t, float,
                                          uint32_t, void*);
    int (*q8_0_gemm_mmq_pipe_hcmix_rn_h16)(const void*, const void*, const void*, const void*,
                                           const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    int (*q4x_hc_widen_h16)(const void*, void*, uint64_t, void*);
    // 1073 q8_0_moe_down_pm with f16 partials; 1074 the MoE tail over them
    // (slot combine + the shared expert's gated add, one pass)
    int (*q8_0_moe_down_pm_h16)(const void*, const void*, const void*, const void*, const void*, const void*, const void*,
                            void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    int (*moe_slot_combine_gated_h16)(const void*, const void*, const void*, uint32_t, void*, uint32_t,
                                      uint32_t, uint32_t, void*);
    // 1075 the GDN gated norm into the out projection's mmq rows; 1076 the
    // attention output's sigmoid gate into the o projection's
    int (*q4x_gdn_gated_norm_q8mmq)(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                                    uint32_t, float, void*);
    int (*q4x_mul_sigmoid_q8mmq)(const void*, const void*, void*, uint32_t, uint32_t, void*);
    // 1077 slot 1060 over a runs walk; 1078 slot 1061 over a runs walk with
    // in-walk checkpoint stores
    int (*q4x_gdn_inpass_runs)(const void*, const void*, const void*, const void*, const void*,
                               const void*, uint32_t, const void*, const void*, void*, void*, void*,
                               void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                               uint32_t, void*);
    int (*gated_delta_recurrent_seg_gp_runs)(const void*, const void*, const void*, const void*,
                                             void*, void*, const void*, const void*, const void*,
                                             uint32_t, uint32_t, uint32_t, const void*,
                                             const void*, void*, uint64_t, uint64_t, void*);
    // 1079 the wide dp4a GEMM's per-row arithmetic for 1..8 rows
    int (*q8_0_gemv_dp4a_rows)(const void*, const void*, const void*, const void*, void*, uint32_t,
                               uint32_t, uint32_t, void*);
    // 1080 slot 599's walk with the state held in registers (never stored)
    int (*gated_delta_recurrent_runs_slots_hold)(const void*, const void*, const void*,
                                                 const void*, const void*, void*, void*,
                                                 const void*, const void*, const void*,
                                                 const void*, const void*, float, uint32_t,
                                                 uint32_t, uint32_t, void*);
    // 1081 the int8 decode class's split-K form for narrow planes, an optional
    // second plane of the same K in the same launch
    int (*q8_0_gemv_dp4a_sk)(const void*, const void*, const void*, const void*, const void*,
                             const void*, void*, void*, void*, void*, uint32_t, uint32_t,
                             uint32_t, uint32_t, uint32_t, void*);
    // 1082 the Q8_0 pipe GEMM over a joint [a | b] per-pair projection, landing split
    int (*q8_0_gemm_mmq_pipe_2seg)(const void*, const void*, const void*, void*, void*, uint32_t,
                                   uint32_t, uint32_t, uint32_t, void*);
    // 1083 slot 1071 that also lands the output's mmq rows (the block input quantized)
    int (*q8_0_gemm_mmq_pipe_hcmix_rn_h16_biq)(const void*, const void*, const void*, const void*,
                                               const void*, void*, void*, uint32_t, uint32_t,
                                               uint32_t, void*);
    // 1084 slot 631 with the SwiGLU output quantized against calibrated per-expert globals
    int (*nvf4_moe_gu_swiglu_bs_gs)(const void*, const void*, const void*, const void*,
                                    const void*, const void*, const void*, const void*,
                                    const void*, const void*, void*, void*, uint32_t, uint32_t,
                                    uint32_t, const void*, void*);
    // 1085 relu^2 up of the prefill tile over sorted 64-token blocks (tiled or row-major planes)
    int (*nvf4_pf_moe_r2)(const void*, const void*, const void*, const void*, const void*,
                          const void*, const void*, uint32_t, void*, uint32_t, uint32_t,
                          uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 1086 slot 923 with a partial stride, first slot, act column and optional weights
    int (*nvf4_pf_moe_dn_np)(const void*, const void*, const void*, const void*, const void*,
                             const void*, const void*, const void*, uint32_t, uint32_t, void*,
                             uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                             uint32_t, void*);
    // 1087 slot 1080's held walk with the previous round's commit folded in (carry rows first)
    int (*gated_delta_recurrent_runs_slots_hold_carry)(
        const void*, const void*, const void*, const void*, const void*, const void*,
        const void*, const void*, const void*, const void*, void*, void*, const void*,
        const void*, const void*, const void*, const void*, const void*, const void*, float,
        uint32_t, uint32_t, uint32_t, void*);
    // 1088 slot 694 on the streaming scorer, also writing each row's group maxima (16 blocks)
    int (*q4x_qsa_logits_gmax_paged)(const void*, const void*, const void*, const void*,
                                     const void*, uint32_t, void*, void*, uint32_t, uint32_t,
                                     uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 1089 slot 665 reading the scores once, bounded by slot 1088's group maxima
    int (*q4x_qsa_topk_gmax)(const void*, const void*, const void*, void*, void*, uint32_t,
                             uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 1090 matvec_f32_batch's arguments in one f32 association at every row count
    // (256-wide K windows, ascending chains, ascending window sum); -1 off its shapes
    int (*matvec_f32_kwin)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t,
                           void*);
    // 1091 bf16_gemm_mma in one association at every row count: unsplit tiles only,
    // one row admitted (w, bias, x, y, in_dim, out_dim, batch, stream); -2 declines
    int (*bf16_gemm_mma_inv)(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                             uint32_t, void*);
    // 1092-1093 q8_0_moe_up_relu2 / _sorted's arguments landing the raw dot
    // (a split gate|up whose activation runs on both planes)
    int (*q8_0_moe_up_raw)(const void*, const void*, const void*, const void*,
                           const void*, void*, uint32_t, uint32_t, uint32_t,
                           uint32_t, void*);
    int (*q8_0_moe_up_raw_sorted)(const void*, const void*, const void*,
                                  const void*, const void*, const void*, void*,
                                  uint32_t, uint32_t, uint32_t, void*);
    // 1094 a decode pass's attention prep in one launch (980 + 981 + 989)
    int (*inkling2_attn_prep)(void*, uint32_t, uint32_t, uint32_t, const void*, const void*,
                              float, float, uint32_t, float, float, const void*, const void*,
                              uint32_t, const void*, const void*, void*, void*, void*, void*,
                              uint32_t, const void*, const void*, const void*, const void*,
                              const void*, uint32_t, uint32_t, uint32_t, uint32_t, float, float,
                              uint32_t, void*);
    // 1095 weight ranges into L2 (host arrays of up to 8 pointers / sizes)
    int (*l2_prefetch)(const void* const*, const uint64_t*, uint32_t, void*);
    // 1096 an NVFP4 table's rows gathered + decoded (codes, scales, global,
    // ids, out, embd, n, mul, stream)
    int (*nvf4_embed_gather)(const void*, const void*, float, const void*, void*, uint32_t,
                             uint32_t, float, void*);
    // 1097 muse-glimmer tower q/k/v -> halves: bias + 2D NORM rope (q, k),
    // q pre-scaled (q, k, v, bq, bk, bv, pos_x, pos_y, q16, k16, v16,
    // n_tokens, n_heads, head_dim, theta_scale, q_mul, stream)
    int (*rope2d_qkv_h)(const void*, const void*, const void*, const void*, const void*,
                        const void*, const void*, const void*, void*, void*, void*, uint32_t,
                        uint32_t, uint32_t, float, float, void*);
    // 1098 slot 1034 with chroma replicated over its 2 x 2 block (the
    // reference frames a video model was fed: PyAV / FFmpeg unscaled)
    int (*video_nv12_rgb_ref)(const void*, const void*, uint32_t, uint32_t, uint32_t,
                              const struct PdVideoColor*, void*, uint32_t, uint32_t, void*);
    // 1099 muse-glimmer tower q|k|v GEMM landed as three half planes with the
    // biases, the 2D NORM rope and q's scale (w, x, q, k, v, bias, pos_x,
    // pos_y, in_dim, d, hd, batch, theta_scale, q_scale, stream)
    int (*f16_gemm_qkv_rope2d)(const void*, const void*, void*, void*, void*, const void*,
                               const void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t,
                               float, float, void*);
    // 1100 a ModelOpt NVFP4 plane decoded to bf16 for a prefill-width GEMM
    // (data, scale, scale2, y, in_dim, out_dim, stream)
    int (*nvf4_dequant_bf16)(const void*, const void*, float, void*, uint32_t, uint32_t, void*);
    // 1101 slot 756 with the sums scaled once before landing (no bias)
    // (w, x16, y, scale, in_dim, out_dim, batch, stream)
    int (*bf16_gemm_pf_sc)(const void*, const void*, void*, float, uint32_t, uint32_t, uint32_t,
                           void*);
    // 1102 swiglu + the static-scale nvf4 quantize (971) as one pass
    // (gate, up, q, scale, n, gs, stream)
    int (*swiglu_quantize_nvf4_gs)(const void*, const void*, void*, void*, uint32_t, float, void*);
    // 1103 the 2D rope's sin / cos table [n_pos][hd / 4] float2 (tab, n_pos,
    // hd, theta_scale, stream)
    int (*rope2d_table)(void*, uint32_t, uint32_t, float, void*);
    // 1104 slot 1099 reading the rotation from 1103's table (w, x, q, k, v,
    // bias, pos_x, pos_y, tab, n_pos, in_dim, d, hd, batch, q_scale, stream)
    int (*f16_gemm_qkv_rope2d_t)(const void*, const void*, void*, void*, void*, const void*,
                                 const void*, const void*, const void*, uint32_t, uint32_t,
                                 uint32_t, uint32_t, uint32_t, float, void*);
    // 1105 f4t2's SWQ tile over separate gate / up planes, the down's static
    // input scale (gdata, gscale, udata, uscale, xq, xs, q, qs, scale2, gs,
    // in_dim, ff, batch, stream)
    int (*nvf4_gemm_f4t_swq2_gs)(const void*, const void*, const void*, const void*,
                                 const void*, const void*, void*, void*, float, float, uint32_t,
                                 uint32_t, uint32_t, void*);
    // 1106 slot 1100 over a fragment-ordered plane, landed row-major
    // (data, scale, scale2, y, in_dim, out_dim, stream)
    int (*nvf4_dequant_bf16_tf)(const void*, const void*, float, void*, uint32_t, uint32_t, void*);
    // slot 1107: the fragment-plane W4A16 tile over bf16 activations
    // (pd_nvf4_gemm_tc_tf16) - nvf4_gemm_tc_tf's signature, x is bf16
    int (*nvf4_gemm_tc_tf16)(const void*, const void*, const void*,
                             const void*, void*, float, uint32_t, uint32_t,
                             uint32_t, void*);
    // 1108 slot 777 over two eps, every output optional, the next norm's
    // NVFP4 codes against a static scale too (x, proj, wpost, wpre, xn, x16,
    // q4, qs4, n, eps_post, eps_pre, s, gs, rows, stream)
    int (*rmsnorm_add_scale_norm2)(void*, const void*, const void*, const void*, void*, void*,
                                   void*, void*, uint32_t, float, float, float, float, uint32_t,
                                   void*);
    // 1109 mul_sigmoid's product landed as bf16 rows, the f32 product
    // written back only when wx (x, gate, x16, n, wx, stream)
    int (*mul_sigmoid_bf16)(void*, const void*, void*, uint32_t, uint32_t, void*);
    // 1110 the logit epilogue in one pass: x = cap * tanh(x * s / cap), cap 0
    // = scale only (x, n, s, cap, stream)
    int (*scale_softcap)(void*, uint32_t, float, float, void*);
    // 1111 mark a W4A4 NVFP4 plane uploaded BLOCKED for the f4 TMA tiles
    // (data, scale, out_dim, in_dim) - -2 off out % 128 / in % 256
    int (*nvf4_blocked_mark)(const void*, const void*, uint32_t, uint32_t);
    // 1112 tcw over 2..4 fragment planes reading the same bf16 activations
    // in one launch (x16, data[], scale[], y[], s2[], M[], np, K, N, stream)
    int (*nvf4_tcw_group)(const void*, const void* const*, const void* const*, void* const*,
                          const float*, const uint32_t*, uint32_t, uint32_t, uint32_t, void*);
    // 1113 the spec verify chunk's attention partial, four rows of a slot a
    // CTA (the per-row partial's args + k1 before scale) - -2 off its shapes
    int (*attn_verify_rows_paged)(const void*, const void*, const void*, void*, void*,
                                  const void*, const void*, const void*, uint32_t, uint32_t,
                                  uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                  uint32_t, float, uint32_t, void*);
    // 1114 the sandwich norms over a bf16 residual: (x, proj, proj16, wpost,
    // wpre, xn, x16, q4, qs4, n, eps_post, eps_pre, s, gs, rows, stream)
    int (*rmsnorm_bres)(void*, const void*, uint32_t, const void*, const void*, void*, void*,
                        void*, void*, uint32_t, float, float, float, float, uint32_t, void*);
    // 1115 tcw landed as bf16 (data, scale, x16, y16, scale2, K, M, N, stream)
    int (*nvf4_gemm_tc16_o16)(const void*, const void*, const void*, void*, float, uint32_t,
                              uint32_t, uint32_t, void*);
    // 1116 the W4A4 f4 landing as bf16 (data, scale, xq, xs, y16, scale2, in,
    // out, batch, stream) - f4w's rows only
    int (*nvf4_gemm_f4_o16)(const void*, const void*, const void*, const void*, void*, float,
                            uint32_t, uint32_t, uint32_t, void*);
    // 1117 the logit epilogue fused into sample_rows (logits, params, out,
    // rows, n, scale, cap, stream)
    int (*sample_rows_ep)(void*, const void*, void*, uint32_t, uint32_t, float, float, void*);
    // 1118 the paged prefill attention with the output gate in the store
    // (slot 925's args with x16 for out, then gate before stream)
    int (*attn_prefill_paged_gate16)(const void*, const void*, const void*, const void*, void*,
                                     const void*, const void*, const void*, const void*,
                                     uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                     uint32_t, float, uint32_t, const void*, void*);
    // 1119 slot 1117 with the top-k rows in it (logits, params, trunc, out,
    // rows, n, scale, cap, stream)
    int (*sample_rows_ept)(void*, const void*, const void*, void*, uint32_t, uint32_t, float,
                           float, void*);
    // 1120 slot 1112 with a per-plane bf16 mask (x16, data[], scale[], y[],
    // s2[], M[], np, K, N, o16m, stream)
    int (*nvf4_tcw_group_o16)(const void*, const void* const*, const void* const*, void* const*,
                              const float*, const uint32_t*, uint32_t, uint32_t, uint32_t,
                              uint32_t, void*);
    // 1121 slot 1118 over q as f16 already scaled (slot 1118's args)
    int (*attn_prefill_paged_gate16q)(const void*, const void*, const void*, const void*, void*,
                                      const void*, const void*, const void*, const void*,
                                      uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                      uint32_t, float, uint32_t, const void*, void*);
    // 1122 slot 929 over bf16 q / k / v with rope factors (q, k, v, qw, kw,
    // q16, kn, vn, positions, factors, n_head, n_kv, head_dim, eps, theta,
    // freq, corr_low, corr_high, ext, mscale, rows, qscale, stream)
    int (*qkv_norm_rope_batch_q16i)(const void*, const void*, const void*, const void*,
                                    const void*, void*, void*, void*, const void*, const void*,
                                    uint32_t, uint32_t, uint32_t, float, float, float, float,
                                    float, float, float, uint32_t, float, void*);
    // 1123 Mistral 5: embedding rows into the 3 bf16 streams `(table, ids, streams, rows, width, stream)`.
    int (*m5_embed)(const void*, const void*, void*, uint32_t, uint32_t, void*);
    // 1124 Mistral 5: one or two wide-residual reads + RMSNorm into f32 rows of bf16 values `(streams, la, wa, oa, lb, wb, ob, rows, width, eps, values, stream)` - `values`: la / lb are f32 gate values (a GGUF export's), else bf16 read logits; `-2` past width 4096.
    int (*m5_wide_read)(const void*, const void*, const void*, void*, const void*, const void*, void*, uint32_t, uint32_t, float, uint32_t, void*);
    // 1125 Mistral 5: wide-residual write of one or two f32 updates (bf16-rounded on read) `(streams, ua, ub, write_logit, retention_logit, rows, width, max_forget, values, stream)` - `values`: the two are f32 write gates and retention diagonal (a GGUF export's), else bf16 logits.
    int (*m5_wide_write)(void*, const void*, const void*, const void*, const void*, uint32_t, uint32_t, float, uint32_t, void*);
    // 1126 Mistral 5: the tanh-clamped squared ReLU over f32 planes `(x, y, n, clamp, round_clamp, stream)`.
    int (*m5_act)(const void*, void*, uint64_t, float, int, void*);
    // 1127 Mistral 5: sigmoid + score-space bias top-k router `(logits, bias, ids, wts, rows, n_exp, k, scale, stream)`; `-2` past 1024 experts / k 16.
    int (*m5_route)(const void*, const void*, void*, void*, uint32_t, uint32_t, uint32_t, float, void*);
    // 1128 Mistral 5: load-time bf16 + power-of-two qscale -> MXFP8 codes + E8M0 bytes `(w, qs, data, scale, n_blocks, bad, stream)`.
    int (*m5_mxf8_fold)(const void*, const void*, void*, void*, uint64_t, void*, void*);
    // 1129 Mistral 5: LayerNorm (weight + bias, bf16) over f32 rows, bf16 values out `(x, w, b, y, rows, width, eps, stream)`.
    int (*m5_layernorm)(const void*, const void*, const void*, void*, uint32_t, uint32_t, float, void*);
    // 1130 Mistral 5: GDP causal conv + SiLU over runs with the carried inputs `(x, x_stride, w, state, run_of, run_first, run_len, run_slot, out, rows, runs, ch, stream)`.
    int (*m5_gdp_conv)(const void*, uint32_t, const void*, void*, const void*, const void*, const void*, const void*, void*, uint32_t, uint32_t, uint32_t, void*, const void*, void*, const void*, void*);
    // 1131 Mistral 5: GDP q/k L2 norms in place + beta / log-decay `(qkv, pr, pr_stride, boff, doff, a_log, dt_bias, beta, g, rows, ch, a_direct, stream)` - `a_direct`: a_log holds A = -exp(A_log) itself.
    int (*m5_gdp_prep)(void*, const void*, uint32_t, uint32_t, uint32_t, const void*, const void*, void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // 1132 Mistral 5: GDP gated RMSNorm per 64-group `(o, z, z_stride, zoff, w, y, rows, eps, stream)`.
    int (*m5_gdp_gnorm)(const void*, const void*, uint32_t, uint32_t, const void*, void*, uint32_t, float, void*);
    // 1133 Mistral 5: bf16-rounding RMSNorm over f32 rows (bf16 weight) `(x, w, y, rows, width, eps, stream)`.
    int (*m5_rmsnorm)(const void*, const void*, void*, uint32_t, uint32_t, float, void*);
    // 1134 Mistral 5: Gated DeltaProduct recurrence over runs `(qkv, ch, beta, g, state, slot_stride, run_first, run_len, run_slot, o, runs, stream)`.
    int (*m5_gdp_recur)(const void*, uint32_t, const void*, const void*, void*, uint64_t, const void*, const void*, const void*, void*, uint32_t, void*, const void*, void*, const void*, uint32_t, void*);
    // 1135 Mistral 5: K / V rows into the paged fp8 store (528-byte rows) `(x, x_stride, koff, voff, row_sp, bt, bt_stride, pool, rows, stream)`.
    int (*m5_kv_store)(const void*, uint32_t, uint32_t, uint32_t, const void*, const void*, uint32_t, void*, uint32_t, void*);
    // 1136 Mistral 5: indexer keys into the paged fp8 store `(k, row_sp, bt, bt_stride, codes, scales, rows, stream)`.
    int (*m5_idx_store)(const void*, const void*, const void*, uint32_t, void*, void*, uint32_t, void*);
    // 1137 Mistral 5: indexer queries -> fp8 per head + folded head weights `(q, w, w_stride, q8, wq, rows, wscale, stream)`.
    int (*m5_idx_query)(const void*, const void*, uint32_t, void*, void*, uint32_t, float, void*);
    // 1138 Mistral 5: indexer scores over a slot's keys `(q8, wq, row_sp, bt, bt_stride, codes, scales, out, lmax, groups, gout, n_groups, stream)`.
    int (*m5_idx_scores)(const void*, const void*, const void*, const void*, uint32_t, const void*, const void*, void*, uint32_t, const void*, const void*, uint32_t, void*);
    // 1139 Mistral 5: top-k positions a row (ascending) `(scores, lmax, row_sp, rows_list, idx, count, rows, k, stream)`; `-2` past k 2048.
    int (*m5_topk)(const void*, uint32_t, const void*, const void*, void*, void*, uint32_t, uint32_t, void*);
    // 1140 Mistral 5: sparse MQA attention, dense causal groups + per-row key lists `(q, q_stride, groups, n_groups, sparse_rows, n_sparse, row_sp, idx, idx_stride, count, bt, bt_stride, pool, out, scale, part, part_rows, stream)` - a pass of at most part_rows key-list rows splits each row's keys over 16 spans through `part` (part_rows x 16 x 4128 f32) and a merge.
    int (*m5_mqa)(const void*, uint32_t, const void*, uint32_t, const void*, uint32_t, const void*, const void*, uint32_t, const void*, const void*, uint32_t, const void*, void*, float, void*, uint32_t, void*);
    // 1141 Mistral 5: group routed pairs by expert `(ids, pairs, n_exp, off, list, active, n_active, stream)`.
    int (*m5_moe_sort)(const void*, uint32_t, uint32_t, void*, void*, void*, void*, void*);
    // 1142 Mistral 5: dynamic MXFP8 over f32 rows in place `(x, n_blocks, stream)`.
    int (*m5_mxf8_rows)(void*, uint64_t, void*);
    // 1143 Mistral 5: grouped expert w1 (MXFP4 x MXFP8) + clamped relu^2 `(x8, list, off, active, n_active, max_active, w1, s1, h, topk, clamp, stream)`.
    int (*m5_moe_up)(const void*, const void*, const void*, const void*, const void*, uint32_t, const void*, const void*, void*, uint32_t, float, void*);
    // 1144 Mistral 5: grouped expert w2 (MXFP4 x MXFP8) `(h8, list, off, active, n_active, max_active, w2, s2, y, stream)`.
    int (*m5_moe_down)(const void*, const void*, const void*, const void*, const void*, uint32_t, const void*, const void*, void*, void*);
    // 1145 Mistral 5: weighted routed sum `(y, w, out, rows, topk, width, stream)`.
    int (*m5_moe_combine)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // 1146 Mistral 5: repack MXFP4 codes from the interleaved to the split nibble order in place `(w, n_blocks, stream)`.
    int (*m5_fp4_split)(void*, uint64_t, void*);
    // 1147 Mistral 5: f32 rows to MXFP8 codes + E8M0 bytes `(x, q, s, n_blocks, stream)`.
    int (*m5_mxf8_quant)(const void*, void*, void*, uint64_t, void*);
    // 1148 Mistral 5: the 64-pair expert tiles from slot 1141 `(off, active, n_active, tiles, n_tiles, cap, stream)`.
    int (*m5_moe_tiles)(const void*, const void*, const void*, void*, void*, uint32_t, void*);
    // 1149 Mistral 5: the grouped expert GEMM on the block-scale tensor cores, mode 0 w1 + relu^2 + MXFP8 / mode 1 w2 `(mode, wq, ws, xq, xs, list, off, tiles, n_tiles, max_tiles, hq, hs, y, topk, clamp, stream)`.
    int (*m5_moe_tc)(int, const void*, const void*, const void*, const void*, const void*, const void*, const void*, const void*, uint32_t, void*, void*, void*, uint32_t, float, void*);
    // 1150 Mistral 5: the MTP head's input rows [rmsnorm(embed) | rmsnorm(h)] `(embed, ids, h, norm_e, norm_h, out, rows, eps, stream)`.
    int (*m5_mtp_in)(const void*, const void*, const void*, const void*, const void*, void*, uint32_t, float, void*);
    // 1151 Mistral 5: y = bf16((bf16(a) + bf16(b)) + bf16(c)), b / c nullable `(a, b, c, y, n, stream)`.
    int (*m5_add3)(const void*, const void*, const void*, void*, uint64_t, void*);
    // 1152 Mistral 5: a picture's f16 patch rows, mistral_common's processor (cv2 INTER_AREA, CLIP mean / std) `(src, sw, sh, dw, dh, mean[3], std[3], out, row0, stream)`.
    int (*m5_img_prep)(const void*, uint32_t, uint32_t, uint32_t, uint32_t, const float*, const float*, void*, uint32_t, void*);
    // 1153 Mistral 5: picture rows over the embedded streams `(streams, rows, feats, n, width, stream)`.
    int (*m5_img_rows)(void*, const void*, const void*, uint32_t, uint32_t, void*);
    // 1154 Mistral 5: greedy pick + runner-up + log-probs of a few long rows, split over the row `(logits, out, alt, stats, part, rows, n, stream)` - part: rows x 32 x 24 bytes.
    int (*m5_top2)(const void*, void*, void*, void*, void*, uint32_t, uint32_t, void*);
    // 1155 Mistral 5: a small pass's routing plan in one block - slots 1127 + 1141 + 1148 `(logits, bias, ids, wts, rows, n_exp, k, scale, off, list, active, n_active, tiles, n_tiles, cap, stream)`; -2 past 1024 pairs or 512 experts.
    int (*m5_moe_plan)(const void*, const void*, void*, void*, uint32_t, uint32_t, uint32_t, float, void*, void*, void*, void*, void*, void*, uint32_t, void*);
    // 1156 Cohere Transcribe 2: per-bin mel normalization over each chunk's valid frames `(mel, out, segs[n][3] = (row0, valid, frames), n, stream)`.
    int (*ca_mel_norm)(const void*, void*, const void*, uint32_t, void*);
    // 1157 Cohere Transcribe 2: subsampler conv 1 -> C, 3x3 s2 p1 + bias + SiLU into f16 [t][64][C] `(mel, w, b, out, segs[n][4], n, rows, channels, stream)`.
    int (*ca_sub_stem)(const void*, const void*, const void*, void*, const void*, uint32_t, uint32_t, uint32_t, void*);
    // 1158 Cohere Transcribe 2: depthwise 3x3 s2 p1 + bias over f16 [t][f][C] `(in, w, b, out, segs[n][4], n, rows, channels, fin, stream)`.
    int (*ca_sub_dw)(const void*, const void*, const void*, void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 1159 Cohere Transcribe 2: RMSNorm f32 rows -> f16 `(x, w, y, rows, d, eps, stream)`.
    int (*ca_rms_h)(const void*, const void*, void*, uint32_t, uint32_t, float, void*);
    // 1160 Cohere Transcribe 2: per-head q/k RMSNorm + rotate-half rope in place, optional KV-cache append `(qkv, wq, wk, pos, slot, cos, sin, kc, vc, max_pos, rows, hq, hk, hd, eps, stream)`.
    int (*ca_qk_rope)(void*, const void*, const void*, const void*, const void*, const void*, const void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, void*);
    // 1161 Cohere Transcribe 2: conv module depthwise (BN folded) + SiLU within each chunk `(x, w, b, y, cu, n, rows, d, k, stream)`.
    int (*ca_dwconv)(const void*, const void*, const void*, void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 1162 Cohere Transcribe 2: f16 ring with a gated landing, mode 0 SwiGLU + biases, 1 GLU + bias `(w, x, y, bias, in_dim, out_dim, batch, mode, stream)`.
    int (*ca_gemm_glu)(const void*, const void*, void*, const void*, unsigned int, unsigned int, unsigned int, unsigned int, void*);
    // 1163 Cohere Transcribe 2: RMSNorm of the cross K heads in place `(kv, wn, rows, layers, heads, hd, eps, stream)`.
    int (*ca_kv_norm)(void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, float, void*);
    // 1164 Cohere Transcribe 2: f16 token rows into f32 `(ids, table, out, rows, d, stream)`.
    int (*ca_embed)(const void*, const void*, void*, uint32_t, uint32_t, void*);
    // 1165 Cohere Transcribe 2: decode attention, self (GQA cache) or cross (q-normed) `(q, q_stride, kc, vc, slot, len, qn, out, rows, hq, hk, hd, max_pos, kv_stride, slot_stride, eps, stream)`.
    int (*ca_dec_attn)(const void*, uint32_t, const void*, const void*, const void*, const void*, const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, float, void*);
    // 1166 Cohere Transcribe 2: greedy pick + log-probability per row `(logits, ids, lp, rows, v, stream)`.
    int (*ca_pick)(const void*, void*, void*, uint32_t, uint32_t, void*);
    // 1167 Cohere Transcribe 2: CTC log-softmax gathered at classes `(logits, stride, v, cls, n_cls, out, rows, stream)`.
    int (*ca_ctc_lp)(const void*, uint32_t, uint32_t, const void*, uint32_t, void*, uint32_t, void*);
    // 1168 Cohere Transcribe 2: word boundary head glue by mode `(mode, x, enc, sub, mel, w, b, out, stats, frames, h, k, dil, stream)`.
    int (*ca_bnd)(uint32_t, const void*, const void*, const void*, const void*, const void*, const void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 1169 Cohere Transcribe 2: the encoder's FP8 class, e4m3 x e4m3 with per-channel weight scales `(w, x, y, bias, sw, sx, s_next, in_dim, out_dim, batch, epi, stream)` - epi 0 f16, 1 bias + residual, 2 SwiGLU -> e4m3, 3 GLU -> f16.
    int (*ca_w8a8_gemm)(const void*, const void*, void*, const void*, const void*, float, float, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 1170 Cohere Transcribe 2: RMSNorm of f32 rows into e4m3 at a static scale `(x, w, y, rows, d, eps, scale, stream)`.
    int (*ca_rms_q)(const void*, const void*, void*, uint32_t, uint32_t, float, float, void*);
    // 1171 Cohere Transcribe 2: the decoder's linears at any step width, one arithmetic `(w, x, y, bias, in_dim, out_dim, batch, epi, stream)` - epi 0 f16, 1 bias + residual, 2 SwiGLU -> f16 (16-row re-lay), 3 f32.
    int (*ca_gemv)(const void*, const void*, void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 1172 bf16_draft_seen: (w, x, logits, prefix, ids, cnt, cap, row_slot, ext, pick, rows, n_max,
    // in_dim, stream) - the draft's pick among each row's slot's seen ids past the prefix
    int (*bf16_draft_seen)(const void*, const void*, const void*, uint32_t, const void*, const void*,
                           uint32_t, const void*, void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // 1173 b12_pack: (w, rows, in_dim, tb, cnt, rx, lo, cd, exc, phase, stream) - a bf16 plane
    // into the lossless 12-bit layout (gemm/bf16_b12.cuh), phase 0 tb + cnt, phase 1 lo/cd/exc
    int (*b12_pack)(const void*, uint32_t, uint32_t, void*, void*, const void*, void*, void*, void*,
                    uint32_t, void*);
    // 1174 b12_gemv_nk_mr_f32: (lo, cd, tb, rx, exc, x, y, in_dim, out_dim, batch, stream) - slot
    // 522's staged arm over a slot-1173 plane, bit for bit, at 2 to 16 rows; 801 at any other
    // width and for planes that arm does not take
    int (*b12_gemv_nk_mr_f32)(const void*, const void*, const void*, const void*, const void*,
                              const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // 1175 bf16_gemv_mrow_exact_2seg_f32: (w, x, y, y2, in_dim, out_dim, split, silu_inv, batch,
    // stream) - slot 1059 over rows [0, split) -> y (scale + silu when silu_inv != 0) and
    // [split, out_dim) -> y2, one launch, bit for bit
    int (*bf16_gemv_mrow_exact_2seg_f32)(const void*, const void*, void*, void*, uint32_t, uint32_t,
                                         uint32_t, float, uint32_t, void*);
    // 1176 matvec_f32_rows_exact: (w, x, out, in_dim, out_dim, batch, stream) - every row the
    // f32 batch matvec's decode-row kernel's bits (gemm/f32_mv_batch.cuh), any batch, one launch
    int (*matvec_f32_rows_exact)(const void*, const void*, void*, uint32_t, uint32_t, uint32_t,
                                 void*);
    // 1177 q4x_moe_gu_swiglu_grp: (gdata, gscale, gscale2, udata, uscale, uscale2, idx, x, y,
    // cols, in_dim, ff, k, batch, stream) - q4x_moe_gu_swiglu's output with an expert's slots
    // walked by one CTA column off rows staged once (moe/nvf4_expert.cuh), each (slot, row) the
    // staged twin's bits; cols is scratch, 1 + batch * k uint2. 801 where that twin does not
    // serve or batch * k > 256. idx == nullptr (a pack with slot 1210): cols already holds the
    // routing's columns, as the routing front lays them out
    int (*q4x_moe_gu_swiglu_grp)(const void*, const void*, const void*, const void*,
                                 const void*, const void*, const void*, const void*, void*,
                                 void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 1178 tp_reduce_f32: (link, x, y, n, wire, stream) - the one-shot all-reduce of a tensor-
    // parallel rank group: y = x_0 + x_1 + ... in rank order, the same bits on every rank; y may
    // be x. wire 0 sends f32 (exact), 1 sends f16. `link` is a PdTpLink (comm/tp_link.cuh), read
    // at the call
    int (*tp_reduce_f32)(const void*, const void*, void*, uint32_t, uint32_t, void*);
    // 1179 tp_gather_f32: (link, part, y, rows, widths, stream) - the ranks' [rows, widths[r]]
    // parts side by side in y on every rank; widths is host memory, one a rank
    int (*tp_gather_f32)(const void*, const void*, void*, uint32_t, const uint32_t*, void*);
    // 1180 tp_scatter_f32: (link, x, y, at, len, wire, stream) - the all-reduce's first half: y
    // [len[me]] = the ranks' x[at[me] ..] summed in rank order. at / len: host memory, one a rank,
    // in values; a rank may have none. y is not x
    int (*tp_scatter_f32)(const void*, const void*, void*, const uint32_t*, const uint32_t*, uint32_t, void*);
    // 1181 tp_spread_f32: (link, part, y, at, len, wire, stream) - its second half: y[at[r] ..]
    // = rank r's part, on every rank; wire 1 rounds a rank's own part as its peers receive it
    int (*tp_spread_f32)(const void*, const void*, void*, const uint32_t*, const uint32_t*, uint32_t, void*);
    // 1182 bf16_gemm_inv16: (w, bias, x16, ya, yb, in_dim, oq, ob, batch, stream) - ya [batch, oq]
    // and yb [batch, ob] (null with ob 0) = x16 W^T + bias, W [oq + ob, in_dim] and x16 [batch,
    // in_dim] bf16; a row's bits are the plane's shape's alone, whatever `batch`. No bias with two
    // segments. -2 = declined, by shape
    int (*bf16_gemm_inv16)(const void*, const void*, const void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 1183 gated_delta_recurrent_blk: (q, k, v, gp, state, out, run_off, run_len, run_slot, n_runs,
    // rows, max_run, n_heads, head_dim, cut_row, cut_blob, snap, snap_stride, snap_off, cf, cf_len,
    // stream) - slot 1078 in blocks of 16 tokens, f16 state; run_off null = one run of max_run rows
    // against `state`. q is consumed. Cut rows: multiples of 16 or a run's end. cf: scratch of
    // (rows / 16 + n_runs) * n_heads * 548 floats. out null = the chunks' coefficients alone, into cf;
    // gp null = the walk alone, off them. -2 = declined, by state class or head
    int (*gated_delta_recurrent_blk)(void*, const void*, const void*, const void*, void*, void*, const void*, const void*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const void*, const void*, void*, uint64_t, uint64_t, void*, uint64_t, void*);
    // 1184 nvf4_moe_gu_swiglu_ring: slot 1084's arguments with (nblocks, bm, gs_out, stream) at the
    // end - the W4A4 gate|up on a ring over moe_align_bm(bm) blocks, bm 32 or 64, the same fq / fs
    // a (token, slot). gs_out null = block scales alone (slot 631). in_dim % 256 == 0. -2 = declined
    int (*nvf4_moe_gu_swiglu_ring)(const void*, const void*, const void*, const void*, const void*, const void*, const void*, const void*, const void*, const void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, const void*, void*);
    // 1185 nvf4_moe_down_ring: slot 408's arguments with (nb, bm, half, stream) at the end - its down:
    // bm 32, half 0 = slot 408's f32 partials bit for bit; bm 64, half 1 = the same values in f16.
    // ff % 256 == 0, <= 1024. -2 = declined
    int (*nvf4_moe_down_ring)(const void*, const void*, const void*, const void*, const void*, const void*, const void*, const void*, const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 1186 tp_fold_f16: (from, x, y, rank, ranks, n, stream) - y[n] = the ranks' values summed in rank
    // order: mine f32 at x, rounded to f16 as the peers' were, rank p's f16 at from[p]. from: host
    // memory. n a multiple of 8, planes 16-byte aligned. y may be x
    int (*tp_fold_f16)(const void* const*, const void*, void*, uint32_t, uint32_t, uint32_t, void*);
    // 1187 tp_land_f16: (from, y, y16, at, len, ranks, stream) - y[at[p] ..] = len[p] values of rank p,
    // f16 at from[p]; y16 (or null) = y in bf16. at / len: multiples of 8, a rank may have none (I do:
    // my own rows are in y already)
    int (*tp_land_f16)(const void* const*, void*, void*, const uint32_t*, const uint32_t*, uint32_t, void*);
    // 1188 q4x_hc_turn_h16: (h, block_out, inj, norm_w, down, up, scratch, out, out16, wire, rows,
    // hidden, lowrank, eps, stream) - slots 1067, 1182, q4x_scale_silu, 1182 and q4x_hc_mix in one
    // pass, their bits: block_out into the f16 state by the logits `inj`, then the next mix of it
    // in out, its logits in inj. down [lowrank + 4, 4 * hidden]; up as bf16_hcmix_permute leaves it.
    // out16 (or null) = out in bf16; wire (or null) = out in f16, and out rounded to it. scratch:
    // rows * (8 * hidden + 2 * lowrank + 16) bytes. -2 = declined, by shape
    int (*q4x_hc_turn_h16)(void*, const void*, void*, const void*, const void*, const void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, float, void*);
    // 1189 gdn_commit_jobs: (jobs, n_jobs, n_heads, head_dim, stream) - slot 1087's commit alone for
    // any (layer, slot) list in one launch. jobs: device memory, 6 u64 a job: k, v, g, beta at the
    // job's first row, the slot's state, rows. -1 = declined, zero jobs probe it
    int (*gdn_commit_jobs)(const void*, uint32_t, uint32_t, uint32_t, void*);
    // 1190 mla_store: (y, stride, off, norm_w, eps, inv, pos3, row_sp, bt, bt_stride, pool, rows,
    // stream) - latent-attention rows into the paged store: 656 B a token, attn/mla.cuh
    int (*mla_store)(const void*, uint32_t, uint32_t, const void*, float, const void*,
            const void*, const void*, const void*, uint32_t, void*, uint32_t, void*);
    // 1191 mla_heads: (mode, in, side, stride, off, w, heads, out, inv, pos3, rows, stream) - every head's
    // own projection: mode 0 a query into the latent, 1 a latent into the gated value, 2 the same in
    // bf16. -2 = declined
    int (*mla_heads)(uint32_t, const void*, const void*, uint32_t, uint32_t, const void*,
            uint32_t, void*, const void*, const void*, uint32_t, void*);
    // 1192 mla_attn: (q, heads, sink, list, row_sp, sel, sel_k, cnt, window, bt, bt_stride, pool, lat,
    // rows, splits, span, part, stream) - the attention over the shared rows: causal, windowed or over
    // picked 4-token groups; part holds rows * heads / 16 * splits * 8224 floats. -2 = declined
    int (*mla_attn)(const void*, uint32_t, const void*, const void*, const void*, const void*,
            uint32_t, const void*, uint32_t, const void*, uint32_t, const void*, void*, uint32_t,
            uint32_t, uint32_t, void*, void*);
    // 1193 ipool_keys: (y, stride, off, tok_w, value, gate, ape, key_w, eps, inv, pos3, row_sp, run_of,
    // run_len, bt, bt_stride, ring, pool, rows, stream) - a pooled index's group keys and raw-key ring
    int (*ipool_keys)(const void*, uint32_t, uint32_t, const void*, const void*, const void*,
            const void*, const void*, float, const void*, const void*, const void*, const void*,
            const void*, const void*, uint32_t, void*, void*, uint32_t, void*);
    // 1194 ipool_scores: (y, ys, qoff, x, xs, woff, inv, pos3, list, row_sp, bt, bt_stride, pool, scores,
    // lmax, rows, stream) - its scores, [rows][lmax]
    int (*ipool_scores)(const void*, uint32_t, uint32_t, const void*, uint32_t, uint32_t,
            const void*, const void*, const void*, const void*, const void*, uint32_t, const void*, void*,
            uint32_t, uint32_t, void*);
    // 1195 hy4_turn: (h, y, post_w, fn, sb, g, hc_eps, mag, eps, read_w, gates, x, x16, wire, part,
    // rows, flags, stream) - the four-stream state from a sublayer's output to the next one's input;
    // flags 1 write, 2 init, 4 read, 8 the input through f16 (and that to `wire`, if given); x or x16
    // may be null; sb: 10 floats of host memory; part [rows][72] f32 takes the form for a tick's few
    // rows, null a prompt's
    int (*hy4_turn)(void*, const void*, const void*, const void*, const float*, uint32_t, float,
            float, float, const void*, void*, void*, void*, void*, void*, uint32_t, uint32_t, void*);
    // 1196 hy4_engram_in: (raw, w, eps, out, rows, stream) - looked-up rows, each to its head's norm
    int (*hy4_engram_in)(const void*, const void*, float, void*, uint32_t, void*);
    // 1197 hy4_engram: (h, kv, col, eps, at, rows, stream) - the Engram's update of the state
    int (*hy4_engram)(void*, const void*, const void*, float, const void*, uint32_t, void*);
    // 1198 nvf4_moe_gu_swiglu_lim: slot 1184's arguments with (lim, ring, stream) at the end - its and
    // slot 1084's launches with a clamped SwiGLU. -2 = declined
    int (*nvf4_moe_gu_swiglu_lim)(const void*, const void*, const void*, const void*, const void*,
            const void*, const void*, const void*, const void*, const void*, void*, void*, uint32_t,
            uint32_t, uint32_t, uint32_t, const void*, float, uint32_t, void*);
    // 1199 moe_route_at: (logits, stride, off, bias, ids, wts, rows, n_exp, k, scale, stream) - slot
    // 1127 over columns of a wider plane. -2 = declined
    int (*moe_route_at)(const void*, uint32_t, uint32_t, const void*, void*, void*, uint32_t,
            uint32_t, uint32_t, float, void*);
    // 1200 quantize_nvf4_gs_at: (x, stride, off, width, q, scale, rows, gs, stream) - slot 971 over
    // columns of a wider plane, codes and scales packed
    int (*quantize_nvf4_gs_at)(const void*, uint32_t, uint32_t, uint32_t, void*, void*, uint32_t,
            float, void*);
    // 1201 rmsnorm_at: (x, stride, off, w, width, eps, y, y16, rows, stream) - w * rms(columns of a
    // wider plane), f32 and / or bf16 out
    int (*rmsnorm_at)(const void*, uint32_t, uint32_t, const void*, uint32_t, float, void*, void*,
            uint32_t, void*);
    // 1202 moe_fold_gated: (part, half, k, width, gu, stride, off, ff, y, y16, rows, stream) - a row's k
    // partials summed, then silu(g) * u of columns [off, off + 2 ff), f32 and / or bf16 out
    int (*moe_fold_gated)(const void*, uint32_t, uint32_t, uint32_t, const void*, uint32_t, uint32_t,
            uint32_t, void*, void*, uint32_t, void*);
    // 1203 hy4d_seed: (embed, ids, kept, seat, enorm, hnorm, eps, x, x16, blocks, stream) - a draft
    // block's fusion input, [the next token | the target's last hidden], each normed (hyv4_draft.cuh)
    int (*hy4d_seed)(const void*, const void*, const void*, const void*, const void*, const void*, float, void*,
            void*, uint32_t, void*);
    // 1204 hy4d_open: (embed, ids, mask, fused, gates, q, h, blocks, stream) - a block's first state
    int (*hy4d_open)(const void*, const void*, uint32_t, const void*, const void*, uint32_t, void*, uint32_t,
            void*);
    // 1205 hy4d_turn: (h, y, post, w, eps, x, x16, rows, stream) - h += [post * rms] y; x = w * rms(h)
    int (*hy4d_turn)(void*, const void*, const void*, const void*, float, void*, void*, uint32_t, void*);
    // 1206 hy4d_keep: (x, x16, sel, sel_rows, layers, k, src, seat, kept, kept_sel, seats, n, stream) -
    // target rows a later block starts from: their final hidden and the groups they picked
    int (*hy4d_keep)(const void*, const void*, const void*, uint32_t, uint32_t, uint32_t, const void*,
            const void*, void*, void*, uint32_t, uint32_t, void*);
    // 1207 hy4d_sel: (kept_sel, seats, layers, k, more, q, seat, from, out, blocks, stream) - the groups
    // a block's rows attend
    int (*hy4d_sel)(const void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const void*, const void*,
            void*, uint32_t, void*);
    // 1208 hy4d_step: (embed, ids, prev, ranks, norm, eps, gu, pre, down, scale, base, up, vocab, v0, x, ch,
    // cb, q, step, blocks, work, conf, top, stream) - every block's next token over a rank's vocabulary
    int (*hy4d_step)(const void*, const void*, const void*, uint32_t, const void*, float, const void*,
            const void*, const void*, float, const void*, const void*, uint32_t, uint32_t, const void*,
            const void*, float, uint32_t, uint32_t, uint32_t, void*, void*, void*, void*);
    // 1209 bf16ks_lane: (stream, on) - give a stream that runs beside another a bf16 K-split
    // partial plane of its own (on != 0, never mid-capture; -1: eight streams have one), or
    // free it (on == 0; the stream drained, its graphs dropped). Streams without one share the
    // process plane (gemm/bf16_dense.cuh, pd_bf16ks_lanes).
    int (*bf16ks_lane)(void*, int);
    // 1210 q4x_route_front: (w, w_bf16, x, logits, bias, in_dim, n_expert, k, batch, out_idx,
    // out_w, cols, tickets, stream) - a verify walk's MoE routing in one launch: slot 1176's
    // router logits (w the f32 plane, or with w_bf16 != 0 the bf16 plane it widens), then
    // moe_topk_batch's picks and weights, then slot 1177's columns into cols (nullptr: none)
    // - each the unfused launch's bits (moe/nvf4_expert.cuh). tickets: 1 + ceil(batch / 4)
    // u32, zero at the first launch, one stream's. 801 past n_expert 256, k 16, batch 64, or
    // batch * k 256 with cols
    int (*q4x_route_front)(const void*, int, const void*, void*, const void*, uint32_t,
                           uint32_t, uint32_t, uint32_t, void*, void*, void*, void*, void*);
    // 1211 lane_share: (stream, sms, stay) - what the launches on `stream` that ask for it
    // (lanes.cuh) leave to other streams' from here on: those the memory paces have `sms` blocks,
    // and the blocks of those the products pace, a prompt walk's long ones, end after `stay`
    // tasks. 0 and 0: the device to itself, as a stream has of which nothing was said. No value
    // depends on either. -1: too many streams
    int (*lane_share)(const void*, uint32_t, uint32_t);
    // 1212 nvf4_hc_chain_size: (what, hc, hidden, lr, bits) - what slot 1214 wants: 0 the bytes of
    // a mix's planes (slot 1213), 1 the 32-bit words of its scratch, 2 the rows a launch takes at
    // most, 3 the parts of a block's output it sums. bits: the images' format, 4 NVFP4 or 8 B8
    // (gemm/b8.cuh). 0 where the device does not elect it or the shape is not its own (hc 4,
    // hidden 2048, lr 256)
    unsigned long long (*nvf4_hc_chain_size)(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
    // 1213 nvf4_hc_chain_pack: (down, down_scale, inject, up, up_scale, norm_w, plane, hc, hidden,
    // lr, bits, stream) - a mix's planes in the order slot 1214 reads them, out of its images (the
    // down [lr][hc * hidden], the up [hc * hidden][lr]; bits as slot 1212's), its inject rows in
    // f16 (null: it injects nothing) and its grouped norm's f32 weight. Once, at load
    int (*nvf4_hc_chain_pack)(const void*, const void*, const void*, const void*, const void*,
                              const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 1214 nvf4_hc_chain: (h, out, more, open, open_stride, inj, plane, scale_down, scale_up, ws,
    // turn, inj_out, bi, eps, rows, hc, hidden, lr, bits, stream) - a decode walk's
    // hyper-connection mix in one launch (gemm/nvf4_hc_chain.cuh): the block's output `out` (null:
    // none) added to the f32 state by the logits `inj`, the grouped norm, the down with the mix's
    // own logits into inj_out (null: dropped), the silu, the up and the gated mix into bi. With
    // `more` the output is yet to be summed: out [rows][slot 1212's parts][hidden] in order, and
    // more [rows][hidden] times the sigmoid of open[row * open_stride] on top - slots 485's init
    // twin and 595's bits. A row's bits do not depend on the rows beside it: one class for the
    // tick, a verify row and a batch. ws: slot 1212's words, zero between launches; `turn` counts
    // the launches over it, which may overlap by one. -1 as slot 1212's 0, or above its rows
    int (*nvf4_hc_chain)(void*, const void*, const void*, const void*, uint32_t, const void*,
                         const void*, float, float, void*, uint32_t, void*, void*, float, uint32_t,
                         uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 1215 nvf4_gemm_stream_takes: (in, out) - the rows a launch of slot 1216 takes at most over a
    // plane of this shape, 0 where the device does not elect it or the plane is not its own: too
    // small for a stream, K not 512, 1024, 2048 or 4096, or no whole tiles of 16 outputs
    uint32_t (*nvf4_gemm_stream_takes)(uint32_t, uint32_t);
    // 1216 nvf4_gemm_stream: (d0, s0, f0, y0, n0, d1, .. n1, d2, .. n2, x, in, rows, bits, room,
    // turn, stream) - y_p[rows][n_p] = x[rows][in] * W_p^T for up to three row-major planes over
    // the same f32 rows (gemm/nvf4_stream.cuh; n_p 0: none), all NVFP4 (bits 4) or all B8 (8,
    // gemm/b8.cuh), n_p a whole plane's rows or its first ones, a multiple of 16. A row's bits do
    // not depend on the rows beside it: one class for the tick, a verify row and a batch. `room`:
    // slot 1217's bytes, zero at first, then this stream's launches'; `turn`: one more from launch
    // to launch. -1: declined, nothing touched
    int (*nvf4_gemm_stream)(const void*, const void*, float, void*, uint32_t, const void*,
                            const void*, float, void*, uint32_t, const void*, const void*, float,
                            void*, uint32_t, const void*, uint32_t, uint32_t, uint32_t, void*,
                            uint32_t, void*);
    // 1217 nvf4_gemm_stream_room: the bytes of the room slot 1216's launches on one stream share
    unsigned long long (*nvf4_gemm_stream_room)(void);
    // 1218 moe_band_room: (embd, ff, experts, k) - the bytes of the room slots 1219 and 1220 work
    // in, 0 where the device does not elect them or the experts' shape is not their own
    unsigned long long (*moe_band_room)(uint32_t, uint32_t, uint32_t, uint32_t);
    // 1219 nvf4_moe_band: (gate, gate_scale, gate_scale2, up, up_scale, up_scale2, down,
    // down_scale, down_scale2, idx, topk_w, x, rows, act, part, room, turn, stream) - a decode
    // walk's routed experts in one launch (moe/band.cuh): part[rows k][embd] = topk_w * (silu(gate
    // x) * up x) down^T for 1 to 64 f32 rows x[rows][embd] and their picks idx[rows][k], each
    // expert read once for up to eight of them; the sum over a row's picks is the caller's (slot
    // 485). act[rows k][ff]: what lies between, in an order of its own. A pick's bits depend
    // neither on the rows beside it nor on their number. `room`: slot 1218's bytes, zero at first,
    // then this slot's and slot 1220's alone; `turn`: one more from launch to launch. The experts'
    // shape is the one slot 1218 was asked with: the launch takes none. -1: declined, nothing
    // touched
    int (*nvf4_moe_band)(const void*, const void*, const void*, const void*, const void*,
                         const void*, const void*, const void*, const void*, const void*,
                         const void*, const void*, uint32_t, void*, void*, void*, uint32_t, void*);
    // 1220 f8g_moe_band: (gate, gate_scale, up, up_scale, down, down_scale, idx, topk_w, x, rows,
    // act, part, room, turn, stream) - slot 1219 over FP8 experts as slots 1056-1058 take them:
    // e4m3 codes [expert][output][K], an f32 scale a 128 x 128. The rows stay in f16, where those
    // take them to e4m3
    int (*f8g_moe_band)(const void*, const void*, const void*, const void*, const void*,
                        const void*, const void*, const void*, const void*, uint32_t, void*, void*,
                        void*, uint32_t, void*);
    // 1221 gdn_band_slot: (hk, hv, d, taps, run) - the bytes a slot of slots 1222 and 1223 has of a
    // GDN layer with hk key and hv value heads of d, a conv of `taps` and runs of up to `run` rows;
    // 0 where the device does not elect the launch or the layer is not its own
    unsigned long long (*gdn_band_slot)(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
    // 1222 gdn_band: (x, qkv, z, ab, ssm_a, dt, conv, norm_w, state, win, band, out, runs, n_runs,
    // eps, h, hk, hv, tiled, stream) - the linear attention of a decode walk from its projections
    // to the out projection's rows out[n][hv d], in one launch (deltanet/band.cuh): the gates, the
    // conv, the unit norms, the recurrence and the gated norm. Runs {slot, off, len, pos, base,
    // since, fresh, to}: a slot's next rows; `band` holds its state as of `base`, in f16, and its
    // rows since. A `fresh` run takes it off state[slots][hv][d][d], which is in the state class
    // (f16 or f32); that and win[slots][3][2 hk d + hv d] stay as they are. A run 16 or more rows
    // behind `base` moves the state on by 16. A row's bits depend neither on the rows beside it
    // nor on how its sequence came in runs. -1: declined, nothing touched
    int (*gdn_band)(const void*, const void*, const void*, const void*, const void*, const void*,
                    const void*, const void*, const void*, const void*, void*, void*, const void*,
                    uint32_t, float, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 1223 gdn_band_leave: (win, band, runs, n_runs, to_state, to_win, hk, hv, tiled, stream) -
    // what slot 1222's slots stand for: each run's state at its `pos`, in the state class, and the
    // conv's last inputs, in f32, into slot `to` of to_state and to_win (which may be win). No run
    // is `fresh`: the launch has no state to take one from. The band stays as it is. -1: declined,
    // nothing touched
    int (*gdn_band_leave)(const void*, const void*, const void*, uint32_t, void*, void*, uint32_t,
                          uint32_t, uint32_t, void*);
    // 1224 q4x_qsa_append: (k, v, iqk, k_norm, iq_norm, ik_norm, pos, mpos, bpos, slots,
    // block_tables, blocks_per_slot, pool_k, pool_v, keys, ring, ring_len, idx_q, rows, run, nkv,
    // hd, idx_heads, idx_hd, block, n_rot, theta_scale, s0, s1, s2, eps, kv_dtype, stream) - what a
    // decode walk's rows leave in an attention layer's caches and what their indexer asks with, in
    // one launch off the projections (attn/qsa_append.cuh): k[rows][512] normed, turned and, as v,
    // in e4m3 at its place in the pools; the index queries idx_q[rows][4][128], normed and turned;
    // the raw keys of iqk[rows][640] in the slots' rings and the pooled key of every block a row
    // closes in `keys`. k_norm carries its one, iq_norm and ik_norm do not. mpos[4][rows]: the
    // rotary positions by axis; bpos those of the first token of each row's block. The turn is
    // pd_imrope's at freq_scale 1, ext_factor 0 and mscale 1: the launch takes none of the three.
    // Rows of one slot are neighbours at consecutive positions, at most `run` of them. -1:
    // declined, nothing touched
    int (*q4x_qsa_append)(const void*, const void*, const void*, const void*, const void*,
                          const void*, const void*, const void*, const void*, const void*,
                          const void*, uint32_t, void*, void*, void*, void*, uint32_t, void*,
                          uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                          uint32_t, float, uint32_t, uint32_t, uint32_t, float, uint32_t, void*);
    // 1225 q4x_qsa_row_room: (k) - the bytes the launches of slot 1226 on one stream share, for
    // rows of up to k picks; 0 where k is not a multiple of 4 from 4 to 512, or the device is
    // another than GB10
    uint32_t (*q4x_qsa_row_room)(uint32_t);
    // 1226 q4x_qsa_row: (qg, q_norm, pool_k, pool_v, pos, mpos, slots, block_tables,
    // blocks_per_slot, sel, cnt, out, room, rows, nh, nkv, hd, k, n_rot, theta_scale, s0, s1, s2,
    // eps, scale, kv_dtype, stream) - the attention of a decode walk's rows over their picks
    // sel[rows][k], ascending, and the tokens of the block each stands in (attn/qsa_row.cuh), from
    // the q | gate projection's rows qg[rows][16][512] to out[rows][4096], gated: the norm and the
    // turn of q, the 8-bit products, the softmax and the gate. The turn is pd_imrope's at
    // freq_scale 1, ext_factor 0 and mscale 1: the launch takes none of the three. A row's bits
    // depend neither on the rows beside it nor on their number. `room`: slot 1225's bytes, zero at
    // first, one stream's. -1: declined, nothing touched
    int (*q4x_qsa_row)(const void*, const void*, const void*, const void*, const void*, const void*,
                       const void*, const void*, uint32_t, const void*, const void*, void*, void*,
                       uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t,
                       uint32_t, uint32_t, float, float, uint32_t, void*);
    // 1227 head_pick_room: (in_dim, vocab) - the bytes of the room slot 1228 works in over output
    // heads of up to `vocab` rows; 0 where the device does not elect it or the head is not its own
    unsigned long long (*head_pick_room)(uint32_t, uint32_t);
    // 1228 head_pick: (image, data, scale, scale2, bits, x, in_dim, vocab, rows, margin, out, room,
    // stream) - the 64 best of the ids it reads of each of 1 to 32 f32 rows x[rows][in_dim] over
    // the first `vocab` outputs of a head in NVFP4 (bits 4) or B8 (bits 8), in slot 434's order of
    // slot 1216's logits: out[rows][64][2] = (id, the logit's bits), here best first, ids up among
    // equals. No logits are made: `image`, the head's copy in two bits a weight
    // (gemm/head_pick.cuh), tells which ids lie within margin[row] logits of a row's best, 64 at
    // least and 1024 at most, and the head is read for those. An id the copy puts lower than that
    // is missed, so the 64 are slot 434's only where the copy read all of those: a tie or
    // near-tie of the 64th that it did not read is not among them. margin: host bytes, null for 8
    // each. A row the copy cannot tell - fewer than 64 ids it counts, more than 1024 to read, or a
    // margin that reaches under the ids it counts - is 0xFFFFFFFF and -inf throughout: nothing is
    // trimmed. A row's result depends neither on the rows beside it nor on their number. `room`:
    // slot 1227's bytes, zero at first, one stream's. -1: declined, nothing touched
    int (*head_pick)(const void*, const void*, const void*, float, uint32_t, const void*, uint32_t,
                     uint32_t, uint32_t, const uint8_t*, void*, void*, void*);
    // 1229 f16_gemm_inv: f16_gemm's arguments (w, x, y, beta, in_dim, out_dim, batch, stream) in
    // one association at every row count: the unsplit tiles only, as slot 1091; -2 declines
    int (*f16_gemm_inv)(const void*, const void*, void*, float, unsigned int, unsigned int,
                        unsigned int, void*);
    // 1230 f16_hc_chain: (h16, out, out16, inj, norm_w, down, up, nscale, part, m16, inj_out, bi,
    // bi16, q4, qs, gs, ctl, eps, rows, hc, hidden, lr, stream) - what stands between two blocks
    // of a prompt walk, over its f16 hyper-connection state in one launch: the combine, the norm,
    // the down and the inject logits, the up + mix, each group of 128 rows through them while its
    // state is in the L2 (gemm/f16_hc_chain.cuh). down: [lr + hc][hc * hidden] f16, the low-rank
    // rows and the inject's, each column times the norm's 1 + w; up: slot 530's row order, f16.
    // The state and the 1/rms are slot 1067's bit for bit; with `out` null the state stands as it
    // is and inj is not read. The mixed rows land in each of bi
    // (f32), bi16 (f16) and q4 / qs (NVFP4, slot 971's bytes against gs or with gs 0
    // pd_quantize_nvf4's) that is not null. A row's bits depend neither on the rows beside it nor
    // on their number. part: scratch, ctl: zero between launches, slot 1231 has their sizes. -1
    // where it has none for the shape, a plane it needs is null or a pointer is off 16 bytes
    int (*f16_hc_chain)(void*, const void*, uint32_t, const void*, const void*, const void*,
                        const void*, void*, void*, void*, void*, void*, void*, void*, void*,
                        float, void*, float, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 1231 f16_hc_chain_size: (what, rows, hc, hidden, lr) - what slot 1230 wants: 0 the 32-bit
    // words of ctl for walks of up to `rows` rows, 1 the floats of part. 0 where the device does
    // not elect it or the shape is not its own (hc 4, lr 256, hidden a multiple of 512)
    uint32_t (*f16_hc_chain_size)(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
    // 1232 q4x_ple_weigh: (key, h, value, norm_key, norm_query, g, c, rows, hc, hidden, eps,
    // stream) - the first of two passes that run a prompt walk's PLE layer over the f16 state,
    // where seven ran (three group norms, slots 506 and 1062; slot 510; slot 511; slot 1066
    // twice): off the keys [rows][hc][hidden], the state and the values [rows][hidden], all f16,
    // slot 510's gate g [rows][hc] f32 and c = g / rms(g * V). -1 unless hidden % 4 == 0
    int (*q4x_ple_weigh)(const void*, const void*, const void*, const void*, const void*, void*,
                         void*, uint32_t, uint32_t, uint32_t, float, void*);
    // 1233 q4x_ple_add: (h, value, g, c, w, norm_conv, prev, rows, hc, hidden, k, dil, stream) -
    // the second, over the rows of one sequence: h += g * V + silu(conv of P), P[r][s] = c * V * (1
    // + norm_conv[s]) the conv's source. prev: the (k - 1) * dil rows of P before the first, in
    // order, f32; null: zeros. A row's bits do not depend on where its walk began. -1 unless
    // k == 4 and hidden % 8 == 0
    int (*q4x_ple_add)(void*, const void*, const void*, const void*, const void*, const void*,
                       const void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 1234 q4x_ple_source: (value, c, norm_conv, out, rows, hc, hidden, stream) - rows of that P,
    // f32
    int (*q4x_ple_source)(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                          uint32_t, void*);
    // 1235 q4x_gdn_seg_blk: (qkv, conv_w, win, g, beta, state, z, norm_w, out, eps, row0, lead,
    // n_tokens, taps, k_heads, v_heads, k_dim, v_dim, tiled, stream) - rows [row0, row0 +
    // n_tokens) of a prompt's run through the linear attention (slot 1060's input pass, slot
    // 1061's walk, slot 513's gated norm), sixteen tokens at a time, a value head a block, the
    // products with the state on the tensor cores (deltanet/run_blk.cuh). The run's planes, all
    // f16 but the gates: qkv, pre-conv, z and out, the normed rows, which may be z. win: the
    // taps - 1 raw rows before the run, f32, null for a fresh one. state: one slot's, in the state
    // class. lead: the place of row row0 in its sequence, mod 16; a run cut where that is 0 keeps
    // its bits. Not slot 1061's bits. -1 where slot 1236 does not take the shape
    int (*q4x_gdn_seg_blk)(const void*, const void*, const void*, const void*, const void*,
                           void*, const void*, const void*, void*, float, uint32_t, uint32_t,
                           uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                           uint32_t, void*);
    // 1236 q4x_gdn_seg_blk_takes: (k_heads, v_heads, k_dim, v_dim, taps) - whether slot 1235 walks
    // such heads on this device, in this state class. Asked once, at load
    int (*q4x_gdn_seg_blk_takes)(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
    // 1237 nvf4_moe_walk_room: (rows, embd, ff, np) - the bytes of the room slot 1238 wants for
    // walks of up to `rows` tokens, the same for every one; 0 where the experts are not its own:
    // the device, their shape. Asked at load
    unsigned long long (*nvf4_moe_walk_room)(uint32_t, uint32_t, uint32_t, uint32_t);
    // 1238 nvf4_moe_walk: (gate, gate_scale, gate_scale2, up, up_scale, up_scale2, gs_mid, down,
    // down_scale, down_scale2, sorted_row, sorted_slot, block_expert, xq, xs, topk_w, fq, fs,
    // shared, gates, srs, out, room, embd, ff, np, rows, nb, stream) - the routed experts of a
    // prompt walk and the layer's tail over moe_align_bm(64) blocks (moe/nvf4_flow.cuh): gate and
    // up into fq / fs, slot 1084's bytes for a token's pick, then out[t] = the sum of t's picks'
    // outputs (slot 408's, on the chip in fixed point) + shared[t] * sigmoid(gates[t * srs]). A
    // row depends neither on the order the blocks come in nor on the walk's other tokens. shared
    // and out in f16. room: slot 1237's bytes, zero at first and then this slot's alone. -1 as
    // slot 1237's 0
    int (*nvf4_moe_walk)(const void*, const void*, const void*, const void*, const void*,
                         const void*, const void*, const void*, const void*, const void*,
                         const void*, const void*, const void*, const void*, const void*,
                         const void*, void*, void*, const void*, const void*, uint32_t, void*,
                         void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    // 1239 q4x_qsa_walk_room: (groups, nh, nkv, hd, n_rot, k, kv_dtype) - the bytes of the room
    // slot 1240 wants for walks of up to `groups` groups; 0 where the attention is not its own:
    // the device, the shape, the pools' type. Asked at load
    unsigned long long (*q4x_qsa_walk_room)(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                            uint32_t, uint32_t);
    // 1240 q4x_qsa_walk: (grp, pos, mpos, slots, block_tables, blocks_per_slot, sel, cnt, qg,
    // q_norm, pool_k, pool_v, out, room, groups, rows, nh, nkv, hd, n_rot, k, theta_scale, s0, s1,
    // s2, eps, scale, kv_dtype, stream) - a prompt walk's sparse attention by groups of eight
    // positions (attn/qsa_group.cuh), from the projection's q | gate halves [rows][nh][2 hd] to out
    // [rows][nh hd] halves: slot 1055's softmax with the q norm and the rotary positions before it
    // and the sigmoid gate behind. grp [groups][2]: a group's first row and its rows, consecutive
    // positions of one slot with the same position / 8. mpos [4][rows]: the rotary positions by
    // axis (sections s0 + s1 + s2 = 32 pairs). sel [rows][k] / cnt: the blocks of four tokens of
    // each row that sees more than k of them whole; the others' are not read. Queries and weights
    // in e4m3 as the pools are. A row's bits depend on its group alone, not on the order of its
    // picks. room: slot 1239's bytes, any content. -1 as slot 1239's 0
    int (*q4x_qsa_walk)(const void*, const void*, const void*, const void*, const void*, uint32_t,
                        const void*, const void*, const void*, const void*, const void*,
                        const void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                        uint32_t, uint32_t, uint32_t, float, uint32_t, uint32_t, uint32_t, float,
                        float, uint32_t, void*);
    // 1241 pf_tile_seg: (in_dim) - where slot 1242 takes planes over in_dim columns on this device,
    // how many of them a stretch has that shares a unit; else 0. Asked at load
    uint32_t (*pf_tile_seg)(uint32_t);
    // 1242 pf_tile: (w0, ws0, y0, out0, w1, ws1, y1, out1, w2, ws2, y2, out2, x, xe, in_dim, rows,
    // h16, stream) - the dense planes of a prompt walk in eight bits on both sides
    // (gemm/pf_tile.cuh): y_p [rows][out_p] = x [rows][in] * W_p^T for up to three planes over the
    // same rows (out_p 0: none), W_p s8 over ws_p [out_p] f32, x s8 over 2^xe [in / seg][rows to a
    // whole 16] (i8); y f32, or with h16 f16; h16 2: y0 = silu(x * W_0^T) * (x * W_1^T) in f16, two
    // planes of one shape. The first two have whole 256s of rows; the third lands in f32 whatever
    // h16 is and may have any number: its weights and scales then hold a whole 256 of them, and y2
    // is [rows][out2 to a whole 8]. A row's values depend on no other row. -1: declined, nothing
    // touched
    int (*pf_tile)(const void*, const void*, void*, uint32_t, const void*, const void*, void*,
                   uint32_t, const void*, const void*, void*, uint32_t, const void*, const void*,
                   uint32_t, uint32_t, uint32_t, void*);
    // 1243 f16_to_s8_rows: (x16, x8, xe, in_dim, rows, top, stream) - rows of halves as slot 1242
    // reads them: a stretch's unit the least power of two that holds it, but none further under
    // 2^top than a sum has room for. top: the exponent no value of any row passes 127 times of, or
    // 1000 for each row's own. A row that holds a value which is no number has the unit -128
    // throughout, and slot 1242 lands no number for it
    int (*f16_to_s8_rows)(const void*, void*, void*, uint32_t, uint32_t, int32_t, void*);
    // 1244 f16_to_s8_plane: (w16, w8, scale, in_dim, out_dim, stream) - a plane of halves as slot
    // 1242 reads it, w8 [out][in] over scale [out] f32
    int (*f16_to_s8_plane)(const void*, void*, void*, uint32_t, uint32_t, void*);
    // 1245 f16_hc_chain_s8: slot 1230 landing the mixed rows in s8, the bytes slot 1243 makes of
    // its halves: behind gs, x8 [rows][hidden] and the units xe [hidden / 256][rows to a whole 16].
    // bi16 and m16 are scratch and hold nothing afterwards. -1 also where the rows have other
    // stretches
    int (*f16_hc_chain_s8)(void*, const void*, uint32_t, const void*, const void*, const void*,
                           const void*, void*, void*, void*, void*, void*, void*, void*, void*,
                           float, void*, void*, void*, float, uint32_t, uint32_t, uint32_t,
                           uint32_t, void*);
    // 1246 q4x_gdn_seg_blk_s8: slot 1235 landing its rows in s8, the bytes slot 1243 makes of its
    // halves under the same top (a head that is no number lands zeros): in the place of out, x8
    // [rows][v_heads * v_dim], the units xe [v_heads][xn], xn the rows of the planes to a whole 16,
    // and top. -1 also where a row's stretches are not its heads
    int (*q4x_gdn_seg_blk_s8)(const void*, const void*, const void*, const void*, const void*,
                              void*, const void*, const void*, void*, void*, uint32_t, int32_t,
                              float, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                              uint32_t, uint32_t, uint32_t, void*);
};

} // extern "C"

// dim-major twin V pool base, registered per layer by the engine
// (pd_vdim_register in f32_qkv.cuh); append kernels and the v9q VD launcher
// capture it at launch-enqueue time. One a device: ranks of a group register
// and launch concurrently, each its own layer.
static PdDevState<void*> pd_vdim_base_dev{nullptr};
#define pd_vdim_base (pd_vdim_base_dev.v[pd_dev()])
//  batched-runs prefill attention: per-pass run table (device
// prefix array of n+1 row offsets). Armed by pd_pf_runs_register before a
// coalesced pass, cleared after; pf5 reads it at launch-enqueue.
static PdDevState<const void*> pd_pf_runs_offs_dev{nullptr};
#define pd_pf_runs_offs (pd_pf_runs_offs_dev.v[pd_dev()])
static PdDevState<unsigned int> pd_pf_runs_n_dev{0u};
#define pd_pf_runs_n (pd_pf_runs_n_dev.v[pd_dev()])
static PdDevState<unsigned int> pd_pf_runs_maxn_dev{0u};
#define pd_pf_runs_maxn (pd_pf_runs_maxn_dev.v[pd_dev()])

#define PD_PACK_MAGIC 0x504b4450u
#define PD_ABI_VERSION 2u


// Resident threads per SM of the device compilation target. A
// __launch_bounds__ minBlocks hint whose product exceeds this is not
// clamped by ptxas, it is silently dropped (".minnctapersm will be
// ignored"), so every occupancy hint in the pack derives from it rather
// than naming a block count. 2048: A100 (8.0), H100 (9.0), B200/B300
// (10.0/10.3). 1536: GA10x/Ada (8.6/8.9), Thor (11.0) and every 12.x
// consumer/pro Blackwell incl. DGX Spark (12.1). Measured, not assumed:
// a 16x128 hint compiled per target with nvcc 13.0 on 2026-09-06 was dropped
// on exactly sm_86/89/110/120/120a/121 and accepted on 80/90/100/100a/103.
// Orin (8.7) is not built here; it would take the smaller figure too.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || \
                               __CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030)
#define PD_SM_MAX_THREADS 2048
#else
#define PD_SM_MAX_THREADS 1536
#endif

// ---- PDL cascade helpers  -----------------------------------------
// The decode tick is a serial chain [GEMM -> rope/append -> attention ->
// combine -> quant -> GEMM -> ...] and every GEMM already launches as a
// programmatic dependent with a dep-free W prologue. But a PSS pair
// only overlaps a launch with its IMMEDIATE predecessor - so the cascade died
// at the first un-armed kernel and the wo GEMM's W stream idled through the
// whole attention band. Fix: every chain kernel arms itself (trigger at top,
// then wait) and launches as a dependent. Semantics (pdl_sem.cu, re-proven on
// this die): the arm is a NO-OP under plain <<<>>> launches, and
// griddepcontrol.wait = full predecessor completion - so numerics are
// launch-timing-independent and the change is bit-identical by construction.
// Trigger fires per-CTA from thread 0 (the grid-wide release happens once
// every CTA has fired - matches the moe/block_scale_quant.cuh producer precedent).
// griddepcontrol is sm_90+ PTX - below that the arm compiles to nothing, which
// is exactly its documented semantics under plain launches anyway (no PDL on
// Ampere/Ada: kernels there never launch as programmatic dependents). Without
// this guard one PD_PDL_ARM() in an sm_80-class kernel (v7/v8 attention) fails
// the whole multi-arch fatbin at ptxas for every arch < 900.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900)
#define PD_PDL_ARM() do { } while (0)
#define PD_PDL_ARM_WAIT() do { } while (0)
#define PD_PDL_RELEASE() do { } while (0)
#else
#define PD_PDL_ARM()                                                           \
    do {                                                                       \
        if (threadIdx.x == 0)                                                  \
            asm volatile("griddepcontrol.launch_dependents;");                 \
        asm volatile("griddepcontrol.wait;" ::: "memory");                     \
    } while (0)
// Split arm: wait without the top trigger, then fire
// PD_PDL_RELEASE() per CTA once the kernel's own loads are done. Measured
// law: a kernel REPLACING a plain launch in the chain must not trigger at
// top - the plain kernel was a cascade break (dependents released at its
// completion), and unifying the chain released every downstream prologue at
// trigger speed instead, which measurably COSTS throughput and is fully
// PDL-attributed (NO_PDL differential neutral). Late release preserves the
// break while the tail (epilogue/stores) still overlaps the dependent's
// dep-free prologue - the tc5s persistent-kernel pattern.
#define PD_PDL_ARM_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define PD_PDL_RELEASE() asm volatile("griddepcontrol.launch_dependents;")
#endif

// pd_pdl_after(p): a predecessor's plane, read only after the PDL wait.
// The wait orders ordinary loads, but not a load through a `const T*
// __restrict__` parameter: NVVM emits that one as ld.global.nc, whose
// contract is "these bytes never change while this kernel runs" - and under
// PDL the kernel runs BEFORE its producer is done. NVVM keeps the PTX in
// order; ptxas takes the contract at its word and schedules LDG.CONSTANT
// above ACQBULK (griddepcontrol.wait) when it likes the latency. It did in
// pd_quantize_e4m3_row1p_kernel<V=8> (13.3, sm_121a): all eight x loads
// ahead of the wait, so the quantizer read rows its predecessor was still
// writing - DFlash2 drafted garbage at 96+ rows on GB10 with no error
// anywhere, while V=4 and the C-chunk twin kept their order by luck of the
// schedule. The empty asm sequenced after the wait makes every load depend
// on it and drops the restrict provenance; the assume keeps them LDG (a
// plain coherent global load) instead of generic LD. Same bytes as the
// ordered read - bit-identical by construction.
template <typename T>
__device__ __forceinline__ const T* pd_pdl_after(const T* p) {
    asm volatile("" : "+l"(p));
    __builtin_assume(__isGlobal(p));
    return p;
}

// L2 bulk prefetch of a contiguous byte range (sm_90+; 16 B aligned, size a
// multiple of 16). A hint: no data dependency, no numerics - and safe ahead
// of griddepcontrol.wait, since L2 is the die's point of coherence. The
// decode GEMVs use it to present a CTA's whole row block to DRAM as one
// request ahead of their warps' narrow steps (GB10: the b=1 nvf4 gemv
// 2026-09-10, the k-quant W4A8 gemv 2026-09-25).
__device__ __forceinline__ void pd_l2_prefetch_bulk(const void* p, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if ((bytes & 15u) == 0u && bytes != 0u && (((uintptr_t)p) & 15u) == 0u)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
#else
    (void)p; (void)bytes;
#endif
}

// PD_LAST_BLOCK_FOLD - the read side of a last-block-out fold (split-K GEMVs,
// split attention merges, slot combines). The writers each store a partial,
// __threadfence(), then bump a ticket; the block that draws the last ticket
// folds every partial. That reader needs two things the writers' fence does
// not give it: an ACQUIRE fence after the ticket (__threadfence() again -
// without it its partial loads are unordered against the atomic), and loads
// that cannot hit a stale L1 line (__ldcg): L1 is not coherent across SMs, and
// one 128-byte line holds the partials of 16 split-2 rows, so a block whose SM
// cached that line for an earlier row folds another block's PREVIOUS partial.
// The CUDA guide's version of the pattern reads through `volatile` for the
// same reason. Found 2026-09-25 (GB10): Flash-Next greedy decoding with the
// MTP head diverged on ~1 request in 16 (4 in 16 once the host stopped
// stalling between rounds) - a stale hc down partial nudging a low-margin
// token; bisected with PADDOCK_PDL_DENY to the Q8_0 K-split GEMV. Bit-identical
// whenever the old read happened to be fresh.
// The decode GEMVs' row-block prefetch election: on small dies (< 128 SMs,
// the pack's small-die rule - GB10's 48 is where it was measured), and a
// family's pin ("0" off, anything else on) overrides it anywhere. The big
// dies' walks are unmeasured with it.
static inline bool pd_gemv_pf_elect(const char* pin) {
    if (pin != nullptr && pin[0] != '\0') return pin[0] != '0';
    int dev = 0, nsm = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    return nsm > 0 && nsm < 128;
}

// ---- gated-FFN activation  ----------------------------------
// Which nonlinearity the gate half of a GLU FFN runs. Lives here, in the
// first include, because the six kernels that carry one are spread across
// gemm/f32_qkv, gemm/dense_fp4_w8, gemm/f8_lin and moe/block_scale_quant -
// the formula used to be inlined at ~12 sites, which is exactly how a family
// ends up able to serve only one of them.
//
// This is a MODEL CONSTANT, not a knob: gemma4 is GELU (LLM_FFN_GELU),
// muse-glimmer is SiLU (LLM_FFN_SILU + LLM_FFN_PAR), and the loader reads
// which from the file. Template rather than a runtime argument so the two
// instantiations stay separate ABI entries and existing signatures do not
// move (the table's growth rule is append-only).
//
// GELU is ggml_gelu_f32's tanh approximation, constant for constant. SiLU is
// `x / (1 + expf(-x))` - deliberately expf and not __expf, matching both
// ggml's op_silu and this pack's own pd_swiglu_kernel, so every SiLU arm we
// have agrees bit-for-bit with the others and with the reference.
#define PD_ACT_GELU 0
#define PD_ACT_SILU 1

template <int ACT>
__device__ __forceinline__ float pd_glu_act(float g) {
    if (ACT == PD_ACT_SILU) {
        return g / (1.0f + expf(-g));
    }
    return 0.5f * g
           * (1.0f + tanhf(0.79788456080286535587989211986876f * g
                           * (1.0f + 0.044715f * g * g)));
}

// PSS dependent launch for the armed decode-chain kernels. Lives here (first
// include) rather than gemm/f32_qkv.cuh so launchers in elementwise.cuh,
// attn/decode.cuh and moe/*.cuh - all included before f32_qkv - can use it
// (moved here for the laguna chain arming). Falls back to a plain
// launch under PADDOCK_NO_PDL - one env restores pre-cascade behavior - and
// on pre-sm90 devices (PSS-attributed launches would error there).
// Decode-width for the batched RMSNorms. The shipped 1024 was elected against
// a 1536-thread SM (sm_120); B200 has 2048, so the co-residency argument that
// picked it does not transfer. Overridable per die: PADDOCK_NORM_NTH.
// Changing it regroups the reduction -- the sanctioned near-tie class, so a
// default change needs the PPL gate.
static inline uint32_t pd_norm_decode_nth() {
    PD_DEV_STATIC(uint32_t, nth, 0);
    if (nth == 0) {
        const char* e = pd_env("PADDOCK_NORM_NTH");
        long v = e ? atol(e) : 1024;
        if (v != 128 && v != 256 && v != 512 && v != 1024) v = 1024;
        nth = (uint32_t)v;
    }
    return nth;
}

// Wide-branch twin of pd_norm_decode_nth. The rows>=64 arm of every row-per-CTA
// norm/quant launcher hardcodes 256 threads on the theory that a wide grid
// already fills the die. It does not: at gemma-4-31b c32-spec the grid is 128
// CTAs on a 148-SM B200, i.e. One CTA per SM and 8 warps of the 64 the SM can
// hold, which cannot cover HBM latency. Measured: pd_addnorm_e4m3_row at
// 14.99 us (256 thr) vs 7.01 us (1024 thr) at rows=128 - 2.14x - and the
// duration is FLAT across rows 96/124/128, the latency-bound signature. Above
// one CTA per SM the picture inverts (rows=256: 1024 thr costs 12.75 us vs
// 9.35 at 512), so "auto" scales with the grid rather than picking a constant.
// Default stays 256 = shipped behavior. A default flip was tried and
// REVERTED: the numerics verdict stands - wide-nth is a SYSTEMATIC nll
// regression (worse 4/4 wikitext slices, mean +0.085 nats on the bit-exact
// lane), so 256 is the most accurate width. The throughput it buys ships
// only with a numerics-preserving reduction (f64/Kahan accumulators - the
// open route), not by regrouping f32 sums.
// The auto arm is now three-band: the two-band form regressed the
// long-prefill case (512 thr loses to 256 at true
// prefill widths where thousands of CTAs already fill the die):
//   rows <= nsm      -> 1024  (1 CTA/SM latency-bound band: the 2.14x fix)
//   rows <= 2*nsm    ->  512  (measured better than 1024 at rows=256)
//   rows  > 2*nsm    ->  256  (shipped grouping, prefill band unchanged)
// Like pd_norm_decode_nth this regroups the reduction, and the PPL gate
// REFUSED it - PADDOCK_NORM_WIDE_NTH=auto stays opt-in.
static inline uint32_t pd_norm_wide_nth(uint32_t rows) {
    PD_DEV_STATIC(int, mode, -1);                      // -1 unread, 0 fixed, 1 auto
    PD_DEV_STATIC(uint32_t, fixed, 256); PD_DEV_STATIC(uint32_t, nsm, 0);
    if (mode < 0) {
        const char* e = pd_env("PADDOCK_NORM_WIDE_NTH");
        if (e && (e[0] == 'a' || e[0] == 'A')) {
            mode = 1;
            int dev = 0, c = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, dev);
            nsm = c > 0 ? (uint32_t)c : 128u;
        } else {
            mode = 0;
            long v = e ? atol(e) : 256;
            if (v != 128 && v != 256 && v != 512 && v != 1024) v = 256;
            fixed = (uint32_t)v;
        }
        // Engagement proof: an A/B is unreadable until the arm is shown to be
        // taken (a flag that reads "on" is not a route that ran). One line,
        // first call only.
        if (e) fprintf(stderr, "[widenth] mode=%s fixed=%u nsm=%u\n",
                       mode == 1 ? "auto" : "fixed", fixed, nsm);
    }
    if (mode == 0) return fixed;
    return rows <= nsm ? 1024u : (rows <= 2u * nsm ? 512u : 256u);
}

// WIDTH-STABLE twin: for kernels whose sum reductions accumulate in
// f64 (measured: q/rscale BIT-IDENTICAL across nth 256/512/1024,
// f64 tax +0.1% - latency-bound), thread width is no longer a numerics
// choice, so these sites default to the auto 3-band election and take the
// throughput the quality verdict blocked for
// the f32-regroup form. PADDOCK_NORM_WIDE_NTH still overrides both helpers
// (=256 restores the old width everywhere; the f64 accumulate remains).
// Sites migrate here only after their kernel's sums are f64 - an
// unconverted kernel on this helper re-opens the refused regroup.
// ---- double-float sumsq (the same property, without the fp64 rate) --------
//
// An unevaluated hi+lo pair of f32s carries ~48 mantissa bits for a handful of
// f32 ops, where f64 carries 53 at this die's fp64 rate. The property
// actually needed is that the f32 CAST of the sum is the same however the terms
// are grouped across thread widths - and 2^-48 clears the 2^-24 the cast keeps
// by exactly the argument that made f64 (2^-53) safe. Kahan would not do: it
// bounds the error but is not grouping-independent, which is the whole point.
//
// pd_df_add is Knuth's TwoSum, exact for either magnitude ordering, so no
// branch on |a| vs |x|.
struct pd_df { float hi, lo; };

__device__ __forceinline__ void pd_df_add(pd_df& a, float x) {
    float s = a.hi + x;
    float t = s - a.hi;
    a.lo += (a.hi - (s - t)) + (x - t);
    a.hi = s;
}

__device__ __forceinline__ pd_df pd_df_merge(pd_df a, pd_df b) {
    float s = a.hi + b.hi;
    float t = s - a.hi;
    float e = (a.hi - (s - t)) + (b.hi - t);
    pd_df r;
    r.hi = s;
    r.lo = a.lo + b.lo + e;
    return r;
}

// Accumulator election for the converted norm kernels. DF is the default:
// width-invariance at f32 rates. F64 is what shipped first, kept so the
// change can be A/B'd on one binary. F32 is the original form and is
// width-DEPENDENT - a probe only.
#define PD_ACC_F32 0
#define PD_ACC_F64 1
#define PD_ACC_DF  2

// The f64 sumsq is what makes the width election
// numerically free - it is the reason thread width stopped being a numerics
// choice. But fp64 runs at a fraction of f32 on a consumer die, and the cost
// lands in proportion to REDUCTION DEPTH rather than to work, so it hides on a
// wide model whose norm is bandwidth-bound and is exposed on a narrow one.
// Measured on the ASR lanes: the f64 accumulate cost qwen3-asr c1 -6.5% while
// the same change measured a +0.1% tax on 27B text.
//
// This switch exists to MEASURE that split per model class instead of
// inferring it. `PADDOCK_NO_NORM_F64=1` restores the plain f32 accumulate -
// and with it the width-DEPENDENCE, so it is a probe, not a serving
// mode: a run with it set is not width-invariant and must not be used to
// stamp a number that a differently-batched run has to reproduce.
static inline int pd_norm_acc_mode() {
    PD_DEV_STATIC(int, mode, -1);
    if (mode < 0) {
        const char* e = pd_env("PADDOCK_NORM_ACC");
        mode = PD_ACC_DF;
        if (e && e[0]) {
            if (e[0] == 'f' && e[1] == '6') mode = PD_ACC_F64;
            else if (e[0] == 'f' && e[1] == '3') mode = PD_ACC_F32;
        } else if (pd_env("PADDOCK_NO_NORM_F64")) {
            mode = PD_ACC_F32;  // the original probe name, kept working
        }
        fprintf(stderr, "[norm-acc] %s\n",
                mode == PD_ACC_DF ? "df (double-float, width-stable)"
                : mode == PD_ACC_F64 ? "f64 (P63 original)"
                : "f32 (PROBE - width-DEPENDENT, do not stamp numbers with this)");
    }
    return mode;
}

static inline uint32_t pd_norm_wide_nth_ws(uint32_t rows) {
    PD_DEV_STATIC(int, mode, -1);
    PD_DEV_STATIC(uint32_t, fixed, 256); PD_DEV_STATIC(uint32_t, nsm, 0);
    if (mode < 0) {
        const char* e = pd_env("PADDOCK_NORM_WIDE_NTH");
        if (!e || (e[0] == 'a' || e[0] == 'A')) {
            mode = 1;
            int dev = 0, c = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, dev);
            nsm = c > 0 ? (uint32_t)c : 128u;
        } else {
            mode = 0;
            long v = atol(e);
            if (v != 128 && v != 256 && v != 512 && v != 1024) v = 256;
            fixed = (uint32_t)v;
        }
        fprintf(stderr, "[widenth-ws] mode=%s fixed=%u nsm=%u\n",
                mode == 1 ? "auto" : "fixed", fixed, nsm);
    }
    if (mode == 0) return fixed;
    return rows <= nsm ? 1024u : (rows <= 2u * nsm ? 512u : 256u);
}

static inline bool pd_pdl_off() {
    static const bool off = pd_env("PADDOCK_NO_PDL") != nullptr;
    return off;
}
static inline bool pd_pdl_dev_ok() {
    PD_DEV_STATIC(int, ok, -1);
    if (ok < 0) {
        int dev = 0, major = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        ok = major >= 9 ? 1 : 0;
    }
    return ok == 1;
}
// Race bisection instrument: PADDOCK_PDL_DENY=sub1,sub2 launches every kernel
// whose (mangled) name contains one of the substrings plainly. Dev only.
static inline bool pd_pdl_denied(const void* kern) {
    static const char* deny = pd_env("PADDOCK_PDL_DENY");
    if (deny == nullptr || deny[0] == '\0') return false;
    const char* name = nullptr;
    if (cudaFuncGetName(&name, kern) != cudaSuccess || name == nullptr) return false;
    const char* p = deny;
    while (*p) {
        const char* e = p;
        while (*e && *e != ',') ++e;
        const size_t n = (size_t)(e - p);
        if (n > 0) {
            for (const char* h = name; *h; ++h)
                if (strncmp(h, p, n) == 0) return true;
        }
        p = *e ? e + 1 : e;
    }
    return false;
}
template <typename K, typename... Args>
// Args by const reference, not by value: a CUtensorMap argument is 128-aligned
// under /Zc:__cplusplus and MSVC refuses an over-aligned BY-VALUE parameter
// (C2719); the launch expression below still copies it into the kernel's
// PdTmap parameter (tma_desc.cuh).
static inline void pd_pdl_go(K kern, dim3 grid, dim3 block, uint32_t smem,
                             cudaStream_t st, const Args&... args) {
    if (pd_pdl_off() || !pd_pdl_dev_ok() || pd_pdl_denied((const void*)kern)) {
        kern<<<grid, block, smem, st>>>(args...);
        return;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kern, args...);
}

// ---- dependent launches elected on GB10 alone ------------------------------
// Chain kernels that launched plainly, and that launch as programmatic
// dependents where that was measured: on GB10 (cc 12.1) the die sat idle
// ~2 us ahead of a plain launch and under 0.1 us ahead of a dependent one
// (nsys): 0.4 ms of a 20.5 ms token at one stream. Every other
// die keeps the launch and the arm it had - the split-arm law above was
// measured per die, and nobody has timed these kernels elsewhere - so its
// images do not change. Whoever measures there widens pd_pdl_gb10 and the
// image test below, together.
//
// Host half: pd_pdl_go_gb10 is pd_pdl_go where pd_pdl_gb10 holds and a plain
// launch on every other device. Device half, in the cc 12.1 images (sm_121
// and sm_121a): PD_PDL_ARM_GB10 and PD_PDL_WAIT_GB10 are the split arm - the
// wait and no top trigger, as the law asks of a kernel that replaces a plain
// launch - PD_PDL_RELEASE_GB10 its late release, and PD_PDL_AFTER_GB10 the
// laundered read (pd_pdl_after) of a plane a predecessor writes. In every
// other image PD_PDL_ARM_GB10 is the PD_PDL_ARM the kernel had, the others
// nothing, and the pointer the pointer.
//
// The two halves must agree: a dependent launch of an image without the wait
// and the laundered reads would read its predecessor's planes early. So the
// host asks for more than the device's cc: PD_BS_SM121 says that this pack
// carries the cc 12.1 images (build.sh and build.ps1 define it with them),
// and a 12.1 die then runs one of them (pd_dev_bs_sass's note). A pack
// without them keeps GB10 on plain launches, as every other die.
//
// The same two halves keep a launch that GB10 alone elects out of the other
// images: its body is in PD_GB10_OK, and its launcher asks pd_pdl_gb10.
static inline bool pd_pdl_gb10() {
#ifdef PD_BS_SM121
    static const bool v = [] {
        int dev = 0, cma = 0, cmi = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&cma, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&cmi, cudaDevAttrComputeCapabilityMinor, dev);
        return cma == 12 && cmi == 1;
    }();
    return v;
#else
    return false;
#endif
}
template <typename K, typename... Args>
static inline void pd_pdl_go_gb10(K kern, dim3 grid, dim3 block, uint32_t smem,
                                  cudaStream_t st, const Args&... args) {
    if (pd_pdl_gb10()) {
        pd_pdl_go(kern, grid, block, smem, st, args...);
        return;
    }
    kern<<<grid, block, smem, st>>>(args...);
}
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1210)
#define PD_PDL_ARM_GB10() PD_PDL_ARM_WAIT()
#define PD_PDL_WAIT_GB10() PD_PDL_ARM_WAIT()
#define PD_PDL_RELEASE_GB10() PD_PDL_RELEASE()
#define PD_PDL_AFTER_GB10(p) pd_pdl_after(p)
#define PD_GB10_OK 1
#else
// The pointer as written, not an identity function inlined over it: that
// one already renumbered values in five kernel instances of the sm_89
// image, and these images are to compile from the statements they had.
#define PD_PDL_ARM_GB10() PD_PDL_ARM()
#define PD_PDL_WAIT_GB10() do { } while (0)
#define PD_PDL_RELEASE_GB10() do { } while (0)
#define PD_PDL_AFTER_GB10(p) (p)
#define PD_GB10_OK 0
#endif
