// l2_prefetch.cuh - slot 1095: stage weight ranges into L2 ahead of their
// GEMVs, from a stream of its own, while the critical path runs a chain the
// DRAM sits idle under (a decode tick's latency-bound glue). A handful of
// warps issue cp.async.bulk.prefetch.L2 in 64 KB pieces: probed on GB10 that
// a later read of the range then runs at L2 rate (~1.1 TB/s vs ~250 GB/s
// cold), and that the pieces must be large - 4 KB ones from one CTA left the
// plane cold. The kernel lasts about as long as the transfer (a CTA holds
// until its bulk prefetches land), which is why it belongs on a side stream.
// Up to 8 ranges a launch; each is trimmed to whole 16-byte units (starts
// are allocation starts, so aligned).

struct PdPfRanges {
    const char* p[8];
    uint64_t bytes[8];
    uint32_t n;
};

__global__ void __launch_bounds__(32) pd_l2_prefetch_kernel(PdPfRanges r) {
    constexpr uint64_t CH = 65536u;
    const uint64_t t = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    const uint64_t nt = (uint64_t)gridDim.x * blockDim.x;
    uint64_t base = 0;  // chunk index of range i's first piece
    for (uint32_t i = 0; i < r.n; ++i) {
        const uint64_t b = r.bytes[i] & ~(uint64_t)15u;
        const uint64_t pieces = (b + CH - 1u) / CH;
        // this thread's pieces of range i: global piece index = base + k
        uint64_t k = (t + nt - base % nt) % nt;
        for (; k < pieces; k += nt) {
            const uint64_t off = k * CH;
            const uint32_t len = (uint32_t)(b - off < CH ? b - off : CH);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(r.p[i] + off), "r"(len)
                         : "memory");
#endif
        }
        base += pieces;
    }
}

PD_EXPORT
int pd_l2_prefetch(const void* const* ptrs, const uint64_t* bytes, uint32_t n, void* stream) {
    if (n == 0) return 0;
    if (n > 8u || ptrs == nullptr || bytes == nullptr) return cudaErrorInvalidValue;
    PdPfRanges r{};
    for (uint32_t i = 0; i < n; ++i) {
        if (((uintptr_t)ptrs[i]) & 15u) return cudaErrorInvalidValue;
        r.p[i] = (const char*)ptrs[i];
        r.bytes[i] = bytes[i];
    }
    r.n = n;
    // 4 CTAs of a warp: the probe's issue shape (128 threads, one 64 KB
    // piece each per 8 MB)
    pd_l2_prefetch_kernel<<<4, 32, 0, (cudaStream_t)stream>>>(r);
    return pd_launch_status();
}
