// deltanet/gdp.cuh - Gated DeltaProduct (Mistral 5's linear attention): the
// per-token recurrence over a slot's carried state (slot 1134).
// Textually-included segment of the single pack translation unit (needs
// f32_qkv's pd_launch_status).
//
// Per token t of a head (state S [64 values][128 keys], f32):
//   S <- exp(g_t) S                                  (the decay, once)
//   for j in 0..3: S <- S + beta_tj (v_tj - S k_tj) k_tj^T   (3 delta updates)
//   o_t = S q_t                                      (read after the last)
// q (already x 128^-0.5) and k arrive L2-normalized and bf16-valued (the prep
// pass), v bf16-valued, beta / g f32. This is the sequential form - the
// blocks of a (run, head) walking the run's rows - exact in its own order.
//
// Rows of S evolve independently under the delta rule (each value row only
// reads the keys), so a head's 64 rows split over PD_GDP_VG blocks: grid
// (runs, heads, VG), 64 threads, thread (row = t / 4, part = t % 4) keeps
// S[row][part * 32 .. + 32] in registers. A dot over the 128 keys is four
// 8-deep FMA chains over float4 smem reads, summed (0 + 1) + (2 + 3), then a
// 2-step shuffle over the row's 4 threads.
//
// The tokens stream through a cp.async ring (TT tokens a stage, two stages):
// one wait + one barrier per stage instead of a dependent global load and two
// barriers a token, which is what bound the first cut (3.4 us a token a layer
// at a 32K prompt). TT is 8 for prompt passes and 2 when no run is longer than
// 8 rows (decode ticks, verifies, drafts): the 8-deep ring's 40 KB of shared
// memory held an SM to a few of the 64-thread blocks, and an 8-slot verify's
// 768 blocks then ran in waves (150 us a layer; the 2-deep ring is 10 KB). q and k sit in smem with each 32-key part
// padded to 36 floats so the 4 parts' float4 reads land on distinct banks.

#define PD_GDP_DK 128u
#define PD_GDP_DV 64u
#define PD_GDP_R 3u
#define PD_GDP_H 24u
#define PD_GDP_VG 4u
#define PD_GDP_ROWS (PD_GDP_DV / PD_GDP_VG)   // 16 value rows a block
#define PD_GDP_PART 36u                        // a 32-key part + 4 pad floats
#define PD_GDP_KS (4u * PD_GDP_PART)           // one 128-key vector in smem
// a token's slab: q, 3 k, the block's 3 x 16 v, 3 beta + g
#define PD_GDP_TOK (PD_GDP_KS * (1u + PD_GDP_R) + PD_GDP_R * PD_GDP_ROWS + 4u)

template <uint32_t TT>
__global__ void __launch_bounds__(64) pd_m5_gdp_recur_kernel(
    const float* __restrict__ qkv, uint32_t ch, const float* __restrict__ beta,
    const float* __restrict__ g, float* __restrict__ state, uint64_t slot_stride,
    const uint32_t* __restrict__ run_first, const uint32_t* __restrict__ run_len,
    const uint32_t* __restrict__ run_slot, float* __restrict__ o, float* __restrict__ stash,
    const uint32_t* __restrict__ run_stash, float* __restrict__ cap,
    const uint32_t* __restrict__ run_cap) {
    const uint32_t run = blockIdx.x, h = blockIdx.y, vg = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t lr = tid >> 2, part = tid & 3u;
    const uint32_t vr = vg * PD_GDP_ROWS + lr;
    const uint32_t first = run_first[run], len = run_len[run], slot = run_slot[run];
    float* S = state + slot * slot_stride + ((size_t)h * PD_GDP_DV + vr) * PD_GDP_DK + part * 32u;
    float s[32];
#pragma unroll
    for (uint32_t c = 0; c < 8; ++c) {
        const float4 v4 = reinterpret_cast<const float4*>(S)[c];
        s[4 * c] = v4.x;
        s[4 * c + 1] = v4.y;
        s[4 * c + 2] = v4.z;
        s[4 * c + 3] = v4.w;
    }
    // a verify run lands the state after every row (stash[base + t], same
    // layout as one slot's state) - a rejected tail rolls back by one copy.
    // A running pointer, one state forward a token: nvcc 13.3 folded the
    // indexed form `stash + (base + t) * state` into the token slab's shared
    // address walk and stored to garbage (GB10, 2026-12-25)
    const uint32_t sb = (stash != nullptr && run_stash != nullptr) ? run_stash[run] : 0xffffffffu;
    float* sst = sb == 0xffffffffu
                     ? nullptr
                     : stash + (size_t)sb * (PD_GDP_H * PD_GDP_DV * PD_GDP_DK) +
                           ((size_t)h * PD_GDP_DV + vr) * PD_GDP_DK + part * 32u;

    // a prefix checkpoint: the state after row `cap row` lands in checkpoint
    // `idx` (run_cap = row << 12 | idx), the pointer fixed here (see above)
    const uint32_t rc = (cap != nullptr && run_cap != nullptr) ? run_cap[run] : 0xffffffffu;
    const uint32_t cap_row = rc == 0xffffffffu ? 0xffffffffu : rc >> 12;
    float* cdst = rc == 0xffffffffu
                      ? nullptr
                      : cap + (size_t)(rc & 0xfffu) * (PD_GDP_H * PD_GDP_DV * PD_GDP_DK) +
                            ((size_t)h * PD_GDP_DV + vr) * PD_GDP_DK + part * 32u;

    __shared__ __align__(16) float ring[2][TT][PD_GDP_TOK];
    const uint32_t qoff = h * PD_GDP_DK;
    const uint32_t koff = PD_GDP_H * PD_GDP_DK + h * PD_GDP_R * PD_GDP_DK;
    const uint32_t voff = PD_GDP_H * PD_GDP_DK * (1u + PD_GDP_R) + h * PD_GDP_R * PD_GDP_DV +
                          vg * PD_GDP_ROWS;
    // stage tokens [t0, t0 + TT) of the run into ring[b]
    auto load = [&](uint32_t b, uint32_t t0) {
        const uint32_t nt = min(TT, len - t0);
        // q + 3 k: 4 vectors x 32 chunks of 16 B a token
        for (uint32_t u = tid; u < nt * 128u; u += 64u) {
            const uint32_t tt = u >> 7, c = u & 127u;
            const uint32_t vec = c >> 5, cc = c & 31u;   // vector, chunk in it
            const float* src = qkv + (size_t)(first + t0 + tt) * ch +
                               (vec == 0 ? qoff : koff + (vec - 1u) * PD_GDP_DK) + cc * 4u;
            float* dst = &ring[b][tt][vec * PD_GDP_KS + (cc >> 3) * PD_GDP_PART + (cc & 7u) * 4u];
            const unsigned sm = (unsigned)__cvta_generic_to_shared(dst);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sm), "l"(src));
        }
        // the block's v slice: 3 x 16 floats = 12 chunks a token
        for (uint32_t u = tid; u < nt * 12u; u += 64u) {
            const uint32_t tt = u / 12u, c = u % 12u;
            const float* src = qkv + (size_t)(first + t0 + tt) * ch + voff +
                               (c >> 2) * PD_GDP_DV + (c & 3u) * 4u;
            float* dst = &ring[b][tt][PD_GDP_KS * 4u + c * 4u];
            const unsigned sm = (unsigned)__cvta_generic_to_shared(dst);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sm), "l"(src));
        }
        // beta x 3 and g: 4-byte copies
        for (uint32_t u = tid; u < nt * 4u; u += 64u) {
            const uint32_t tt = u >> 2, c = u & 3u;
            const size_t r = first + t0 + tt;
            const float* src = c < PD_GDP_R ? beta + r * (PD_GDP_H * PD_GDP_R) + h * PD_GDP_R + c
                                            : g + r * PD_GDP_H + h;
            float* dst = &ring[b][tt][PD_GDP_KS * 4u + PD_GDP_R * PD_GDP_ROWS + c];
            const unsigned sm = (unsigned)__cvta_generic_to_shared(dst);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(sm), "l"(src));
        }
        asm volatile("cp.async.commit_group;");
    };
    const uint32_t nst = (len + TT - 1u) / TT;
    if (nst > 0) load(0, 0);
    for (uint32_t st = 0; st < nst; ++st) {
        if (st + 1u < nst) {
            load((st + 1u) & 1u, (st + 1u) * TT);
            asm volatile("cp.async.wait_group 1;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();
        const uint32_t b = st & 1u;
        const uint32_t nt = min(TT, len - st * TT);
        for (uint32_t tt = 0; tt < nt; ++tt) {
            const float* tok = ring[b][tt];
            const float* sv = tok + PD_GDP_KS * 4u;
            const float* sb = sv + PD_GDP_R * PD_GDP_ROWS;
            const float dec = expf(sb[PD_GDP_R]);
#pragma unroll
            for (uint32_t i = 0; i < 32; ++i) s[i] *= dec;
#pragma unroll
            for (uint32_t j = 0; j < PD_GDP_R; ++j) {
                const float4* kj = reinterpret_cast<const float4*>(tok + (1u + j) * PD_GDP_KS + part * PD_GDP_PART);
                float4 kr[8];
#pragma unroll
                for (uint32_t c = 0; c < 8; ++c) kr[c] = kj[c];
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
                for (uint32_t c = 0; c < 8; ++c) {
                    d0 = fmaf(s[4 * c], kr[c].x, d0);
                    d1 = fmaf(s[4 * c + 1], kr[c].y, d1);
                    d2 = fmaf(s[4 * c + 2], kr[c].z, d2);
                    d3 = fmaf(s[4 * c + 3], kr[c].w, d3);
                }
                float d = (d0 + d1) + (d2 + d3);
                d += __shfl_xor_sync(0xffffffffu, d, 1);
                d += __shfl_xor_sync(0xffffffffu, d, 2);
                const float delta = sb[j] * (sv[j * PD_GDP_ROWS + lr] - d);
#pragma unroll
                for (uint32_t c = 0; c < 8; ++c) {
                    s[4 * c] = fmaf(delta, kr[c].x, s[4 * c]);
                    s[4 * c + 1] = fmaf(delta, kr[c].y, s[4 * c + 1]);
                    s[4 * c + 2] = fmaf(delta, kr[c].z, s[4 * c + 2]);
                    s[4 * c + 3] = fmaf(delta, kr[c].w, s[4 * c + 3]);
                }
            }
            const float4* qq = reinterpret_cast<const float4*>(tok + part * PD_GDP_PART);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (uint32_t c = 0; c < 8; ++c) {
                const float4 q4 = qq[c];
                d0 = fmaf(s[4 * c], q4.x, d0);
                d1 = fmaf(s[4 * c + 1], q4.y, d1);
                d2 = fmaf(s[4 * c + 2], q4.z, d2);
                d3 = fmaf(s[4 * c + 3], q4.w, d3);
            }
            float d = (d0 + d1) + (d2 + d3);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            if (part == 0)
                o[(size_t)(first + st * TT + tt) * (PD_GDP_H * PD_GDP_DV) + h * PD_GDP_DV + vr] =
                    __bfloat162float(__float2bfloat16(d));
            if (cdst != nullptr && st * TT + tt == cap_row) {
                float4* dst = reinterpret_cast<float4*>(cdst);
#pragma unroll
                for (uint32_t c = 0; c < 8; ++c)
                    dst[c] = make_float4(s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]);
            }
            // the run's last row needs no stash: its state is the slot's own
            if (sst != nullptr && st * TT + tt + 1u < len) {
                float4* dst = reinterpret_cast<float4*>(sst);
#pragma unroll
                for (uint32_t c = 0; c < 8; ++c)
                    dst[c] = make_float4(s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]);
                sst += PD_GDP_H * PD_GDP_DV * PD_GDP_DK;
            }
        }
        // the stage is consumed before the next iteration's load overwrites it
        __syncthreads();
    }
#pragma unroll
    for (uint32_t c = 0; c < 8; ++c)
        reinterpret_cast<float4*>(S)[c] = make_float4(s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]);
}

PD_EXPORT int pd_m5_gdp_recur(const void* qkv, uint32_t ch, const void* beta, const void* g,
                              void* state, uint64_t slot_stride, const void* run_first,
                              const void* run_len, const void* run_slot, void* o, uint32_t runs,
                              void* stash, const void* run_stash, void* cap, const void* run_cap,
                              uint32_t max_len, void* stream) {
    if (runs == 0) return 0;
    const dim3 grid(runs, PD_GDP_H, PD_GDP_VG);
    if (max_len <= 8u)
        pd_m5_gdp_recur_kernel<2u><<<grid, 64, 0, (cudaStream_t)stream>>>(
            (const float*)qkv, ch, (const float*)beta, (const float*)g, (float*)state, slot_stride,
            (const uint32_t*)run_first, (const uint32_t*)run_len, (const uint32_t*)run_slot,
            (float*)o, (float*)stash, (const uint32_t*)run_stash, (float*)cap,
            (const uint32_t*)run_cap);
    else
        pd_m5_gdp_recur_kernel<8u><<<grid, 64, 0, (cudaStream_t)stream>>>(
            (const float*)qkv, ch, (const float*)beta, (const float*)g, (float*)state, slot_stride,
            (const uint32_t*)run_first, (const uint32_t*)run_len, (const uint32_t*)run_slot,
            (float*)o, (float*)stash, (const uint32_t*)run_stash, (float*)cap,
            (const uint32_t*)run_cap);
    return pd_launch_status();
}
