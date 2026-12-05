// moe/q8_xm.cuh - the expert-major twins of the token-batched Q8_0 routed
// pair (slots 1050-1051): every routed pair's arithmetic verbatim, each
// expert's rows read once a block.
//
// The token-batched pair (pd_q8_0_moe_gate_up_dp4a / pd_q8_0_moe_down_dp4a,
// moe/q8.cuh) gives every (token, slot) pair its own blocks and streams the
// expert's rows evict-first, so a walk reads each expert once per pair that
// routes to it. It is also the decode tick's kernel, and a speculative
// verify must land on the tick's bits row by row - which is why the verify
// walk keeps that class at every width while the sorted MMA pair (a
// different f32 order) serves wide walks elsewhere. At decode and verify
// widths that is most of a tick: 8 rows route 64 pairs to ~57 distinct
// experts, 16 rows 128 to ~100, 64 rows 512 to ~222.
//
// Here the grid runs over moe_align_bm's sorted blocks: one warp a weight
// row, eight rows a CTA, the row held in registers while the warp walks the
// block's pairs. A warp reproduces the token-batched kernels' float sequence
// exactly:
//   - gate|up (256 threads, one 16-element chunk a thread while in_dim <=
//     4096): lane c of group g is that kernel's thread 32g + c at its only
//     chunk - the same dp4a chain, the same (scale * x_scale) * dot product
//     added to 0.0f, the same shuffle-down tree, and the groups folded in
//     ascending order from 0.0f as its thread 0 folds the warps (the warps
//     past the row's chunks add exact zeros);
//   - down (a warp a pair there already): lane walks base = lane*16, +512, ..
//     accumulating in that order, then the same tree; the topk weight
//     multiplies the warp's sum as that kernel does.
// So every pair's value is the token-batched kernel's to the bit; the bytes
// are the distinct experts'. The down writes per-pair partials and
// pd_moe_slot_combine(_init) folds them in its fixed slot order from 0.0f -
// the token-batched down's own fold. Gate: tests/gpu_moe_q8_xm.rs.
#pragma once

#define PD_XM_ROWS 8u   // weight rows (warps) a CTA

// gate|up + SwiGLU (GELU=false) or GEGLU: grid (ceil(ff / 8), max_blocks),
// 256 threads; G = in_dim / 512 chunk groups (in_dim % 512 == 0, <= 4096).
template <bool GELU, uint32_t G>
__global__ void __launch_bounds__(256) pd_q8_0_moe_gate_up_xm_kernel(
    const int8_t* __restrict__ gate_data, const __half* __restrict__ gate_scale,
    const int8_t* __restrict__ up_data, const __half* __restrict__ up_scale,
    const unsigned int* __restrict__ sorted_row, const unsigned int* __restrict__ sorted_slot,
    const unsigned int* __restrict__ block_expert, const int8_t* __restrict__ xq,
    const float* __restrict__ xs, float* __restrict__ out, uint32_t in_dim, uint32_t ff,
    uint32_t n_active, uint32_t bm) {
    const uint32_t blk = blockIdx.y;
    const uint32_t e = block_expert[blk];
    if (e == PD_MOE_PAD) return;   // block-uniform
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t o = blockIdx.x * PD_XM_ROWS + warp;
    if (o >= ff) return;           // warp-uniform
    const uint32_t n_blocks = in_dim >> 5;
    const size_t r = (size_t)e * ff + o;
    const int8_t* grow = gate_data + r * in_dim;
    const int8_t* urow = up_data + r * in_dim;
    const __half* gsc = gate_scale + r * n_blocks;
    const __half* usc = up_scale + r * n_blocks;
    int4 wg[G], wu[G];
    float sg[G], su[G];
    #pragma unroll
    for (uint32_t g = 0; g < G; ++g) {
        const uint32_t base = (g * 32u + lane) * 16u;
        wg[g] = __ldg(reinterpret_cast<const int4*>(grow + base));
        wu[g] = __ldg(reinterpret_cast<const int4*>(urow + base));
        sg[g] = __half2float(__ldg(gsc + (base >> 5)));
        su[g] = __half2float(__ldg(usc + (base >> 5)));
    }
    for (uint32_t i = 0; i < bm; ++i) {
        const uint32_t p = blk * bm + i;
        const uint32_t b = sorted_row[p];
        if (b == PD_MOE_PAD) continue;   // warp-uniform
        const int8_t* xrow = xq + (size_t)b * in_dim;
        const float* xsc = xs + (size_t)b * n_blocks;
        float vg = 0.0f, vu = 0.0f;
        #pragma unroll
        for (uint32_t g = 0; g < G; ++g) {
            const uint32_t base = (g * 32u + lane) * 16u;
            const float x_s = xsc[base >> 5];
            const int4 xv = *reinterpret_cast<const int4*>(xrow + base);
            float accg = 0.0f, accu = 0.0f;
            int s = __dp4a(wg[g].x, xv.x, 0);
            s = __dp4a(wg[g].y, xv.y, s);
            s = __dp4a(wg[g].z, xv.z, s);
            s = __dp4a(wg[g].w, xv.w, s);
            accg += sg[g] * x_s * (float)s;
            s = __dp4a(wu[g].x, xv.x, 0);
            s = __dp4a(wu[g].y, xv.y, s);
            s = __dp4a(wu[g].z, xv.z, s);
            s = __dp4a(wu[g].w, xv.w, s);
            accu += su[g] * x_s * (float)s;
            for (uint32_t s2 = 16; s2 > 0; s2 >>= 1) {
                accg += __shfl_down_sync(0xffffffffu, accg, s2);
                accu += __shfl_down_sync(0xffffffffu, accu, s2);
            }
            vg += accg;   // lane 0's is the group's sum
            vu += accu;
        }
        if (lane == 0) {
            const float act = GELU
                ? 0.5f * vg * (1.0f + tanhf(0.79788456080286535587989211986876f * vg
                                            * (1.0f + 0.044715f * vg * vg)))
                : (vg / (1.0f + __expf(-vg)));
            out[((size_t)b * n_active + sorted_slot[p]) * ff + o] = act * vu;
        }
    }
}

// down: grid (ceil(embd / 8), max_blocks), 256 threads, one warp a weight row
// walking the block's pairs; G = ff / 512 lane steps (ff % 512 == 0, <= 2048).
// part[(row * n_active + slot) * embd + o] = topk_w * dot.
template <uint32_t G>
__global__ void __launch_bounds__(256) pd_q8_0_moe_down_xm_kernel(
    const int8_t* __restrict__ down_data, const __half* __restrict__ down_scale,
    const unsigned int* __restrict__ sorted_row, const unsigned int* __restrict__ sorted_slot,
    const unsigned int* __restrict__ block_expert, const float* __restrict__ topk_w,
    const int8_t* __restrict__ fq, const float* __restrict__ fs, float* __restrict__ part,
    uint32_t ff, uint32_t embd, uint32_t n_active, uint32_t bm) {
    const uint32_t blk = blockIdx.y;
    const uint32_t e = block_expert[blk];
    if (e == PD_MOE_PAD) return;
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t o = blockIdx.x * PD_XM_ROWS + warp;
    if (o >= embd) return;
    const uint32_t n_blocks = ff >> 5;
    const size_t r = (size_t)e * embd + o;
    const int8_t* row = down_data + r * ff;
    const __half* rsc = down_scale + r * n_blocks;
    int4 w[G];
    float sc[G];
    #pragma unroll
    for (uint32_t g = 0; g < G; ++g) {
        const uint32_t base = lane * 16u + g * 512u;
        w[g] = __ldg(reinterpret_cast<const int4*>(row + base));
        sc[g] = __half2float(__ldg(rsc + (base >> 5)));
    }
    for (uint32_t i = 0; i < bm; ++i) {
        const uint32_t p = blk * bm + i;
        const uint32_t b = sorted_row[p];
        if (b == PD_MOE_PAD) continue;
        const size_t srow = (size_t)b * n_active + sorted_slot[p];
        const int8_t* xrow = fq + srow * ff;
        const float* xsc = fs + srow * n_blocks;
        float acc = 0.0f;
        #pragma unroll
        for (uint32_t g = 0; g < G; ++g) {
            const uint32_t base = lane * 16u + g * 512u;
            const int4 xv = *reinterpret_cast<const int4*>(xrow + base);
            int s = __dp4a(w[g].x, xv.x, 0);
            s = __dp4a(w[g].y, xv.y, s);
            s = __dp4a(w[g].z, xv.z, s);
            s = __dp4a(w[g].w, xv.w, s);
            acc += sc[g] * xsc[base >> 5] * (float)s;
        }
        for (uint32_t s2 = 16; s2 > 0; s2 >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s2);
        if (lane == 0) part[srow * embd + o] = topk_w[srow] * acc;
    }
}

// slot 1050: the expert-major gate|up (`act` 0 SwiGLU, 1 GEGLU) over
// moe_align_bm's blocks of `bm` pairs; out [rows * n_active, ff] exactly as
// pd_q8_0_moe_gate_up_dp4a(_geglu) writes it. in_dim % 512 == 0, <= 4096.
PD_EXPORT
int pd_q8_0_moe_gate_up_xm(const void* gate_data, const void* gate_scale, const void* up_data,
                           const void* up_scale, const void* sorted_row,
                           const void* sorted_slot, const void* block_expert, const void* xq,
                           const void* xs, void* out, uint32_t in_dim, uint32_t ff,
                           uint32_t n_active, uint32_t bm, uint32_t max_blocks, uint32_t act,
                           void* stream) {
    if (ff == 0 || max_blocks == 0) return 0;
    if ((in_dim & 511u) != 0 || in_dim > 4096u || bm == 0) return cudaErrorInvalidValue;
    const dim3 grid((ff + PD_XM_ROWS - 1u) / PD_XM_ROWS, max_blocks);
#define PD_XM_GU(A, GG)                                                                     \
    pd_q8_0_moe_gate_up_xm_kernel<A, GG><<<grid, 256, 0, (cudaStream_t)stream>>>(           \
        (const int8_t*)gate_data, (const __half*)gate_scale, (const int8_t*)up_data,        \
        (const __half*)up_scale, (const unsigned int*)sorted_row,                           \
        (const unsigned int*)sorted_slot, (const unsigned int*)block_expert,                \
        (const int8_t*)xq, (const float*)xs, (float*)out, in_dim, ff, n_active, bm)
#define PD_XM_GU_G(A)                                                                       \
    switch (in_dim >> 9) {                                                                  \
        case 1u: PD_XM_GU(A, 1u); break;                                                    \
        case 2u: PD_XM_GU(A, 2u); break;                                                    \
        case 3u: PD_XM_GU(A, 3u); break;                                                    \
        case 4u: PD_XM_GU(A, 4u); break;                                                    \
        case 5u: PD_XM_GU(A, 5u); break;                                                    \
        case 6u: PD_XM_GU(A, 6u); break;                                                    \
        case 7u: PD_XM_GU(A, 7u); break;                                                    \
        default: PD_XM_GU(A, 8u); break;                                                    \
    }
    if (act) { PD_XM_GU_G(true) } else { PD_XM_GU_G(false) }
#undef PD_XM_GU_G
#undef PD_XM_GU
    return pd_launch_status();
}

// slot 1051: the expert-major down into per-pair partials
// [rows * n_active, embd] (fold with pd_moe_slot_combine(_init)).
// ff % 512 == 0, <= 2048.
PD_EXPORT
int pd_q8_0_moe_down_xm(const void* down_data, const void* down_scale, const void* sorted_row,
                        const void* sorted_slot, const void* block_expert, const void* topk_w,
                        const void* fq, const void* fs, void* part, uint32_t ff, uint32_t embd,
                        uint32_t n_active, uint32_t bm, uint32_t max_blocks, void* stream) {
    if (embd == 0 || max_blocks == 0) return 0;
    if ((ff & 511u) != 0 || ff > 2048u || bm == 0) return cudaErrorInvalidValue;
    const dim3 grid((embd + PD_XM_ROWS - 1u) / PD_XM_ROWS, max_blocks);
#define PD_XM_DN(GG)                                                                        \
    pd_q8_0_moe_down_xm_kernel<GG><<<grid, 256, 0, (cudaStream_t)stream>>>(                 \
        (const int8_t*)down_data, (const __half*)down_scale, (const unsigned int*)sorted_row,\
        (const unsigned int*)sorted_slot, (const unsigned int*)block_expert,                 \
        (const float*)topk_w, (const int8_t*)fq, (const float*)fs, (float*)part, ff, embd,   \
        n_active, bm)
    switch (ff >> 9) {
        case 1u: PD_XM_DN(1u); break;
        case 2u: PD_XM_DN(2u); break;
        case 3u: PD_XM_DN(3u); break;
        default: PD_XM_DN(4u); break;
    }
#undef PD_XM_DN
    return pd_launch_status();
}
