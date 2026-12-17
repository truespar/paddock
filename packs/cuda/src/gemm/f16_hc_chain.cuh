// gemm/f16_hc_chain.cuh - a prompt walk's hyper-connection chain as one
// launch, its rows a pipeline through the L2 (slots 1199, 1200 and 1214).
// Textually-included segment of the single pack translation unit.
// Not standalone-compilable: include order is defined by ../pack.cu.
//
// Include after qwen4exp.cuh (pd_q4x_sig, PdH), gemm/f16_dense.cuh (the f16
// product, the copies with a word about their lines), quant/e2m1.cuh (the NVFP4
// landing) and gemm/s8_rows.cuh (the s8 one).
//
// What stands between two blocks of a prompt walk:
//
//   combine  h[r][s] += 2 sig(inj[r][s] / 4) out[r], the block's output into
//            the four streams of the f16 state (16 KB a row of Qwen4's 2048);
//            where no block came before, as at a walk's first mix, nothing
//   norm     n[r][s] = h[r][s] rn[r][s] (1 + w[s]), rn its 1/rms
//   down     256 low-rank rows over the four normalized streams, the scale and
//            the silu; four more are the next combine's logits
//   up, mix  a gate a (stream, channel) off the low-rank rows, and the mean of
//            the four normalized streams they weigh: the next block's input
//
// One pass a line, each goes over the state, or over a normalized copy of it,
// at the memory bus's rate. Two things spare them that:
//
// Nothing normalized is stored. 1 + w is a factor of the plane's columns,
// folded into the down at load, and rn one of a (row, stream): the down runs
// over the state itself and weighs each stream's sum afterwards, and the mix
// makes the values it weighs out of the state it reads.
//
// And the rest goes through the L2. The walk is cut into groups of 128 rows,
// and each group goes through three kinds of task, close enough behind one
// another that what one leaves the next finds there:
//
//   down  a slab of one stream (1024 channels): the combine in the product's
//         loader - each value updated, rounded and stored as it is staged -
//         and the 256 low-rank sums and the inject's 4 over it, the squares
//         beside them.
//   fold  32 rows: the streams' 1/rms off the squares, the slabs' sums weighed
//         by them, the silu: the low-rank rows and the next inject logits.
//   up    32 hidden dims: the gates off the low-rank rows and the mix of the
//         four streams, read out of the L2.
//
// So the state is read from memory once and written once. For that the planes
// (8.5 MB, every group reads them whole) and three groups on their way have to
// stay in the L2, beside whatever the launch before left there: the planes'
// lines are asked to leave it last, the state's first once its mix has them.
//
// Mixed rows in eight bits (slot 1214) want a stretch's largest value first, so
// they are made of a group's halves by the last of its up tasks. Those lie in
// the L2 still, and as nothing else reads them they never go to memory.
//
// The launch is a block a SM, each taking task after task by ticket (an atomic
// counter) until none is left, or, beside a decode lane, for `stay` tasks
// (lanes.cuh): then another block has its SM. A task only waits for tasks with
// lower tickets, which some running block holds or has finished: the waits
// cannot deadlock, whatever order the device starts blocks in and however many
// of them run. The counters are left as they were found, all zero, so a
// captured launch replays.
//
// A row's values are sums over its own state alone, in an order the launch's
// shape has no part in: k ascending inside a slab, the slabs ascending (KS a
// stream is part of the sum). So a row has the same bits alone, in a walk of
// 8192 and wherever in it. The state and the 1/rms are slot 1067's bit for
// bit. The rest is not the passes' bits: their sums in another order, over the
// up's f16 twin and a down that is the checkpoint's times 1 + w, rounded to f16
// at load, and the mix's gates by pd_q4x_sig_approx.

struct PdHcc {
    static constexpr uint32_t NTH = 512u;          // threads a block, a block a SM
    static constexpr uint32_t HC = 4u, LR = 256u;  // streams, low-rank rows
    // a product's K a step, bytes of a staged row of it
    static constexpr uint32_t KC = 32u, RB = 64u;
    static constexpr uint32_t UR = 128u;              // rows a group
    static constexpr uint32_t KS = 2u;                // slabs a stream
    static constexpr uint32_t ND = HC * KS;           // down tasks a group
    static constexpr uint32_t NF = 4u, FR = UR / NF;  // fold tasks a group, rows each
    // permuted up rows an up task: 32 hidden dims of 4 streams
    static constexpr uint32_t UM = 128u;
    static constexpr uint32_t SQ = 128u;  // channels a square sum (the combine's tree)
    // steps ahead the down asks memory for the state's lines
    static constexpr uint32_t PF = 3u;
    // shared bytes: the down's stages (256 low-rank and 4 inject rows, 128 of
    // the state), the up's (128 + 128), its rows' 1/rms and their state
    static constexpr uint32_t D_ST = 4u, D_I = LR * RB, D_B = D_I + HC * RB,
                              D_STAGE = D_B + UR * RB;
    static constexpr uint32_t U_ST = 4u, U_B = UM * RB, U_STAGE = U_B + UR * RB,
                              U_NS = U_ST * U_STAGE;
    static constexpr uint32_t U_H = U_NS + UR * 16u, D_END = D_ST * D_STAGE,
                              U_END = U_H + UR * HC * (UM / HC) * 2u;
    static constexpr uint32_t SMEM = (D_END > U_END ? D_END : U_END) + 16u;
    // the control words: the ticket and the blocks that have left, then four a
    // group (down, fold and up tasks finished), then one a ring slot of the
    // partial sums' scratch (groups folded in it)
    static constexpr uint32_t CTL_HEAD = 4u, CTL_GROUP = 4u, CTL_LEFT = 1u;
    // floats a row of that scratch: the slabs' sums, their injects, the squares
    __host__ __device__ static constexpr uint32_t part_row(uint32_t hidden) {
        return ND * LR + ND * HC + HC * (hidden / SQ);
    }
};

// What every task reads: the walk's planes (see slot 1199)
struct PdHccArgs {
    __half* h;           // [n][4][hidden] the state, updated in place
    const void* out;     // [n][hidden] the block's output, f32 (or f16: OUT16; null: none)
    const float* inj;    // [n][4] the inject logits of the mix before the block
    const float* nw;     // [4][hidden] the grouped norm's weight
    const __half* down;  // [256 + 4][4 * hidden] f16, the norm weight in its columns
    const __half* up;    // [4 * hidden][256] f16 in pd_bf16_hcmix_permute's order
    float* ns;           // [n][4] 1/rms
    float* part;         // [ring * 128] rows of part_row floats (scratch)
    __half* m16;         // [n][256] the low-rank rows
    float* inj_out;      // [n][4] this mix's inject logits (may be `inj`)
    float* bi;           // [n][hidden] the mixed output, f32 (null: not landed)
    __half* bi16;        // ...f16 (null: not landed)
    // ...and quantized to NVFP4: [n][hidden / 2] codes, [n][hidden / 16] scales
    // (null)
    unsigned char *q4, *qs;
    // those against the static scale gs (slot 971), 0 a block's own
    // (pd_quantize_nvf4)
    float gs;
    // ...and in s8, slot 1212's bytes of bi16's rows: [n][hidden] codes, [hidden
    // / 256][n to a whole 16] units (null). Then bi16 and m16 are scratch
    unsigned char* x8;
    signed char* xe;
    uint32_t* ctl;  // the counters: all zero between launches
    float eps;
    uint32_t n, hidden;
    // groups the down is ahead of the up, of the fold; groups the scratch holds
    uint32_t ahead, fold, ring;
    uint32_t stay, sms;  // pd_lane_quota's
};

// Tasks in ticket order. Step j holds the down tasks of group j, the folds of
// group j - fold and the up tasks of group j - ahead, those that exist.
struct PdHccTask {
    uint32_t kind, grp, sub;  // 0 down, 1 fold, 2 up
};
__host__ __device__ __forceinline__ PdHccTask pd_hcc_task(uint32_t t, uint32_t g, uint32_t l,
                                                          uint32_t f, uint32_t nu) {
    constexpr uint32_t ND = PdHcc::ND, NF = PdHcc::NF;
    l = l < g ? l : g;
    f = f < l ? f : l;
    uint32_t j, s;
    if (t < f * ND) return {0u, t / ND, t % ND};
    t -= f * ND;
    if (t < (l - f) * (ND + NF)) {
        j = f + t / (ND + NF);
        s = t % (ND + NF);
        return s < ND ? PdHccTask{0u, j, s} : PdHccTask{1u, j - f, s - ND};
    }
    t -= (l - f) * (ND + NF);
    if (t < (g - l) * (ND + NF + nu)) {
        j = l + t / (ND + NF + nu);
        s = t % (ND + NF + nu);
        return s < ND        ? PdHccTask{0u, j, s}
               : s < ND + NF ? PdHccTask{1u, j - f, s - ND}
                             : PdHccTask{2u, j - l, s - ND - NF};
    }
    t -= (g - l) * (ND + NF + nu);
    if (t < f * (NF + nu)) {
        j = g + t / (NF + nu);
        s = t % (NF + nu);
        return s < NF ? PdHccTask{1u, j - f, s} : PdHccTask{2u, j - l, s - NF};
    }
    t -= f * (NF + nu);
    return {2u, g + f - l + t / nu, t % nu};
}

#if PD_MMA_OK
// Thread 0 waits until a counter reads `want`; what its writers stored before
// they counted is every thread's to read afterwards.
__device__ __forceinline__ void pd_hcc_wait(const uint32_t* p, uint32_t want) {
    if (threadIdx.x == 0) {
        uint32_t v;
        do {
            asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
        } while (v != want);
    }
    __threadfence();
    __syncthreads();
}
// ...and counts itself once the block's writes are out; the count before
__device__ __forceinline__ uint32_t pd_hcc_done(uint32_t* p) {
    __threadfence();
    __syncthreads();
    return threadIdx.x == 0 ? atomicAdd(p, 1u) : 0u;
}
// shared offset of 8-channel piece `p` (0 .. 3) of staged row `r`: the pieces
// of a pair of rows turned by one, so an ldmatrix's eight rows lie on distinct
// banks with no pad between rows (pd_f16_sidx<32, true>'s order, in bytes)
__device__ __forceinline__ uint32_t pd_hcc_at(uint32_t r, uint32_t p) {
    return r * PdHcc::RB + ((p ^ ((r >> 1) & 3u)) << 4);
}

// One slab of one stream of a group's rows.
template <bool OUT16>
__device__ __forceinline__ void pd_hcc_down(const PdHccArgs& a, unsigned char* sh, uint32_t grp,
                                            uint32_t sub) {
    using Z = PdHcc;
    constexpr uint32_t KC = Z::KC, LR = Z::LR, NTH = Z::NTH, ST = Z::D_ST, HC = Z::HC, ND = Z::ND;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t H = a.hidden, K = H / Z::KS, nc = K / KC, r0 = grp * Z::UR;
    const uint32_t s = sub / Z::KS, k0 = (sub % Z::KS) * K;
    const uint32_t groups = (a.n + Z::UR - 1u) / Z::UR, slot = grp % a.ring;
    // the scratch slot's last group has folded
    pd_hcc_wait(a.ctl + Z::CTL_HEAD + groups * Z::CTL_GROUP + slot, grp / a.ring);
    float* const part = a.part + (size_t)slot * Z::UR * Z::part_row(H);
    float* const p_inj = part + (size_t)Z::UR * ND * LR;
    float* const p_sq = p_inj + Z::UR * ND * HC;
    // the thread's eight channels of a step: row `row`, piece q
    const uint32_t row = tid >> 2, q = tid & 3u, R = r0 + row;
    const bool ok = R < a.n;
    const uint32_t Rk = ok ? R : r0;
    // (no block: the state stands, and the logits are this mix's to write)
    const bool add = a.out != nullptr;
    const float wgt = add ? 2.0f * pd_q4x_sig(a.inj[(size_t)Rk * HC + s] / (float)HC) : 0.0f;
    __half* const hp = a.h + ((size_t)Rk * HC + s) * H + k0 + q * 8u;
    const size_t op = (size_t)Rk * H + k0 + q * 8u;
    const __half* const wp = a.down + (size_t)s * H + k0;
    const uint64_t keep = pd_l2_keep();
    auto stage = [&](uint32_t c) {
        if (c < nc) {
            unsigned char* const buf = sh + (c % ST) * Z::D_STAGE;
            #pragma unroll
            for (uint32_t u = tid; u < LR * 4u; u += NTH)
                pd_f16_cpa16_l2(buf + pd_hcc_at(u >> 2, u & 3u),
                                wp + (size_t)(u >> 2) * (HC * H) + c * KC + (u & 3u) * 8u, true,
                                keep);
            if (tid < HC * 4u)
                pd_f16_cpa16_l2(buf + Z::D_I + pd_hcc_at(row, q),
                                wp + (size_t)(LR + row) * (HC * H) + c * KC + q * 8u, true, keep);
        }
        pd_f16_cpa_commit();
    };
    // a later step's lines of the state and the output, asked of memory
    auto ahead = [&](uint32_t c) {
        if (c < nc && ok) {
            if ((q & 1u) == 0u) asm volatile("prefetch.global.L2 [%0];" ::"l"(hp + c * KC));
            if (!add) return;
            if (!OUT16)
                asm volatile("prefetch.global.L2 [%0];" ::"l"((const float*)a.out + op + c * KC));
            else if ((q & 1u) != 0u)
                asm volatile("prefetch.global.L2 [%0];" ::"l"((const __half*)a.out + op + c * KC));
        }
    };
    uint4 hv, o16 = {};
    float4 o0 = {}, o1 = {};
    auto fetch = [&](uint32_t c) {
        hv = *reinterpret_cast<const uint4*>(hp + c * KC);
        if (!add) return;
        if (OUT16) {
            o16 = *reinterpret_cast<const uint4*>((const __half*)a.out + op + c * KC);
        } else {
            o0 = *reinterpret_cast<const float4*>((const float*)a.out + op + c * KC);
            o1 = *reinterpret_cast<const float4*>((const float*)a.out + op + c * KC + 4u);
        }
    };
    #pragma unroll
    for (uint32_t c = 1; c <= Z::PF; ++c) ahead(c);
    #pragma unroll
    for (uint32_t c = 0; c + 1u < ST; ++c) stage(c);
    fetch(0u);
    // a warp: 64 low-rank rows of 32 rows of the walk, and the inject of eight
    const uint32_t wm = (warp & 3u) * 64u, wn = (warp >> 2) * 32u, g = lane >> 2,
                   t2 = (lane & 3u) * 2u;
    float acc[4][4][4] = {}, ia[4] = {};
    float e0 = 0.0f, e1 = 0.0f, f0 = 0.0f, f1 = 0.0f;
    // the combine of a step: the stored (rounded) value is what every sum sees
    auto combine = [&](uint32_t c) {
        float4 x = PdH<__half>::ld4(reinterpret_cast<const __half*>(&hv), 0u);
        float4 y = PdH<__half>::ld4(reinterpret_cast<const __half*>(&hv), 4u);
        if (OUT16) {
            o0 = PdH<__half>::ld4(reinterpret_cast<const __half*>(&o16), 0u);
            o1 = PdH<__half>::ld4(reinterpret_cast<const __half*>(&o16), 4u);
        }
        x.x += o0.x * wgt;
        x.y += o0.y * wgt;
        x.z += o0.z * wgt;
        x.w += o0.w * wgt;
        y.x += o1.x * wgt;
        y.y += o1.y * wgt;
        y.z += o1.z * wgt;
        y.w += o1.w * wgt;
        uint4 u;
        PdH<__half>::st4(reinterpret_cast<__half*>(&u), 0u, x);
        PdH<__half>::st4(reinterpret_cast<__half*>(&u), 4u, y);
        if (!ok) u = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(sh + (c % ST) * Z::D_STAGE + Z::D_B + pd_hcc_at(row, q)) = u;
        if (ok && add) *reinterpret_cast<uint4*>(hp + c * KC) = u;
        x = PdH<__half>::ld4(reinterpret_cast<const __half*>(&u), 0u);
        y = PdH<__half>::ld4(reinterpret_cast<const __half*>(&u), 4u);
        // the combine's own tree over 128 channels, its lanes 8j + 2q and the
        // next here: i + 16 first (two steps on), then 8 (the next), 4, 2, 1
        const float a0 = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
        const float a1 = y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w;
        if ((c & 3u) == 0u) {
            e0 = a0;
            e1 = a1;
        } else if ((c & 3u) == 1u) {
            f0 = a0;
            f1 = a1;
        } else if ((c & 3u) == 2u) {
            e0 += a0;
            e1 += a1;
        } else {
            f0 += a0;
            f1 += a1;
            e0 += f0;
            e1 += f1;
            e0 += __shfl_down_sync(0xffffffffu, e0, 2);
            e1 += __shfl_down_sync(0xffffffffu, e1, 2);
            e0 += __shfl_down_sync(0xffffffffu, e0, 1);
            e1 += __shfl_down_sync(0xffffffffu, e1, 1);
            if (q == 0u)
                p_sq[(size_t)row * HC * (H / Z::SQ) + (s * H + k0) / Z::SQ + (c >> 2)] = e0 + e1;
        }
        if (c + 1u < nc) fetch(c + 1u);
    };
    auto product = [&](uint32_t c) {
        unsigned char* const buf = sh + (c % ST) * Z::D_STAGE;
        #pragma unroll
        for (uint32_t sk = 0; sk < KC / 16u; ++sk) {
            uint32_t fa[4], fb[4][2];
            #pragma unroll
            for (uint32_t cg = 0; cg < 4u; cg += 2u)
                pd_f16_ldm_x4(buf + Z::D_B +
                                  pd_hcc_at(wn + cg * 8u + (lane >> 4) * 8u + (lane & 7u),
                                            sk * 2u + ((lane >> 3) & 1u)),
                              fb[cg][0], fb[cg][1], fb[cg + 1u][0], fb[cg + 1u][1]);
            #pragma unroll
            for (uint32_t rg = 0; rg < 4u; ++rg) {
                pd_f16_ldm_x4(buf + pd_hcc_at(wm + rg * 16u + (lane & 15u), sk * 2u + (lane >> 4)),
                              fa[0], fa[1], fa[2], fa[3]);
                #pragma unroll
                for (uint32_t cg = 0; cg < 4u; ++cg) pd_f16_mma(acc[rg][cg], fa, fb[cg]);
            }
            // the four inject rows, four times over in the sixteen: a warp of
            // the four that share these rows takes eight of them
            pd_f16_ldm_x4(buf + Z::D_I + pd_hcc_at(lane & 3u, sk * 2u + (lane >> 4)), fa[0], fa[1],
                          fa[2], fa[3]);
            const uint32_t w4 = warp & 3u;
            uint32_t fi[2] = {w4 == 0u   ? fb[0][0]
                              : w4 == 1u ? fb[1][0]
                              : w4 == 2u ? fb[2][0]
                                         : fb[3][0],
                              w4 == 0u   ? fb[0][1]
                              : w4 == 1u ? fb[1][1]
                              : w4 == 2u ? fb[2][1]
                                         : fb[3][1]};
            pd_f16_mma(ia, fa, fi);
        }
    };
    // a step's product and the next one's combine, in either order: half the
    // warps of each quarter SM are on the tensor cores while the others add
    const bool first = ((warp >> 2) & 1u) != 0u;
    combine(0u);
    #pragma unroll 1
    for (uint32_t c = 0; c < nc; ++c) {
        pd_f16_cpa_waitN<(int)ST - 2>();
        __syncthreads();
        stage(c + ST - 1u);
        ahead(c + 1u + Z::PF);
        if (first && c + 1u < nc) combine(c + 1u);
        product(c);
        if (!first && c + 1u < nc) combine(c + 1u);
    }
    #pragma unroll
    for (uint32_t cg = 0; cg < 4u; ++cg)
        #pragma unroll
        for (uint32_t e = 0; e < 2u; ++e) {
            float* const p = part + ((size_t)(wn + cg * 8u + t2 + e) * ND + sub) * LR + wm + g;
            #pragma unroll
            for (uint32_t rg = 0; rg < 4u; ++rg) {
                p[rg * 16u] = acc[rg][cg][e];
                p[rg * 16u + 8u] = acc[rg][cg][e + 2u];
            }
        }
    if (g < HC)
        #pragma unroll
        for (uint32_t e = 0; e < 2u; ++e)
            p_inj[((wn + (warp & 3u) * 8u + t2 + e) * ND + sub) * HC + g] = ia[e];
    pd_hcc_done(a.ctl + Z::CTL_HEAD + grp * Z::CTL_GROUP);
}

// 32 of a group's rows: their 1/rms, low-rank rows and inject logits.
__device__ __forceinline__ void pd_hcc_fold(const PdHccArgs& a, unsigned char* sh, uint32_t grp,
                                            uint32_t sub) {
    using Z = PdHcc;
    constexpr uint32_t LR = Z::LR, HC = Z::HC, ND = Z::ND, KS = Z::KS, FR = Z::FR;
    const uint32_t tid = threadIdx.x, H = a.hidden, groups = (a.n + Z::UR - 1u) / Z::UR,
                   slot = grp % a.ring;
    uint32_t* const c_grp = a.ctl + Z::CTL_HEAD + grp * Z::CTL_GROUP;
    pd_hcc_wait(c_grp, ND);
    const float* const part = a.part + (size_t)slot * Z::UR * Z::part_row(H);
    const float* const p_inj = part + (size_t)Z::UR * ND * LR;
    const float* const p_sq = p_inj + Z::UR * ND * HC;
    const uint32_t f0 = sub * FR, r0 = grp * Z::UR;
    float* const inv = reinterpret_cast<float*>(sh);
    if (tid < FR * HC) {
        const uint32_t row = f0 + tid / HC, s = tid % HC, nq = H / Z::SQ;
        const float4* const p = reinterpret_cast<const float4*>(p_sq + ((size_t)row * HC + s) * nq);
        float t = 0.0f;
        for (uint32_t i = 0; i < nq / 4u; ++i) {
            const float4 v = p[i];
            t += v.x;
            t += v.y;
            t += v.z;
            t += v.w;
        }
        const float v = 1.0f / sqrtf(t / (float)H + a.eps);
        inv[tid] = v;
        if (r0 + row < a.n) a.ns[(size_t)(r0 + row) * HC + s] = v;
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t i = tid; i < FR * (LR / 4u); i += Z::NTH) {
        const uint32_t row = i / (LR / 4u), m = (i % (LR / 4u)) * 4u, R = r0 + f0 + row;
        const float4 w = reinterpret_cast<const float4*>(inv)[row];
        float4 v = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t z = 0; z < ND; ++z) {
            const float4 p =
                *reinterpret_cast<const float4*>(part + ((size_t)(f0 + row) * ND + z) * LR + m);
            const float ws = (&w.x)[z / KS];
            v.x = __fmaf_rn(ws, p.x, v.x);
            v.y = __fmaf_rn(ws, p.y, v.y);
            v.z = __fmaf_rn(ws, p.z, v.z);
            v.w = __fmaf_rn(ws, p.w, v.w);
        }
        // the scale and the silu, as pd_q4x_scale_silu
        #pragma unroll
        for (uint32_t e = 0; e < 4u; ++e) {
            const float y = (&v.x)[e] * (1.0f / (float)HC);
            (&v.x)[e] = y * pd_q4x_sig(y);
        }
        const __half2 lo = __floats2half2_rn(v.x, v.y), hi = __floats2half2_rn(v.z, v.w);
        if (R < a.n)
            *reinterpret_cast<uint2*>(a.m16 + (size_t)R * LR + m) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    }
    if (tid < FR && r0 + f0 + tid < a.n) {
        const float4 w = reinterpret_cast<const float4*>(inv)[tid];
        float4 v = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t z = 0; z < ND; ++z) {
            const float4 p = reinterpret_cast<const float4*>(p_inj)[(f0 + tid) * ND + z];
            const float ws = (&w.x)[z / KS];
            v.x = __fmaf_rn(ws, p.x, v.x);
            v.y = __fmaf_rn(ws, p.y, v.y);
            v.z = __fmaf_rn(ws, p.z, v.z);
            v.w = __fmaf_rn(ws, p.w, v.w);
        }
        *reinterpret_cast<float4*>(a.inj_out + (size_t)(r0 + f0 + tid) * HC) = v;
    }
    if (pd_hcc_done(c_grp + 1u) == Z::NF - 1u && tid == 0u) {
        // the scratch slot is the next group's that shares it, or as it was
        // found
        uint32_t* const c_slot = a.ctl + Z::CTL_HEAD + groups * Z::CTL_GROUP + slot;
        if (grp + a.ring < groups) atomicAdd(c_slot, 1u);
        else atomicExch(c_slot, 0u);
    }
}

// 32 hidden dims of a group's rows.
__device__ __forceinline__ void pd_hcc_up(const PdHccArgs& a, unsigned char* sh, uint32_t grp,
                                          uint32_t sub) {
    using Z = PdHcc;
    constexpr uint32_t KC = Z::KC, LR = Z::LR, ST = Z::U_ST, HC = Z::HC, DT = Z::UM / HC,
                       nc = LR / KC;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t H = a.hidden, r0 = grp * Z::UR, d0 = sub * DT;
    uint32_t* const c_grp = a.ctl + Z::CTL_HEAD + grp * Z::CTL_GROUP;
    pd_hcc_wait(c_grp + 1u, Z::NF);
    const uint32_t row = tid >> 2, q = tid & 3u, R = r0 + row;
    const bool ok = R < a.n;
    const uint32_t Rk = ok ? R : r0;
    const __half* const wp = a.up + (size_t)(sub * Z::UM + row) * LR + q * 8u;
    const __half* const xp = a.m16 + (size_t)Rk * LR + q * 8u;
    const uint64_t keep = pd_l2_keep(), drop = pd_l2_drop();
    auto stage = [&](uint32_t c) {
        if (c < nc) {
            unsigned char* const buf = sh + (c % ST) * Z::U_STAGE + pd_hcc_at(row, q);
            pd_f16_cpa16_l2(buf, wp + c * KC, true, keep);
            pd_f16_cpa16(buf + Z::U_B, xp + c * KC, ok);
        }
        pd_f16_cpa_commit();
    };
    // the rows' state: a (row, stream)'s 32 dims as a staged row, its pieces
    // turned by the row alone, so a warp's four rows of one dim lie apart
    auto st_at = [&](uint32_t r, uint32_t s, uint32_t p) {
        return Z::U_H + (r * HC + s) * (DT * 2u) + ((p ^ ((r >> 1) & 3u)) << 4);
    };
    #pragma unroll
    for (uint32_t c = 0; c + 1u < ST; ++c) {
        if (c + 2u == ST)
            #pragma unroll
            for (uint32_t s = 0; s < HC; ++s)
                pd_f16_cpa16_l2(sh + st_at(row, s, q),
                                a.h + ((size_t)Rk * HC + s) * H + d0 + q * 8u, true, drop);
        stage(c);
    }
    // a warp: 32 rows of the group, the four streams of eight hidden dims
    const uint32_t wd = warp & 3u, wm = wd * 32u, wn = (warp >> 2) * 32u, g = lane >> 2,
                   t2 = (lane & 3u) * 2u;
    float4* const nsh = reinterpret_cast<float4*>(sh + Z::U_NS);
    if (q == 0u) nsh[row] = *reinterpret_cast<const float4*>(a.ns + (size_t)Rk * HC);
    float nwv[4];
    #pragma unroll
    for (uint32_t s = 0; s < HC; ++s) nwv[s] = a.nw[(size_t)s * H + d0 + wd * 8u + g];
    float acc[2][4][4] = {};
    #pragma unroll 1
    for (uint32_t c = 0; c < nc; ++c) {
        unsigned char* const buf = sh + (c % ST) * Z::U_STAGE;
        pd_f16_cpa_waitN<(int)ST - 2>();
        __syncthreads();
        stage(c + ST - 1u);
        #pragma unroll
        for (uint32_t sk = 0; sk < KC / 16u; ++sk) {
            uint32_t fa[4], fb[4][2];
            #pragma unroll
            for (uint32_t cg = 0; cg < 4u; cg += 2u)
                pd_f16_ldm_x4(buf + Z::U_B +
                                  pd_hcc_at(wn + cg * 8u + (lane >> 4) * 8u + (lane & 7u),
                                            sk * 2u + ((lane >> 3) & 1u)),
                              fb[cg][0], fb[cg][1], fb[cg + 1u][0], fb[cg + 1u][1]);
            #pragma unroll
            for (uint32_t rg = 0; rg < 2u; ++rg) {
                pd_f16_ldm_x4(buf + pd_hcc_at(wm + rg * 16u + (lane & 15u), sk * 2u + (lane >> 4)),
                              fa[0], fa[1], fa[2], fa[3]);
                #pragma unroll
                for (uint32_t cg = 0; cg < 4u; ++cg) pd_f16_mma(acc[rg][cg], fa, fb[cg]);
            }
        }
    }
    // the mix, each normalized value spelled as pd_q4x_combine_norm_kernel
    // spells it. A thread has one dim of eight rows and the stores want eight
    // dims of one: the values cross in a stage no step reads any more
    float* const vs = reinterpret_cast<float*>(sh + (nc % ST) * Z::U_STAGE);
    auto v_at = [&](uint32_t r, uint32_t p) { return r * DT + (p ^ ((r >> 1) & 3u)) * 8u; };
    #pragma unroll
    for (uint32_t cg = 0; cg < 4u; ++cg)
        #pragma unroll
        for (uint32_t e = 0; e < 2u; ++e) {
            const uint32_t rl = wn + cg * 8u + t2 + e;
            const float4 inv4 = nsh[rl];
            float v = 0.0f;
            #pragma unroll
            for (uint32_t s = 0; s < HC; ++s) {
                const float gv = acc[s >> 1][cg][(s & 1u) * 2u + e];
                const float inv = (&inv4.x)[s];
                const float hs =
                    __half2float(reinterpret_cast<const __half*>(sh + st_at(rl, s, wd))[g]);
                const float xv = hs * inv + (hs * inv) * nwv[s];
                v += pd_q4x_sig_approx(gv) * xv;
            }
            vs[v_at(rl, wd) + g] = v / 4.0f;
        }
    __syncthreads();
    if (ok) {
        const float4 v0 = *reinterpret_cast<const float4*>(vs + v_at(row, q));
        const float4 v1 = *reinterpret_cast<const float4*>(vs + v_at(row, q) + 4u);
        const size_t i = (size_t)R * H + d0 + q * 8u;
        if (a.bi) {
            *reinterpret_cast<float4*>(a.bi + i) = v0;
            *reinterpret_cast<float4*>(a.bi + i + 4u) = v1;
        }
        if (a.bi16) {
            const __half2 h0 = __floats2half2_rn(v0.x, v0.y), h1 = __floats2half2_rn(v0.z, v0.w);
            const __half2 h2 = __floats2half2_rn(v1.x, v1.y), h3 = __floats2half2_rn(v1.z, v1.w);
            *reinterpret_cast<uint4*>(a.bi16 + i) = make_uint4(
                *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
        }
        if (a.q4) {  // pd_nvf4_quant8 / pd_quantize_nvf4_gs: two lanes a block of 16
            float m = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            m = fmaxf(m, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            m = fmaxf(m, __shfl_xor_sync(0x3u << (lane & 30u), m, 1));
            float inv;
            const unsigned sb =
                a.gs > 0.0f ? pd_nvf4_scale_gs(m, a.gs, &inv) : pd_nvf4_scale(m, &inv);
            *reinterpret_cast<uint32_t*>(a.q4 + (i >> 1)) =
                pd_e2m1_rn(v0.x * inv) | (pd_e2m1_rn(v0.y * inv) << 4) |
                (pd_e2m1_rn(v0.z * inv) << 8) | (pd_e2m1_rn(v0.w * inv) << 12) |
                (pd_e2m1_rn(v1.x * inv) << 16) | (pd_e2m1_rn(v1.y * inv) << 20) |
                (pd_e2m1_rn(v1.z * inv) << 24) | (pd_e2m1_rn(v1.w * inv) << 28);
            if ((q & 1u) == 0u) a.qs[i >> 4] = (unsigned char)sb;
        }
    }
    // the group's last up task leaves its counters as it found them
    const bool last = pd_hcc_done(c_grp + 2u) == H / DT - 1u && tid == 0u;
    if (last)
        #pragma unroll
        for (uint32_t i = 0; i < Z::CTL_GROUP; ++i) atomicExch(c_grp + i, 0u);
    if (a.x8 == nullptr) return;
    // ...and takes the group's rows to s8, a warp a row
    uint32_t* const s_last = reinterpret_cast<uint32_t*>(sh + Z::SMEM) - 1;
    if (tid == 0u) *s_last = last ? 1u : 0u;
    __threadfence();
    __syncthreads();
    if (*s_last == 0u) return;
    for (uint32_t r = r0 + warp; r < min(r0 + Z::UR, a.n); r += Z::NTH / 32u) {
        const __half* const halves = a.bi16 + (size_t)r * H;
        pd_s8_row<256u, 2048u>(halves, a.x8 + (size_t)r * H, a.xe + r, PdS8::stride(a.n), H,
                               PdS8::OWN);
        __syncwarp();  // (a line goes when every lane has read it)
        if (lane * 64u < H)
            asm volatile("discard.global.L2 [%0], 128;" ::"l"(halves + lane * 64u) : "memory");
        if (lane * 64u < LR)
            asm volatile("discard.global.L2 [%0], 128;" ::"l"(a.m16 + (size_t)r * LR + lane * 64u)
                         : "memory");
    }
}
#endif  // PD_MMA_OK

// The grid's size is how many blocks leave, and so tells the one that puts the
// ticket back to zero.
template <bool OUT16>
__global__ void __launch_bounds__(PdHcc::NTH, 1) pd_f16_hc_chain_kernel(const PdHccArgs a) {
#if PD_MMA_OK
    using Z = PdHcc;
    extern __shared__ __align__(16) unsigned char pd_hcc_sh[];
    uint32_t* const s_t = reinterpret_cast<uint32_t*>(pd_hcc_sh + Z::SMEM - 16u);
    const uint32_t G = (a.n + Z::UR - 1u) / Z::UR, NU = a.hidden / (Z::UM / Z::HC);
    const uint32_t total = G * (Z::ND + Z::NF + NU);
    const uint32_t quota = pd_lane_quota(blockIdx.x, a.stay, a.sms);
    for (uint32_t i = 0; i < quota; ++i) {
        if (threadIdx.x == 0) *s_t = atomicAdd(a.ctl, 1u);
        __syncthreads();
        const uint32_t tk = *s_t;
        if (tk >= total) break;
        const PdHccTask t = pd_hcc_task(tk, G, a.ahead, a.fold, NU);
        if (t.kind == 0u) pd_hcc_down<OUT16>(a, pd_hcc_sh, t.grp, t.sub);
        else if (t.kind == 1u) pd_hcc_fold(a, pd_hcc_sh, t.grp, t.sub);
        else pd_hcc_up(a, pd_hcc_sh, t.grp, t.sub);
    }
    if (threadIdx.x == 0 && atomicAdd(a.ctl + Z::CTL_LEFT, 1u) == gridDim.x - 1u) {
        atomicExch(a.ctl, 0u);
        atomicExch(a.ctl + Z::CTL_LEFT, 0u);
    }
#else
    (void)a;
#endif
}

// Groups of down tasks the launch keeps ahead of the up tasks that read them
// and of their own folds, and the groups of partial sums the scratch holds:
// what the pipeline keeps in the L2 is 2 MB of state a group and 1.1 of
// partials. A group's folds stay within the scratch's ring of its down tasks.
#define PD_HCC_AHEAD 2u
#define PD_HCC_FOLD 1u
#define PD_HCC_RING 3u

// Elected on cc 12.1 (GB10), where it was measured; PADDOCK_HC_CHAIN=1 takes it
// on any device with the tile, =0 on none (the A/B arm: the passes).
static bool pd_hcc_on() {
    static int on = -1;
    if (on < 0) {
        const char* e = pd_env("PADDOCK_HC_CHAIN");
        const bool pinned = e != nullptr && *e != '\0';
        int dev = 0, ccM = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&ccM, cudaDevAttrComputeCapabilityMajor, dev);
        on = (ccM >= 8 && (pinned ? *e != '0' : pd_f16_blk_gb10())) ? 1 : 0;
    }
    return on != 0;
}

// slot 1200: what slot 1199 wants for mixes of `hc` streams of `hidden`
// through `lr`: 0 the 32-bit words of `ctl` for walks of up to `rows` rows
// (zeroed once, at allocation), 1 the floats of `part`. 0 where the device does
// not elect it or the shape is not its own (hc 4, lr 256, hidden a multiple of
// 512).
PD_EXPORT uint32_t pd_f16_hc_chain_size(uint32_t what, uint32_t rows, uint32_t hc, uint32_t hidden,
                                        uint32_t lr) {
    using Z = PdHcc;
    if (!pd_hcc_on() || hc != Z::HC || lr != Z::LR || hidden == 0u || (hidden & 511u) != 0u)
        return 0u;
    return what == 0u
               ? Z::CTL_HEAD + ((rows + Z::UR - 1u) / Z::UR) * Z::CTL_GROUP + PD_HCC_RING
           : what == 1u ? PD_HCC_RING * Z::UR * Z::part_row(hidden)
                        : 0u;
}

template <bool OUT16>
static int pd_hcc_launch(PdHccArgs a, cudaStream_t st) {
    static const bool attr = cudaFuncSetAttribute(pd_f16_hc_chain_kernel<OUT16>,
                                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                  (int)PdHcc::SMEM) == cudaSuccess;
    if (!attr) return -1;
    static uint32_t sms = 0u;
    if (sms == 0u) {
        int dev = 0, n = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        sms = n > 0 ? (uint32_t)n : 1u;
    }
    a.stay = pd_lane_stay(st), a.sms = sms;
    const uint32_t tasks = (a.n + PdHcc::UR - 1u) / PdHcc::UR *
                           (PdHcc::ND + PdHcc::NF + a.hidden / (PdHcc::UM / PdHcc::HC));
    pd_f16_hc_chain_kernel<OUT16>
        <<<pd_lane_grid(tasks, a.stay, sms), PdHcc::NTH, PdHcc::SMEM, st>>>(a);
    return pd_launch_status();
}

// slot 1199: the chain over `rows` rows (see the head of this file):
//   h [rows][hc * hidden] f16, updated in place with the block's output `out`
//   [rows][hidden] (f32, or f16 with out16) weighed by the logits `inj`
//   [rows][hc], or with `out` null as it stands, `inj` unread; then `ns`
//   [rows][hc] the 1/rms, `m16` [rows][lr] f16 the low-rank rows, `inj_out`
//   [rows][hc] the next combine's logits (may be `inj`), and the mixed output
//   [rows][hidden]: into `bi` f32, `bi16` f16 and
//   `q4` / `qs` its NVFP4 codes and scales (pd_quantize_nvf4's bytes, or with
//   gs > 0 pd_quantize_nvf4_gs's against it), each null where nobody reads it.
// Planes: `down` [lr + hc][hc * hidden] f16, the low-rank rows and the
// inject's, each column times the 1 + `nw` [hc * hidden] of the norm before
// it; `up` [hc * hidden][lr] f16 in pd_bf16_hcmix_permute's row order.
// Scratch: `part`, PD_HCC_RING groups of 128 rows of PdHcc::part_row floats;
// `ctl`, zero; slot 1200 has both sizes. -1 where it has none for the shape,
// a plane it needs is null or a pointer is off 16 bytes.
static int pd_hcc_go(void* h, const void* out, uint32_t out16, const void* inj, const void* nw,
                     const void* down, const void* up, void* ns, void* part, void* m16,
                     void* inj_out, void* bi, void* bi16, void* q4, void* qs, float gs, void* x8,
                     void* xe, void* ctl, float eps, uint32_t rows, uint32_t hc, uint32_t hidden,
                     uint32_t lr, void* stream) {
    if (rows == 0u) return 0;
    if (pd_f16_hc_chain_size(0u, rows, hc, hidden, lr) == 0u || h == nullptr ||
        (out != nullptr && inj == nullptr) || nw == nullptr || down == nullptr || up == nullptr ||
        ns == nullptr || part == nullptr || m16 == nullptr || inj_out == nullptr ||
        ctl == nullptr || (q4 == nullptr) != (qs == nullptr) ||
        ((((uintptr_t)h) | ((uintptr_t)out) | ((uintptr_t)down) | ((uintptr_t)up) |
          ((uintptr_t)m16) | ((uintptr_t)ns) | ((uintptr_t)part) | ((uintptr_t)inj_out) |
          ((uintptr_t)bi) | ((uintptr_t)bi16)) &
         15u) != 0u)
        return -1;
    const PdHccArgs a = {(__half*)h,
                         out,
                         (const float*)inj,
                         (const float*)nw,
                         (const __half*)down,
                         (const __half*)up,
                         (float*)ns,
                         (float*)part,
                         (__half*)m16,
                         (float*)inj_out,
                         (float*)bi,
                         (__half*)bi16,
                         (unsigned char*)q4,
                         (unsigned char*)qs,
                         gs,
                         (unsigned char*)x8,
                         (signed char*)xe,
                         (uint32_t*)ctl,
                         eps,
                         rows,
                         hidden,
                         PD_HCC_AHEAD,
                         PD_HCC_FOLD,
                         PD_HCC_RING,
                         0u,
                         0u};
    return out16 != 0u ? pd_hcc_launch<true>(a, (cudaStream_t)stream)
                       : pd_hcc_launch<false>(a, (cudaStream_t)stream);
}
PD_EXPORT
int pd_f16_hc_chain(void* h, const void* out, uint32_t out16, const void* inj, const void* nw,
                    const void* down, const void* up, void* ns, void* part, void* m16,
                    void* inj_out, void* bi, void* bi16, void* q4, void* qs, float gs, void* ctl,
                    float eps, uint32_t rows, uint32_t hc, uint32_t hidden, uint32_t lr,
                    void* stream) {
    return pd_hcc_go(h, out, out16, inj, nw, down, up, ns, part, m16, inj_out, bi, bi16, q4, qs, gs,
                     nullptr, nullptr, ctl, eps, rows, hc, hidden, lr, stream);
}

// slot 1214: slot 1199 landing the mixed rows in s8, the bytes slot 1212 makes
// of its halves: x8 [rows][hidden] over the units xe [hidden / 256][rows to a
// whole 16]. bi16 and m16 are scratch and hold nothing afterwards. -1 also
// where the rows have other stretches.
PD_EXPORT
int pd_f16_hc_chain_s8(void* h, const void* out, uint32_t out16, const void* inj, const void* nw,
                       const void* down, const void* up, void* ns, void* part, void* m16,
                       void* inj_out, void* bi, void* bi16, void* q4, void* qs, float gs, void* x8,
                       void* xe, void* ctl, float eps, uint32_t rows, uint32_t hc, uint32_t hidden,
                       uint32_t lr, void* stream) {
    if (bi16 == nullptr || x8 == nullptr || xe == nullptr || hidden > 2048u ||
        PdS8::seg(hidden) != 256u)
        return -1;
    return pd_hcc_go(h, out, out16, inj, nw, down, up, ns, part, m16, inj_out, bi, bi16, q4, qs, gs,
                     x8, xe, ctl, eps, rows, hc, hidden, lr, stream);
}
