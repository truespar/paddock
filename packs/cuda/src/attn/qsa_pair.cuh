// QSA part 3c: prefill attention over the selection - row pairs on raw e4m3
// tiles (slot 1055).
//
// The tensor-core kernel of part 3b spends one CTA on every (row, kv head):
// the kv group's G query heads are one 16-row MMA tile (half of it padding at
// G = 8), the row's K/V rows are gathered for that row alone, and 16 tokens a
// step pay five barriers. A prefill walk has thousands of rows, so this one
// is built for width:
//   - Two consecutive positions of one slot share a CTA - rows 0-7 of the
//     tile are the even position's heads, rows 8-15 the odd one's - over the
//     UNION of their selections (each token masked per row). Neighbours'
//     top-512 lists overlap (union / 512 measured 1.13 at 2K, 1.3 at 8K, 1.5
//     at 32K on real prompts), so a pair gathers ~0.6-0.75 of what two rows
//     alone would and fills the tile. The pair is fixed by absolute position
//     (even, even + 1), so a row's output does not move with where a walk
//     starts or ends, only with its partner.
//   - K and V stay raw e4m3 in shared memory (no f16 widening buffer):
//     ldmatrix on the raw K rows hands each lane 4 consecutive dims of a
//     token, which ARE a k16 B fragment once the head dim is permuted - slots
//     (2c, 2c+1, 2c+8, 2c+9) of chunk j <-> dims 16j + 4c .. +3 - and Q's A
//     fragments are read under the same permutation (a dot product does not
//     care about the order of its terms). V's ldmatrix.trans hands a lane
//     token pairs (2c, 2c+1) at dims (2g, 2g+1): one byte permute and two
//     converts make B fragments of an even-dim and an odd-dim tile.
//   - FA2's split: each of the 4 warps owns 16 tokens of every 64-token
//     stage, keeps its own online softmax and P in registers (the score
//     accumulators ARE the P.V A fragment), so the walk needs no softmax
//     barrier; the warps' (m, l, o) merge once at the end, in warp order.
//   - The output lands normalized in the dense kernels' plane - no partials,
//     no combine launch.
//
// Numerics: the f16 class of part 3b (f16 Q / K / P operands - e4m3 widens
// to f16 exactly - f32 accumulate and softmax state), with the softmax in
// base 2. Shapes it does not take return -1 (the caller keeps part 3b): an
// e4m3 pool, 4-token blocks, 128 / 256-wide heads, G <= 16 (pairs at
// G <= 8, single rows above).

#define PD_QSAP_WARPS 4u
#define PD_QSAP_PT 64u   // tokens a stage, 16 a warp

// per-thread chunk of an exclusive scan over up to 4 * 128 flags
static __device__ __forceinline__ void pd_qsap_scan512(const uint32_t* flag_word, uint32_t n,
                                                       uint32_t* ex, uint32_t* ws,
                                                       uint32_t* total) {
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    uint32_t f[4], s = 0;
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t idx = tid * 4u + i;
        f[i] = idx < n ? (flag_word[idx] >> 31) : 0u;
        s += f[i];
    }
    uint32_t x = s;
#pragma unroll
    for (uint32_t o = 1; o < 32u; o <<= 1) {
        const uint32_t y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31u) ws[warp] = x;
    __syncthreads();
    if (tid == 0) {
        uint32_t run = 0;
        for (uint32_t w = 0; w < PD_QSAP_WARPS; ++w) {
            const uint32_t t = ws[w];
            ws[w] = run;
            run += t;
        }
        ws[PD_QSAP_WARPS] = run;
    }
    __syncthreads();
    uint32_t run = ws[warp] + x - s;
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t idx = tid * 4u + i;
        if (idx < n) ex[idx] = run;
        run += f[i];
    }
    *total = ws[PD_QSAP_WARPS];
    __syncthreads();
}

static __device__ __forceinline__ uint32_t pd_qsap_lower(const uint32_t* a, uint32_t n,
                                                         uint32_t x) {
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (a[mid] < x) lo = mid + 1; else hi = mid;
    }
    return lo;
}

// The raw-e4m3 widening below (cvt.rn.f16x2.e4m3x2) is sm_89+: under that
// the kernel compiles empty and paddock_pack_kernels_v1 NULLs slot 1055, so
// an Ampere prefill keeps the per-row kernel (its software e4m3 decode).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
#define PD_QSAP_OK 1
#else
#define PD_QSAP_OK 0
#endif

// four e4m3 -> two half2 (bytes 0-1, bytes 2-3), exact
static __device__ __forceinline__ void pd_qsap_h4(uint32_t four, uint32_t& lo, uint32_t& hi) {
    asm("{\n\t.reg .b16 a, b;\n\t"
        "mov.b32 {a, b}, %2;\n\t"
        "cvt.rn.f16x2.e4m3x2 %0, a;\n\t"
        "cvt.rn.f16x2.e4m3x2 %1, b;\n\t}"
        : "=r"(lo), "=r"(hi)
        : "r"(four));
}

// NST: raw stages in the ring. 2 overlaps a CTA's next gather with its math
// (one CTA an SM, 84 KB); 1 leaves the overlap to a second resident CTA
// (49 KB each).
template <uint32_t HD, uint32_t NST>
__global__ void __launch_bounds__(PD_QSAP_WARPS * 32u, NST == 1u ? 2 : 1) pd_q4x_qsa_pair_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const uint32_t* __restrict__ pos, const uint32_t* __restrict__ slots,
    const uint32_t* __restrict__ block_tables, uint32_t bps, const uint32_t* __restrict__ sel,
    const uint32_t* __restrict__ cnt, float* __restrict__ out, uint32_t rows, uint32_t nh,
    uint32_t nkv, uint32_t k, float scale_log2) {
#if PD_QSAP_OK
    constexpr uint32_t NT = PD_QSAP_WARPS * 32u;
    constexpr uint32_t RS = HD + 16u;         // raw row stride: ldmatrix rows off the bank period
    constexpr uint32_t QS = HD + 8u;          // f16 Q row stride (halves), same reason
    constexpr uint32_t KC = HD / 16u;         // k16 chunks of a score
    constexpr uint32_t OT = HD / 8u;          // n8 output tiles (even / odd dims of each 16)
    constexpr uint32_t STAGE = PD_QSAP_PT * RS * 2u;   // K then V
    constexpr uint32_t LINES = HD / 16u;      // 16-byte lines of a raw head row
    constexpr uint32_t TPP = NT / LINES;      // tokens a pass of the issue loop
    // the warps' (m, l, o) merge goes through the stage ring, MC dim slices
    constexpr uint32_t MC = (PD_QSAP_WARPS * 16u * HD * 4u + 512u <= NST * STAGE) ? 1u : 2u;
    static_assert(HD == 128u || HD == 256u, "128 / 256-wide heads");
    static_assert(NST == 1u || NST == 2u, "one or two stages");
    static_assert(PD_QSAP_WARPS * 16u * (HD / MC) * 4u + 512u <= NST * STAGE,
                  "a merge slice fits the stage ring");

    const uint32_t r = blockIdx.x / nkv, kvh = blockIdx.x - r * nkv;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, c = lane & 3u;
    const uint32_t G = nh / nkv;
    const bool pairable = G <= 8u;
    const uint32_t pa = pos[r], s = slots[r];
    const bool has_prev = r > 0u && slots[r - 1u] == s && pos[r - 1u] + 1u == pa;
    const bool has_next = r + 1u < rows && slots[r + 1u] == s && pos[r + 1u] == pa + 1u;
    if (pairable && (pa & 1u) && has_prev) return;   // its even partner's CTA runs it
    const bool pair = pairable && !(pa & 1u) && has_next;
    const uint32_t pb = pair ? pa + 1u : pa;
    const uint32_t nba = (pa + 1u) >> 2, nbb = (pb + 1u) >> 2;

    extern __shared__ __align__(16) unsigned char qsap_sm[];
    unsigned char* s_stage = qsap_sm;                                   // [NST][K,V][PT][RS]
    __half* s_q = (__half*)(qsap_sm + NST * STAGE);                     // [16][QS]
    uint32_t* s_list = (uint32_t*)(s_q + 16u * QS);                     // [2k + 16] pool rows
    unsigned char* s_msk = (unsigned char*)(s_list + 2u * k + 16u);     // [2k + 16]
    uint32_t* s_misc = (uint32_t*)(s_msk + 2u * k + 16u);               // ws[5], L, jmax

    // ---- Q: 16 rows (even position's heads, then the odd one's), f16, each
    // 16-dim chunk stored so one ldmatrix.x4 is the permuted A fragment:
    // halves 8h + 2c + e of a chunk hold its dims 4c + 2h + e
    for (uint32_t i = tid; i < 16u * HD; i += NT) {
        const uint32_t m = i / HD, d = i - m * HD;
        uint32_t rr = r, gg = m;
        bool ok = m < G;
        if (pairable) {
            gg = m & 7u;
            rr = r + (m >> 3);
            ok = gg < G && ((m >> 3) == 0u || pair);
        }
        const uint32_t w = d & 15u, at = (d & ~15u) + ((w >> 1) & 1u) * 8u + (w >> 2) * 2u + (w & 1u);
        s_q[m * QS + at] =
            ok ? __float2half(q[((size_t)rr * nh + kvh * G + gg) * HD + d]) : __half(0.0f);
    }

    // ---- the union of the two selections below the even row's tail block,
    // in ascending order, each block with a 4-bit token mask per row
    {
        uint32_t* sA = (uint32_t*)s_stage;
        uint32_t* sB = sA + k;
        uint32_t* rkA = sB + k;
        uint32_t* rkB = rkA + k;
        uint32_t* exA = rkB + k;
        uint32_t* exB = exA + k;
        const uint32_t ca = cnt[r];
        const uint32_t cb_all = pair ? cnt[r + 1u] : 0u;
        // the odd row may also hold the even row's tail block, closed for it
        const bool b_tail_sel = pair && nbb == nba + 1u && cb_all > 0u &&
                                sel[(size_t)(r + 1u) * k + cb_all - 1u] == nba;
        const uint32_t cb = cb_all - (b_tail_sel ? 1u : 0u);
        for (uint32_t i = tid; i < ca; i += NT) sA[i] = sel[(size_t)r * k + i];
        for (uint32_t j = tid; j < cb; j += NT) sB[j] = sel[(size_t)(r + 1u) * k + j];
        __syncthreads();
        // rank in the other list (bit 31: present there too)
        for (uint32_t i = tid; i < ca; i += NT) {
            const uint32_t lb = pd_qsap_lower(sB, cb, sA[i]);
            rkA[i] = lb | ((lb < cb && sB[lb] == sA[i]) ? 0x80000000u : 0u);
        }
        for (uint32_t j = tid; j < cb; j += NT) {
            const uint32_t lb = pd_qsap_lower(sA, ca, sB[j]);
            rkB[j] = lb | ((lb < ca && sA[lb] == sB[j]) ? 0x80000000u : 0u);
        }
        __syncthreads();
        uint32_t dupA, dupB;
        pd_qsap_scan512(rkA, ca, exA, s_misc, &dupA);
        pd_qsap_scan512(rkB, cb, exB, s_misc, &dupB);
        const size_t brow0 = (size_t)s * bps;
        auto prow = [&](uint32_t b) {   // pool row of a block's first token
            return block_tables[brow0 + (b >> 2)] * 16u + (b & 3u) * 4u;
        };
        for (uint32_t i = tid; i < ca; i += NT) {
            const uint32_t rk = rkA[i], at = i + (rk & 0x7fffffffu) - exA[i];
            s_list[at] = prow(sA[i]);
            s_msk[at] = (rk >> 31) ? 0xffu : 0x0fu;
        }
        for (uint32_t j = tid; j < cb; j += NT) {
            const uint32_t rk = rkB[j];
            if (rk >> 31) continue;
            const uint32_t at = j + rk - exB[j];
            s_list[at] = prow(sB[j]);
            s_msk[at] = 0xf0u;
        }
        if (tid == 0) {
            uint32_t L = ca + cb - dupA;
            // the tail block nba: the even row's [4 nba, pa]; the odd row's
            // [4 nba, pb] when it is its tail too, else all 4 if it selected it
            uint32_t ma = 0, mb = 0;
            for (uint32_t j = 0; j < 4u; ++j) {
                if (4u * nba + j <= pa) ma |= 1u << j;
                if (pair && nbb == nba && 4u * nba + j <= pb) mb |= 1u << j;
            }
            if (b_tail_sel) mb = 0xfu;
            uint32_t jmax = 3u;
            if (ma | mb) {
                s_list[L] = prow(nba);
                s_msk[L] = (unsigned char)(ma | (mb << 4));
                jmax = min(3u, pb - 4u * nba);   // rows past pb are not written yet
                ++L;
            }
            s_misc[8] = L;
            s_misc[9] = jmax;
        }
        __syncthreads();
        const uint32_t L = s_misc[8];
        // pad the last stage: a real block's rows (finite V), masked out
        for (uint32_t u = L + tid; u < ((L + 15u) & ~15u); u += NT) {
            s_list[u] = s_list[0];
            s_msk[u] = 0u;
        }
        (void)dupB;
        __syncthreads();
    }
    const uint32_t L = s_misc[8], jmax = s_misc[9];
    const uint32_t nst = (L + 15u) >> 4;

    // ---- the stage issue: 64 tokens' raw K and V head rows. A thread keeps
    // one 16-byte line of its tokens' rows; each row's address serves K and V.
    const uint32_t il = tid % LINES, it0 = tid / LINES;
    const size_t kvw = (size_t)nkv * HD, lane_off = (size_t)kvh * HD + il * 16u;
    auto issue = [&](uint32_t buf, uint32_t st) {
        unsigned char* base = s_stage + buf * STAGE + il * 16u;
#pragma unroll
        for (uint32_t m = 0; m < PD_QSAP_PT / TPP; ++m) {
            const uint32_t t = it0 + m * TPP, u = st * 16u + (t >> 2);
            uint32_t j = t & 3u;
            if (u == L - 1u) j = min(j, jmax);
            const size_t off = ((size_t)s_list[u] + j) * kvw + lane_off;
            pd_attn_cpa16(base + t * RS, kc + off);
            pd_attn_cpa16(base + (PD_QSAP_PT + t) * RS, vc + off);
        }
        pd_attn_cpa_commit();
    };

    // this lane's tile rows g and g + 8: which nibble of a block's mask
    // (0 = the even row's, 4 = the odd row's, 8 = a padding row)
    const uint32_t sh_lo = g < G ? 0u : 8u;
    const uint32_t sh_hi = pairable ? ((g < G && pair) ? 4u : 8u) : (g + 8u < G ? 0u : 8u);
    // this lane's ldmatrix row addresses
    const uint32_t q_ldm = (((lane >> 3) & 1u) * 8u + (lane & 7u)) * QS + (lane >> 4) * 8u;
    const uint32_t k_ldm = (lane & 7u) * RS + (lane >> 3) * 16u;
    const uint32_t v_ldm = (((lane >> 3) & 1u) * 8u + (lane & 7u)) * RS + (lane >> 4) * 16u;

    float o[OT][4];
#pragma unroll
    for (uint32_t t = 0; t < OT; ++t)
#pragma unroll
        for (uint32_t e = 0; e < 4u; ++e) o[t][e] = 0.0f;
    float m_lo = -INFINITY, m_hi = -INFINITY, l_lo = 0.0f, l_hi = 0.0f;

    if (nst > 0u) issue(0u, 0u);
    for (uint32_t st = 0; st < nst; ++st) {
        const uint32_t buf = NST == 2u ? (st & 1u) : 0u;
        if (NST == 2u && st + 1u < nst) {
            issue(buf ^ 1u, st + 1u);
            pd_attn_cpa_wait1();
        } else {
            pd_attn_cpa_wait0();
        }
        __syncthreads();
        const uint32_t u0 = st * 16u + warp * 4u;   // this warp's first block
        if (u0 < L) {
            const unsigned char* kb = s_stage + buf * STAGE + warp * 16u * RS;
            const unsigned char* vb = kb + PD_QSAP_PT * RS;
            // scores: two n8 tiles (tokens 0-7, 8-15 of the warp's 16)
            float sc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
            for (uint32_t j0 = 0; j0 < KC; j0 += 4u) {
                uint32_t kb0[4], kb1[4];
                pd_ldm_x4(kb0, kb + k_ldm + j0 * 16u);
                pd_ldm_x4(kb1, kb + 8u * RS + k_ldm + j0 * 16u);
#pragma unroll
                for (uint32_t jj = 0; jj < 4u; ++jj) {
                    uint32_t qa[4];
                    pd_ldm_x4(qa, (const unsigned char*)(s_q + q_ldm + (j0 + jj) * 16u));
                    uint32_t b0, b1, b2, b3;
                    pd_qsap_h4(kb0[jj], b0, b1);
                    pd_qsap_h4(kb1[jj], b2, b3);
                    pd_fa_mma16(sc[0], qa[0], qa[1], qa[2], qa[3], b0, b1);
                    pd_fa_mma16(sc[1], qa[0], qa[1], qa[2], qa[3], b2, b3);
                }
            }
            // masks: tokens 2c, 2c+1 (block c/2) and 8+2c, 9+2c (block 2 + c/2)
            const uint32_t mk0 = s_msk[u0 + (c >> 1)], mk1 = s_msk[u0 + 2u + (c >> 1)];
            const uint32_t tb = 2u * (c & 1u);
            float x[2][4];
#pragma unroll
            for (uint32_t t = 0; t < 2u; ++t) {
                const uint32_t mk = t ? mk1 : mk0;
                const uint32_t lo = (mk >> sh_lo) & 0xfu, hi = (mk >> sh_hi) & 0xfu;
#pragma unroll
                for (uint32_t e = 0; e < 2u; ++e) {
                    x[t][e] = ((lo >> (tb + e)) & 1u) ? sc[t][e] * scale_log2 : -INFINITY;
                    x[t][2u + e] = ((hi >> (tb + e)) & 1u) ? sc[t][2u + e] * scale_log2 : -INFINITY;
                }
            }
            float mx_lo = fmaxf(fmaxf(x[0][0], x[0][1]), fmaxf(x[1][0], x[1][1]));
            float mx_hi = fmaxf(fmaxf(x[0][2], x[0][3]), fmaxf(x[1][2], x[1][3]));
#pragma unroll
            for (uint32_t ofs = 1; ofs < 4u; ofs <<= 1) {
                mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, ofs));
                mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, ofs));
            }
            const float nm_lo = fmaxf(m_lo, mx_lo), nm_hi = fmaxf(m_hi, mx_hi);
            // a row with nothing seen yet keeps a 0 reference (no -inf - -inf)
            const float rf_lo = nm_lo == -INFINITY ? 0.0f : nm_lo;
            const float rf_hi = nm_hi == -INFINITY ? 0.0f : nm_hi;
            const float cr_lo = exp2f(m_lo - rf_lo), cr_hi = exp2f(m_hi - rf_hi);
            // the o rescale only when some row's max moved (x 1.0 is exact)
            if (__any_sync(0xffffffffu, nm_lo != m_lo || nm_hi != m_hi)) {
#pragma unroll
                for (uint32_t t = 0; t < OT; ++t) {
                    o[t][0] *= cr_lo;
                    o[t][1] *= cr_lo;
                    o[t][2] *= cr_hi;
                    o[t][3] *= cr_hi;
                }
            }
            m_lo = nm_lo;
            m_hi = nm_hi;
            float p[2][4];
#pragma unroll
            for (uint32_t t = 0; t < 2u; ++t) {
                p[t][0] = exp2f(x[t][0] - rf_lo);
                p[t][1] = exp2f(x[t][1] - rf_lo);
                p[t][2] = exp2f(x[t][2] - rf_hi);
                p[t][3] = exp2f(x[t][3] - rf_hi);
            }
            l_lo = l_lo * cr_lo + ((p[0][0] + p[0][1]) + (p[1][0] + p[1][1]));
            l_hi = l_hi * cr_hi + ((p[0][2] + p[0][3]) + (p[1][2] + p[1][3]));
            // P as the k16 A fragment (rows g / g+8, tokens 2c.. / 8+2c..)
            const __half2 a0 = __floats2half2_rn(p[0][0], p[0][1]);
            const __half2 a1 = __floats2half2_rn(p[0][2], p[0][3]);
            const __half2 a2 = __floats2half2_rn(p[1][0], p[1][1]);
            const __half2 a3 = __floats2half2_rn(p[1][2], p[1][3]);
            const uint32_t pa0 = *(const uint32_t*)&a0, pa1 = *(const uint32_t*)&a1;
            const uint32_t pa2 = *(const uint32_t*)&a2, pa3 = *(const uint32_t*)&a3;
            // P.V: 32 dims a ldmatrix.x4.trans (tokens 0-7 / 8-15 x two 16-dim
            // halves); tile 2q holds dims 16q + 2g, tile 2q+1 dims 16q + 2g + 1
#pragma unroll
            for (uint32_t d0 = 0; d0 < HD; d0 += 32u) {
                uint32_t v[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
                             : "r"((unsigned)__cvta_generic_to_shared(vb + v_ldm + d0)));
#pragma unroll
                for (uint32_t hh = 0; hh < 2u; ++hh) {
                    // v[2hh]: tokens 0-7, v[2hh+1]: tokens 8-15 of dims d0 + 16hh ..
                    uint32_t e0, e1, o0, o1;
                    pd_qsap_h4(__byte_perm(v[2u * hh], 0u, 0x3120u), e0, o0);
                    pd_qsap_h4(__byte_perm(v[2u * hh + 1u], 0u, 0x3120u), e1, o1);
                    const uint32_t tq = (d0 / 16u + hh) * 2u;
                    pd_fa_mma16(o[tq], pa0, pa1, pa2, pa3, e0, e1);
                    pd_fa_mma16(o[tq + 1u], pa0, pa1, pa2, pa3, o0, o1);
                }
            }
        }
        __syncthreads();   // the next issue writes the buffer read here
        if (NST == 1u && st + 1u < nst) issue(0u, st + 1u);
    }

    // ---- merge the warps' (m, l, o), warp order, into the output (MC dim
    // slices through the stage ring)
    l_lo += __shfl_xor_sync(0xffffffffu, l_lo, 1);
    l_lo += __shfl_xor_sync(0xffffffffu, l_lo, 2);
    l_hi += __shfl_xor_sync(0xffffffffu, l_hi, 1);
    l_hi += __shfl_xor_sync(0xffffffffu, l_hi, 2);
    constexpr uint32_t SD = HD / MC;                      // dims a slice
    float* s_o = (float*)s_stage;                         // [warps][16][SD]
    float* s_ml = s_o + PD_QSAP_WARPS * 16u * SD;         // [warps][16][2]
    if (c == 0u) {
        s_ml[(warp * 16u + g) * 2u] = m_lo;
        s_ml[(warp * 16u + g) * 2u + 1u] = l_lo;
        s_ml[(warp * 16u + g + 8u) * 2u] = m_hi;
        s_ml[(warp * 16u + g + 8u) * 2u + 1u] = l_hi;
    }
#pragma unroll
    for (uint32_t sl = 0; sl < MC; ++sl) {
        float* ow = s_o + warp * 16u * SD;
#pragma unroll
        for (uint32_t qq = 0; qq < HD / 16u; ++qq) {
            if (qq / (SD / 16u) != sl) continue;
            const uint32_t d = (qq % (SD / 16u)) * 16u + 4u * c;
            *(float4*)(ow + g * SD + d) =
                make_float4(o[2u * qq][0], o[2u * qq + 1u][0], o[2u * qq][1], o[2u * qq + 1u][1]);
            *(float4*)(ow + (g + 8u) * SD + d) =
                make_float4(o[2u * qq][2], o[2u * qq + 1u][2], o[2u * qq][3], o[2u * qq + 1u][3]);
        }
        __syncthreads();
        for (uint32_t i = tid; i < 16u * SD; i += NT) {
            const uint32_t m = i / SD, d = i - m * SD;
            uint32_t rr = r, gg = m;
            bool ok = m < G;
            if (pairable) {
                gg = m & 7u;
                rr = r + (m >> 3);
                ok = gg < G && ((m >> 3) == 0u || pair);
            }
            if (!ok) continue;
            float mm = -INFINITY;
#pragma unroll
            for (uint32_t w = 0; w < PD_QSAP_WARPS; ++w) mm = fmaxf(mm, s_ml[(w * 16u + m) * 2u]);
            float num = 0.0f, den = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < PD_QSAP_WARPS; ++w) {
                const float f = exp2f(s_ml[(w * 16u + m) * 2u] - mm);
                num += f * s_o[(w * 16u + m) * SD + d];
                den += f * s_ml[(w * 16u + m) * 2u + 1u];
            }
            out[((size_t)rr * nh + kvh * G + gg) * HD + sl * SD + d] = num / den;
        }
        __syncthreads();
    }
#else
    (void)q; (void)kc; (void)vc; (void)pos; (void)slots; (void)block_tables; (void)bps;
    (void)sel; (void)cnt; (void)out; (void)rows; (void)nh; (void)nkv; (void)k; (void)scale_log2;
#endif
}

#ifndef PD_QSAP_NST
#define PD_QSAP_NST 1u
#endif

template <uint32_t HD, uint32_t NST = PD_QSAP_NST>
static int pd_q4x_qsa_pair_go(const void* q, const void* kc, const void* vc, const void* pos,
                              const void* slots, const void* block_tables, uint32_t bps,
                              const void* sel, const void* cnt, void* out, uint32_t rows,
                              uint32_t nh, uint32_t nkv, uint32_t k, float scale,
                              cudaStream_t st) {
    constexpr uint32_t RS = HD + 16u;
    const size_t stage = (size_t)NST * PD_QSAP_PT * RS * 2u;
    const size_t smem = stage + 16u * (HD + 8u) * sizeof(__half) + (2u * k + 16u) * 5u +
                        16u * sizeof(uint32_t);
    // the selection scratch overlays the stage ring
    if ((size_t)6u * k * sizeof(uint32_t) > stage) return -1;
    auto kern = pd_q4x_qsa_pair_kernel<HD, NST>;
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) !=
        cudaSuccess)
        return -1;
    kern<<<rows * nkv, PD_QSAP_WARPS * 32u, smem, st>>>(
        (const float*)q, (const uint8_t*)kc, (const uint8_t*)vc, (const uint32_t*)pos,
        (const uint32_t*)slots, (const uint32_t*)block_tables, bps, (const uint32_t*)sel,
        (const uint32_t*)cnt, (float*)out, rows, nh, nkv, k, scale * 1.4426950408889634f);
    return pd_launch_status();
}

// slot 1055: QSA prefill attention over an e4m3 paged pool, row pairs, the
// normalized output straight into `out` [rows, nh, hd] (no partials, no
// combine). Slot 696's pool / selection arguments; -1 for a shape it does not
// take (an f16 or NVFP4 pool, blocks of other than 4, heads other than 128 /
// 256 wide, a kv group above 16, k above 512) or a die below cc 8.9.
PD_EXPORT
int pd_q4x_qsa_attn_pair_paged(const void* q, const void* pool_k, const void* pool_v,
                               const void* pos, const void* slots, const void* block_tables,
                               uint32_t blocks_per_slot, const void* sel, const void* cnt,
                               void* out, uint32_t rows, uint32_t nh, uint32_t nkv, uint32_t hd,
                               uint32_t k, uint32_t cr, float scale, uint32_t kv_dtype,
                               void* stream) {
    if (rows == 0) return 0;
    if (kv_dtype != PD_KV_FP8_E4M3 || cr != 4u || nkv == 0 || nh % nkv != 0 || nh / nkv > 16u ||
        k == 0 || k > 512u || (hd != 128u && hd != 256u) || !pd_dev_cc89())
        return -1;
    const cudaStream_t st = (cudaStream_t)stream;
    return hd == 256u
               ? pd_q4x_qsa_pair_go<256u>(q, pool_k, pool_v, pos, slots, block_tables,
                                          blocks_per_slot, sel, cnt, out, rows, nh, nkv, k, scale,
                                          st)
               : pd_q4x_qsa_pair_go<128u>(q, pool_k, pool_v, pos, slots, block_tables,
                                          blocks_per_slot, sel, cnt, out, rows, nh, nkv, k, scale,
                                          st);
}
