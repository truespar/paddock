// ===== The GDN prompt walk in blocks of 16 tokens, on tensor cores =====
// Slot 1183: slot 1078's contract (one run or many, each against its slot's state, cut states
// stored on the way) in another association, for the f16 state class.
//
// The segment walk (core.cuh) takes a token at a time: decay, read, correct, read again, each
// waiting on the one before, and the whole head on one SM - 16 heads on a card of 188. Two facts
// undo that:
//   - a head's value columns never meet (u = S^T k, S += k d^T and o = S^T q are all a column's
//     own), so 16 of the 128 make a warp's work and a head runs on eight SMs;
//   - over 16 tokens the recurrence is a triangular system in d alone. With G_t the decays'
//     product up to t and L[t][j] = beta_t (G_t / G_j) k_j.k_t below the diagonal,
//         d   = T (v - G S0^T k),   T = (I + L)^-1 diag(beta)
//         o_t = G_t S0^T q_t + sum_{j <= t} P[t][j] d_j,   P[t][j] = (G_t / G_j) k_j.q_t
//         S16 = G16 S0 + sum_j (G16 / G_j) k_j d_j^T
//     T and P depend on the head and not on the column: one pass writes them for every (chunk,
//     head), and the walk is left with matrix products against a state that stands still for 16
//     tokens. T's entries are a contraction's (|k| = 1, beta <= 1, decay <= 1), so the inverse is
//     as tame as the walk it replaces.
// The technique is the block form of the delta rule (Yang et al., "Parallelizing Linear Transformers
// with the Delta Rule over Sequence Length", 2024); the code is ours.
//
// All of those products are m16n8k16 tiles over f16 operands. A tile of S^T [16 columns, 8 keys]
// comes out of the update in the lanes the next read wants it in as an operand, so the state never
// moves: 32 registers a lane. What is rounded, and why it may be:
//   - the state: it is f16 already, settled every 16 tokens by its class (core.cuh);
//   - the normalised k and q, once, before anything reads them: L and P are of the rounded keys, so
//     this is the exact recurrence of keys 2^-12 away and not an inexact one of the given keys;
//   - T, P and what they multiply go as a high and a low half (x = f16(x) + f16(rest)): alone in
//     f16 they cost keys that resemble each other 20 times the state class's own error.
// Against a double walk that rounds nothing, relative error over 2048 tokens, segment walk / this:
//     random keys 1.7e-4 / 3.8e-4, keys alike 5.9e-5 / 1.7e-4 (rows that go on to be rounded to bf16)
//
// A chunk's rows are read ahead by warps of their own: issuing sixteen-byte copies cost the walk's
// warps half as long again as their math (137 us with them, 89 without).
//
// RTX PRO 6000 Max-Q, us a layer over 2048 tokens, segment walk -> this (its records 22 more):
//     16 heads 1231 -> 91, 32 heads 1226 -> 94, 64 heads 198, 128 heads (eight packed runs of 16)
//     1331 -> 330; 16 heads over 128 tokens 91 -> 12
//
// 16 is the page: the f16 state class settles there and the prefix cache cuts there, so both fall on
// chunk ends. A run's bits depend on its rows and its start alone - not on what is packed beside it
// nor on the block shape.

#define PD_GB_M 16u                                            // tokens a chunk
#define PD_GB_CF (2u * PD_GB_M * PD_GB_M + 2u * PD_GB_M + 4u)  // floats a (chunk, head):
#define PD_GB_T 0u                                             //   T high, T low: f16 [t][j]
#define PD_GB_P (PD_GB_M * PD_GB_M)                            //   P high, P low
#define PD_GB_G (2u * PD_GB_M * PD_GB_M)                       //   G_t
#define PD_GB_E (PD_GB_G + PD_GB_M)                            //   G16 / G_t
#define PD_GB_G16 (PD_GB_E + PD_GB_M)
// words behind a token's row in shared memory: eight rows are read at once, four words of each, and
// rows a multiple of 32 words apart would meet in the same banks (the walk over 2048 tokens, feeding
// itself: 177 us, 137 with them apart)
#define PD_GB_PAD 4u
#define PD_GB_HALF (PD_GB_M * PD_GB_M)                         // a matrix's low half behind its high, in f16

// a run's first chunk record: the runs before it hold at most rows / 16 + 1 each
__device__ __forceinline__ size_t pd_gb_rec(uint32_t run_off, uint32_t r, uint32_t cc, uint32_t n_heads,
                                            uint32_t h) {
    return (((size_t)run_off / PD_GB_M + r + cc) * n_heads + h) * PD_GB_CF;
}
__device__ __forceinline__ uint32_t pd_gb_pk(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ float2 pd_gb_un(uint32_t p) {
    return __half22float2(*reinterpret_cast<const __half2*>(&p));
}
// what f16 left of a pair, in f16
__device__ __forceinline__ uint32_t pd_gb_rest(float lo, float hi, uint32_t p) {
    const float2 h = pd_gb_un(p);
    return pd_gb_pk(__fsub_rn(lo, h.x), __fsub_rn(hi, h.y));
}
// C [16, 8] += A [16, 16] B [16, 8]. With g = lane / 4 and t = 2 (lane % 4) a lane holds C's rows g,
// g + 8 at columns t, t + 1; A's rows g, g + 8 at columns t, t + 1 (a[0], a[1]) and t + 8, t + 9
// (a[2], a[3]); B's rows t, t + 1 (b0) and t + 8, t + 9 (b1) at column g.
__device__ __forceinline__ void pd_gb_mma(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// The chunks' records: grid (chunks of the longest run, heads, runs), 64 threads. A chunk past its
// run's end does nothing; a token past it inside the last chunk is a zero row under decay 1. Leaves a
// token's normalised k | q as f16 in the token's own q row - the same 512 bytes - where the walk
// reads them.
__global__ __launch_bounds__(64, 1) void pd_gdn_blk_coef_kernel(
        float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ gp,
        const uint32_t* __restrict__ run_off, const uint32_t* __restrict__ run_len, uint32_t max_run,
        uint32_t n_heads, float* __restrict__ cf) {
    constexpr uint32_t D = 128u, M = PD_GB_M, KQ = D + PD_GB_PAD;
    __shared__ __align__(16) uint32_t kq[M][KQ];   // k [64 pairs] | q
    __shared__ float g[M], be[M], L[M][M], T[M][M];
    const uint32_t cc = blockIdx.x, h = blockIdx.y, r = blockIdx.z, tid = threadIdx.x;
    const uint32_t off = run_off ? run_off[r] : 0u, len = run_len ? run_len[r] : max_run;
    if (cc * M >= len) return;
    const uint32_t nt = min(M, len - cc * M);
    const size_t th0 = (size_t)(off + cc * M) * n_heads + h;
#pragma unroll
    for (uint32_t it = 0; it < 8u; ++it) {   // eight values a piece
        const uint32_t p = it * 64u + tid, i = p >> 5, x = p & 15u;
        const bool isk = (p & 31u) < 16u;
        const size_t th = th0 + (size_t)(i < nt ? i : 0u) * n_heads;
        const float4* s = reinterpret_cast<const float4*>((isk ? k : q) + th * D + x * 8u);
        const float4 a = s[0], b = s[1];
        const float n = i < nt ? gp[th * 4u + (isk ? 3u : 2u)] : 0.f;
        *reinterpret_cast<uint4*>(&kq[i][(p & 31u) * 4u]) =
            make_uint4(pd_gb_pk(a.x * n, a.y * n), pd_gb_pk(a.z * n, a.w * n), pd_gb_pk(b.x * n, b.y * n),
                       pd_gb_pk(b.z * n, b.w * n));
    }
    if (tid < M) {
        const float4* s = reinterpret_cast<const float4*>(gp + (th0 + (size_t)(tid < nt ? tid : 0u) * n_heads) * 4u);
        const float4 a = *s;
        g[tid] = tid < nt ? a.x : 1.f;
        be[tid] = tid < nt ? a.y : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t it = 0; it < 8u; ++it) {
        const uint32_t p = it * 64u + tid, i = p >> 5, x = (p & 31u) * 4u;
        if (i < nt)
            *reinterpret_cast<uint4*>(q + (th0 + (size_t)i * n_heads) * D + x) = *reinterpret_cast<const uint4*>(&kq[i][x]);
    }
    float* rec = cf + pd_gb_rec(off, r, cc, n_heads, h);
    uint32_t* rp = reinterpret_cast<uint32_t*>(rec);
    {   // warp 0: k_t.k_j, warp 1: q_t.k_j, under the decay between the two tokens
        const uint32_t lane = tid & 31u, gr = lane >> 2, t2 = (lane & 3u) * 2u, wq = (tid >> 5) * 64u;
        float c[2][4];
#pragma unroll
        for (uint32_t i = 0; i < 2u; ++i)
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) c[i][j] = 0.f;
#pragma unroll
        for (uint32_t K = 0; K < 8u; ++K) {
            const uint32_t* pa = &kq[gr][wq + 8u * K + t2 / 2u];
            const uint32_t a[4] = {pa[0], pa[8u * KQ], pa[4], pa[8u * KQ + 4u]};
#pragma unroll
            for (uint32_t i = 0; i < 2u; ++i) {
                const uint32_t* pb = &kq[8u * i + gr][8u * K + t2 / 2u];
                pd_gb_mma(c[i], a, pb[0], pb[4]);
            }
        }
#pragma unroll
        for (uint32_t i = 0; i < 2u; ++i)
#pragma unroll
            for (uint32_t m = 0; m < 2u; ++m) {
                const uint32_t t = gr + 8u * m, j = 8u * i + t2;   // tokens j and j + 1 against token t
                float dec = 1.f;   // G_t / G_{j+1}
                for (uint32_t x = j + 2u; x <= t; ++x) dec *= g[x];
                const float lo = c[i][2u * m] * (j < t ? dec * g[j + 1u] : 1.f), hi = c[i][2u * m + 1u] * dec;
                if (wq == 0u) {
                    L[t][j] = j < t ? be[t] * lo : 0.f;
                    L[t][j + 1u] = j + 1u < t ? be[t] * hi : 0.f;
                } else {
                    const float x = j <= t ? lo : 0.f, y = j + 1u <= t ? hi : 0.f;
                    const uint32_t p = pd_gb_pk(x, y), at = (t * M + j) / 2u;
                    rp[PD_GB_P + at] = p;
                    rp[PD_GB_P + PD_GB_HALF / 2u + at] = pd_gb_rest(x, y, p);
                }
            }
    }
    __syncthreads();
    if (tid < M) {   // column tid of (I + L)^-1 diag(beta), by forward substitution
        float z[M];
#pragma unroll
        for (uint32_t t = 0; t < M; ++t) {
            float a = t == tid ? be[tid] : 0.f;
#pragma unroll
            for (uint32_t i = 0; i < M; ++i)
                if (i < t) a = __fmaf_rn(-L[t][i], z[i], a);
            z[t] = t < tid ? 0.f : a;
        }
#pragma unroll
        for (uint32_t t = 0; t < M; ++t) T[t][tid] = z[t];
        float upto = 1.f, after = 1.f;
        for (uint32_t i = 0; i <= tid; ++i) upto *= g[i];
        for (uint32_t i = tid + 1u; i < M; ++i) after *= g[i];
        rec[PD_GB_G + tid] = upto;
        rec[PD_GB_E + tid] = after;
        if (tid == M - 1u) rec[PD_GB_G16] = upto;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t it = 0; it < 2u; ++it) {
        const uint32_t at = it * 64u + tid, t = at >> 3, j = (at & 7u) * 2u;
        const uint32_t p = pd_gb_pk(T[t][j], T[t][j + 1u]);
        rp[PD_GB_T + at] = p;
        rp[PD_GB_T + PD_GB_HALF / 2u + at] = pd_gb_rest(T[t][j], T[t][j + 1u], p);
    }
}

// A block is two warps of 16 columns and two more that feed them. Four of columns a block are a
// third slower on one prompt (a step ends at a barrier); the two copying for themselves took 137 us
// where the pair takes 89, at 128 instructions of address arithmetic a chunk to the 16-byte copy.
#define PD_GB_COLS 32u
#define PD_GB_FEED 2u
// shared floats a staged token takes: its k | q and the block's own v columns; then the record
#define PD_GB_TOK (128u + PD_GB_COLS + PD_GB_PAD)
#define PD_GB_STAGE (PD_GB_M * PD_GB_TOK + PD_GB_CF)

// The walk: grid (heads, 128 / PD_GB_COLS, runs).
__global__ __launch_bounds__(2u * PD_GB_COLS + 32u * PD_GB_FEED, 1) void pd_gdn_blk_walk_kernel(
        const float* __restrict__ kq, const float* __restrict__ v, const float* __restrict__ cf,
        __half* __restrict__ state, float* __restrict__ out, const uint32_t* __restrict__ run_off,
        const uint32_t* __restrict__ run_len, const uint32_t* __restrict__ run_slot, uint32_t max_run,
        uint32_t n_heads, const uint32_t* __restrict__ cut_row, const uint32_t* __restrict__ cut_blob,
        float* __restrict__ snap, size_t snap_stride, size_t snap_off) {
    constexpr uint32_t D = 128u, M = PD_GB_M, W = PD_GB_COLS, TOK = PD_GB_TOK;
    constexpr uint32_t STG = PD_GB_STAGE;
    __shared__ __align__(16) float sh[2u * STG];
    const uint32_t h = blockIdx.x, r = blockIdx.z, tid = threadIdx.x;
    const uint32_t lane = tid & 31u, gr = lane >> 2, t2 = (lane & 3u) * 2u;
    const uint32_t b0 = blockIdx.y * W, cl = (tid >> 5) * 16u, c0 = b0 + cl;
    const uint32_t off = run_off ? run_off[r] : 0u, len = run_len ? run_len[r] : max_run;
    if (len == 0u) return;
    const size_t hoff = (size_t)h * D * D, th0 = (size_t)off * n_heads + h;
    const uint32_t n_chunks = (len + M - 1u) / M;

    if (tid >= 2u * W) {
        // the feeders: a chunk's copies are in before the barrier that hands it over, and the next
        // chunk's go where the one before it was read
        auto issue = [&](uint32_t cc) {
            if (cc < n_chunks) {
                float* buf = sh + (cc & 1u) * STG;
                constexpr uint32_t PT = (128u + W) / 4u;   // a token's pieces of 16 bytes
                for (uint32_t p = tid - 2u * W; p < M * PT; p += 32u * PD_GB_FEED) {
                    const uint32_t i = p / PT, x = p % PT;
                    const bool ok = cc * M + i < len;
                    const size_t th = th0 + (size_t)(ok ? cc * M + i : 0u) * n_heads;
                    pd_gdn_st_cp16(buf + i * TOK + x * 4u,
                                   x < 32u ? kq + th * D + x * 4u : v + th * D + b0 + (x - 32u) * 4u, ok);
                }
                const float* c = cf + pd_gb_rec(off, r, cc, n_heads, h);
                for (uint32_t p = tid - 2u * W; p < PD_GB_CF / 4u; p += 32u * PD_GB_FEED)
                    pd_gdn_st_cp16(buf + M * TOK + p * 4u, c + p * 4u, true);
            }
        };
        issue(0u);
        for (uint32_t cc = 0; cc < n_chunks; ++cc) {
            asm volatile("cp.async.wait_all;");
            __syncthreads();
            issue(cc + 1u);
        }
        return;
    }
    __half* s_head = state + (run_slot ? (size_t)run_slot[r] * n_heads * D * D : 0u) + hoff;

    // S^T, a tile [16 columns, 16 keys] at a time, held as the A operand it is read as
    uint32_t s[8][4];
    const auto elem = [&](__half* p, uint32_t K, uint32_t i) {
        return reinterpret_cast<uint16_t*>(p) + (size_t)(16u * K + t2 + (i >> 1) * 8u) * D + c0 + gr + (i & 1u) * 8u;
    };
#pragma unroll
    for (uint32_t K = 0; K < 8u; ++K)
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            const uint16_t* p = elem(s_head, K, i);
            s[K][i] = (uint32_t)p[0] | ((uint32_t)p[D] << 16);
        }
    auto store = [&](__half* to) {
#pragma unroll
        for (uint32_t K = 0; K < 8u; ++K)
#pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                uint16_t* p = elem(to, K, i);
                p[0] = (uint16_t)s[K][i];
                p[D] = (uint16_t)(s[K][i] >> 16);
            }
    };

    // C += (a + al) M^T for the [t][j] matrix at `m` of the record, high and low halves of both (the
    // two lows' product is below f32); C [16 columns, tokens 8 i + 0..7]
    const auto solve = [&](float c[4], const uint32_t a[4], const uint32_t al[4], const uint32_t* m, uint32_t i) {
        const uint32_t* w = m + (8u * i + gr) * (M / 2u) + t2 / 2u;
        const uint32_t* wl = w + PD_GB_HALF / 2u;
        pd_gb_mma(c, al, w[0], w[4]);
        pd_gb_mma(c, a, wl[0], wl[4]);
        pd_gb_mma(c, a, w[0], w[4]);
    };

    for (uint32_t cc = 0; cc < n_chunks; ++cc) {
        __syncthreads();
        const float* buf = sh + (cc & 1u) * STG;
        const float* rec = buf + M * TOK;
        const uint32_t* rp = reinterpret_cast<const uint32_t*>(rec);
        // S0^T k and S0^T q, tokens 0..7 and 8..15
        float x[2][4], y[2][4], d[2][4];
#pragma unroll
        for (uint32_t i = 0; i < 2u; ++i)
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) x[i][j] = y[i][j] = d[i][j] = 0.f;
#pragma unroll
        for (uint32_t K = 0; K < 8u; ++K)
#pragma unroll
            for (uint32_t i = 0; i < 2u; ++i) {
                const uint32_t* kr = reinterpret_cast<const uint32_t*>(buf + (8u * i + gr) * TOK) + 8u * K + t2 / 2u;
                pd_gb_mma(x[i], s[K], kr[0], kr[4]);
                pd_gb_mma(y[i], s[K], kr[64], kr[68]);
            }
        // d = T (v - G x)
        uint32_t a[4], al[4];
#pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) {
            const float g0 = rec[PD_GB_G + 8u * i + t2], g1 = rec[PD_GB_G + 8u * i + t2 + 1u];
            const float* vc = buf + (8u * i + t2) * TOK + 128u + cl + gr;
#pragma unroll
            for (uint32_t m = 0; m < 2u; ++m) {
                const float p = __fmaf_rn(-g0, x[i][2u * m], vc[8u * m]);
                const float w = __fmaf_rn(-g1, x[i][2u * m + 1u], vc[TOK + 8u * m]);
                a[2u * i + m] = pd_gb_pk(p, w);
                al[2u * i + m] = pd_gb_rest(p, w, a[2u * i + m]);
                y[i][2u * m] *= g0;
                y[i][2u * m + 1u] *= g1;
            }
        }
#pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) solve(d[i], a, al, rp + PD_GB_T, i);
        // o = G y + P d
        uint32_t e[4];
#pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) {
            const float e0 = rec[PD_GB_E + 8u * i + t2], e1 = rec[PD_GB_E + 8u * i + t2 + 1u];
#pragma unroll
            for (uint32_t m = 0; m < 2u; ++m) {
                const float p = d[i][2u * m], w = d[i][2u * m + 1u];
                a[2u * i + m] = pd_gb_pk(p, w);
                al[2u * i + m] = pd_gb_rest(p, w, a[2u * i + m]);
                e[2u * i + m] = pd_gb_pk(p * e0, w * e1);
            }
        }
#pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) {
            solve(y[i], a, al, rp + PD_GB_P, i);
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint32_t at = cc * M + 8u * i + t2 + (j & 1u);
                if (at < len) out[(th0 + (size_t)at * n_heads) * D + c0 + gr + (j >> 1) * 8u] = y[i][j];
            }
        }
        // S^T = G16 S^T + (d under G16 / G) k, settled in f16
        const float g16 = rec[PD_GB_G16];
#pragma unroll
        for (uint32_t K = 0; K < 8u; ++K)
#pragma unroll
            for (uint32_t i = 0; i < 2u; ++i) {
                const float2 p = pd_gb_un(s[K][2u * i]), w = pd_gb_un(s[K][2u * i + 1u]);
                float z[4] = {p.x * g16, p.y * g16, w.x * g16, w.y * g16};
                // k as [token, key]: two tokens' values of one key make a pair
                const uint16_t* kc = reinterpret_cast<const uint16_t*>(buf + t2 * TOK) + 16u * K + 8u * i + gr;
                pd_gb_mma(z, e, (uint32_t)kc[0] | ((uint32_t)kc[2u * TOK] << 16),
                          (uint32_t)kc[16u * TOK] | ((uint32_t)kc[18u * TOK] << 16));
                s[K][2u * i] = pd_gb_pk(z[0], z[1]);
                s[K][2u * i + 1u] = pd_gb_pk(z[2], z[3]);
            }
        if (cut_row != nullptr) {
            const uint32_t at = min((cc + 1u) * M, len);
            for (uint32_t i = 0; i < 3u; ++i)
                if (cut_row[3u * r + i] == at)
                    store((__half*)(snap + cut_blob[3u * r + i] * snap_stride + snap_off) + hoff);
        }
    }
    store(s_head);
}

// slot 1183: see the file's head. `run_off` null = one run of `max_run` rows from row 0 against
// `state`; else `n_runs` runs over `rows` rows, the longest `max_run`. A cut row is a multiple of 16
// or its run's end (the caller's to hold: others are not stored). `q` is consumed: its rows come
// back as the walk's f16 operands. `cf`: `cf_len` floats of scratch, at least (rows / 16 + runs) *
// heads * 548. gp as slot 1061's. -2 = not this state class.
PD_EXPORT
int pd_gated_delta_recurrent_blk(void* q, const void* k, const void* v, const void* gp, void* state,
                                 void* out, const void* run_off, const void* run_len,
                                 const void* run_slot, uint32_t n_runs, uint32_t rows,
                                 uint32_t max_run, uint32_t n_heads, uint32_t head_dim,
                                 const void* cut_row, const void* cut_blob, void* snap,
                                 uint64_t snap_stride, uint64_t snap_off, void* cf, uint64_t cf_len,
                                 void* stream) {
    if (pd_dns_state_class() != 2 || head_dim != 128u) return -2;
    if (n_runs == 0 || n_heads == 0 || max_run == 0) return 0;
    const bool one = run_off == nullptr;
    if ((gp == nullptr && out == nullptr) || cf == nullptr || max_run > rows) return cudaErrorInvalidValue;
    if (one ? n_runs != 1u : (run_len == nullptr || run_slot == nullptr)) return cudaErrorInvalidValue;
    if (cut_row != nullptr && (cut_blob == nullptr || snap == nullptr)) return cudaErrorInvalidValue;
    if (cf_len < (uint64_t)(rows / PD_GB_M + n_runs) * n_heads * PD_GB_CF) return cudaErrorInvalidValue;
    cudaStream_t st = (cudaStream_t)stream;
    const uint32_t *ro = (const uint32_t*)run_off, *rl = (const uint32_t*)run_len;
    if (gp != nullptr) pd_gdn_blk_coef_kernel<<<dim3((max_run + PD_GB_M - 1u) / PD_GB_M, n_heads, n_runs), 64u, 0u, st>>>(
        (float*)q, (const float*)k, (const float*)gp, ro, rl, max_run, n_heads, (float*)cf);
    if (out != nullptr) pd_gdn_blk_walk_kernel<<<dim3(n_heads, 128u / PD_GB_COLS, n_runs), 2u * PD_GB_COLS + 32u * PD_GB_FEED, 0u, st>>>(
        (const float*)q, (const float*)v, (const float*)cf, (__half*)state, (float*)out, ro, rl,
        (const uint32_t*)run_slot, max_run, n_heads, (const uint32_t*)cut_row, (const uint32_t*)cut_blob,
        (float*)snap, (size_t)snap_stride, (size_t)snap_off);
    return pd_launch_status();
}
