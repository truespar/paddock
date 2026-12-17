// slots 1235-1236, 1246: a run of a prompt's tokens through the linear attention,
// sixteen at a time, off its projections' rows in f16 - slot 1061's walk behind
// slot 1060's input pass and in front of slot 513's gated norm, re-associated,
// its products on the tensor cores.
//
// A value head's recurrence, for a token t with key k, query q (both unit
// norm), value v, decay g = exp(gate) and write weight b:
//
//   S <- g S ;  d = b (v - S' k) ;  S <- S + k d' ;  o = S' q / sqrt(D)
//
// is a chain over the tokens, and slot 1061 walks it so, in scalar work, a head
// on an SM. Over a chunk of C = 16 tokens it is matrix products but for one
// small triangle. With S the
// state before the chunk, R(j, t) the decays of tokens j + 1 .. t, and K, Q, V,
// X the chunk's keys, queries, values and outputs a column a token:
//
//   U = S' K,  W = S' Q                                  128 x 128 by 128 x 16
//   L[t][j] = b_t R(j, t) k_t.k_j   (j < t),   T = (I + L)^-1 diag(b)
//   E = V - U diag(R(-1, t)),   D = E T'                 128 x 16 by 16 x 16
//   H[t][j] = R(j, t) q_t.k_j       (j <= t),   X = W diag(R(-1, t)) + D H'
//   S <- R(-1, C-1) S + D diag(R(j, C-1)) K'             128 x 16 by 16 x 128
//
// so the state is read twice and written once a chunk, not sixteen times, and
// every product is an mma.sync m16n8k16 off f16 operands: the keys, the
// queries, d, and the state. Every sum is f32.
//
// One block a value head, 14 warps, two chunks under way at once. Six warps
// (PdGdnFront) make a chunk's operands while the eight that hold the state
// (PdGdnWalk, 16 columns each, 64 of its values a thread) take the chunk before
// it; the block meets once a chunk, where the two change places. The six,
// barriers of their own between the steps:
//   1. every thread two channels (128 of q, of k, of v): slot 1060's conv over
//      the staged raw rows and the three before them, its SiLU, the operands
//      laid out as the products' fragments;
//   2. three warps the Gram matrices k.k, q.k, q.q (whose diagonals are the
//      norms);
//   3. a warp the triangle (L and H a column a lane, then T by forward
//      substitution) and one the decays' products.
// The eight: U, W, D, X and the state.
//
// The layer's gated norm (slot 513: the rms over the head's 128, the norm
// weight, the sigmoid gate) ends the walk: a chunk's rows are normed behind the
// next chunk's first barrier, from registers, and land as the halves the out
// projection reads. No operand plane lies between the projections and that one.
// Or (slot 1246) they land in s8, as the out projection reads them in eight bits
// (gemm/s8_rows.cuh): a head of a row is a stretch of its columns, so a block
// finds the unit of each one itself, and the codes go a barrier later. A head
// whose values are no numbers lands zeros there, since a block does not know the
// row's others and cannot mark it (PdS8::NONE). Its state keeps a key or a value
// that is none; a query that alone is none leaves no trace.
//
// Where the state's class is f16 (abi.cuh, pd_dns_state_class 2) a thread holds
// its values in halves, two a word, which are the products' operands as they
// are, and rounds the sums of an update to them: once a chunk. In the f32 class
// the products read an image of the state, and the sums stay.
//
// Chunks sit at multiples of 16 of the SEQUENCE position (`lead`), where the
// prefix cache's pages and in-walk checkpoints end, so a run cut at such rows
// lands one launch's bits, and a resumed one the bits of the run it resumes,
// in either class: what is stored there is what the threads held. The window
// of raw rows behind a run is those halves widened.
//
// Not slot 1061's bits: the sums re-associate and the operands round to f16.
// Against double precision the rows and an f32 state are a half's rounding
// off: that state carries no product of its own image. The gate
// (tests/gpu_gdn_walk.rs) holds the launch to the walk by tokens, to 1.5e-3 in
// the f32 class and 4e-3 in the f16 one, over runs of up to 1,024 rows.
//
// Textually included by ../pack.cu after deltanet/core.cuh (its staging copies)
// and gemm/s8_rows.cuh; seated on GB10, where it was measured.
#pragma once

// a staged float of the gates; a token past the span's end stages none
__device__ __forceinline__ void pd_gdn_blk_cp4(float* smem, const float* g, bool ok) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(s), "l"(g),
                 "r"(ok ? 4u : 0u));
}

// a block's shared memory, in 4-byte words: one value head, sixteen tokens a
// chunk
struct PdGdnBlk {
    static constexpr uint32_t D = 128u;  // a head's width
    // tokens a chunk: a KV page's rows, and an MMA's
    static constexpr uint32_t C = 16u;
    // raw rows read before a chunk: taps - 1 at most
    static constexpr uint32_t TL = 3u;
    // channels: the key head's q and k, the head's v
    static constexpr uint32_t NCOL = 3u * D;
    // warps that hold the state: 16 columns each
    static constexpr uint32_t NSW = D / 16u;
    // warps that make the next chunk's operands: two channels a thread
    static constexpr uint32_t NFW = NCOL / 64u;
    static constexpr uint32_t NTH = (NSW + NFW) * 32u;
    // the ring's chunks and the words of a staged token's channels: whole 64 B
    // lines, on whose bounds in shared memory a copy has to land to come at the
    // memory's rate
    static constexpr uint32_t NB = 4u, TOKF = NCOL / 2u;
    static constexpr uint32_t GATE = NB * C * TOKF;       // [NB][C] {g, beta}
    static constexpr uint32_t GRAM = GATE + NB * C * 2u;  // [3][C][C] f32: k.k, q.k, q.q
    // [2][3][C] f32: two warps' own scalars of a token
    static constexpr uint32_t SCAL = GRAM + 3u * C * C;
    static constexpr uint32_t LT = SCAL + 6u * C;  // [C][C] f32: L by column
    // [NSW][C] f32: a warp's share of a row's square
    static constexpr uint32_t SUMS = LT + C * C;
    // [NSW][C] f32: the largest of its values of a normed row
    static constexpr uint32_t TOPS = SUMS + NSW * C;
    // two chunks' operands, the one the state takes and the one being made
    static constexpr uint32_t OPS = TOPS + NSW * C;
    static constexpr uint32_t KH = 0u;               // [4][C][32] f16: k, rows by `pd_gdn_kpos`
    static constexpr uint32_t QH = KH + C * D / 2u;  // q, the same
    // [4][64][8] f16: k by row, four tokens and four
    static constexpr uint32_t KT = QH + C * D / 2u;
    static constexpr uint32_t VT = KT + C * D / 2u;  // [4][D][4] f32: v, the same four tokens
    static constexpr uint32_t COEF = VT + C * D;     // [4][C] f32, tokens by `pd_gdn_tpos`
    static constexpr uint32_t TB = COEF + 4u * C;    // [C][C] f16: T, an MMA's B
    static constexpr uint32_t HB = TB + C * C / 2u;  // [C][C] f16: H, the same
    static constexpr uint32_t OP = HB + C * C / 2u;
    static constexpr uint32_t SMEM = (OPS + 2u * OP) * 4u;
};

// where a lane of an MMA finds its operands. Of 32 rows lane l (j = l & 3)
// takes 2j, 2j + 1, 2j + 8, 2j + 9 of each 16, both sixteens in a 16 B piece.
__device__ __forceinline__ constexpr uint32_t pd_gdn_kpos(uint32_t tok, uint32_t r) {
    return ((r >> 5) * PdGdnBlk::C + tok) * 32u + ((r >> 1) & 3u) * 8u + ((r >> 4) & 1u) * 4u +
           ((r >> 3) & 1u) * 2u + (r & 1u);
}
// sixteen tokens, the same order in one sixteen
__device__ __forceinline__ constexpr uint32_t pd_gdn_tpos(uint32_t t) {
    return ((t >> 1) & 3u) * 4u + ((t >> 3) & 1u) * 2u + (t & 1u);
}
// B of a product over sixteen sources k: lane (g = column n, j), both eights of
// n in a 16 B piece
__device__ __forceinline__ constexpr uint32_t pd_gdn_bpos(uint32_t n, uint32_t k) {
    return ((n & 7u) * 4u + ((k >> 1) & 3u)) * 8u + (n >> 3) * 4u + ((k >> 3) & 1u) * 2u + (k & 1u);
}
__device__ __forceinline__ uint32_t pd_gdn_h2(float a, float b) {
    const __half2 h = __float22half2_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t*>(&h);
}
// ...held to a half's range: d over the key's length leaves it where the key is
// next to nothing (the walk by tokens has that length on the key), and the
// state would keep the infinity, or what a zero of the key makes of it. What is
// no number stays none.
__device__ __forceinline__ uint32_t pd_gdn_held(float a, float b) {
    constexpr float most = 65504.0f;
    a = a > most ? most : a < -most ? -most : a;
    b = b > most ? most : b < -most ? -most : b;
    return pd_gdn_h2(a, b);
}
// two neighbours of the state, as its class has a thread hold them: floats, or
// the word of halves an MMA reads
__device__ __forceinline__ uint32_t pd_gdn_op(float2 p) { return pd_gdn_h2(p.x, p.y); }
__device__ __forceinline__ uint32_t pd_gdn_op(uint32_t p) { return p; }
__device__ __forceinline__ float2 pd_gdn_wide(float2 p) { return p; }
__device__ __forceinline__ float2 pd_gdn_wide(uint32_t p) {
    return __half22float2(*reinterpret_cast<const __half2*>(&p));
}
__device__ __forceinline__ void pd_gdn_hold(float2& p, float a, float b) { p = make_float2(a, b); }
__device__ __forceinline__ void pd_gdn_hold(uint32_t& p, float a, float b) { p = pd_gdn_h2(a, b); }
struct PdGdnC4 {
    float a, b, c, d;
};
__device__ __forceinline__ void pd_gdn_mma(PdGdnC4& c, const uint32_t (&a)[4], uint32_t b0,
                                           uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.a), "+f"(c.b), "+f"(c.c), "+f"(c.d)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// A barrier of `threads` of a block's, whole warps, beside __syncthreads' own
// (0)
__device__ __forceinline__ void pd_gdn_bar(uint32_t id, uint32_t threads) {
    asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
}

// Where the gated norm's rows land in s8: the codes [rows][hv][D] over the units
// xe [hv][xn], none of them further under `top` than PdS8::room. No value of a
// row passes 127 times 2^top: a block sees one head of it, not its largest.
struct PdGdnS8 {
    unsigned char* out;
    signed char* xe;
    uint32_t xn;
    int32_t top;
};
// qkv: the run's pre-conv rows [rows][2 hk D + hv D] (q of every key head, k,
// then v of every value head). w [2 hk D + hv D][taps]. win: the taps - 1 rows
// before the run, null for a fresh one. g, beta [rows][hv]. state [hv][D][D].
// out [rows][hv][D]: the gated norm of the outputs, off the gate plane z
// [rows][hv][D], which it may be (a thread writes what it read a chunk before),
// and the weight nw [D]; or o8, the same in s8. Rows [row0, row0 + n_tokens) of
// the run walk; row0
// sits at `lead` mod 16 of its sequence. Grid: value heads, head v on the key
// head v % hk where `tiled`, else v / (hv / hk).
struct PdGdnArgs {
    const __half *qkv, *z;
    const float *w, *win, *g, *beta, *nw;
    void* state;  // in its class: ST below
    __half* out;
    PdGdnS8 o8;
    float eps;
    uint32_t row0, lead, n_tokens, taps, hk, hv, tiled;
};

// The warps that make a chunk's operands, a chunk ahead of the state's
struct PdGdnFront {
    using Z = PdGdnBlk;
    static constexpr uint32_t D = Z::D, C = Z::C, TL = Z::TL, NB = Z::NB, TOKF = Z::TOKF,
                              NT = Z::NFW * 32u;
    const PdGdnArgs& a;
    float* const sm;
    const uint32_t tid, fw, lane, vh, kh, kdim, R, n_chunks;
    const uint32_t part, pch, my_ch;  // a thread's channels, pch and pch + 1: of q, of k, of v
    float taps_[2][4], tail[2][TL];

    __device__ __forceinline__ PdGdnFront(const PdGdnArgs& a_, float* sm_)
        : a(a_), sm(sm_), tid(threadIdx.x - Z::NSW * 32u), fw(tid >> 5), lane(tid & 31u),
          vh(blockIdx.x), kh(a_.tiled != 0u ? vh % a_.hk : vh / (a_.hv / a_.hk)), kdim(a_.hk * D),
          R(2u * kdim + a_.hv * D), n_chunks((a_.lead + a_.n_tokens + C - 1u) / C),
          part(tid / (D / 2u)), pch(tid % (D / 2u) * 2u),
          my_ch((part == 0u   ? kh * D
                 : part == 1u ? kdim + kh * D
                              : 2u * kdim + vh * D) +
                pch) {}

    // channel my_ch + e of the raw row `d` (1 .. 3) before the launch's first:
    // the run's own, the window's before the run, else nothing
    __device__ __forceinline__ float before(uint32_t d, uint32_t e) const {
        if (d == 0u || d > a.taps - 1u) return 0.0f;
        if (a.row0 >= d) return __half2float(a.qkv[(size_t)(a.row0 - d) * R + my_ch + e]);
        return a.win != nullptr ? a.win[(size_t)(a.taps - 1u + a.row0 - d) * R + my_ch + e] : 0.0f;
    }
    __device__ __forceinline__ void issue(uint32_t cc) const {
        if (cc < n_chunks) {
            float* const buf = sm + (cc % NB) * (C * TOKF);
            // a piece's channels; a token's pieces
            constexpr uint32_t PE = 8u, PP = Z::NCOL / PE;
            for (uint32_t p = tid; p < C * PP; p += NT) {
                const uint32_t i = p / PP, pc = p % PP, pp = pc / (D / PE), pq = pc % (D / PE);
                const uint32_t t = cc * C + i - a.lead;  // wraps before the launch's first row
                const bool ok = t < a.n_tokens;
                const __half* src = a.qkv + ((size_t)a.row0 + (ok ? t : 0u)) * R + pq * PE +
                                    (pp == 0u   ? kh * D
                                     : pp == 1u ? kdim + kh * D
                                                : 2u * kdim + vh * D);
                pd_gdn_st_cp16(buf + i * TOKF + pc * 4u, reinterpret_cast<const float*>(src), ok);
            }
            if (tid < C * 2u) {
                const uint32_t i = tid >> 1u;
                const uint32_t t = cc * C + i - a.lead;
                const bool ok = t < a.n_tokens;
                pd_gdn_blk_cp4(sm + Z::GATE + ((cc % NB) * C + i) * 2u + (tid & 1u),
                               ((tid & 1u) != 0u ? a.beta : a.g) +
                                   ((size_t)a.row0 + (ok ? t : 0u)) * a.hv + vh,
                               ok);
            }
        }
        asm volatile("cp.async.commit_group;");
    }
    __device__ __forceinline__ void run() {
        const uint32_t pmin = 4u - a.taps;  // a tap sits at the end of a four-wide window
        #pragma unroll
        for (uint32_t e = 0; e < 2u; ++e) {
            #pragma unroll
            for (uint32_t pl = 0; pl < 4u; ++pl)
                taps_[e][pl] = pl >= pmin ? a.w[(size_t)(my_ch + e) * a.taps + (pl - pmin)] : 0.0f;
            #pragma unroll
            // row r - 3 of the first chunk
            for (uint32_t r = 0; r < TL; ++r) tail[e][r] = before(a.lead + TL - r, e);
        }
        for (uint32_t c = 0; c + 1u < NB; ++c) issue(c);
        for (uint32_t cc = 0; cc < n_chunks; ++cc) {
            asm volatile("cp.async.wait_group %0;" ::"n"(NB - 2u));
            // the state's warps are done with the operands made here two chunks
            // ago
            __syncthreads();
            issue(cc + NB - 1u);  // over the rows of chunk cc - 1
            float* const op = sm + Z::OPS + (cc & 1u) * Z::OP;
            conv(cc, op);
            pd_gdn_bar(1u, NT);
            if (fw < 3u) gram(op);
            pd_gdn_bar(1u, NT);
            if (fw == 3u) triangle(cc, op);
            else if (fw == 4u) decays(cc, op);
        }
        __syncthreads();
        asm volatile("cp.async.wait_group 0;");
    }
    // slot 1060's conv and SiLU of two channels over the chunk, its results
    // where the products read them. A place without a token is 0.
    __device__ __forceinline__ void conv(uint32_t cc, float* op) {
        const float* const buf = sm + (cc % NB) * (C * TOKF);
        const uint32_t tb = cc * C - a.lead;  // token of place 0 (wraps in chunk 0)
        float x[2][TL + C], y[2][C];
        #pragma unroll
        for (uint32_t i = 0; i < C; ++i) {
            const float2 v = __half22float2(reinterpret_cast<const __half2*>(buf + i * TOKF)[tid]);
            x[0][TL + i] = v.x;
            x[1][TL + i] = v.y;
        }
        #pragma unroll
        for (uint32_t e = 0; e < 2u; ++e) {
            #pragma unroll
            for (uint32_t r = 0; r < TL; ++r) x[e][r] = tail[e][r];
            if (cc == 0u && a.lead != 0u) {
                #pragma unroll
                for (uint32_t i = 0; i < C; ++i)
                    if (i < a.lead && i + TL >= a.lead) x[e][TL + i] = before(a.lead - i, e);
            }
            #pragma unroll
            for (uint32_t r = 0; r < TL; ++r) tail[e][r] = x[e][C + r];
            #pragma unroll
            for (uint32_t i = 0; i < C; ++i) {
                float f = fmaf(taps_[e][1], x[e][i + 1u], taps_[e][0] * x[e][i]);
                f = fmaf(taps_[e][3], x[e][i + 3u], fmaf(taps_[e][2], x[e][i + 2u], f));
                f *= pd_q4x_sig_approx(f);
                y[e][i] = tb + i < a.n_tokens ? f : 0.0f;
            }
        }
        if (part < 2u) {
            __half* const row = reinterpret_cast<__half*>(op + (part == 0u ? Z::QH : Z::KH));
            #pragma unroll
            for (uint32_t i = 0; i < C; ++i)
                *reinterpret_cast<uint32_t*>(row + pd_gdn_kpos(i, pch)) =
                    pd_gdn_h2(y[0][i], y[1][i]);
            if (part == 1u) {
                __half* const kt = reinterpret_cast<__half*>(op + Z::KT);
                #pragma unroll
                for (uint32_t e = 0; e < 2u; ++e)
                    #pragma unroll
                    for (uint32_t j = 0; j < 4u; ++j)
                        *reinterpret_cast<uint2*>(
                            kt + (j * 64u + (pch >> 4) * 8u + (pch + e & 7u)) * 8u +
                            (pch >> 3 & 1u) * 4u) =
                            make_uint2(pd_gdn_h2(y[e][2u * j], y[e][2u * j + 1u]),
                                       pd_gdn_h2(y[e][2u * j + 8u], y[e][2u * j + 9u]));
            }
        } else {
            #pragma unroll
            for (uint32_t e = 0; e < 2u; ++e)
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j)
                    *reinterpret_cast<float4*>(op + Z::VT + (j * D + pch + e) * 4u) = make_float4(
                        y[e][2u * j], y[e][2u * j + 1u], y[e][2u * j + 8u], y[e][2u * j + 9u]);
        }
    }
    // the chunk's keys and queries against each other: k.k, q.k and (its
    // diagonal) q.q, a warp each, [16 tokens][8 tokens] a product
    __device__ __forceinline__ void gram(const float* op) const {
        const uint32_t lg = lane >> 2u, lj = lane & 3u;
        const __half* const ap =
            reinterpret_cast<const __half*>(op + (fw == 0u ? Z::KH : Z::QH)) + lg * 32u + lj * 8u;
        const __half* const bp =
            reinterpret_cast<const __half*>(op + (fw == 2u ? Z::QH : Z::KH)) + lg * 32u + lj * 8u;
        PdGdnC4 c0 = {0, 0, 0, 0}, c1 = {0, 0, 0, 0};
        #pragma unroll
        for (uint32_t uu = 0; uu < 4u; ++uu) {
            const uint4 a0 = *reinterpret_cast<const uint4*>(ap + uu * C * 32u);
            const uint4 a1 = *reinterpret_cast<const uint4*>(ap + (uu * C + 8u) * 32u);
            const uint4 b0 = *reinterpret_cast<const uint4*>(bp + uu * C * 32u);
            const uint4 b1 = *reinterpret_cast<const uint4*>(bp + (uu * C + 8u) * 32u);
            const uint32_t ae[4] = {a0.x, a1.x, a0.y, a1.y}, ao[4] = {a0.z, a1.z, a0.w, a1.w};
            pd_gdn_mma(c0, ae, b0.x, b0.y);
            pd_gdn_mma(c1, ae, b1.x, b1.y);
            pd_gdn_mma(c0, ao, b0.z, b0.w);
            pd_gdn_mma(c1, ao, b1.z, b1.w);
        }
        float* const gp = sm + Z::GRAM + fw * C * C;
        *reinterpret_cast<float2*>(gp + lg * C + lj * 2u) = make_float2(c0.a, c0.b);
        *reinterpret_cast<float2*>(gp + (lg + 8u) * C + lj * 2u) = make_float2(c0.c, c0.d);
        *reinterpret_cast<float2*>(gp + lg * C + 8u + lj * 2u) = make_float2(c1.a, c1.b);
        *reinterpret_cast<float2*>(gp + (lg + 8u) * C + 8u + lj * 2u) = make_float2(c1.c, c1.d);
    }
    // a token's scalars, a lane each: its decay, beta over the key's length,
    // one over the query's; into `sc` and back as every token's decay
    __device__ __forceinline__ void scalars(uint32_t cc, float* sc, float (&gm)[C], float& bj,
                                            float& rk, float& rq) const {
        const uint32_t j = lane & 15u, tb = cc * C - a.lead;
        const float* const gram = sm + Z::GRAM;
        const bool on = tb + j < a.n_tokens;
        const float* const gb = sm + Z::GATE + ((cc % NB) * C + j) * 2u;
        bj = on ? gb[1] : 0.0f;
        const float gj = on ? expf(gb[0]) : 1.0f;
        rk = rsqrtf(gram[j * C + j] + 1e-6f);
        rq = rsqrtf(gram[2u * C * C + j * C + j] + 1e-6f) * 0.08838834764831845f;  // 1 / sqrt(D)
        if (lane < 16u) {
            sc[j] = gj;
            sc[C + j] = bj * rk;
            sc[2u * C + j] = rq;
        }
        __syncwarp();
        #pragma unroll
        for (uint32_t b = 0; b < C; b += 4u) {
            const float4 v = *reinterpret_cast<const float4*>(sc + b);
            gm[b] = v.x;
            gm[b + 1u] = v.y;
            gm[b + 2u] = v.z;
            gm[b + 3u] = v.w;
        }
    }
    // L[t][j] = beta_t k_t.k_j (t > j) and H[t][j] = q_t.k_j (t >= j), both by
    // the decays between j and t: a column a lane, L the low sixteen; then T =
    // (I + L)^-1 diag(beta), a column a lane
    __device__ __forceinline__ void triangle(uint32_t cc, float* op) const {
        const uint32_t j = lane & 15u;
        const bool low = lane < 16u;
        float* const sc = sm + Z::SCAL;
        float gm[C], bj, rk, rq;
        scalars(cc, sc, gm, bj, rk, rq);
        const float* const cs = sc + (low ? C : 2u * C);
        const float* const gp = sm + Z::GRAM + lane + (low ? 0u : C * C - 16u);
        __half* const hp = reinterpret_cast<__half*>(op + Z::HB);
        float* const lp = sm + Z::LT;
        float v[C], r = rk;
        #pragma unroll
        for (uint32_t b = 0; b < C; b += 4u) {
            const float4 f = *reinterpret_cast<const float4*>(cs + b);
            const float ca[4] = {f.x, f.y, f.z, f.w};
            #pragma unroll
            for (uint32_t e = 0; e < 4u; ++e) {
                const uint32_t t = b + e;
                if (t > j) r *= gm[t];
                v[t] = ca[e] * gp[t * C] * r;
            }
        }
        if (low) {
            #pragma unroll
            for (uint32_t b = 0; b < C; b += 4u)
                *reinterpret_cast<float4*>(lp + j * C + b) =
                    make_float4(v[b], v[b + 1u], v[b + 2u], v[b + 3u]);
        } else {
            #pragma unroll
            for (uint32_t t = 0; t < C; ++t)
                hp[pd_gdn_bpos(t, j)] = __float2half_rn(t >= j ? v[t] : 0.0f);
        }
        __syncwarp();
        if (low) {
            float x[C];
            #pragma unroll
            for (uint32_t t = 0; t < C; ++t) x[t] = t == j ? bj : 0.0f;
            #pragma unroll
            for (uint32_t t = 0; t + 1u < C; ++t) {
                #pragma unroll
                for (uint32_t b = 0; b < C; b += 4u) {
                    if (b + 3u <= t) continue;
                    const float4 l = *reinterpret_cast<const float4*>(lp + t * C + b);
                    if (b > t) x[b] = fmaf(-l.x, x[t], x[b]);
                    if (b + 1u > t) x[b + 1u] = fmaf(-l.y, x[t], x[b + 1u]);
                    if (b + 2u > t) x[b + 2u] = fmaf(-l.z, x[t], x[b + 2u]);
                    x[b + 3u] = fmaf(-l.w, x[t], x[b + 3u]);
                }
            }
            __half* const tp = reinterpret_cast<__half*>(op + Z::TB);
            #pragma unroll
            for (uint32_t t = 0; t < C; ++t) tp[pd_gdn_bpos(t, j)] = __float2half_rn(x[t]);
        }
    }
    // the decays up to a token, after it, and over the chunk
    __device__ __forceinline__ void decays(uint32_t cc, float* op) const {
        const uint32_t j = lane & 15u;
        float gm[C], bj, rk, rq;
        scalars(cc, sm + Z::SCAL + 3u * C, gm, bj, rk, rq);
        if (lane >= 16u) return;
        float p0 = 1.0f, r = 1.0f;
        #pragma unroll
        for (uint32_t t = 0; t < C; ++t) {
            if (t <= j) p0 *= gm[t];
            else r *= gm[t];
        }
        float* const cf = op + Z::COEF + pd_gdn_tpos(j);
        cf[0] = p0 * rk;
        cf[C] = p0 * rq;
        cf[2u * C] = r * rk;
        cf[3u * C] = p0 * r;
    }
};

// The warps that hold the state, sixteen of its columns each. S8: the rows land
// in o8
template <typename ST, bool S8>
struct PdGdnWalk {
    using Z = PdGdnBlk;
    static constexpr uint32_t D = Z::D, C = Z::C, NSW = Z::NSW, NT = NSW * 32u;
    const PdGdnArgs& a;
    float* const sm;
    const uint32_t wi, lane, vh, lg, lj, hcol, n_chunks;  // a thread's columns: hcol, hcol + 8
    float nw0, nw1;
    // the state as an MMA's A over the columns, and its C: [sixteen
    // rows][column hcol, hcol + 8][rows 2j and 2j + 1, 2j + 8 and 2j + 9]
    typename std::conditional<sizeof(ST) == 2u, uint32_t, float2>::type s[8][2][2];
    float ov[4][2];  // a chunk's rows until they land
    // their gates (widened where they are read: a thread would wait for them
    // here)
    __half zv[4][2];

    __device__ __forceinline__ PdGdnWalk(const PdGdnArgs& a_, float* sm_)
        : a(a_), sm(sm_), wi(threadIdx.x >> 5), lane(threadIdx.x & 31u), vh(blockIdx.x),
          lg(lane >> 2), lj(lane & 3u), hcol(wi * 16u + lg),
          n_chunks((a_.lead + a_.n_tokens + C - 1u) / C) {}

    // the first of a pair; the other is a row on
    __device__ __forceinline__ ST* held(uint32_t u, uint32_t c, uint32_t p) const {
        return static_cast<ST*>(a.state) + ((size_t)vh * D + (u * 16u + lj * 2u + p * 8u)) * D +
               hcol + c * 8u;
    }
    // a token's place in the chunk for x = 0 .. 3 of a lane's four
    __device__ __forceinline__ uint32_t place(uint32_t x) const {
        return lj * 2u + (x >> 1) * 8u + (x & 1u);
    }

    __device__ __forceinline__ void run() {
        #pragma unroll
        for (uint32_t u = 0; u < 8u; ++u)
            #pragma unroll
            for (uint32_t c = 0; c < 2u; ++c)
                #pragma unroll
                for (uint32_t p = 0; p < 2u; ++p) {
                    const ST* const at = held(u, c, p);
                    pd_gdn_hold(s[u][c][p], float(at[0]), float(at[D]));
                }
        nw0 = a.nw[hcol];
        nw1 = a.nw[hcol + 8u];
        __syncthreads();
        for (uint32_t cc = 0; cc < n_chunks; ++cc) {
            __syncthreads();  // the chunk's operands are made
            chunk(cc, sm + Z::OPS + (cc & 1u) * Z::OP);
        }
        pd_gdn_bar(2u, NT);
        finish((n_chunks - 1u) * C - a.lead);
        if (S8) {
            pd_gdn_bar(2u, NT);
            land((n_chunks - 1u) * C - a.lead);
        }
        #pragma unroll
        for (uint32_t u = 0; u < 8u; ++u)
            #pragma unroll
            for (uint32_t c = 0; c < 2u; ++c)
                #pragma unroll
                for (uint32_t p = 0; p < 2u; ++p) {
                    ST* const at = held(u, c, p);
                    const float2 v = pd_gdn_wide(s[u][c][p]);
                    at[0] = ST(v.x);
                    at[D] = ST(v.y);
                }
    }
    __device__ __forceinline__ void chunk(uint32_t cc, const float* op) {
        const uint32_t tb = cc * C - a.lead;  // token of place 0 (wraps in chunk 0)
        if (cc != 0u) finish(tb - C);
        #pragma unroll
        // asked for early, read once the chunk's rows are normed
        for (uint32_t x = 0; x < 4u; ++x) {
            const uint32_t t = tb + place(x);
            const __half* const zp =
                a.z + (((size_t)a.row0 + (t < a.n_tokens ? t : 0u)) * a.hv + vh) * D + hcol;
            zv[x][0] = zp[0];
            zv[x][1] = zp[8];
        }
        // S' k and S' q: [16 columns][128 rows] by [128 rows][16 tokens]
        PdGdnC4 pk[2] = {{0, 0, 0, 0}, {0, 0, 0, 0}}, pq[2] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        const __half* const kp = reinterpret_cast<const __half*>(op + Z::KH) + lg * 32u + lj * 8u;
        const __half* const qp = reinterpret_cast<const __half*>(op + Z::QH) + lg * 32u + lj * 8u;
        #pragma unroll
        for (uint32_t uu = 0; uu < 4u; ++uu) {
            uint4 b[2][2];
            #pragma unroll
            for (uint32_t h = 0; h < 2u; ++h) {
                b[0][h] = *reinterpret_cast<const uint4*>(kp + (uu * C + h * 8u) * 32u);
                b[1][h] = *reinterpret_cast<const uint4*>(qp + (uu * C + h * 8u) * 32u);
            }
            #pragma unroll
            for (uint32_t o = 0; o < 2u; ++o) {
                const uint32_t u = uu * 2u + o;
                const uint32_t f[4] = {pd_gdn_op(s[u][0][0]), pd_gdn_op(s[u][1][0]),
                                       pd_gdn_op(s[u][0][1]), pd_gdn_op(s[u][1][1])};
                #pragma unroll
                for (uint32_t h = 0; h < 2u; ++h) {
                    pd_gdn_mma(pk[h], f, o == 0u ? b[0][h].x : b[0][h].z,
                               o == 0u ? b[0][h].y : b[0][h].w);
                    pd_gdn_mma(pq[h], f, o == 0u ? b[1][h].x : b[1][h].z,
                               o == 0u ? b[1][h].y : b[1][h].w);
                }
            }
        }
        pd_gdn_bar(2u, NT);  // past `finish`: the sums are read, the tops written
        if (S8 && cc != 0u) land(tb - C);
        const float* const cf = op + Z::COEF + lj * 4u;
        const float4 ce = *reinterpret_cast<const float4*>(cf),
                     co = *reinterpret_cast<const float4*>(cf + C),
                     cu = *reinterpret_cast<const float4*>(cf + 2u * C);
        const float all = cf[3u * C];
        const float4 v0 = *reinterpret_cast<const float4*>(op + Z::VT + (lj * D + hcol) * 4u);
        const float4 v1 = *reinterpret_cast<const float4*>(op + Z::VT + (lj * D + hcol + 8u) * 4u);
        const uint32_t ea[4] = {pd_gdn_h2(fmaf(-ce.x, pk[0].a, v0.x), fmaf(-ce.y, pk[0].b, v0.y)),
                                pd_gdn_h2(fmaf(-ce.x, pk[0].c, v1.x), fmaf(-ce.y, pk[0].d, v1.y)),
                                pd_gdn_h2(fmaf(-ce.z, pk[1].a, v0.z), fmaf(-ce.w, pk[1].b, v0.w)),
                                pd_gdn_h2(fmaf(-ce.z, pk[1].c, v1.z), fmaf(-ce.w, pk[1].d, v1.w))};
        const uint4 tw = *reinterpret_cast<const uint4*>(
            reinterpret_cast<const __half*>(op + Z::TB) + lane * 8u);
        const uint4 hw = *reinterpret_cast<const uint4*>(
            reinterpret_cast<const __half*>(op + Z::HB) + lane * 8u);
        PdGdnC4 d0 = {0, 0, 0, 0}, d1 = {0, 0, 0, 0};
        pd_gdn_mma(d0, ea, tw.x, tw.y);
        pd_gdn_mma(d1, ea, tw.z, tw.w);
        const uint32_t da[4] = {pd_gdn_h2(d0.a, d0.b), pd_gdn_h2(d0.c, d0.d), pd_gdn_h2(d1.a, d1.b),
                                pd_gdn_h2(d1.c, d1.d)};
        PdGdnC4 o0 = {co.x * pq[0].a, co.y * pq[0].b, co.x * pq[0].c, co.y * pq[0].d};
        PdGdnC4 o1 = {co.z * pq[1].a, co.w * pq[1].b, co.z * pq[1].c, co.w * pq[1].d};
        pd_gdn_mma(o0, da, hw.x, hw.y);
        pd_gdn_mma(o1, da, hw.z, hw.w);
        const uint32_t du[4] = {
            pd_gdn_held(cu.x * d0.a, cu.y * d0.b), pd_gdn_held(cu.x * d0.c, cu.y * d0.d),
            pd_gdn_held(cu.z * d1.a, cu.w * d1.b), pd_gdn_held(cu.z * d1.c, cu.w * d1.d)};
        ov[0][0] = o0.a;
        ov[0][1] = o0.c;
        ov[1][0] = o0.b;
        ov[1][1] = o0.d;
        ov[2][0] = o1.a;
        ov[2][1] = o1.c;
        ov[3][0] = o1.b;
        ov[3][1] = o1.d;
        float q[4];
        #pragma unroll
        for (uint32_t x = 0; x < 4u; ++x) q[x] = fmaf(ov[x][0], ov[x][0], ov[x][1] * ov[x][1]);
        #pragma unroll
        for (uint32_t m = 4u; m < 32u; m <<= 1)
            #pragma unroll
            for (uint32_t x = 0; x < 4u; ++x) q[x] += __shfl_xor_sync(0xffffffffu, q[x], m);
        if (lg == 0u)
            *reinterpret_cast<float4*>(sm + Z::SUMS + wi * C + lj * 4u) =
                make_float4(q[0], q[1], q[2], q[3]);
        // the state: [16 columns][8 rows] += d [16 columns][16 tokens] by k [16
        // tokens][8 rows]
        #pragma unroll
        for (uint32_t u = 0; u < 8u; ++u) {
            const uint4 b = *reinterpret_cast<const uint4*>(
                reinterpret_cast<const __half*>(op + Z::KT) + (lj * 64u + u * 8u + lg) * 8u);
            #pragma unroll
            for (uint32_t o = 0; o < 2u; ++o) {
                const float2 s0 = pd_gdn_wide(s[u][0][o]), s1 = pd_gdn_wide(s[u][1][o]);
                PdGdnC4 c = {s0.x * all, s0.y * all, s1.x * all, s1.y * all};
                pd_gdn_mma(c, du, o == 0u ? b.x : b.z, o == 0u ? b.y : b.w);
                pd_gdn_hold(s[u][0][o], c.a, c.b);
                pd_gdn_hold(s[u][1][o], c.c, c.d);
            }
        }
    }
    // the gated norm of the chunk whose token of place 0 is tb, a barrier
    // behind its sums
    __device__ __forceinline__ void finish(uint32_t tb) {
        float4 q = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t k = 0; k < NSW; ++k) {
            const float4 f = *reinterpret_cast<const float4*>(sm + Z::SUMS + k * C + lj * 4u);
            q.x += f.x;
            q.y += f.y;
            q.z += f.z;
            q.w += f.w;
        }
        const float qq[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (uint32_t x = 0; x < 4u; ++x) {
            const uint32_t t = tb + place(x);
            const bool ok = t < a.n_tokens;
            if (!ok && !S8) continue;
            const float inv = rsqrtf(qq[x] * (1.0f / (float)D) + a.eps);
            const __half h0 =
                __float2half_rn(nw0 * (ov[x][0] * inv) * pd_q4x_sig_approx(__half2float(zv[x][0])));
            const __half h1 =
                __float2half_rn(nw1 * (ov[x][1] * inv) * pd_q4x_sig_approx(__half2float(zv[x][1])));
            if (S8) {  // (kept till the block knows the row's largest)
                ov[x][0] = ok ? __half2float(h0) : 0.0f;
                ov[x][1] = ok ? __half2float(h1) : 0.0f;
            } else {
                __half* const o = a.out + (((size_t)a.row0 + t) * a.hv + vh) * D + hcol;
                o[0] = h0;
                o[8] = h1;
            }
        }
        if (S8) tops();
    }
    // S8: a warp's largest of those rows
    __device__ __forceinline__ void tops() const {
        float m[4];
        #pragma unroll
        for (uint32_t x = 0; x < 4u; ++x) m[x] = fmaxf(fabsf(ov[x][0]), fabsf(ov[x][1]));
        #pragma unroll
        for (uint32_t h = 4u; h < 32u; h <<= 1)
            #pragma unroll
            for (uint32_t x = 0; x < 4u; ++x)
                m[x] = fmaxf(m[x], __shfl_xor_sync(0xffffffffu, m[x], h));
        if (lg == 0u)
            *reinterpret_cast<float4*>(sm + Z::TOPS + wi * C + lj * 4u) =
                make_float4(m[0], m[1], m[2], m[3]);
    }
    // S8: their codes, a barrier behind `finish`
    __device__ __forceinline__ void land(uint32_t tb) const {
        float4 m = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t k = 0; k < NSW; ++k) {
            const float4 f = *reinterpret_cast<const float4*>(sm + Z::TOPS + k * C + lj * 4u);
            m.x = fmaxf(m.x, f.x);
            m.y = fmaxf(m.y, f.y);
            m.z = fmaxf(m.z, f.z);
            m.w = fmaxf(m.w, f.w);
        }
        const float mm[4] = {m.x, m.y, m.z, m.w};
        const int32_t least = max(a.o8.top - PdS8::room(a.hv * D), -126);
        #pragma unroll
        for (uint32_t x = 0; x < 4u; ++x) {
            const uint32_t t = tb + place(x);
            if (t >= a.n_tokens) continue;
            const int32_t u = max(pd_s8_unit(mm[x]), least);
            const float inv = pd_s8_pow2(-u);
            unsigned char* const o = a.o8.out + (((size_t)a.row0 + t) * a.hv + vh) * D + hcol;
            o[0] = (unsigned char)pd_s8_code(ov[x][0] * inv);
            o[8] = (unsigned char)pd_s8_code(ov[x][1] * inv);
            if (wi == 0u && lg == 0u) a.o8.xe[(size_t)vh * a.o8.xn + a.row0 + t] = (signed char)u;
        }
    }
};

template <typename ST, bool S8>
__global__ __launch_bounds__(PdGdnBlk::NTH, 1) void pd_q4x_gdn_seg_blk_kernel(const PdGdnArgs a) {
    extern __shared__ __align__(128) float pd_gdn_blk_sh[];
    if (threadIdx.x < PdGdnBlk::NSW * 32u) PdGdnWalk<ST, S8>(a, pd_gdn_blk_sh).run();
    else PdGdnFront(a, pd_gdn_blk_sh).run();
}

// slot 1236: whether slot 1235 walks heads of this shape here: elected on cc
// 12.1 (GB10), where it was measured, for value heads two a key head, all 128
// wide, at most 4 taps, and a state in f32 or f16. PADDOCK_GDN_BLK pins the
// device on (1) or off (0) anywhere; read once.
PD_EXPORT int pd_q4x_gdn_seg_blk_takes(uint32_t k_heads, uint32_t v_heads, uint32_t k_dim,
                                       uint32_t v_dim, uint32_t taps) {
    static int on = -1;
    if (on < 0) {
        const char* e = pd_env("PADDOCK_GDN_BLK");
        on = (e != nullptr && *e != '\0') ? (atoi(e) != 0) : pd_f16_blk_gb10();
    }
    const int cls = pd_dns_state_class();
    return on != 0 && (cls == 0 || cls == 2) && k_dim == PdGdnBlk::D && v_dim == PdGdnBlk::D &&
           taps >= 1u && taps <= 4u && k_heads >= 1u && v_heads == 2u * k_heads;
}

template <typename ST, bool S8>
static int pd_gdn_blk_launch(const PdGdnArgs& a, cudaStream_t stream) {
    static_assert(PdGdnBlk::SMEM <= 101376u,
                  "a block's shared memory is the device's opt-in at most");
    static const bool sized = cudaFuncSetAttribute(pd_q4x_gdn_seg_blk_kernel<ST, S8>,
                                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                   PdGdnBlk::SMEM) == cudaSuccess;
    if (!sized) return cudaErrorInvalidConfiguration;
    pd_q4x_gdn_seg_blk_kernel<ST, S8><<<a.hv, PdGdnBlk::NTH, PdGdnBlk::SMEM, stream>>>(a);
    return pd_launch_status();
}

// The rows to `out`, or where it has one to o8. -1 where slot 1236 does not take
// the shape.
static int pd_gdn_blk_go(const void* qkv, const void* w, const void* win, const void* g,
                         const void* beta, void* state, const void* z, const void* norm_w,
                         void* out, const PdGdnS8& o8, float eps, uint32_t row0, uint32_t lead,
                         uint32_t n_tokens, uint32_t taps, uint32_t k_heads, uint32_t v_heads,
                         uint32_t k_dim, uint32_t v_dim, uint32_t tiled, void* stream) {
    if (n_tokens == 0) return 0;
    if (pd_q4x_gdn_seg_blk_takes(k_heads, v_heads, k_dim, v_dim, taps) == 0 ||
        lead >= PdGdnBlk::C)
        return -1;
    const PdGdnArgs a = {(const __half*)qkv,
                         (const __half*)z,
                         (const float*)w,
                         (const float*)win,
                         (const float*)g,
                         (const float*)beta,
                         (const float*)norm_w,
                         state,
                         (__half*)out,
                         o8,
                         eps,
                         row0,
                         lead,
                         n_tokens,
                         taps,
                         k_heads,
                         v_heads,
                         tiled};
    const bool half = pd_dns_state_class() == 2, s8 = o8.out != nullptr;
    const auto go = half ? (s8 ? pd_gdn_blk_launch<__half, true> : pd_gdn_blk_launch<__half, false>)
                         : (s8 ? pd_gdn_blk_launch<float, true> : pd_gdn_blk_launch<float, false>);
    return go(a, (cudaStream_t)stream);
}

// slot 1235: see the kernel.
PD_EXPORT
int pd_q4x_gdn_seg_blk(const void* qkv, const void* w, const void* win, const void* g,
                       const void* beta, void* state, const void* z, const void* norm_w, void* out,
                       float eps, uint32_t row0, uint32_t lead, uint32_t n_tokens, uint32_t taps,
                       uint32_t k_heads, uint32_t v_heads, uint32_t k_dim, uint32_t v_dim,
                       uint32_t tiled, void* stream) {
    return pd_gdn_blk_go(qkv, w, win, g, beta, state, z, norm_w, out, {}, eps, row0, lead, n_tokens,
                         taps, k_heads, v_heads, k_dim, v_dim, tiled, stream);
}

// slot 1246: slot 1235 landing the rows in s8, the bytes slot 1243 makes of its
// halves under the same `top`: x8 [rows][hv * D] over xe [hv][xn], `xn` the rows
// of the planes to a whole 16. -1 also where a row's stretches are not its heads.
PD_EXPORT
int pd_q4x_gdn_seg_blk_s8(const void* qkv, const void* w, const void* win, const void* g,
                          const void* beta, void* state, const void* z, const void* norm_w,
                          void* x8, void* xe, uint32_t xn, int32_t top, float eps, uint32_t row0,
                          uint32_t lead, uint32_t n_tokens, uint32_t taps, uint32_t k_heads,
                          uint32_t v_heads, uint32_t k_dim, uint32_t v_dim, uint32_t tiled,
                          void* stream) {
    if (x8 == nullptr || xe == nullptr || v_heads * v_dim > PdS8::MAX_IN ||
        PdS8::seg(v_heads * v_dim) != PdGdnBlk::D)
        return -1;
    return pd_gdn_blk_go(qkv, w, win, g, beta, state, z, norm_w, nullptr,
                         {(unsigned char*)x8, (signed char*)xe, xn, top}, eps, row0, lead, n_tokens,
                         taps, k_heads, v_heads, k_dim, v_dim, tiled, stream);
}
