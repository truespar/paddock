// attn/qsa_append.cuh - what a decode walk's rows leave in an attention layer's
// caches, and what their indexer asks with, in one launch off the k | v | index
// projections (slot 1193).
// Textually-included segment of the single pack translation unit.
// Not standalone-compilable: include order is defined by ../pack.cu.
//
// Include after abi.cuh (pd_pdl_go) and attn/qsa.cuh (pd_qsa_bf16r).
//
// Nine launches stood between the projections and the block scores of a decode
// walk's layer - k's norm, its rotary positions, the two appends, the index
// query's norm and its positions, the pooled key, its positions and its append
// - for rows of 13 KB each. Here a row is a block and each of its pieces a
// warp: a kv head of k or of v, two index queries, the raw key with the pooled
// one. No warp waits for another. A lane has every 32nd value from its own
// number on, so that the two values a rotary pair turns (p and p + 32) meet in
// one lane and a warp writes whole sectors.
// Roundings are those of the launches it stands for: k and v to e4m3 out of
// f32, the index queries and pooled keys to bf16 after their norm, a pooled
// key's four raw ones and their mean too, and the key once more after its turn.

struct PdQsaAppend {
    // kv heads, a head's width, what of it turns; tokens a block
    static constexpr uint32_t KVH = 2u, HD = 256u, ROT = 64u, TOK = 4u;
    // the indexer's query heads, its width
    static constexpr uint32_t IQ = 4u, ID = 128u;
    // a row of k or v; of the index projection: its queries, then a raw key
    static constexpr uint32_t KV = KVH * HD, LD = (IQ + 1u) * ID;
    static constexpr uint32_t WARPS = 2u * KVH + IQ / 2u + 1u;
};
struct PdQsaAppendArgs {
    const float *k, *v, *iqk;  // [rows][KV] each, [rows][LD]
    // the norms' weights: [HD] with its one, [ID] twice without
    const float *kw, *iqw, *ikw;
    const uint32_t *pos, *mpos, *bpos, *slots, *tables;
    uint8_t *kc, *vc;     // the pools' planes, e4m3
    __nv_bfloat16* keys;  // the pooled keys, four a page
    float* ring;          // [slots][ring_len][ID]: the last raw keys, by position
    float* q;             // [rows][IQ][ID]
    uint32_t bps, rows, ring_len;
    uint32_t s0, s1, s2;  // the pairs of the t, h and w axes
    float theta, eps;
};
// The turn {cos, sin} of rotary pair p at a row's position by axis (`at`
// [4][rows]): pd_imrope_kernel's angle, the position times theta as many times
// as the pair's number.
__device__ __forceinline__ float2 pd_qsa_turn(uint32_t p, const uint32_t* at, uint32_t rows,
                                              uint32_t r, uint32_t s0, uint32_t s1, uint32_t s2,
                                              float theta) {
    const uint32_t m = p % 3u, axis = p < 3u * (m == 0u ? s0 : m == 1u ? s1 : s2) ? m : 3u;
    float b = (float)at[(size_t)axis * rows + r];
    for (uint32_t i = 0; i < p; ++i) b *= theta;
    float2 t;
    sincosf(b, &t.y, &t.x);
    return t;
}
// The root mean square's inverse of N values a lane, 32 N in all.
template <uint32_t N>
__device__ __forceinline__ float pd_qsa_inv(const float (&v)[N], float eps) {
    float ss = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < N; ++i) ss += v[i] * v[i];
    #pragma unroll
    for (uint32_t s = 1u; s < 32u; s <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, s);
    return 1.0f / sqrtf(ss * (1.0f / (32.0f * (float)N)) + eps);
}
__device__ __forceinline__ void pd_qsa_rotate(float& a, float& b, float2 t) {
    const float x = a;
    a = x * t.x - b * t.y, b = x * t.y + b * t.x;
}

__global__ void __launch_bounds__(PdQsaAppend::WARPS * 32u)
    pd_q4x_qsa_append_kernel(PdQsaAppendArgs a) {
    using Z = PdQsaAppend;
    const uint32_t r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    // (staged by the host before the walk: ready whatever runs ahead of this
    // launch)
    const uint32_t p = a.pos[r], s = a.slots[r], page = a.tables[(size_t)s * a.bps + (p >> 4)];
    const bool key = warp == Z::WARPS - 1u, closes = (p + 1u) % Z::TOK == 0u;
    const float2 t = pd_qsa_turn(lane, key ? a.bpos : a.mpos, a.rows, r, a.s0, a.s1, a.s2, a.theta);
    PD_PDL_ARM_WAIT();
    if (warp < 2u * Z::KVH) {
        const uint32_t h = warp & 1u;
        const bool is_k = warp < Z::KVH;
        const float* const x = (is_k ? a.k : a.v) + (size_t)r * Z::KV + h * Z::HD + lane;
        float y[Z::HD / 32u];
        #pragma unroll
        for (uint32_t i = 0; i < Z::HD / 32u; ++i) y[i] = x[32u * i];
        if (is_k) {
            const float inv = pd_qsa_inv(y, a.eps);
            #pragma unroll
            for (uint32_t i = 0; i < Z::HD / 32u; ++i) y[i] = y[i] * inv * a.kw[32u * i + lane];
            pd_qsa_rotate(y[0], y[1], t);
        }
        uint8_t* const to =
            (is_k ? a.kc : a.vc) + ((size_t)page * 16u + (p & 15u)) * Z::KV + h * Z::HD + lane;
        #pragma unroll
        for (uint32_t i = 0; i < Z::HD / 32u; ++i) to[32u * i] = __nv_fp8_e4m3(y[i]).__x;
        return;
    }
    const float* const x = a.iqk + (size_t)r * Z::LD + lane;
    constexpr uint32_t N = Z::ID / 32u;
    auto normed = [&](float (&y)[N], const float* w) {  // ... and in bf16
        const float inv = pd_qsa_inv(y, a.eps);
        #pragma unroll
        for (uint32_t i = 0; i < N; ++i) {
            const float n = y[i] * inv;
            y[i] = pd_qsa_bf16r(fmaf(n, w[32u * i + lane], n));
        }
    };
    if (!key) {
        #pragma unroll
        for (uint32_t e = 0; e < 2u; ++e) {
            const uint32_t h = (warp - 2u * Z::KVH) * 2u + e;
            float y[N];
            #pragma unroll
            for (uint32_t i = 0; i < N; ++i) y[i] = x[h * Z::ID + 32u * i];
            normed(y, a.iqw);
            pd_qsa_rotate(y[0], y[1], t);
            float* const to = a.q + ((size_t)r * Z::IQ + h) * Z::ID + lane;
            #pragma unroll
            for (uint32_t i = 0; i < N; ++i) to[32u * i] = y[i];
        }
        return;
    }
    // The raw key into its slot's ring; as it is a block's fourth, the four's
    // mean among the pooled keys. The other three are this walk's where their
    // rows are in it - the slot's rows before this one - and the ring's
    // otherwise, whose entries of before this walk none of its rows comes round
    // to (pd_q4x_qsa_append).
    float* const ring = a.ring + (size_t)s * a.ring_len * Z::ID + lane;
    float raw[N];
    #pragma unroll
    for (uint32_t i = 0; i < N; ++i)
        raw[i] = x[Z::IQ * Z::ID + 32u * i],
        ring[(size_t)(p % a.ring_len) * Z::ID + 32u * i] = raw[i];
    if (!closes) return;
    float y[N] = {};
    #pragma unroll
    for (uint32_t j = 0; j < Z::TOK; ++j) {
        const uint32_t back = Z::TOK - 1u - j, at = p - back;
        const bool here = back <= r && a.slots[r - back] == s && a.pos[r - back] == at;
        const float* const from = here ? a.iqk + (size_t)(r - back) * Z::LD + Z::IQ * Z::ID + lane
                                       : ring + (size_t)(at % a.ring_len) * Z::ID;
        #pragma unroll
        for (uint32_t i = 0; i < N; ++i) y[i] += pd_qsa_bf16r(back == 0u ? raw[i] : from[32u * i]);
    }
    #pragma unroll
    for (uint32_t i = 0; i < N; ++i) y[i] = pd_qsa_bf16r(y[i] * (1.0f / (float)Z::TOK));
    normed(y, a.ikw);
    pd_qsa_rotate(y[0], y[1], t);
    __nv_bfloat16* const to =
        a.keys + ((size_t)page * (16u / Z::TOK) + (p >> 2 & 3u)) * Z::ID + lane;
    #pragma unroll
    for (uint32_t i = 0; i < N; ++i) to[32u * i] = __float2bfloat16_rn(y[i]);
}

// slot 1193: see above. `k`, `v` [rows][512] and `iqk` [rows][640] are the
// projections' rows; `k_norm` [256] carries its one, `iq_norm` and `ik_norm`
// [128] do not; `mpos` [4][rows] the rows' rotary positions by axis, `bpos`
// [4][rows] those of the first token of the block each row stands in. Rows of
// one slot are neighbours with consecutive positions, at most `run` of them. -1
// for a shape it does not take, or a run that could lap the ring (its entries
// of before the walk are read while the walk's own are written).
PD_EXPORT
int pd_q4x_qsa_append(const void* k, const void* v, const void* iqk, const void* k_norm,
                      const void* iq_norm, const void* ik_norm, const void* pos, const void* mpos,
                      const void* bpos, const void* slots, const void* block_tables,
                      uint32_t blocks_per_slot, void* pool_k, void* pool_v, void* keys, void* ring,
                      uint32_t ring_len, void* idx_q, uint32_t rows, uint32_t run, uint32_t nkv,
                      uint32_t hd, uint32_t idx_heads, uint32_t idx_hd, uint32_t block,
                      uint32_t n_rot, float theta_scale, uint32_t s0, uint32_t s1, uint32_t s2,
                      float eps, uint32_t kv_dtype, void* stream) {
    using Z = PdQsaAppend;
    if (rows == 0u) return 0;
    if (kv_dtype != 1u || nkv != Z::KVH || hd != Z::HD || idx_heads != Z::IQ || idx_hd != Z::ID ||
        block != Z::TOK || n_rot != Z::ROT || ring_len < run + Z::TOK)
        return -1;
    const PdQsaAppendArgs a = {(const float*)k,
                               (const float*)v,
                               (const float*)iqk,
                               (const float*)k_norm,
                               (const float*)iq_norm,
                               (const float*)ik_norm,
                               (const uint32_t*)pos,
                               (const uint32_t*)mpos,
                               (const uint32_t*)bpos,
                               (const uint32_t*)slots,
                               (const uint32_t*)block_tables,
                               (uint8_t*)pool_k,
                               (uint8_t*)pool_v,
                               (__nv_bfloat16*)keys,
                               (float*)ring,
                               (float*)idx_q,
                               blocks_per_slot,
                               rows,
                               ring_len,
                               s0,
                               s1,
                               s2,
                               theta_scale,
                               eps};
    pd_pdl_go(pd_q4x_qsa_append_kernel, dim3(rows), dim3(Z::WARPS * 32u), 0u, (cudaStream_t)stream,
              a);
    return pd_launch_status();
}
