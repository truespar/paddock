// The decode tick's GDN recurrence, one token per slot (slots 69 / 564), and
// below it the verify's row-exact walk over the same body (slot 599).
//
// Compile-time-D twin (rung 5: the GDN spill). The runtime-D slots kernel
// (pd_gated_delta_recurrent_slots_kernel, stage2_sample.cuh) declares `float col[PD_DN_MAX_D]` = 512 B per thread; ncu measures 32
// registers/thread, so it cannot be in registers - it spills to local memory,
// which is DRAM-backed. Measured on the live c32 tick:
//   DRAM read 202.6 MB + write 243.1 MB = 445.7 MB per launch
//   the algorithm's minimum (state 100.7 MB, read once + written once) = 201.3
//   spill accounts for the rest: 128 floats x 4 B x (w+r) x 128 thr x 1536 blk
//                                = 201.3 MB, predicted total 402.7 vs 445.7
// It is not coalescing (load sectors/request 3.93 of 4.00) and not occupancy
// (58.8% achieved of a 100% theoretical); the loop already touches the state
// exactly once. It is one local array.
//
// The spill more than doubles the bytes a launch moves, at 29% of the DRAM
// roof.
//
// With D a template parameter the array is indexable at compile time and stays
// in registers. That costs occupancy - the single-sequence twin
// (pd_gated_delta_recurrent_kernel_t) lands at 255 reg/thread and 2 blocks/SM -
// so this is elected by MEASUREMENT, not by the byte argument alone:
// PADDOCK_DN_SLOTS_GENERIC=1 reverts to the runtime-D kernel for an A/B.
template <typename ST, uint32_t D>
__global__ __launch_bounds__(D) void pd_gated_delta_recurrent_slots_kernel_t(
        const float* __restrict__ q, const float* __restrict__ k,
        const float* __restrict__ v, const float* __restrict__ g,
        const float* __restrict__ beta, const unsigned int* __restrict__ slots,
        ST* __restrict__ states, float* __restrict__ out, uint32_t n_heads,
        // slot 564: the qwen4_exp gated norm fused into this epilogue. The
        // norm's row is this block's head output (grid (heads, batch), D
        // threads), so its reduction is block-local. Same tree, same
        // 1/sqrt(sum/D + eps), same w[j]*(x*inv)*sigmoid(z) => bit-identical.
        // gn_w == nullptr keeps the plain `out[base+j] = o` store.
        const float* __restrict__ gn_z = nullptr,
        const float* __restrict__ gn_w = nullptr,
        __nv_bfloat16* __restrict__ gn_out16 = nullptr,
        float gn_eps = 0.0f) {
    const uint32_t h = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t j = threadIdx.x;
    if (h >= n_heads) return;

    extern __shared__ float smem[];
    float* q_sh = smem;
    float* k_sh = smem + D;
    float* red  = smem + 2 * D;
    const float scale = rsqrtf((float)D);

    ST* s_head = states + ((size_t)slots[b] * n_heads + h) * (size_t)D * D;
    const size_t base = ((size_t)b * n_heads + h) * (size_t)D;
    const float qj = q[base + j];
    const float kj = k[base + j];
    const float vj = v[base + j];

    q_sh[j] = qj * qj;
    k_sh[j] = kj * kj;
    __syncthreads();
    #pragma unroll
    for (uint32_t s = D >> 1; s > 0; s >>= 1) {
        if (j < s) { q_sh[j] += q_sh[j + s]; k_sh[j] += k_sh[j + s]; }
        __syncthreads();
    }
    if (j == 0) { red[0] = rsqrtf(q_sh[0] + 1e-6f); red[1] = rsqrtf(k_sh[0] + 1e-6f); }
    __syncthreads();
    q_sh[j] = qj * red[0] * scale;
    k_sh[j] = kj * red[1];
    __syncthreads();

    const float g_t = expf(g[(size_t)b * n_heads + h]);
    const float beta_t = beta[(size_t)b * n_heads + h];

    // identical arithmetic to the runtime-D kernel, in the identical order -
    // only col[]'s storage class changes, so this is bit-exact by construction
    float col[D];
    float o = 0.0f;
    if constexpr (pd_is_half<ST>::v) {
        // the f16 class: the pinned row the verify forms run (core.cuh)
        #pragma unroll
        for (uint32_t i = 0; i < D; ++i) col[i] = pd_dns_ld(s_head + (size_t)i * D + j);
        o = pd_dn_row_f16<D>(col, k_sh, q_sh, g_t, beta_t, vj);
        #pragma unroll
        for (uint32_t i = 0; i < D; ++i) pd_dns_st(s_head + (size_t)i * D + j, col[i]);
    } else {
        float u = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < D; ++i) {
            col[i] = pd_dns_ld(s_head + (size_t)i * D + j) * g_t;
            u += col[i] * k_sh[i];
        }
        const float delta = beta_t * (vj - u);
        #pragma unroll
        for (uint32_t i = 0; i < D; ++i) {
            col[i] += k_sh[i] * delta;
            o += col[i] * q_sh[i];
            pd_dns_st(s_head + (size_t)i * D + j, col[i]);
        }
    }
    if (gn_w == nullptr) {
        out[base + j] = o;
        return;
    }
    __syncthreads();
    q_sh[j] = o * o;
    __syncthreads();
    #pragma unroll
    for (uint32_t s = D >> 1; s > 0; s >>= 1) {
        if (j < s) q_sh[j] += q_sh[j + s];
        __syncthreads();
    }
    const float gn_inv = 1.0f / sqrtf(q_sh[0] / (float)D + gn_eps);
    const float y = gn_w[j] * (o * gn_inv) *
                    (1.0f / (1.0f + expf(-gn_z[base + j])));
    out[base + j] = y;
    if (gn_out16) gn_out16[base + j] = __float2bfloat16(y);
}

static bool pd_dn_slots_generic_env() {
    static const bool v = pd_env("PADDOCK_DN_SLOTS_GENERIC") != nullptr;
    return v;
}

static int pd_gdrs_impl(const void* q, const void* k, const void* v,
                                   const void* g, const void* beta, const void* slots,
                                   void* states, void* out, uint32_t batch,
                                   uint32_t n_heads, uint32_t head_dim, const void* gn_z, const void* gn_w,
                        void* gn_out16, float gn_eps, void* stream) {
    if (batch == 0 || n_heads == 0 || head_dim == 0) return 0;
    if (head_dim > PD_DN_MAX_D) return cudaErrorInvalidValue;
    size_t shmem = ((size_t)2 * head_dim + 2) * sizeof(float);
    dim3 grid(n_heads, batch);
    const int dns_cls = pd_dns_state_class();
    // compile-time-D arm first: same arithmetic in the same order, only col[]'s
    // storage class changes (local-memory spill -> registers), which is worth
    // 2.21x the kernel's DRAM traffic. See the kernel's header note.
#define PD_DNS_T(TY, CAST, DD)                                                 \
    do {                                                                       \
        pd_gated_delta_recurrent_slots_kernel_t<TY, (DD)>                      \
            <<<grid, (DD), shmem, (cudaStream_t)stream>>>(                     \
                (const float*)q, (const float*)k, (const float*)v,             \
                (const float*)g, (const float*)beta,                           \
                (const unsigned int*)slots, (CAST*)states, (float*)out,        \
                n_heads, (const float*)gn_z, (const float*)gn_w,               \
                (__nv_bfloat16*)gn_out16, gn_eps);                             \
        return pd_launch_status();                                             \
    } while (0)
    if (!pd_dn_slots_generic_env() && (head_dim == 128u || head_dim == 64u)) {
        if (head_dim == 128u) {
            if (dns_cls == 3) PD_DNS_T(__nv_fp8_e4m3, __nv_fp8_e4m3, 128u);
            if (dns_cls == 2) PD_DNS_T(__half, __half, 128u);
            if (dns_cls == 1) PD_DNS_T(__nv_bfloat16, __nv_bfloat16, 128u);
            PD_DNS_T(float, float, 128u);
        } else {
            if (dns_cls == 3) PD_DNS_T(__nv_fp8_e4m3, __nv_fp8_e4m3, 64u);
            if (dns_cls == 2) PD_DNS_T(__half, __half, 64u);
            if (dns_cls == 1) PD_DNS_T(__nv_bfloat16, __nv_bfloat16, 64u);
            PD_DNS_T(float, float, 64u);
        }
    }
#undef PD_DNS_T
    if (dns_cls == 3)
        pd_gated_delta_recurrent_slots_kernel<__nv_fp8_e4m3><<<grid, head_dim, shmem, (cudaStream_t)stream>>>(
        (const float*)q, (const float*)k, (const float*)v, (const float*)g,
        (const float*)beta, (const unsigned int*)slots, (__nv_fp8_e4m3*)states, (float*)out,
        n_heads, head_dim);
    else if (dns_cls == 2)
        pd_gated_delta_recurrent_slots_kernel<__half><<<grid, head_dim, shmem, (cudaStream_t)stream>>>(
        (const float*)q, (const float*)k, (const float*)v, (const float*)g,
        (const float*)beta, (const unsigned int*)slots, (__half*)states, (float*)out,
        n_heads, head_dim);
    else if (dns_cls == 1)
        pd_gated_delta_recurrent_slots_kernel<__nv_bfloat16><<<grid, head_dim, shmem, (cudaStream_t)stream>>>(
        (const float*)q, (const float*)k, (const float*)v, (const float*)g,
        (const float*)beta, (const unsigned int*)slots, (__nv_bfloat16*)states, (float*)out,
        n_heads, head_dim);
    else
        pd_gated_delta_recurrent_slots_kernel<<<grid, head_dim, shmem, (cudaStream_t)stream>>>(
        (const float*)q, (const float*)k, (const float*)v, (const float*)g,
        (const float*)beta, (const unsigned int*)slots, (float*)states, (float*)out,
        n_heads, head_dim);
    return pd_launch_status();
}

PD_EXPORT
int pd_gated_delta_recurrent_slots(const void* q, const void* k, const void* v,
                                   const void* g, const void* beta, const void* slots,
                                   void* states, void* out, uint32_t batch,
                                   uint32_t n_heads, uint32_t head_dim, void* stream) {
    return pd_gdrs_impl(q, k, v, g, beta, slots, states, out, batch, n_heads,
                        head_dim, nullptr, nullptr, nullptr, 0.0f, stream);
}

// slot 564: the same recurrence with qwen4_exp's gated norm folded into its
// epilogue (2.2 us a layer on the critical branch of 36 of 48 layers). Only
// the compile-time-D arm carries the fold, so an unsupported geometry declines
// with -1 and the caller runs the pair.
PD_EXPORT
int pd_gated_delta_recurrent_slots_gn(const void* q, const void* k, const void* v,
                                      const void* g, const void* beta,
                                      const void* slots, void* states, void* out,
                                      const void* gn_z, const void* gn_w,
                                      void* gn_out16, float gn_eps, uint32_t batch,
                                      uint32_t n_heads, uint32_t head_dim,
                                      void* stream) {
    static const bool off = [] {
        const char* e = pd_env("PADDOCK_Q38FN_GDN_GN");
        return e && e[0] == '0';
    }();
    if (off || gn_w == nullptr || pd_dn_slots_generic_env() ||
        !(head_dim == 128u || head_dim == 64u)) {
        return -1;
    }
    return pd_gdrs_impl(q, k, v, g, beta, slots, states, out, batch, n_heads,
                        head_dim, gn_z, gn_w, gn_out16, gn_eps, stream);
}

// Row-exact GDN walk for a speculative verify (slot 599).
//
// A verify row's recurrence has to land exactly where the decode tick lands on
// that token - that tick is pd_gated_delta_recurrent_slots_gn (slot 564) at
// n = 1. The runs walk plus the separate gated norm agree with it only to the
// last ulp (12 of 6144 elements at 1.5e-8 on the Flash-Next layer-0 probe,
// 2026-09-14), and a near-tie greedy token does not survive that; the verify
// then fell back to one slots_gn launch per row per layer.
//
// This is that decode body, token for token, walked over a run's rows inside
// one block: grid (n_heads, n_runs), D threads. Each token loads its state
// column from `states` and stores it back exactly as the decode kernel does
// (so the next token reads what the tick would have read), stages and
// L2-normalizes q/k through the same tree, and folds the gated norm through
// the same epilogue. Every statement is the decode kernel's in its order; the
// only addition is a barrier closing each token so all D threads stay in step.
// gn_w == nullptr writes the plain recurrence output - the rollback replay's
// form, where only the state matters.
//
// f32 state or the f16 class (both on the decode tick's body: the f16 class's
// is the pinned row in core.cuh) and the compile-time-D arms only, like the
// fold it mirrors: every other geometry declines with -1 and the caller keeps
// its per-row launches.
//
// HOLD (slot 1080) is the same walk with the state held: a thread loads its
// column once, carries it in registers from token to token and never stores
// it. An f32 store followed by a load of the same word gives back that word,
// so every output row is the store form's bit for bit - but the arena keeps
// the state from before the walk. That is the verify walk's form when the
// commit advances the state itself (one store-form launch over the rows each
// slot kept), which saves the per-round copy of every slot's state and the
// rollback's restore.
//
// "The same arithmetic" has to be spelled out. The compiler contracts the
// store form's multiply-adds by its own lights and not uniformly: element 0's
// update folds its decay in unrounded (fma(g, s, delta * k)) while every other
// element rounds g * s first (and the decode body, slot 564, compiles the same
// way - that is what the decode tick computes). Fed a carried register instead
// of a load it chose differently (83 of 2688 outputs a last ulp off), so the
// held body pins the store form's sequence with rounding intrinsics. The
// sequence was read off the PTX of every shipped arch (sm_86 .. sm_121a, all
// alike) for D = 128 only; the held form declines D = 64.
//
// CARRY (slot 1087) is the held walk with the previous round's commit folded
// in: before its own rows a run replays `c_len[r]` kept rows of the round
// before (their q / k / v / g / beta in the `c*` planes at row `c_off[r]`)
// through the same pinned body - which is the store form's arithmetic, so the
// state after them is the commit's bit for bit - stores the column once, and
// walks its own rows held. One read and one write of the state a round where
// the separate commit (store form: a load and a store per kept row) and the
// held walk's read were three or more. A run with no rows of its own is that
// commit alone (the settle before any other reader of the state).
template <uint32_t D, bool HOLD, bool CARRY = false, typename ST = float>
__global__ __launch_bounds__(D) void pd_gated_delta_recurrent_runs_slots_kernel_t(
        const float* __restrict__ q, const float* __restrict__ k,
        const float* __restrict__ v, const float* __restrict__ g,
        const float* __restrict__ beta, ST* __restrict__ states,
        float* __restrict__ out, const unsigned int* __restrict__ run_off,
        const unsigned int* __restrict__ run_len,
        const unsigned int* __restrict__ run_slot, uint32_t n_heads,
        const float* __restrict__ gn_z, const float* __restrict__ gn_w, float gn_eps,
        const float* __restrict__ cq = nullptr, const float* __restrict__ ck = nullptr,
        const float* __restrict__ cv = nullptr, const float* __restrict__ cg = nullptr,
        const float* __restrict__ cb = nullptr,
        const unsigned int* __restrict__ c_off = nullptr,
        const unsigned int* __restrict__ c_len = nullptr) {
    static_assert(!CARRY || HOLD, "the carry rides the held walk");
    const uint32_t h = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t j = threadIdx.x;
    if (h >= n_heads) return;
    const uint32_t off = run_off[r];
    const uint32_t len = run_len[r];
    const uint32_t coff = CARRY ? c_off[r] : 0u;
    const uint32_t clen = CARRY ? c_len[r] : 0u;
    if (len + clen == 0) return;

    extern __shared__ float smem[];
    float* q_sh = smem;
    float* k_sh = smem + D;
    float* red  = smem + 2 * D;
    const float scale = rsqrtf((float)D);
    ST* s_head = states + ((size_t)run_slot[r] * n_heads + h) * (size_t)D * D;

    float col[D];
    if (HOLD) {
        #pragma unroll
        for (uint32_t i = 0; i < D; ++i) col[i] = pd_dns_ld(s_head + (size_t)i * D + j);
    }
    for (uint32_t tt = 0; tt < clen + len; ++tt) {
        // a carried row (the round before's, from the c* planes), then the walk's own
        const bool carried = CARRY && tt < clen;
        const uint32_t b = carried ? coff + tt : off + (tt - clen);
        const float* Q = carried ? cq : q;
        const float* K = carried ? ck : k;
        const float* V = carried ? cv : v;
        const float* G = carried ? cg : g;
        const float* B = carried ? cb : beta;
        const size_t base = ((size_t)b * n_heads + h) * (size_t)D;
        const float qj = Q[base + j];
        const float kj = K[base + j];
        const float vj = V[base + j];

        q_sh[j] = qj * qj;
        k_sh[j] = kj * kj;
        __syncthreads();
        #pragma unroll
        for (uint32_t s = D >> 1; s > 0; s >>= 1) {
            if (j < s) { q_sh[j] += q_sh[j + s]; k_sh[j] += k_sh[j + s]; }
            __syncthreads();
        }
        if (j == 0) { red[0] = rsqrtf(q_sh[0] + 1e-6f); red[1] = rsqrtf(k_sh[0] + 1e-6f); }
        __syncthreads();
        q_sh[j] = qj * red[0] * scale;
        k_sh[j] = kj * red[1];
        __syncthreads();

        const float g_t = expf(G[(size_t)b * n_heads + h]);
        const float beta_t = B[(size_t)b * n_heads + h];

        float u = 0.0f;
        float o = 0.0f;
        if constexpr (pd_is_half<ST>::v) {
            // the f16 class: the decode tick's pinned row (core.cuh), the
            // store form round-tripping the arena, the held form carrying
            // the same f16 values in registers - equal by construction
            if (!HOLD) {
                #pragma unroll
                for (uint32_t i = 0; i < D; ++i) col[i] = pd_dns_ld(s_head + (size_t)i * D + j);
            }
            o = pd_dn_row_f16<D>(col, k_sh, q_sh, g_t, beta_t, vj);
            if (!HOLD) {
                #pragma unroll
                for (uint32_t i = 0; i < D; ++i) pd_dns_st(s_head + (size_t)i * D + j, col[i]);
            }
        } else if (HOLD) {
            // the store form's compiled sequence, every rounding pinned (see
            // the note above): decay rounded, u by fma, the update by fma -
            // except element 0, whose update carries its decay unrounded
            #pragma unroll
            for (uint32_t i = 0; i < D; ++i) u = __fmaf_rn(__fmul_rn(g_t, col[i]), k_sh[i], u);
            const float delta = __fmul_rn(beta_t, __fsub_rn(vj, u));
            col[0] = __fmaf_rn(g_t, col[0], __fmul_rn(delta, k_sh[0]));
            o = __fmaf_rn(col[0], q_sh[0], o);
            #pragma unroll
            for (uint32_t i = 1; i < D; ++i) {
                col[i] = __fmaf_rn(delta, k_sh[i], __fmul_rn(g_t, col[i]));
                o = __fmaf_rn(col[i], q_sh[i], o);
            }
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < D; ++i) {
                col[i] = pd_dns_ld(s_head + (size_t)i * D + j) * g_t;
                u += col[i] * k_sh[i];
            }
            const float delta = beta_t * (vj - u);
            #pragma unroll
            for (uint32_t i = 0; i < D; ++i) {
                col[i] += k_sh[i] * delta;
                o += col[i] * q_sh[i];
                pd_dns_st(s_head + (size_t)i * D + j, col[i]);
            }
        }
        if (carried) {
            // the commit: the state after the last kept row, stored once
            if (tt + 1u == clen) {
                #pragma unroll
                for (uint32_t i = 0; i < D; ++i) pd_dns_st(s_head + (size_t)i * D + j, col[i]);
            }
            __syncthreads();
            continue;
        }
        if (gn_w == nullptr) {
            out[base + j] = o;
            __syncthreads();
            continue;
        }
        __syncthreads();
        q_sh[j] = o * o;
        __syncthreads();
        #pragma unroll
        for (uint32_t s = D >> 1; s > 0; s >>= 1) {
            if (j < s) q_sh[j] += q_sh[j + s];
            __syncthreads();
        }
        const float gn_inv = 1.0f / sqrtf(q_sh[0] / (float)D + gn_eps);
        const float y = gn_w[j] * (o * gn_inv) *
                        (1.0f / (1.0f + expf(-gn_z[base + j])));
        out[base + j] = y;
        __syncthreads();
    }
}

// slot 599 / 1080's launcher: declines are checked before the empty-walk
// return, so a zero-run call answers whether a walk of this geometry would run
template <bool HOLD, bool CARRY = false>
static int pd_dn_runs_slots_go(const void* q, const void* k, const void* v, const void* g,
                               const void* beta, void* states, void* out, const void* run_off,
                               const void* run_len, const void* run_slot, const void* gn_z,
                               const void* gn_w, float gn_eps, uint32_t n_runs,
                               uint32_t n_heads, uint32_t head_dim, void* stream,
                               const void* const* carry = nullptr) {
    // decline wherever the decode tick would not have run the compile-time-D
    // body this mirrors (f32, or the f16 class's pinned row): another narrow
    // state class, a runtime-D geometry, the generic-kernel pin, or (with the
    // norm) slot 564's own kill switch - in each of those the tick took
    // another route, so this must not stand in
    static const bool gn_off = [] {
        const char* e = pd_env("PADDOCK_Q38FN_GDN_GN");
        return e && e[0] == '0';
    }();
    const int cls = pd_dns_state_class();
    if (cls == 1 || cls == 3 || pd_dn_slots_generic_env() ||
        !(head_dim == 128u || head_dim == 64u) || (gn_w != nullptr && gn_off)) {
        return -1;
    }
    if (HOLD && head_dim != 128u) return -1;   // the pinned sequence is D = 128's
    if (n_runs == 0 || n_heads == 0) return 0;
    const size_t shmem = ((size_t)2 * head_dim + 2) * sizeof(float);
    const dim3 grid(n_heads, n_runs);
#define PD_DN_RUNS_SLOTS_T(DD, SS)                                             \
    do {                                                                       \
        pd_gated_delta_recurrent_runs_slots_kernel_t<DD, HOLD, CARRY, SS>      \
            <<<grid, (DD), shmem, (cudaStream_t)stream>>>(                     \
                (const float*)q, (const float*)k, (const float*)v,             \
                (const float*)g, (const float*)beta, (SS*)states,              \
                (float*)out, (const unsigned int*)run_off,                     \
                (const unsigned int*)run_len, (const unsigned int*)run_slot,   \
                n_heads, (const float*)gn_z, (const float*)gn_w, gn_eps,       \
                CARRY ? (const float*)carry[0] : nullptr,                      \
                CARRY ? (const float*)carry[1] : nullptr,                      \
                CARRY ? (const float*)carry[2] : nullptr,                      \
                CARRY ? (const float*)carry[3] : nullptr,                      \
                CARRY ? (const float*)carry[4] : nullptr,                      \
                CARRY ? (const unsigned int*)carry[5] : nullptr,               \
                CARRY ? (const unsigned int*)carry[6] : nullptr);              \
        return pd_launch_status();                                             \
    } while (0)
    if (cls == 2) {
        if (head_dim == 128u) PD_DN_RUNS_SLOTS_T(128u, __half);
        if (CARRY) return -1;   // the held forms are D = 128's (declined above)
        PD_DN_RUNS_SLOTS_T(64u, __half);
    }
    if (head_dim == 128u) PD_DN_RUNS_SLOTS_T(128u, float);
    if (CARRY) return -1;   // the held forms are D = 128's (declined above)
    PD_DN_RUNS_SLOTS_T(64u, float);
#undef PD_DN_RUNS_SLOTS_T
}

PD_EXPORT
int pd_gated_delta_recurrent_runs_slots(const void* q, const void* k, const void* v,
                                        const void* g, const void* beta, void* states,
                                        void* out, const void* run_off,
                                        const void* run_len, const void* run_slot,
                                        const void* gn_z, const void* gn_w, float gn_eps,
                                        uint32_t n_runs, uint32_t n_heads,
                                        uint32_t head_dim, void* stream) {
    if (n_runs == 0 || n_heads == 0 || head_dim == 0) return 0;
    return pd_dn_runs_slots_go<false>(q, k, v, g, beta, states, out, run_off, run_len,
                                      run_slot, gn_z, gn_w, gn_eps, n_runs, n_heads, head_dim,
                                      stream);
}

// slot 1080: slot 599's walk with the state held (HOLD above) - the arena is
// read, never written. Same arguments and declines as slot 599; a zero-run
// call is a probe (0 = a walk of this geometry runs, -1 = it declines).
PD_EXPORT
int pd_gated_delta_recurrent_runs_slots_hold(const void* q, const void* k, const void* v,
                                             const void* g, const void* beta, void* states,
                                             void* out, const void* run_off,
                                             const void* run_len, const void* run_slot,
                                             const void* gn_z, const void* gn_w, float gn_eps,
                                             uint32_t n_runs, uint32_t n_heads,
                                             uint32_t head_dim, void* stream) {
    return pd_dn_runs_slots_go<true>(q, k, v, g, beta, states, out, run_off, run_len,
                                     run_slot, gn_z, gn_w, gn_eps, n_runs, n_heads, head_dim,
                                     stream);
}

// The verify walk's GDN conv over its runs in one launch (slot 1052). Every
// run of a verify walk continues its slot, so row t's taps reach back into
// the slot's window for t < k-1; the runs walk did that per run - conv the
// run, stage [window ; head rows], conv them again, copy them back, shift the
// window - seven launches a run a layer, ~170 us a layer at 8 live slots.
// Here a thread holds one channel of one run: it loads the window's k-1
// values, walks the run's rows in order and stores the shifted window. Each
// output is causal_conv1d_silu's arithmetic (acc from 0.0f, ascending taps,
// the same SiLU) over the same operands, so every row lands on the runs
// walk's bits. Rows walk serially in a thread: short runs only (the caller
// gates on run length). Continuing runs only - a fresh prompt's taps before
// its first row are absent, not the window's.
template <uint32_t K>
__global__ void pd_conv_runs_silu_kernel(float* __restrict__ wins, const float* __restrict__ x,
                                         const float* __restrict__ w, float* __restrict__ out,
                                         const unsigned int* __restrict__ run_off,
                                         const unsigned int* __restrict__ run_len,
                                         const unsigned int* __restrict__ run_slot,
                                         uint32_t conv_dim) {
    PD_PDL_WAIT_GB10();  // on GB10 a programmatic dependent: full predecessor completion (abi.cuh)
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (c >= conv_dim) return;
    // the projection's rows: where the kernel is a dependent, read only
    // through the laundered pointer; the run tables are uploads that every
    // kernel of the walk already waited behind
    const float* xs = PD_PDL_AFTER_GB10(x);
    const uint32_t off = run_off[r], len = run_len[r];
    float* win = wins + (size_t)run_slot[r] * (K - 1u) * conv_dim + c;
    float hist[K - 1u];   // the k-1 inputs before the row, oldest first
    float wk[K];
    #pragma unroll
    for (uint32_t j = 0; j + 1u < K; ++j) hist[j] = win[(size_t)j * conv_dim];
    #pragma unroll
    for (uint32_t j = 0; j < K; ++j) wk[j] = w[(size_t)c * K + j];
    for (uint32_t t = 0; t < len; ++t) {
        const size_t at = (size_t)(off + t) * conv_dim + c;
        const float xt = xs[at];
        float acc = 0.0f;
        #pragma unroll
        for (uint32_t j = 0; j < K; ++j) acc += wk[j] * (j + 1u < K ? hist[j] : xt);
        out[at] = acc / (1.0f + expf(-acc));   // SiLU
        #pragma unroll
        for (uint32_t j = 0; j + 2u < K; ++j) hist[j] = hist[j + 1u];
        hist[K - 2u] = xt;
    }
    #pragma unroll
    for (uint32_t j = 0; j + 1u < K; ++j) win[(size_t)j * conv_dim] = hist[j];
}

PD_EXPORT
int pd_conv_runs_silu(void* wins, const void* x, const void* w, void* out, const void* run_off,
                      const void* run_len, const void* run_slot, uint32_t n_runs,
                      uint32_t conv_dim, uint32_t k, void* stream) {
    if (n_runs == 0 || conv_dim == 0) return 0;
    if (k != 4u) return -1;   // the GDN conv's width; others keep the runs walk
    const uint32_t threads = 256u;
    const dim3 grid((conv_dim + threads - 1u) / threads, n_runs);
    // on GB10 a programmatic dependent of the qkv projection (plainly
    // launched, the die idled ~2 us before it every GDN layer of a decode
    // walk there); other dies launch it plainly, as before
    pd_pdl_go_gb10(pd_conv_runs_silu_kernel<4u>, grid, dim3(threads), 0u, (cudaStream_t)stream,
                   (float*)wins, (const float*)x, (const float*)w, (float*)out,
                   (const unsigned int*)run_off, (const unsigned int*)run_len,
                   (const unsigned int*)run_slot, conv_dim);
    return pd_launch_status();
}

// slot 1087: slot 1080's held walk with the previous round's commit folded in
// (CARRY above): carry rows `c_len[r]` of the c* planes at row `c_off[r]`
// replayed and stored before run r's own rows walk held; a run of length 0 is
// that commit alone. Same declines as slot 1080 (held, D = 128); a zero-run
// call is a probe.
PD_EXPORT
int pd_gated_delta_recurrent_runs_slots_hold_carry(
    const void* q, const void* k, const void* v, const void* g, const void* beta,
    const void* cq, const void* ck, const void* cv, const void* cg, const void* cb,
    void* states, void* out, const void* run_off, const void* run_len, const void* run_slot,
    const void* c_off, const void* c_len, const void* gn_z, const void* gn_w, float gn_eps,
    uint32_t n_runs, uint32_t n_heads, uint32_t head_dim, void* stream) {
    const void* carry[7] = {cq, ck, cv, cg, cb, c_off, c_len};
    return pd_dn_runs_slots_go<true, true>(q, k, v, g, beta, states, out, run_off, run_len,
                                           run_slot, gn_z, gn_w, gn_eps, n_runs, n_heads,
                                           head_dim, stream, carry);
}

// slot 1189: the commit alone, for any list of (layer, slot) jobs in one
// launch. A job advances one slot's state of one layer over `rows` kept rows of
// that layer's k / v / g / beta planes (its pointers stand at the first of
// them). Slot 1087 with no rows of its own does this a layer a launch; a
// speculative round's reply checkpoints and a settle before a prompt walk
// want a few slots across all thirty layers, where the launches cost more
// than the arithmetic.
//
// The state is slot 1087's bit for bit: the same pinned sequence per class (see
// HOLD and pd_dn_row_f16), without the query and the output fold, which the
// state never sees. The state rounds to its class after every row, so a commit
// of n rows and then one of m is the commit of n + m - what lets a checkpoint
// inside a round stop the arena on its boundary and leave the rest pending.
struct PdGdnCommitJob {
    const float* k;
    const float* v;
    const float* g;
    const float* b;
    void* state;
    unsigned long long rows;
};

template <typename ST>
__global__ __launch_bounds__(128) void pd_gdn_commit_jobs_kernel(
        const PdGdnCommitJob* __restrict__ jobs, uint32_t n_heads) {
    constexpr uint32_t D = 128u;
    const uint32_t h = blockIdx.x, j = threadIdx.x;
    const PdGdnCommitJob job = jobs[blockIdx.y];
    const uint32_t rows = (uint32_t)job.rows;
    if (rows == 0u) return;
    __shared__ float k_sh[D];
    __shared__ float inv;
    ST* s_head = (ST*)job.state + (size_t)h * D * D;
    float col[D];
    #pragma unroll
    for (uint32_t i = 0; i < D; ++i) col[i] = pd_dns_ld(s_head + (size_t)i * D + j);
    for (uint32_t t = 0; t < rows; ++t) {
        const size_t base = ((size_t)t * n_heads + h) * (size_t)D;
        const float kj = job.k[base + j];
        const float vj = job.v[base + j];
        k_sh[j] = kj * kj;
        __syncthreads();
        #pragma unroll
        for (uint32_t s = D >> 1; s > 0; s >>= 1) {
            if (j < s) k_sh[j] += k_sh[j + s];
            __syncthreads();
        }
        if (j == 0) inv = rsqrtf(k_sh[0] + 1e-6f);
        __syncthreads();
        k_sh[j] = kj * inv;
        __syncthreads();
        const float g_t = expf(job.g[(size_t)t * n_heads + h]);
        const float beta_t = job.b[(size_t)t * n_heads + h];
        float u = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < D; ++i) u = __fmaf_rn(__fmul_rn(g_t, col[i]), k_sh[i], u);
        const float delta = __fmul_rn(beta_t, __fsub_rn(vj, u));
        if constexpr (pd_is_half<ST>::v) {
            #pragma unroll
            for (uint32_t i = 0; i < D; ++i)
                col[i] = __half2float(__float2half_rn(__fmaf_rn(delta, k_sh[i], __fmul_rn(g_t, col[i]))));
        } else {
            // element 0 carries its decay unrounded, as the store form compiles
            col[0] = __fmaf_rn(g_t, col[0], __fmul_rn(delta, k_sh[0]));
            #pragma unroll
            for (uint32_t i = 1; i < D; ++i) col[i] = __fmaf_rn(delta, k_sh[i], __fmul_rn(g_t, col[i]));
        }
        __syncthreads();
    }
    #pragma unroll
    for (uint32_t i = 0; i < D; ++i) pd_dns_st(s_head + (size_t)i * D + j, col[i]);
}

// jobs: device memory, n_jobs PdGdnCommitJob; no two of one state. Declines as
// slot 1087 does (-1); a zero-job call is a probe.
PD_EXPORT
int pd_gdn_commit_jobs(const void* jobs, uint32_t n_jobs, uint32_t n_heads, uint32_t head_dim,
                       void* stream) {
    const int cls = pd_dns_state_class();
    if (cls == 1 || cls == 3 || pd_dn_slots_generic_env() || head_dim != 128u) return -1;
    if (n_jobs == 0 || n_heads == 0) return 0;
    const PdGdnCommitJob* jb = (const PdGdnCommitJob*)jobs;
    // the grid's y axis holds 65,535 jobs, far past every layer of every slot
    const dim3 grid(n_heads, n_jobs);
    if (cls == 2)
        pd_gdn_commit_jobs_kernel<__half><<<grid, 128, 0, (cudaStream_t)stream>>>(jb, n_heads);
    else
        pd_gdn_commit_jobs_kernel<float><<<grid, 128, 0, (cudaStream_t)stream>>>(jb, n_heads);
    return pd_launch_status();
}
