// hyv4.cuh - Hy4.1-flash glue: the four-stream residual state's turn between
// sublayers, the Engram rows' norms and their update of the state (slots
// 1195-1197); a norm over columns of a wider plane (1201) and the expert sum
// folded beside the shared expert's activations (1202).
// Textually-included segment of the single pack translation unit (needs
// f32_qkv's pd_launch_status, attn/mla's pd_mla_bf2).
//
// The state is h [rows][W][4] f32, a column's four streams side by side: every
// use of it wants all four. W = 3072.

#define PD_HY4_W 3072u

// every thread's N values summed over the block's NT threads in a fixed
// order, into v on every thread. `ws` = N * (NT / 32) floats of shared memory
// no other sum of the kernel uses.
template <uint32_t NT, uint32_t N>
__device__ __forceinline__ void pd_hy4_sum(float (&v)[N], float* ws) {
    constexpr uint32_t NW = NT / 32u;
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
#pragma unroll
    for (uint32_t i = 0; i < N; ++i)
#pragma unroll
        for (uint32_t o = 16u; o > 0u; o >>= 1) v[i] += __shfl_xor_sync(0xffffffffu, v[i], o);
#pragma unroll
    for (uint32_t i = 0; i < N; ++i)
        if (lane == (i & 31u)) ws[i * NW + warp] = v[i];
    __syncthreads();
    if constexpr (N <= NW) {  // value i's parts on warp i
        if (warp < N) {
            float p = lane < NW ? ws[warp * NW + lane] : 0.0f;
#pragma unroll
            for (uint32_t o = 16u; o > 0u; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
            if (lane == 0u) ws[warp * NW] = p;
        }
    } else if (threadIdx.x < N) {  // on thread i
        float p = ws[threadIdx.x * NW];
#pragma unroll
        for (uint32_t w = 1; w < NW; ++w) p += ws[threadIdx.x * NW + w];
        ws[threadIdx.x * NW] = p;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t i = 0; i < N; ++i) v[i] = ws[i * NW];
}

// ---- slot 1195: from a sublayer's output to the next one's input ----------------------
//   write  h_i += post_i * (post_w * rms(y)), post_i from `gates` [rows][4]
//   init   h_i = y (an embedding) instead
//   read   g_k = fn_k . rms(flat h);  pre_i = sigmoid(g_i s0 + b_i) + e;
//          x = read_w * rms(sum_i pre_i h_i);  gates = the next write's post_i =
//          mag sigmoid(g_{4+i} s1 + b_{4+i}) + e (G = 8; the model's exit has 4)
// fn is [G][W][4]: a gate's coefficients for a column's four streams together,
// columns side by side (a warp's read of them is whole lines; [W][G][4] took
// 1.5 times as long). sb = {s0, s1, b[8]}, host memory. x lands in f32, in
// bf16 (x16), or both. With `round` x goes to f16 first, which is how rows
// cross between the ranks of a split prompt walk (`wire`, or null): a rank's
// own rows have then the bits its peers get.
//
// Two forms, which add in different orders. A prompt's rows fill the die four a
// block. A tick has a row or a few, and one block fetching a row's 393 KB of
// fn waits on its own loads: there a row is PD_HY4_P blocks of columns, and a
// second launch adds their parts of the dots (`part`) and reads. RTX PRO 6000
// (cc 12.0), us, four rows a block -> the tick's: 1 row 22 -> 7.6, 8 rows
// 36 -> 8.0, 32 rows 37 -> 10.4, 64 rows 37 -> 12.8.
struct PdHy4Gate {
    float s0, s1, b[8], e, mag, eps;
};
#define PD_HY4_NT 256u   // a prompt's block: 12 columns a thread
#define PD_HY4_RB 4u     //   of so many rows
#define PD_HY4_CT 384u   // a tick's block: a column a thread
#define PD_HY4_P (PD_HY4_W / PD_HY4_CT)

// a row's gates from its dots: pre for the read, and with G = 8 the next
// write's into `next`
template <uint32_t G>
__device__ __forceinline__ void pd_hy4_gates(const float* acc, const PdHy4Gate& c, float (&pre)[4], float4* next) {
    const float s = rsqrtf(acc[G] * (1.0f / (4.0f * PD_HY4_W)) + c.eps);
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) pre[i] = 1.0f / (1.0f + expf(-(acc[i] * s * c.s0 + c.b[i]))) + c.e;
    if (G == 8u && next) {
        float p[4];
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i)
            p[i] = c.mag / (1.0f + expf(-(acc[(4u + i) % G] * s * c.s1 + c.b[4u + i]))) + c.e;
        *next = make_float4(p[0], p[1], p[2], p[3]);
    }
}

// v's part of the dots, onto acc
template <uint32_t G>
__device__ __forceinline__ void pd_hy4_dots(float* acc, const float4 (&f)[G], const float4 v) {
#pragma unroll
    for (uint32_t k = 0; k < G; ++k)
        acc[k] = fmaf(f[k].x, v.x, fmaf(f[k].y, v.y, fmaf(f[k].z, v.z, fmaf(f[k].w, v.w, acc[k]))));
    acc[G] = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, acc[G]))));
}

__device__ __forceinline__ float4 pd_hy4_add(const float4 v, const float4 p, float a) {
    return make_float4(v.x + p.x * a, v.y + p.y * a, v.z + p.z * a, v.w + p.w * a);
}

template <uint32_t G>
__global__ void __launch_bounds__(PD_HY4_NT) pd_hy4_turn_kernel(
    float* __restrict__ h, const float* __restrict__ y, const __nv_bfloat16* __restrict__ post_w,
    const float* __restrict__ fn, const PdHy4Gate c, const __nv_bfloat16* __restrict__ read_w,
    float* __restrict__ gates, float* __restrict__ x, __nv_bfloat16* __restrict__ x16,
    __half* __restrict__ wire, uint32_t rows, bool write, bool init, bool read, bool round) {
    constexpr uint32_t RB = PD_HY4_RB, NT = PD_HY4_NT, C = PD_HY4_W / NT;
    __shared__ float ws[RB * (G + 1u) * (NT / 32u)], wy[RB * (NT / 32u)], wx[RB * (NT / 32u)];
    const uint32_t tid = threadIdx.x, r0 = blockIdx.x * RB, n = min(RB, rows - r0);
    float by[RB];
    float4 post[RB];
#pragma unroll
    for (uint32_t r = 0; r < RB; ++r) {
        by[r] = 0.0f;
        post[r] = make_float4(0, 0, 0, 0);
        if (!write || r >= n) continue;
        post[r] = reinterpret_cast<const float4*>(gates)[r0 + r];
#pragma unroll
        for (uint32_t j = 0; j < C; ++j) {
            const float a = y[(size_t)(r0 + r) * PD_HY4_W + j * NT + tid];
            by[r] += a * a;
        }
    }
    if (write) {
        pd_hy4_sum<NT>(by, wy);
#pragma unroll
        for (uint32_t r = 0; r < RB; ++r) by[r] = rsqrtf(by[r] * (1.0f / PD_HY4_W) + c.eps);
    }
    float acc[RB * (G + 1u)];
#pragma unroll
    for (uint32_t i = 0; i < RB * (G + 1u); ++i) acc[i] = 0.0f;
#pragma unroll 1
    for (uint32_t col = tid; col < PD_HY4_W; col += NT) {
        float4 f[G];
        if (read) {
#pragma unroll
            for (uint32_t k = 0; k < G; ++k) f[k] = reinterpret_cast<const float4*>(fn)[k * PD_HY4_W + col];
        }
        const float w = write ? __bfloat162float(post_w[col]) : 1.0f;
#pragma unroll
        for (uint32_t r = 0; r < RB; ++r) {
            if (r >= n) continue;
            float4* hp = reinterpret_cast<float4*>(h) + (size_t)(r0 + r) * PD_HY4_W + col;
            float4 v;
            if (init) {
                const float a = y[(size_t)(r0 + r) * PD_HY4_W + col];
                *hp = v = make_float4(a, a, a, a);
            } else {
                v = *hp;
                if (write) *hp = v = pd_hy4_add(v, post[r], y[(size_t)(r0 + r) * PD_HY4_W + col] * by[r] * w);
            }
            if (read) pd_hy4_dots<G>(acc + r * (G + 1u), f, v);
        }
    }
    if (!read) return;
    pd_hy4_sum<NT>(acc, ws);
    float pre[RB][4], ss[RB];
#pragma unroll
    for (uint32_t r = 0; r < RB; ++r) {
        ss[r] = 0.0f;
        if (r >= n) continue;
        pd_hy4_gates<G>(acc + r * (G + 1u), c, pre[r], tid == r ? reinterpret_cast<float4*>(gates) + r0 + r : nullptr);
    }
    float xv[RB][C];
#pragma unroll
    for (uint32_t r = 0; r < RB; ++r) {
        if (r >= n) continue;
        const float4* hr = reinterpret_cast<const float4*>(h) + (size_t)(r0 + r) * PD_HY4_W + tid;
#pragma unroll
        for (uint32_t j = 0; j < C; ++j) {
            const float4 v = hr[j * NT];
            xv[r][j] = pre[r][0] * v.x + pre[r][1] * v.y + pre[r][2] * v.z + pre[r][3] * v.w;
            ss[r] += xv[r][j] * xv[r][j];
        }
    }
    pd_hy4_sum<NT>(ss, wx);
#pragma unroll
    for (uint32_t r = 0; r < RB; ++r) ss[r] = rsqrtf(ss[r] * (1.0f / PD_HY4_W) + c.eps);
#pragma unroll
    for (uint32_t j = 0; j < C; ++j) {
        const uint32_t col = j * NT + tid;
        const float w = __bfloat162float(read_w[col]);
#pragma unroll
        for (uint32_t r = 0; r < RB; ++r) {
            if (r >= n) continue;
            const size_t at = (size_t)(r0 + r) * PD_HY4_W + col;
            float v = xv[r][j] * ss[r] * w;
            if (round) {
                const __half q = __float2half_rn(v);
                if (wire) wire[at] = q;
                v = __half2float(q);
            }
            if (x) x[at] = v;
            if (x16) x16[at] = __float2bfloat16(v);
        }
    }
}

// a tick's, first: columns [b CT, (b + 1) CT) of row r written, and their part
// of the row's dots -> part [rows][P][G + 1]
template <uint32_t G, bool READ>
__global__ void __launch_bounds__(PD_HY4_CT) pd_hy4_turn_part_kernel(
    float* __restrict__ h, const float* __restrict__ y, const __nv_bfloat16* __restrict__ post_w,
    const float* __restrict__ fn, float eps, const float* __restrict__ gates, float* __restrict__ part,
    bool write, bool init) {
    constexpr uint32_t P = PD_HY4_P, NT = PD_HY4_CT;
    __shared__ float ws[(G + 1u) * (NT / 32u)], wy[NT / 32u];
    const uint32_t tid = threadIdx.x, r = blockIdx.x / P, b = blockIdx.x % P, col = b * NT + tid;
    float4* hp = reinterpret_cast<float4*>(h) + (size_t)r * PD_HY4_W + col;
    // asked for before anything waits: nothing here depends on y
    float4 f[G];
    if constexpr (READ) {
#pragma unroll
        for (uint32_t k = 0; k < G; ++k) f[k] = reinterpret_cast<const float4*>(fn)[k * PD_HY4_W + col];
    }
    float4 v = make_float4(0, 0, 0, 0);
    if (!init) v = *hp;
    if (init || write) {
        const float* yr = y + (size_t)r * PD_HY4_W;
        const float a = yr[col];
        if (write) {
            const float w = __bfloat162float(post_w[col]);
            const float4 post = reinterpret_cast<const float4*>(gates)[r];
            float ss[1] = {0.0f};
#pragma unroll
            for (uint32_t j = 0; j < P; ++j) {
                const float u = yr[j * NT + tid];
                ss[0] += u * u;
            }
            pd_hy4_sum<NT>(ss, wy);
            v = pd_hy4_add(v, post, a * rsqrtf(ss[0] * (1.0f / PD_HY4_W) + eps) * w);
        } else {
            v = make_float4(a, a, a, a);
        }
        *hp = v;
    }
    if constexpr (READ) {
        float acc[G + 1u] = {};
        pd_hy4_dots<G>(acc, f, v);
        pd_hy4_sum<NT>(acc, ws);
#pragma unroll
        for (uint32_t k = 0; k <= G; ++k)
            if (tid == k) part[((size_t)r * P + b) * (G + 1u) + k] = acc[k];
    }
}

// and second: the row's gates from its parts, and the read; a block a row
template <uint32_t G>
__global__ void __launch_bounds__(512) pd_hy4_turn_read_kernel(
    const float* __restrict__ h, const float* __restrict__ part, const PdHy4Gate c,
    const __nv_bfloat16* __restrict__ read_w, float* __restrict__ gates, float* __restrict__ x,
    __nv_bfloat16* __restrict__ x16) {
    constexpr uint32_t NT = 512u, C = PD_HY4_W / NT;
    __shared__ float ws[NT / 32u];
    const uint32_t tid = threadIdx.x, r = blockIdx.x;
    const float4* hr = reinterpret_cast<const float4*>(h) + (size_t)r * PD_HY4_W + tid;
    float4 v[C];
    float w[C];
#pragma unroll
    for (uint32_t j = 0; j < C; ++j) {
        v[j] = hr[j * NT];
        w[j] = __bfloat162float(read_w[j * NT + tid]);
    }
    float acc[G + 1u] = {};
    const float* pr = part + (size_t)r * PD_HY4_P * (G + 1u);
#pragma unroll
    for (uint32_t b = 0; b < PD_HY4_P; ++b)
#pragma unroll
        for (uint32_t k = 0; k <= G; ++k) acc[k] += pr[b * (G + 1u) + k];
    float pre[4], xv[C], ss[1] = {0.0f};
    pd_hy4_gates<G>(acc, c, pre, tid == 0u ? reinterpret_cast<float4*>(gates) + r : nullptr);
#pragma unroll
    for (uint32_t j = 0; j < C; ++j) {
        xv[j] = pre[0] * v[j].x + pre[1] * v[j].y + pre[2] * v[j].z + pre[3] * v[j].w;
        ss[0] += xv[j] * xv[j];
    }
    pd_hy4_sum<NT>(ss, ws);
    const float q = rsqrtf(ss[0] * (1.0f / PD_HY4_W) + c.eps);
#pragma unroll
    for (uint32_t j = 0; j < C; ++j) {
        const uint32_t col = j * NT + tid;
        const float o = xv[j] * q * w[j];
        if (x) x[(size_t)r * PD_HY4_W + col] = o;
        if (x16) x16[(size_t)r * PD_HY4_W + col] = __float2bfloat16(o);
    }
}

// flags: 1 write, 2 init, 4 read, 8 round. `part` [rows][PD_HY4_P][9] f32 takes
// the tick's form, null the prompt's; only the latter rounds.
PD_EXPORT
int pd_hy4_turn(void* h, const void* y, const void* post_w, const void* fn, const float* sb, uint32_t g,
                float hc_eps, float mag, float eps, const void* read_w, void* gates, void* x, void* x16,
                void* wire, void* part, uint32_t rows, uint32_t flags, void* stream) {
    if (rows == 0 || flags == 0) return 0;
    if ((flags & 3u) == 3u || ((flags & 8u) && part) || (wire && !(flags & 8u)) || ((flags & 4u) && g != 8u && g != 4u)) return -2;
    PdHy4Gate c = {};
    if (flags & 4u) {
        c.s0 = sb[0];
        c.s1 = sb[1];
        for (uint32_t i = 0; i < 8u; ++i) c.b[i] = sb[2u + i];
    }
    c.e = hc_eps;
    c.mag = mag;
    c.eps = eps;
    const bool write = (flags & 1u) != 0u, init = (flags & 2u) != 0u, read = (flags & 4u) != 0u;
    const cudaStream_t st = (cudaStream_t)stream;
    if (!part) {
        auto k = g == 4u ? pd_hy4_turn_kernel<4u> : pd_hy4_turn_kernel<8u>;
        k<<<(rows + PD_HY4_RB - 1u) / PD_HY4_RB, PD_HY4_NT, 0, st>>>(
            (float*)h, (const float*)y, (const __nv_bfloat16*)post_w, (const float*)fn, c,
            (const __nv_bfloat16*)read_w, (float*)gates, (float*)x, (__nv_bfloat16*)x16, (__half*)wire, rows,
            write, init, read, (flags & 8u) != 0u);
        return pd_launch_status();
    }
    auto a = !read ? pd_hy4_turn_part_kernel<4u, false>
           : g == 4u ? pd_hy4_turn_part_kernel<4u, true> : pd_hy4_turn_part_kernel<8u, true>;
    a<<<rows * PD_HY4_P, PD_HY4_CT, 0, st>>>((float*)h, (const float*)y, (const __nv_bfloat16*)post_w,
                                             (const float*)fn, eps, (const float*)gates, (float*)part, write, init);
    if (read) {
        auto b = g == 4u ? pd_hy4_turn_read_kernel<4u> : pd_hy4_turn_read_kernel<8u>;
        b<<<rows, 512, 0, st>>>((const float*)h, (const float*)part, c, (const __nv_bfloat16*)read_w, (float*)gates,
                                (float*)x, (__nv_bfloat16*)x16);
    }
    return pd_launch_status();
}

// ---- slot 1196: the Engram's looked-up rows, each to its own norm --------------------------
// raw [rows][16][96] bf16 -> out [rows][1536] f32 = w[head] * rms(raw[head]); a
// warp a head.
__global__ void pd_hy4_engram_in_kernel(const __nv_bfloat16* __restrict__ raw,
                                        const __nv_bfloat16* __restrict__ w, float eps,
                                        float* __restrict__ out) {
    const uint32_t r = blockIdx.x, head = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t at = head * 96u + lane * 3u;
    float v[3], ss = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 3u; ++i) {
        v[i] = __bfloat162float(raw[(size_t)r * 1536u + at + i]);
        ss += v[i] * v[i];
    }
#pragma unroll
    for (uint32_t o = 16u; o > 0u; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float s = rsqrtf(ss / 96.0f + eps);
#pragma unroll
    for (uint32_t i = 0; i < 3u; ++i) out[(size_t)r * 1536u + at + i] = v[i] * s * __bfloat162float(w[at + i]);
}

PD_EXPORT
int pd_hy4_engram_in(const void* raw, const void* w, float eps, void* out, uint32_t rows, void* stream) {
    if (rows == 0) return 0;
    pd_hy4_engram_in_kernel<<<rows, 512, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)raw, (const __nv_bfloat16*)w, eps, (float*)out);
    return pd_launch_status();
}

// ---- slot 1197: the Engram's update of the state --------------------------------------------
// kv [rows][5 W] f32: the value and one key a stream, before their biases. For
// stream i: d = (nk_i rms(k_i)) . (nq_i rms(h_i)) / sqrt W,
// gate = sigmoid(sign(d) sqrt(max(|d|, 1e-6))),
// h_i += (gate + scale_i) * gamma * rms(v). col [W][16] f32, a column's
// constants: {value bias, gamma, 0, 0}, key biases, nk_i nq_i, scales. Row r of
// kv goes to pass row at[r].
__global__ void __launch_bounds__(PD_HY4_NT) pd_hy4_engram_kernel(
    float* __restrict__ h, const float* __restrict__ kv, const float* __restrict__ col, float eps,
    const uint32_t* __restrict__ at) {
    __shared__ float ws[13 * (PD_HY4_NT / 32u)];
    const uint32_t r = blockIdx.x, tid = threadIdx.x;
    const float* k = kv + (size_t)r * 5u * PD_HY4_W;
    float4* hr = reinterpret_cast<float4*>(h) + (size_t)at[r] * PD_HY4_W;
    float a[13];  // value, keys, streams, dots
#pragma unroll
    for (uint32_t i = 0; i < 13u; ++i) a[i] = 0.0f;
    float v[12];
#pragma unroll 1
    for (uint32_t j = 0; j < 12u; ++j) {
        const uint32_t c = (j >> 2) * 1024u + tid * 4u + (j & 3u);
        const float4* cc = reinterpret_cast<const float4*>(col) + c * 4u;
        const float4 c0 = cc[0], kb = cc[1], nn = cc[2], s = hr[c];
        v[j] = k[c] + c0.x;
        const float k0 = k[PD_HY4_W + c] + kb.x, k1 = k[2u * PD_HY4_W + c] + kb.y;
        const float k2 = k[3u * PD_HY4_W + c] + kb.z, k3 = k[4u * PD_HY4_W + c] + kb.w;
        a[0] += v[j] * v[j];
        v[j] *= c0.y;
        a[1] += k0 * k0;
        a[2] += k1 * k1;
        a[3] += k2 * k2;
        a[4] += k3 * k3;
        a[5] += s.x * s.x;
        a[6] += s.y * s.y;
        a[7] += s.z * s.z;
        a[8] += s.w * s.w;
        a[9] += k0 * nn.x * s.x;
        a[10] += k1 * nn.y * s.y;
        a[11] += k2 * nn.z * s.z;
        a[12] += k3 * nn.w * s.w;
    }
    pd_hy4_sum<PD_HY4_NT>(a, ws);
    constexpr float iw = 1.0f / PD_HY4_W;
    const float sv = rsqrtf(a[0] * iw + eps);
    float gate[4];
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const float d = a[9u + i] * rsqrtf(a[1u + i] * iw + eps) * rsqrtf(a[5u + i] * iw + eps) *
                        0.018042195912175804f;  // 1 / sqrt 3072
        const float m = sqrtf(fmaxf(fabsf(d), 1e-6f));
        gate[i] = 1.0f / (1.0f + expf(d > 0.0f ? -m : (d < 0.0f ? m : 0.0f)));
    }
#pragma unroll
    for (uint32_t j = 0; j < 12u; ++j) {
        const uint32_t c = (j >> 2) * 1024u + tid * 4u + (j & 3u);
        const float4 sc = reinterpret_cast<const float4*>(col)[c * 4u + 3u];
        const float u = v[j] * sv;
        float4 s = hr[c];
        s.x += (gate[0] + sc.x) * u;
        s.y += (gate[1] + sc.y) * u;
        s.z += (gate[2] + sc.z) * u;
        s.w += (gate[3] + sc.w) * u;
        hr[c] = s;
    }
}

PD_EXPORT
int pd_hy4_engram(void* h, const void* kv, const void* col, float eps, const void* at, uint32_t rows,
                  void* stream) {
    if (rows == 0) return 0;
    pd_hy4_engram_kernel<<<rows, PD_HY4_NT, 0, (cudaStream_t)stream>>>(
        (float*)h, (const float*)kv, (const float*)col, eps, (const uint32_t*)at);
    return pd_launch_status();
}

// ---- slot 1201: y = w * rms(x) over columns [off, off + width) of a wider plane ---------------
// f32 and / or bf16 out, [rows][width].
__global__ void __launch_bounds__(256) pd_rmsnorm_at_kernel(
    const float* __restrict__ x, uint32_t stride, const __nv_bfloat16* __restrict__ w, uint32_t width,
    float eps, float* __restrict__ y, __nv_bfloat16* __restrict__ y16) {
    __shared__ float ws[8];
    const uint32_t r = blockIdx.x, lane = threadIdx.x & 31u;
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t)r * stride);
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < width / 4u; i += 256u) {
        const float4 v = xr[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
#pragma unroll
    for (uint32_t o = 16u; o > 0u; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0u) ws[threadIdx.x >> 5] = ss;
    __syncthreads();
    ss = ws[0];
#pragma unroll
    for (uint32_t i = 1; i < 8u; ++i) ss += ws[i];
    const float s = rsqrtf(ss / (float)width + eps);
    for (uint32_t i = threadIdx.x; i < width / 4u; i += 256u) {
        const float4 v = xr[i];
        const __nv_bfloat16* wi = w + i * 4u;
        const float4 o = make_float4(v.x * s * __bfloat162float(wi[0]), v.y * s * __bfloat162float(wi[1]),
                                     v.z * s * __bfloat162float(wi[2]), v.w * s * __bfloat162float(wi[3]));
        const size_t at = (size_t)r * width + i * 4u;
        if (y) *reinterpret_cast<float4*>(y + at) = o;
        if (y16)
            *reinterpret_cast<uint2*>(y16 + at) = make_uint2(pd_mla_bf2(o.x, o.y), pd_mla_bf2(o.z, o.w));
    }
}

PD_EXPORT
int pd_rmsnorm_at(const void* x, uint32_t stride, uint32_t off, const void* w, uint32_t width, float eps,
                  void* y, void* y16, uint32_t rows, void* stream) {
    if (rows == 0) return 0;
    if (((stride | off | width) & 3u) != 0u || off + width > stride) return cudaErrorInvalidValue;
    pd_rmsnorm_at_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        (const float*)x + off, stride, (const __nv_bfloat16*)w, width, eps, (float*)y,
        (__nv_bfloat16*)y16);
    return pd_launch_status();
}

// ---- slot 1202: [the routed experts' sum | the shared expert's silu(g) * u] ----------------------
// What one down projection stacked by columns reads. part [rows][k][width] f32
// (f16 with `half`), weighted already; gu [rows, stride] holds g [ff] at off,
// then u [ff]. f32 and / or bf16 out, [rows][width + ff].
__global__ void __launch_bounds__(256) pd_moe_fold_gated_kernel(
    const void* __restrict__ part, bool half, uint32_t k, uint32_t width, const float* __restrict__ gu,
    uint32_t stride, uint32_t ff, float* __restrict__ y, __nv_bfloat16* __restrict__ y16) {
    const uint32_t r = blockIdx.x;
    const float* g = gu + (size_t)r * stride;
    for (uint32_t i = threadIdx.x; i < (width + ff) / 4u; i += 256u) {
        const uint32_t c = i * 4u;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (c < width) {
            for (uint32_t j = 0; j < k; ++j) {
                const size_t at = ((size_t)r * k + j) * width + c;
                if (half) {
                    const ushort4 h = *reinterpret_cast<const ushort4*>((const __half*)part + at);
                    v[0] += __half2float(*reinterpret_cast<const __half*>(&h.x));
                    v[1] += __half2float(*reinterpret_cast<const __half*>(&h.y));
                    v[2] += __half2float(*reinterpret_cast<const __half*>(&h.z));
                    v[3] += __half2float(*reinterpret_cast<const __half*>(&h.w));
                } else {
                    const float4 h = *reinterpret_cast<const float4*>((const float*)part + at);
                    v[0] += h.x;
                    v[1] += h.y;
                    v[2] += h.z;
                    v[3] += h.w;
                }
            }
        } else {
            const float4 a = *reinterpret_cast<const float4*>(g + (c - width));
            const float4 b = *reinterpret_cast<const float4*>(g + (c - width) + ff);
            v[0] = a.x / (1.0f + expf(-a.x)) * b.x;
            v[1] = a.y / (1.0f + expf(-a.y)) * b.y;
            v[2] = a.z / (1.0f + expf(-a.z)) * b.z;
            v[3] = a.w / (1.0f + expf(-a.w)) * b.w;
        }
        const size_t at = (size_t)r * (width + ff) + c;
        if (y) *reinterpret_cast<float4*>(y + at) = make_float4(v[0], v[1], v[2], v[3]);
        if (y16)
            *reinterpret_cast<uint2*>(y16 + at) = make_uint2(pd_mla_bf2(v[0], v[1]), pd_mla_bf2(v[2], v[3]));
    }
}

PD_EXPORT
int pd_moe_fold_gated(const void* part, uint32_t half, uint32_t k, uint32_t width, const void* gu,
                      uint32_t stride, uint32_t off, uint32_t ff, void* y, void* y16, uint32_t rows,
                      void* stream) {
    if (rows == 0) return 0;
    if (((stride | off | width | ff) & 3u) != 0u || off + 2u * ff > stride) return cudaErrorInvalidValue;
    pd_moe_fold_gated_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        part, half != 0u, k, width, (const float*)gu + off, stride, ff, (float*)y, (__nv_bfloat16*)y16);
    return pd_launch_status();
}
