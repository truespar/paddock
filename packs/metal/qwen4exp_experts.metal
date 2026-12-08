// Qwen4 prompt experts below the matrix threshold: every routed entry keeps
// the singleton vector contract (q4a_vector_step<4,Q4_GROUP,16>, MLX's
// gather_qmv), but entries of one expert share its weight walk. The ordered
// route list (q4a_expert_order*) is cut into segments of at most R entries of
// one expert; a SIMD walks its C columns once per step and applies every
// loaded code to all of the segment's rows (q4a_mvx_slice_rows' schedule).
// Per row and column the arithmetic is the singleton's: lane l covers
// k = 16l, 16l+512, ...; per step the F32 bias subtotal of the raw values, the
// nibble-compensated activations, four mul/add sub-dots folded into the dot
// in order, fma(dot, scale, bias_sum*bias) added to the lane sum; simd_sum
// and BF16 rounding. Only the sharing of loads changes, never a row's terms,
// so a neighbour's route list cannot change a row's bits.
// (entries per segment, columns per SIMD) of the compiled programs.
#define Q4A_EXPERT_GU_SHAPES(X) X(1,2) X(1,4) X(1,8) X(2,4) X(2,2)
#define Q4A_EXPERT_DOWN_SHAPES(X) X(1,4) X(1,8) X(1,16) X(2,4) X(2,8) X(2,16)
#ifdef PADDOCK_QWEN4_MOE

// Segments of the ordered list: segs[0] = count, then (first sorted position,
// length) pairs, expert-major; an expert's run of n entries is cut into
// ceil(n/R) near-equal segments. One thread per expert binary-searches its
// run (keys sort by expert; invalid routes sort last). p = entries, R.
kernel void q4a_expert_segments(device const uint* ids [[buffer(0)]],device const uint* order [[buffer(1)]],
    device uint* segs [[buffer(2)]],constant uint* p [[buffer(3)]],uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint totals[16],offsets[16];
    const uint entries=p[0],R=p[1];
    auto key=[&](uint at) { const uint e=order[at];return e<entries ? ids[e] : UINT_MAX; };
    auto bound=[&](uint expert) {
        uint lo=0,hi=entries;
        while(lo<hi) {uint mid=(lo+hi)/2;if(key(mid)<expert)lo=mid+1;else hi=mid;}
        return lo;
    };
    const uint first=tid<Q4_EXPERTS ? bound(tid) : 0;
    const uint length=tid<Q4_EXPERTS ? bound(tid+1)-first : 0;
    const uint count=(length+R-1)/R;
    const uint before=simd_prefix_exclusive_sum(count),sum=simd_sum(count);
    if(lane==0)totals[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0) {
        const uint v=lane<sgs ? totals[lane] : 0;
        const uint prefix=simd_prefix_exclusive_sum(v),total=simd_sum(v);
        if(lane<sgs)offsets[lane]=prefix;
        if(lane==0)segs[0]=total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint out=offsets[sg]+before,at=first;
    for(uint j=0;j<count;++j) {
        const uint n=length/count+(j<length%count ? 1 : 0);
        segs[1+2*(out+j)]=at;segs[2+2*(out+j)]=n;at+=n;
    }
}

// One segment's walk: Planes weight planes (gate and up share the rows) x C
// columns x up to R rows. acc[plane][row][column] are the lane sums.
template<uint R,uint C,uint Planes>
inline void q4a_expert_slice_walk(device const uchar* w0,device const uchar* w1,
    const thread array<device const float*,R>& xr,uint rows,uint K,uint N,ulong expert,uint col,uint lane,
    thread float (&acc)[Planes][R][C]) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    const ulong totalN=ulong(N)*Q4_EXPERTS;
    #pragma unroll
    for(uint q=0;q<Planes;++q)
        #pragma unroll
        for(uint r=0;r<R;++r)
            #pragma unroll
            for(uint c=0;c<C;++c)acc[q][r][c]=0;
    for(uint k=lane*16;k<K;k+=512) {
        uint2 cw[Planes][C];float sc[Planes][C],bi[Planes][C];
        #pragma unroll
        for(uint q=0;q<Planes;++q) {
            device const uchar* wq=q==0 ? w0 : w1;
            device const uint2* codes=reinterpret_cast<device const uint2*>(wq);
            device const bfloat* scales=reinterpret_cast<device const bfloat*>(wq+ulong(K)*totalN/2);
            device const bfloat* biases=scales+ulong(K)*totalN/Q4_GROUP;
            #pragma unroll
            for(uint c=0;c<C;++c) {
                const ulong at=(expert*N+min(col+c,N-1))*K+k;
                cw[q][c]=codes[at/16];
                sc[q][c]=float(scales[at/Q4_GROUP]);bi[q][c]=float(biases[at/Q4_GROUP]);
            }
        }
        float dot[Planes][R][C],bs[R];
        #pragma unroll
        for(uint r=0;r<R;++r) {
            bs[r]=0;
            #pragma unroll
            for(uint q=0;q<Planes;++q)
                #pragma unroll
                for(uint c=0;c<C;++c)dot[q][r][c]=0;
        }
        #pragma unroll
        for(uint j=0;j<4;++j) {
            float a[R][4];
            #pragma unroll
            for(uint r=0;r<R;++r) {
                const float4 v=r<rows ? *reinterpret_cast<device const float4*>(xr[r]+k+4*j) : float4(0);
                bs[r]+=q4a_bias4(v.x,v.y,v.z,v.w);
                a[r][0]=v.x;a[r][1]=v.y*0.0625f;a[r][2]=v.z*0.00390625f;a[r][3]=v.w*0.000244140625f;
            }
            #pragma unroll
            for(uint q=0;q<Planes;++q)
                #pragma unroll
                for(uint c=0;c<C;++c) {
                    const uint s=(j<2 ? cw[q][c].x : cw[q][c].y)>>((j&1)*16);
                    const float w0=float(s&15),w1=float(s&0x00f0),w2=float(s&0x0f00),w3=float(s&0xf000);
                    #pragma unroll
                    for(uint r=0;r<R;++r) {
                        float sub=w0*a[r][0];
                        sub+=w1*a[r][1];
                        sub+=w2*a[r][2];
                        sub+=w3*a[r][3];
                        dot[q][r][c]+=sub;
                    }
                }
        }
        #pragma unroll
        for(uint q=0;q<Planes;++q)
            #pragma unroll
            for(uint r=0;r<R;++r)
                #pragma unroll
                for(uint c=0;c<C;++c)acc[q][r][c]+=fma(dot[q][r][c],sc[q][c],bs[r]*bi[q][c]);
    }
}

// Segment g.y (beyond segs[0]: nothing), columns (g.x*SIMDs + SIMD)*C.
// One-entry programs need no segment list: g.y is the sorted position, and
// invalid routes (sorted last) are skipped. p = K, N (per expert), entries,
// input per entry (down) or per token (gate/up).
#define Q4A_EXPERT_SEGMENT(g,sg,sgs,R,C) \
    const uint K=p[0],N=p[1],col=(g.x*sgs+sg)*C; \
    if(col>=N)return; \
    uint first,rows; \
    if(R==1) { \
        if(g.y>=p[2])return; \
        first=g.y;rows=1; \
    } else { \
        if(g.y>=segs[0])return; \
        first=segs[1+2*g.y];rows=segs[2+2*g.y]; \
    } \
    uint entry[R]; \
    for(uint r=0;r<R;++r)entry[r]=order[first+min(r,rows-1)]; \
    if(R==1 && (entry[0]>=p[2] || ids[entry[0]]>=Q4_EXPERTS))return; \
    const ulong expert=ids[entry[0]]; \
    array<device const float*,R> xr; \
    for(uint r=0;r<R;++r)xr[r]=x+ulong(p[3] ? entry[r] : entry[r]/Q4_ACTIVE)*K;

// Routed gate/up with SwiGLU: act[entry] = the q4a_expert_gate_up_* epilogue.
#define Q4A_EXPERT_GU_SLICE(R,C) \
kernel void q4a_expert_gu_slice##R##c##C(device const uchar* gate [[buffer(0)]],device const uchar* up [[buffer(1)]], \
    device const float* x [[buffer(2)]],device const uint* ids [[buffer(3)]],device const uint* order [[buffer(4)]], \
    device const uint* segs [[buffer(5)]],device float* act [[buffer(6)]],constant uint* p [[buffer(7)]], \
    uint2 g [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]], \
    uint sgs [[simdgroups_per_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    Q4A_EXPERT_SEGMENT(g,sg,sgs,R,C) \
    float acc[2][R][C]; \
    q4a_expert_slice_walk<R,C,2>(gate,up,xr,rows,K,N,expert,col,lane,acc); \
    for(uint r=0;r<R;++r) \
        for(uint c=0;c<C;++c) { \
            const float gv=mlx_bf(simd_sum(acc[0][r][c])),uv=mlx_bf(simd_sum(acc[1][r][c])); \
            if(lane==0 && r<rows && col+c<N)act[ulong(entry[r])*N+col+c]=mlx_bf(mlx_bf(gv*mlx_sigmoid_bf(gv))*uv); \
        } \
}
// Routed down (or any one-plane routed projection): y[entry] = BF16 value.
#define Q4A_EXPERT_PLANE_SLICE(R,C) \
kernel void q4a_expert_slice##R##c##C(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device const uint* ids [[buffer(2)]],device const uint* order [[buffer(3)]],device const uint* segs [[buffer(4)]], \
    device float* y [[buffer(5)]],constant uint* p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint sgs [[simdgroups_per_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    Q4A_EXPERT_SEGMENT(g,sg,sgs,R,C) \
    float acc[1][R][C]; \
    q4a_expert_slice_walk<R,C,1>(w,w,xr,rows,K,N,expert,col,lane,acc); \
    for(uint r=0;r<R;++r) \
        for(uint c=0;c<C;++c) { \
            const float v=simd_sum(acc[0][r][c]); \
            if(lane==0 && r<rows && col+c<N)y[ulong(entry[r])*N+col+c]=mlx_bf(v); \
        } \
}
Q4A_EXPERT_GU_SHAPES(Q4A_EXPERT_GU_SLICE)
Q4A_EXPERT_DOWN_SHAPES(Q4A_EXPERT_PLANE_SLICE)
#undef Q4A_EXPERT_GU_SLICE
#undef Q4A_EXPERT_PLANE_SLICE
#undef Q4A_EXPERT_SEGMENT

#else
// Flash Next keeps its own prompt-expert programs; same names, no work.
kernel void q4a_expert_segments(device uint* segs [[buffer(2)]]) {}
#define Q4A_EXPERT_GU_STUB(R,C) kernel void q4a_expert_gu_slice##R##c##C(device float* y [[buffer(6)]]) {}
#define Q4A_EXPERT_DOWN_STUB(R,C) kernel void q4a_expert_slice##R##c##C(device float* y [[buffer(5)]]) {}
Q4A_EXPERT_GU_SHAPES(Q4A_EXPERT_GU_STUB)
Q4A_EXPERT_DOWN_SHAPES(Q4A_EXPERT_DOWN_STUB)
#undef Q4A_EXPERT_GU_STUB
#undef Q4A_EXPERT_DOWN_STUB
#endif
#undef Q4A_EXPERT_GU_SHAPES
#undef Q4A_EXPERT_DOWN_SHAPES
