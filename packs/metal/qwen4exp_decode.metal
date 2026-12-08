// Qwen4 decode matvec load schedules. Every kernel here keeps the exact
// per-output arithmetic of q4a_vector_step<4,Q4_GROUP,16> (MLX's singleton
// qmv_fast contract): lane l walks k = 16l, 16l+512, ...; per step the F32
// bias subtotal, nibble-compensated activations, the four packed sub-dots,
// fma(dot, scale, bias_sum*bias) and the sequential per-lane accumulation;
// then simd_sum and one BF16 rounding. Only WHEN the loads issue changes:
// one 8-byte code load per output per step, and Unroll steps' loads issued
// before their in-order accumulation, so a SIMD keeps more bytes in flight.
// Decode is latency-bound at these sizes (n=2048 outputs leave most of the
// GPU idle between dependent loads), not arithmetic-bound.
template<uint Unroll>
inline void q4a_mvx_prepare(const float4 xv[4],thread float* a,thread float& bias_sum) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    bias_sum=0;
    #pragma unroll
    for(uint j=0;j<4;++j) {
        a[4*j]=xv[j].x;a[4*j+1]=xv[j].y;a[4*j+2]=xv[j].z;a[4*j+3]=xv[j].w;
        bias_sum+=q4a_bias4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]);
        a[4*j+1]*=0.0625f;a[4*j+2]*=0.00390625f;a[4*j+3]*=0.000244140625f;
    }
}
template<bool Fma=false>
inline float q4a_mvx_dot(uint2 codes,const thread float* a) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    float dot=0;
    #pragma unroll
    for(uint j=0;j<4;++j) {
        uint c=(j<2 ? codes.x : codes.y)>>((j&1)*16);
        float sub=float(c&15)*a[4*j];
        if(Fma) {
            sub=fma(float(c&0x00f0),a[4*j+1],sub);
            sub=fma(float(c&0x0f00),a[4*j+2],sub);
            sub=fma(float(c&0xf000),a[4*j+3],sub);
        } else {
            sub+=float(c&0x00f0)*a[4*j+1];
            sub+=float(c&0x0f00)*a[4*j+2];
            sub+=float(c&0xf000)*a[4*j+3];
        }
        dot+=sub;
    }
    return dot;
}
template<uint Outputs,uint Unroll,typename In=float,bool Fma=false>
inline void q4a_mvx(device const uchar* w,device const In* x,device float* y,
    uint K,uint totalN,uint N,uint col,uint lane,ulong expert) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    if(col>=N)return;
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(K)*totalN/2);
    device const bfloat* biases=scales+ulong(K)*totalN/Q4_GROUP;
    device const uint2* codes=reinterpret_cast<device const uint2*>(w);
    ulong base[Outputs];
    #pragma unroll
    for(uint c=0;c<Outputs;++c)base[c]=(expert*N+min(col+c,N-1))*K;
    float sums[Outputs];
    #pragma unroll
    for(uint c=0;c<Outputs;++c)sums[c]=0;
    uint k=lane*16;
    for(;k+512*(Unroll-1)<K;k+=512*Unroll) {
        float4 xv[Unroll][4];uint2 wv[Unroll][Outputs];float sc[Unroll][Outputs],bi[Unroll][Outputs];
        #pragma unroll
        for(uint u=0;u<Unroll;++u) {
            #pragma unroll
            for(uint j=0;j<4;++j)xv[u][j]=float4(*reinterpret_cast<device const vec<In,4>*>(x+k+512*u+4*j));
            #pragma unroll
            for(uint c=0;c<Outputs;++c) {
                ulong first=base[c]+k+512*u;
                wv[u][c]=codes[first/16];
                sc[u][c]=float(scales[first/Q4_GROUP]);bi[u][c]=float(biases[first/Q4_GROUP]);
            }
        }
        #pragma unroll
        for(uint u=0;u<Unroll;++u) {
            float a[16];float bias_sum;
            q4a_mvx_prepare<1>(xv[u],a,bias_sum);
            #pragma unroll
            for(uint c=0;c<Outputs;++c) {
                float term=fma(q4a_mvx_dot<Fma>(wv[u][c],a),sc[u][c],bias_sum*bi[u][c]);
                sums[c]+=term;
            }
        }
    }
    for(;k<K;k+=512) {
        float4 xv[4];
        #pragma unroll
        for(uint j=0;j<4;++j)xv[j]=float4(*reinterpret_cast<device const vec<In,4>*>(x+k+4*j));
        float a[16];float bias_sum;
        q4a_mvx_prepare<1>(xv,a,bias_sum);
        #pragma unroll
        for(uint c=0;c<Outputs;++c) {
            ulong first=base[c]+k;
            float term=fma(q4a_mvx_dot<Fma>(codes[first/16],a),float(scales[first/Q4_GROUP]),bias_sum*float(biases[first/Q4_GROUP]));
            sums[c]+=term;
        }
    }
    #pragma unroll
    for(uint c=0;c<Outputs;++c) {
        float sum=simd_sum(sums[c]);
        if(lane==0 && col+c<N)y[col+c]=mlx_bf(sum);
    }
}
// q4a_mv4_fast's ABI (p = K, N, rows, bits, group, parts, first row; grid
// y = row). One SIMD owns Outputs adjacent outputs; any threadgroup width.
#define Q4A_MVX(O,U) \
kernel void q4a_mvx_o##O##u##U(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint sgs [[simdgroups_per_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    const ulong row=ulong(p[6])+g.y; \
    q4a_mvx<O,U>(w,x+row*p[0],y+row*p[1],p[0],p[1],p[1],(g.x*sgs+sg)*O,lane,0); \
}
Q4A_MVX(1,1)
Q4A_MVX(1,2)
Q4A_MVX(1,4)
Q4A_MVX(1,8)
Q4A_MVX(2,1)
Q4A_MVX(2,2)
Q4A_MVX(2,4)
Q4A_MVX(4,1)
Q4A_MVX(4,2)
Q4A_MVX(4,4)
Q4A_MVX(8,1)
Q4A_MVX(8,2)
#undef Q4A_MVX
// The same schedules with each sub-dot's later products added by fma: exact
// for BF16-valued activations (see the Fma note above q4a_mvx_shared).
#define Q4A_MVXF(O,U) \
kernel void q4a_mvx_o##O##u##U##f(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint sgs [[simdgroups_per_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    const ulong row=ulong(p[6])+g.y; \
    q4a_mvx<O,U,float,true>(w,x+row*p[0],y+row*p[1],p[0],p[1],p[1],(g.x*sgs+sg)*O,lane,0); \
}
Q4A_MVXF(1,4)
Q4A_MVXF(1,2)
Q4A_MVXF(2,2)
Q4A_MVXF(2,4)
Q4A_MVXF(4,1)
Q4A_MVXF(4,2)
Q4A_MVXF(4,4)
#undef Q4A_MVXF
// The same singleton schedule for several decode rows, rows on grid x (the
// fastest-varying threadgroup index): the rows' threadgroups for one column
// block run back to back and share its weights through the cache instead of
// one SIMD walking every row (the q4a_mvx_rows/shared schedules). Each row
// is a q4a_mvx<O,U> launch of its own, bit for bit. Grid: rows, columns.
#define Q4A_MVX_RX(O,U) \
kernel void q4a_mvx_o##O##u##U##_rx(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint sgs [[simdgroups_per_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    if(g.x>=p[2])return; \
    const ulong row=ulong(p[6])+g.x; \
    q4a_mvx<O,U>(w,x+row*p[0],y+row*p[1],p[0],p[1],p[1],(g.y*sgs+sg)*O,lane,0); \
}
Q4A_MVX_RX(1,4)
Q4A_MVX_RX(1,2)
Q4A_MVX_RX(2,2)
Q4A_MVX_RX(4,1)
#undef Q4A_MVX_RX
// Diagnostic: BF16 decode inputs (x as bfloat), rows on grid x.
#define Q4A_MVX_RXB(O,U) \
kernel void q4a_mvx_o##O##u##U##_rxb(device const uchar* w [[buffer(0)]],device const bfloat* x [[buffer(1)]], \
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint sgs [[simdgroups_per_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    if(g.x>=p[2])return; \
    const ulong row=ulong(p[6])+g.x; \
    q4a_mvx<O,U,bfloat>(w,x+row*p[0],y+row*p[1],p[0],p[1],p[1],(g.y*sgs+sg)*O,lane,0); \
}
Q4A_MVX_RXB(4,1)
Q4A_MVX_RXB(1,4)
Q4A_MVX_RXB(2,2)
#undef Q4A_MVX_RXB

// Routed-expert down projection, q4a_expert4_fast's ABI (p = K, N, entries,
// input per entry, experts; grid y = route entry) on the q4a_mvx schedule.
#define Q4A_EXPERTX(O,U) \
kernel void q4a_expertx_o##O##u##U(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device const uint* ids [[buffer(2)]],device float* y [[buffer(3)]],device const uint* order [[buffer(4)]], \
    constant uint* p [[buffer(5)]],uint2 g [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint sgs [[simdgroups_per_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    const uint entry=g.y;if(entry>=p[2])return; \
    const uint expert=ids[entry];if(expert>=p[4])return; \
    q4a_mvx<O,U>(w,x+ulong(p[3] ? entry : entry/Q4_ACTIVE)*p[0],y+ulong(entry)*p[1], \
        p[0],p[1]*p[4],p[1],(g.x*sgs+sg)*O,lane,expert); \
}
Q4A_EXPERTX(2,1)
#undef Q4A_EXPERTX

// Routed + shared expert gate/up with SiLU gating, q4a_expert_gate_up_pair2's
// ABI and pairing (equal expert IDs share loads; shared-expert rows pair
// directly), one output column per SIMD on the q4a_mvx schedule. Each row's
// per-plane walk is q4a_vector_step<4,Q4_GROUP,16>'s; the gate/up epilogue
// is the pair kernel's.
template<uint Rows,uint Unroll,uint Columns=1>
inline void q4a_gate_up_x(device const uchar* gw,device const uchar* uw,ulong totalN,
    device const float* x0,device const float* x1,device float* out0,device float* out1,
    uint K,uint N,uint col,uint expert,uint lane) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    device const uchar* planes[2]={gw,uw};
    device const float* xs[2]={x0,x1};
    device const bfloat* scales[2];device const bfloat* biases[2];device const uint2* codes[2];
    #pragma unroll
    for(uint q=0;q<2;++q) {
        scales[q]=reinterpret_cast<device const bfloat*>(planes[q]+ulong(K)*totalN/2);
        biases[q]=scales[q]+ulong(K)*totalN/Q4_GROUP;
        codes[q]=reinterpret_cast<device const uint2*>(planes[q]);
    }
    ulong base[Columns];
    #pragma unroll
    for(uint c=0;c<Columns;++c)base[c]=(ulong(expert)*N+min(col+c,N-1))*K;
    float sums[Rows][2][Columns]={};
    uint k=lane*16;
    for(;k+512*(Unroll-1)<K;k+=512*Unroll) {
        float4 xv[Unroll][Rows][4];uint2 wv[Unroll][2][Columns];float sc[Unroll][2][Columns],bi[Unroll][2][Columns];
        #pragma unroll
        for(uint u=0;u<Unroll;++u) {
            #pragma unroll
            for(uint r=0;r<Rows;++r)
                #pragma unroll
                for(uint j=0;j<4;++j)xv[u][r][j]=*reinterpret_cast<device const float4*>(xs[r]+k+512*u+4*j);
            #pragma unroll
            for(uint q=0;q<2;++q)
                #pragma unroll
                for(uint c=0;c<Columns;++c) {
                    ulong first=base[c]+k+512*u;
                    wv[u][q][c]=codes[q][first/16];
                    sc[u][q][c]=float(scales[q][first/Q4_GROUP]);bi[u][q][c]=float(biases[q][first/Q4_GROUP]);
                }
        }
        #pragma unroll
        for(uint u=0;u<Unroll;++u) {
            #pragma unroll
            for(uint r=0;r<Rows;++r) {
                float a[16];float bias_sum;
                q4a_mvx_prepare<1>(xv[u][r],a,bias_sum);
                #pragma unroll
                for(uint q=0;q<2;++q)
                    #pragma unroll
                    for(uint c=0;c<Columns;++c) {
                        float term=fma(q4a_mvx_dot(wv[u][q][c],a),sc[u][q][c],bias_sum*bi[u][q][c]);
                        sums[r][q][c]+=term;
                    }
            }
        }
    }
    for(;k<K;k+=512) {
        #pragma unroll
        for(uint r=0;r<Rows;++r) {
            float4 xv[4];
            #pragma unroll
            for(uint j=0;j<4;++j)xv[j]=*reinterpret_cast<device const float4*>(xs[r]+k+4*j);
            float a[16];float bias_sum;
            q4a_mvx_prepare<1>(xv,a,bias_sum);
            #pragma unroll
            for(uint q=0;q<2;++q)
                #pragma unroll
                for(uint c=0;c<Columns;++c) {
                    ulong first=base[c]+k;
                    float term=fma(q4a_mvx_dot(codes[q][first/16],a),float(scales[q][first/Q4_GROUP]),
                        bias_sum*float(biases[q][first/Q4_GROUP]));
                    sums[r][q][c]+=term;
                }
        }
    }
    #pragma unroll
    for(uint r=0;r<Rows;++r)
        #pragma unroll
        for(uint c=0;c<Columns;++c) {
            float gate=mlx_bf(simd_sum(sums[r][0][c])),up=mlx_bf(simd_sum(sums[r][1][c]));
            if(lane==0 && col+c<N)(r==0 ? out0 : out1)[col+c]=mlx_bf(mlx_bf(gate*mlx_sigmoid_bf(gate))*up);
        }
}
template<uint Unroll,uint Columns>
inline void q4a_gate_up_x_pair(device const uchar* gw,device const uchar* uw,
    device const uchar* sgw,device const uchar* suw,device const float* x,
    device const uint* ids,device float* act,device float* shared_act,
    constant uint* p,uint2 g,uint sg,uint sgs,uint lane) {
    const uint K=p[0],N=p[1],E=p[3],row=g.y/(Q4_ACTIVE+1),slot=g.y%(Q4_ACTIVE+1);
    const uint col=(g.x*sgs+sg)*Columns;
    if(col>=N || row>=p[2])return;
    const bool shared=slot==Q4_ACTIVE;
    uint entry=row*Q4_ACTIVE+slot;const uint expert=shared ? 0 : ids[entry];
    if(!shared && expert>=E)return;
    uint partner=UINT_MAX,rank=0;
    if(shared) {
        if(row%2)return;
        if(row+1<p[2])partner=row+1;
        entry=row;
    } else {
        for(uint i=lane;i<p[2]*Q4_ACTIVE;i+=32) {
            bool same=ids[i]==expert;
            rank+=same && i<entry;
            if(same && i>entry)partner=min(partner,i);
        }
        rank=simd_sum(rank);partner=simd_min(partner);
        if(rank%2)return;
    }
    device const uchar* g0=shared ? sgw : gw;device const uchar* u0=shared ? suw : uw;
    const ulong totalN=shared ? N : ulong(N)*E;
    device float* outs=shared ? shared_act : act;
    // shared rows index by request row; routed rows by route entry
    const uint xrow=shared ? entry : row;
    if(partner==UINT_MAX) {
        q4a_gate_up_x<1,Unroll,Columns>(g0,u0,totalN,x+ulong(xrow)*K,x,outs+ulong(entry)*N,outs,K,N,col,expert,lane);
    } else {
        const uint other=shared ? partner : partner/Q4_ACTIVE;
        q4a_gate_up_x<2,Unroll,Columns>(g0,u0,totalN,x+ulong(xrow)*K,x+ulong(other)*K,
            outs+ulong(entry)*N,outs+ulong(partner)*N,K,N,col,expert,lane);
    }
}
#define Q4A_GATE_UP_X(C,U) \
kernel void q4a_gate_up_x_c##C##u##U(device const uchar* gw [[buffer(0)]],device const uchar* uw [[buffer(1)]], \
    device const uchar* sgw [[buffer(2)]],device const uchar* suw [[buffer(3)]], \
    device const float* x [[buffer(4)]],device const uint* ids [[buffer(5)]], \
    device float* act [[buffer(6)]],device float* shared_act [[buffer(7)]],constant uint* p [[buffer(8)]], \
    uint2 g [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]], \
    uint sgs [[simdgroups_per_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    q4a_gate_up_x_pair<U,C>(gw,uw,sgw,suw,x,ids,act,shared_act,p,g,sg,sgs,lane); \
}
Q4A_GATE_UP_X(1,1)
Q4A_GATE_UP_X(1,2)
Q4A_GATE_UP_X(1,4)
Q4A_GATE_UP_X(2,1)
Q4A_GATE_UP_X(2,2)
Q4A_GATE_UP_X(4,1)
#undef Q4A_GATE_UP_X

// Independent decode rows sharing each compressed load (q4a_mv4_fast_rows4's
// ABI: p = K, N, rows, bits, group, parts, first row; grid y = row group of
// Rows). Every row keeps its singleton walk, rounding and reduction - a
// request's logits never depend on who shares its tick.
template<uint Rows,uint Columns>
inline void q4a_mvx_rows(device const uchar* w,device const float* x,device float* y,
    uint K,uint N,uint rows,uint col,uint lane) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    if(col>=N)return;
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(K)*N/2);
    device const bfloat* biases=scales+ulong(K)*N/Q4_GROUP;
    device const uint2* codes=reinterpret_cast<device const uint2*>(w);
    ulong base[Columns];
    #pragma unroll
    for(uint c=0;c<Columns;++c)base[c]=ulong(min(col+c,N-1))*K;
    float sums[Rows][Columns]={};
    for(uint k=lane*16;k<K;k+=512) {
        uint2 wv[Columns];float sc[Columns],bi[Columns];
        #pragma unroll
        for(uint c=0;c<Columns;++c) {
            wv[c]=codes[(base[c]+k)/16];
            sc[c]=float(scales[(base[c]+k)/Q4_GROUP]);bi[c]=float(biases[(base[c]+k)/Q4_GROUP]);
        }
        #pragma unroll
        for(uint r=0;r<Rows;++r) {
            float4 xv[4];
            #pragma unroll
            for(uint j=0;j<4;++j)
                xv[j]=r<rows ? *reinterpret_cast<device const float4*>(x+ulong(r)*K+k+4*j) : float4(0);
            float a[16];float bias_sum;
            q4a_mvx_prepare<1>(xv,a,bias_sum);
            #pragma unroll
            for(uint c=0;c<Columns;++c) {
                float term=fma(q4a_mvx_dot(wv[c],a),sc[c],bias_sum*bi[c]);
                sums[r][c]+=term;
            }
        }
    }
    #pragma unroll
    for(uint r=0;r<Rows;++r)
        #pragma unroll
        for(uint c=0;c<Columns;++c) {
            float sum=simd_sum(sums[r][c]);
            if(lane==0 && r<rows && col+c<N)y[ulong(r)*N+col+c]=mlx_bf(sum);
        }
}
#define Q4A_MVX_ROWS(R,C) \
kernel void q4a_mvx_r##R##c##C(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint sgs [[simdgroups_per_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    const uint first=g.y*R; \
    if(first>=p[2])return; \
    const ulong row=ulong(p[6])+first; \
    q4a_mvx_rows<R,C>(w,x+row*p[0],y+row*p[1],p[0],p[1],min(p[2]-first,uint(R)),(g.x*sgs+sg)*C,lane); \
}
Q4A_MVX_ROWS(2,1)
Q4A_MVX_ROWS(2,2)
Q4A_MVX_ROWS(4,1)
Q4A_MVX_ROWS(4,2)
Q4A_MVX_ROWS(4,4)
#undef Q4A_MVX_ROWS

// Decode input preparation, the per-(row, 16-value block) half of
// q4a_mvx_prepare<1>: the F32 bias subtotal and the nibble-compensated
// activations, computed once per decode step instead of once per output
// column. Same expressions, same values. p = K, rows; a = [rows][K],
// sums = [rows][K/16]. One thread per block.
kernel void q4a_mvx_prep(device const float* x [[buffer(0)]],device float* a [[buffer(1)]],
    device float* sums [[buffer(2)]],constant uint* p [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    if(i>=p[0]/16*p[1])return;
    float4 xv[4];
    #pragma unroll
    for(uint j=0;j<4;++j)xv[j]=*reinterpret_cast<device const float4*>(x+ulong(i)*16+4*j);
    float v[16];float bias_sum;
    q4a_mvx_prepare<1>(xv,v,bias_sum);
    #pragma unroll
    for(uint j=0;j<4;++j)
        *reinterpret_cast<device float4*>(a+ulong(i)*16+4*j)=float4(v[4*j],v[4*j+1],v[4*j+2],v[4*j+3]);
    sums[i]=bias_sum;
}

// Independent decode rows sharing each column's decoded codes. Each row keeps
// q4a_mvx_rows' singleton walk (q4a_vector_step<4,Q4_GROUP,16>): the masked
// code conversions are pure functions of the weight bytes, so converting
// them once per column and step and multiplying every row by the same values
// changes no product, sum or rounding. Prepared: activations and bias
// subtotals come from q4a_mvx_prep instead of being rebuilt per column.
// Fma: each sub-dot's later products are added by fma instead of a separate
// multiply and add. The product of a code (at most 4 significant bits after
// its power-of-two mask) and a BF16 activation (8 significant bits) scaled
// by a power of two is exact in F32, so fma's single rounding of p + sub
// equals rounding the already-exact product and then the sum: the same
// value, half the instructions. Exact only for BF16-valued activations,
// which every Qwen4 MLX decode input is (mlx_bf producers); the per-input
// proof lives in qwen4_joined_decode_matches_split_logits.
template<uint Rows,uint Columns,bool Prepared,bool Fma=false>
inline void q4a_mvx_shared(device const uchar* w,device const float* x,device const float* sums,
    device float* y,uint K,uint N,uint rows,uint col,uint lane) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    if(col>=N)return;
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(K)*N/2);
    device const bfloat* biases=scales+ulong(K)*N/Q4_GROUP;
    device const uint2* codes=reinterpret_cast<device const uint2*>(w);
    ulong base[Columns];
    #pragma unroll
    for(uint c=0;c<Columns;++c)base[c]=ulong(min(col+c,N-1))*K;
    float acc[Rows][Columns]={};
    for(uint k=lane*16;k<K;k+=512) {
        float wf[Columns][16];float sc[Columns],bi[Columns];
        #pragma unroll
        for(uint c=0;c<Columns;++c) {
            uint2 cw=codes[(base[c]+k)/16];
            sc[c]=float(scales[(base[c]+k)/Q4_GROUP]);bi[c]=float(biases[(base[c]+k)/Q4_GROUP]);
            #pragma unroll
            for(uint j=0;j<4;++j) {
                uint q=(j<2 ? cw.x : cw.y)>>((j&1)*16);
                wf[c][4*j]=float(q&15);wf[c][4*j+1]=float(q&0x00f0);
                wf[c][4*j+2]=float(q&0x0f00);wf[c][4*j+3]=float(q&0xf000);
            }
        }
        #pragma unroll
        for(uint r=0;r<Rows;++r) {
            if(r>=rows)break;
            float a[16];float bias_sum;
            if(Prepared) {
                #pragma unroll
                for(uint j=0;j<4;++j) {
                    float4 v=*reinterpret_cast<device const float4*>(x+ulong(r)*K+k+4*j);
                    a[4*j]=v.x;a[4*j+1]=v.y;a[4*j+2]=v.z;a[4*j+3]=v.w;
                }
                bias_sum=sums[ulong(r)*(K/16)+k/16];
            } else {
                float4 xv[4];
                #pragma unroll
                for(uint j=0;j<4;++j)xv[j]=*reinterpret_cast<device const float4*>(x+ulong(r)*K+k+4*j);
                q4a_mvx_prepare<1>(xv,a,bias_sum);
            }
            #pragma unroll
            for(uint c=0;c<Columns;++c) {
                float dot=0;
                #pragma unroll
                for(uint j=0;j<4;++j) {
                    float sub=wf[c][4*j]*a[4*j];
                    if(Fma) {
                        // Exact replay of the separate multiply and add:
                        // see the Fma note above q4a_mvx_shared.
                        sub=fma(wf[c][4*j+1],a[4*j+1],sub);
                        sub=fma(wf[c][4*j+2],a[4*j+2],sub);
                        sub=fma(wf[c][4*j+3],a[4*j+3],sub);
                    } else {
                        sub+=wf[c][4*j+1]*a[4*j+1];
                        sub+=wf[c][4*j+2]*a[4*j+2];
                        sub+=wf[c][4*j+3]*a[4*j+3];
                    }
                    dot+=sub;
                }
                acc[r][c]+=fma(dot,sc[c],bias_sum*bi[c]);
            }
        }
    }
    #pragma unroll
    for(uint r=0;r<Rows;++r)
        #pragma unroll
        for(uint c=0;c<Columns;++c) {
            float sum=simd_sum(acc[r][c]);
            if(lane==0 && r<rows && col+c<N)y[ulong(r)*N+col+c]=mlx_bf(sum);
        }
}
// q4a_mvx_r{R}c{C}'s ABI (s: in-kernel preparation) and, for p, inputs from
// q4a_mvx_prep: buffers w, a, sums, y, params.
#define Q4A_MVX_SHARED(R,C) \
kernel void q4a_mvx_s##R##c##C(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint sgs [[simdgroups_per_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    const uint first=g.y*R; \
    if(first>=p[2])return; \
    const ulong row=ulong(p[6])+first; \
    q4a_mvx_shared<R,C,false>(w,x+row*p[0],x,y+row*p[1],p[0],p[1],min(p[2]-first,uint(R)),(g.x*sgs+sg)*C,lane); \
} \
kernel void q4a_mvx_p##R##c##C(device const uchar* w [[buffer(0)]],device const float* a [[buffer(1)]], \
    device const float* sums [[buffer(2)]],device float* y [[buffer(3)]],constant uint* p [[buffer(4)]], \
    uint2 g [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]], \
    uint sgs [[simdgroups_per_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    const uint first=g.y*R; \
    if(first>=p[2])return; \
    const ulong row=ulong(p[6])+first; \
    q4a_mvx_shared<R,C,true>(w,a+row*p[0],sums+row*(p[0]/16),y+row*p[1],p[0],p[1], \
        min(p[2]-first,uint(R)),(g.x*sgs+sg)*C,lane); \
}
Q4A_MVX_SHARED(4,1)
Q4A_MVX_SHARED(4,2)
Q4A_MVX_SHARED(4,4)
Q4A_MVX_SHARED(2,1)
Q4A_MVX_SHARED(2,2)
#undef Q4A_MVX_SHARED
#define Q4A_MVX_SHAREDF(R,C) \
kernel void q4a_mvx_s##R##c##C##f(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint sgs [[simdgroups_per_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    const uint first=g.y*R; \
    if(first>=p[2])return; \
    const ulong row=ulong(p[6])+first; \
    q4a_mvx_shared<R,C,false,true>(w,x+row*p[0],x,y+row*p[1],p[0],p[1],min(p[2]-first,uint(R)),(g.x*sgs+sg)*C,lane); \
} \
kernel void q4a_mvx_p##R##c##C##f(device const uchar* w [[buffer(0)]],device const float* a [[buffer(1)]], \
    device const float* sums [[buffer(2)]],device float* y [[buffer(3)]],constant uint* p [[buffer(4)]], \
    uint2 g [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]], \
    uint sgs [[simdgroups_per_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    const uint first=g.y*R; \
    if(first>=p[2])return; \
    const ulong row=ulong(p[6])+first; \
    q4a_mvx_shared<R,C,true,true>(w,a+row*p[0],sums+row*(p[0]/16),y+row*p[1],p[0],p[1], \
        min(p[2]-first,uint(R)),(g.x*sgs+sg)*C,lane); \
}
Q4A_MVX_SHAREDF(4,1)
Q4A_MVX_SHAREDF(4,2)
Q4A_MVX_SHAREDF(4,4)
Q4A_MVX_SHAREDF(2,2)
#undef Q4A_MVX_SHAREDF

// Masked 4-bit code (q & mask, below 2^16) as F32 without an int-to-float
// convert: OR it into the mantissa of 2^23 and subtract 2^23. The value is
// exactly float(q & mask), so every product and sum downstream is unchanged.
inline float q4a_code(uint masked) {
    return as_type<float>(masked|0x4B000000u)-8388608.0f;
}
// q4a_mvx_shared<R,C,false,true> with q4a_code unpacking (experiment).
template<uint R,uint C>
inline void q4a_mvx_magic(device const uchar* w,device const float* x,device float* y,
    uint K,uint N,uint rows,uint col,uint lane) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    if(col>=N)return;
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(K)*N/2);
    device const bfloat* biases=scales+ulong(K)*N/Q4_GROUP;
    device const uint2* codes=reinterpret_cast<device const uint2*>(w);
    ulong base[C];
    #pragma unroll
    for(uint c=0;c<C;++c)base[c]=ulong(min(col+c,N-1))*K;
    float acc[R][C]={};
    for(uint k=lane*16;k<K;k+=512) {
        float wf[C][16];float sc[C],bi[C];
        #pragma unroll
        for(uint c=0;c<C;++c) {
            uint2 cw=codes[(base[c]+k)/16];
            sc[c]=float(scales[(base[c]+k)/Q4_GROUP]);bi[c]=float(biases[(base[c]+k)/Q4_GROUP]);
            #pragma unroll
            for(uint j=0;j<4;++j) {
                uint q=(j<2 ? cw.x : cw.y)>>((j&1)*16);
                wf[c][4*j]=q4a_code(q&15);wf[c][4*j+1]=q4a_code(q&0x00f0);
                wf[c][4*j+2]=q4a_code(q&0x0f00);wf[c][4*j+3]=q4a_code(q&0xf000);
            }
        }
        #pragma unroll
        for(uint r=0;r<R;++r) {
            if(r>=rows)break;
            float a[16];float bias_sum;
            float4 xv[4];
            #pragma unroll
            for(uint j=0;j<4;++j)xv[j]=*reinterpret_cast<device const float4*>(x+ulong(r)*K+k+4*j);
            q4a_mvx_prepare<1>(xv,a,bias_sum);
            #pragma unroll
            for(uint c=0;c<C;++c) {
                float dot=0;
                #pragma unroll
                for(uint j=0;j<4;++j) {
                    float sub=wf[c][4*j]*a[4*j];
                    sub=fma(wf[c][4*j+1],a[4*j+1],sub);
                    sub=fma(wf[c][4*j+2],a[4*j+2],sub);
                    sub=fma(wf[c][4*j+3],a[4*j+3],sub);
                    dot+=sub;
                }
                acc[r][c]+=fma(dot,sc[c],bias_sum*bi[c]);
            }
        }
    }
    #pragma unroll
    for(uint r=0;r<R;++r)
        #pragma unroll
        for(uint c=0;c<C;++c) {
            float sum=simd_sum(acc[r][c]);
            if(lane==0 && r<rows && col+c<N)y[ulong(r)*N+col+c]=mlx_bf(sum);
        }
}
#define Q4A_MVX_MAGIC(R,C) \
kernel void q4a_mvx_m##R##c##C(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint sgs [[simdgroups_per_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    const uint first=g.y*R; \
    if(first>=p[2])return; \
    const ulong row=ulong(p[6])+first; \
    q4a_mvx_magic<R,C>(w,x+row*p[0],y+row*p[1],p[0],p[1],min(p[2]-first,uint(R)),(g.x*sgs+sg)*C,lane); \
}
Q4A_MVX_MAGIC(4,2)
Q4A_MVX_MAGIC(2,2)
Q4A_MVX_MAGIC(4,1)
#undef Q4A_MVX_MAGIC

// Up to R decode rows x C columns per SIMD with each step's R prepared
// activation chunks held once and the columns walked one at a time (only one
// column's codes live), so the per-row activation loads and preparation are
// paid once per C columns instead of once per column pair. Per row and
// column the arithmetic is q4a_mvx_shared<..,true>'s: the singleton walk.
template<uint R,uint C>
inline void q4a_mvx_wide_rows(device const uchar* w,device const float* x,device float* y,
    uint K,uint N,uint rows,uint col,uint lane) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    if(col>=N)return;
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(K)*N/2);
    device const bfloat* biases=scales+ulong(K)*N/Q4_GROUP;
    device const uint2* codes=reinterpret_cast<device const uint2*>(w);
    float acc[R][C]={};
    for(uint k=lane*16;k<K;k+=512) {
        float a[R][16],bs[R];
        #pragma unroll
        for(uint r=0;r<R;++r) {
            float4 xv[4];
            #pragma unroll
            for(uint j=0;j<4;++j)xv[j]=r<rows ? *reinterpret_cast<device const float4*>(x+ulong(r)*K+k+4*j) : float4(0);
            q4a_mvx_prepare<1>(xv,a[r],bs[r]);
        }
        #pragma unroll
        for(uint c=0;c<C;++c) {
            const ulong at=ulong(min(col+c,N-1))*K+k;
            const uint2 cw=codes[at/16];
            const float sc=float(scales[at/Q4_GROUP]),bi=float(biases[at/Q4_GROUP]);
            float dot[R];
            #pragma unroll
            for(uint r=0;r<R;++r)dot[r]=0;
            #pragma unroll
            for(uint j=0;j<4;++j) {
                const uint q=(j<2 ? cw.x : cw.y)>>((j&1)*16);
                const float w0=float(q&15),w1=float(q&0x00f0),w2=float(q&0x0f00),w3=float(q&0xf000);
                #pragma unroll
                for(uint r=0;r<R;++r) {
                    float sub=w0*a[r][4*j];
                    sub=fma(w1,a[r][4*j+1],sub);
                    sub=fma(w2,a[r][4*j+2],sub);
                    sub=fma(w3,a[r][4*j+3],sub);
                    dot[r]+=sub;
                }
            }
            #pragma unroll
            for(uint r=0;r<R;++r)acc[r][c]+=fma(dot[r],sc,bs[r]*bi);
        }
    }
    #pragma unroll
    for(uint r=0;r<R;++r)
        #pragma unroll
        for(uint c=0;c<C;++c) {
            const float sum=simd_sum(acc[r][c]);
            if(lane==0 && r<rows && col+c<N)y[ulong(r)*N+col+c]=mlx_bf(sum);
        }
}
#define Q4A_MVX_WIDE(R,C) \
kernel void q4a_mvx_w##R##c##C(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint sgs [[simdgroups_per_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    const uint first=g.y*R; \
    if(first>=p[2])return; \
    const ulong row=ulong(p[6])+first; \
    q4a_mvx_wide_rows<R,C>(w,x+row*p[0],y+row*p[1],p[0],p[1],min(p[2]-first,uint(R)),(g.x*sgs+sg)*C,lane); \
}
Q4A_MVX_WIDE(4,4)
Q4A_MVX_WIDE(4,8)
Q4A_MVX_WIDE(2,4)
Q4A_MVX_WIDE(2,8)
#undef Q4A_MVX_WIDE

// q4a_mvx_wide_rows walked by sub-dot slice: per step every column's codes,
// scales and biases load once, then each of the chunk's four 4-value slices
// is loaded and prepared for every row and applied to every column, so only
// one slice of activations (R x 4) is live instead of R x 16. The sub-dots
// still fold into each (row, column) dot in slice order and the bias
// subtotal still sums the raw slices in order: q4a_mvx_prepare's and the
// singleton walk's arithmetic.
template<uint R,uint C,bool Prepared=false,uint Probe=0>
inline void q4a_mvx_slice_rows(device const uchar* w,device const float* x,device const float* sums,
    device float* y,uint K,uint N,uint rows,uint col,uint lane) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    if(col>=N)return;
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(K)*N/2);
    device const bfloat* biases=scales+ulong(K)*N/Q4_GROUP;
    device const uint2* codes=reinterpret_cast<device const uint2*>(w);
    float acc[R][C]={};
    for(uint k=lane*16;k<K;k+=512) {
        uint2 cw[C];float sc[C],bi[C];
        #pragma unroll
        for(uint c=0;c<C;++c) {
            const ulong at=ulong(min(col+c,N-1))*K+k;
            cw[c]=codes[at/16];
            sc[c]=float(scales[at/Q4_GROUP]);bi[c]=float(biases[at/Q4_GROUP]);
        }
        float dot[R][C],bs[R];
        #pragma unroll
        for(uint r=0;r<R;++r) {
            bs[r]=Prepared && r<rows ? sums[ulong(r)*(K/16)+k/16] : 0.0f;
            #pragma unroll
            for(uint c=0;c<C;++c)dot[r][c]=0;
        }
        #pragma unroll
        for(uint j=0;j<4;++j) {
            float a[R][4];
            #pragma unroll
            for(uint r=0;r<R;++r) {
                const float4 v=r<rows ? *reinterpret_cast<device const float4*>(x+ulong(r)*K+k+4*j) : float4(0);
                if(Prepared) {
                    a[r][0]=v.x;a[r][1]=v.y;a[r][2]=v.z;a[r][3]=v.w;
                } else {
                    bs[r]+=q4a_bias4(v.x,v.y,v.z,v.w);
                    a[r][0]=v.x;a[r][1]=v.y*0.0625f;a[r][2]=v.z*0.00390625f;a[r][3]=v.w*0.000244140625f;
                }
            }
            #pragma unroll
            for(uint c=0;c<C;++c) {
                const uint q=(j<2 ? cw[c].x : cw[c].y)>>((j&1)*16);
                float w0=float(q&15),w1=float(q&0x00f0),w2=float(q&0x0f00),w3=float(q&0xf000);
                if(Probe==1) {
                    // Timing probe only (wrong values): one convert per slice.
                    w0=float(q);w1=w0*0.5f;w2=w0*0.25f;w3=w0*0.125f;
                }
                #pragma unroll
                for(uint r=0;r<R;++r) {
                    float sub=w0*a[r][0];
                    sub=fma(w1,a[r][1],sub);
                    sub=fma(w2,a[r][2],sub);
                    sub=fma(w3,a[r][3],sub);
                    dot[r][c]+=sub;
                }
            }
        }
        #pragma unroll
        for(uint r=0;r<R;++r)
            #pragma unroll
            for(uint c=0;c<C;++c)acc[r][c]+=fma(dot[r][c],sc[c],bs[r]*bi[c]);
    }
    #pragma unroll
    for(uint r=0;r<R;++r)
        #pragma unroll
        for(uint c=0;c<C;++c) {
            const float sum=simd_sum(acc[r][c]);
            if(lane==0 && r<rows && col+c<N)y[ulong(r)*N+col+c]=mlx_bf(sum);
        }
}
#define Q4A_MVX_SLICE(R,C) \
kernel void q4a_mvx_v##R##c##C(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint sgs [[simdgroups_per_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    const uint first=g.y*R; \
    if(first>=p[2])return; \
    const ulong row=ulong(p[6])+first; \
    q4a_mvx_slice_rows<R,C>(w,x+row*p[0],x,y+row*p[1],p[0],p[1],min(p[2]-first,uint(R)),(g.x*sgs+sg)*C,lane); \
} \
kernel void q4a_mvx_q##R##c##C(device const uchar* w [[buffer(0)]],device const float* a [[buffer(1)]], \
    device const float* sums [[buffer(2)]],device float* y [[buffer(3)]],constant uint* p [[buffer(4)]], \
    uint2 g [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]], \
    uint sgs [[simdgroups_per_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    const uint first=g.y*R; \
    if(first>=p[2])return; \
    const ulong row=ulong(p[6])+first; \
    q4a_mvx_slice_rows<R,C,true>(w,a+row*p[0],sums+row*(p[0]/16),y+row*p[1],p[0],p[1], \
        min(p[2]-first,uint(R)),(g.x*sgs+sg)*C,lane); \
}
// Timing probe (not exact; never routed): q4a_mvx_q4c4 with the unpack cut.
kernel void q4a_mvx_probe1(device const uchar* w [[buffer(0)]],device const float* a [[buffer(1)]],
    device const float* sums [[buffer(2)]],device float* y [[buffer(3)]],constant uint* p [[buffer(4)]],
    uint2 g [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    const uint first=g.y*4;
    if(first>=p[2])return;
    const ulong row=ulong(p[6])+first;
    q4a_mvx_slice_rows<4,4,true,1>(w,a+row*p[0],sums+row*(p[0]/16),y+row*p[1],p[0],p[1],
        min(p[2]-first,4u),(g.x*sgs+sg)*4,lane);
}
Q4A_MVX_SLICE(4,4)
Q4A_MVX_SLICE(4,2)
Q4A_MVX_SLICE(2,8)
Q4A_MVX_SLICE(2,4)
#undef Q4A_MVX_SLICE
// q4a_mvx_set_s2 on q4a_mvx_slice_rows<2,4> (q4a_mvx_v2c4): four adjacent
// output columns per SIMD, two rows per grid row. Plane widths are multiples
// of 8, so a column quad never straddles two planes.
kernel void q4a_mvx_set_v2(device const uchar* w0 [[buffer(0)]],device const uchar* w1 [[buffer(1)]],
    device const uchar* w2 [[buffer(2)]],device const uchar* w3 [[buffer(3)]],device const float* x [[buffer(4)]],
    device float* y0 [[buffer(5)]],device float* y1 [[buffer(6)]],device float* y2 [[buffer(7)]],
    device float* y3 [[buffer(8)]],constant uint* p [[buffer(9)]],uint2 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint c=(g.x*sgs+sg)*4,N=p[1];device const uchar* w=w0;device float* y=y0;
    if(c>=N) {c-=N;N=p[2];w=w1;y=y1;
        if(c>=N) {c-=N;N=p[3];w=w2;y=y2;
            if(c>=N) {c-=N;N=p[4];w=w3;y=y3;}}}
    const uint K=p[0],first=g.y*2;
    if(first>=p[5])return;
    q4a_mvx_slice_rows<2,4>(w,x+ulong(first)*K,x,y+ulong(first)*N,K,N,min(p[5]-first,2u),c,lane);
}


// q4a_mvx_shared<R,C,false,true> with U steps' weight loads issued before
// their in-order accumulation (q4a_mvx<O,U>'s load schedule): the plain
// loop waits one memory latency per 512-value step. Same per-row, per-
// column arithmetic bit for bit; only when the loads issue changes.
template<uint R,uint C,uint U>
inline void q4a_mvx_shared_u(device const uchar* w,device const float* x,device float* y,
    uint K,uint N,uint rows,uint col,uint lane) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    if(col>=N)return;
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(K)*N/2);
    device const bfloat* biases=scales+ulong(K)*N/Q4_GROUP;
    device const uint2* codes=reinterpret_cast<device const uint2*>(w);
    ulong base[C];
    #pragma unroll
    for(uint c=0;c<C;++c)base[c]=ulong(min(col+c,N-1))*K;
    float acc[R][C]={};
    for(uint k0=lane*16;k0<K;k0+=512*U) {
        uint2 cw[U][C];float sc[U][C],bi[U][C];
        #pragma unroll
        for(uint u=0;u<U;++u)
            #pragma unroll
            for(uint c=0;c<C;++c) {
                const ulong at=base[c]+min(k0+512*u,K-16+lane%1);
                cw[u][c]=codes[at/16];
                sc[u][c]=float(scales[at/Q4_GROUP]);bi[u][c]=float(biases[at/Q4_GROUP]);
            }
        #pragma unroll
        for(uint u=0;u<U;++u) {
            const uint k=k0+512*u;
            if(k>=K)break;
            float wf[C][16];
            #pragma unroll
            for(uint c=0;c<C;++c)
                #pragma unroll
                for(uint j=0;j<4;++j) {
                    const uint q=(j<2 ? cw[u][c].x : cw[u][c].y)>>((j&1)*16);
                    wf[c][4*j]=float(q&15);wf[c][4*j+1]=float(q&0x00f0);
                    wf[c][4*j+2]=float(q&0x0f00);wf[c][4*j+3]=float(q&0xf000);
                }
            #pragma unroll
            for(uint r=0;r<R;++r) {
                if(r>=rows)break;
                float4 xv[4];float a[16];float bias_sum;
                #pragma unroll
                for(uint j=0;j<4;++j)xv[j]=*reinterpret_cast<device const float4*>(x+ulong(r)*K+k+4*j);
                q4a_mvx_prepare<1>(xv,a,bias_sum);
                #pragma unroll
                for(uint c=0;c<C;++c) {
                    float dot=0;
                    #pragma unroll
                    for(uint j=0;j<4;++j) {
                        float sub=wf[c][4*j]*a[4*j];
                        sub=fma(wf[c][4*j+1],a[4*j+1],sub);
                        sub=fma(wf[c][4*j+2],a[4*j+2],sub);
                        sub=fma(wf[c][4*j+3],a[4*j+3],sub);
                        dot+=sub;
                    }
                    acc[r][c]+=fma(dot,sc[u][c],bias_sum*bi[u][c]);
                }
            }
        }
    }
    #pragma unroll
    for(uint r=0;r<R;++r)
        #pragma unroll
        for(uint c=0;c<C;++c) {
            const float sum=simd_sum(acc[r][c]);
            if(lane==0 && r<rows && col+c<N)y[ulong(r)*N+col+c]=mlx_bf(sum);
        }
}
#define Q4A_MVX_SHARED_U(R,C,U) \
kernel void q4a_mvx_s##R##c##C##u##U(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint sgs [[simdgroups_per_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    const uint first=g.y*R; \
    if(first>=p[2])return; \
    const ulong row=ulong(p[6])+first; \
    q4a_mvx_shared_u<R,C,U>(w,x+row*p[0],y+row*p[1],p[0],p[1],min(p[2]-first,uint(R)),(g.x*sgs+sg)*C,lane); \
}
Q4A_MVX_SHARED_U(4,1,4)
Q4A_MVX_SHARED_U(4,2,4)
Q4A_MVX_SHARED_U(4,2,2)
Q4A_MVX_SHARED_U(2,2,4)
Q4A_MVX_SHARED_U(2,1,4)
Q4A_MVX_SHARED_U(4,1,2)
#undef Q4A_MVX_SHARED_U

// Decode rows staged once per threadgroup: every SIMD otherwise reloads
// each row's F32 activations from device memory for its few columns, and
// that traffic, not the weights, bounds the multi-row schedules above. The
// threadgroup copies KC-wide chunks of up to R rows into threadgroup memory
// as BF16 (lossless: every Qwen4 MLX decode input is BF16-valued, the same
// premise as the Fma note above) with each lane-chunk's F32 bias subtotal
// (q4a_mvx_prepare's order), then each SIMD owns C columns for all rows:
// lane l walks k = 16l, 16l+512, ... in order, the sub-dots fused as in
// q4a_mvx_shared<..,true>, fma(dot, scale, bias_sum*bias) accumulated per
// lane, simd_sum, one BF16 rounding - q4a_mvx<1,U>'s singleton arithmetic
// per row and column. K must be a multiple of 512.
template<uint R,uint C,uint KC>
inline void q4a_mvx_staged(device const uchar* w,device const float* x,device float* y,
    uint K,uint N,uint rows,uint col,uint lane,uint tid,uint threads,
    threadgroup bfloat* xs,threadgroup float* bs) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(K)*N/2);
    device const bfloat* biases=scales+ulong(K)*N/Q4_GROUP;
    device const uint2* codes=reinterpret_cast<device const uint2*>(w);
    ulong base[C];
    #pragma unroll
    for(uint c=0;c<C;++c)base[c]=ulong(min(col+c,N-1))*K;
    float acc[R][C]={};
    for(uint k0=0;k0<K;k0+=KC) {
        const uint kc=min(KC,K-k0);
        for(uint i=tid;i<R*(KC/16);i+=threads) {
            const uint r=i/(KC/16),chunk=i%(KC/16);
            if(r>=rows || chunk*16>=kc)continue;
            device const float4* src=reinterpret_cast<device const float4*>(x+ulong(r)*K+k0+chunk*16);
            float bias=0;
            #pragma unroll
            for(uint j=0;j<4;++j) {
                const float4 v=src[j];
                bias+=q4a_bias4(v.x,v.y,v.z,v.w);
                threadgroup bfloat* to=xs+r*KC+chunk*16+4*j;
                to[0]=bfloat(v.x);to[1]=bfloat(v.y);to[2]=bfloat(v.z);to[3]=bfloat(v.w);
            }
            bs[r*(KC/16)+chunk]=bias;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(col<N) {
            for(uint k=lane*16;k<kc;k+=512) {
                float wf[C][16];float sc[C],bi[C];
                #pragma unroll
                for(uint c=0;c<C;++c) {
                    const ulong at=base[c]+k0+k;
                    const uint2 cw=codes[at/16];
                    sc[c]=float(scales[at/Q4_GROUP]);bi[c]=float(biases[at/Q4_GROUP]);
                    #pragma unroll
                    for(uint j=0;j<4;++j) {
                        const uint q=(j<2 ? cw.x : cw.y)>>((j&1)*16);
                        wf[c][4*j]=float(q&15);wf[c][4*j+1]=float(q&0x00f0);
                        wf[c][4*j+2]=float(q&0x0f00);wf[c][4*j+3]=float(q&0xf000);
                    }
                }
                #pragma unroll
                for(uint r=0;r<R;++r) {
                    if(r>=rows)break;
                    float a[16];
                    threadgroup const bfloat* from=xs+r*KC+k;
                    #pragma unroll
                    for(uint j=0;j<4;++j) {
                        a[4*j]=float(from[4*j]);a[4*j+1]=float(from[4*j+1])*0.0625f;
                        a[4*j+2]=float(from[4*j+2])*0.00390625f;a[4*j+3]=float(from[4*j+3])*0.000244140625f;
                    }
                    const float bias_sum=bs[r*(KC/16)+k/16];
                    #pragma unroll
                    for(uint c=0;c<C;++c) {
                        float dot=0;
                        #pragma unroll
                        for(uint j=0;j<4;++j) {
                            float sub=wf[c][4*j]*a[4*j];
                            sub=fma(wf[c][4*j+1],a[4*j+1],sub);
                            sub=fma(wf[c][4*j+2],a[4*j+2],sub);
                            sub=fma(wf[c][4*j+3],a[4*j+3],sub);
                            dot+=sub;
                        }
                        acc[r][c]+=fma(dot,sc[c],bias_sum*bi[c]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(col>=N)return;
    #pragma unroll
    for(uint r=0;r<R;++r)
        #pragma unroll
        for(uint c=0;c<C;++c) {
            const float sum=simd_sum(acc[r][c]);
            if(lane==0 && r<rows && col+c<N)y[ulong(r)*N+col+c]=mlx_bf(sum);
        }
}
// q4a_mvx_s{R}c{C}'s ABI (grid y = groups of R rows; any threadgroup width).
#define Q4A_MVX_STAGED(R,C) \
kernel void q4a_mvx_t##R##c##C(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint sgs [[simdgroups_per_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]],uint tid [[thread_index_in_threadgroup]], \
    uint2 nt [[threads_per_threadgroup]]) { \
    threadgroup bfloat xs[R*2048];threadgroup float bs[R*128]; \
    const uint first=g.y*R; \
    if(first>=p[2])return; \
    const ulong row=ulong(p[6])+first; \
    q4a_mvx_staged<R,C,2048>(w,x+row*p[0],y+row*p[1],p[0],p[1],min(p[2]-first,uint(R)), \
        (g.x*sgs+sg)*C,lane,tid,nt.x,xs,bs); \
}
Q4A_MVX_STAGED(4,1)
Q4A_MVX_STAGED(4,2)
Q4A_MVX_STAGED(4,4)
Q4A_MVX_STAGED(2,2)
#undef Q4A_MVX_STAGED

// Up to four projections of one decode input in one launch (DeltaNet QKV+Z,
// QSA's query/key/value/index planes; p = K, N0..N3, rows). SIMD column c
// walks plane i at c less the earlier planes' widths; unused planes have
// N=0. Each output keeps the arithmetic its own launch had: q4a_mvx<1,4>
// (q4a_mvx_o1u4) for one row, q4a_mvx_rows<R,1> (q4a_mvx_r{2,4}c1) for
// 2..4 rows. Only the launch count changes.
#define Q4A_MVX_SET(R) \
kernel void q4a_mvx_set_r##R(device const uchar* w0 [[buffer(0)]],device const uchar* w1 [[buffer(1)]], \
    device const uchar* w2 [[buffer(2)]],device const uchar* w3 [[buffer(3)]],device const float* x [[buffer(4)]], \
    device float* y0 [[buffer(5)]],device float* y1 [[buffer(6)]],device float* y2 [[buffer(7)]], \
    device float* y3 [[buffer(8)]],constant uint* p [[buffer(9)]],uint2 g [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint sgs [[simdgroups_per_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    uint c=g.x*sgs+sg,N=p[1];device const uchar* w=w0;device float* y=y0; \
    if(c>=N) {c-=N;N=p[2];w=w1;y=y1; \
        if(c>=N) {c-=N;N=p[3];w=w2;y=y2; \
            if(c>=N) {c-=N;N=p[4];w=w3;y=y3;}}} \
    const uint K=p[0],first=g.y*R; \
    if(first>=p[5])return; \
    if(R==1)q4a_mvx<1,4>(w,x+ulong(first)*K,y+ulong(first)*N,K,N,N,c,lane,0); \
    else q4a_mvx_rows<R,1>(w,x+ulong(first)*K,y+ulong(first)*N,K,N,min(p[5]-first,uint(R)),c,lane); \
}
Q4A_MVX_SET(1)
Q4A_MVX_SET(2)
Q4A_MVX_SET(4)
#undef Q4A_MVX_SET
// Decode output projections with the HC residual commit in the epilogue
// (q4b_hc_combine's arithmetic): after lane 0 stores y[c] (N = Q4_WIDTH), it
// adds bf(y[c]*gain[s]) into stream s of the row's residual h. The
// projection's own arithmetic is q4a_mvx_o1u4's.
inline void q4a_hc_commit(device float* h,device const float* gain,ulong row,uint col,float v) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    for(uint s=0;s<4;++s) {
        device float* at=h+row*Q4_WIDE+s*Q4_WIDTH+col;
        *at=mlx_bf(*at+mlx_bf(v*gain[row*4+s]));
    }
}
kernel void q4a_mvx_o1u4_commit(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],device float* h [[buffer(3)]],device const float* gain [[buffer(4)]],
    constant uint* p [[buffer(5)]],uint2 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const ulong row=ulong(p[6])+g.y;
    const uint col=g.x*sgs+sg;
    q4a_mvx<1,4>(w,x+row*p[0],y+row*p[1],p[0],p[1],p[1],col,lane,0);
    if(lane==0 && col<p[1])q4a_hc_commit(h,gain,row,col,y[row*p[1]+col]);
}
// q4a_mvx_set_r{2,4} on q4a_mvx_shared<2,2,false,true> (q4a_mvx_s2c2f): two
// adjacent output columns per SIMD and two rows per grid row. Plane widths
// are multiples of 8, so a column pair never straddles two planes.
kernel void q4a_mvx_set_s2(device const uchar* w0 [[buffer(0)]],device const uchar* w1 [[buffer(1)]],
    device const uchar* w2 [[buffer(2)]],device const uchar* w3 [[buffer(3)]],device const float* x [[buffer(4)]],
    device float* y0 [[buffer(5)]],device float* y1 [[buffer(6)]],device float* y2 [[buffer(7)]],
    device float* y3 [[buffer(8)]],constant uint* p [[buffer(9)]],uint2 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint c=(g.x*sgs+sg)*2,N=p[1];device const uchar* w=w0;device float* y=y0;
    if(c>=N) {c-=N;N=p[2];w=w1;y=y1;
        if(c>=N) {c-=N;N=p[3];w=w2;y=y2;
            if(c>=N) {c-=N;N=p[4];w=w3;y=y3;}}}
    const uint K=p[0],first=g.y*2;
    if(first>=p[5])return;
    q4a_mvx_shared<2,2,false,true>(w,x+ulong(first)*K,x,y+ulong(first)*N,K,N,min(p[5]-first,2u),c,lane);
}

// HC down/injection (q4a_hc_down_cooperative's ABI and arithmetic) with
// Outputs outputs per threadgroup: each thread computes its independent
// affine terms for all Outputs columns from one activation load, then SIMD o
// replays output o's original lane order (lane l adds its terms at
// k = Step*l + 32*Step*i in order, simd_sum, one BF16 rounding). The input
// vector is read once per Outputs columns instead of once per column.
template<uint Step,uint Post,uint Outputs,uint Threads=128>
inline void q4a_hc_coop_multi(device const uchar* w,device const float* x,
    device float* y,uint N,uint col,uint tid,threadgroup float* terms) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    constexpr uint Chunks=Q4_WIDE/Step;
    constexpr uint Iterations=Q4_WIDE/(32*Step);
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(Q4_WIDE)*N/2);
    device const bfloat* biases=scales+ulong(Q4_WIDE)*N/Q4_GROUP;
    for(uint k=tid*Step;k<Q4_WIDE;k+=Threads*Step) {
        float a[Step];float bias=0;
        #pragma unroll
        for(uint j=0;j<Step;j+=4) {
            float4 v=*reinterpret_cast<device const float4*>(x+k+j);
            bias+=q4a_bias4(v.x,v.y,v.z,v.w);
            a[j]=v.x;a[j+1]=v.y*0.0625f;a[j+2]=v.z*0.00390625f;a[j+3]=v.w*0.000244140625f;
        }
        #pragma unroll
        for(uint o=0;o<Outputs;++o) {
            const uint c=min(col+o,N-1);
            const ulong first=ulong(c)*Q4_WIDE+k;
            float dot=0;
            #pragma unroll
            for(uint j=0;j<Step;j+=4) {
                uint codes=reinterpret_cast<device const ushort*>(w)[(first+j)/4];
                float sub=float(codes&15)*a[j];
                sub+=float(codes&0x00f0)*a[j+1];sub+=float(codes&0x0f00)*a[j+2];sub+=float(codes&0xf000)*a[j+3];
                dot+=sub;
            }
            terms[o*Chunks+k/Step]=fma(dot,float(scales[first/Q4_GROUP]),bias*float(biases[first/Q4_GROUP]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint o=tid/32,lane=tid%32;
    if(o<Outputs && col+o<N) {
        float sum=0;
        for(uint i=0;i<Iterations;++i)sum+=terms[o*Chunks+i*32+lane];
        sum=simd_sum(sum);
        if(lane==0) {
            float value=mlx_bf(sum);
            if(Post==1) {value=mlx_bf(value*0.25f);value=mlx_bf(value*mlx_sigmoid_bf(value));}
            else value=mlx_bf(2.0f*mlx_sigmoid_bf(mlx_bf(value*0.25f)));
            y[col+o]=value;
        }
    }
}
// Grid x = Q4_LOW/Outputs down groups + 1 injection group (4 outputs); y = row.
#define Q4A_HC_DOWN_MULTI(O) \
kernel void q4a_hc_down_o##O(device const uchar* down [[buffer(0)]],device const uchar* inject [[buffer(1)]], \
    device const float* x [[buffer(2)]],device float* low [[buffer(3)]],device float* gain [[buffer(4)]], \
    constant uint* p [[buffer(5)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float terms[O>4 ? O*Q4_WIDE/16 : 4*Q4_WIDE/8]; \
    x+=ulong(g.y)*Q4_WIDE; \
    if(g.x<Q4_LOW/O)q4a_hc_coop_multi<16,1,O>(down,x,low+ulong(g.y)*Q4_LOW,Q4_LOW,g.x*O,tid,terms); \
    else q4a_hc_coop_multi<8,2,4>(inject,x,gain+ulong(g.y)*4,4,0,tid,terms); \
}
Q4A_HC_DOWN_MULTI(2)
Q4A_HC_DOWN_MULTI(4)
#undef Q4A_HC_DOWN_MULTI
// q4a_hc_down_o4 on T threads: the terms are pure functions of column and
// chunk and the replay reads them by chunk, so the thread count only moves
// which thread computes a term. Fewer k steps a thread in flight.
#define Q4A_HC_DOWN_O4_T(T) \
kernel void q4a_hc_down_o4_t##T(device const uchar* down [[buffer(0)]],device const uchar* inject [[buffer(1)]], \
    device const float* x [[buffer(2)]],device float* low [[buffer(3)]],device float* gain [[buffer(4)]], \
    constant uint* p [[buffer(5)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float terms[4*Q4_WIDE/8]; \
    x+=ulong(g.y)*Q4_WIDE; \
    if(g.x<Q4_LOW/4)q4a_hc_coop_multi<16,1,4,T>(down,x,low+ulong(g.y)*Q4_LOW,Q4_LOW,g.x*4,tid,terms); \
    else q4a_hc_coop_multi<8,2,4,T>(inject,x,gain+ulong(g.y)*4,4,0,tid,terms); \
}
Q4A_HC_DOWN_O4_T(256)
Q4A_HC_DOWN_O4_T(512)
#undef Q4A_HC_DOWN_O4_T

// q4a_hc_coop_multi on an on-chip BF16 input and 256 threads: the same terms
// (pure functions of column and k) and the same lane replay.
template<uint Step,uint Post,uint Outputs>
inline void q4a_hc_coop_tg(device const uchar* w,threadgroup const bfloat* x,
    device float* y,uint N,uint col,uint tid,threadgroup float* terms) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    constexpr uint Chunks=Q4_WIDE/Step;
    constexpr uint Iterations=Q4_WIDE/(32*Step);
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(Q4_WIDE)*N/2);
    device const bfloat* biases=scales+ulong(Q4_WIDE)*N/Q4_GROUP;
    for(uint k=tid*Step;k<Q4_WIDE;k+=256*Step) {
        float a[Step];float bias=0;
        #pragma unroll
        for(uint j=0;j<Step;j+=4) {
            float4 v=float4(float(x[k+j]),float(x[k+j+1]),float(x[k+j+2]),float(x[k+j+3]));
            bias+=q4a_bias4(v.x,v.y,v.z,v.w);
            a[j]=v.x;a[j+1]=v.y*0.0625f;a[j+2]=v.z*0.00390625f;a[j+3]=v.w*0.000244140625f;
        }
        #pragma unroll
        for(uint o=0;o<Outputs;++o) {
            const uint c=min(col+o,N-1);
            const ulong first=ulong(c)*Q4_WIDE+k;
            float dot=0;
            #pragma unroll
            for(uint j=0;j<Step;j+=4) {
                uint codes=reinterpret_cast<device const ushort*>(w)[(first+j)/4];
                float sub=float(codes&15)*a[j];
                sub+=float(codes&0x00f0)*a[j+1];sub+=float(codes&0x0f00)*a[j+2];sub+=float(codes&0xf000)*a[j+3];
                dot+=sub;
            }
            terms[o*Chunks+k/Step]=fma(dot,float(scales[first/Q4_GROUP]),bias*float(biases[first/Q4_GROUP]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint o=tid/32,lane=tid%32;
    if(o<Outputs && col+o<N) {
        float sum=0;
        for(uint i=0;i<Iterations;++i)sum+=terms[o*Chunks+i*32+lane];
        sum=simd_sum(sum);
        if(lane==0) {
            float value=mlx_bf(sum);
            if(Post==1) {value=mlx_bf(value*0.25f);value=mlx_bf(value*mlx_sigmoid_bf(value));}
            else value=mlx_bf(2.0f*mlx_sigmoid_bf(mlx_bf(value*0.25f)));
            y[col+o]=value;
        }
    }
    // Callers reuse the terms: the next pass must not overwrite them early.
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
// Decode HC norm and down/injection in one launch, for a residual the
// producer already committed (q4b_fold_commit, q4b_hc_combine). Every
// threadgroup normalizes the row's four streams exactly as q4b_norm /
// q4b_hc_combine_norm do (thread t owns d = t + 256j, sequential squares,
// simd_sum, the eight SIMD partials through one simd_sum, precise rsqrt,
// F32 multiplies, one BF16 rounding) into on-chip BF16 (lossless: the
// values are BF16), then runs q4a_hc_coop_multi's terms and lane replay
// for eight down columns (the last threadgroup: the four injection
// columns). Threadgroup x writes the 256 normalized values at x*256 - the
// norm plane the up/mix launch reads. p = eps. Grid: Q4_LOW/8+1, rows.
template<uint Columns>
inline void q4a_hc_norm_down_body(device const uchar* down,device const uchar* inject,
    device const float* h,device const float* w,device float* norm,
    device float* low,device float* gain,constant uint* p,uint2 g,uint tid,
    threadgroup bfloat* xs,threadgroup float* terms,threadgroup float (*partial)[8]) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    constexpr uint Per=Q4_WIDTH/256;
    const ulong base=ulong(g.y)*Q4_WIDE;    float v[4][Per],nw[4][Per],sq[4];
    #pragma unroll
    for(uint s=0;s<4;++s) {
        sq[s]=0;
        #pragma unroll
        for(uint j=0;j<Per;++j) {
            const uint d=s*Q4_WIDTH+tid+j*256;
            const float x=h[base+d];
            v[s][j]=x;sq[s]+=x*x;nw[s][j]=w[d];
        }
    }
    #pragma unroll
    for(uint s=0;s<4;++s) {
        const float t=simd_sum(sq[s]);
        if(tid%32==0)partial[s][tid/32]=t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mine=0;
    #pragma unroll
    for(uint s=0;s<4;++s) {
        // Every SIMD sees SIMD 0's lane values of q4b_norm's second reduction.
        const float t=simd_sum(tid%32<8 ? partial[s][tid%32] : 0.0f);
        const float inv=precise::rsqrt(precise::divide(t,float(Q4_WIDTH))+as_type<float>(p[0]));
        #pragma unroll
        for(uint j=0;j<Per;++j) {
            const float y=mlx_bf((v[s][j]*inv)*nw[s][j]);
            xs[s*Q4_WIDTH+tid+j*256]=bfloat(y);
            if(s*Per+j==g.x)mine=y;
        }
    }
    if(g.x<4*Per)norm[base+(g.x/Per)*Q4_WIDTH+tid+(g.x%Per)*256]=mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(g.x<Q4_LOW/Columns) {
        if(Columns>=4) {
            #pragma unroll
            for(uint c=0;c<Columns;c+=4)
                q4a_hc_coop_tg<16,1,4>(down,xs,low+ulong(g.y)*Q4_LOW,Q4_LOW,g.x*Columns+c,tid,terms);
        } else {
            q4a_hc_coop_tg<16,1,2>(down,xs,low+ulong(g.y)*Q4_LOW,Q4_LOW,g.x*Columns,tid,terms);
        }
    } else {
        q4a_hc_coop_tg<8,2,2>(inject,xs,gain+ulong(g.y)*4,4,0,tid,terms);
        q4a_hc_coop_tg<8,2,2>(inject,xs,gain+ulong(g.y)*4,4,2,tid,terms);
    }
}
// Columns down columns per threadgroup (8: grid Q4_LOW/8+1; 4 and 2 spread
// one decode row over more threadgroups, each re-normalizing the row).
#define Q4A_HC_NORM_DOWN(Name,Columns) \
kernel void Name(device const uchar* down [[buffer(0)]],device const uchar* inject [[buffer(1)]], \
    device const float* h [[buffer(2)]],device const float* w [[buffer(3)]],device float* norm [[buffer(4)]], \
    device float* low [[buffer(5)]],device float* gain [[buffer(6)]],constant uint* p [[buffer(7)]], \
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup bfloat xs[Q4_WIDE]; \
    threadgroup float terms[Q4_WIDE/4]; \
    threadgroup float partial[4][8]; \
    q4a_hc_norm_down_body<Columns>(down,inject,h,w,norm,low,gain,p,g,tid,xs,terms,partial); \
}
Q4A_HC_NORM_DOWN(q4a_hc_norm_down,8)
Q4A_HC_NORM_DOWN(q4a_hc_norm_down4,4)
Q4A_HC_NORM_DOWN(q4a_hc_norm_down2,2)
#undef Q4A_HC_NORM_DOWN

// q4a_hc_norm_down split over k by stream: threadgroup x = 4*group + stream
// normalizes only its own stream (the norm is per stream), stores its strip
// of the norm plane, and writes the group's down (or injection) terms over
// that stream's quarter of k to device scratch - the same terms, pure
// functions of column and k, that q4a_hc_coop_tg keeps on chip. The group's
// last threadgroup to arrive (a device atomic, then an acquire fence)
// replays q4a_hc_coop_tg's lane sums over all four quarters and resets the
// counter, so the outputs are bit-identical on four times the threadgroups.
// Split-k with a last-arriver combine follows the stream-K / split-K
// reduction idea (Osama et al., "Stream-K", 2023); the lane replay is ours.
// scratch: rows * groups * Q4_WIDE/2 floats; count: rows * groups, zeroed.
// Grid: 4*(Q4_LOW/8+1), rows.
kernel void q4a_hc_norm_down_ks(device const uchar* down [[buffer(0)]],device const uchar* inject [[buffer(1)]],
    device const float* h [[buffer(2)]],device const float* w [[buffer(3)]],device float* norm [[buffer(4)]],
    device float* low [[buffer(5)]],device float* gain [[buffer(6)]],
    device float* scratch [[buffer(7)]],device atomic_uint* count [[buffer(8)]],constant uint* p [[buffer(9)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    constexpr uint Per=Q4_WIDTH/256;
    constexpr uint Groups=Q4_LOW/8+1;
    threadgroup bfloat xs[Q4_WIDTH];
    threadgroup float partial[8];
    threadgroup uint arrived;
    const uint s=g.x%4,grp=g.x/4;
    const ulong base=ulong(g.y)*Q4_WIDE+s*Q4_WIDTH;
    float v[Per],nw[Per],sq=0;
    #pragma unroll
    for(uint j=0;j<Per;++j) {
        const uint d=tid+j*256;
        const float x=h[base+d];
        v[j]=x;sq+=x*x;nw[j]=w[s*Q4_WIDTH+d];
    }
    {
        const float t=simd_sum(sq);
        if(tid%32==0)partial[tid/32]=t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mine=0;
    {
        const float t=simd_sum(tid%32<8 ? partial[tid%32] : 0.0f);
        const float inv=precise::rsqrt(precise::divide(t,float(Q4_WIDTH))+as_type<float>(p[0]));
        #pragma unroll
        for(uint j=0;j<Per;++j) {
            const float y=mlx_bf((v[j]*inv)*nw[j]);
            xs[tid+j*256]=bfloat(y);
            if(j==grp)mine=y;
        }
    }
    if(grp<Per)norm[base+tid+grp*256]=mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* terms=scratch+(ulong(g.y)*Groups+grp)*(Q4_WIDE/2);
    if(grp<Q4_LOW/8) {
        // 8 columns, chunks of 16: column half (4 columns) x chunk per item.
        constexpr uint Chunks=Q4_WIDE/16,Local=Q4_WIDTH/16;
        device const bfloat* scales=reinterpret_cast<device const bfloat*>(down+ulong(Q4_WIDE)*Q4_LOW/2);
        device const bfloat* biases=scales+ulong(Q4_WIDE)*Q4_LOW/Q4_GROUP;
        for(uint item=tid;item<2*Local;item+=256) {
            const uint part=item/Local,c=item%Local,kl=c*16,k=s*Q4_WIDTH+kl;
            float a[16];float bias=0;
            #pragma unroll
            for(uint j=0;j<16;j+=4) {
                float4 x=float4(float(xs[kl+j]),float(xs[kl+j+1]),float(xs[kl+j+2]),float(xs[kl+j+3]));
                bias+=q4a_bias4(x.x,x.y,x.z,x.w);
                a[j]=x.x;a[j+1]=x.y*0.0625f;a[j+2]=x.z*0.00390625f;a[j+3]=x.w*0.000244140625f;
            }
            #pragma unroll
            for(uint o=0;o<4;++o) {
                const uint col=grp*8+part*4+o;
                const ulong first=ulong(col)*Q4_WIDE+k;
                float dot=0;
                #pragma unroll
                for(uint j=0;j<16;j+=4) {
                    uint codes=reinterpret_cast<device const ushort*>(down)[(first+j)/4];
                    float sub=float(codes&15)*a[j];
                    sub+=float(codes&0x00f0)*a[j+1];sub+=float(codes&0x0f00)*a[j+2];sub+=float(codes&0xf000)*a[j+3];
                    dot+=sub;
                }
                terms[(part*4+o)*Chunks+k/16]=fma(dot,float(scales[first/Q4_GROUP]),bias*float(biases[first/Q4_GROUP]));
            }
        }
    } else {
        // the four injection columns, chunks of 8
        constexpr uint Chunks=Q4_WIDE/8,Local=Q4_WIDTH/8;
        device const bfloat* scales=reinterpret_cast<device const bfloat*>(inject+ulong(Q4_WIDE)*4/2);
        device const bfloat* biases=scales+ulong(Q4_WIDE)*4/Q4_GROUP;
        for(uint c=tid;c<Local;c+=256) {
            const uint kl=c*8,k=s*Q4_WIDTH+kl;
            float a[8];float bias=0;
            #pragma unroll
            for(uint j=0;j<8;j+=4) {
                float4 x=float4(float(xs[kl+j]),float(xs[kl+j+1]),float(xs[kl+j+2]),float(xs[kl+j+3]));
                bias+=q4a_bias4(x.x,x.y,x.z,x.w);
                a[j]=x.x;a[j+1]=x.y*0.0625f;a[j+2]=x.z*0.00390625f;a[j+3]=x.w*0.000244140625f;
            }
            #pragma unroll
            for(uint o=0;o<4;++o) {
                const ulong first=ulong(o)*Q4_WIDE+k;
                float dot=0;
                #pragma unroll
                for(uint j=0;j<8;j+=4) {
                    uint codes=reinterpret_cast<device const ushort*>(inject)[(first+j)/4];
                    float sub=float(codes&15)*a[j];
                    sub+=float(codes&0x00f0)*a[j+1];sub+=float(codes&0x0f00)*a[j+2];sub+=float(codes&0xf000)*a[j+3];
                    dot+=sub;
                }
                terms[o*Chunks+k/8]=fma(dot,float(scales[first/Q4_GROUP]),bias*float(biases[first/Q4_GROUP]));
            }
        }
    }
    // Publish the terms, then count arrivals; only the fourth goes on.
    atomic_thread_fence(mem_flags::mem_device,memory_order_seq_cst,thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    device atomic_uint* counter=count+ulong(g.y)*Groups+grp;
    if(tid==0)arrived=atomic_fetch_add_explicit(counter,1u,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(arrived!=3)return;
    atomic_thread_fence(mem_flags::mem_device,memory_order_seq_cst,thread_scope_device);
    const uint o=tid/32,lane=tid%32;
    if(grp<Q4_LOW/8) {
        constexpr uint Chunks=Q4_WIDE/16,Iterations=Q4_WIDE/(32*16);
        float sum=0;
        for(uint i=0;i<Iterations;++i)sum+=terms[o*Chunks+i*32+lane];
        sum=simd_sum(sum);
        if(lane==0) {
            float value=mlx_bf(sum);
            value=mlx_bf(value*0.25f);value=mlx_bf(value*mlx_sigmoid_bf(value));
            low[ulong(g.y)*Q4_LOW+grp*8+o]=value;
        }
    } else if(o<4) {
        constexpr uint Chunks=Q4_WIDE/8,Iterations=Q4_WIDE/(32*8);
        float sum=0;
        for(uint i=0;i<Iterations;++i)sum+=terms[o*Chunks+i*32+lane];
        sum=simd_sum(sum);
        if(lane==0)gain[ulong(g.y)*4+o]=mlx_bf(2.0f*mlx_sigmoid_bf(mlx_bf(mlx_bf(sum)*0.25f)));
    }
    if(tid==0)atomic_store_explicit(counter,0u,memory_order_relaxed);
}

// Decode: the routed down projections and the shared expert's down
// projection in one launch (grid y = route entries, then shared rows). Both
// run q4a_mvx<2,1>, the singleton q4a_vector_step<4,Q4_GROUP,16> contract,
// on their own weights. p = K, N, entries, input per entry, experts, rows.
kernel void q4a_expertx_shared_o2u1(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uint* ids [[buffer(2)]],device float* y [[buffer(3)]],device const uchar* sw [[buffer(4)]],
    device const float* sx [[buffer(5)]],device float* sy [[buffer(6)]],constant uint* p [[buffer(7)]],
    uint2 g [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    const uint col=(g.x*sgs+sg)*2;
    if(g.y<p[2]) {
        const uint entry=g.y,expert=ids[entry];
        if(expert>=p[4])return;
        q4a_mvx<2,1>(w,x+ulong(p[3] ? entry : entry/Q4_ACTIVE)*p[0],y+ulong(entry)*p[1],
            p[0],p[1]*p[4],p[1],col,lane,expert);
    } else {
        const uint row=g.y-p[2];
        if(row>=p[5])return;
        q4a_mvx<2,1>(sw,sx+ulong(row)*p[0],sy+ulong(row)*p[1],p[0],p[1],p[1],col,lane,0);
    }
}

#ifdef PADDOCK_KERNEL_DIAGNOSTICS
// Diagnostic: matmul2d throughput ceiling. Operands live in threadgroup
// memory; p[0] repetitions of a BM x BN x BK multiply-accumulate.
template<uint BM,uint BN,uint BK>
inline void q4x_peak_body(device float* y,constant uint* p,uint g,uint tid,threadgroup bfloat* a,threadgroup bfloat* b) {
    for(uint i=tid;i<BM*BK;i+=128)a[i]=bfloat(float(i%7)*0.01f);
    for(uint i=tid;i<BN*BK;i+=128)b[i]=bfloat(float(i%5)*0.01f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto at=tensor(a,extents<int,BK,BM>(),array<int,2>{1,BK});
    auto bt=tensor(b,extents<int,BK,BN>(),array<int,2>{1,BK});
    constexpr auto desc=matmul2d_descriptor(BM,BN,BK,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<4>> op;
    auto acc=op.template get_destination_cooperative_tensor<decltype(at),decltype(bt),float>();
    for(uint i=0;i<acc.get_capacity();++i)acc[i]=0;
    for(uint r=0;r<p[0];++r)op.run(at,bt,acc);
    float s=0;for(uint i=0;i<acc.get_capacity();++i)s+=acc[i];
    if(s==12345.0f)y[g]=s;
}
#define Q4X_PEAK(Name,BM,BN,BK) \
kernel void Name(device float* y [[buffer(0)]],constant uint* p [[buffer(1)]], \
    uint g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup bfloat a[BM*BK],b[BN*BK];q4x_peak_body<BM,BN,BK>(y,p,g,tid,a,b); }
Q4X_PEAK(q4x_peak_64_32_128,64,32,128)
Q4X_PEAK(q4x_peak_32_64_64,32,64,64)
Q4X_PEAK(q4x_peak_64_64_64,64,64,64)
Q4X_PEAK(q4x_peak_128_64_32,128,64,32)
Q4X_PEAK(q4x_peak_64_64_128,64,64,128)
Q4X_PEAK(q4x_peak_32_64_128,32,64,128)
Q4X_PEAK(q4x_peak_32_32_128,32,32,128)
Q4X_PEAK(q4x_peak_64_32_64,64,32,64)
Q4X_PEAK(q4x_peak_128_32_64,128,32,64)
#undef Q4X_PEAK
// Diagnostic: is a matmul2d element independent of how its K=256
// contraction is split into calls, and of the execution scope?
// a: 16x256 f32 (rows), b: 32x256 bf16 (columns), y: 6 x 16x32 f32.
template<uint Split,typename Scope>
inline void q4x_ksplit_body(threadgroup float* a,threadgroup bfloat* b,device float* y) {
    auto at=tensor(a,extents<int,256,16>(),array<int,2>{1,256});
    auto bt=tensor(b,extents<int,256,32>(),array<int,2>{1,256});
    constexpr auto desc=matmul2d_descriptor(16,32,256/Split,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,Scope> op;
    using AS=decltype(at.template slice<256/Split,16>(0,0));
    using BS=decltype(bt.template slice<256/Split,32>(0,0));
    auto acc=op.template get_destination_cooperative_tensor<AS,BS,float>();
    for(uint i=0;i<acc.get_capacity();++i)acc[i]=0;
    for(uint s=0;s<Split;++s) {
        auto as=at.template slice<256/Split,16>(s*(256/Split),0);
        auto bs=bt.template slice<256/Split,32>(s*(256/Split),0);
        op.run(as,bs,acc);
    }
    for(auto it=acc.begin();it!=acc.end();++it)if(it.is_valid_element()) {
        auto ij=it.get_multidimensional_index();y[ij[1]*32+ij[0]]=*it;
    }
}
kernel void q4x_ksplit(device const float* x [[buffer(0)]],device const bfloat* w [[buffer(1)]],
    device float* y [[buffer(2)]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float a[16*256];threadgroup bfloat b[32*256];
    for(uint i=tid;i<16*256;i+=128)a[i]=x[i];
    for(uint i=tid;i<32*256;i+=128)b[i]=w[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q4x_ksplit_body<1,execution_simdgroups<4>>(a,b,y);
    q4x_ksplit_body<2,execution_simdgroups<4>>(a,b,y+512);
    q4x_ksplit_body<4,execution_simdgroups<4>>(a,b,y+1024);
    q4x_ksplit_body<8,execution_simdgroups<4>>(a,b,y+1536);
    if(sg==0)q4x_ksplit_body<1,execution_simdgroup>(a,b,y+2048);
    if(sg==1)q4x_ksplit_body<8,execution_simdgroup>(a,b,y+2560);
}
// Diagnostic: does a matmul2d element depend on the order of its K terms?
// x: 16x256 f32, w: 32x256 bf16; p[0] selects the permutation applied to
// both operands' K index (within 8, within 32, across the whole 256).
kernel void q4x_kperm(device const float* x [[buffer(0)]],device const bfloat* w [[buffer(1)]],
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float a[16*256];threadgroup bfloat b[32*256];
    for(uint i=tid;i<16*256;i+=32) {
        uint k=i%256,src=k;
        if(p[0]==1)src=(k&~7u)|(7-(k&7));
        if(p[0]==2)src=(k&~31u)|(31-(k&31));
        if(p[0]==3)src=(k&~31u)|(((k&31)*5)&31);
        if(p[0]==4)src=255-k;
        if(p[0]==5)src=(k&~31u)|((k&1)<<4)|((k&31)>>1);
        a[i]=x[i/256*256+src];
    }
    for(uint i=tid;i<32*256;i+=32) {
        uint k=i%256,src=k;
        if(p[0]==1)src=(k&~7u)|(7-(k&7));
        if(p[0]==2)src=(k&~31u)|(31-(k&31));
        if(p[0]==3)src=(k&~31u)|(((k&31)*5)&31);
        if(p[0]==4)src=255-k;
        if(p[0]==5)src=(k&~31u)|((k&1)<<4)|((k&31)>>1);
        b[i]=w[i/256*256+src];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto at=tensor(a,extents<int,256,16>(),array<int,2>{1,256});
    auto bt=tensor(b,extents<int,256,32>(),array<int,2>{1,256});
    constexpr auto desc=matmul2d_descriptor(16,32,256,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroup> op;
    auto acc=op.template get_destination_cooperative_tensor<decltype(at),decltype(bt),float>();
    for(uint i=0;i<acc.get_capacity();++i)acc[i]=0;
    op.run(at,bt,acc);
    for(auto it=acc.begin();it!=acc.end();++it)if(it.is_valid_element()) {
        auto ij=it.get_multidimensional_index();y[ij[1]*32+ij[0]]=*it;
    }
}
// Diagnostic: occupancy versus threadgroup memory. Each thread walks a
// dependent load chain; the threadgroup array only has to exist.
template<uint Bytes>
inline void q4x_occupancy_body(device const uint* chain,device uint* sink,uint tid,uint g,threadgroup uint* tg) {
    tg[tid]=tid;threadgroup_barrier(mem_flags::mem_threadgroup);
    uint at=(g*131+tid*17)%(1<<16);
    for(uint i=0;i<64;++i)at=chain[at];
    if(at==0xffffffff)sink[0]=tg[(tid*7)%(Bytes/4)];
}
#define Q4X_OCC(Bytes) kernel void q4x_occupancy_##Bytes(device const uint* chain [[buffer(0)]],device uint* sink [[buffer(1)]], \
    uint tid [[thread_index_in_threadgroup]],uint g [[threadgroup_position_in_grid]]) { \
    threadgroup uint tg[Bytes/4];q4x_occupancy_body<Bytes>(chain,sink,tid,g,tg); }
Q4X_OCC(1024) Q4X_OCC(4096) Q4X_OCC(8192) Q4X_OCC(12288) Q4X_OCC(16384) Q4X_OCC(20480) Q4X_OCC(24576) Q4X_OCC(32768)
#undef Q4X_OCC
// Diagnostic: cooperative tensor element layouts (execution_simdgroup).
// Per lane and element: mask, coordinate 0, coordinate 1 (int32 triples).
template<int M,int N,int K,bool TR,typename LE=float,typename RE=bfloat,bool TL=false>
inline void q4x_layout_body(device int* y,uint lane) {
    constexpr auto desc=matmul2d_descriptor(M,N,K,TL,TR,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroup> op;
    auto l=op.template get_left_input_cooperative_tensor<LE,RE,float>();
    auto r=op.template get_right_input_cooperative_tensor<LE,RE,float>();
    using LT=metal::remove_addrspace_t<decltype(l)>;
    using RT=metal::remove_addrspace_t<decltype(r)>;
    auto d=op.template get_destination_cooperative_tensor<LT,RT,float>();
    y[0]=l.get_capacity();y[1]=r.get_capacity();y[2]=d.get_capacity();
    device int* o=y+4+lane*3*(l.get_capacity()+r.get_capacity()+d.get_capacity());
    for(auto it=l.begin();it!=l.end();++it){auto ij=it.get_multidimensional_index();o[0]=it.is_valid_element();o[1]=ij[0];o[2]=ij[1];o+=3;}
    for(auto it=r.begin();it!=r.end();++it){auto ij=it.get_multidimensional_index();o[0]=it.is_valid_element();o[1]=ij[0];o[2]=ij[1];o+=3;}
    for(auto it=d.begin();it!=d.end();++it){auto ij=it.get_multidimensional_index();o[0]=it.is_valid_element();o[1]=ij[0];o[2]=ij[1];o+=3;}
}
kernel void q4x_layout(device int* y [[buffer(0)]],constant uint* p [[buffer(1)]],uint lane [[thread_index_in_threadgroup]]) {
    switch(p[0]) {
        case 0: q4x_layout_body<8,16,32,true>(y,lane);break;
        case 1: q4x_layout_body<16,16,32,true>(y,lane);break;
        case 2: q4x_layout_body<8,32,32,false>(y,lane);break;
        case 3: q4x_layout_body<16,32,32,false>(y,lane);break;
        case 4: q4x_layout_body<16,32,32,true>(y,lane);break;
        case 5: q4x_layout_body<8,32,32,true>(y,lane);break;
        case 6: q4x_layout_body<16,8,32,true,bfloat,float>(y,lane);break;
        case 7: q4x_layout_body<16,16,32,true,bfloat,float>(y,lane);break;
        case 8: q4x_layout_body<32,8,32,true,bfloat,float>(y,lane);break;
        case 9: q4x_layout_body<32,8,32,false,bfloat,float,true>(y,lane);break;
        case 11: q4x_layout_body<8,64,32,false>(y,lane);break;
        case 12: q4x_layout_body<64,8,32,true,bfloat,float>(y,lane);break;
        case 13: q4x_layout_body<32,8,64,true,bfloat,float>(y,lane);break;
        case 14: q4x_layout_body<32,16,32,true,bfloat,float>(y,lane);break;
        case 15: q4x_layout_body<32,32,32,true,bfloat,bfloat>(y,lane);break;
        case 16: q4x_layout_body<32,8,32,true,bfloat,bfloat>(y,lane);break;
        case 17: q4x_layout_body<64,32,32,true,bfloat,bfloat>(y,lane);break;
        default: q4x_layout_body<32,8,32,false,bfloat,float,false>(y,lane);break;
    }
}
// Diagnostic: read p[0] bytes (16-byte words) so they land in the caches.
kernel void q4x_touch(device const uint4* w [[buffer(0)]],device uint* sink [[buffer(1)]],
    constant uint* p [[buffer(2)]],uint i [[thread_position_in_grid]],uint n [[threads_per_grid]]) {
    uint4 acc=0;
    for(uint j=i;j<p[0]/16;j+=n)acc^=w[j];
    if(all(acc==uint4(p[1])))sink[0]=1;
}
#endif
