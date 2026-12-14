// Original Flash Next BF16 operation contracts. F32 scheduler buffers hold
// BF16 values; this does not silently change the existing GGUF F32 graph.
// Operation diagnostics only. These kernels are not elected by a model;
// they isolate observable reference rounding before a graph change is made.
kernel void q4b_trace_pointwise(device const float* norm [[buffer(0)]],device const float* gate [[buffer(1)]],
    device float* sg [[buffer(2)]],device float* prod [[buffer(3)]],device float* sum [[buffer(4)]],
    constant uint* p [[buffer(5)]],uint i [[thread_position_in_grid]]) {
    if(i>=p[0]*Q4_WIDTH)return;uint base=i/Q4_WIDTH*Q4_WIDE+i%Q4_WIDTH;float v[4];
    for(uint j=0;j<4;++j) {
        float g=gate[base+j*Q4_WIDTH];float tail=1/(1+exp(abs(g)));float s=g<0?tail:1-tail;
        if(p[1]==0)s=mlx_sigmoid_bf(g);else if(p[1]==1)s=mlx_bf(s);
        sg[base+j*Q4_WIDTH]=s;v[j]=norm[base+j*Q4_WIDTH]*s;
        if(p[2]==0)v[j]=mlx_bf(v[j]);prod[base+j*Q4_WIDTH]=v[j];
    }
    float total=0;
    if(p[3]==0) {for(uint j=0;j<4;++j)total+=v[j];}
    else if(p[3]==1) {for(uint j=0;j<4;++j)total=mlx_bf(total+v[j]);}
    else total=mlx_bf(mlx_bf(v[0]+v[1])+mlx_bf(v[2]+v[3]));
    sum[i]=mlx_bf(total);
}
kernel void q4b_trace_qk(device const float* x [[buffer(0)]],device float* y [[buffer(1)]],
    constant uint* p [[buffer(2)]],uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    ulong base=ulong(g.y)*Q4_WIDE+g.x*128;float4 v=*reinterpret_cast<device const float4*>(x+base+lane*4);
    float4 sq=mlx_bf(v*v);float sum=0;
    for(uint j=0;j<4;++j)sum=p[1] ? mlx_bf(sum+sq[j]) : sum+sq[j];
    sum=mlx_bf(simd_sum(sum));float inv=mlx_bf(precise::rsqrt(mlx_bf(sum+mlx_bf(1e-6f))));
    v=mlx_bf(v*inv);if(g.x<16)v=mlx_bf(v*(p[2] ? 0.08838834764831844f : mlx_bf(0.08838834764831844f)));
    *reinterpret_cast<device float4*>(y+base+lane*4)=v;
    if(g.x<16)for(uint j=0;j<3;++j)*reinterpret_cast<device float4*>(y+ulong(g.y)*Q4_WIDE+4096+g.x*384+j*128+lane*4)=
        *reinterpret_cast<device const float4*>(x+ulong(g.y)*Q4_WIDE+4096+g.x*384+j*128+lane*4);
}
kernel void q4b_index_split(device const float* x [[buffer(0)]],device float* q [[buffer(1)]],device float* k [[buffer(2)]],
    constant uint* p [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    if(i>=p[0]*640)return;uint row=i/640,d=i%640;
    if(d<512)q[ulong(row)*512+d]=x[i];else k[ulong(row)*128+d-512]=x[i];
}
// Qwen4's rope is interleaved M-RoPE over the 32 rotary pairs, sections
// [11, 11, 10]: pair j turns by h when j%3 == 1, by w when j%3 == 2 and
// j < 30, else by t (HF apply_interleaved_mrope; pd_imrope on CUDA). A text
// row's three positions are equal, so this is the scalar rope bit for bit.
inline float q4b_rope(float v,float partner,uint d,uint3 position) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    if(d>=64)return v;
    uint j=d%32,at=j%3==1?position.y:(j%3==2 && j<30?position.z:position.x);
    float frequency=precise::exp2(-float(j)/32.0f*precise::log2(1e7f));
    float angle=float(at)*frequency,cs=fast::cos(angle),sn=fast::sin(angle);
    return mlx_bf(d<32 ? fma(v,cs,-partner*sn) : fma(partner,sn,v*cs));
}
// A row's rope position. The rope buffer opens with one Q4B_ROPE_SLOT-word
// header per slot: [delta, tail, then the (t, h, w) of rows tail-3..tail-1].
// Rows from `tail` (the end of the prompt's last picture) on turn by their KV
// position plus delta - negative, since a picture takes fewer positions than
// rows; 0 and 0 for text, which is then the scalar position. A pooled index
// block that starts inside those last three rows reads them from the header,
// so decode (and the decode pipe, which stages nothing) stays exact right
// after a picture. A pass holding rows before `tail` has the host stage two
// uint4 per row after the headers (`staged`): the row's own (t, h, w), and
// that of its pooled block's first row - the indexer turns a block by its
// first row's position.
#define Q4B_ROPE_SLOT 16
#define Q4B_ROPE_SLOTS 64
inline uint3 q4b_position(device const uint* rope,uint4 m,uint row,uint staged,bool block) {
    if(staged) {
        device const uint* r=rope+Q4B_ROPE_SLOTS*Q4B_ROPE_SLOT+(row*2+uint(block))*4;
        return uint3(r[0],r[1],r[2]);
    }
    device const uint* h=rope+m.x*Q4B_ROPE_SLOT;
    const uint q=block?m.y-3:m.y,tail=h[1];
    if(q>=tail)return uint3(uint(int(q)+as_type<int>(h[0])));
    device const uint* r=h+2+(q+3-tail)*3;
    return uint3(r[0],r[1],r[2]);
}
// One head of q4b_norm_rope, one SIMD group; store(d, value) takes each
// output (q4b_qsa_decode_prologue also sends K straight to the cache).
// Every input load is issued before the reduction: a lone SIMD group is
// latency-bound, and the weight loads used to wait behind the simd_sum.
template<uint Width,typename Store>
inline void q4b_norm_rope_head(device const float* x,device const float* w,ulong src,
    float eps,uint3 position,uint lane,threadgroup float* normed,Store store) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    constexpr uint N=Width/32;float xv[N],wv[N];
    for(uint i=0;i<N;++i){xv[i]=x[src+lane+32*i];wv[i]=w[lane+32*i];}
    float sq=0;for(uint i=0;i<N;++i)sq+=xv[i]*xv[i];
    float inv=precise::rsqrt(simd_sum(sq)/float(Width)+eps);
    for(uint i=0;i<N;++i)normed[lane+32*i]=mlx_bf((xv[i]*inv)*wv[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint d=lane;d<Width;d+=32)store(d,q4b_rope(normed[d],normed[d<32?d+32:d-32],d,position));
}
// p = width, heads, stride, heads * stride, eps bits, staged (q4b_position).
kernel void q4b_norm_rope(device const float* x [[buffer(0)]],device const float* w [[buffer(1)]],
    device const uint4* meta [[buffer(2)]],device float* y [[buffer(3)]],device const uint* rope [[buffer(4)]],
    constant uint* p [[buffer(5)]],uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float normed[256];ulong src=ulong(g.y)*p[3]+g.x*p[2],dst=(ulong(g.y)*p[1]+g.x)*p[0];
    auto store=[&](uint d,float v){y[dst+d]=v;};
    const uint3 position=q4b_position(rope,meta[g.y],g.y,p[5],false);
    if(p[0]==256)q4b_norm_rope_head<256>(x,w,src,as_type<float>(p[4]),position,lane,normed,store);
    else q4b_norm_rope_head<128>(x,w,src,as_type<float>(p[4]),position,lane,normed,store);
}
kernel void q4b_store(device const float* k [[buffer(0)]],device const float* v [[buffer(1)]],
    device const uint4* meta [[buffer(2)]],device const uint* pages [[buffer(3)]],device bfloat* kc [[buffer(4)]],
    device bfloat* vc [[buffer(5)]],constant uint* p [[buffer(6)]],uint i [[thread_position_in_grid]]) {
    if(i>=p[2]*512)return;uint row=i/512,d=i%512;uint4 m=meta[row];
    uint physical=pages[m.x*p[0]+m.y/16]*16+m.y%16;
    kc[ulong(physical)*512+d]=bfloat(k[i]);vc[ulong(physical)*512+d]=bfloat(v[i]);
}
// One row of q4b_pool, one SIMD group. Row r's raw indexer key is at
// raw[r * Stride]: index_split's copy (128) or the fused projection (640).
template<uint Stride>
inline void q4b_pool_row(device const float* raw,device const float* ring,device const float* norm,
    device const uint4* meta,device float* pooled,device const uint* rope,uint staged,constant uint* p,uint row,
    uint lane,threadgroup float* values) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    uint4 m=meta[row];if(m.y%4!=3)return;float sq=0;
    for(uint d=lane;d<128;d+=32) {
        float sum=0;for(uint j=0;j<4;++j) {
            int r=int(row)-3+int(j);uint pos=m.y-3+j;
            sum+=r>=int(m.z) ? raw[ulong(r)*Stride+d] : ring[(m.x*4+pos%4)*128+d];
        }
        float v=mlx_bf(sum*.25f);values[d]=v;sq+=v*v;
    }
    float inv=precise::rsqrt(simd_sum(sq)/128.0f+1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint d=lane;d<128;d+=32)values[d]=mlx_bf((values[d]*inv)*norm[d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong dst=(ulong(m.x)*p[1]+m.y/4)*128;
    const uint3 position=q4b_position(rope,m,row,staged,true);
    for(uint d=lane;d<128;d+=32)pooled[dst+d]=q4b_rope(values[d],values[d<32?d+32:d-32],d,position);
}
// p = Workspace::p's five, then staged (q4b_position).
kernel void q4b_pool(device const float* raw [[buffer(0)]],device const float* ring [[buffer(1)]],
    device const float* norm [[buffer(2)]],device const uint4* meta [[buffer(3)]],device float* pooled [[buffer(4)]],
    device const uint* rope [[buffer(5)]],constant uint* p [[buffer(6)]],uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float values[128];
    q4b_pool_row<128>(raw,ring,norm,meta,pooled,rope,p[5],p,row,lane,values);
}
// Decode passes (every sequence one row): q4b_index_split, the three
// q4b_norm_rope launches, q4b_store, q4b_pool and q4s_ring_commit as roles
// of one launch, each its unchanged per-row program. In a serial encoder
// those seven ran one after another, though only two orders matter:
// both are kept inside a role. Store follows K's norm/rope in the K role,
// which hands its outputs straight to the cache (store's bfloat(k) of the
// same F32); the index-query role and the pool read the fused projection
// in place of index_split's copies. With one row per sequence, ring_commit
// writes position y's ring entry and the pool reads y-3..y-1: disjoint.
// Grid: heads + 2 + 4 + 2 groups of 32 by rows. p = q4b_store/q4b_pool's
// five, then query heads, the norm epsilon's bits and staged (q4b_position).
kernel void q4b_qsa_decode_prologue(device const float* qg [[buffer(0)]],device const float* q_norm [[buffer(1)]],
    device float* query [[buffer(2)]],device const float* k [[buffer(3)]],device const float* k_norm [[buffer(4)]],
    device const float* fused [[buffer(5)]],device const float* index_norm [[buffer(6)]],device float* index_query [[buffer(7)]],
    device const float* v [[buffer(8)]],device const uint4* meta [[buffer(9)]],device const uint* pages [[buffer(10)]],
    device bfloat* kc [[buffer(11)]],device bfloat* vc [[buffer(12)]],device float* ring [[buffer(13)]],
    device const float* pool_norm [[buffer(14)]],device float* pooled [[buffer(15)]],device const uint* rope [[buffer(16)]],
    constant uint* p [[buffer(17)]],uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[256];
    const uint row=g.y,heads=p[5];const float eps=as_type<float>(p[6]);const uint4 m=meta[row];
    const uint3 position=q4b_position(rope,m,row,p[7],false);
    if(g.x<heads) {
        const ulong dst=(ulong(row)*heads+g.x)*256;
        q4b_norm_rope_head<256>(qg,q_norm,ulong(row)*heads*512+g.x*512,eps,position,lane,scratch,
            [&](uint d,float x){query[dst+d]=x;});
    } else if(g.x<heads+2) {
        const uint h=g.x-heads;
        const ulong at=ulong(pages[m.x*p[0]+m.y/16]*16+m.y%16)*512+h*256;
        q4b_norm_rope_head<256>(k,k_norm,ulong(row)*512+h*256,eps,position,lane,scratch,
            [&](uint d,float x){kc[at+d]=bfloat(x);});
    } else if(g.x<heads+6) {
        const uint h=g.x-heads-2;const ulong dst=(ulong(row)*4+h)*128;
        q4b_norm_rope_head<128>(fused,index_norm,ulong(row)*640+h*128,eps,position,lane,scratch,
            [&](uint d,float x){index_query[dst+d]=x;});
    } else if(g.x==heads+6) {
        const ulong at=ulong(pages[m.x*p[0]+m.y/16]*16+m.y%16)*512;
        for(uint d=lane;d<512;d+=32)vc[at+d]=bfloat(v[ulong(row)*512+d]);
    } else {
        for(uint d=lane;d<128;d+=32)ring[(m.x*4+m.y%4)*128+d]=fused[ulong(row)*640+512+d];
        q4b_pool_row<640>(fused+512,ring,pool_norm,meta,pooled,rope,p[7],p,row,lane,scratch);
    }
}
// Cache-only terminal execution has no attention/FFN output through which to
// observe invalid values. Validate precisely the rows written, not stale or
// unallocated pages. Keep errors sticky until the host poisons the model.
kernel void q4b_cache_finite(device const bfloat* kc [[buffer(0)]],device const bfloat* vc [[buffer(1)]],
    device const float* raw [[buffer(2)]],device const float* pooled [[buffer(3)]],
    device const uint4* meta [[buffer(4)]],device const uint* pages [[buffer(5)]],
    device atomic_uint* bad [[buffer(6)]],constant uint* p [[buffer(7)]],uint i [[thread_position_in_grid]]) {
    if(i>=p[2]*512)return;uint row=i/512,d=i%512;uint4 m=meta[row];
    ulong at=(ulong(pages[m.x*p[0]+m.y/16])*16+m.y%16)*512+d;
    bool ok=isfinite(float(kc[at])) && isfinite(float(vc[at]));
    if(d<128) {
        ok=ok && isfinite(raw[ulong(row)*128+d]);
        if(m.y%4==3)ok=ok && isfinite(pooled[(ulong(m.x)*p[1]+m.y/4)*128+d]);
    }
    if(!ok)atomic_fetch_or_explicit(bad,8u,memory_order_relaxed);
}
kernel void q4b_join_gate(device const float* parts [[buffer(0)]],device const float* qg [[buffer(1)]],
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint rh [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    ulong base=ulong(rh)*p[4]*258;float hi=-INFINITY,den=0;
    for(uint s=0;s<p[4];++s)hi=max(hi,parts[base+s*258+256]);
    float acc[8];for(uint j=0;j<8;++j)acc[j]=0;
    for(uint s=0;s<p[4];++s) {
        ulong src=base+s*258;float d=parts[src+257];if(d==0)continue;
        float factor=exp(parts[src+256]-hi);den+=d*factor;
        for(uint j=0;j<8;++j)acc[j]+=parts[src+lane+j*32]*factor;
    }
    for(uint j=0;j<8;++j){uint d=lane+j*32;y[ulong(rh)*256+d]=mlx_bf(mlx_bf(acc[j]/den)*mlx_sigmoid_bf(qg[ulong(rh)*512+256+d]));}
}
// One row's routing on one SIMD (q4b_route; q4b_router_route_* run it in
// their last threadgroup).
inline void q4b_route_row(device const float* logits,device uint* ids,
    device float* weights,device float* shared,device uint* invalid,uint row,uint lane) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    // The shared gate's load is issued with the logits': the stores below
    // may alias it for all the compiler knows, so it would wait behind them.
    const float gate=shared[row];
    float values[(Q4_EXPERTS/32)];float hi=-INFINITY;bool bad=false;
    #pragma unroll
    for(uint j=0;j<(Q4_EXPERTS/32);++j){float v=logits[row*Q4_EXPERTS+j*32+lane];bad|=!isfinite(v);v=isfinite(v)?v:0;values[j]=v;hi=max(hi,v);}
    hi=simd_max(hi);float sum=0;
    #pragma unroll
    for(uint j=0;j<(Q4_EXPERTS/32);++j){values[j]=exp(values[j]-hi);sum+=values[j];}
    sum=simd_sum(sum);
    #pragma unroll
    for(uint j=0;j<(Q4_EXPERTS/32);++j)values[j]=mlx_bf(values[j]/sum);
    // Top-k without runtime register indexing (values[id/32] put the array
    // in thread memory): each lane keeps its own best and slot; the lane
    // whose best equals the SIMD maximum offers its id, the highest id wins
    // ties, and the winner retires that slot. Same comparisons, same picks.
    float selected[Q4_ACTIVE];uint selected_ids[Q4_ACTIVE];
    #pragma unroll
    for(uint e=0;e<Q4_ACTIVE;++e) {
        float mine=-INFINITY;uint slot=0;
        #pragma unroll
        for(uint j=0;j<(Q4_EXPERTS/32);++j)if(values[j]>=mine){mine=values[j];slot=j;}
        const float best=simd_max(mine);
        const uint id=simd_max(best==mine ? slot*32+lane : 0u);
        selected[e]=best;selected_ids[e]=id;
        #pragma unroll
        for(uint j=0;j<(Q4_EXPERTS/32);++j)if(id==j*32+lane)values[j]=-INFINITY;
    }
    float norm=0;
    #pragma unroll
    for(uint j=0;j<Q4_ACTIVE;++j)norm=mlx_bf(norm+selected[(Q4_ACTIVE-1)-j]);
    // MLX's stable ascending partition takes the final ten entries: ties
    // at the cutoff retain higher ids, and the contraction order is ascending.
    #pragma unroll
    for(uint e=0;e<Q4_ACTIVE;++e)if(lane==(Q4_ACTIVE-1)-e){ids[row*Q4_ACTIVE+lane]=selected_ids[e];weights[row*Q4_ACTIVE+lane]=mlx_bf(selected[e]/norm);}
    bad=simd_any(bad);
    if(lane==0){float v=gate;shared[row]=mlx_sigmoid_bf(v);invalid[row]=bad || !isfinite(v) || !isfinite(norm) || norm<=0;}
}
kernel void q4b_route(device const float* logits [[buffer(0)]],device uint* ids [[buffer(1)]],
    device float* weights [[buffer(2)]],device float* shared [[buffer(3)]],device uint* invalid [[buffer(4)]],
    constant uint* p [[buffer(5)]],uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    q4b_route_row(logits,ids,weights,shared,invalid,row,lane);
}
// Routed outputs as F32, or as BF16 from an all-matrix prompt pass's down
// projection (q4a_expert_mm_{prefetch,direct}_bf; it rounded them already,
// so both read the same values): half the plane's traffic, same sums.
template<typename R>
inline void q4b_fold_impl(device const R* routed,device const float* weights,
    device const float* shared,device const float* scale,device float* y,constant uint* p,uint i) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    if(i>=p[0]*Q4_WIDTH)return;uint row=i/Q4_WIDTH,d=i%Q4_WIDTH;float sum=0;
    for(uint lane=0;lane<8;++lane) {
        float sub=0;for(uint e=lane;e<Q4_ACTIVE;e+=8)sub=mlx_bf(sub+mlx_bf(float(routed[(ulong(row)*Q4_ACTIVE+e)*Q4_WIDTH+d])*weights[row*Q4_ACTIVE+e]));
        sum=mlx_bf(sum+sub);
    }
    y[i]=mlx_bf(mlx_bf(sum)+mlx_bf(shared[i]*scale[row]));
}
// One output of q4b_fold_impl<float> (same expression, same order).
inline float q4b_fold_value(device const float* routed,device const float* weights,
    device const float* shared,device const float* scale,uint row,uint d) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    float sum=0;
    for(uint lane=0;lane<8;++lane) {
        float sub=0;for(uint e=lane;e<Q4_ACTIVE;e+=8)sub=mlx_bf(sub+mlx_bf(float(routed[(ulong(row)*Q4_ACTIVE+e)*Q4_WIDTH+d])*weights[row*Q4_ACTIVE+e]));
        sum=mlx_bf(sum+sub);
    }
    return mlx_bf(mlx_bf(sum)+mlx_bf(shared[ulong(row)*Q4_WIDTH+d]*scale[row]));
}
kernel void q4b_fold(device const float* routed [[buffer(0)]],device const float* weights [[buffer(1)]],
    device const float* shared [[buffer(2)]],device const float* scale [[buffer(3)]],device float* y [[buffer(4)]],
    constant uint* p [[buffer(5)]],uint i [[thread_position_in_grid]]) {
    q4b_fold_impl(routed,weights,shared,scale,y,p,i);
}
kernel void q4b_fold_bf(device const bfloat* routed [[buffer(0)]],device const float* weights [[buffer(1)]],
    device const float* shared [[buffer(2)]],device const float* scale [[buffer(3)]],device float* y [[buffer(4)]],
    constant uint* p [[buffer(5)]],uint i [[thread_position_in_grid]]) {
    q4b_fold_impl(routed,weights,shared,scale,y,p,i);
}
// q4b_fold with the HC residual commit (q4b_hc_combine: stream s of the
// row's residual gains bf(y*gain[s])) and q4x_layer_status's checks in the
// same launch: the next HC site reads the committed residual
// (q4a_hc_norm_down). p = rows, QSA layer.
kernel void q4b_fold_commit(device const float* routed [[buffer(0)]],device const float* weights [[buffer(1)]],
    device const float* shared [[buffer(2)]],device const float* scale [[buffer(3)]],device float* y [[buffer(4)]],
    device float* h [[buffer(5)]],device const float* gain [[buffer(6)]],device const uint* invalid [[buffer(7)]],
    device const uint* counts [[buffer(8)]],device atomic_uint* bad [[buffer(9)]],constant uint* p [[buffer(10)]],
    uint i [[thread_position_in_grid]]) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    if(i<p[0]) {
        if(invalid[i]>0)atomic_fetch_or_explicit(bad,4u,memory_order_relaxed);
        if(p[1] && counts[i]>512)atomic_fetch_or_explicit(bad,2u,memory_order_relaxed);
    }
    if(i>=p[0]*Q4_WIDTH)return;uint row=i/Q4_WIDTH,d=i%Q4_WIDTH;float sum=0;
    for(uint lane=0;lane<8;++lane) {
        float sub=0;for(uint e=lane;e<Q4_ACTIVE;e+=8)sub=mlx_bf(sub+mlx_bf(routed[(ulong(row)*Q4_ACTIVE+e)*Q4_WIDTH+d]*weights[row*Q4_ACTIVE+e]));
        sum=mlx_bf(sum+sub);
    }
    const float v=mlx_bf(mlx_bf(sum)+mlx_bf(shared[i]*scale[row]));
    y[i]=v;
    bool finite=true;
    for(uint s=0;s<4;++s) {
        device float* at=h+ulong(row)*Q4_WIDE+s*Q4_WIDTH+d;
        const float next=mlx_bf(*at+mlx_bf(v*gain[row*4+s]));
        *at=next;finite=finite && isfinite(next);
    }
    if(!finite)atomic_fetch_or_explicit(bad,1u,memory_order_relaxed);
}
template<typename T>
inline void q4b_dn_qk_norm_impl(device T* qkv,constant uint* p,uint2 g,uint lane) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    ulong base=ulong(g.y)*p[2]+g.x*128;float4 v=float4(*reinterpret_cast<device vec<T,4>*>(qkv+base+lane*4));
    float4 sq=mlx_bf(v*v);float sum=0;
    for(uint j=0;j<4;++j)sum=mlx_bf(sum+sq[j]);
    sum=mlx_bf(simd_sum(sum));
    float inv=mlx_bf(precise::rsqrt(mlx_bf(sum+mlx_bf(1e-6f))));
    v=mlx_bf(v*inv);if(g.x<p[0])v=mlx_bf(v*mlx_bf(0.08838834764831844f));
    *reinterpret_cast<device vec<T,4>*>(qkv+base+lane*4)=vec<T,4>(v);
}
kernel void q4b_dn_qk_norm(device float* qkv [[buffer(0)]],constant uint* p [[buffer(1)]],
    uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    q4b_dn_qk_norm_impl(qkv,p,g,lane);
}
// BF16 storage of the same BF16-exact values (mlx_dn_recurrent_packed_bf).
kernel void q4b_dn_qk_norm_bf(device bfloat* qkv [[buffer(0)]],constant uint* p [[buffer(1)]],
    uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    q4b_dn_qk_norm_impl(qkv,p,g,lane);
}
kernel void q4b_dn_gated_norm(device float* x [[buffer(0)]],device const float* z [[buffer(1)]],device const float* w [[buffer(2)]],
    constant uint* p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    ulong base=(ulong(g.y)*p[1]+g.x)*128+lane*4;
    float4 v=*reinterpret_cast<device float4*>(x+base);
    float sum=v.x*v.x;sum+=v.y*v.y;sum+=v.z*v.z;sum+=v.w*v.w;
    float inv=precise::rsqrt(simd_sum(sum)/128.0f+as_type<float>(p[6]));
    float4 norm=mlx_bf(mlx_bf(v*inv)*(*reinterpret_cast<device const float4*>(w+lane*4)));
    float4 gate=*reinterpret_cast<device const float4*>(z+base);
    *reinterpret_cast<device float4*>(x+base)=mlx_bf(norm*mlx_sigmoid_f32(gate));
}
// One independent token and value head per group. Convolution history remains
// read-only until dn_conv_commit: sibling value heads share Q/K history, so an
// in-place update here would race their reads. All BF16 boundaries and the
// recurrent four-cell FMA / 32-lane reductions match the separate kernels.
inline float q4b_dn_decode_conv(device const float* x,device const float* w,
    device const float* history,constant uint* p,uint row,uint slot,uint pos,uint d) {
    float sum=0;
    for(uint j=0;j<4;++j) {
        float v=j==3?x[ulong(row)*p[2]+d]:
            (pos>0?history[((ulong(p[5])*p[4]+slot)*3+j)*p[2]+d]:0.0f);
        sum+=v*w[d*4+j];
    }
    sum=mlx_bf(sum);return mlx_bf(sum*mlx_sigmoid_bf(sum));
}
inline float2 q4b_dn_decode_gates(float alpha,float beta,float a,float dt) {
    float v=mlx_bf(alpha+dt);
    float e=mlx_bf(exp(-abs(v))),u=1.0f+e;
    float logarithm=u==1.0f ? e : e*(log(u)/(u-1.0f));
    float softplus=mlx_bf(max(v,0.0f)+mlx_bf(logarithm));
    return float2(a*softplus,mlx_sigmoid_bf(beta));
}
kernel void q4b_dn_decode(device const float* x [[buffer(0)]],device const float* cw [[buffer(1)]],
    device const float* history [[buffer(2)]],device const uint* meta [[buffer(3)]],
    device const float* z [[buffer(4)]],device float* alpha [[buffer(5)]],
    device float* beta [[buffer(6)]],device const float* a [[buffer(7)]],
    device const float* dt [[buffer(8)]],device const float* norm [[buffer(9)]],
    device float* state [[buffer(10)]],device const uint* spans [[buffer(11)]],
    device const uint* checkpoints [[buffer(12)]],device float* out [[buffer(13)]],
    device float* convolved [[buffer(14)]],device float* gates [[buffer(15)]],
    device const float* input [[buffer(16)]],device const uchar* alpha_w [[buffer(17)]],
    device const uchar* beta_w [[buffer(18)]],constant uint* p [[buffer(19)]],uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    uint row=spans[g.y*4],slot=spans[g.y*4+2],pos=meta[row*2+1],h=g.x;
    uint ratio=p[1]/p[0],kh=h/ratio;
    threadgroup float qkv[384],values[128],head_gates[4];
    if(tid<96) {
        uint part=tid/32,d=lane*4;
        uint channel=part==2?p[0]*256+h*128+d:part*p[0]*128+kh*128+d;
        float4 v;
        for(uint j=0;j<4;++j)v[j]=q4b_dn_decode_conv(x,cw,history,p,row,slot,pos,channel+j);
        if(part<2) {
            float4 sq=mlx_bf(v*v);float sum=0;
            for(uint j=0;j<4;++j)sum=mlx_bf(sum+sq[j]);
            sum=mlx_bf(simd_sum(sum));
            float inv=mlx_bf(precise::rsqrt(mlx_bf(sum+mlx_bf(1e-6f))));
            v=mlx_bf(v*inv);if(part==0)v=mlx_bf(v*mlx_bf(0.08838834764831844f));
        }
        *reinterpret_cast<threadgroup float4*>(qkv+part*128+d)=v;
        // Retain observable scratch for stage diagnostics without duplicate writes.
        if(part==2 || h%ratio==0)
            *reinterpret_cast<device float4*>(convolved+ulong(row)*p[2]+channel)=v;
    }
    if(p[7]!=0 && tid>=96 && tid<128) {
        // These 32-output projections formerly launched just two groups
        // each. The head's otherwise idle SIMD preserves their 16-value
        // lane walk and BF16 output, then immediately consumes both gates.
        q4a_vector_step<4,64,16,1,3>(alpha_w,input+ulong(row)*Q4_WIDTH,
            alpha+row*p[1],Q4_WIDTH,p[1],p[1],h,lane,0,head_gates+2);
        q4a_vector_step<4,64,16,1,3>(beta_w,input+ulong(row)*Q4_WIDTH,
            beta+row*p[1],Q4_WIDTH,p[1],p[1],h,lane,0,head_gates+3);
        if(lane==0) {
            float2 gate=q4b_dn_decode_gates(head_gates[2],head_gates[3],a[h],dt[h]);
            gates[(row*p[1]+h)*2]=gate.x;gates[(row*p[1]+h)*2+1]=gate.y;
            head_gates[0]=precise::exp(gate.x);head_gates[1]=gate.y;
        }
    }
    if(p[7]==0 && tid==0) {
        mlx_dn_gates_impl<false>(alpha,beta,a,dt,gates,p,row*p[1]+h);
        head_gates[0]=precise::exp(gates[(row*p[1]+h)*2]);
        head_gates[1]=gates[(row*p[1]+h)*2+1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint d=lane*4;
    float4 key=*reinterpret_cast<threadgroup float4*>(qkv+128+d);
    float4 query=*reinterpret_cast<threadgroup float4*>(qkv+d);
    // Sixteen SIMDs cover 128 value rows. Reuse Q/K while retaining the
    // original four-cell state layout and exact per-row arithmetic.
    for(uint v=tid/32;v<128;v+=16) {
        ulong offset=((ulong(p[5])*p[4]+slot)*p[1]+h)*16384+v*128+d;
        float4 cells=pos==0?float4(0):*reinterpret_cast<device float4*>(state+offset);
        cells*=head_gates[0];
        float dot_key=cells.x*key.x;dot_key=fma(cells.y,key.y,dot_key);
        dot_key=fma(cells.z,key.z,dot_key);dot_key=fma(cells.w,key.w,dot_key);
        float delta=(qkv[256+v]-simd_sum(dot_key))*head_gates[1];
        cells=fma(key,float4(delta),cells);
        float dot_query=cells.x*query.x;dot_query=fma(cells.y,query.y,dot_query);
        dot_query=fma(cells.z,query.z,dot_query);dot_query=fma(cells.w,query.w,dot_query);
        float value=simd_sum(dot_query);
        if(lane==0)values[v]=mlx_bf(value);
        *reinterpret_cast<device float4*>(state+offset)=cells;
        if(checkpoints[row]!=0) {
            ulong target=((ulong(p[5])*p[4]+checkpoints[row]-1)*p[1]+h)*16384+v*128+d;
            *reinterpret_cast<device float4*>(state+target)=cells;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<32) {
        float4 v=*reinterpret_cast<threadgroup float4*>(values+d);
        float sum=v.x*v.x;sum+=v.y*v.y;sum+=v.z*v.z;sum+=v.w*v.w;
        float inv=precise::rsqrt(simd_sum(sum)/128.0f+as_type<float>(p[6]));
        float4 normalized=mlx_bf(mlx_bf(v*inv)*(*reinterpret_cast<device const float4*>(norm+d)));
        ulong base=(ulong(row)*p[1]+h)*128+d;
        float4 gate=*reinterpret_cast<device const float4*>(z+base);
        *reinterpret_cast<device float4*>(out+base)=mlx_bf(normalized*mlx_sigmoid_f32(gate));
    }
}

// X: the input's storage (BF16 for a prompt pass's BF16 residual streams;
// the values are the same either way).
template<typename T,typename X=float>
inline void q4b_norm_body(device const X* x,device const float* w,device T* y,constant uint* p,uint2 g,uint tid,
    threadgroup float* partial) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    uint width=p[0],base=(g.y*p[1]+g.x)*width;
    float sq=0;
    for(uint d=tid;d<width;d+=256){float v=float(x[base+d]);sq+=v*v;}
    sq=simd_sum(sq);if(tid%32==0)partial[tid/32]=sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sq=simd_sum(tid<8 ? partial[tid] : 0.0f);
    if(tid==0)partial[0]=precise::rsqrt(precise::divide(sq,float(width))+as_type<float>(p[2]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Qwen4's custom norm keeps both multiply operands in F32 until its
    // final cast. This is not Qwen3.5's earlier normalized-BF16 boundary.
    for(uint d=tid;d<width;d+=256)y[base+d]=T(mlx_bf((float(x[base+d])*partial[0])*w[g.x*width+d]));
}
kernel void q4b_norm(device const float* x [[buffer(0)]],device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];q4b_norm_body(x,w,y,p,g,tid,partial);
}
// Prefill HC sites store the (BF16-valued) norm as BF16: its consumers, the
// split-K down projection, q4a_mv4_narrow_bf and q4b_hc_mix_bf, read the
// same values from half the bytes, and the down projection skips q4a_input.
kernel void q4b_norm_bf(device const float* x [[buffer(0)]],device const float* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],constant uint* p [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];q4b_norm_body(x,w,y,p,g,tid,partial);
}
// The same two norms over BF16-stored residual streams (Commands::bf16_residual).
kernel void q4b_norm_bh(device const bfloat* x [[buffer(0)]],device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];q4b_norm_body(x,w,y,p,g,tid,partial);
}
kernel void q4b_norm_bf_bh(device const bfloat* x [[buffer(0)]],device const float* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],constant uint* p [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];q4b_norm_body(x,w,y,p,g,tid,partial);
}
kernel void q4b_scale_silu(device float* x [[buffer(0)]],constant uint* p [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    if(i<p[0]) {float v=mlx_bf(x[i]*0.25f);x[i]=mlx_bf(v*mlx_sigmoid_bf(v));}
}
template<typename T>
inline void q4b_hc_mix_body(device const T* norm,device const float* gate,device float* y,constant uint* p,uint i) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    if(i>=p[0]*p[1])return;uint base=i/p[0]*p[0]*4+i%p[0];float sum=0;
    for(uint s=0;s<4;++s)sum=mlx_bf(sum+mlx_bf(float(norm[base+s*p[0]])*mlx_sigmoid_bf(gate[base+s*p[0]])));
    y[i]=mlx_bf(sum*0.25f);
}
kernel void q4b_hc_mix(device const float* norm [[buffer(0)]],device const float* gate [[buffer(1)]],
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    q4b_hc_mix_body(norm,gate,y,p,i);
}
kernel void q4b_hc_mix_bf(device const bfloat* norm [[buffer(0)]],device const float* gate [[buffer(1)]],
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    q4b_hc_mix_body(norm,gate,y,p,i);
}
// Prompt HC sites: the up projection with q4b_hc_mix_body in its epilogue,
// so the [rows, 4 x width] gate plane is never written or read back. Each
// group computes 8 hidden columns of all four streams (32 tile columns) for
// 64 staged rows: q4a_mm4_device128_m64's operands, K loop and per-element
// dot product (only which columns share a tile changes; tensor contractions
// are invariant to that), its BF16 output rounding, then the mix's exact
// expression per (row, column). p = q4a_dense p: K, N = 4 x width, rows,
// 4, 64, 1, first output row. Fused vs separate launches: qwen4_hc_up_mix.
kernel void q4b_hc_up_mix(device const uchar* w [[buffer(0)]],device bfloat* x [[buffer(1)]],
    device const bfloat* norm [[buffer(2)]],device float* mixed [[buffer(3)]],constant uint* p [[buffer(4)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    constexpr uint BK=128,Pad=8,BN=32,BM=64,C=BN/4;
    threadgroup bfloat b[BN*(BK+Pad)];
    threadgroup float out[BM*BN];
    const uint K=p[0],N=p[1],M=p[2],W=N/4,first=g.y*BM;
    auto at=tensor(x,dextents<int,2>(K,(M+BM-1)/BM*BM),array<int,2>{1,int(K)});
    auto bt=tensor(b,extents<int,BK,BN>(),array<int,2>{1,BK+Pad});
    constexpr auto desc=matmul2d_descriptor(BM,BN,BK,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<4>> op;
    auto acc=op.template get_destination_cooperative_tensor<decltype(at),decltype(bt),float>();
    for(uint i=0;i<acc.get_capacity();++i)acc[i]=0;
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(K)*N/2);
    device const bfloat* biases=scales+ulong(K)*N/Q4_GROUP;
    for(uint base=0;base<K;base+=BK) {
        for(uint i=tid*32;i<BN*BK;i+=128*32) {
            // Tile column j: stream j / C, hidden column g.x * C + j % C.
            const uint j=i/BK,col=(j/C)*W+g.x*C+j%C;
            const ulong index=ulong(col)*K+base+i%BK;
            q4a_unpack_group32(*reinterpret_cast<device const uint4*>(w+index/2),
                float(scales[index/Q4_GROUP]),float(biases[index/Q4_GROUP]),b+j*(BK+Pad)+i%BK);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto input=at.slice<BK,BM>(base,first);op.run(input,bt,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(auto it=acc.begin();it!=acc.end();++it)if(it.is_valid_element()) {
        auto ij=it.get_multidimensional_index();
        out[ij[1]*BN+ij[0]]=mlx_bf(*it);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<BM*C;i+=128) {
        const uint r=i/C,c=i%C;
        if(first+r>=M)continue;
        const ulong row=ulong(p[6])+first+r;
        const uint col=g.x*C+c;
        float sum=0;
        for(uint s=0;s<4;++s)sum=mlx_bf(sum+mlx_bf(float(norm[row*N+s*W+col])*mlx_sigmoid_bf(out[r*BN+s*C+c])));
        mixed[row*W+col]=mlx_bf(sum*0.25f);
    }
}
template<typename H>
inline void q4b_hc_combine_impl(device H* h,device const float* delta,device const float* inject,constant uint* p,uint i) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    if(i>=p[0]*p[1]*4)return;
    float gain=inject[i/p[0]];
    h[i]=H(mlx_bf(float(h[i])+mlx_bf(delta[(i/(p[0]*4))*p[0]+i%p[0]]*gain)));
}
kernel void q4b_hc_combine(device float* h [[buffer(0)]],device const float* delta [[buffer(1)]],
    device const float* inject [[buffer(2)]],constant uint* p [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    q4b_hc_combine_impl(h,delta,inject,p,i);
}
kernel void q4b_hc_combine_bh(device bfloat* h [[buffer(0)]],device const float* delta [[buffer(1)]],
    device const float* inject [[buffer(2)]],constant uint* p [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    q4b_hc_combine_impl(h,delta,inject,p,i);
}
kernel void q4b_injection(device float* x [[buffer(0)]],constant uint* p [[buffer(1)]],uint i [[thread_position_in_grid]]) {
    if(i<p[0])x[i]=mlx_bf(2.0f*mlx_sigmoid_bf(mlx_bf(x[i]*0.25f)));
}
// Combine attention's residual and normalize for the FFN in one traversal.
// Keep both BF16 residual boundaries and the original eight-SIMD RMS sum.
// Delta(j,d): the row's FFN/attention output at column d = tid+256j (a
// load, or a fold computed ahead - q4b_fold_combine_norm_status).
template<typename T,typename H,typename Delta>
inline void q4b_hc_combine_norm_with(device H* h,Delta delta,
    device const float* inject,device const float* w,device T* y,constant uint* p,uint2 g,uint tid,
    threadgroup float* partial,thread bool* nonfinite) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    uint base=(g.y*4+g.x)*Q4_WIDTH;float gain=inject[g.y*4+g.x],sq=0;
    float values[(Q4_WIDTH/256)];
    for(uint j=0;j<(Q4_WIDTH/256);++j) {
        uint d=tid+j*256;
        float v=mlx_bf(float(h[base+d])+mlx_bf(delta(j,d)*gain));
        values[j]=v;h[base+d]=H(v);sq+=v*v;
        if(nonfinite && !isfinite(v))*nonfinite=true;
    }
    sq=simd_sum(sq);if(tid%32==0)partial[tid/32]=sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sq=simd_sum(tid<8 ? partial[tid] : 0.0f);
    if(tid==0)partial[0]=precise::rsqrt(precise::divide(sq,float(Q4_WIDTH))+as_type<float>(p[2]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=0;j<(Q4_WIDTH/256);++j) {
        uint d=tid+j*256;y[base+d]=T(mlx_bf((values[j]*partial[0])*w[g.x*Q4_WIDTH+d]));
    }
}
template<typename T,typename H=float>
inline void q4b_hc_combine_norm_body(device H* h,device const float* delta,
    device const float* inject,device const float* w,device T* y,constant uint* p,uint2 g,uint tid,
    threadgroup float* partial,thread bool* nonfinite=nullptr) {
    device const float* row=delta+g.y*Q4_WIDTH;
    q4b_hc_combine_norm_with(h,[&](uint,uint d){return row[d];},inject,w,y,p,g,tid,partial,nonfinite);
}
kernel void q4b_hc_combine_norm(device float* h [[buffer(0)]],device const float* delta [[buffer(1)]],
    device const float* inject [[buffer(2)]],device const float* w [[buffer(3)]],
    device float* y [[buffer(4)]],constant uint* p [[buffer(5)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];q4b_hc_combine_norm_body(h,delta,inject,w,y,p,g,tid,partial);
}
kernel void q4b_hc_combine_norm_bf(device float* h [[buffer(0)]],device const float* delta [[buffer(1)]],
    device const float* inject [[buffer(2)]],device const float* w [[buffer(3)]],
    device bfloat* y [[buffer(4)]],constant uint* p [[buffer(5)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];q4b_hc_combine_norm_body(h,delta,inject,w,y,p,g,tid,partial);
}
// q4b_hc_combine_norm_bf carrying q4x_layer_status's checks for the layer
// it closes: the finiteness of every residual value it writes (exactly the
// plane the separate status kernel re-read), the row's routing flag and, on
// QSA layers, its selection count. p = width, 4, eps, rows, QSA layer.
// T = the norm plane's storage: BF16 for prompt rows, F32 on decode rows
// (q4b_hc_combine_norm_status, closing the layer for q4b_hc_combine_norm).
template<typename H,typename T=bfloat>
inline void q4b_hc_combine_norm_status_impl(device H* h,device const float* delta,
    device const float* inject,device const float* w,device T* y,device const uint* invalid,
    device const uint* counts,device atomic_uint* bad,constant uint* p,uint2 g,uint tid,threadgroup float* partial) {
    bool nonfinite=false;
    q4b_hc_combine_norm_body(h,delta,inject,w,y,p,g,tid,partial,&nonfinite);
    if(simd_any(nonfinite) && simd_is_first())atomic_fetch_or_explicit(bad,1u,memory_order_relaxed);
    if(g.x==0 && tid==0 && g.y<p[3]) {
        if(invalid[g.y]>0)atomic_fetch_or_explicit(bad,4u,memory_order_relaxed);
        if(p[4] && counts[g.y]>512)atomic_fetch_or_explicit(bad,2u,memory_order_relaxed);
    }
}
kernel void q4b_hc_combine_norm_status(device float* h [[buffer(0)]],device const float* delta [[buffer(1)]],
    device const float* inject [[buffer(2)]],device const float* w [[buffer(3)]],
    device float* y [[buffer(4)]],device const uint* invalid [[buffer(5)]],device const uint* counts [[buffer(6)]],
    device atomic_uint* bad [[buffer(7)]],constant uint* p [[buffer(8)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];
    q4b_hc_combine_norm_status_impl(h,delta,inject,w,y,invalid,counts,bad,p,g,tid,partial);
}
// q4b_hc_combine_norm_body for F32 norm planes on 1024 threads (decode
// rows: four stream threadgroups a row are too few for 256 threads to hide
// the device round trips). Every element-wise step runs on all 1024
// threads through threadgroup memory; the 256 leading threads then replay
// the body's reduction exactly (thread t sums the squares of columns
// t+256j in j order, simd_sum, then the eight SIMD partials), so the
// residual and norm plane match it bit for bit. dv: the row's delta at
// columns tid+1024j, loaded or computed ahead of every store. A non-null
// bad gains flag 1 for a non-finite residual value (the status variants).
// 4 rows, combine_norm + status: 7.0 -> ~3 us a site.
inline void q4b_hc_combine_norm_wide(device float* h,thread const float* dv,
    device const float* inject,device const float* w,device float* y,constant uint* p,uint2 g,uint tid,
    threadgroup float* values,threadgroup float* partial,device atomic_uint* bad) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    constexpr uint Each=Q4_WIDTH/1024;
    const ulong base=ulong(g.y*4+g.x)*Q4_WIDTH;
    const float gain=inject[g.y*4+g.x];
    bool nonfinite=false;
    #pragma unroll
    for(uint j=0;j<Each;++j) {
        const uint d=tid+j*1024;
        const float v=mlx_bf(h[base+d]+mlx_bf(dv[j]*gain));
        h[base+d]=v;values[d]=v;
        nonfinite=nonfinite || !isfinite(v);
    }
    if(bad && simd_any(nonfinite) && simd_is_first())atomic_fetch_or_explicit(bad,1u,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<256) {
        float sq=0;
        for(uint j=0;j<Q4_WIDTH/256;++j) {const float v=values[tid+j*256];sq+=v*v;}
        sq=simd_sum(sq);if(tid%32==0)partial[tid/32]=sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<32) {
        const float sq=simd_sum(tid<8 ? partial[tid] : 0.0f);
        if(tid==0)partial[0]=precise::rsqrt(precise::divide(sq,float(Q4_WIDTH))+as_type<float>(p[2]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r=partial[0];
    #pragma unroll
    for(uint j=0;j<Each;++j) {
        const uint d=tid+j*1024;
        y[base+d]=mlx_bf((values[d]*r)*w[g.x*Q4_WIDTH+d]);
    }
}
// The status variants' routing and selection flags (4 and 2), once a row.
inline void q4b_layer_flags(device const uint* invalid,device const uint* counts,device atomic_uint* bad,
    constant uint* p,uint2 g,uint tid) {
    if(g.x==0 && tid==0 && g.y<p[3]) {
        if(invalid[g.y]>0)atomic_fetch_or_explicit(bad,4u,memory_order_relaxed);
        if(p[4] && counts[g.y]>512)atomic_fetch_or_explicit(bad,2u,memory_order_relaxed);
    }
}
// q4b_hc_combine_norm / _status on 1024 threads. p as theirs.
kernel void q4b_hc_combine_norm_wide(device float* h [[buffer(0)]],device const float* delta [[buffer(1)]],
    device const float* inject [[buffer(2)]],device const float* w [[buffer(3)]],
    device float* y [[buffer(4)]],constant uint* p [[buffer(5)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float values[Q4_WIDTH];threadgroup float partial[8];
    float dv[Q4_WIDTH/1024];
    for(uint j=0;j<Q4_WIDTH/1024;++j)dv[j]=delta[ulong(g.y)*Q4_WIDTH+tid+j*1024];
    q4b_hc_combine_norm_wide(h,dv,inject,w,y,p,g,tid,values,partial,nullptr);
}
kernel void q4b_hc_combine_norm_status_wide(device float* h [[buffer(0)]],device const float* delta [[buffer(1)]],
    device const float* inject [[buffer(2)]],device const float* w [[buffer(3)]],device float* y [[buffer(4)]],
    device const uint* invalid [[buffer(5)]],device const uint* counts [[buffer(6)]],
    device atomic_uint* bad [[buffer(7)]],constant uint* p [[buffer(8)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float values[Q4_WIDTH];threadgroup float partial[8];
    float dv[Q4_WIDTH/1024];
    for(uint j=0;j<Q4_WIDTH/1024;++j)dv[j]=delta[ulong(g.y)*Q4_WIDTH+tid+j*1024];
    q4b_hc_combine_norm_wide(h,dv,inject,w,y,p,g,tid,values,partial,bad);
    q4b_layer_flags(invalid,counts,bad,p,g,tid);
}
// Decode rows: q4b_fold and q4b_hc_combine_norm_status_wide in one launch.
// Each of the row's four stream threadgroups recomputes the fold it
// combines (q4b_fold_value: q4b_fold's bits; 2048 x 9 terms a row, cheap
// against one launch and one device round trip fewer), all of it before
// any store; stream 0 also stores it as the FFN output.
// p = width, 4, eps, rows, QSA layer.
kernel void q4b_fold_combine_norm_status(device const float* routed [[buffer(0)]],
    device const float* weights [[buffer(1)]],device const float* shared [[buffer(2)]],
    device const float* scale [[buffer(3)]],device float* delta [[buffer(4)]],device float* h [[buffer(5)]],
    device const float* inject [[buffer(6)]],device const float* w [[buffer(7)]],device float* y [[buffer(8)]],
    device const uint* invalid [[buffer(9)]],device const uint* counts [[buffer(10)]],
    device atomic_uint* bad [[buffer(11)]],constant uint* p [[buffer(12)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float values[Q4_WIDTH];threadgroup float partial[8];
    float folded[Q4_WIDTH/1024];
    #pragma unroll
    for(uint j=0;j<Q4_WIDTH/1024;++j)folded[j]=q4b_fold_value(routed,weights,shared,scale,g.y,tid+j*1024);
    if(g.x==0) {
        #pragma unroll
        for(uint j=0;j<Q4_WIDTH/1024;++j)delta[ulong(g.y)*Q4_WIDTH+tid+j*1024]=folded[j];
    }
    q4b_hc_combine_norm_wide(h,folded,inject,w,y,p,g,tid,values,partial,bad);
    q4b_layer_flags(invalid,counts,bad,p,g,tid);
}
kernel void q4b_hc_combine_norm_bf_status(device float* h [[buffer(0)]],device const float* delta [[buffer(1)]],
    device const float* inject [[buffer(2)]],device const float* w [[buffer(3)]],
    device bfloat* y [[buffer(4)]],device const uint* invalid [[buffer(5)]],device const uint* counts [[buffer(6)]],
    device atomic_uint* bad [[buffer(7)]],constant uint* p [[buffer(8)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];
    q4b_hc_combine_norm_status_impl(h,delta,inject,w,y,invalid,counts,bad,p,g,tid,partial);
}
// BF16-stored residual streams (Commands::bf16_residual): the same values
// read and written in half the bytes - the one plane every prompt HC site
// streams in full (2048 rows: 64 MB each way).
kernel void q4b_hc_combine_norm_bf_bh(device bfloat* h [[buffer(0)]],device const float* delta [[buffer(1)]],
    device const float* inject [[buffer(2)]],device const float* w [[buffer(3)]],
    device bfloat* y [[buffer(4)]],constant uint* p [[buffer(5)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];q4b_hc_combine_norm_body(h,delta,inject,w,y,p,g,tid,partial);
}
kernel void q4b_hc_combine_norm_bf_status_bh(device bfloat* h [[buffer(0)]],device const float* delta [[buffer(1)]],
    device const float* inject [[buffer(2)]],device const float* w [[buffer(3)]],
    device bfloat* y [[buffer(4)]],device const uint* invalid [[buffer(5)]],device const uint* counts [[buffer(6)]],
    device atomic_uint* bad [[buffer(7)]],constant uint* p [[buffer(8)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];
    q4b_hc_combine_norm_status_impl(h,delta,inject,w,y,invalid,counts,bad,p,g,tid,partial);
}
kernel void q4a_ple_gather(device const uchar* w [[buffer(0)]],device const uint* ids [[buffer(1)]],
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    if(i>=p[0]*160)return;
    uint id=ids[i/160],shard=id/p[1],row=id%p[1];
    // Each row occupies 80 code bytes + 10 scale bytes + 10 bias bytes.
    y[i]=shard<p[2] ? mlx_bf(q4a_value(w+ulong(shard)*p[1]*100,160,p[1],ulong(row)*160+i%160,4,32)) : NAN;
}
// The GPU hash is authoritative: stale/misaddressed staged rows fail closed.
kernel void q4a_ple_staged(device const uchar* w [[buffer(0)]],device const uint* ids [[buffer(1)]],
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    if(i>=p[0]*160)return;
    device const uchar* row=w+ulong(i/160)*104;
    y[i]=*reinterpret_cast<device const uint*>(row)==ids[i/160]
        ? mlx_bf(q4a_value(row+4,160,1,i%160,4,32)) : NAN;
}
kernel void q4b_ple_gate(device const float* key [[buffer(0)]],device const float* query [[buffer(1)]],
    device const float* value [[buffer(2)]],device float* gated [[buffer(3)]],constant uint* p [[buffer(4)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    // A Q4_WIDTH-wide BF16 row reduction has 640 four-value subtotals,
    // each rounded at every add, then BF16 SIMD and cross-SIMD boundaries.
    threadgroup float partial[Q4_WIDTH/128];uint width=p[0],base=(g.y*4+g.x)*width;float sum=0;
    for(uint j=0;j<4;++j){uint d=tid*4+j;sum=mlx_bf(sum+mlx_bf(key[base+d]*query[base+d]));}
    sum=mlx_bf(simd_sum(sum));if(tid%32==0)partial[tid/32]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);sum=mlx_bf(simd_sum(tid<Q4_WIDTH/128 ? partial[tid] : 0.0f));
    if(tid==0) {
        float v=mlx_bf(mlx_bf(sum)/mlx_bf(sqrt(float(width))));
        v=mlx_bf(sign(v)*mlx_bf(sqrt(max(abs(v),mlx_bf(1e-6f)))));
        partial[0]=mlx_sigmoid_bf(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint d=tid;d<width;d+=Q4_WIDTH/4)gated[base+d]=mlx_bf(partial[0]*value[g.y*width+d]);
}
template<typename H>
inline void q4b_ple_conv_impl(device const float* norm,device const float* w,
    device const float* ring,device const uint4* meta,device const float* gated,device H* h,
    constant uint* p,uint i) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    if(i>=p[0]*p[1])return;uint row=i/p[0],d=i%p[0];uint4 m=meta[row];float sum=0;
    for(uint tap=0;tap<4;++tap) {
        uint back=(3-tap)*3;float v=0;
        if(m.y>=back)v=row-m.z>=back ? norm[(row-back)*p[0]+d] : ring[(ulong(m.x)*9+(m.y-back)%9)*p[0]+d];
        sum+=w[d*4+tap]*v;
    }
    sum=mlx_bf(sum);float delta=mlx_bf(gated[i]+mlx_bf(sum*mlx_sigmoid_bf(sum)));
    h[i]=H(mlx_bf(float(h[i])+delta));
}
kernel void q4b_ple_conv(device const float* norm [[buffer(0)]],device const float* w [[buffer(1)]],
    device const float* ring [[buffer(2)]],device const uint4* meta [[buffer(3)]],
    device const float* gated [[buffer(4)]],device float* h [[buffer(5)]],
    constant uint* p [[buffer(6)]],uint i [[thread_position_in_grid]]) {
    q4b_ple_conv_impl(norm,w,ring,meta,gated,h,p,i);
}
kernel void q4b_ple_conv_bh(device const float* norm [[buffer(0)]],device const float* w [[buffer(1)]],
    device const float* ring [[buffer(2)]],device const uint4* meta [[buffer(3)]],
    device const float* gated [[buffer(4)]],device bfloat* h [[buffer(5)]],
    constant uint* p [[buffer(6)]],uint i [[thread_position_in_grid]]) {
    q4b_ple_conv_impl(norm,w,ring,meta,gated,h,p,i);
}
// Developer-only logit evidence consumer (never selected by model serving).
// Two GPU argmax scans retain lowest-ID ties, plus the teacher token's score.
kernel void q4b_margin(device const float* x [[buffer(0)]],device uint* ids [[buffer(1)]],
    device float* scores [[buffer(2)]],constant uint* p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float values[8];threadgroup uint indices[8],selected;
    if(tid==0)selected=UINT_MAX;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint rank=0;rank<2;++rank) {
        float best=-INFINITY;uint id=UINT_MAX;
        for(uint i=tid;i<p[0];i+=256)if(i!=selected) {
            float v=x[i];if(v>best || (v==best && i<id)){best=v;id=i;}
        }
        float high=simd_max(best);uint index=simd_min(best==high ? id : UINT_MAX);
        if(tid%32==0){values[tid/32]=high;indices[tid/32]=index;}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(tid==0) {
            best=-INFINITY;id=UINT_MAX;
            for(uint j=0;j<8;++j)if(values[j]>best || (values[j]==best && indices[j]<id)) {
                best=values[j];id=indices[j];
            }
            ids[rank]=id;scores[rank]=best;selected=id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(tid==0)scores[2]=x[p[1]];
}

// MLX-LM stores 16 differently sized head tables, each as codes/scales/biases.
// The ids contain the concatenated logical offset; all byte addressing is 64-bit.
kernel void qwen4_ple_gather(device const uchar* w [[buffer(0)]],device const uint* ids [[buffer(1)]],
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    if(i>=p[0]*128)return;
    constexpr uint sizes[16]={10000019,10000079,10000103,10000121,10000139,10000141,10000169,10000189,
        10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339};
    uint head=(i/128)%16;ulong first=0;for(uint h=0;h<head;++h)first+=sizes[h];
    ulong row=ulong(ids[i/128])-first;
    y[i]=row<sizes[head] ? mlx_bf(q4a_value_t<4,64>(w+first*72,128,sizes[head],row*128+i%128)) : NAN;
}
kernel void q4b_round(device float* x [[buffer(0)]],constant uint* p [[buffer(1)]],uint i [[thread_position_in_grid]]) {
    if(i<p[0])x[i]=mlx_bf(x[i]);
}

// BF16 router values occupy the small-parameter F32 buffer. Keep the
// original 32-lane, K/32 accumulation order; reuse a loaded coefficient
// across independent requests/prompt rows and round only at the output.
template<uint Rows>
inline void q4b_router(device const float* w,device const float* x,device float* y,
    constant uint* p,uint2 group,uint sg,uint lane) {
    uint col=group.x*4+sg,first=group.y*Rows;
    if(col>=p[1])return;
    float sum[Rows]={};
    for(uint k=lane;k<p[0];k+=32) {
        float value=w[ulong(col)*p[0]+k];
        #pragma unroll
        for(uint r=0;r<Rows;++r)if(first+r<p[2])sum[r]+=value*x[ulong(first+r)*p[0]+k];
    }
    #pragma unroll
    for(uint r=0;r<Rows;++r) {
        float value=simd_sum(sum[r]);
        if(lane==0 && first+r<p[2])y[ulong(first+r)*p[1]+col]=mlx_bf(value);
    }
}
#define Q4B_ROUTER(R) \
kernel void q4b_router_r##R(device const float* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint2 group [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {q4b_router<R>(w,x,y,p,group,sg,lane);}
Q4B_ROUTER(1)
Q4B_ROUTER(4)
Q4B_ROUTER(8)
#undef Q4B_ROUTER

// Reuse both axes of the BF16 router without a different reduction tree:
// every output still visits k=lane, lane+32, ... and the same SIMD sum.
template<uint Rows,uint Columns>
inline void q4b_router_tile(device const float* w,device const float* x,device float* y,
    constant uint* p,uint2 group,uint sg,uint lane) {
    uint col=(group.x*4+sg)*Columns,first=group.y*Rows;
    if(col>=p[1])return;
    float sum[Rows][Columns]={};
    for(uint k=lane;k<p[0];k+=32) {
        float weight[Columns];
        #pragma unroll
        for(uint c=0;c<Columns;++c)weight[c]=col+c<p[1] ? w[ulong(col+c)*p[0]+k] : 0;
        #pragma unroll
        for(uint r=0;r<Rows;++r)if(first+r<p[2]) {
            float value=x[ulong(first+r)*p[0]+k];
            #pragma unroll
            for(uint c=0;c<Columns;++c)sum[r][c]+=weight[c]*value;
        }
    }
    #pragma unroll
    for(uint r=0;r<Rows;++r) {
        #pragma unroll
        for(uint c=0;c<Columns;++c) {
            float value=simd_sum(sum[r][c]);
            if(lane==0 && first+r<p[2] && col+c<p[1])y[ulong(first+r)*p[1]+col+c]=mlx_bf(value);
        }
    }
}
#define Q4B_ROUTER_TILE(R,C) \
kernel void q4b_router_r##R##c##C(device const float* w [[buffer(0)]],device const float* x [[buffer(1)]], \
 device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint2 group [[threadgroup_position_in_grid]], \
 uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {q4b_router_tile<R,C>(w,x,y,p,group,sg,lane);}
Q4B_ROUTER_TILE(4,4)

// Same contract as q4b_router/q4b_router_tile - every accumulator still walks
// k=lane, lane+32, ... in order from zero and ends in one simd_sum - but the
// loop issues Unroll strided loads before consuming any of them. The scalar
// walk above waits on one load per FMA, which made the 2 MiB router the
// slowest decode projection (~21 us at one row, ~57 us at four; M5 Max).
// Out-of-range rows/columns read a clamped valid line and are never stored,
// so the hot loop carries no bounds checks. Requires K % (32*Unroll) == 0.
template<uint Rows,uint Columns,uint Unroll>
inline void q4b_router_batched(device const float* w,device const float* x,device float* y,
    constant uint* p,uint2 group,uint sg,uint lane) {
    #pragma clang fp reassociate(off)
    const uint K=p[0],N=p[1],M=p[2];
    const uint col=(group.x*4+sg)*Columns,first=group.y*Rows;
    if(col>=N || first>=M)return;
    device const float* wr[Columns];
    device const float* xr[Rows];
    #pragma unroll
    for(uint c=0;c<Columns;++c)wr[c]=w+ulong(min(col+c,N-1))*K+lane;
    #pragma unroll
    for(uint r=0;r<Rows;++r)xr[r]=x+ulong(min(first+r,M-1))*K+lane;
    float sum[Rows][Columns];
    #pragma unroll
    for(uint r=0;r<Rows;++r)
        #pragma unroll
        for(uint c=0;c<Columns;++c)sum[r][c]=0;
    for(uint k=0;k<K;k+=32*Unroll) {
        float wv[Unroll][Columns],xv[Unroll][Rows];
        #pragma unroll
        for(uint u=0;u<Unroll;++u) {
            #pragma unroll
            for(uint c=0;c<Columns;++c)wv[u][c]=wr[c][k+32*u];
            #pragma unroll
            for(uint r=0;r<Rows;++r)xv[u][r]=xr[r][k+32*u];
        }
        #pragma unroll
        for(uint u=0;u<Unroll;++u)
            #pragma unroll
            for(uint r=0;r<Rows;++r)
                #pragma unroll
                for(uint c=0;c<Columns;++c)sum[r][c]+=wv[u][c]*xv[u][r];
    }
    #pragma unroll
    for(uint r=0;r<Rows;++r)
        #pragma unroll
        for(uint c=0;c<Columns;++c) {
            float value=simd_sum(sum[r][c]);
            if(lane==0 && first+r<M && col+c<N)y[ulong(first+r)*N+col+c]=mlx_bf(value);
        }
}
#define Q4B_ROUTER_BATCHED(R,C,U) \
kernel void q4b_router_b##R##c##C##u##U(device const float* w [[buffer(0)]],device const float* x [[buffer(1)]], \
 device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint2 group [[threadgroup_position_in_grid]], \
 uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {q4b_router_batched<R,C,U>(w,x,y,p,group,sg,lane);}
Q4B_ROUTER_BATCHED(1,1,16)
Q4B_ROUTER_BATCHED(1,1,8)
Q4B_ROUTER_BATCHED(2,1,16)
Q4B_ROUTER_BATCHED(4,1,8)
Q4B_ROUTER_BATCHED(4,1,16)
Q4B_ROUTER_BATCHED(4,2,8)
Q4B_ROUTER_BATCHED(4,4,4)
Q4B_ROUTER_BATCHED(4,4,8)
Q4B_ROUTER_BATCHED(8,4,4)
Q4B_ROUTER_BATCHED(8,8,2)
Q4B_ROUTER_BATCHED(8,8,4)
#undef Q4B_ROUTER_BATCHED
// Prompt-chunk router logits on the tensor units. MLX's prompt router is
// its BF16 GEMM, which tracks a sequential-K FMA chain (1/4096 BF16
// logits differ on M5 Max, the same rate as the singleton lane walk), so
// matrix-class chunk rows - the experts' B/E >= 4 class, anchored to the
// logical chunk - take matmul2d's sequential-K contraction here; every other
// row keeps q4b_router_batched's lane walk. Weights and inputs are BF16
// values stored as f32, narrowed exactly while staging. Only rows whose bit
// is set in p[3 + row/32] are stored. p = K, N, rows, row mask.
template<uint BN>
inline void q4b_router_mm_tile(device const float* w,device const float* x,device float* y,constant uint* p,
    uint2 g,uint tid,threadgroup bfloat* a,threadgroup bfloat* b) {
    constexpr uint BM=32,BK=64,Pad=8,Threads=128;
    const uint K=p[0],N=p[1],M=p[2],first=g.y*BM,col0=g.x*BN;
    auto at=tensor(a,extents<int,BK,BM>(),array<int,2>{1,BK+Pad});
    auto bt=tensor(b,extents<int,BK,BN>(),array<int,2>{1,BK+Pad});
    constexpr auto desc=matmul2d_descriptor(BM,BN,BK,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<Threads/32>> op;
    auto acc=op.template get_destination_cooperative_tensor<decltype(at),decltype(bt),float>();
    for(uint i=0;i<acc.get_capacity();++i)acc[i]=0;
    // A: 32 rows x 64 = four float4 per thread; B: 64 columns x 64 = eight.
    constexpr uint AL=BM*BK/(Threads*4),BL=BN*BK/(Threads*4);
    float4 av[AL],bv[BL];
    auto fetch=[&](uint base) {
        #pragma unroll
        for(uint j=0;j<AL;++j) {
            const uint i=(tid+j*Threads)*4,r=first+i/BK;
            av[j]=*reinterpret_cast<device const float4*>(x+ulong(min(r,M-1))*K+base+i%BK);
        }
        #pragma unroll
        for(uint j=0;j<BL;++j) {
            const uint i=(tid+j*Threads)*4,c=col0+i/BK;
            bv[j]=*reinterpret_cast<device const float4*>(w+ulong(min(c,N-1))*K+base+i%BK);
        }
    };
    auto stage=[&]() {
        #pragma unroll
        for(uint j=0;j<AL;++j) {
            const uint i=(tid+j*Threads)*4;
            *reinterpret_cast<threadgroup bfloat4*>(a+(i/BK)*(BK+Pad)+i%BK)=bfloat4(av[j]);
        }
        #pragma unroll
        for(uint j=0;j<BL;++j) {
            const uint i=(tid+j*Threads)*4;
            *reinterpret_cast<threadgroup bfloat4*>(b+(i/BK)*(BK+Pad)+i%BK)=bfloat4(bv[j]);
        }
    };
    fetch(0);
    for(uint base=0;base<K;base+=BK) {
        stage();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(base+BK<K)fetch(base+BK);
        op.run(at,bt,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(auto it=acc.begin();it!=acc.end();++it) {
        auto ij=it.get_multidimensional_index();
        const uint c=col0+ij[0],r=first+ij[1];
        if(it.is_valid_element() && r<M && c<N && ((p[3+r/32]>>(r%32))&1))y[ulong(r)*N+c]=mlx_bf(*it);
    }
}
#define Q4B_ROUTER_MM(NAME,BN) \
kernel void NAME(device const float* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup bfloat a[32*72],b[BN*72]; \
    q4b_router_mm_tile<BN>(w,x,y,p,g,tid,a,b); \
}
// 128-column tiles read the rows half as often but halve the groups: slower
// (1024 rows 83 -> 113 us, 2048 rows 142 -> 344 us on M5 Max).
Q4B_ROUTER_MM(q4b_router_mm,64)
#undef Q4B_ROUTER_MM
// Decode: router logits and the shared-expert gate scalar read the same
// input, so one launch runs both - each on its own unchanged program
// (q4b_router_batched, and q4a_mv4's q4a_vector_step<4,Q4_GROUP,8>). Grid
// x = router groups + 1; in the last group SIMD r owns row r of the y group.
// p = K, router N, rows.
#define Q4B_ROUTER_SHARED(R,U) \
kernel void q4b_router_shared_b##R##u##U(device const float* w [[buffer(0)]],device const float* x [[buffer(1)]], \
 device float* y [[buffer(2)]],device const uchar* sw [[buffer(3)]],device float* sy [[buffer(4)]], \
 constant uint* p [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]], \
 uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    if(group.x<(p[1]+3)/4){q4b_router_batched<R,1,U>(w,x,y,p,group,sg,lane);return;} \
    const uint row=group.y*R+sg; \
    if(sg>=R || row>=p[2])return; \
    q4a_vector_step<4,Q4_GROUP,8,1>(sw,x+ulong(row)*p[0],sy+row,p[0],1,1,0,lane,0); }
Q4B_ROUTER_SHARED(1,16)
Q4B_ROUTER_SHARED(2,16)
Q4B_ROUTER_SHARED(4,8)
#undef Q4B_ROUTER_SHARED
// q4b_router_shared_* with q4b_route in the same launch: every threadgroup
// publishes its logits (or shared gate) and counts its arrival; the last
// to arrive (a device atomic, then a seq_cst fence: q4a_hc_norm_down_ks's
// protocol) routes the rows, SIMD r row r, with q4b_route's own code, and
// resets the counter. One launch and one dependency gap fewer per MoE
// layer, same bits. count: one zeroed word. Rows <= 4 (four SIMDs).
#define Q4B_ROUTER_ROUTE(R,U) \
kernel void q4b_router_route_b##R##u##U(device const float* w [[buffer(0)]],device const float* x [[buffer(1)]], \
 device float* y [[buffer(2)]],device const uchar* sw [[buffer(3)]],device float* sy [[buffer(4)]], \
 device uint* ids [[buffer(5)]],device float* weights [[buffer(6)]],device uint* invalid [[buffer(7)]], \
 device atomic_uint* count [[buffer(8)]],constant uint* p [[buffer(9)]], \
 uint2 group [[threadgroup_position_in_grid]],uint2 groups [[threadgroups_per_grid]], \
 uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup uint arrived; \
    if(group.x<(p[1]+3)/4)q4b_router_batched<R,1,U>(w,x,y,p,group,sg,lane); \
    else { \
        const uint row=group.y*R+sg; \
        if(sg<R && row<p[2])q4a_vector_step<4,Q4_GROUP,8,1>(sw,x+ulong(row)*p[0],sy+row,p[0],1,1,0,lane,0); \
    } \
    atomic_thread_fence(mem_flags::mem_device,memory_order_seq_cst,thread_scope_device); \
    threadgroup_barrier(mem_flags::mem_device); \
    if(sg==0 && lane==0)arrived=atomic_fetch_add_explicit(count,1u,memory_order_relaxed); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if(arrived!=groups.x*groups.y-1)return; \
    atomic_thread_fence(mem_flags::mem_device,memory_order_seq_cst,thread_scope_device); \
    if(sg<p[2])q4b_route_row(y,ids,weights,sy,invalid,sg,lane); \
    if(sg==0 && lane==0)atomic_store_explicit(count,0u,memory_order_relaxed); \
}
Q4B_ROUTER_ROUTE(1,16)
Q4B_ROUTER_ROUTE(2,16)
Q4B_ROUTER_ROUTE(4,8)
#undef Q4B_ROUTER_ROUTE
#ifdef PADDOCK_KERNEL_DIAGNOSTICS
Q4B_ROUTER_TILE(2,4)
Q4B_ROUTER_TILE(2,8)
Q4B_ROUTER_TILE(1,8)
Q4B_ROUTER_TILE(4,2)
Q4B_ROUTER_TILE(8,4)
Q4B_ROUTER_TILE(16,2)
Q4B_ROUTER_TILE(16,4)
#endif
#undef Q4B_ROUTER_TILE
