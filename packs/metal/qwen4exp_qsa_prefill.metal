// Qwen4 dense-prefill attention, T consecutive query tokens of one sequence
// per threadgroup (M = 8T rows: T tokens x Q4_GQA heads of one KV head).
// Per-token attention reads every K/V tile once per token, and that cache
// traffic is what bounds q4b_attention_direct_runs_m8. Here one contraction
// serves T tokens, so the K/V tiles are read once per group.
//
// Arithmetic is the single-row kernel's (q4b_attention_local_impl<8,2,1,3,
// 0,256,8>): each output element keeps its own dot product over the same
// 32-key tile (TensorOps are invariant to M), the same online-softmax lanes,
// shuffles and accumulator update, and the same tile order per row. Tiles
// every row covers completely are shared. A tile that is partial for any row
// is replayed once per row with that row's own limit (zero-filled K/V past
// it, as before), and only that row's state is updated. Other slots, sparse
// rows (> 512 selected blocks), invalid selections and decode splits fall
// back to the single-row implementation for the whole group.
//
// Queries come packed per KV head, [kh][row (padded to 8)][8 heads][256],
// from q4p_pack_query (buffer 7, the M8 routes' unused scratch slot).
kernel void q4p_pack_query(device const float* q [[buffer(0)]],device float* packed [[buffer(1)]],
    constant uint* p [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    const uint rows=(p[0]+7)/8*8;
    if(i>=2*rows*(Q4_QUERY/2))return;
    const uint kh=i/(rows*(Q4_QUERY/2)),row=i/(Q4_QUERY/2)%rows,c=i%(Q4_QUERY/2);
    packed[i]=row<p[0] ? q[ulong(row)*Q4_QUERY+kh*(Q4_QUERY/2)+c] : 0;
}
template<uint T>
inline void q4p_group_impl(device float* q,device const bfloat* kc,device const bfloat* vc,
    device const uint4* meta,device const uint* pages,device const uint* selected,
    device const uint* counts,device float* packed,device float* parts,constant uint* p,
    uint3 g,uint tid,threadgroup bfloat* kv,threadgroup float* scores,
    threadgroup float* maxima,threadgroup float* denom,threadgroup float* correction) {
    // Compiled into every geometry's library; dispatched only for Qwen4
    // (8 query heads per KV head, two KV heads). Constant-folded elsewhere.
    if(Q4_GQA!=8 || Q4_QUERY!=16*256)return;
    constexpr uint M=8*T,Pad=8,VPad=1;
    const uint kh=g.x,row0=g.y*T,n=p[2];
    if(row0>=n)return;
    const uint live=min(T,n-row0),slot=meta[row0].x;
    bool shared=((p[5+slot/32]>>(slot%32))&1)==0;
    uint last[T];
    for(uint t=0;t<T;++t) {
        const uint r=row0+min(t,live-1);
        last[t]=meta[r].y+1;
        shared=shared && (t>=live || (meta[r].x==slot && meta[r].y==meta[row0].y+t
            && (meta[r].y+1)/4<=512 && counts[r]<=512));
    }
    // Grid z = T * p[4]: an ineligible group runs (row row0 + z / p[4],
    // split z % p[4]) on the single-row path, the same threadgroups as the
    // single-row route; an eligible group runs on z == 0 alone.
    if(!shared) {
        const uint r=row0+g.z/p[4];
        if(r<n)q4b_attention_local_impl<8,2,1,3,0,256,8>(q,kc,vc,meta,pages,selected,counts,parts,p,
            uint3(kh,r,g.z%p[4]),tid,kv,scores,scores,maxima,denom,correction);
        return;
    }
    if(g.z!=0)return;
    const uint rows=(n+7)/8*8;
    auto tq=tensor(packed+(ulong(kh)*rows+row0)*(Q4_QUERY/2),extents<int,256,M>(),array<int,2>{1,256});
    auto tk=tensor(kv,extents<int,256,32>(),array<int,2>{1,256+Pad});
    auto tv=tensor(kv,extents<int,32,256>(),array<int,2>{1,32+VPad});
    auto tp=tensor(scores,extents<int,32,M>(),array<int,2>{1,32});
    constexpr auto qkd=matmul2d_descriptor(M,32,256,false,true);
    constexpr auto pvd=matmul2d_descriptor(M,256,32,false,true);
    constexpr auto dd=matmul2d_descriptor(M,256,32,false,false);
    matmul2d<qkd,execution_simdgroups<4>> qk;
    matmul2d<pvd,execution_simdgroups<4>> pv;
    matmul2d<dd,execution_simdgroups<4>> dop;
    auto acc=pv.template get_destination_cooperative_tensor<decltype(tp),decltype(tv),float>();
    for(uint i=0;i<acc.get_capacity();++i)acc[i]=0;
    if(tid<M){maxima[tid]=-INFINITY;denom[tid]=0;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // One tile for token rows [lo, hi), K/V resolved through row `owner`'s
    // map and zero-filled from `limit` (that row's length on a replay).
    auto tile=[&](uint base,uint lo,uint hi,uint owner,uint limit) {
        const uint blocks=(meta[owner].y+1)/4;
        uint physical_lane=0;
        if(base+tid%32<limit) {
            uint token=q4s_token(selected,owner,base+tid%32,blocks);
            physical_lane=pages[slot*p[0]+token/16]*16+token%16;
        }
        const uint physical_first=simd_shuffle(physical_lane,0);
        const bool direct=base+32<=limit && simd_all(physical_lane==physical_first+tid%32);
        if(!direct) {
            for(uint i=tid*8;i<8192;i+=1024) {
                uint physical=simd_shuffle(physical_lane,i/256);uint4 v=0;
                if(base+i/256<limit)v=*reinterpret_cast<device const uint4*>(kc+ulong(physical)*512+kh*256+i%256);
                *reinterpret_cast<threadgroup uint4*>(kv+i/256*(256+Pad)+i%256)=v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto dot=qk.template get_destination_cooperative_tensor<decltype(tq),decltype(tk),float>();
        if(direct) {
            auto keys=tensor(const_cast<device bfloat*>(kc)+ulong(physical_first)*512+kh*256,extents<int,256,32>(),array<int,2>{1,512});
            qk.run(tq,keys,dot);
        } else qk.run(tq,tk,dot);
        dot.store(tp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Probabilities overwrite their own scores (same lane reads first).
        for(uint h=tid/8;h<M;h+=16) {
            const uint t=h/8,lane=tid%8;
            if(t<lo || t>=hi)continue;
            const uint stop=last[t];
            float hi_=maxima[h];
            for(uint j=lane;j<32;j+=8)if(base+j<stop)hi_=max(hi_,scores[h*32+j]*0.0625f);
            hi_=max(hi_,simd_shuffle_xor(hi_,1));hi_=max(hi_,simd_shuffle_xor(hi_,2));hi_=max(hi_,simd_shuffle_xor(hi_,4));
            float sum=0,old=isfinite(maxima[h]) ? exp(maxima[h]-hi_) : 0;
            for(uint j=lane;j<32;j+=8){float v=base+j<stop ? exp(scores[h*32+j]*0.0625f-hi_) : 0;scores[h*32+j]=v;sum+=v;}
            sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,2);sum+=simd_shuffle_xor(sum,4);
            if(lane==0){maxima[h]=hi_;denom[h]=denom[h]*old+sum;correction[h]=old;}
        }
        if(!direct) {
            for(uint i=tid*8;i<8192;i+=1024) {
                uint physical=simd_shuffle(physical_lane,i/256);uint4 bits=0;
                if(base+i/256<limit)bits=*reinterpret_cast<device const uint4*>(vc+ulong(physical)*512+kh*256+i%256);
                bfloat4 lo4=as_type<bfloat4>(bits.xy),hi4=as_type<bfloat4>(bits.zw);
                for(uint j=0;j<4;++j) {
                    kv[(i%256+j)*(32+VPad)+i/256]=lo4[j];
                    kv[(i%256+4+j)*(32+VPad)+i/256]=hi4[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(direct) {
            auto values=tensor(const_cast<device bfloat*>(vc)+ulong(physical_first)*512+kh*256,extents<int,256,32>(),array<int,2>{1,512});
            auto product=dop.template get_destination_cooperative_tensor<decltype(tp),decltype(values),float>();
            dop.run(tp,values,product);
            uint i=0;for(auto it=product.begin();it!=product.end();++it,++i)if(it.is_valid_element()) {
                auto ij=it.get_multidimensional_index();
                if(uint(ij[1])/8>=lo && uint(ij[1])/8<hi)acc[i]=acc[i]*correction[ij[1]]+*it;
            }
        } else {
            auto product=pv.template get_destination_cooperative_tensor<decltype(tp),decltype(tv),float>();
            pv.run(tp,tv,product);
            uint i=0;for(auto it=product.begin();it!=product.end();++it,++i)if(it.is_valid_element()) {
                auto ij=it.get_multidimensional_index();
                if(uint(ij[1])/8>=lo && uint(ij[1])/8<hi)acc[i]=acc[i]*correction[ij[1]]+*it;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    };
    // Rows are consecutive positions, so last[] increases by one per row.
    const uint full=last[0]/32*32;
    for(uint base=0;base<full;base+=32)tile(base,0,live,row0,base+32);
    for(uint base=full;base<last[live-1];base+=32)
        for(uint t=0;t<live;++t)if(base<last[t])tile(base,t,t+1,row0+t,last[t]);
    for(auto it=acc.begin();it!=acc.end();++it)if(it.is_valid_element()) {
        auto ij=it.get_multidimensional_index();const uint t=uint(ij[1])/8;
        if(t<live)parts[q4s_part_base<true>(row0+t,kh*Q4_GQA+ij[1]%8,0,meta,p)+ij[0]]=*it;
    }
    if(tid<M && tid/8<live) {
        ulong dst=q4s_part_base<true>(row0+tid/8,kh*Q4_GQA+tid%8,0,meta,p);
        parts[dst+256]=maxima[tid];parts[dst+257]=denom[tid];
    }
}
#define Q4P_GROUP(Name,T) \
kernel void Name(device float* q [[buffer(0)]],device const bfloat* kc [[buffer(1)]], \
 device const bfloat* vc [[buffer(2)]],device const uint4* meta [[buffer(3)]],device const uint* pages [[buffer(4)]], \
 device const uint* selected [[buffer(5)]],device const uint* counts [[buffer(6)]],device float* packed [[buffer(7)]], \
 device float* parts [[buffer(8)]],constant uint* p [[buffer(9)]],uint3 g [[threadgroup_position_in_grid]], \
 uint tid [[thread_index_in_threadgroup]]) { \
    alignas(16) threadgroup bfloat kv[32*(256+8)]; \
    threadgroup float scores[T*256>512 ? T*256 : 512],maxima[T*8>16 ? T*8 : 16],denom[T*8>16 ? T*8 : 16],correction[T*8>16 ? T*8 : 16]; \
    q4p_group_impl<T>(q,kc,vc,meta,pages,selected,counts,packed,parts,p,g,tid,kv,scores,maxima,denom,correction); }
// T = 2 measured fastest (1024 rows: 0..1023 1203 -> 1072 us, 1024..2047
// 3399 -> 2642 us contiguous, 5208 -> 4171 us permuted pages); T = 4 was
// slower than the single-row route at 128 threads (register pressure from
// the 32x256 accumulator) and at 256.
Q4P_GROUP(q4p_attention_group2,2)
#undef Q4P_GROUP
