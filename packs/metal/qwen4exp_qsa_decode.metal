// Decode QSA attention in three launches with the exact arithmetic of
// q4b_attention_local_impl (vpad1 and its channel slices): the same BF16
// K/V staging, 16x32x256 QK and 16xWx32 PV TensorOps, the same per-split
// online softmax (lane walk, XOR trees, exp, running max/denominator), the
// same accumulator recurrence and the same partial layout for the join.
// Only the schedule changes. The single-kernel walk serializes every 32-token
// tile of a split behind its K gather, QK, softmax, V gather and PV. Here:
//   1. q4b_decode_scores  - every tile's QK at once (grid z = tile).
//   2. q4b_decode_softmax - per split, the online softmax chain in registers;
//      writes each tile's probabilities over its scores, plus the correction.
//   3. q4b_decode_values  - per split and value slice, the PV recurrence, with
//      the next tile's V and probabilities prefetched into registers.
// Sheet (float): [row][kh][tile][16*32] probabilities, then [row][kh][tile][16]
// corrections, then (uint) [row][tile][32] physical token indices written by
// the scores pass; tile = logical token / 32 (splits are 32-token aligned).
constant constexpr uint Q4D_TILES=65; // ceil((512*4+3)/32)
// TensorOp rows: the real query heads per KV head on Qwen4 (8, bit-identical
// to 16 padded rows, see q4b_attention_local_m8); the Flash library keeps 16.
#ifdef PADDOCK_QWEN4_MOE
constant constexpr int Q4D_ROWS=8;
#else
constant constexpr int Q4D_ROWS=16;
#endif

struct q4d_walk { uint blocks,length,splits,span; };
inline q4d_walk q4d_row(device const uint4* meta,constant uint* p,uint row) {
    q4d_walk w;
    w.blocks=(meta[row].y+1)/4;
    w.length=min(w.blocks,512u)*4+(meta[row].y+1)%4;
    w.splits=((p[5+meta[row].x/32]>>(meta[row].x%32))&1) ? 4u : 1u;
    w.span=((w.length+w.splits*32-1)/(w.splits*32))*32;
    return w;
}
inline ulong q4d_tile(uint row,uint kh,uint tile) { return (ulong(row)*2+kh)*Q4D_TILES+tile; }
// Physical token index per (row, tile, lane), after the corrections.
inline device uint* q4d_addresses(device float* sheet,constant uint* p) {
    return reinterpret_cast<device uint*>(sheet+ulong(p[2])*2*Q4D_TILES*(512+16));
}
inline device const uint* q4d_addresses(device const float* sheet,constant uint* p) {
    return reinterpret_cast<device const uint*>(sheet+ulong(p[2])*2*Q4D_TILES*(512+16));
}

kernel void q4b_decode_scores(device float* q [[buffer(0)]],device const bfloat* kc [[buffer(1)]],
 device const uint4* meta [[buffer(2)]],device const uint* pages [[buffer(3)]],
 device const uint* selected [[buffer(4)]],device const uint* counts [[buffer(5)]],
 device float* sheet [[buffer(6)]],constant uint* p [[buffer(7)]],
 uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    const uint kh=g.x,row=g.y,tile=g.z,base=tile*32;
    const q4d_walk w=q4d_row(meta,p,row);
    if(base>=w.length || counts[row]>512)return;
    const uint last=min((base/w.span+1)*w.span,w.length);
    alignas(16) threadgroup bfloat kv[32*(256+8)];
    uint physical_lane=0;
    if(base+tid%32<last) {
        uint token=q4s_token(selected,row,base+tid%32,w.blocks);
        physical_lane=pages[meta[row].x*p[0]+token/16]*16+token%16;
    }
    if(kh==0 && tid<32)q4d_addresses(sheet,p)[(ulong(row)*Q4D_TILES+tile)*32+tid]=physical_lane;
    for(uint i=tid*8;i<8192;i+=1024) {
        uint physical=simd_shuffle(physical_lane,i/256);
        uint4 v=0;
        if(base+i/256<last)v=*reinterpret_cast<device const uint4*>(kc+ulong(physical)*512+kh*256+i%256);
        *reinterpret_cast<threadgroup uint4*>(kv+i/256*(256+8)+i%256)=v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tq=tensor(q+ulong(row)*Q4_QUERY+kh*(Q4_QUERY/2),extents<int,256,Q4_GQA>(),array<int,2>{1,256});
    auto tk=tensor(kv,extents<int,256,32>(),array<int,2>{1,256+8});
    constexpr auto qkd=matmul2d_descriptor(Q4D_ROWS,32,256,false,true);
    matmul2d<qkd,execution_simdgroups<4>> qk;
    auto dot=qk.get_destination_cooperative_tensor<decltype(tq),decltype(tk),float>();
    qk.run(tq,tk,dot);
    auto ts=tensor(sheet+q4d_tile(row,kh,tile)*512,extents<int,32,Q4D_ROWS>(),array<int,2>{1,32});
    dot.store(ts);
}

// One tile of the original softmax step for thread (h, lane): s holds
// scores[h*32+lane+8i]; on return it holds the probabilities.
inline void q4d_softmax_tile(thread float* s,uint h,uint lane,uint base,uint last,
    thread float& maximum,thread float& denominator,thread float& correction) {
    float hi=maximum;
    for(uint i=0,j=lane;i<4;++i,j+=8)if(base+j<last && h<Q4_GQA)hi=max(hi,s[i]*0.0625f);
    hi=max(hi,simd_shuffle_xor(hi,1));hi=max(hi,simd_shuffle_xor(hi,2));hi=max(hi,simd_shuffle_xor(hi,4));
    float sum=0,old=isfinite(maximum) ? exp(maximum-hi) : 0;
    for(uint i=0,j=lane;i<4;++i,j+=8){float v=h<Q4_GQA && base+j<last ? exp(s[i]*0.0625f-hi) : 0;s[i]=v;sum+=v;}
    sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,2);sum+=simd_shuffle_xor(sum,4);
    maximum=hi;denominator=fma(denominator,old,sum);correction=old;
}
// Grid (kh, row, split), 128 threads: thread (h = tid/8, lane = tid%8).
kernel void q4b_decode_softmax(device float* sheet [[buffer(0)]],device const uint4* meta [[buffer(1)]],
 device const uint* counts [[buffer(2)]],device float* parts [[buffer(3)]],constant uint* p [[buffer(4)]],
 uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    const uint kh=g.x,row=g.y,split=g.z;
    const q4d_walk w=q4d_row(meta,p,row);
    if(split>=w.splits)return;
    const uint first=split*w.span,last=min(first+w.span,w.length),h=tid/8,lane=tid%8;
    device float* corrections=sheet+ulong(p[2])*2*Q4D_TILES*512;
    float maximum=-INFINITY,denominator=0;
    if(counts[row]<=512 && first<last) {
        // One tile ahead: the next tile's score loads overlap this tile's
        // dependent chain. (A whole-split register array spills.)
        float s[4],next[4];
        for(uint i=0;i<4;++i)s[i]=sheet[q4d_tile(row,kh,first/32)*512+h*32+lane+8*i];
        for(uint base=first;base<last;base+=32) {
            if(base+32<last)for(uint i=0;i<4;++i)next[i]=sheet[q4d_tile(row,kh,base/32+1)*512+h*32+lane+8*i];
            float c;q4d_softmax_tile(s,h,lane,base,last,maximum,denominator,c);
            for(uint i=0;i<4;++i)sheet[q4d_tile(row,kh,base/32)*512+h*32+lane+8*i]=s[i];
            if(lane==0)corrections[q4d_tile(row,kh,base/32)*16+h]=c;
            for(uint i=0;i<4;++i)s[i]=next[i];
        }
    }
    if(lane==0 && h<Q4_GQA) {
        ulong dst=q4s_part_base<true>(row,kh*Q4_GQA+h,split,meta,p);
        parts[dst+256]=maximum;parts[dst+257]=counts[row]<=512 ? denominator : NAN;
    }
}

// Grid (kh * 256/ValueWidth, row, split), 128 threads. Rows: V staged
// token-major with 128-bit stores and the untransposed PV descriptor (the
// layout q4b_attention_direct_values proved bit-identical); otherwise the
// original channel-major transposed staging.
template<uint ValueWidth,bool Rows>
inline void q4d_values(device const bfloat* vc,device const uint4* meta,device const uint* pages,
    device const uint* selected,device const uint* counts,device const float* sheet,device float* parts,
    constant uint* p,uint3 g,uint tid,threadgroup bfloat* kv,threadgroup float* prob,threadgroup float* correction) {
    constexpr uint Slices=256/ValueWidth,Loads=32*ValueWidth/1024,Pitch=ValueWidth+8;
    const uint kh=g.x/Slices,value_offset=g.x%Slices*ValueWidth,row=g.y,split=g.z;
    const q4d_walk w=q4d_row(meta,p,row);
    if(split>=w.splits)return;
    const uint first=split*w.span,last=min(first+w.span,w.length);
    device const float* corrections=sheet+ulong(p[2])*2*Q4D_TILES*512;
    auto tp=tensor(prob,extents<int,32,Q4D_ROWS>(),array<int,2>{1,32});
    using Shape=typename metal::conditional<Rows,extents<int,ValueWidth,32>,extents<int,32,ValueWidth>>::type;
    auto tv=tensor(kv,Shape(),array<int,2>{1,int(Rows ? Pitch : 32+1)});
    constexpr auto pvd=matmul2d_descriptor(Q4D_ROWS,ValueWidth,32,false,!Rows);
    matmul2d<pvd,execution_simdgroups<4>> pv;
    auto acc=pv.template get_destination_cooperative_tensor<decltype(tp),decltype(tv),float>();
    for(uint i=0;i<acc.get_capacity();++i)acc[i]=0;
    const bool live=counts[row]<=512 && first<last;
    device const uint* addresses=q4d_addresses(sheet,p)+ulong(row)*Q4D_TILES*32+tid%32;
    // Static register rotation (no runtime-indexed arrays): addresses three
    // tiles ahead, V bits/probabilities/correction two tiles ahead.
    struct Tile { uint4 bits[Loads];float probability[4];float scale; };
    #define Q4D_ADDRESS(base_) ((base_)<last ? addresses[(base_)/32*32] : 0u)
    #define Q4D_FETCH(tile_,base_,physical_lane_) { \
        const uint b_=(base_);const uint lane_=(physical_lane_); \
        for(uint a=0;a<Loads;++a) { \
            const uint i=tid*8+a*1024;const uint physical=simd_shuffle(lane_,i/ValueWidth); \
            tile_.bits[a]=0; \
            if(b_+i/ValueWidth<last)tile_.bits[a]=*reinterpret_cast<device const uint4*>(vc+ulong(physical)*512+kh*256+value_offset+i%ValueWidth); \
        } \
        const ulong t_=q4d_tile(row,kh,b_/32); \
        for(uint k=0;k<4;++k)tile_.probability[k]=sheet[t_*512+tid+128*k]; \
        tile_.scale=tid<16 ? corrections[t_*16+tid] : 0; }
    Tile current,next;
    uint ahead=0;
    if(live) {
        const uint a0=Q4D_ADDRESS(first),a1=Q4D_ADDRESS(first+32);
        ahead=Q4D_ADDRESS(first+64);
        Q4D_FETCH(current,first,a0)
        if(first+32<last)Q4D_FETCH(next,first+32,a1)
    }
    for(uint base=first;base<last && live;base+=32) {
        for(uint a=0;a<Loads;++a) {
            const uint i=tid*8+a*1024;
            if(Rows)*reinterpret_cast<threadgroup uint4*>(kv+i/ValueWidth*Pitch+i%ValueWidth)=current.bits[a];
            else {
                bfloat4 lo=as_type<bfloat4>(current.bits[a].xy),hi=as_type<bfloat4>(current.bits[a].zw);
                for(uint j=0;j<4;++j) {
                    kv[(i%ValueWidth+j)*(32+1)+i/ValueWidth]=lo[j];
                    kv[(i%ValueWidth+4+j)*(32+1)+i/ValueWidth]=hi[j];
                }
            }
        }
        for(uint k=0;k<4;++k)prob[tid+128*k]=current.probability[k];
        if(tid<16)correction[tid]=current.scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        current=next;
        if(base+64<last) {
            const uint lane_address=ahead;
            ahead=Q4D_ADDRESS(base+96);
            Q4D_FETCH(next,base+64,lane_address)
        }
        auto product=pv.template get_destination_cooperative_tensor<decltype(tp),decltype(tv),float>();pv.run(tp,tv,product);
        uint i=0;for(auto it=product.begin();it!=product.end();++it,++i)if(it.is_valid_element()) {
            auto ij=it.get_multidimensional_index();acc[i]=acc[i]*correction[ij[1]]+*it;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #undef Q4D_ADDRESS
    #undef Q4D_FETCH
    for(auto it=acc.begin();it!=acc.end();++it)if(it.is_valid_element()) {
        auto ij=it.get_multidimensional_index();if(ij[1]<Q4_GQA)
            parts[q4s_part_base<true>(row,kh*Q4_GQA+ij[1],split,meta,p)+value_offset+ij[0]]=*it;
    }
}
#define Q4D_VALUES(Name,Width,Rows) \
kernel void Name(device const bfloat* vc [[buffer(0)]],device const uint4* meta [[buffer(1)]], \
 device const uint* pages [[buffer(2)]],device const uint* selected [[buffer(3)]],device const uint* counts [[buffer(4)]], \
 device const float* sheet [[buffer(5)]],device float* parts [[buffer(6)]],constant uint* p [[buffer(7)]], \
 uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) { \
    alignas(16) threadgroup bfloat kv[32*(Width+8)]; \
    threadgroup float prob[512],correction[16]; \
    q4d_values<Width,Rows>(vc,meta,pages,selected,counts,sheet,parts,p,g,tid,kv,prob,correction); }
Q4D_VALUES(q4b_decode_values32,32,false)
Q4D_VALUES(q4b_decode_values64,64,false)
Q4D_VALUES(q4b_decode_values128,128,false)
Q4D_VALUES(q4b_decode_rows32,32,true)
Q4D_VALUES(q4b_decode_rows64,64,true)
Q4D_VALUES(q4b_decode_rows128,128,true)
#undef Q4D_VALUES

// Exact top-512 block selection with q4s_select_radix's result: the same
// 8-bit radix threshold over score bits, the same tie rule (equal scores
// elect lower blocks first), chronological output and fail-closed invalid
// scores. Schedule changes only: scores read once into threadgroup memory
// (up to 4096 blocks), per-SIMD histograms (no 256-way same-bin atomics),
// a parallel bin scan instead of one thread walking 256 bins per pass, and
// contiguous per-thread chunks so compaction needs two scans, not three per
// 256 blocks.
kernel void q4s_select(device const float* scores [[buffer(0)]],device const uint4* meta [[buffer(1)]],
 device uint* selected [[buffer(2)]],device uint* counts [[buffer(3)]],constant uint* p [[buffer(4)]],
 uint row [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    const uint blocks=(meta[row].y+1)/4;
    if(blocks<=512) {
        for(uint i=tid;i<512;i+=256)selected[ulong(row)*512+i]=i<blocks ? i : ~0u;
        if(tid==0)counts[row]=blocks;
        return;
    }
    threadgroup uint cache[4096];
    threadgroup atomic_uint hist[8*256],flag;
    threadgroup uint groups[8],found[2],total;
    const bool cached=blocks<=4096;
    device const float* s=scores+ulong(row)*p[1];
    #define Q4S_BITS(i_) (cached ? cache[i_] : q4s_score_bits(s[i_]))
    if(tid==0)atomic_store_explicit(&flag,0,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool bad=false;
    for(uint i=tid;i<blocks;i+=256) {
        const float v=s[i];
        bad=bad || !isfinite(v) || v<0;
        if(cached)cache[i]=q4s_score_bits(v);
    }
    if(simd_any(bad) && tid%32==0)atomic_store_explicit(&flag,1,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(atomic_load_explicit(&flag,memory_order_relaxed)) {
        for(uint i=tid;i<512;i+=256)selected[ulong(row)*512+i]=~0u;
        if(tid==0)counts[row]=~0u;
        return;
    }
    uint prefix=0,rank=512;
    for(int shift=24;shift>=0;shift-=8) {
        for(uint b=tid;b<8*256;b+=256)atomic_store_explicit(&hist[b],0,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint mask=shift==24 ? 0u : (~0u<<(shift+8));
        for(uint i=tid;i<blocks;i+=256) {
            const uint bits=Q4S_BITS(i);
            if((bits&mask)==prefix)atomic_fetch_add_explicit(&hist[(tid/32)*256+((bits>>shift)&255)],1,memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Thread t owns bin 255-t: an ascending scan over descending bins is
        // the reference's walk from bin 255 down, subtracting each count.
        const uint bin=255-tid;
        uint n=0;
        for(uint k=0;k<8;++k)n+=atomic_load_explicit(&hist[k*256+bin],memory_order_relaxed);
        const uint inclusive=q4s_scan(n,groups,tid),exclusive=inclusive-n;
        if(exclusive<rank && rank<=inclusive){found[0]=prefix|(bin<<shift);found[1]=rank-exclusive;}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix=found[0];rank=found[1];
    }
    // Strictly greater blocks number at most 511; pack them above the ties.
    const uint chunk=(blocks+255)/256,begin=min(tid*chunk,blocks),end=min(begin+chunk,blocks);
    uint high=0,equal=0;
    for(uint i=begin;i<end;++i){const uint bits=Q4S_BITS(i);high+=bits>prefix;equal+=bits==prefix;}
    const uint packed=q4s_scan((high<<20)|equal,groups,tid);
    if(tid==255)total=packed>>20;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint quota=512-total,ties=(packed&0xfffffu)-equal;
    uint keep=0,rank_equal=ties;
    for(uint i=begin;i<end;++i) {
        const uint bits=Q4S_BITS(i);
        if(bits>prefix)++keep;
        else if(bits==prefix && ++rank_equal<=quota)++keep;
    }
    const uint kept=q4s_scan(keep,groups,tid);
    uint out=kept-keep;rank_equal=ties;
    for(uint i=begin;i<end;++i) {
        const uint bits=Q4S_BITS(i);
        bool chosen=bits>prefix;
        if(bits==prefix)chosen=++rank_equal<=quota;
        if(chosen)selected[ulong(row)*512+out++]=i;
    }
    if(tid==255)counts[row]=kept;
    #undef Q4S_BITS
}

