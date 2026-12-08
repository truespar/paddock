#ifdef PADDOCK_QWEN4_MOE
typedef float q4a_partial;
inline float q4a_partial_round(float value) {return value;}
#else
typedef bfloat q4a_partial;
inline float q4a_partial_round(float value) {return mlx_bf(value);}
#endif
// Original compressed-affine kernels. U32 codes, then BF16 scales, then
// BF16 biases; offsets use 64-bit arithmetic (PLE is larger than 4 GiB).
// This file does not alter the dense-Qwen affine/group64 implementation.
inline float mlx_sigmoid_bf(float x);
inline float q4a_bias4(float a,float b,float c,float d) {
    #pragma clang fp reassociate(off)
#ifdef PADDOCK_QWEN4_MOE
    // Current MLX contracts the affine bias input subtotal in F32.
    // Keep the older Flash Next arithmetic profile independent.
    return ((a+b)+c)+d;
#else
    return mlx_bf(mlx_bf(mlx_bf(a+b)+c)+d);
#endif
}
kernel void q4a_small(device const bfloat* x [[buffer(0)]],device float* y [[buffer(1)]],
    constant uint* p [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    if(i<p[0]) {float v=float(x[i]);y[i]=p[1]==1 ? -exp(v) : p[1]==2 ? 1.0f+v : v;}
}
template<uint Bits,uint Group>
inline float q4a_value_t(device const uchar* w,uint K,uint N,ulong i) {
    constexpr uint pack=32/Bits;
    uint code=(reinterpret_cast<device const uint*>(w)[i/pack]>>((i%pack)*Bits))&((1u<<Bits)-1);
    device const bfloat* s=reinterpret_cast<device const bfloat*>(w+ulong(K)*N*Bits/8);
    return float(code)*float(s[i/Group])+float(s[ulong(K)*N/Group+i/Group]);
}
inline float q4a_value(device const uchar* w,uint K,uint N,ulong i,uint bits,uint group) {
    // Both supported layouts must specialize division/modulo at compile
    // time. Runtime 64-bit division in every decoded value is prohibitive.
    return bits==4 ? q4a_value_t<4,Q4_GROUP>(w,K,N,i) : q4a_value_t<8,64>(w,K,N,i);
}
kernel void q4a_gather(device const uchar* w [[buffer(0)]],device const uint* ids [[buffer(1)]],
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    if(i>=p[0]*p[2])return;
    uint row=ids[i/p[0]];
    y[i]=row<p[1] ? mlx_bf(q4a_value(w,p[0],p[1],ulong(row)*p[0]+i%p[0],p[3],p[4])) : NAN;
}

// Four outputs share a SIMD's activation loads. BF16 bias subtotals are
// observable in MLX's singleton affine contraction; retain that boundary.
template<uint bits,uint group,uint step,uint Outputs=4,uint Post=0,typename T=float>
inline void q4a_vector_step(device const uchar* w,device const T* x,device float* y,
    uint K,uint totalN,uint N,uint col,uint lane,ulong expert,threadgroup float* tile=nullptr) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    if(col>=N)return; // uniform within a SIMD; no workgroup barriers here
    float sums[Outputs];for(uint c=0;c<Outputs;++c)sums[c]=0;
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(K)*totalN*bits/8);
    device const bfloat* biases=scales+ulong(K)*totalN/group;
    for(uint k=lane*step;k<K;k+=32*step) {
        // Compile-time step keeps activations in registers and lets the
        // compiler unroll the packed-word contractions. Runtime-sized local
        // array indexing was still present after specializing quant layout.
        float a[step];float bias_sum=0;
        #pragma unroll
        for(uint j=0;j<step;j+=4) {
            // Loader guarantees K is group-aligned, and step divides the
            // group. Every lane's visited step is complete, with no K tail.
            float4 av=float4(*reinterpret_cast<device const vec<T,4>*>(x+k+j));
            a[j]=av.x;a[j+1]=av.y;a[j+2]=av.z;a[j+3]=av.w;
            if(bits==4) {
                bias_sum+=q4a_bias4(a[j],a[j+1],a[j+2],a[j+3]);
                // Compensate fixed nibble positions once per shared input,
                // leaving weight decoding as masks, without per-code shifts.
                a[j+1]*=0.0625f;a[j+2]*=0.00390625f;a[j+3]*=0.000244140625f;
            }
            else {for(uint t=0;t<4;++t)bias_sum+=a[j+t];}
        }
        #pragma unroll
        for(uint c=0;c<Outputs;++c) {
            if(col+c>=N)continue;
            ulong first=(expert*N+col+c)*K+k;float dot=0;
            #pragma unroll
            for(uint j=0;j<step;j+=4) {
                float sub=0;
                if(bits==4) {
                    // One aligned packed load per four codes, not four
                    // independently addressed U32 loads and 64-bit indices.
                    uint codes=reinterpret_cast<device const ushort*>(w)[(first+j)/4];
                    sub=float(codes&15)*a[j];
                    sub+=float(codes&0x00f0)*a[j+1];
                    sub+=float(codes&0x0f00)*a[j+2];
                    sub+=float(codes&0xf000)*a[j+3];
                } else {
                    uint codes=reinterpret_cast<device const uint*>(w)[(first+j)/4];
                    dot+=float(codes&255)*a[j];
                    dot+=float((codes>>8)&255)*a[j+1];
                    dot+=float((codes>>16)&255)*a[j+2];
                    dot+=float(codes>>24)*a[j+3];
                }
                if(bits==4)dot+=sub;
            }
            // The affine group contracts scale*dot + bias*xsum, but adding
            // that group to the running accumulator is a separate rounding.
            // Leaving both implicit let tail-check removal move the FMA
            // boundary and change whole-model choices. Keep it explicit.
            float term=fma(dot,float(scales[first/group]),bias_sum*float(biases[first/group]));
            sums[c]+=term;
        }
    }
    for(uint c=0;c<Outputs;++c) {
        float sum=simd_sum(sums[c]);
        if(lane==0 && col+c<N) {
            float value=mlx_bf(sum);
            if(Post==1) {value=mlx_bf(value*0.25f);value=mlx_bf(value*mlx_sigmoid_bf(value));}
            if(Post==2)value=mlx_bf(2.0f*mlx_sigmoid_bf(mlx_bf(value*0.25f)));
            y[col+c]=value;
            if(Post==3)tile[c]=value;
        }
    }
}
template<uint bits,uint group>
inline void q4a_vector(device const uchar* w,device const float* x,device float* y,
    uint K,uint totalN,uint N,uint col,uint lane,ulong expert) {
    constexpr uint pack=32/bits;
    if(K%(pack*64)==0 && N>=8 && N%8==0)
        q4a_vector_step<bits,group,pack*2>(w,x,y,K,totalN,N,col,lane,expert);
    else q4a_vector_step<bits,group,pack>(w,x,y,K,totalN,N,col,lane,expert);
}
// Small-batch arithmetic uses affine F32 decoded values, not the singleton
// bias contraction or BF16 tile staging. Eight lanes reduce independent
// quantization groups. Activation values are already BF16 in F32 storage.
kernel void q4a_wide(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    #pragma clang fp reassociate(off)
    x+=ulong(p[6])*p[0];y+=ulong(p[6])*p[1];
    uint n=g.x*8+tid/8,lane=tid%8;if(n>=p[1])return;
    float sum=0;
    for(uint base=lane*p[4];base<p[0];base+=8*p[4])for(uint j=0;j<p[4];j+=8) {
        float sub=0;
        for(uint t=0;t<8;++t)sub+=x[ulong(g.y)*p[0]+base+j+t]*q4a_value(w,p[0],p[1],ulong(n)*p[0]+base+j+t,p[3],p[4]);
        sum+=sub;
    }
    sum=kquant_sum<8>(sum);if(lane==0)y[ulong(g.y)*p[1]+n]=mlx_bf(sum);
}
// Keep the small-prompt eight-lane contraction, but specialize the packed
// format and hoist its group scale/bias. The generic entry above stays an
// independent oracle: no BF16 weight staging or singleton bias sums here.
template<uint Bits,uint Group>
inline void q4a_wide_packed(device const uchar* w,device const float* x,device float* y,
    constant uint* p,uint2 g,uint tid) {
    #pragma clang fp reassociate(off)
    constexpr uint Pack=32/Bits,Mask=(1u<<Bits)-1;
    uint K=p[0],N=p[1],n=g.x*8+tid/8,lane=tid%8;
    if(n>=N)return;
    x+=ulong(p[6]+g.y)*K;y+=ulong(p[6]+g.y)*N;
    device const uint* codes=reinterpret_cast<device const uint*>(w);
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(K)*N*Bits/8);
    float sum=0;
    for(uint base=lane*Group;base<K;base+=8*Group) {
        ulong first=ulong(n)*K+base;
        float scale=float(scales[first/Group]),bias=float(scales[ulong(K)*N/Group+first/Group]);
        #pragma unroll
        for(uint j=0;j<Group;j+=8) {
            float sub=0;
            #pragma unroll
            for(uint t=0;t<8;++t) {
                uint code=(codes[(first+j+t)/Pack]>>(((j+t)%Pack)*Bits))&Mask;
                float value=float(code)*scale+bias;
                sub+=x[base+j+t]*value;
            }
            sum+=sub;
        }
    }
    sum=kquant_sum<8>(sum);if(lane==0)y[n]=mlx_bf(sum);
}
#define Q4A_WIDE_PACKED(Name,Bits,Group) \
kernel void Name(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]], \
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) { \
    q4a_wide_packed<Bits,Group>(w,x,y,p,g,tid); \
}
Q4A_WIDE_PACKED(q4a_wide4_packed,4,Q4_GROUP)
Q4A_WIDE_PACKED(q4a_wide8_packed,8,64)
#undef Q4A_WIDE_PACKED
// Multiple rows reuse the same F32 affine value without sharing reductions.
// Each row retains its eight-term subtotals, group walk and eight-lane sum.
template<uint Bits,uint Group,uint Rows>
inline void q4a_wide_rows(device const uchar* w,device const float* x,device float* y,
    constant uint* p,uint2 g,uint tid) {
    #pragma clang fp reassociate(off)
    constexpr uint Pack=32/Bits,Mask=(1u<<Bits)-1;
    uint K=p[0],N=p[1],n=g.x*8+tid/8,lane=tid%8,row=g.y*Rows;
    if(n>=N)return;
    x+=ulong(p[6]+row)*K;y+=ulong(p[6]+row)*N;
    device const uint* codes=reinterpret_cast<device const uint*>(w);
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(K)*N*Bits/8);
    float sums[Rows];for(uint r=0;r<Rows;++r)sums[r]=0;
    for(uint base=lane*Group;base<K;base+=8*Group) {
        ulong first=ulong(n)*K+base;
        float scale=float(scales[first/Group]),bias=float(scales[ulong(K)*N/Group+first/Group]);
        #pragma unroll
        for(uint j=0;j<Group;j+=8) {
            float sub[Rows];for(uint r=0;r<Rows;++r)sub[r]=0;
            #pragma unroll
            for(uint t=0;t<8;++t) {
                uint code=(codes[(first+j+t)/Pack]>>(((j+t)%Pack)*Bits))&Mask;
                float value=float(code)*scale+bias;
                #pragma unroll
                for(uint r=0;r<Rows;++r)sub[r]+=x[ulong(r)*K+base+j+t]*value;
            }
            #pragma unroll
            for(uint r=0;r<Rows;++r)sums[r]+=sub[r];
        }
    }
    #pragma unroll
    for(uint r=0;r<Rows;++r) {
        float sum=kquant_sum<8>(sums[r]);
        if(lane==0 && row+r<p[2])y[ulong(r)*N+n]=mlx_bf(sum);
    }
}
#define Q4A_WIDE_ROWS(Name,Bits,Group,Rows) \
kernel void Name(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]], \
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) { \
    if((g.y+1)*Rows<=p[2])q4a_wide_rows<Bits,Group,Rows>(w,x,y,p,g,tid); \
    else for(uint r=g.y*Rows;r<p[2];++r)q4a_wide_packed<Bits,Group>(w,x,y,p,uint2(g.x,r),tid); \
}
Q4A_WIDE_ROWS(q4a_wide4_rows2,4,Q4_GROUP,2)
Q4A_WIDE_ROWS(q4a_wide4_rows4,4,Q4_GROUP,4)
Q4A_WIDE_ROWS(q4a_wide8_rows2,8,64,2)
Q4A_WIDE_ROWS(q4a_wide8_rows4,8,64,4)
#undef Q4A_WIDE_ROWS
kernel void q4a_mv(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    x+=ulong(p[6])*p[0];y+=ulong(p[6])*p[1];
    if(p[3]==4)q4a_vector<4,Q4_GROUP>(w,x+ulong(g.y)*p[0],y+ulong(g.y)*p[1],p[0],p[1],p[1],g.x*16+tid/32*4,tid%32,0);
    else q4a_vector<8,64>(w,x+ulong(g.y)*p[0],y+ulong(g.y)*p[1],p[0],p[1],p[1],g.x*16+tid/32*4,tid%32,0);
}
// Separate pipeline entries also specialize register allocation and remove
// uniform 4/8-bit and step branches from the hot decode program.
#define Q4A_MV_ENTRY(Name,Bits,Group,Step) \
kernel void Name(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]], \
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) { \
    x+=ulong(p[6])*p[0];y+=ulong(p[6])*p[1]; \
    q4a_vector_step<Bits,Group,Step>(w,x+ulong(g.y)*p[0],y+ulong(g.y)*p[1], \
        p[0],p[1],p[1],g.x*16+tid/32*4,tid%32,0); \
}
Q4A_MV_ENTRY(q4a_mv4,4,Q4_GROUP,8)
Q4A_MV_ENTRY(q4a_mv4_fast,4,Q4_GROUP,16)
Q4A_MV_ENTRY(q4a_mv8,8,64,4)
Q4A_MV_ENTRY(q4a_mv8_fast,8,64,8)
#undef Q4A_MV_ENTRY

// Reuse compressed weights across independent decode rows, retaining each
// lane's singleton walk and rounding. No batch-dependent tensor reduction.
template<uint Rows>
inline void q4a_decode_reuse(device const uchar* w,device const float* x,device float* y,
    constant uint* p,uint2 g,uint tid) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    const uint K=p[0],N=p[1],lane=tid%32,col=g.x*8+(tid/32)*2,row=g.y*Rows;
    if(col>=N)return;
    x+=ulong(p[6]+row)*K;y+=ulong(p[6]+row)*N;
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(K)*N/2);
    device const bfloat* biases=scales+ulong(K)*N/Q4_GROUP;
    float sums[Rows][2]={};
    for(uint k=lane*16;k<K;k+=512) {
        float a[Rows][16],bs[Rows]={};
        #pragma unroll
        for(uint r=0;r<Rows;++r) {
            #pragma unroll
            for(uint j=0;j<16;j+=4) {
                float4 v=row+r<p[2] ? *reinterpret_cast<device const float4*>(x+ulong(r)*K+k+j) : float4(0);
                bs[r]+=q4a_bias4(v.x,v.y,v.z,v.w);
                a[r][j]=v.x;a[r][j+1]=v.y*0.0625f;a[r][j+2]=v.z*0.00390625f;a[r][j+3]=v.w*0.000244140625f;
            }
        }
        #pragma unroll
        for(uint c=0;c<2;++c) {
            if(col+c>=N)continue;
            const ulong first=ulong(col+c)*K+k;
            float dot[Rows]={};
            #pragma unroll
            for(uint j=0;j<16;j+=4) {
                const uint codes=reinterpret_cast<device const ushort*>(w)[(first+j)/4];
                #pragma unroll
                for(uint r=0;r<Rows;++r) {
                    float sub=float(codes&15)*a[r][j];
                    sub+=float(codes&0xf0)*a[r][j+1];
                    sub+=float(codes&0xf00)*a[r][j+2];
                    sub+=float(codes&0xf000)*a[r][j+3];
                    dot[r]+=sub;
                }
            }
            const float scale=float(scales[first/Q4_GROUP]),bias=float(biases[first/Q4_GROUP]);
            #pragma unroll
            for(uint r=0;r<Rows;++r)sums[r][c]+=fma(dot[r],scale,bs[r]*bias);
        }
    }
    #pragma unroll
    for(uint r=0;r<Rows;++r) {
        #pragma unroll
        for(uint c=0;c<2;++c) {
            float value=simd_sum(sums[r][c]);
            if(lane==0 && row+r<p[2] && col+c<N)y[ulong(r)*N+col+c]=mlx_bf(value);
        }
    }
}
#define Q4A_DECODE_REUSE(Name,Rows) \
kernel void Name(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],device float* y [[buffer(2)]], \
    constant uint* p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) { \
    q4a_decode_reuse<Rows>(w,x,y,p,g,tid); }
Q4A_DECODE_REUSE(q4a_mv4_fast_rows2,2)
Q4A_DECODE_REUSE(q4a_mv4_fast_rows4,4)
#undef Q4A_DECODE_REUSE

// HC's four-wide injection otherwise activates only one SIMD, serializing
// four outputs over a 10K-wide input. Give each output its own SIMD without
// changing any lane's K order or its final reduction.
kernel void q4a_mv4_narrow(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    x+=ulong(p[6])*p[0];y+=ulong(p[6])*p[1];
    q4a_vector_step<4,Q4_GROUP,8,1>(w,x+ulong(g.y)*p[0],y+ulong(g.y)*p[1],
        p[0],p[1],p[1],g.x*4+tid/32,tid%32,0);
}
// q4a_mv4_narrow on BF16 rows (the prefill HC norm, q4b_norm_bf): the same
// values, so the same arithmetic, from half the bytes.
kernel void q4a_mv4_narrow_bf(device const uchar* w [[buffer(0)]],device const bfloat* x [[buffer(1)]],
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    x+=ulong(p[6])*p[0];y+=ulong(p[6])*p[1];
    q4a_vector_step<4,Q4_GROUP,8,1>(w,x+ulong(g.y)*p[0],y+ulong(g.y)*p[1],
        p[0],p[1],p[1],g.x*4+tid/32,tid%32,0);
}
// The 320-wide HC down projection has too few 16-column workgroups to
// occupy M5 Max. Two SIMDs per group double independent scheduling units.
kernel void q4a_mv4_fast2(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    x+=ulong(p[6])*p[0];y+=ulong(p[6])*p[1];
    q4a_vector_step<4,Q4_GROUP,16>(w,x+ulong(g.y)*p[0],y+ulong(g.y)*p[1],
        p[0],p[1],p[1],g.x*8+tid/32*4,tid%32,0);
}
// Join launches, not reductions: HC down retains its 16-wide lane walk,
// and each of the four injection outputs retains its 8-wide lane walk.
// The post-ops have the same explicit BF16 boundaries as their old kernels.
kernel void q4a_hc_down_vector(device const uchar* down [[buffer(0)]],device const uchar* inject [[buffer(1)]],
    device const float* x [[buffer(2)]],device float* low [[buffer(3)]],device float* gain [[buffer(4)]],
    constant uint* p [[buffer(5)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    x+=ulong(g.y)*Q4_WIDE;
#ifdef PADDOCK_QWEN4_MOE
    if(g.x<Q4_LOW)q4a_vector_step<4,Q4_GROUP,16,1,1>(down,x,low+ulong(g.y)*Q4_LOW,Q4_WIDE,Q4_LOW,Q4_LOW,g.x,tid%32,0);
    else q4a_vector_step<4,Q4_GROUP,8,1,2>(inject,x,gain+ulong(g.y)*4,Q4_WIDE,4,4,g.x-Q4_LOW,tid%32,0);
#else
    if(g.x<Q4_LOW/8)q4a_vector_step<4,Q4_GROUP,16,4,1>(down,x,low+ulong(g.y)*Q4_LOW,Q4_WIDE,Q4_LOW,Q4_LOW,g.x*8+tid/32*4,tid%32,0);
    else q4a_vector_step<4,Q4_GROUP,8,1,2>(inject,x,gain+ulong(g.y)*4,Q4_WIDE,4,4,(g.x-Q4_LOW/8)*2+tid/32,tid%32,0);
#endif
}
// Compute independent affine terms cooperatively, then replay each original
// lane's additions in order. This shortens packed-load/unpack dependency chains
// without a split-K reassociation or an extra device dispatch. The scratch is
// private to one output and never escapes the threadgroup.
template<uint Step,uint Post>
inline void q4a_hc_cooperative(device const uchar* w,device const float* x,
    device float* y,uint N,uint col,uint tid,threadgroup float* terms) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    constexpr uint Iterations=Q4_WIDE/(32*Step);
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(Q4_WIDE)*N/2);
    device const bfloat* biases=scales+ulong(Q4_WIDE)*N/Q4_GROUP;
    for(uint k=tid*Step;k<Q4_WIDE;k+=128*Step) {
        float dot=0,bias=0;
        ulong first=ulong(col)*Q4_WIDE+k;
        #pragma unroll
        for(uint j=0;j<Step;j+=4) {
            float4 a=*reinterpret_cast<device const float4*>(x+k+j);
            bias+=q4a_bias4(a.x,a.y,a.z,a.w);
            a.y*=0.0625f;a.z*=0.00390625f;a.w*=0.000244140625f;
            uint codes=reinterpret_cast<device const ushort*>(w)[(first+j)/4];
            float sub=float(codes&15)*a.x;
            sub+=float(codes&0x00f0)*a.y;sub+=float(codes&0x0f00)*a.z;sub+=float(codes&0xf000)*a.w;
            dot+=sub;
        }
        terms[k/Step]=fma(dot,float(scales[first/Q4_GROUP]),bias*float(biases[first/Q4_GROUP]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<32) {
        float sum=0;
        for(uint i=0;i<Iterations;++i)sum+=terms[i*32+tid];
        sum=simd_sum(sum);
        if(tid==0) {
            float value=mlx_bf(sum);
            if(Post==1) {value=mlx_bf(value*0.25f);value=mlx_bf(value*mlx_sigmoid_bf(value));}
            else value=mlx_bf(2.0f*mlx_sigmoid_bf(mlx_bf(value*0.25f)));
            y[col]=value;
        }
    }
}
kernel void q4a_hc_down_cooperative(device const uchar* down [[buffer(0)]],device const uchar* inject [[buffer(1)]],
    device const float* x [[buffer(2)]],device float* low [[buffer(3)]],device float* gain [[buffer(4)]],
    constant uint* p [[buffer(5)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float terms[Q4_WIDE/8];
    x+=ulong(g.y)*Q4_WIDE;
    if(g.x<Q4_LOW)q4a_hc_cooperative<16,1>(down,x,low+ulong(g.y)*Q4_LOW,Q4_LOW,g.x,tid,terms);
    else q4a_hc_cooperative<8,2>(inject,x,gain+ulong(g.y)*4,4,g.x-Q4_LOW,tid,terms);
}
// Four SIMDs own the same four coordinates in the four residual streams.
// Preserve each up projection, then fold its rounded gate in stream order.
// Keep the full gate plane for traces; the consumer reads the on-chip copy.
template<bool Early>
inline void q4a_hc_up_mix_vector_body(device const uchar* w,device const float* low,
    device const float* norm,device float* gate,device float* mixed,uint2 g,uint tid,threadgroup float* tile) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    uint sg=tid/32;
    // Early: the four norm values are loaded before the up projection, so
    // the mix does not wait on a second device round trip.
    float nv[4]={0,0,0,0};
    if(Early && tid<4) {
        #pragma unroll
        for(uint s=0;s<4;++s)nv[s]=norm[ulong(g.y)*Q4_WIDE+s*Q4_WIDTH+g.x*4+tid];
    }
    q4a_vector_step<4,Q4_GROUP,8,4,3>(w,low+ulong(g.y)*Q4_LOW,gate+ulong(g.y)*Q4_WIDE,
        Q4_LOW,Q4_WIDE,Q4_WIDE,sg*Q4_WIDTH+g.x*4,tid%32,0,tile+sg*4);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<4) {
        uint d=g.x*4+tid;float sum=0;
        for(uint s=0;s<4;++s) {
            const float n=Early ? nv[s] : norm[ulong(g.y)*Q4_WIDE+s*Q4_WIDTH+d];
            sum=mlx_bf(sum+mlx_bf(n*mlx_sigmoid_bf(tile[s*4+tid])));
        }
        mixed[ulong(g.y)*Q4_WIDTH+d]=mlx_bf(sum*0.25f);
    }
}
#define Q4A_HC_UP_MIX_VECTOR(Name,Early) \
kernel void Name(device const uchar* w [[buffer(0)]],device const float* low [[buffer(1)]], \
    device const float* norm [[buffer(2)]],device float* gate [[buffer(3)]],device float* mixed [[buffer(4)]], \
    constant uint* p [[buffer(5)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float tile[16]; \
    q4a_hc_up_mix_vector_body<Early>(w,low,norm,gate,mixed,g,tid,tile); \
}
Q4A_HC_UP_MIX_VECTOR(q4a_hc_up_mix_vector,false)
Q4A_HC_UP_MIX_VECTOR(q4a_hc_up_mix_vector_early,true)
#undef Q4A_HC_UP_MIX_VECTOR
// q4a_hc_up_mix_vector_early for up to four decode rows per threadgroup:
// SIMD s (stream s) loads its four up columns' codes, scales and biases once
// and applies them to every row's own low vector - per row exactly the
// q4a_vector_step<4,Q4_GROUP,8,4,3> terms (one k step: K = 8*32), simd_sum
// and BF16 gate, then the same stream-order mix. p = rows (1..4).
// C up columns per SIMD (4: one SIMD a stream, 128 threads; 2 and 1 split
// the stream's four columns over 2 or 4 SIMDs, 256 or 512 threads). A
// column's lane terms, simd_sum and BF16 gate do not depend on which SIMD
// computes it, and no column's codes are decoded twice.
template<uint C>
inline void q4a_hc_up_mix_rows_body(device const uchar* w,device const float* low,
    device const float* norm,device float* gate,device float* mixed,
    constant uint* p,uint2 g,uint tid,threadgroup float (*tile)[16]) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    constexpr uint R=4,Split=4/C;
#ifdef PADDOCK_QWEN4_MOE // one k step per lane needs Q4_LOW = 256 (Qwen4 only)
    static_assert(Q4_LOW==8*32,"one k step per lane");
    const uint rows=p[0],sg=tid/32,lane=tid%32,s=sg/Split,first_c=(sg%Split)*C,col=s*Q4_WIDTH+g.x*4+first_c;
    float nv[4]={0,0,0,0};
    if(tid<4*rows) {
        #pragma unroll
        for(uint t=0;t<4;++t)nv[t]=norm[ulong(tid/4)*Q4_WIDE+t*Q4_WIDTH+g.x*4+tid%4];
    }
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(Q4_LOW)*Q4_WIDE/2);
    device const bfloat* biases=scales+ulong(Q4_LOW)*Q4_WIDE/Q4_GROUP;
    const uint k=lane*8;
    float a[R][8],bias_sum[R],sums[R][C];
    #pragma unroll
    for(uint r=0;r<R;++r) {
        bias_sum[r]=0;
        #pragma unroll
        for(uint c=0;c<C;++c)sums[r][c]=0;
        if(r<rows) {
            #pragma unroll
            for(uint j=0;j<8;j+=4) {
                float4 av=*reinterpret_cast<device const float4*>(low+ulong(r)*Q4_LOW+k+j);
                a[r][j]=av.x;a[r][j+1]=av.y;a[r][j+2]=av.z;a[r][j+3]=av.w;
                bias_sum[r]+=q4a_bias4(a[r][j],a[r][j+1],a[r][j+2],a[r][j+3]);
                a[r][j+1]*=0.0625f;a[r][j+2]*=0.00390625f;a[r][j+3]*=0.000244140625f;
            }
        }
    }
    #pragma unroll
    for(uint c=0;c<C;++c) {
        const ulong first=ulong(col+c)*Q4_LOW+k;
        const uint c0=reinterpret_cast<device const ushort*>(w)[first/4];
        const uint c1=reinterpret_cast<device const ushort*>(w)[(first+4)/4];
        const float sc=float(scales[first/Q4_GROUP]),bi=float(biases[first/Q4_GROUP]);
        #pragma unroll
        for(uint r=0;r<R;++r) {
            if(r>=rows)continue;
            float dot=0;
            float sub=float(c0&15)*a[r][0];
            sub+=float(c0&0x00f0)*a[r][1];sub+=float(c0&0x0f00)*a[r][2];sub+=float(c0&0xf000)*a[r][3];
            dot+=sub;
            sub=float(c1&15)*a[r][4];
            sub+=float(c1&0x00f0)*a[r][5];sub+=float(c1&0x0f00)*a[r][6];sub+=float(c1&0xf000)*a[r][7];
            dot+=sub;
            sums[r][c]+=fma(dot,sc,bias_sum[r]*bi);
        }
    }
    #pragma unroll
    for(uint r=0;r<R;++r) {
        if(r>=rows)continue;
        #pragma unroll
        for(uint c=0;c<C;++c) {
            const float sum=simd_sum(sums[r][c]);
            if(lane==0) {
                const float value=mlx_bf(sum);
                gate[ulong(r)*Q4_WIDE+col+c]=value;
                tile[r][s*4+first_c+c]=value;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<4*rows) {
        const uint r=tid/4,d=g.x*4+tid%4;float sum=0;
        for(uint t=0;t<4;++t)sum=mlx_bf(sum+mlx_bf(nv[t]*mlx_sigmoid_bf(tile[r][t*4+tid%4])));
        mixed[ulong(r)*Q4_WIDTH+d]=mlx_bf(sum*0.25f);
    }
#endif
}
#define Q4A_HC_UP_MIX_ROWS(Name,C) \
kernel void Name(device const uchar* w [[buffer(0)]],device const float* low [[buffer(1)]], \
    device const float* norm [[buffer(2)]],device float* gate [[buffer(3)]],device float* mixed [[buffer(4)]], \
    constant uint* p [[buffer(5)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float tile[4][16]; \
    q4a_hc_up_mix_rows_body<C>(w,low,norm,gate,mixed,p,g,tid,tile); \
}
Q4A_HC_UP_MIX_ROWS(q4a_hc_up_mix_rows,4)
Q4A_HC_UP_MIX_ROWS(q4a_hc_up_mix_rows_c2,2)
Q4A_HC_UP_MIX_ROWS(q4a_hc_up_mix_rows_c1,1)
#undef Q4A_HC_UP_MIX_ROWS
kernel void q4a_expert_mv(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uint* ids [[buffer(2)]],device float* y [[buffer(3)]],constant uint* p [[buffer(4)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    uint expert=ids[g.y];if(expert>=p[4])return;
    q4a_vector<4,Q4_GROUP>(w,x+ulong(p[3] ? g.y : g.y/Q4_ACTIVE)*p[0],y+ulong(g.y)*p[1],
        p[0],p[1]*p[4],p[1],g.x*16+tid/32*4,tid%32,expert);
}

// Singleton affine contracts, including the BF16 bias subtotals, are the
// same as q4a_vector_step<4,Q4_GROUP,16>. Share activation loads across gate/up
// and consume their rounded results immediately. Each group owns one routed
// or shared expert; routing order and the later weighted fold are unchanged.
template<uint Columns>
inline void q4a_expert_gate_up_body(device const uchar* gw,device const uchar* uw,
    device const uchar* sgw,device const uchar* suw,device const float* x,
    device const uint* ids,device float* act,device float* shared_act,constant uint* p,
    uint2 g,uint tid,uint threads) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    uint K=p[0],N=p[1],E=p[3],row=g.y/(Q4_ACTIVE+1),slot=g.y%(Q4_ACTIVE+1),lane=tid%32;
    uint col=g.x*(threads/32*Columns)+tid/32*Columns;
    if(col>=N || row>=p[2])return;
    bool shared=slot==Q4_ACTIVE;uint expert=shared ? 0 : ids[row*Q4_ACTIVE+slot];
    if(!shared && expert>=E)return;
    device const uchar* weights[2]={shared ? sgw : gw,shared ? suw : uw};
    ulong totalN=shared ? N : ulong(N)*E;
    device const bfloat* scales[2]={reinterpret_cast<device const bfloat*>(weights[0]+ulong(K)*totalN/2),
                                  reinterpret_cast<device const bfloat*>(weights[1]+ulong(K)*totalN/2)};
    float sums[2][Columns]={};
    x+=ulong(row)*K;
    for(uint k=lane*16;k<K;k+=512) {
        float a[16];float bias_sum=0;
        #pragma unroll
        for(uint j=0;j<16;j+=4) {
            float4 av=*reinterpret_cast<device const float4*>(x+k+j);
            a[j]=av.x;a[j+1]=av.y;a[j+2]=av.z;a[j+3]=av.w;
            bias_sum+=q4a_bias4(a[j],a[j+1],a[j+2],a[j+3]);
            a[j+1]*=0.0625f;a[j+2]*=0.00390625f;a[j+3]*=0.000244140625f;
        }
        #pragma unroll
        for(uint plane=0;plane<2;++plane) {
            #pragma unroll
            for(uint c=0;c<Columns;++c) {
                if(col+c>=N)continue;
                ulong first=(ulong(expert)*N+col+c)*K+k;float dot=0;
                #pragma unroll
                for(uint j=0;j<16;j+=4) {
                    uint codes=reinterpret_cast<device const ushort*>(weights[plane])[(first+j)/4];
                    float sub=float(codes&15)*a[j];
                    sub+=float(codes&0x00f0)*a[j+1];sub+=float(codes&0x0f00)*a[j+2];sub+=float(codes&0xf000)*a[j+3];
                    dot+=sub;
                }
                float term=fma(dot,float(scales[plane][first/Q4_GROUP]),bias_sum*float(scales[plane][ulong(K)*totalN/Q4_GROUP+first/Q4_GROUP]));
                sums[plane][c]+=term;
            }
        }
    }
    device float* out=shared ? shared_act+ulong(row)*N : act+ulong(row*Q4_ACTIVE+slot)*N;
    for(uint c=0;c<Columns;++c) {
        float gate=mlx_bf(simd_sum(sums[0][c])),up=mlx_bf(simd_sum(sums[1][c]));
        if(lane==0 && col+c<N)out[col+c]=mlx_bf(mlx_bf(gate*mlx_sigmoid_bf(gate))*up);
    }
}
kernel void q4a_expert_gate_up_vector(device const uchar* gw [[buffer(0)]],device const uchar* uw [[buffer(1)]],
    device const uchar* sgw [[buffer(2)]],device const uchar* suw [[buffer(3)]],
    device const float* x [[buffer(4)]],device const uint* ids [[buffer(5)]],
    device float* act [[buffer(6)]],device float* shared_act [[buffer(7)]],constant uint* p [[buffer(8)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
    uint2 nt [[threads_per_threadgroup]]) {
    q4a_expert_gate_up_body<4>(gw,uw,sgw,suw,x,ids,act,shared_act,p,g,tid,nt.x);
}

// Pair equal expert IDs without changing route order or any row's reduction.
// The odd occurrence is written by its even predecessor. A SIMD scans at
// most 80 IDs; shared-expert rows pair directly. No host route readback,
// expanded weights or permutation/output workspace is required.
template<uint Columns,bool Ordered=false>
inline void q4a_expert_gate_up_pair_body(device const uchar* gw,device const uchar* uw,
    device const uchar* sgw,device const uchar* suw,device const float* x,
    device const uint* ids,device float* act,device float* shared_act,
    constant uint* p,uint2 g,uint tid,uint threads,device const uint* order) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    uint ordered_partner=UINT_MAX;
    if(Ordered) {
        uint at=(g.y*4+g.x%4)*2;
        if(at>=p[2]*Q4_ACTIVE)return;
        uint first=order[at],second=at+1<p[2]*Q4_ACTIVE ? order[at+1] : UINT_MAX;
        g.x/=4;
        bool valid_first=first<p[2]*Q4_ACTIVE && ids[first]<p[3];
        bool valid_second=second<p[2]*Q4_ACTIVE && ids[second]<p[3];
        if(!valid_first || !valid_second || ids[first]!=ids[second]) {
            if(valid_first)q4a_expert_gate_up_body<Columns>(gw,uw,sgw,suw,x,ids,act,shared_act,p,
                uint2(g.x,first/Q4_ACTIVE*(Q4_ACTIVE+1)+first%Q4_ACTIVE),tid,threads);
            if(valid_second)q4a_expert_gate_up_body<Columns>(gw,uw,sgw,suw,x,ids,act,shared_act,p,
                uint2(g.x,second/Q4_ACTIVE*(Q4_ACTIVE+1)+second%Q4_ACTIVE),tid,threads);
            return;
        }
        g.y=first/Q4_ACTIVE*(Q4_ACTIVE+1)+first%Q4_ACTIVE;
        ordered_partner=second;
    }
    uint K=p[0],N=p[1],E=p[3],row=g.y/(Q4_ACTIVE+1),slot=g.y%(Q4_ACTIVE+1),lane=tid%32;
    uint col=g.x*(threads/32*Columns)+tid/32*Columns;
    if(col>=N || row>=p[2])return;
    bool shared=slot==Q4_ACTIVE;uint entry=row*Q4_ACTIVE+slot,expert=shared ? 0 : ids[entry];
    if(!shared && expert>=E)return;
    uint partner=UINT_MAX,rank=0;
    if(Ordered) {
        partner=ordered_partner;
    } else if(shared) {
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
    bool paired=partner!=UINT_MAX;
    if(!paired) {
        q4a_expert_gate_up_body<Columns>(gw,uw,sgw,suw,x,ids,act,shared_act,p,g,tid,threads);
        return;
    }
    uint other=paired ? (shared ? partner : partner/Q4_ACTIVE) : row;
    device const uchar* weights[2]={shared ? sgw : gw,shared ? suw : uw};
    ulong totalN=shared ? N : ulong(N)*E;
    device const bfloat* scales[2]={reinterpret_cast<device const bfloat*>(weights[0]+ulong(K)*totalN/2),
                                  reinterpret_cast<device const bfloat*>(weights[1]+ulong(K)*totalN/2)};
    float sums[2][2][Columns]={};
    for(uint k=lane*16;k<K;k+=512) {
        float a[2][16],bias_sum[2]={0,0};
        #pragma unroll
        for(uint r=0;r<2;++r) {
            device const float* xr=x+ulong(r==0 ? row : other)*K+k;
            #pragma unroll
            for(uint j=0;j<16;j+=4) {
                float4 av=*reinterpret_cast<device const float4*>(xr+j);
                a[r][j]=av.x;a[r][j+1]=av.y;a[r][j+2]=av.z;a[r][j+3]=av.w;
                bias_sum[r]+=q4a_bias4(av.x,av.y,av.z,av.w);
                a[r][j+1]*=0.0625f;a[r][j+2]*=0.00390625f;a[r][j+3]*=0.000244140625f;
            }
        }
        #pragma unroll
        for(uint plane=0;plane<2;++plane) {
            #pragma unroll
            for(uint c=0;c<Columns;++c) {
                if(col+c>=N)continue;
                ulong first=(ulong(expert)*N+col+c)*K+k;float dot[2]={0,0};
                #pragma unroll
                for(uint j=0;j<16;j+=4) {
                    uint codes=reinterpret_cast<device const ushort*>(weights[plane])[(first+j)/4];
                    float4 q=float4(codes&15,codes&0x00f0,codes&0x0f00,codes&0xf000);
                    #pragma unroll
                    for(uint r=0;r<2;++r) {
                        float sub=q.x*a[r][j];sub+=q.y*a[r][j+1];sub+=q.z*a[r][j+2];sub+=q.w*a[r][j+3];
                        dot[r]+=sub;
                    }
                }
                float scale=float(scales[plane][first/Q4_GROUP]),bias=float(scales[plane][ulong(K)*totalN/Q4_GROUP+first/Q4_GROUP]);
                #pragma unroll
                for(uint r=0;r<2;++r)sums[r][plane][c]+=fma(dot[r],scale,bias_sum[r]*bias);
            }
        }
    }
    #pragma unroll
    for(uint r=0;r<2;++r) {
        if(r==1 && !paired)continue;
        device float* out=(shared ? shared_act : act)+ulong(r==0 ? entry : partner)*N;
        for(uint c=0;c<Columns;++c) {
            float gate=mlx_bf(simd_sum(sums[r][0][c])),up=mlx_bf(simd_sum(sums[r][1][c]));
            if(lane==0 && col+c<N)out[col+c]=mlx_bf(mlx_bf(gate*mlx_sigmoid_bf(gate))*up);
        }
    }
}
#define Q4A_EXPERT_PAIR(Name,Columns) \
kernel void Name(device const uchar* gw [[buffer(0)]],device const uchar* uw [[buffer(1)]], \
    device const uchar* sgw [[buffer(2)]],device const uchar* suw [[buffer(3)]], \
    device const float* x [[buffer(4)]],device const uint* ids [[buffer(5)]], \
    device float* act [[buffer(6)]],device float* shared_act [[buffer(7)]],constant uint* p [[buffer(8)]], \
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]], \
    uint2 nt [[threads_per_threadgroup]]) { \
    q4a_expert_gate_up_pair_body<Columns>(gw,uw,sgw,suw,x,ids,act,shared_act,p,g,tid,nt.x,ids); \
}
Q4A_EXPERT_PAIR(q4a_expert_gate_up_pair2,2)
#ifdef PADDOCK_KERNEL_DIAGNOSTICS
Q4A_EXPERT_PAIR(q4a_expert_gate_up_pair4,4)
#endif
#undef Q4A_EXPERT_PAIR

// Prompt experts below the matrix threshold retain singleton contractions.
// Fuse only their routed gate/up work: shared experts keep their logical
// prompt projection. Use the existing sorted route list, never a host gather.
#define Q4A_EXPERT_ORDERED_GU(Name,Columns,Paired) \
kernel void Name(device const uchar* gw [[buffer(0)]],device const uchar* uw [[buffer(1)]], \
    device const uchar* sgw [[buffer(2)]],device const uchar* suw [[buffer(3)]], \
    device const float* x [[buffer(4)]],device const uint* ids [[buffer(5)]], \
    device float* act [[buffer(6)]],device float* shared_act [[buffer(7)]], \
    device const uint* order [[buffer(8)]],constant uint* p [[buffer(9)]], \
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]], \
    uint2 nt [[threads_per_threadgroup]]) { \
    if(Paired)q4a_expert_gate_up_pair_body<Columns,true>(gw,uw,sgw,suw,x,ids,act,shared_act,p,g,tid,nt.x,order); \
    else { \
        uint at=g.y*8+g.x%8;if(at>=p[2]*Q4_ACTIVE)return;uint entry=order[at];if(entry>=p[2]*Q4_ACTIVE)return; \
        q4a_expert_gate_up_body<Columns>(gw,uw,sgw,suw,x,ids,act,shared_act,p, \
            uint2(g.x/8,entry/Q4_ACTIVE*(Q4_ACTIVE+1)+entry%Q4_ACTIVE),tid,nt.x); \
    } \
}
#ifdef PADDOCK_KERNEL_DIAGNOSTICS
Q4A_EXPERT_ORDERED_GU(q4a_expert_gate_up_ordered,4,false)
#endif
Q4A_EXPERT_ORDERED_GU(q4a_expert_gate_up_ordered_pair2,2,true)
Q4A_EXPERT_ORDERED_GU(q4a_expert_gate_up_ordered_pair4,4,true)
#undef Q4A_EXPERT_ORDERED_GU

#ifdef PADDOCK_KERNEL_DIAGNOSTICS
// Reuse the activation walk across more output columns, and join routed and
// shared down launches without joining their reductions. K=640 retains the
// original eight-value lane walk (not the sixteen-value gate/up contract).
#define Q4A_EXPERT_DOWN_VECTOR(Name,Outputs) \
kernel void Name(device const uchar* w [[buffer(0)]],device const uchar* sw [[buffer(1)]], \
    device const float* act [[buffer(2)]],device const float* shared_act [[buffer(3)]], \
    device const uint* ids [[buffer(4)]],device float* y [[buffer(5)]], \
    device float* shared_y [[buffer(6)]],constant uint* p [[buffer(7)]], \
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]], \
    uint2 nt [[threads_per_threadgroup]]) { \
    uint K=p[0],N=p[1],row=g.y/(Q4_ACTIVE+1),slot=g.y%(Q4_ACTIVE+1); \
    if(row>=p[2])return; \
    bool shared=slot==Q4_ACTIVE;uint expert=shared ? 0 : ids[row*Q4_ACTIVE+slot]; \
    if(!shared && expert>=p[3])return; \
    uint entry=shared ? row : row*Q4_ACTIVE+slot; \
    q4a_vector_step<4,Q4_GROUP,8,Outputs>(shared ? sw : w, \
        (shared ? shared_act : act)+ulong(entry)*K,(shared ? shared_y : y)+ulong(entry)*N, \
        K,shared ? N : N*p[3],N,g.x*(nt.x/32*Outputs)+tid/32*Outputs,tid%32,expert); \
}
Q4A_EXPERT_DOWN_VECTOR(q4a_expert_down_vector4,4)
Q4A_EXPERT_DOWN_VECTOR(q4a_expert_down_vector8,8)
Q4A_EXPERT_DOWN_VECTOR(q4a_expert_down_vector16,16)
#undef Q4A_EXPERT_DOWN_VECTOR
#endif

// Stable, bounded GPU permutation only. The original routing IDs and their
// accumulation order never change. Scratch reuses the GGUF alignment list.
// Up to 204 tokens * top10 fit in a 2048-key sorting network (8 KiB shared).
kernel void q4a_expert_order(device const uint* ids [[buffer(0)]],device uint* order [[buffer(1)]],
    constant uint* p [[buffer(2)]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint keys[2048];
    for(uint i=tid;i<2048;i+=256)
        keys[i]=i<p[0] && ids[i]<Q4_EXPERTS ? ids[i]*2048+i : UINT_MAX;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint width=2;width<=2048;width*=2)for(uint stride=width/2;stride>0;stride/=2) {
        for(uint i=tid;i<2048;i+=256) {
            uint other=i^stride;
            if(other>i) {
                uint a=keys[i],b=keys[other];bool ascending=(i&width)==0;
                keys[i]=ascending ? min(a,b) : max(a,b);
                keys[other]=ascending ? max(a,b) : min(a,b);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint i=tid;i<p[0];i+=256)order[i]=keys[i]==UINT_MAX ? UINT_MAX : keys[i]%2048;
}

// q4a_expert_order for 2049..4096 entries (joint passes of several short
// prompts, up to 512 rows of top-8): the same stable key (expert, entry)
// bitonic network on 4096 keys (16 KiB shared), 1024 threads. Only the
// schedule of the ordered kernels changes, never an entry's arithmetic.
kernel void q4a_expert_order4k(device const uint* ids [[buffer(0)]],device uint* order [[buffer(1)]],
    constant uint* p [[buffer(2)]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint keys[4096];
    for(uint i=tid;i<4096;i+=1024)
        keys[i]=i<p[0] && ids[i]<Q4_EXPERTS ? ids[i]*4096+i : UINT_MAX;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint width=2;width<=4096;width*=2)for(uint stride=width/2;stride>0;stride/=2) {
        for(uint i=tid;i<4096;i+=1024) {
            uint other=i^stride;
            if(other>i) {
                uint a=keys[i],b=keys[other];bool ascending=(i&width)==0;
                keys[i]=ascending ? min(a,b) : max(a,b);
                keys[other]=ascending ? max(a,b) : min(a,b);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint i=tid;i<p[0];i+=1024)order[i]=keys[i]==UINT_MAX ? UINT_MAX : keys[i]%4096;
}

// Schedule nearby expert entries together at each output tile. Every SIMD
// retains the original singleton arithmetic and scatters directly to its
// token/top-k destination: no activation gather or floating-point atomics.
kernel void q4a_expert_ordered(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uint* ids [[buffer(2)]],device float* y [[buffer(3)]],device const uint* order [[buffer(4)]],
    constant uint* p [[buffer(5)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    uint sorted=g.y*8+g.x%8;if(sorted>=p[2])return;
    uint entry=order[sorted];if(entry>=p[2])return;
    uint expert=ids[entry];if(expert>=p[4])return;
    q4a_vector<4,Q4_GROUP>(w,x+ulong(p[3] ? entry : entry/Q4_ACTIVE)*p[0],y+ulong(entry)*p[1],
        p[0],p[1]*p[4],p[1],g.x/8*16+tid/32*4,tid%32,expert);
}

// Separate expert steps matter for register allocation just as much as for
// dense projections. A uniform branch still reserves the larger live set.
#define Q4A_EXPERT_ENTRY(Name,Step,Ordered) \
kernel void Name(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device const uint* ids [[buffer(2)]],device float* y [[buffer(3)]],device const uint* order [[buffer(4)]], \
    constant uint* p [[buffer(5)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) { \
    uint index=Ordered ? g.y*8+g.x%8 : g.y;if(index>=p[2])return; \
    uint entry=Ordered ? order[index] : index;if(entry>=p[2])return; \
    uint expert=ids[entry];if(expert>=p[4])return; \
    uint tile=Ordered ? g.x/8 : g.x; \
    q4a_vector_step<4,Q4_GROUP,Step>(w,x+ulong(p[3] ? entry : entry/Q4_ACTIVE)*p[0],y+ulong(entry)*p[1], \
        p[0],p[1]*p[4],p[1],tile*16+tid/32*4,tid%32,expert); \
}
Q4A_EXPERT_ENTRY(q4a_expert4,8,false)
Q4A_EXPERT_ENTRY(q4a_expert4_fast,16,false)
Q4A_EXPERT_ENTRY(q4a_expert4_ordered,8,true)
Q4A_EXPERT_ENTRY(q4a_expert4_fast_ordered,16,true)
#undef Q4A_EXPERT_ENTRY

// Two adjacent routed rows can share packed weights, scales and biases.
// Keep each row's singleton lane/reduction/FMA contract: unlike choosing
// matrix arithmetic by expert occupancy, reuse cannot change a neighbour's
// logits when another request joins. Only integer routing is shared.
template<uint Step>
inline void q4a_expert_pair(device const uchar* w,device const float* x,device float* y,
    uint K,uint N,uint col,uint lane,uint expert,uint first,uint second,bool per_entry) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    float sums[2][4];
    for(uint r=0;r<2;++r)for(uint c=0;c<4;++c)sums[r][c]=0;
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(K)*N*Q4_EXPERTS/2);
    device const bfloat* biases=scales+ulong(K)*N*Q4_EXPERTS/Q4_GROUP;
    for(uint k=lane*Step;k<K;k+=32*Step) {
        float a[2][Step],bias_sum[2]={0,0};
        #pragma unroll
        for(uint r=0;r<2;++r) {
            uint entry=r==0 ? first : second;
            device const float* row=x+ulong(per_entry ? entry : entry/Q4_ACTIVE)*K;
            #pragma unroll
            for(uint j=0;j<Step;j+=4) {
                float4 av=*reinterpret_cast<device const float4*>(row+k+j);
                bias_sum[r]+=q4a_bias4(av.x,av.y,av.z,av.w);
                a[r][j]=av.x;a[r][j+1]=av.y*0.0625f;
                a[r][j+2]=av.z*0.00390625f;a[r][j+3]=av.w*0.000244140625f;
            }
        }
        #pragma unroll
        for(uint c=0;c<4;++c) {
            ulong at=(ulong(expert)*N+col+c)*K+k;
            float dot[2]={0,0};
            #pragma unroll
            for(uint j=0;j<Step;j+=4) {
                uint codes=reinterpret_cast<device const ushort*>(w)[(at+j)/4];
                #pragma unroll
                for(uint r=0;r<2;++r) {
                    float sub=float(codes&15)*a[r][j];
                    sub+=float(codes&0x00f0)*a[r][j+1];
                    sub+=float(codes&0x0f00)*a[r][j+2];
                    sub+=float(codes&0xf000)*a[r][j+3];
                    dot[r]+=sub;
                }
            }
            float scale=float(scales[at/Q4_GROUP]),bias=float(biases[at/Q4_GROUP]);
            for(uint r=0;r<2;++r)sums[r][c]+=fma(dot[r],scale,bias_sum[r]*bias);
        }
    }
    for(uint r=0;r<2;++r)for(uint c=0;c<4;++c) {
        float value=simd_sum(sums[r][c]);
        if(lane==0)y[ulong(r==0 ? first : second)*N+col+c]=mlx_bf(value);
    }
}

#define Q4A_EXPERT_PAIR(Name,Step) \
kernel void Name(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device const uint* ids [[buffer(2)]],device float* y [[buffer(3)]],device const uint* order [[buffer(4)]], \
    constant uint* p [[buffer(5)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) { \
    uint index=(g.y*4+g.x%4)*2;if(index>=p[2])return; \
    uint first=order[index],second=index+1<p[2] ? order[index+1] : UINT_MAX; \
    if(first>=p[2])return;uint expert=ids[first];if(expert>=Q4_EXPERTS)return; \
    uint col=g.x/4*16+tid/32*4,lane=tid%32; \
    if(second<p[2] && ids[second]==expert) { \
        q4a_expert_pair<Step>(w,x,y,p[0],p[1],col,lane,expert,first,second,p[3]!=0); \
    } else { \
        q4a_vector_step<4,Q4_GROUP,Step>(w,x+ulong(p[3] ? first : first/Q4_ACTIVE)*p[0],y+ulong(first)*p[1], \
            p[0],p[1]*Q4_EXPERTS,p[1],col,lane,expert); \
        if(second<p[2] && ids[second]<Q4_EXPERTS)q4a_vector_step<4,Q4_GROUP,Step>(w,x+ulong(p[3] ? second : second/Q4_ACTIVE)*p[0], \
            y+ulong(second)*p[1],p[0],p[1]*Q4_EXPERTS,p[1],col,lane,ids[second]); \
    } \
}
Q4A_EXPERT_PAIR(q4a_expert4_pair,8)
Q4A_EXPERT_PAIR(q4a_expert4_fast_pair,16)
#undef Q4A_EXPERT_PAIR

// Mixed batches retain singleton arithmetic for decoding and short logical
// prompt chunks. The mask is per token, never a route-occupancy election.
kernel void q4a_expert_vector_masked(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uint* ids [[buffer(2)]],device float* y [[buffer(3)]],constant uint* p [[buffer(4)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    uint row=g.y/Q4_ACTIVE;
    if((p[5+row/32]>>(row%32))&1)return;
    uint expert=ids[g.y];if(expert>=Q4_EXPERTS)return;
    q4a_vector<4,Q4_GROUP>(w,x+ulong(p[3] ? g.y : row)*p[0],y+ulong(g.y)*p[1],
        p[0],p[1]*Q4_EXPERTS,p[1],g.x*16+tid/32*4,tid%32,expert);
}

// Grouped affine prefill: one expert's routed rows share a
// bounded BF16 tile, with direct scatter to token/top-k destinations.
// The matrix contraction has a different numerical contract from singleton
// decode. The logical-chunk mask owns that election, not physical batch size.
// Retain 32x32x32 as a GPU exactness baseline; 32x64x64 uses 12 KiB staging.
inline void q4a_unpack_group32(uint4 words,float scale,float bias,threadgroup bfloat* dst) {
    #pragma unroll
    for(uint word=0;word<4;++word) {
        uint codes=words[word];
        float4 lo=float4(codes&15,(codes>>4)&15,(codes>>8)&15,(codes>>12)&15);
        float4 hi=float4((codes>>16)&15,(codes>>20)&15,(codes>>24)&15,codes>>28);
        *reinterpret_cast<threadgroup bfloat4*>(dst+word*8)=bfloat4(fma(lo,float4(scale),float4(bias)));
        *reinterpret_cast<threadgroup bfloat4*>(dst+word*8+4)=bfloat4(fma(hi,float4(scale),float4(bias)));
    }
}
inline void q4a_unpack_group32_masked(uint4 words,float scale,float bias,threadgroup bfloat* dst) {
    float4 scales=float4(scale,scale*0.0625f,scale,scale*0.0625f);
    #pragma unroll
    for(uint word=0;word<4;++word) {
        uchar4 bytes=as_type<uchar4>(words[word]);
        #pragma unroll
        for(uint j=0;j<2;++j) {
            uint a=bytes[j*2],b=bytes[j*2+1];
            float4 codes=float4(a&15,a&240,b&15,b&240);
            *reinterpret_cast<threadgroup bfloat4*>(dst+word*8+j*4)=bfloat4(fma(codes,scales,float4(bias)));
        }
    }
}
template<uint BM,uint BN,uint BK,bool GroupLoad=false,uint Pad=0,bool PackedInput=false,uint LoadValues=32,uint Threads=128,bool Masked=false,bool Hoist=false>
inline void q4a_expert_matrix(device const uchar* w,device const float* x,
    device const uint* lists,device const uint* counts,device const uint* tiles,
    device float* y,constant uint* p,uint2 g,uint tid,threadgroup bfloat* a,threadgroup bfloat* b) {
    if(g.y>=tiles[0])return;
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y];
    if(expert>=Q4_EXPERTS || first>=counts[expert])return;
    uint count=min(BM,counts[expert]-first);
    auto at=tensor(a,extents<int,BK,BM>(),array<int,2>{1,BK+Pad});
    auto bt=tensor(b,extents<int,BK,BN>(),array<int,2>{1,BK+Pad});
    constexpr auto desc=matmul2d_descriptor(BM,BN,BK,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<Threads/32>> op;
    auto acc=op.template get_destination_cooperative_tensor<decltype(at),decltype(bt),float>();
    for(uint i=0;i<acc.get_capacity();++i)acc[i]=0;
    // Each lane owns the same routed rows at every K step. Keep their base
    // addresses in registers rather than re-reading/dividing route IDs.
    // UINT64_MAX represents padding and is never dereferenced.
    ulong input_offsets[(BM*BK+Threads*4-1)/(Threads*4)];
    if(Hoist) {
        for(uint i=tid*4,j=0;i<BM*BK;i+=Threads*4,++j) {
            uint r=i/BK;
            uint entry=r<count ? lists[expert*p[2]+first+r] : p[2];
            input_offsets[j]=entry<p[2] ? ulong(p[3] ? entry : entry/Q4_ACTIVE)*p[0]+i%BK : ULONG_MAX;
        }
    }
    for(uint base=0;base<p[0];base+=BK) {
        if(BK==32) {
            for(uint i=tid;i<1024;i+=Threads) {
                uint r=i/32,k=base+i%32,col=g.x*BN+r;
                uint entry=r<count ? lists[expert*p[2]+first+r] : p[2];
                a[i]=bfloat(entry<p[2] ? x[ulong(p[3] ? entry : entry/Q4_ACTIVE)*p[0]+k] : 0);
                b[i]=bfloat(col<p[1] ? q4a_value_t<4,Q4_GROUP>(w,p[0],p[1]*Q4_EXPERTS,(ulong(expert)*p[1]+col)*p[0]+k) : 0);
            }
        } else {
            // Four-value packed staging: each code word and scale/bias
            // pair is loaded once, then reused for four matrix operands.
            for(uint i=tid*4,j=0;i<BM*BK;i+=Threads*4,++j) {
                uint r=i/BK,k=base+i%BK;
                uint entry=Hoist ? 0 : (r<count ? lists[expert*p[2]+first+r] : p[2]);
                ulong offset=Hoist ? input_offsets[j]+base : ulong(p[3] ? entry : entry/Q4_ACTIVE)*p[0]+k;
                bfloat4 v=0;
                if(Hoist ? input_offsets[j]!=ULONG_MAX : entry<p[2]) {
                    if(PackedInput)v=*reinterpret_cast<device const bfloat4*>(reinterpret_cast<device const bfloat*>(x)+offset);
                    else v=bfloat4(*reinterpret_cast<device const float4*>(x+offset));
                }
                *reinterpret_cast<threadgroup bfloat4*>(a+r*(BK+Pad)+i%BK)=v;
            }
            if(GroupLoad) {
                // Own an entire affine group, not four values from each of
                // eight different groups. One packed 16-byte load and one
                // scale/bias pair produce the same 32 BF16 tensor operands.
                // No change to tensor shape, K order or the output boundary.
                for(uint i=tid*LoadValues;i<BN*BK;i+=Threads*LoadValues) {
                    uint col=g.x*BN+i/BK,k=base+i%BK;
                    ulong at=(ulong(expert)*p[1]+col)*p[0]+k;
                    uint4 words=0;float scale=0,bias=0;
                    if(col<p[1]) {
                        if(LoadValues==32)words=*reinterpret_cast<device const uint4*>(w+at/2);
                        else if(LoadValues==8)words.x=*reinterpret_cast<device const uint*>(w+at/2);
                        else words.x=*reinterpret_cast<device const ushort*>(w+at/2);
                        device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(p[0])*p[1]*Q4_EXPERTS/2);
                        scale=float(scales[at/Q4_GROUP]);bias=float(scales[ulong(p[0])*p[1]*Q4_EXPERTS/Q4_GROUP+at/Q4_GROUP]);
                    }
                    auto dst=b+(i/BK)*(BK+Pad)+i%BK;
                    if(LoadValues==32) {
                        if(Masked)q4a_unpack_group32_masked(words,scale,bias,dst);
                        else q4a_unpack_group32(words,scale,bias,dst);
                    }
                    else {
                        float4 lo=float4(words.x&15,(words.x>>4)&15,(words.x>>8)&15,(words.x>>12)&15);
                        *reinterpret_cast<threadgroup bfloat4*>(dst)=bfloat4(fma(lo,float4(scale),float4(bias)));
                        if(LoadValues==8) {
                            float4 hi=float4((words.x>>16)&15,(words.x>>20)&15,(words.x>>24)&15,words.x>>28);
                            *reinterpret_cast<threadgroup bfloat4*>(dst+4)=bfloat4(fma(hi,float4(scale),float4(bias)));
                        }
                    }
                }
            } else for(uint i=tid*4;i<BN*BK;i+=Threads*4) {
                uint col=g.x*BN+i/BK,k=base+i%BK;float4 v=0;
                if(col<p[1]) {
                    ulong at=(ulong(expert)*p[1]+col)*p[0]+k;
                    uint code=reinterpret_cast<device const ushort*>(w)[at/4];
                    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(p[0])*p[1]*Q4_EXPERTS/2);
                    float s=float(scales[at/Q4_GROUP]),bias=float(scales[ulong(p[0])*p[1]*Q4_EXPERTS/Q4_GROUP+at/Q4_GROUP]);
                    float4 codes=float4(code&15,(code>>4)&15,(code>>8)&15,code>>12);
                    v=fma(codes,float4(s),float4(bias));
                }
                *reinterpret_cast<threadgroup bfloat4*>(b+(i/BK)*(BK+Pad)+i%BK)=bfloat4(v);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);op.run(at,bt,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(auto it=acc.begin();it!=acc.end();++it) {
        auto ij=it.get_multidimensional_index();uint col=g.x*BN+ij[0];
        if(it.is_valid_element() && ij[1]<count && col<p[1]) {
            uint entry=lists[expert*p[2]+first+ij[1]];
            uint row=entry/Q4_ACTIVE;
            if((p[5+row/32]>>(row%32))&1)y[ulong(entry)*p[1]+col]=mlx_bf(*it);
        }
    }
}
#define Q4A_EXPERT_MATRIX(Name,BN,BK) \
kernel void Name(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device const uint* lists [[buffer(2)]],device const uint* counts [[buffer(3)]],device const uint* tiles [[buffer(4)]], \
    device float* y [[buffer(5)]],constant uint* p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup bfloat a[32*BK],b[BN*BK]; \
    q4a_expert_matrix<32,BN,BK>(w,x,lists,counts,tiles,y,p,g,tid,a,b); \
}
Q4A_EXPERT_MATRIX(q4a_expert_mm,32,32)
Q4A_EXPERT_MATRIX(q4a_expert_mm_wide,64,64)
#undef Q4A_EXPERT_MATRIX

// A compact tail uses fewer tensor rows, without altering the routed-entry
// order, K accumulation, output mask or BF16 boundary. Full tiles keep 32 rows.
kernel void q4a_expert_mm_tail(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uint* lists [[buffer(2)]],device const uint* counts [[buffer(3)]],device const uint* tiles [[buffer(4)]],
    device float* y [[buffer(5)]],constant uint* p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if(g.y>=tiles[0])return;
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y];
    if(expert>=Q4_EXPERTS || first>=counts[expert])return;
    threadgroup bfloat a[32*64],b[64*64];
    if(counts[expert]-first<=8)
        q4a_expert_matrix<8,64,64>(w,x,lists,counts,tiles,y,p,g,tid,a,b);
    else if(counts[expert]-first<=16)
        q4a_expert_matrix<16,64,64>(w,x,lists,counts,tiles,y,p,g,tid,a,b);
    else
        q4a_expert_matrix<32,64,64>(w,x,lists,counts,tiles,y,p,g,tid,a,b);
}

kernel void q4a_expert_mm_group32(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uint* lists [[buffer(2)]],device const uint* counts [[buffer(3)]],device const uint* tiles [[buffer(4)]],
    device float* y [[buffer(5)]],constant uint* p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if(g.y>=tiles[0])return;
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y];
    if(expert>=Q4_EXPERTS || first>=counts[expert])return;
    threadgroup bfloat a[32*64],b[64*64];
    if(counts[expert]-first<=8)
        q4a_expert_matrix<8,64,64,true>(w,x,lists,counts,tiles,y,p,g,tid,a,b);
    else if(counts[expert]-first<=16)
        q4a_expert_matrix<16,64,64,true>(w,x,lists,counts,tiles,y,p,g,tid,a,b);
    else
        q4a_expert_matrix<32,64,64,true>(w,x,lists,counts,tiles,y,p,g,tid,a,b);
}

// Padded group-wise staging; also the fallback when device-input scratch is
// unavailable. Keep the same contraction and vary only local row pitch.
kernel void q4a_expert_mm_group32_pad(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uint* lists [[buffer(2)]],device const uint* counts [[buffer(3)]],device const uint* tiles [[buffer(4)]],
    device float* y [[buffer(5)]],constant uint* p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if(g.y>=tiles[0])return;
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y];
    if(expert>=Q4_EXPERTS || first>=counts[expert])return;
    threadgroup bfloat a[32*72],b[64*72];
    if(counts[expert]-first<=8)
        q4a_expert_matrix<8,64,64,true,8>(w,x,lists,counts,tiles,y,p,g,tid,a,b);
    else if(counts[expert]-first<=16)
        q4a_expert_matrix<16,64,64,true,8>(w,x,lists,counts,tiles,y,p,g,tid,a,b);
    else
        q4a_expert_matrix<32,64,64,true,8>(w,x,lists,counts,tiles,y,p,g,tid,a,b);
}

// The projection input is already BF16 in numerical value. Stage it once
// outside the N tiles so each tile reads two-byte values instead of loading
// F32 and converting the same activation repeatedly. The allocation is
// shared with dense projection scratch, never retained per expert/layer.
kernel void q4a_expert_mm_group32_packed(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uint* lists [[buffer(2)]],device const uint* counts [[buffer(3)]],device const uint* tiles [[buffer(4)]],
    device float* y [[buffer(5)]],constant uint* p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if(g.y>=tiles[0])return;
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y];
    if(expert>=Q4_EXPERTS || first>=counts[expert])return;
    threadgroup bfloat a[32*72],b[64*72];
    if(counts[expert]-first<=8)
        q4a_expert_matrix<8,64,64,true,8,true>(w,x,lists,counts,tiles,y,p,g,tid,a,b);
    else if(counts[expert]-first<=16)
        q4a_expert_matrix<16,64,64,true,8,true>(w,x,lists,counts,tiles,y,p,g,tid,a,b);
    else
        q4a_expert_matrix<32,64,64,true,8,true>(w,x,lists,counts,tiles,y,p,g,tid,a,b);
}

// Schedule neighbouring row tiles consecutively for each
// N tile, including a partial final group. The map is a bijection over the
// live grid; launch padding returns before reading the tile list.
#define Q4A_EXPERT_LOCALITY(Name,Group,Hoist) \
kernel void Name(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device const uint* lists [[buffer(2)]],device const uint* counts [[buffer(3)]],device const uint* tiles [[buffer(4)]], \
    device float* y [[buffer(5)]],constant uint* p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    if(g.y>=tiles[0])return; \
    if(Group>1) { \
        uint columns=(p[1]+63)/64,first=g.y/Group*Group,height=min(uint(Group),tiles[0]-first); \
        uint local=(g.y-first)*columns+g.x;g=uint2(local/height,first+local%height); \
    } \
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y]; \
    if(expert>=Q4_EXPERTS || first>=counts[expert])return; \
    threadgroup bfloat a[32*72],b[64*72]; \
    if(counts[expert]-first<=8)q4a_expert_matrix<8,64,64,true,8,true,32,128,false,Hoist>(w,x,lists,counts,tiles,y,p,g,tid,a,b); \
    else if(counts[expert]-first<=16)q4a_expert_matrix<16,64,64,true,8,true,32,128,false,Hoist>(w,x,lists,counts,tiles,y,p,g,tid,a,b); \
    else q4a_expert_matrix<32,64,64,true,8,true,32,128,false,Hoist>(w,x,lists,counts,tiles,y,p,g,tid,a,b); \
}
Q4A_EXPERT_LOCALITY(q4a_expert_mm_hoisted,1,true)
#ifdef PADDOCK_KERNEL_DIAGNOSTICS
Q4A_EXPERT_LOCALITY(q4a_expert_mm_locality2,2,false)
Q4A_EXPERT_LOCALITY(q4a_expert_mm_locality4,4,false)
Q4A_EXPERT_LOCALITY(q4a_expert_mm_locality4_hoisted,4,true)
#endif
#undef Q4A_EXPERT_LOCALITY

// q4a_expert_mm_hoisted's tiles, operands and K order (packed BF16 input,
// whole-group weight loads, 64-wide K steps, one matmul2d per step), with
// the next step's raw loads (activations, code words, scale/bias) issued
// before the current step's matmul: global latency overlaps tensor work.
// Staging, barriers and the output boundary are unchanged.
template<uint BM,uint Mode=0,typename Out=float>
inline void q4a_expert_prefetch(device const uchar* w,device const bfloat* x,
    device const uint* lists,device const uint* counts,device const uint* tiles,
    device Out* y,constant uint* p,uint2 g,uint tid,threadgroup bfloat* a,threadgroup bfloat* b) {
    constexpr uint BN=64,BK=64,Pad=8,Threads=128,AL=(BM*BK+Threads*4-1)/(Threads*4);
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y];
    uint count=min(BM,counts[expert]-first);
    auto at=tensor(a,extents<int,BK,BM>(),array<int,2>{1,BK+Pad});
    auto bt=tensor(b,extents<int,BK,BN>(),array<int,2>{1,BK+Pad});
    constexpr auto desc=matmul2d_descriptor(BM,BN,BK,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<Threads/32>> op;
    auto acc=op.template get_destination_cooperative_tensor<decltype(at),decltype(bt),float>();
    for(uint i=0;i<acc.get_capacity();++i)acc[i]=0;
    ulong input_offsets[AL];
    for(uint i=tid*4,j=0;i<BM*BK;i+=Threads*4,++j) {
        uint r=i/BK;
        uint entry=r<count ? lists[expert*p[2]+first+r] : p[2];
        input_offsets[j]=entry<p[2] ? ulong(p[3] ? entry : entry/Q4_ACTIVE)*p[0]+i%BK : ULONG_MAX;
    }
    // One 32-value affine group per thread per step (BN*BK == Threads*32).
    const uint col=g.x*BN+tid*32/BK,koff=tid*32%BK;
    const bool live=col<p[1];
    const ulong wbase=(ulong(expert)*p[1]+min(col,p[1]-1))*p[0]+koff;
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(p[0])*p[1]*Q4_EXPERTS/2);
    device const bfloat* biases=scales+ulong(p[0])*p[1]*Q4_EXPERTS/Q4_GROUP;
    // One group per 64-wide step (group 64) and whole 8-step loads.
    const bool wide_scales=Q4_GROUP==BK && p[0]%(8*BK)==0;
    bfloat4 av[AL];uint4 words=0;float scale=0,bias=0;uint4 sv=0,bv=0;
    auto fetch=[&](uint base) {
        #pragma unroll
        for(uint j=0;j<AL;++j) {
            av[j]=0;
            if(tid*4+j*Threads*4<BM*BK && input_offsets[j]!=ULONG_MAX)
                av[j]=*reinterpret_cast<device const bfloat4*>(x+input_offsets[j]+base);
        }
        if(live && wide_scales) {
            // A column's group scales/biases are contiguous along K: one
            // 16-byte load per 8 steps instead of a 2-byte load per step
            // (Qwen4, 1024 rows: gate+up 1304 -> 1209 us, down 761 -> 731).
            ulong at=wbase+base;const uint st=base/BK;
            if(st%8==0) {
                sv=*reinterpret_cast<device const uint4*>(scales+at/Q4_GROUP);
                bv=*reinterpret_cast<device const uint4*>(biases+at/Q4_GROUP);
            }
            const uint sw=sv[(st>>1)&3],bw=bv[(st>>1)&3];
            scale=float(as_type<bfloat>(ushort((st&1) ? sw>>16 : sw&0xffff)));
            bias=float(as_type<bfloat>(ushort((st&1) ? bw>>16 : bw&0xffff)));
            words=*reinterpret_cast<device const uint4*>(w+at/2);
        } else if(live) {
            ulong at=wbase+base;
            words=*reinterpret_cast<device const uint4*>(w+at/2);
            scale=float(scales[at/Q4_GROUP]);bias=float(biases[at/Q4_GROUP]);
        }
    };
    auto stage=[&](threadgroup bfloat* sa,threadgroup bfloat* sb) {
        #pragma unroll
        for(uint j=0;j<AL;++j) {
            uint i=tid*4+j*Threads*4;
            if(i<BM*BK)*reinterpret_cast<threadgroup bfloat4*>(sa+(i/BK)*(BK+Pad)+i%BK)=av[j];
        }
        q4a_unpack_group32(words,scale,bias,sb+(tid*32/BK)*(BK+Pad)+koff);
    };
    // Mode (diagnostics only): 1 skips the matmul, 2 skips loads/staging.
    if(Mode!=2)fetch(0);
    for(uint base=0;base<p[0];base+=BK) {
        if(Mode!=2)stage(a,b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(Mode!=2 && base+BK<p[0])fetch(base+BK);
        if(Mode!=1)op.run(at,bt,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(auto it=acc.begin();it!=acc.end();++it) {
        auto ij=it.get_multidimensional_index();uint c=g.x*BN+ij[0];
        if(it.is_valid_element() && ij[1]<count && c<p[1]) {
            uint entry=lists[expert*p[2]+first+ij[1]];
            uint row=entry/Q4_ACTIVE;
            if((p[5+row/32]>>(row%32))&1)y[ulong(entry)*p[1]+c]=Out(mlx_bf(*it));
        }
    }
}
kernel void q4a_expert_mm_prefetch(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uint* lists [[buffer(2)]],device const uint* counts [[buffer(3)]],device const uint* tiles [[buffer(4)]],
    device float* y [[buffer(5)]],constant uint* p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if(g.y>=tiles[0])return;
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y];
    if(expert>=Q4_EXPERTS || first>=counts[expert])return;
    threadgroup bfloat a[32*72],b[64*72];
    device const bfloat* packed=reinterpret_cast<device const bfloat*>(x);
    if(counts[expert]-first<=8)q4a_expert_prefetch<8>(w,packed,lists,counts,tiles,y,p,g,tid,a,b);
    else if(counts[expert]-first<=16)q4a_expert_prefetch<16>(w,packed,lists,counts,tiles,y,p,g,tid,a,b);
    else q4a_expert_prefetch<32>(w,packed,lists,counts,tiles,y,p,g,tid,a,b);
}
// Routed down projections of all-matrix prompt passes: the same values
// (already BF16-rounded) stored as BF16, for q4b_fold_bf / _commit_bf.
kernel void q4a_expert_mm_prefetch_bf(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uint* lists [[buffer(2)]],device const uint* counts [[buffer(3)]],device const uint* tiles [[buffer(4)]],
    device bfloat* y [[buffer(5)]],constant uint* p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if(g.y>=tiles[0])return;
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y];
    if(expert>=Q4_EXPERTS || first>=counts[expert])return;
    threadgroup bfloat a[32*72],b[64*72];
    device const bfloat* packed=reinterpret_cast<device const bfloat*>(x);
    if(counts[expert]-first<=8)q4a_expert_prefetch<8,0,bfloat>(w,packed,lists,counts,tiles,y,p,g,tid,a,b);
    else if(counts[expert]-first<=16)q4a_expert_prefetch<16,0,bfloat>(w,packed,lists,counts,tiles,y,p,g,tid,a,b);
    else q4a_expert_prefetch<32,0,bfloat>(w,packed,lists,counts,tiles,y,p,g,tid,a,b);
}
// Defined in the shared MLX operations section of the same Metal library.
inline float mlx_sigmoid_bf(float v);
// Routed gate/up of all-matrix prompt passes in one launch, SwiGLU in the
// epilogue (the pairing idea is from oMLX's sorted_gather_qmm_swiglu; this
// is our own tile loop). q4a_expert_prefetch's row tiles, operands,
// dequantization and K order for both projections: one staged activation
// tile per K step feeds a gate and an up contraction of the same 64 columns.
// Both accumulators are the same cooperative-tensor type, so element i of
// each is the same (row, column), and SwiGLU runs in registers on the two
// BF16-rounded projections exactly as mlx_swiglu does on the stored planes.
// The F32 gate/up planes and the separate SwiGLU pass disappear; every
// output bit is unchanged. Rows outside the matrix mask are not written.
template<uint BM,uint Depth=1>
inline void q4a_expert_gu_prefetch_body(device const uchar* gw,device const uchar* uw,device const bfloat* x,
    device const uint* lists,device const uint* counts,device const uint* tiles,
    device float* y,constant uint* p,uint2 g,uint tid,threadgroup bfloat* a,threadgroup bfloat* b) {
    constexpr uint BN=64,BK=64,Pad=8,Threads=128,AL=(BM*BK+Threads*4-1)/(Threads*4),BS=BN*(BK+Pad);
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y];
    uint count=min(BM,counts[expert]-first);
    auto at=tensor(a,extents<int,BK,BM>(),array<int,2>{1,BK+Pad});
    auto gt=tensor(b,extents<int,BK,BN>(),array<int,2>{1,BK+Pad});
    auto ut=tensor(b+BS,extents<int,BK,BN>(),array<int,2>{1,BK+Pad});
    constexpr auto desc=matmul2d_descriptor(BM,BN,BK,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<Threads/32>> op;
    auto ag=op.template get_destination_cooperative_tensor<decltype(at),decltype(gt),float>();
    auto au=op.template get_destination_cooperative_tensor<decltype(at),decltype(ut),float>();
    for(uint i=0;i<ag.get_capacity();++i){ag[i]=0;au[i]=0;}
    ulong input_offsets[AL];
    for(uint i=tid*4,j=0;i<BM*BK;i+=Threads*4,++j) {
        uint r=i/BK;
        uint entry=r<count ? lists[expert*p[2]+first+r] : p[2];
        input_offsets[j]=entry<p[2] ? ulong(p[3] ? entry : entry/Q4_ACTIVE)*p[0]+i%BK : ULONG_MAX;
    }
    const uint col=g.x*BN+tid*32/BK,koff=tid*32%BK;
    const bool live=col<p[1];
    const ulong wbase=(ulong(expert)*p[1]+min(col,p[1]-1))*p[0]+koff;
    const ulong plane=ulong(p[0])*p[1]*Q4_EXPERTS;
    device const bfloat* gs=reinterpret_cast<device const bfloat*>(gw+plane/2);
    device const bfloat* us=reinterpret_cast<device const bfloat*>(uw+plane/2);
    const bool wide_scales=Q4_GROUP==BK && p[0]%(8*BK)==0;
    // Register sets for Depth steps in flight (raw loads of step s+Depth are
    // issued before step s's contraction).
    struct Regs {bfloat4 av[AL];uint4 words[2];float scale[2],bias[2];};
    Regs r0,r1;uint4 sv[2]={0,0},bv[2]={0,0};
    auto fetch=[&](thread Regs& r,uint base) {
        #pragma unroll
        for(uint j=0;j<AL;++j) {
            r.av[j]=0;
            if(tid*4+j*Threads*4<BM*BK && input_offsets[j]!=ULONG_MAX)
                r.av[j]=*reinterpret_cast<device const bfloat4*>(x+input_offsets[j]+base);
        }
        r.words[0]=r.words[1]=0;r.scale[0]=r.scale[1]=r.bias[0]=r.bias[1]=0;
        if(!live)return;
        const ulong at=wbase+base;
        #pragma unroll
        for(uint m=0;m<2;++m) {
            device const uchar* w=m==0 ? gw : uw;
            device const bfloat* scales=m==0 ? gs : us;
            device const bfloat* biases=scales+plane/Q4_GROUP;
            if(wide_scales) {
                const uint st=base/BK;
                if(st%8==0) {
                    sv[m]=*reinterpret_cast<device const uint4*>(scales+at/Q4_GROUP);
                    bv[m]=*reinterpret_cast<device const uint4*>(biases+at/Q4_GROUP);
                }
                const uint sw=sv[m][(st>>1)&3],bw=bv[m][(st>>1)&3];
                r.scale[m]=float(as_type<bfloat>(ushort((st&1) ? sw>>16 : sw&0xffff)));
                r.bias[m]=float(as_type<bfloat>(ushort((st&1) ? bw>>16 : bw&0xffff)));
            } else {
                r.scale[m]=float(scales[at/Q4_GROUP]);r.bias[m]=float(biases[at/Q4_GROUP]);
            }
            r.words[m]=*reinterpret_cast<device const uint4*>(w+at/2);
        }
    };
    auto stage=[&](thread const Regs& r) {
        #pragma unroll
        for(uint j=0;j<AL;++j) {
            uint i=tid*4+j*Threads*4;
            if(i<BM*BK)*reinterpret_cast<threadgroup bfloat4*>(a+(i/BK)*(BK+Pad)+i%BK)=r.av[j];
        }
        threadgroup bfloat* dst=b+(tid*32/BK)*(BK+Pad)+koff;
        q4a_unpack_group32(r.words[0],r.scale[0],r.bias[0],dst);
        q4a_unpack_group32(r.words[1],r.scale[1],r.bias[1],dst+BS);
    };
    auto step=[&](thread Regs& r,uint base) {
        stage(r);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(base+Depth*BK<p[0])fetch(r,base+Depth*BK);
        op.run(at,gt,ag);
        op.run(at,ut,au);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    };
    if(Depth==1) {
        fetch(r0,0);
        for(uint base=0;base<p[0];base+=BK)step(r0,base);
    } else {
        // K is a multiple of 2*BK here (the caller checks).
        fetch(r0,0);fetch(r1,BK);
        for(uint base=0;base<p[0];base+=2*BK) {step(r0,base);step(r1,base+BK);}
    }
    auto gi=ag.begin();auto ui=au.begin();
    for(;gi!=ag.end();++gi,++ui) {
        auto ij=gi.get_multidimensional_index();uint c=g.x*BN+ij[0];
        if(gi.is_valid_element() && ij[1]<count && c<p[1]) {
            uint entry=lists[expert*p[2]+first+ij[1]];
            uint row=entry/Q4_ACTIVE;
            if((p[5+row/32]>>(row%32))&1) {
                float gv=mlx_bf(*gi),uv=mlx_bf(*ui);
                y[ulong(entry)*p[1]+c]=mlx_bf(mlx_bf(gv*mlx_sigmoid_bf(gv))*uv);
            }
        }
    }
}
#define Q4A_EXPERT_GU(Name,Depth) \
kernel void Name(device const uchar* gate [[buffer(0)]],device const uchar* up [[buffer(1)]], \
    device const float* x [[buffer(2)]],device const uint* lists [[buffer(3)]],device const uint* counts [[buffer(4)]], \
    device const uint* tiles [[buffer(5)]],device float* y [[buffer(6)]],constant uint* p [[buffer(7)]], \
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) { \
    if(g.y>=tiles[0])return; \
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y]; \
    if(expert>=Q4_EXPERTS || first>=counts[expert])return; \
    threadgroup bfloat a[32*72],b[2*64*72]; \
    device const bfloat* packed=reinterpret_cast<device const bfloat*>(x); \
    if(counts[expert]-first<=8)q4a_expert_gu_prefetch_body<8,Depth>(gate,up,packed,lists,counts,tiles,y,p,g,tid,a,b); \
    else if(counts[expert]-first<=16)q4a_expert_gu_prefetch_body<16,Depth>(gate,up,packed,lists,counts,tiles,y,p,g,tid,a,b); \
    else q4a_expert_gu_prefetch_body<32,Depth>(gate,up,packed,lists,counts,tiles,y,p,g,tid,a,b); \
}
Q4A_EXPERT_GU(q4a_expert_gu_prefetch,1)
Q4A_EXPERT_GU(q4a_expert_gu_prefetch2,2)
#undef Q4A_EXPERT_GU
// Routed gate/up + SwiGLU on SIMD-owned tensor fragments (all-matrix
// prompt passes). Design notes from oMLX's sorted gather_qmm (study only,
// own implementation): row tiles of BM sorted rows of one expert amortize
// each dequantized weight tile over up to BM rows, while every SIMD group
// owns 32 rows x 16 gate + 16 up columns and skips 16-row fragments with no
// rows, so a partial tile costs little tensor work. Activations are read
// from device memory through the sorted row list (no staging tile), and the
// weight tile is double-buffered: one barrier per 64-deep K step.
// Every element is the same sequential 16-deep tensor-op chain over the
// same BF16 operands as q4a_expert_prefetch, rounded and activated as
// mlx_swiglu does (qwen4_sorted_experts_are_exact, full-logit gate).
// Fragment layout (16x16, 8 values per lane): rows c.y and c.y+8, columns
// c.x..c.x+3.
inline short2 q4a_gu_coord(ushort lane) {
    const short q=lane>>2;
    return short2(((q&2)|(lane&1))*4,(q&4)|((lane>>1)&3));
}
__attribute__((always_inline)) inline void q4a_gu_mma(thread vec<float,8>& c0,thread vec<float,8>& c1,
    thread const vec<bfloat,8>& a,thread const vec<bfloat,8>& b0,thread const vec<bfloat,8>& b1) {
    constexpr auto desc=matmul2d_descriptor(16,32,16,false,true,true,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroup> op;
    auto ca=op.template get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    auto cb=op.template get_right_input_cooperative_tensor<bfloat,bfloat,float>();
    auto cc=op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ca)>,remove_addrspace_t<decltype(cb)>,float>();
    #pragma unroll
    for(short i=0;i<8;++i) {ca[i]=a[i];cb[i]=b0[i];cb[8+i]=b1[i];cc[i]=c0[i];cc[8+i]=c1[i];}
    op.run(ca,cb,cc);
    #pragma unroll
    for(short i=0;i<8;++i) {c0[i]=cc[i];c1[i]=cc[8+i];}
}
// Tile list for BM-row tiles: (expert, first sorted row) pairs, count in
// tiles[0]. One threadgroup, one thread per expert (<= 512).
kernel void q4a_expert_tiles_rows(device const uint* counts [[buffer(0)]],device uint* tiles [[buffer(1)]],
    constant uint* p [[buffer(2)]],uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sums[16],offsets[16];
    const uint bm=p[1];
    uint num=tid<p[0] ? (counts[tid]+bm-1)/bm : 0,off=simd_prefix_exclusive_sum(num),sum=simd_sum(num);
    if(lane==0)sums[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0) {
        uint v=lane<16 ? sums[lane] : 0,prefix=simd_prefix_exclusive_sum(v);
        uint total=simd_sum(v);
        if(lane<16)offsets[lane]=prefix;
        if(lane==0)tiles[0]=total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=0;j<num;++j){uint out=offsets[sg]+off+j;tiles[1+2*out]=tid;tiles[2+2*out]=j*bm;}
}
// Pair (gate/up): p = K, ff, entries, 0, experts, matrix mask; x is the
// staged BF16 token rows; grid ff/32 x BM-row tiles; y = SwiGLU (F32).
// !Pair (routed down): p = K, N, entries, 1, experts, mask; x is the F32
// per-entry activation rows (BF16 values, so the conversion is exact);
// grid N/64 x tiles; y = the BF16-rounded projection as Out.
template<uint BM,bool Pair,typename In,typename Out>
inline void q4a_expert_nax_body(device const uchar* gw,device const uchar* uw,device const In* x,
    device const uint* lists,device const uint* counts,device const uint* tiles,
    device Out* y,constant uint* p,uint2 g,uint sg,ushort lane,threadgroup bfloat* ws) {
    constexpr uint BK=64,LD=BK+8,TILE=64*LD;
    const uint K=p[0],N=p[1],E=p[2];
    const uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y];
    const uint rows=min(BM,counts[expert]-first);
    const uint tid=sg*32+lane,c0=g.x*(Pair ? 32 : 64);
    device const uint* list=lists+ulong(expert)*E+first;
    // Loader: 128 threads, one 32-value group each. Pair: tile row j holds
    // 16-row blocks gate c0..15, up c0..15, gate c0+16..31, up c0+16..31.
    const bool loads=tid<128;
    const uint lj=tid/2,lk=(tid%2)*32,block=lj/16;
    const uint lcol=min(Pair ? c0+(block/2)*16+lj%16 : c0+lj,N-1);
    device const uchar* lw=(Pair && (block&1)) ? uw : gw;
    const ulong plane=ulong(K)*N*Q4_EXPERTS;
    device const bfloat* lscales=reinterpret_cast<device const bfloat*>(lw+plane/2);
    device const bfloat* lbiases=lscales+plane/Q4_GROUP;
    const ulong lsrc=(ulong(expert)*N+lcol)*K+lk;
    threadgroup bfloat* lds=ws+lj*LD+lk;
    const bool wide_scales=Q4_GROUP==BK && K%(8*BK)==0;
    uint4 words=0,sv=0,bv=0;float scale=0,bias=0;
    auto fetch=[&](uint base) {
        const ulong at=lsrc+base;
        if(wide_scales) {
            const uint st=base/BK;
            if(st%8==0) {
                sv=*reinterpret_cast<device const uint4*>(lscales+at/Q4_GROUP);
                bv=*reinterpret_cast<device const uint4*>(lbiases+at/Q4_GROUP);
            }
            const uint sw=sv[(st>>1)&3],bw=bv[(st>>1)&3];
            scale=float(as_type<bfloat>(ushort((st&1) ? sw>>16 : sw&0xffff)));
            bias=float(as_type<bfloat>(ushort((st&1) ? bw>>16 : bw&0xffff)));
        } else {
            scale=float(lscales[at/Q4_GROUP]);bias=float(lbiases[at/Q4_GROUP]);
        }
        words=*reinterpret_cast<device const uint4*>(lw+at/2);
    };
    // SIMD group: rows m0..m0+31 of the tile, B tile rows wn*32..+31
    // (Pair: 16 gate + 16 up columns; else 32 columns).
    const uint wm=sg/2,wn=sg%2,m0=wm*32;
    const int live=int(rows)-int(m0);
    const short2 fc=q4a_gu_coord(lane);
    // Plain scalars, not arrays: indexed thread arrays went to stack memory
    // (10.6 ms instead of 1.8 per gate/up launch).
    const uint last=max(rows,1u)-1;
    auto source=[&](uint r) {
        const uint entry=list[min(r,last)];
        return x+ulong(Pair ? entry/Q4_ACTIVE : entry)*K+fc.x;
    };
    device const In* x00=source(m0+fc.y);
    device const In* x01=source(m0+fc.y+8);
    device const In* x10=source(m0+16+fc.y);
    device const In* x11=source(m0+24+fc.y);
    auto frag=[&](device const In* r0,device const In* r1) {
        return vec<bfloat,8>(bfloat4(*reinterpret_cast<device const vec<In,4>*>(r0)),
            bfloat4(*reinterpret_cast<device const vec<In,4>*>(r1)));
    };
    const bool f0=live>0,f1=live>16;
    vec<float,8> c00(0),c01(0),c10(0),c11(0);
    if(loads){fetch(0);q4a_unpack_group32(words,scale,bias,lds);}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint it=0;
    for(uint base=0;base<K;base+=BK,++it) {
        const bool more=base+BK<K;
        if(more && loads)fetch(base+BK);
        threadgroup const bfloat* wb=ws+(it&1)*TILE+(wn*32+fc.y)*LD+fc.x;
        #pragma unroll
        for(uint kk=0;kk<BK;kk+=16) {
            const vec<bfloat,8> b0(*reinterpret_cast<threadgroup const bfloat4*>(wb+kk),
                *reinterpret_cast<threadgroup const bfloat4*>(wb+8*LD+kk));
            const vec<bfloat,8> b1(*reinterpret_cast<threadgroup const bfloat4*>(wb+16*LD+kk),
                *reinterpret_cast<threadgroup const bfloat4*>(wb+24*LD+kk));
            const uint k=base+kk;
            if(f0)q4a_gu_mma(c00,c01,frag(x00+k,x01+k),b0,b1);
            if(f1)q4a_gu_mma(c10,c11,frag(x10+k,x11+k),b0,b1);
        }
        if(more && loads)q4a_unpack_group32(words,scale,bias,lds+((it+1)&1)*TILE);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto store=[&](thread const vec<float,8>& ca,thread const vec<float,8>& cb,uint r0) {
        #pragma unroll
        for(uint h=0;h<2;++h) {
            const uint r=r0+fc.y+h*8;
            if(r>=rows)continue;
            const uint entry=list[r],row=entry/Q4_ACTIVE;
            if(!((p[5+row/32]>>(row%32))&1))continue;
            if(Pair) {
                device Out* out=y+ulong(entry)*N+c0+wn*16+fc.x;
                #pragma unroll
                for(uint e=0;e<4;++e) {
                    const float gv=mlx_bf(ca[h*4+e]),uv=mlx_bf(cb[h*4+e]);
                    out[e]=Out(mlx_bf(mlx_bf(gv*mlx_sigmoid_bf(gv))*uv));
                }
            } else {
                device Out* out=y+ulong(entry)*N+c0+wn*32+fc.x;
                #pragma unroll
                for(uint e=0;e<4;++e){out[e]=Out(mlx_bf(ca[h*4+e]));out[16+e]=Out(mlx_bf(cb[h*4+e]));}
            }
        }
    };
    if(f0)store(c00,c01,m0);
    if(f1)store(c10,c11,m0+16);
}
// GX > 0: tile t on grid x t % GX and (t / GX, column) on y (oMLX's
// tile-on-x layout): a row tile's column threadgroups run GX apart.
#define Q4A_EXPERT_GU_NAX(Name,BM,Out,GX) \
[[max_total_threads_per_threadgroup(BM*2)]] kernel void Name(device const uchar* gate [[buffer(0)]], \
    device const uchar* up [[buffer(1)]],device const float* x [[buffer(2)]],device const uint* lists [[buffer(3)]], \
    device const uint* counts [[buffer(4)]],device const uint* tiles [[buffer(5)]],device Out* y [[buffer(6)]], \
    constant uint* p [[buffer(7)]],uint2 g [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    if(GX>0) {const uint columns=p[1]/32;g=uint2(g.y%columns,(g.y/columns)*GX+g.x);} \
    if(g.y>=tiles[0])return; \
    threadgroup bfloat ws[2*64*72]; \
    q4a_expert_nax_body<BM,true,bfloat,Out>(gate,up,reinterpret_cast<device const bfloat*>(x),lists,counts,tiles,y,p,g,sg,ushort(lane),ws); \
}
Q4A_EXPERT_GU_NAX(q4a_expert_gu_nax64,64,float,0)
// BF16 activations (lossless: SwiGLU outputs are BF16-rounded) for
// q4a_expert_down_nax64*: half the down projection's activation reads.
Q4A_EXPERT_GU_NAX(q4a_expert_gu_nax64_bf,64,bfloat,0)
Q4A_EXPERT_GU_NAX(q4a_expert_gu_nax64_bf_gx,64,bfloat,32)
Q4A_EXPERT_GU_NAX(q4a_expert_gu_nax96,96,float,0)
Q4A_EXPERT_GU_NAX(q4a_expert_gu_nax128,128,float,0)
#undef Q4A_EXPERT_GU_NAX
// Routed down on the same fragments: x = BF16 activations [entries, K]
// from q4a_expert_gu_nax64_bf.
#define Q4A_EXPERT_DOWN_NAX(Name,BM,Out) \
[[max_total_threads_per_threadgroup(BM*2)]] kernel void Name(device const uchar* w [[buffer(0)]], \
    device const float* x [[buffer(1)]],device const uint* lists [[buffer(2)]], \
    device const uint* counts [[buffer(3)]],device const uint* tiles [[buffer(4)]],device Out* y [[buffer(5)]], \
    constant uint* p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    if(g.y>=tiles[0])return; \
    threadgroup bfloat ws[2*64*72]; \
    q4a_expert_nax_body<BM,false,bfloat,Out>(w,w,reinterpret_cast<device const bfloat*>(x),lists,counts,tiles,y,p,g,sg,ushort(lane),ws); \
}
Q4A_EXPERT_DOWN_NAX(q4a_expert_down_nax64,64,float)
Q4A_EXPERT_DOWN_NAX(q4a_expert_down_nax64_bf,64,bfloat)
#undef Q4A_EXPERT_DOWN_NAX
#define Q4A_UNROLL _Pragma("clang loop unroll(full)")
// The same routed tiles on q4a_mm4_nax_s16's schedule: four SIMD groups of
// 16 rows, each covering all 64 weight columns of the tile, with packed
// words, BF16 scale/bias (converted only at the store) and activation
// fragments all fetched a K step ahead, and the MMAs under `live>0`. The
// loader, the tile's column blocks, the 16-wide K order and q4a_gu_mma are
// those of q4a_expert_nax_body, so the bits are too. Pair: tile rows are
// [gate c0..15, up c0..15, gate c0+16..31, up c0+16..31], so (d0,d1) and
// (d2,d3) are gate/up of output columns c0.. and c0+16..; !Pair: d0..d3 are
// output columns c0.., c0+16.., c0+32.., c0+48...
template<bool Pair,typename Out>
inline void q4a_expert_s16_body(device const uchar* gw,device const uchar* uw,device const bfloat* x,
    device const uint* lists,device const uint* counts,device const uint* tiles,
    device Out* y,constant uint* p,uint2 g,uint sg,ushort lane,threadgroup bfloat* ws) {
    constexpr uint BK=64,LD=BK+8,TILE=64*LD,STEP=BK/Q4_GROUP;
    const uint K=p[0],N=p[1],E=p[2];
    const uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y];
    const uint rows=min(64u,counts[expert]-first);
    const uint tid=sg*32+lane,c0=g.x*(Pair ? 32 : 64);
    device const uint* list=lists+ulong(expert)*E+first;
    const uint lj=tid/2,lk=(tid%2)*32,block=lj/16;
    const uint lcol=min(Pair ? c0+(block/2)*16+lj%16 : c0+lj,N-1);
    device const uchar* lw=(Pair && (block&1)) ? uw : gw;
    const ulong plane=ulong(K)*N*Q4_EXPERTS;
    const ulong lsrc=(ulong(expert)*N+lcol)*K+lk;
    device const uint4* wq=reinterpret_cast<device const uint4*>(lw+lsrc/2);
    device const bfloat* sq=reinterpret_cast<device const bfloat*>(lw+plane/2)+lsrc/Q4_GROUP;
    device const bfloat* bq=sq+plane/Q4_GROUP;
    uint4 raw=wq[0];bfloat sraw=sq[0],braw=bq[0];
    q4a_unpack_group32(raw,float(sraw),float(braw),ws+lj*LD+lk);
    const short2 fc=q4a_gu_coord(lane);
    const uint m0=sg*16;
    const int live=int(rows)-int(m0);
    const uint last=max(rows,1u)-1;
    auto source=[&](uint r) {
        const uint entry=list[min(r,last)];
        return x+ulong(Pair ? entry/Q4_ACTIVE : entry)*K+fc.x;
    };
    device const bfloat* x0=source(m0+fc.y);
    device const bfloat* x1=source(m0+fc.y+8);
    vec<float,8> d0(0),d1(0),d2(0),d3(0);
    vec<bfloat,8> a[4];
    if(live>0) Q4A_UNROLL for(short s=0;s<4;++s)
        a[s]=vec<bfloat,8>(*reinterpret_cast<device const bfloat4*>(x0+s*16),*reinterpret_cast<device const bfloat4*>(x1+s*16));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=0,it=0;k<K;k+=BK,++it) {
        const bool more=k+BK<K;
        if(more) {raw=wq[(it+1)*2];sraw=sq[(it+1)*STEP];braw=bq[(it+1)*STEP];}
        if(live>0) {
            const uint kn=more?k+BK:k;
            vec<bfloat,8> an[4];
            Q4A_UNROLL for(short s=0;s<4;++s)
                an[s]=vec<bfloat,8>(*reinterpret_cast<device const bfloat4*>(x0+kn+s*16),*reinterpret_cast<device const bfloat4*>(x1+kn+s*16));
            threadgroup const bfloat* wb=ws+(it&1)*TILE+fc.y*LD+fc.x;
            Q4A_UNROLL for(short s=0;s<4;++s) {
                const vec<bfloat,8> b0(*reinterpret_cast<threadgroup const bfloat4*>(wb+s*16),*reinterpret_cast<threadgroup const bfloat4*>(wb+8*LD+s*16));
                const vec<bfloat,8> b1(*reinterpret_cast<threadgroup const bfloat4*>(wb+16*LD+s*16),*reinterpret_cast<threadgroup const bfloat4*>(wb+24*LD+s*16));
                q4a_gu_mma(d0,d1,a[s],b0,b1);
                const vec<bfloat,8> b2(*reinterpret_cast<threadgroup const bfloat4*>(wb+32*LD+s*16),*reinterpret_cast<threadgroup const bfloat4*>(wb+40*LD+s*16));
                const vec<bfloat,8> b3(*reinterpret_cast<threadgroup const bfloat4*>(wb+48*LD+s*16),*reinterpret_cast<threadgroup const bfloat4*>(wb+56*LD+s*16));
                q4a_gu_mma(d2,d3,a[s],b2,b3);
            }
            Q4A_UNROLL for(short s=0;s<4;++s)a[s]=an[s];
        }
        if(more)q4a_unpack_group32(raw,float(sraw),float(braw),ws+((it+1)&1)*TILE+lj*LD+lk);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(live<=0)return;
    Q4A_UNROLL for(short h=0;h<2;++h) {
        const uint r=m0+fc.y+h*8;
        if(r>=rows)continue;
        const uint entry=list[r],row=entry/Q4_ACTIVE;
        if(!((p[5+row/32]>>(row%32))&1))continue;
        device Out* out=y+ulong(entry)*N+c0+fc.x;
        if(Pair) {
            Q4A_UNROLL for(short e=0;e<4;++e) {
                const float g0=mlx_bf(d0[h*4+e]),u0=mlx_bf(d1[h*4+e]);
                const float g1=mlx_bf(d2[h*4+e]),u1=mlx_bf(d3[h*4+e]);
                out[e]=Out(mlx_bf(mlx_bf(g0*mlx_sigmoid_bf(g0))*u0));
                out[16+e]=Out(mlx_bf(mlx_bf(g1*mlx_sigmoid_bf(g1))*u1));
            }
        } else {
            Q4A_UNROLL for(short e=0;e<4;++e) {
                out[e]=Out(mlx_bf(d0[h*4+e]));out[16+e]=Out(mlx_bf(d1[h*4+e]));
                out[32+e]=Out(mlx_bf(d2[h*4+e]));out[48+e]=Out(mlx_bf(d3[h*4+e]));
            }
        }
    }
}
[[max_total_threads_per_threadgroup(128)]] kernel void q4a_expert_gu_s16_bf(device const uchar* gate [[buffer(0)]],
    device const uchar* up [[buffer(1)]],device const bfloat* x [[buffer(2)]],device const uint* lists [[buffer(3)]],
    device const uint* counts [[buffer(4)]],device const uint* tiles [[buffer(5)]],device bfloat* y [[buffer(6)]],
    constant uint* p [[buffer(7)]],uint2 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    if(g.y>=tiles[0])return;
    threadgroup bfloat ws[2*64*72];
    q4a_expert_s16_body<true,bfloat>(gate,up,x,lists,counts,tiles,y,p,g,sg,ushort(lane),ws);
}
#define Q4A_EXPERT_DOWN_S16(Name,Out) \
[[max_total_threads_per_threadgroup(128)]] kernel void Name(device const uchar* w [[buffer(0)]], \
    device const bfloat* x [[buffer(1)]],device const uint* lists [[buffer(2)]], \
    device const uint* counts [[buffer(3)]],device const uint* tiles [[buffer(4)]],device Out* y [[buffer(5)]], \
    constant uint* p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    if(g.y>=tiles[0])return; \
    threadgroup bfloat ws[2*64*72]; \
    q4a_expert_s16_body<false,Out>(w,w,x,lists,counts,tiles,y,p,g,sg,ushort(lane),ws); \
}
Q4A_EXPERT_DOWN_S16(q4a_expert_down_s16,float)
Q4A_EXPERT_DOWN_S16(q4a_expert_down_s16_bf,bfloat)
#undef Q4A_EXPERT_DOWN_S16
// NAX fragment helpers shared by the production 16-row dense tile and the
// diagnostic schedules: one 16x16 BF16 fragment per lane group (MLX's
// BaseNAXFrag coordinates) and one 16x32x16 tensor op per call.
inline short2 q4a_frag_coord(ushort lane) {
    const short q=short(lane>>2);
    return short2(((q&2)|(short(lane)&1))*4,(q&4)|((short(lane)>>1)&3));
}
template<bool Relaxed>
__attribute__((always_inline)) inline void q4a_mma16(thread vec<float,8>& c0,thread vec<float,8>& c1,thread const vec<bfloat,8>& a,
    thread const vec<bfloat,8>& b0,thread const vec<bfloat,8>& b1) {
    constexpr auto desc=matmul2d_descriptor(16,32,16,false,true,Relaxed,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroup> op;
    auto ca=op.template get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    auto cb=op.template get_right_input_cooperative_tensor<bfloat,bfloat,float>();
    auto cc=op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ca)>,remove_addrspace_t<decltype(cb)>,float>();
    #pragma unroll
    for(short i=0;i<8;++i) {ca[i]=a[i];cb[i]=b0[i];cb[8+i]=b1[i];cc[i]=c0[i];cc[8+i]=c1[i];}
    op.run(ca,cb,cc);
    #pragma unroll
    for(short i=0;i<8;++i) {c0[i]=cc[i];c1[i]=cc[8+i];}
}
// One 16x16 fragment (rows fc.y, fc.y+8; columns fc.x..fc.x+3) of a row-major
// matrix in device or threadgroup memory.
template<typename P>
__attribute__((always_inline)) inline vec<bfloat,8> q4a_frag(P src,uint stride,short2 fc) {
    vec<bfloat,8> v;
    Q4A_UNROLL for(short r=0;r<2;++r)Q4A_UNROLL for(short e=0;e<4;++e)v[r*4+e]=src[(fc.y+r*8)*stride+fc.x+e];
    return v;
}
#ifdef PADDOCK_KERNEL_DIAGNOSTICS
inline void q4a_unpack_group16(uint2 words,float scale,float bias,threadgroup bfloat* dst) {
    #pragma unroll
    for(uint word=0;word<2;++word) {
        uint codes=words[word];
        float4 lo=float4(codes&15,(codes>>4)&15,(codes>>8)&15,(codes>>12)&15);
        float4 hi=float4((codes>>16)&15,(codes>>20)&15,(codes>>24)&15,codes>>28);
        *reinterpret_cast<threadgroup bfloat4*>(dst+word*8)=bfloat4(fma(lo,float4(scale),float4(bias)));
        *reinterpret_cast<threadgroup bfloat4*>(dst+word*8+4)=bfloat4(fma(hi,float4(scale),float4(bias)));
    }
}
// q4a_expert_prefetch's operands, dequantization and K order with a
// configurable thread count (Threads/32 SIMD groups on one BM x 64 tile) and
// optional double-buffered staging (one barrier per K step: step s+1 is
// staged into the other buffer while step s's matmul runs).
template<uint BM,uint Threads,bool Double>
inline void q4a_expert_db(device const uchar* w,device const bfloat* x,
    device const uint* lists,device const uint* counts,device const uint* tiles,
    device float* y,constant uint* p,uint2 g,uint tid,threadgroup bfloat* a,threadgroup bfloat* b) {
    constexpr uint BN=64,BK=64,Pad=8,AL=(BM*BK+Threads*4-1)/(Threads*4),Per=BN*BK/Threads;
    constexpr uint AS=BM*(BK+Pad),BS=BN*(BK+Pad);
    static_assert(Per==32 || Per==16,"one 16- or 32-value group slice per thread");
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y];
    uint count=min(BM,counts[expert]-first);
    constexpr auto desc=matmul2d_descriptor(BM,BN,BK,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<Threads/32>> op;
    auto at0=tensor(a,extents<int,BK,BM>(),array<int,2>{1,BK+Pad});
    auto bt0=tensor(b,extents<int,BK,BN>(),array<int,2>{1,BK+Pad});
    auto at1=tensor(a+(Double ? AS : 0),extents<int,BK,BM>(),array<int,2>{1,BK+Pad});
    auto bt1=tensor(b+(Double ? BS : 0),extents<int,BK,BN>(),array<int,2>{1,BK+Pad});
    auto acc=op.template get_destination_cooperative_tensor<decltype(at0),decltype(bt0),float>();
    for(uint i=0;i<acc.get_capacity();++i)acc[i]=0;
    ulong input_offsets[AL];
    for(uint i=tid*4,j=0;j<AL;i+=Threads*4,++j) {
        uint r=i/BK;
        uint entry=(i<BM*BK && r<count) ? lists[expert*p[2]+first+r] : p[2];
        input_offsets[j]=entry<p[2] ? ulong(p[3] ? entry : entry/Q4_ACTIVE)*p[0]+i%BK : ULONG_MAX;
    }
    const uint col=g.x*BN+tid*Per/BK,koff=tid*Per%BK;
    const bool live=col<p[1];
    const ulong wbase=(ulong(expert)*p[1]+min(col,p[1]-1))*p[0]+koff;
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(p[0])*p[1]*Q4_EXPERTS/2);
    device const bfloat* biases=scales+ulong(p[0])*p[1]*Q4_EXPERTS/Q4_GROUP;
    bfloat4 av[AL];uint4 words=0;float scale=0,bias=0;
    auto fetch=[&](uint base) {
        #pragma unroll
        for(uint j=0;j<AL;++j) {
            av[j]=0;
            if(input_offsets[j]!=ULONG_MAX)av[j]=*reinterpret_cast<device const bfloat4*>(x+input_offsets[j]+base);
        }
        if(live) {
            ulong at=wbase+base;
            if(Per==32)words=*reinterpret_cast<device const uint4*>(w+at/2);
            else words.xy=*reinterpret_cast<device const uint2*>(w+at/2);
            scale=float(scales[at/Q4_GROUP]);bias=float(biases[at/Q4_GROUP]);
        }
    };
    auto stage=[&](threadgroup bfloat* sa,threadgroup bfloat* sb) {
        #pragma unroll
        for(uint j=0;j<AL;++j) {
            uint i=tid*4+j*Threads*4;
            if(i<BM*BK)*reinterpret_cast<threadgroup bfloat4*>(sa+(i/BK)*(BK+Pad)+i%BK)=av[j];
        }
        threadgroup bfloat* dst=sb+(tid*Per/BK)*(BK+Pad)+koff;
        if(Per==32)q4a_unpack_group32(words,scale,bias,dst);
        else q4a_unpack_group16(words.xy,scale,bias,dst);
    };
    fetch(0);
    if(Double) {
        stage(a,b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint parity=0;
        for(uint base=0;base<p[0];base+=BK) {
            const bool more=base+BK<p[0];
            if(more)fetch(base+BK);
            if(parity==0)op.run(at0,bt0,acc);else op.run(at1,bt1,acc);
            if(more) {
                if(parity==0)stage(a+AS,b+BS);else stage(a,b);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            parity^=1;
        }
    } else {
        for(uint base=0;base<p[0];base+=BK) {
            stage(a,b);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(base+BK<p[0])fetch(base+BK);
            op.run(at0,bt0,acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for(auto it=acc.begin();it!=acc.end();++it) {
        auto ij=it.get_multidimensional_index();uint c=g.x*BN+ij[0];
        if(it.is_valid_element() && ij[1]<count && c<p[1]) {
            uint entry=lists[expert*p[2]+first+ij[1]];
            uint row=entry/Q4_ACTIVE;
            if((p[5+row/32]>>(row%32))&1)y[ulong(entry)*p[1]+c]=mlx_bf(*it);
        }
    }
}
#define Q4A_EXPERT_DB32(Name,Double) \
kernel void Name(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device const uint* lists [[buffer(2)]],device const uint* counts [[buffer(3)]],device const uint* tiles [[buffer(4)]], \
    device float* y [[buffer(5)]],constant uint* p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    if(g.y>=tiles[0])return; \
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y]; \
    if(expert>=Q4_EXPERTS || first>=counts[expert])return; \
    threadgroup bfloat a[(Double ? 2 : 1)*32*72],b[(Double ? 2 : 1)*64*72]; \
    device const bfloat* packed=reinterpret_cast<device const bfloat*>(x); \
    if(counts[expert]-first<=8)q4a_expert_db<8,128,Double>(w,packed,lists,counts,tiles,y,p,g,tid,a,b); \
    else if(counts[expert]-first<=16)q4a_expert_db<16,128,Double>(w,packed,lists,counts,tiles,y,p,g,tid,a,b); \
    else q4a_expert_db<32,128,Double>(w,packed,lists,counts,tiles,y,p,g,tid,a,b); \
}
Q4A_EXPERT_DB32(q4a_expert_mm_db32,true)
Q4A_EXPERT_DB32(q4a_expert_mm_sb32,false)
#undef Q4A_EXPERT_DB32
// 64-row tiles (q4a_expert_tiles64) on eight SIMD groups; partial tiles run
// the whole 64-row matmul on zero rows.
#define Q4A_EXPERT_W64(Name,Double) \
kernel void Name(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device const uint* lists [[buffer(2)]],device const uint* counts [[buffer(3)]],device const uint* tiles [[buffer(4)]], \
    device float* y [[buffer(5)]],constant uint* p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    if(g.y>=tiles[0])return; \
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y]; \
    if(expert>=Q4_EXPERTS || first>=counts[expert])return; \
    threadgroup bfloat a[(Double ? 2 : 1)*64*72],b[(Double ? 2 : 1)*64*72]; \
    device const bfloat* packed=reinterpret_cast<device const bfloat*>(x); \
    q4a_expert_db<64,256,Double>(w,packed,lists,counts,tiles,y,p,g,tid,a,b); \
}
Q4A_EXPERT_W64(q4a_expert_mm_w64,false)
#undef Q4A_EXPERT_W64
// q4a_expert_prefetch's operands, dequantization and K order, but every SIMD
// group runs its own BM x 32 matmul on a 32-column slice of the staged tile
// (BN/32 SIMD groups) instead of one cooperative BM x BN matmul over four:
// each SIMD's MMA reuses its staged operands across twice the outputs. Each
// thread dequantizes one column's 64-value K step (one affine group).
template<uint BM,uint BN>
inline void q4a_expert_sg(device const uchar* w,device const bfloat* x,
    device const uint* lists,device const uint* counts,device const uint* tiles,
    device float* y,constant uint* p,uint2 g,uint tid,threadgroup bfloat* a,threadgroup bfloat* b) {
    constexpr uint BK=64,Pad=8,Threads=BN,AL=(BM*BK+Threads*4-1)/(Threads*4);
    // One affine group per thread per K step: Qwen4's 64-value groups only
    // (this diagnostic is compiled into the Flash Next library too).
    if(Q4_GROUP!=BK)return;
    const uint sg=tid/32;
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y];
    uint count=min(BM,counts[expert]-first);
    auto at=tensor(a,extents<int,BK,BM>(),array<int,2>{1,BK+Pad});
    auto bt=tensor(b+sg*32*(BK+Pad),extents<int,BK,32>(),array<int,2>{1,BK+Pad});
    constexpr auto desc=matmul2d_descriptor(BM,32,BK,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<1>> op;
    auto acc=op.template get_destination_cooperative_tensor<decltype(at),decltype(bt),float>();
    for(uint i=0;i<acc.get_capacity();++i)acc[i]=0;
    ulong input_offsets[AL];
    for(uint i=tid*4,j=0;j<AL;i+=Threads*4,++j) {
        uint r=i/BK;
        uint entry=(i<BM*BK && r<count) ? lists[expert*p[2]+first+r] : p[2];
        input_offsets[j]=entry<p[2] ? ulong(p[3] ? entry : entry/Q4_ACTIVE)*p[0]+i%BK : ULONG_MAX;
    }
    const uint col=g.x*BN+tid;
    const bool live=col<p[1];
    const ulong wbase=(ulong(expert)*p[1]+min(col,p[1]-1))*p[0];
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(p[0])*p[1]*Q4_EXPERTS/2);
    device const bfloat* biases=scales+ulong(p[0])*p[1]*Q4_EXPERTS/Q4_GROUP;
    bfloat4 av[AL];uint4 lo=0,hi=0;float scale=0,bias=0;
    auto fetch=[&](uint base) {
        #pragma unroll
        for(uint j=0;j<AL;++j) {
            av[j]=0;
            if(input_offsets[j]!=ULONG_MAX)av[j]=*reinterpret_cast<device const bfloat4*>(x+input_offsets[j]+base);
        }
        if(live) {
            ulong at=wbase+base;
            lo=*reinterpret_cast<device const uint4*>(w+at/2);
            hi=*reinterpret_cast<device const uint4*>(w+at/2+16);
            scale=float(scales[at/Q4_GROUP]);bias=float(biases[at/Q4_GROUP]);
        }
    };
    auto stage=[&]() {
        #pragma unroll
        for(uint j=0;j<AL;++j) {
            uint i=tid*4+j*Threads*4;
            if(i<BM*BK)*reinterpret_cast<threadgroup bfloat4*>(a+(i/BK)*(BK+Pad)+i%BK)=av[j];
        }
        q4a_unpack_group32(lo,scale,bias,b+tid*(BK+Pad));
        q4a_unpack_group32(hi,scale,bias,b+tid*(BK+Pad)+32);
    };
    fetch(0);
    for(uint base=0;base<p[0];base+=BK) {
        stage();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(base+BK<p[0])fetch(base+BK);
        op.run(at,bt,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(auto it=acc.begin();it!=acc.end();++it) {
        auto ij=it.get_multidimensional_index();uint c=g.x*BN+sg*32+ij[0];
        if(it.is_valid_element() && ij[1]<count && c<p[1]) {
            uint entry=lists[expert*p[2]+first+ij[1]];
            uint row=entry/Q4_ACTIVE;
            if((p[5+row/32]>>(row%32))&1)y[ulong(entry)*p[1]+c]=mlx_bf(*it);
        }
    }
}
#define Q4A_EXPERT_SG(Name,BN) \
kernel void Name(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device const uint* lists [[buffer(2)]],device const uint* counts [[buffer(3)]],device const uint* tiles [[buffer(4)]], \
    device float* y [[buffer(5)]],constant uint* p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    if(g.y>=tiles[0])return; \
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y]; \
    if(expert>=Q4_EXPERTS || first>=counts[expert])return; \
    threadgroup bfloat a[32*72],b[BN*72]; \
    device const bfloat* packed=reinterpret_cast<device const bfloat*>(x); \
    if(counts[expert]-first<=8)q4a_expert_sg<8,BN>(w,packed,lists,counts,tiles,y,p,g,tid,a,b); \
    else if(counts[expert]-first<=16)q4a_expert_sg<16,BN>(w,packed,lists,counts,tiles,y,p,g,tid,a,b); \
    else q4a_expert_sg<32,BN>(w,packed,lists,counts,tiles,y,p,g,tid,a,b); \
}
Q4A_EXPERT_SG(q4a_expert_mm_sg64,64)
Q4A_EXPERT_SG(q4a_expert_mm_sg128,128)
#undef Q4A_EXPERT_SG

// Dense A4G64 tile shaped after MLX's affine_qmm_t_nax (MLX, MIT; studied,
// not copied): 64x64 outputs per group, 2x2 SIMD groups of 32x32, K steps of
// one 64-wide quantization group. Only the dequantized weights pass through
// threadgroup memory; each lane loads its activation fragments straight from
// device memory, and each SIMD group issues 16x32x16 tensor ops in natural K
// order. Relaxed selects the tensor op's relaxed-precision mode.
template<bool Relaxed,uint Variant=0>
__attribute__((always_inline)) inline void q4a_nax_dense(device const uchar* w,device const bfloat* x,device float* y,constant uint* p,
    uint2 g,uint tid,uint sg,ushort lane,threadgroup bfloat* wt) {
    constexpr uint BK=64,LD=BK+8;
    const uint K=p[0],N=p[1],M=p[2];
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(K)*N/2);
    device const bfloat* biases=scales+ulong(K)*N/64;
    const uint row0=g.y*64+(sg>>1)*32,col0=(sg&1)*32,tile=g.x*64;
    const short2 fc=q4a_frag_coord(lane);
    vec<float,8> c00(0),c01(0),c10(0),c11(0);
    const uint lc=tid/2,lk=(tid%2)*32;
    const ulong wrow=ulong(min(tile+lc,N-1))*K+lk;
    device const bfloat* xa=x+ulong(min(row0,M-1))*K;
    for(uint k=0;k<K;k+=BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const ulong index=wrow+k;
            q4a_unpack_group32(*reinterpret_cast<device const uint4*>(w+index/2),
                float(scales[index/64]),float(biases[index/64]),wt+lc*LD+lk);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(disable)
        for(uint kk1=0;kk1<BK;kk1+=32) {
            const uint kb=k+kk1;
            vec<bfloat,8> a00=q4a_frag(xa+kb,K,fc),a01=q4a_frag(xa+kb+16,K,fc);
            vec<bfloat,8> a10=q4a_frag(xa+16*K+kb,K,fc),a11=q4a_frag(xa+16*K+kb+16,K,fc);
            threadgroup const bfloat* wb=wt+col0*LD+kk1;
            vec<bfloat,8> b00=q4a_frag(wb,LD,fc),b01=q4a_frag(wb+16,LD,fc);
            vec<bfloat,8> b10=q4a_frag(wb+16*LD,LD,fc),b11=q4a_frag(wb+16*LD+16,LD,fc);
            q4a_mma16<Relaxed>(c00,c01,a00,b00,b10);
            q4a_mma16<Relaxed>(c00,c01,a01,b01,b11);
            q4a_mma16<Relaxed>(c10,c11,a10,b00,b10);
            q4a_mma16<Relaxed>(c10,c11,a11,b01,b11);
        }
    }
    vec<float,8> cs[4]={c00,c01,c10,c11};
    Q4A_UNROLL for(uint f=0;f<4;++f)
        Q4A_UNROLL for(uint e=0;e<8;++e) {
            const uint row=row0+(f/2)*16+fc.y+(e/4)*8,col=tile+col0+(f%2)*16+fc.x+e%4;
            if(row<M && col<N)y[ulong(row)*N+col]=mlx_bf(cs[f][e]);
        }
}
// Pipelined variant (after the structure of MLX's qmm_t_nax_staged_impl):
// each SIMD group owns 32 rows x 64 columns; weights are double-buffered in
// threadgroup memory (fetched to registers a K step ahead, one barrier per
// step) and activation fragments are prefetched a step ahead in registers.
// BM/32 SIMD groups share each weight tile.
template<uint BM,bool Prefetch=true>
__attribute__((always_inline)) inline void q4a_nax_staged(device const uchar* w,device const bfloat* x,device float* y,
    constant uint* p,uint2 g,uint sg,ushort lane,threadgroup bfloat* ws) {
    constexpr short BN=64,BK=64,LD=BK+8,TILE=BN*LD,THREADS=BM,VALUES=BN*BK/THREADS,WORDS=VALUES/8;
    const uint K=p[0],N=p[1],M=p[2];
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(K)*N/2);
    device const bfloat* biases=scales+ulong(K)*N/64;
    const uint tid=sg*32+lane,tile=g.x*64,first=g.y*BM;
    // Loader: thread tid dequantizes VALUES consecutive values of one row.
    const uint lr=tid*VALUES/BK,lk=tid*VALUES%BK;
    const ulong lsrc=ulong(min(tile+lr,N-1))*K+lk;
    threadgroup bfloat* lds=ws+lr*LD+lk;
    vec<uint,WORDS> raw;float scale,bias;
    raw=*reinterpret_cast<device const vec<uint,WORDS>*>(w+lsrc/2);
    scale=float(scales[lsrc/64]);bias=float(biases[lsrc/64]);
    #define Q4A_STORE(DST) \
        Q4A_UNROLL for(short i=0;i<WORDS;++i) { \
            const uint c=raw[i]; \
            float4 lo=float4(c&15,(c>>4)&15,(c>>8)&15,(c>>12)&15); \
            float4 hi=float4((c>>16)&15,(c>>20)&15,(c>>24)&15,c>>28); \
            *reinterpret_cast<threadgroup bfloat4*>((DST)+i*8)=bfloat4(fma(lo,float4(scale),float4(bias))); \
            *reinterpret_cast<threadgroup bfloat4*>((DST)+i*8+4)=bfloat4(fma(hi,float4(scale),float4(bias))); \
        }
    Q4A_STORE(lds)
    const short2 fc=q4a_frag_coord(lane);
    const uint rows0=first+sg*32;
    device const bfloat* x00=x+ulong(min(rows0+fc.y,M-1))*K+fc.x;
    device const bfloat* x01=x+ulong(min(rows0+fc.y+8,M-1))*K+fc.x;
    device const bfloat* x10=x+ulong(min(rows0+16+fc.y,M-1))*K+fc.x;
    device const bfloat* x11=x+ulong(min(rows0+24+fc.y,M-1))*K+fc.x;
    vec<float,8> d00(0),d01(0),d02(0),d03(0),d10(0),d11(0),d12(0),d13(0);
    vec<bfloat,8> a[2][4];
    Q4A_UNROLL for(short s=0;s<4;++s) {
        a[0][s]=vec<bfloat,8>(*reinterpret_cast<device const bfloat4*>(x00+s*16),*reinterpret_cast<device const bfloat4*>(x01+s*16));
        a[1][s]=vec<bfloat,8>(*reinterpret_cast<device const bfloat4*>(x10+s*16),*reinterpret_cast<device const bfloat4*>(x11+s*16));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint it=0;
    for(uint k=0;k<K;k+=BK,++it) {
        const bool more=k+BK<K;
        if(more) {
            raw=*reinterpret_cast<device const vec<uint,WORDS>*>(w+(lsrc+k+BK)/2);
            scale=float(scales[(lsrc+k+BK)/64]);bias=float(biases[(lsrc+k+BK)/64]);
        }
        const uint kn=more?k+BK:k;
        vec<bfloat,8> an[2][4];
        if(Prefetch) {
            Q4A_UNROLL for(short s=0;s<4;++s) {
                an[0][s]=vec<bfloat,8>(*reinterpret_cast<device const bfloat4*>(x00+kn+s*16),*reinterpret_cast<device const bfloat4*>(x01+kn+s*16));
                an[1][s]=vec<bfloat,8>(*reinterpret_cast<device const bfloat4*>(x10+kn+s*16),*reinterpret_cast<device const bfloat4*>(x11+kn+s*16));
            }
        } else {
            Q4A_UNROLL for(short s=0;s<4;++s) {
                a[0][s]=vec<bfloat,8>(*reinterpret_cast<device const bfloat4*>(x00+k+s*16),*reinterpret_cast<device const bfloat4*>(x01+k+s*16));
                a[1][s]=vec<bfloat,8>(*reinterpret_cast<device const bfloat4*>(x10+k+s*16),*reinterpret_cast<device const bfloat4*>(x11+k+s*16));
            }
        }
        threadgroup const bfloat* wb=ws+(it&1)*TILE+fc.y*LD+fc.x;
        Q4A_UNROLL for(short s=0;s<4;++s) {
            vec<bfloat,8> b0=vec<bfloat,8>(*reinterpret_cast<threadgroup const bfloat4*>(wb+s*16),*reinterpret_cast<threadgroup const bfloat4*>(wb+8*LD+s*16));
            vec<bfloat,8> b1=vec<bfloat,8>(*reinterpret_cast<threadgroup const bfloat4*>(wb+16*LD+s*16),*reinterpret_cast<threadgroup const bfloat4*>(wb+24*LD+s*16));
            vec<bfloat,8> b2=vec<bfloat,8>(*reinterpret_cast<threadgroup const bfloat4*>(wb+32*LD+s*16),*reinterpret_cast<threadgroup const bfloat4*>(wb+40*LD+s*16));
            vec<bfloat,8> b3=vec<bfloat,8>(*reinterpret_cast<threadgroup const bfloat4*>(wb+48*LD+s*16),*reinterpret_cast<threadgroup const bfloat4*>(wb+56*LD+s*16));
            q4a_mma16<false>(d00,d01,a[0][s],b0,b1);
            q4a_mma16<false>(d10,d11,a[1][s],b0,b1);
            q4a_mma16<false>(d02,d03,a[0][s],b2,b3);
            q4a_mma16<false>(d12,d13,a[1][s],b2,b3);
        }
        if(Prefetch)Q4A_UNROLL for(short s=0;s<4;++s) {a[0][s]=an[0][s];a[1][s]=an[1][s];}
        if(more) {Q4A_STORE(ws+((it+1)&1)*TILE+lr*LD+lk)}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #undef Q4A_STORE
    vec<float,8> ds[8]={d00,d01,d02,d03,d10,d11,d12,d13};
    Q4A_UNROLL for(short f=0;f<8;++f)Q4A_UNROLL for(short e=0;e<8;++e) {
        const uint row=rows0+(f/4)*16+fc.y+(e/4)*8,col=tile+(f%4)*16+fc.x+e%4;
        if(row<M && col<N)y[ulong(row)*N+col]=mlx_bf(ds[f][e]);
    }
}
#define Q4A_NAX_STAGED(Name,BM,Prefetch) \
[[max_total_threads_per_threadgroup(BM)]] kernel void Name(device const uchar* w [[buffer(0)]],device const bfloat* x [[buffer(1)]], \
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup bfloat ws[2*64*72];q4a_nax_staged<BM,Prefetch>(w,x,y,p,g,sg,ushort(lane),ws); }
Q4A_NAX_STAGED(q4a_nax_staged64,64,true)
Q4A_NAX_STAGED(q4a_nax_staged128,128,true)
Q4A_NAX_STAGED(q4a_nax_staged128n,128,false)
#undef Q4A_NAX_STAGED
#define Q4A_NAX_DENSE(Name,Relaxed,Variant) \
[[max_total_threads_per_threadgroup(128)]] kernel void Name(device const uchar* w [[buffer(0)]],device const bfloat* x [[buffer(1)]],device float* y [[buffer(2)]], \
    constant uint* p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup bfloat wt[64*72];q4a_nax_dense<Relaxed,Variant>(w,x,y,p,g,tid,sg,ushort(lane),wt); }
Q4A_NAX_DENSE(q4a_nax_dense_exact,false,0)
Q4A_NAX_DENSE(q4a_nax_dense_relaxed,true,0)
#undef Q4A_NAX_DENSE
#endif
#ifdef PADDOCK_KERNEL_DIAGNOSTICS
// Cost ablation of q4a_expert_mm_prefetch (wrong outputs by design).
#define Q4A_EXPERT_ABLATE(M) \
kernel void q4a_expert_mm_ablate##M(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device const uint* lists [[buffer(2)]],device const uint* counts [[buffer(3)]],device const uint* tiles [[buffer(4)]], \
    device float* y [[buffer(5)]],constant uint* p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    if(g.y>=tiles[0])return; \
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y]; \
    if(expert>=Q4_EXPERTS || first>=counts[expert])return; \
    threadgroup bfloat a[32*72],b[64*72]; \
    device const bfloat* packed=reinterpret_cast<device const bfloat*>(x); \
    if(counts[expert]-first<=8)q4a_expert_prefetch<8,M>(w,packed,lists,counts,tiles,y,p,g,tid,a,b); \
    else if(counts[expert]-first<=16)q4a_expert_prefetch<16,M>(w,packed,lists,counts,tiles,y,p,g,tid,a,b); \
    else q4a_expert_prefetch<32,M>(w,packed,lists,counts,tiles,y,p,g,tid,a,b); \
}
Q4A_EXPERT_ABLATE(1)
Q4A_EXPERT_ABLATE(2)
#undef Q4A_EXPERT_ABLATE
#endif
#ifdef PADDOCK_KERNEL_DIAGNOSTICS
// 64-row tiles (q4a_expert_tiles64): a heavily routed expert dequantizes each
// weight tile once per 64 rows instead of per 32. Same contraction per element.
kernel void q4a_expert_mm_prefetch64(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uint* lists [[buffer(2)]],device const uint* counts [[buffer(3)]],device const uint* tiles [[buffer(4)]],
    device float* y [[buffer(5)]],constant uint* p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if(g.y>=tiles[0])return;
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y];
    if(expert>=Q4_EXPERTS || first>=counts[expert])return;
    threadgroup bfloat a[64*72],b[64*72];
    device const bfloat* packed=reinterpret_cast<device const bfloat*>(x);
    uint rem=counts[expert]-first;
    if(rem<=8)q4a_expert_prefetch<8>(w,packed,lists,counts,tiles,y,p,g,tid,a,b);
    else if(rem<=16)q4a_expert_prefetch<16>(w,packed,lists,counts,tiles,y,p,g,tid,a,b);
    else if(rem<=32)q4a_expert_prefetch<32>(w,packed,lists,counts,tiles,y,p,g,tid,a,b);
    else q4a_expert_prefetch<64>(w,packed,lists,counts,tiles,y,p,g,tid,a,b);
}
#endif

#ifdef PADDOCK_KERNEL_DIAGNOSTICS
// Expert-major 64-row schedule for gate/up weight-reuse diagnostics.
kernel void q4a_expert_tiles64(device const uint* counts [[buffer(0)]],device uint* tiles [[buffer(1)]],
    constant uint* p [[buffer(2)]],uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sums[16],offsets[16];
    uint num=tid<p[0] ? (counts[tid]+63)/64 : 0,off=simd_prefix_exclusive_sum(num),sum=simd_sum(num);
    if(lane==0)sums[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0) {
        uint v=lane<16 ? sums[lane] : 0,prefix=simd_prefix_exclusive_sum(v);
        uint total=simd_sum(v);
        if(lane<16)offsets[lane]=prefix;
        if(lane==0)tiles[0]=total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=0;j<num;++j){uint out=offsets[sg]+off+j;tiles[1+2*out]=tid;tiles[2+2*out]=j*64;}
}
kernel void q4a_expert_mm_rows64(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
    device const uint* lists [[buffer(2)]],device const uint* counts [[buffer(3)]],device const uint* tiles [[buffer(4)]],
    device float* y [[buffer(5)]],constant uint* p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if(g.y>=tiles[0])return;
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y];
    if(expert>=Q4_EXPERTS || first>=counts[expert])return;
    threadgroup bfloat a[64*72],b[64*72];
    if(counts[expert]-first<=8)q4a_expert_matrix<8,64,64,true,8,true>(w,x,lists,counts,tiles,y,p,g,tid,a,b);
    else if(counts[expert]-first<=16)q4a_expert_matrix<16,64,64,true,8,true>(w,x,lists,counts,tiles,y,p,g,tid,a,b);
    else if(counts[expert]-first<=32)q4a_expert_matrix<32,64,64,true,8,true>(w,x,lists,counts,tiles,y,p,g,tid,a,b);
    else q4a_expert_matrix<64,64,64,true,8,true>(w,x,lists,counts,tiles,y,p,g,tid,a,b);
}

// Register-resident operand experiment: unpack directly into MPP fragments,
// avoiding shared-memory staging and its two barriers per K step.
inline void q4a_expert_register(device const uchar* w,device const bfloat* x,
    device const uint* lists,device const uint* counts,device const uint* tiles,
    device float* y,constant uint* p,uint2 g,uint sg) {
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y]+(sg/2)*16;
    if(first>=counts[expert])return;
    uint count=min(16u,counts[expert]-first),column=g.x*64+(sg%2)*32;
    constexpr auto desc=matmul2d_descriptor(16,32,32,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroup> op;
    auto a=op.template get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    auto b=op.template get_right_input_cooperative_tensor<bfloat,bfloat,float>();
    auto acc=op.template get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
    for(uint i=0;i<acc.get_capacity();++i)acc[i]=0;
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(p[0])*p[1]*Q4_EXPERTS/2);
    device const bfloat* biases=scales+ulong(p[0])*p[1]*Q4_EXPERTS/Q4_GROUP;
    for(uint base=0;base<p[0];base+=32) {
        for(auto it=a.begin();it!=a.end();++it)if(it.is_valid_element()) {
            auto ij=it.get_multidimensional_index();
            uint entry=ij[1]<count ? lists[expert*p[2]+first+ij[1]] : p[2];
            *it=entry<p[2] ? x[ulong(p[3] ? entry : entry/Q4_ACTIVE)*p[0]+base+ij[0]] : bfloat(0);
        }
        for(auto it=b.begin();it!=b.end();++it)if(it.is_valid_element()) {
            auto ij=it.get_multidimensional_index();uint col=column+ij[1];
            bfloat value=0;
            if(col<p[1]) {
                ulong pos=(ulong(expert)*p[1]+col)*p[0]+base+ij[0];
                uint code=(reinterpret_cast<device const uint*>(w)[pos/8]>>((pos%8)*4))&15;
                value=bfloat(fma(float(code),float(scales[pos/Q4_GROUP]),float(biases[pos/Q4_GROUP])));
            }
            *it=value;
        }
        op.run(a,b,acc);
    }
    for(auto it=acc.begin();it!=acc.end();++it)if(it.is_valid_element()) {
        auto ij=it.get_multidimensional_index();uint col=column+ij[0];
        if(ij[1]<count && col<p[1]) {
            uint entry=lists[expert*p[2]+first+ij[1]],row=entry/Q4_ACTIVE;
            if((p[5+row/32]>>(row%32))&1)y[ulong(entry)*p[1]+col]=mlx_bf(*it);
        }
    }
}
kernel void q4a_expert_mm_register(device const uchar* w [[buffer(0)]],device const bfloat* x [[buffer(1)]],
    device const uint* lists [[buffer(2)]],device const uint* counts [[buffer(3)]],device const uint* tiles [[buffer(4)]],
    device float* y [[buffer(5)]],constant uint* p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    if(g.y>=tiles[0])return;
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y];
    if(expert>=Q4_EXPERTS || first>=counts[expert])return;
    q4a_expert_register(w,x,lists,counts,tiles,y,p,g,sg);
}

// Fewer participating SIMD groups give each group a larger output tile.
#define Q4A_EXPERT_GROUPS(Name,T,P,Masked) \
kernel void Name(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device const uint* lists [[buffer(2)]],device const uint* counts [[buffer(3)]],device const uint* tiles [[buffer(4)]], \
    device float* y [[buffer(5)]],constant uint* p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    if(g.y>=tiles[0])return; \
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y]; \
    if(expert>=Q4_EXPERTS || first>=counts[expert])return; \
    threadgroup bfloat a[32*(64+P)],b[64*(64+P)]; \
    if(counts[expert]-first<=8)q4a_expert_matrix<8,64,64,true,P,true,32,T,Masked>(w,x,lists,counts,tiles,y,p,g,tid,a,b); \
    else if(counts[expert]-first<=16)q4a_expert_matrix<16,64,64,true,P,true,32,T,Masked>(w,x,lists,counts,tiles,y,p,g,tid,a,b); \
    else q4a_expert_matrix<32,64,64,true,P,true,32,T,Masked>(w,x,lists,counts,tiles,y,p,g,tid,a,b); \
}
Q4A_EXPERT_GROUPS(q4a_expert_mm_sg1,32,8,false)
Q4A_EXPERT_GROUPS(q4a_expert_mm_sg2,64,8,false)
Q4A_EXPERT_GROUPS(q4a_expert_mm_pad4,128,4,false)
Q4A_EXPERT_GROUPS(q4a_expert_mm_pad16,128,16,false)
Q4A_EXPERT_GROUPS(q4a_expert_mm_masked,128,8,true)
#undef Q4A_EXPERT_GROUPS

// Vary only the cooperative B-loader's ownership; matrix shape/order stay fixed.
#define Q4A_EXPERT_LOAD(Name,L) \
kernel void Name(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device const uint* lists [[buffer(2)]],device const uint* counts [[buffer(3)]],device const uint* tiles [[buffer(4)]], \
    device float* y [[buffer(5)]],constant uint* p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    if(g.y>=tiles[0])return; \
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y]; \
    if(expert>=Q4_EXPERTS || first>=counts[expert])return; \
    threadgroup bfloat a[32*72],b[64*72]; \
    if(counts[expert]-first<=8)q4a_expert_matrix<8,64,64,true,8,true,L>(w,x,lists,counts,tiles,y,p,g,tid,a,b); \
    else if(counts[expert]-first<=16)q4a_expert_matrix<16,64,64,true,8,true,L>(w,x,lists,counts,tiles,y,p,g,tid,a,b); \
    else q4a_expert_matrix<32,64,64,true,8,true,L>(w,x,lists,counts,tiles,y,p,g,tid,a,b); \
}
Q4A_EXPERT_LOAD(q4a_expert_mm_load4,4)
Q4A_EXPERT_LOAD(q4a_expert_mm_load8,8)
#undef Q4A_EXPERT_LOAD

// Candidate only: widen K to amortize staging barriers. Keep routing, row
// masks and BF16 boundaries; exact arithmetic still requires qualification.
#define Q4A_EXPERT_K128(Name,BN) \
kernel void Name(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device const uint* lists [[buffer(2)]],device const uint* counts [[buffer(3)]],device const uint* tiles [[buffer(4)]], \
    device float* y [[buffer(5)]],constant uint* p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    if(g.y>=tiles[0])return; \
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y]; \
    if(expert>=Q4_EXPERTS || first>=counts[expert])return; \
    threadgroup bfloat a[32*136],b[BN*136]; \
    if(counts[expert]-first<=8)q4a_expert_matrix<8,BN,128,true,8,true>(w,x,lists,counts,tiles,y,p,g,tid,a,b); \
    else if(counts[expert]-first<=16)q4a_expert_matrix<16,BN,128,true,8,true>(w,x,lists,counts,tiles,y,p,g,tid,a,b); \
    else q4a_expert_matrix<32,BN,128,true,8,true>(w,x,lists,counts,tiles,y,p,g,tid,a,b); \
}
Q4A_EXPERT_K128(q4a_expert_mm_k128_n32,32)
Q4A_EXPERT_K128(q4a_expert_mm_k128_n64,64)
#undef Q4A_EXPERT_K128
#endif

// Compact sorted inputs let TensorOps read A directly from device memory.
// Only B is staged per output tile. Offsets are an exclusive scan of the
// actual counts (no padded expert rows and no CPU routing synchronization).
kernel void q4a_expert_offsets(device const uint* counts [[buffer(0)]],device uint* offsets [[buffer(1)]],
    constant uint* p [[buffer(2)]],uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sums[16],prefixes[16];
    uint count=counts[tid],prefix=simd_prefix_exclusive_sum(count);
    uint sum=simd_sum(count);
    if(lane==0)sums[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0) {
        uint v=lane<16 ? sums[lane] : 0;
        uint off=simd_prefix_exclusive_sum(v);
        if(lane<16)prefixes[lane]=off;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    offsets[tid]=prefixes[sg]+prefix;
}
#ifdef PADDOCK_KERNEL_DIAGNOSTICS
// Rejected serving candidate: retained only for exact cost diagnostics.
// Build compact input offsets and a 64-row schedule together. Only the down
// projection uses this schedule; gate/up keep their existing 32-row tiles.
kernel void q4a_expert_plan64(device const uint* counts [[buffer(0)]],device uint* offsets [[buffer(1)]],
    device uint* tiles [[buffer(2)]],constant uint* p [[buffer(3)]],uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint2 sums[16],prefixes[16];
    // A 33..48-row remainder is cheaper as 32 + 8/16 than a padded 64.
    // Use 64 only when it replaces two full 32-row matrix operations.
    uint count=counts[tid],full=count/64,tail=count%64;
    uint num=full+(tail>48 ? 1 : (tail+31)/32);
    uint2 prefix=uint2(simd_prefix_exclusive_sum(count),simd_prefix_exclusive_sum(num));
    uint2 sum=uint2(simd_sum(count),simd_sum(num));
    if(lane==0)sums[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0) {
        uint2 v=lane<16 ? sums[lane] : uint2(0);
        uint2 off=uint2(simd_prefix_exclusive_sum(v.x),simd_prefix_exclusive_sum(v.y));
        uint total=simd_sum(v.y);
        if(lane<16)prefixes[lane]=off;
        if(lane==0)tiles[0]=total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix+=prefixes[sg];offsets[tid]=prefix.x;
    for(uint j=0;j<num;++j) {
        uint out=prefix.y+j;tiles[1+2*out]=tid;
        tiles[2+2*out]=j<full ? j*64 : full*64+(j-full)*32;
    }
}
#endif
kernel void q4a_expert_pack(device const float* x [[buffer(0)]],device const uint* lists [[buffer(1)]],
    device const uint* counts [[buffer(2)]],device const uint* tiles [[buffer(3)]],
    device const uint* offsets [[buffer(4)]],device bfloat* sorted [[buffer(5)]],
    constant uint* p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    if(g.y>=tiles[0])return;
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y],k=g.x*512+tid*4;
    if(expert>=Q4_EXPERTS || first>=counts[expert] || k>=p[0])return;
    uint count=min(32u,counts[expert]-first);
    for(uint r=0;r<count;++r) {
        uint entry=lists[expert*p[2]+first+r];
        if(entry>=p[2])continue;
        ulong src=ulong(p[3] ? entry : entry/Q4_ACTIVE)*p[0]+k;
        ulong dst=ulong(offsets[expert]+first+r)*p[0]+k;
        *reinterpret_cast<device bfloat4*>(sorted+dst)=bfloat4(*reinterpret_cast<device const float4*>(x+src));
    }
}
#ifdef PADDOCK_KERNEL_DIAGNOSTICS
kernel void q4a_expert_pack64(device const float* x [[buffer(0)]],device const uint* lists [[buffer(1)]],
    device const uint* counts [[buffer(2)]],device const uint* tiles [[buffer(3)]],
    device const uint* offsets [[buffer(4)]],device bfloat* sorted [[buffer(5)]],
    constant uint* p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    if(g.y>=tiles[0])return;
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y],k=g.x*512+tid*4;
    if(expert>=Q4_EXPERTS || first>=counts[expert] || k>=p[0])return;
    uint remain=counts[expert]-first,count=min(remain<=48 ? 32u : 64u,remain);
    for(uint r=0;r<count;++r) {
        uint entry=lists[expert*p[2]+first+r];
        if(entry>=p[2])continue;
        ulong src=ulong(p[3] ? entry : entry/Q4_ACTIVE)*p[0]+k;
        ulong dst=ulong(offsets[expert]+first+r)*p[0]+k;
        *reinterpret_cast<device bfloat4*>(sorted+dst)=bfloat4(*reinterpret_cast<device const float4*>(x+src));
    }
}
#endif
template<uint BM,typename Out=float>
inline void q4a_expert_direct(device const uchar* w,device bfloat* x,
    device const uint* lists,device const uint* counts,device const uint* tiles,
    device const uint* offsets,device Out* y,constant uint* p,uint2 g,uint tid,threadgroup bfloat* b) {
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y],count=min(BM,counts[expert]-first);
    auto at=tensor(x+ulong(offsets[expert])*p[0],extents<int,dynamic_extent,dynamic_extent>(p[0],counts[expert]),array<int,2>{1,int(p[0])});
    auto bt=tensor(b,extents<int,64,64>(),array<int,2>{1,72});
    constexpr auto desc=matmul2d_descriptor(BM,64,64,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<4>> op;
    auto acc=op.template get_destination_cooperative_tensor<decltype(at),decltype(bt),float>();
    for(uint i=0;i<acc.get_capacity();++i)acc[i]=0;
    for(uint base=0;base<p[0];base+=64) {
        for(uint i=tid*32;i<64*64;i+=128*32) {
            uint col=g.x*64+i/64,k=base+i%64;
            ulong pos=(ulong(expert)*p[1]+col)*p[0]+k;
            uint4 words=0;float scale=0,bias=0;
            if(col<p[1]) {
                words=*reinterpret_cast<device const uint4*>(w+pos/2);
                device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(p[0])*p[1]*Q4_EXPERTS/2);
                scale=float(scales[pos/Q4_GROUP]);bias=float(scales[ulong(p[0])*p[1]*Q4_EXPERTS/Q4_GROUP+pos/Q4_GROUP]);
            }
            q4a_unpack_group32(words,scale,bias,b+(i/64)*72+i%64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto input=at.slice<64,BM>(base,first);op.run(input,bt,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(auto it=acc.begin();it!=acc.end();++it) {
        auto ij=it.get_multidimensional_index();uint col=g.x*64+ij[0];
        if(it.is_valid_element() && ij[1]<count && col<p[1]) {
            uint entry=lists[expert*p[2]+first+ij[1]],row=entry/Q4_ACTIVE;
            if((p[5+row/32]>>(row%32))&1)y[ulong(entry)*p[1]+col]=Out(mlx_bf(*it));
        }
    }
}
kernel void q4a_expert_mm_direct(device const uchar* w [[buffer(0)]],device bfloat* x [[buffer(1)]],
    device const uint* lists [[buffer(2)]],device const uint* counts [[buffer(3)]],device const uint* tiles [[buffer(4)]],
    device const uint* offsets [[buffer(5)]],device float* y [[buffer(6)]],constant uint* p [[buffer(7)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    if(g.y>=tiles[0])return;
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y];
    if(expert>=Q4_EXPERTS || first>=counts[expert])return;
    threadgroup bfloat b[64*72];
    if(counts[expert]-first<=8)q4a_expert_direct<8>(w,x,lists,counts,tiles,offsets,y,p,g,tid,b);
    else if(counts[expert]-first<=16)q4a_expert_direct<16>(w,x,lists,counts,tiles,offsets,y,p,g,tid,b);
    else q4a_expert_direct<32>(w,x,lists,counts,tiles,offsets,y,p,g,tid,b);
}
kernel void q4a_expert_mm_direct_bf(device const uchar* w [[buffer(0)]],device bfloat* x [[buffer(1)]],
    device const uint* lists [[buffer(2)]],device const uint* counts [[buffer(3)]],device const uint* tiles [[buffer(4)]],
    device const uint* offsets [[buffer(5)]],device bfloat* y [[buffer(6)]],constant uint* p [[buffer(7)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    if(g.y>=tiles[0])return;
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y];
    if(expert>=Q4_EXPERTS || first>=counts[expert])return;
    threadgroup bfloat b[64*72];
    if(counts[expert]-first<=8)q4a_expert_direct<8,bfloat>(w,x,lists,counts,tiles,offsets,y,p,g,tid,b);
    else if(counts[expert]-first<=16)q4a_expert_direct<16,bfloat>(w,x,lists,counts,tiles,offsets,y,p,g,tid,b);
    else q4a_expert_direct<32,bfloat>(w,x,lists,counts,tiles,offsets,y,p,g,tid,b);
}

#ifdef PADDOCK_KERNEL_DIAGNOSTICS
kernel void q4a_expert_mm_direct64(device const uchar* w [[buffer(0)]],device bfloat* x [[buffer(1)]],
    device const uint* lists [[buffer(2)]],device const uint* counts [[buffer(3)]],device const uint* tiles [[buffer(4)]],
    device const uint* offsets [[buffer(5)]],device float* y [[buffer(6)]],constant uint* p [[buffer(7)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    if(g.y>=tiles[0])return;
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y];
    if(expert>=Q4_EXPERTS || first>=counts[expert])return;
    threadgroup bfloat b[64*72];
    if(counts[expert]-first<=8)q4a_expert_direct<8>(w,x,lists,counts,tiles,offsets,y,p,g,tid,b);
    else if(counts[expert]-first<=16)q4a_expert_direct<16>(w,x,lists,counts,tiles,offsets,y,p,g,tid,b);
    else if(counts[expert]-first<=48)q4a_expert_direct<32>(w,x,lists,counts,tiles,offsets,y,p,g,tid,b);
    else q4a_expert_direct<64>(w,x,lists,counts,tiles,offsets,y,p,g,tid,b);
}

// Defined in the shared MLX operations section of the same Metal library.
inline float mlx_sigmoid_bf(float v);
// Original paired contraction: gate/up retain separate compressed weight
// planes but share one activation tile and K traversal. The two accumulator
// fragments have the exact unfused shape/order. Retain BOTH BF16 projection
// boundaries before SwiGLU; only the intermediate device writes disappear.
// Dispatch fusion keeps the original per-thread resource footprint. Gate/up
// tiles share input packing and one launch, without duplicating model weights.
kernel void q4a_expert_gate_up_dispatch(device const uchar* gate [[buffer(0)]],device const uchar* up [[buffer(1)]],
    device const float* x [[buffer(2)]],device const uint* lists [[buffer(3)]],device const uint* counts [[buffer(4)]],
    device const uint* tiles [[buffer(5)]],device float* yg [[buffer(6)]],device float* yu [[buffer(7)]],
    constant uint* p [[buffer(8)]],uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    if(g.y>=tiles[0])return;
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y];
    if(expert>=Q4_EXPERTS || first>=counts[expert])return;
    device const uchar* w=g.z==0 ? gate : up;device float* y=g.z==0 ? yg : yu;
    threadgroup bfloat a[32*72],b[64*72];
    if(counts[expert]-first<=8)q4a_expert_matrix<8,64,64,true,8,true>(w,x,lists,counts,tiles,y,p,g.xy,tid,a,b);
    else if(counts[expert]-first<=16)q4a_expert_matrix<16,64,64,true,8,true>(w,x,lists,counts,tiles,y,p,g.xy,tid,a,b);
    else q4a_expert_matrix<32,64,64,true,8,true>(w,x,lists,counts,tiles,y,p,g.xy,tid,a,b);
}
template<uint BM>
inline void q4a_expert_gate_up(device const uchar* gate,device const uchar* up,
    device const bfloat* x,device const uint* lists,device const uint* counts,device const uint* tiles,
    device float* y,constant uint* p,uint2 g,uint tid,threadgroup bfloat* a,threadgroup bfloat* b) {
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y],count=min(BM,counts[expert]-first);
    auto at=tensor(a,extents<int,64,BM>(),array<int,2>{1,72});
    auto bt=tensor(b,extents<int,64,64>(),array<int,2>{1,72});
    auto ut=tensor(b+64*72,extents<int,64,64>(),array<int,2>{1,72});
    constexpr auto desc=matmul2d_descriptor(BM,64,64,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<4>> op;
    auto ag=op.template get_destination_cooperative_tensor<decltype(at),decltype(bt),float>();
    auto au=op.template get_destination_cooperative_tensor<decltype(at),decltype(bt),float>();
    for(uint i=0;i<ag.get_capacity();++i){ag[i]=0;au[i]=0;}
    for(uint base=0;base<p[0];base+=64) {
        for(uint i=tid*4;i<BM*64;i+=512) {
            uint r=i/64,k=base+i%64;
            uint entry=r<count ? lists[expert*p[2]+first+r] : p[2];
            bfloat4 v=0;
            if(entry<p[2])v=*reinterpret_cast<device const bfloat4*>(x+ulong(entry/Q4_ACTIVE)*p[0]+k);
            *reinterpret_cast<threadgroup bfloat4*>(a+r*72+i%64)=v;
        }
        // Stage both B tiles before either contraction. Two barriers per K
        // step, matching the separate kernel, instead of serializing uploads
        // between gate and up. Scratch is 22.5 KiB at the largest row tile.
        for(uint which=0;which<2;++which) {
            device const uchar* w=which==0 ? gate : up;
            for(uint i=tid*32;i<64*64;i+=128*32) {
                uint col=g.x*64+i/64,k=base+i%64;
                ulong index=(ulong(expert)*p[1]+col)*p[0]+k;
                uint4 words=0;float scale=0,bias=0;
                if(col<p[1]) {
                    words=*reinterpret_cast<device const uint4*>(w+index/2);
                    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(p[0])*p[1]*Q4_EXPERTS/2);
                    scale=float(scales[index/Q4_GROUP]);bias=float(scales[ulong(p[0])*p[1]*Q4_EXPERTS/Q4_GROUP+index/Q4_GROUP]);
                }
                q4a_unpack_group32(words,scale,bias,b+which*64*72+(i/64)*72+i%64);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(at,bt,ag);op.run(at,ut,au);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto gi=ag.begin();auto ui=au.begin();
    for(;gi!=ag.end();++gi,++ui) {
        auto ij=gi.get_multidimensional_index();uint col=g.x*64+ij[0];
        if(gi.is_valid_element() && ij[1]<count && col<p[1]) {
            uint entry=lists[expert*p[2]+first+ij[1]],row=entry/Q4_ACTIVE;
            if((p[5+row/32]>>(row%32))&1) {
                float gv=mlx_bf(*gi),uv=mlx_bf(*ui);
                y[ulong(entry)*p[1]+col]=mlx_bf(mlx_bf(gv*mlx_sigmoid_bf(gv))*uv);
            }
        }
    }
}
kernel void q4a_expert_gate_up_packed(device const uchar* gate [[buffer(0)]],device const uchar* up [[buffer(1)]],
    device const bfloat* x [[buffer(2)]],device const uint* lists [[buffer(3)]],device const uint* counts [[buffer(4)]],
    device const uint* tiles [[buffer(5)]],device float* y [[buffer(6)]],constant uint* p [[buffer(7)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    if(g.y>=tiles[0])return;
    uint expert=tiles[1+2*g.y],first=tiles[2+2*g.y];
    if(expert>=Q4_EXPERTS || first>=counts[expert])return;
    threadgroup bfloat a[32*72],b[128*72];
    if(counts[expert]-first<=8)q4a_expert_gate_up<8>(gate,up,x,lists,counts,tiles,y,p,g,tid,a,b);
    else if(counts[expert]-first<=16)q4a_expert_gate_up<16>(gate,up,x,lists,counts,tiles,y,p,g,tid,a,b);
    else q4a_expert_gate_up<32>(gate,up,x,lists,counts,tiles,y,p,g,tid,a,b);
}
// Matrix rows above already contain their activation. Only singleton/vector
// rows in a mixed pass still need SwiGLU after their original F32 contractions.
kernel void q4a_expert_swiglu_masked(device float* gate [[buffer(0)]],device const float* up [[buffer(1)]],
    constant uint* p [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    if(i>=p[2]*p[1] || ((p[5+i/p[1]/Q4_ACTIVE/32]>>((i/p[1]/Q4_ACTIVE)%32))&1))return;
    gate[i]=mlx_bf(mlx_bf(gate[i]*mlx_sigmoid_bf(gate[i]))*up[i]);
}
#endif

// 32x32 output tiles stage only 4 KiB of BF16 operands. No full-plane
// dequantization and no padded workspace allocation. This is the initial
// correctness path; grouped expert prefill / shape elections remain gated.
kernel void q4a_mm(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    x+=ulong(p[6])*p[0];y+=ulong(p[6])*p[1];
    threadgroup bfloat a[1024],b[1024];
    auto at=tensor(a,extents<int,32,32>(),array<int,2>{1,32});
    auto bt=tensor(b,extents<int,32,32>(),array<int,2>{1,32});
    constexpr auto desc=matmul2d_descriptor(32,32,32,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<4>> op;
    auto acc=op.get_destination_cooperative_tensor<decltype(at),decltype(bt),float>();
    auto total=op.get_destination_cooperative_tensor<decltype(at),decltype(bt),float>();
    auto subtotal=op.get_destination_cooperative_tensor<decltype(at),decltype(bt),float>();
    for(uint i=0;i<total.get_capacity();++i)total[i]=0;
    uint parts=p[5],lanes=parts>=32 ? 32 : min(parts,8u),span=p[0]/parts;
    // Keep the reference's BF16 partial/join boundary. This sequential
    // per-tile baseline is a correctness seam; parallel split-K is still
    // a performance target, not an established SOTA election.
    for(uint lane=0;lane<lanes;++lane) {
      for(uint i=0;i<subtotal.get_capacity();++i)subtotal[i]=0;
      for(uint part=lane;part<parts;part+=lanes) {
       for(uint i=0;i<acc.get_capacity();++i)acc[i]=0;
       for(uint base=part*span;base<(part+1)*span;base+=32) {
        for(uint i=tid;i<1024;i+=128) {
            uint k=base+i%32,row=g.y*32+i/32,col=g.x*32+i/32;
            a[i]=bfloat(row<p[2] ? x[ulong(row)*p[0]+k] : 0);
            b[i]=bfloat(col<p[1] ? q4a_value(w,p[0],p[1],ulong(col)*p[0]+k,p[3],p[4]) : 0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);op.run(at,bt,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
       }
       for(uint i=0;i<subtotal.get_capacity();++i)subtotal[i]=q4a_partial_round(subtotal[i]+q4a_partial_round(acc[i]));
      }
      for(uint i=0;i<total.get_capacity();++i)total[i]=parts>=32 ? total[i]+subtotal[i] : q4a_partial_round(total[i]+subtotal[i]);
    }
    for(auto it=total.begin();it!=total.end();++it) {
        auto ij=it.get_multidimensional_index();uint col=g.x*32+ij[0],row=g.y*32+ij[1];
        if(it.is_valid_element() && col<p[1] && row<p[2])y[ulong(row)*p[1]+col]=mlx_bf(*it);
    }
}

// Original packed staging for the single-part dense contraction. Keep the
// baseline's 4 KiB operand footprint and 32x32 compute shape; larger dense
// tiles regressed the complete-model workload despite microbenchmark wins.
template<uint Bits,uint Reuse>
inline void q4a_dense_packed(device const uchar* w,device const float* x,device float* y,
    constant uint* p,uint2 g,uint tid,threadgroup bfloat* a,threadgroup bfloat* b) {
    // Reordered entry is retained only as a GPU test comparator; it did not
    // improve the full-model measurement over the packed baseline.
    if(Reuse>1) {
        uint nx=(p[1]+31)/32,ny=(p[2]+31)/32,index=g.y*nx+g.x;
        uint first=index/(nx*Reuse)*Reuse,height=min(Reuse,ny-first);
        uint local=index-first*nx;
        g=uint2(local/height,first+local%height);
    }
    x+=ulong(p[6])*p[0];y+=ulong(p[6])*p[1];
    auto at=tensor(a,extents<int,32,32>(),array<int,2>{1,32});
    auto bt=tensor(b,extents<int,32,32>(),array<int,2>{1,32});
    constexpr auto desc=matmul2d_descriptor(32,32,32,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<4>> op;
    auto acc=op.get_destination_cooperative_tensor<decltype(at),decltype(bt),float>();
    for(uint i=0;i<acc.get_capacity();++i)acc[i]=0;
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(p[0])*p[1]*Bits/8);
    device const bfloat* biases=scales+ulong(p[0])*p[1]/(Bits==4 ? Q4_GROUP : 64);
    for(uint base=0;base<p[0];base+=32) {
        for(uint i=tid*4;i<1024;i+=512) {
            uint row=g.y*32+i/32,col=g.x*32+i/32,k=base+i%32;
            float4 av=row<p[2] ? *reinterpret_cast<device const float4*>(x+ulong(row)*p[0]+k) : float4(0);
            *reinterpret_cast<threadgroup bfloat4*>(a+i)=bfloat4(av);
            float4 bv=0;
            if(col<p[1]) {
                ulong index=ulong(col)*p[0]+k;float4 codes;
                if(Bits==4) {
                    uint code=reinterpret_cast<device const ushort*>(w)[index/4];
                    codes=float4(code&15,(code>>4)&15,(code>>8)&15,code>>12);
                } else {
                    uint code=reinterpret_cast<device const uint*>(w)[index/4];
                    codes=float4(code&255,(code>>8)&255,(code>>16)&255,code>>24);
                }
                ulong group=index/(Bits==4 ? Q4_GROUP : 64);
                bv=fma(codes,float4(float(scales[group])),float4(float(biases[group])));
            }
            *reinterpret_cast<threadgroup bfloat4*>(b+i)=bfloat4(bv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);op.run(at,bt,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(auto it=acc.begin();it!=acc.end();++it) {
        auto ij=it.get_multidimensional_index();uint col=g.x*32+ij[0],row=g.y*32+ij[1];
        if(it.is_valid_element() && col<p[1] && row<p[2])y[ulong(row)*p[1]+col]=mlx_bf(*it);
    }
}
#define Q4A_DENSE_PACKED(Name,Bits,Reuse) \
kernel void Name(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]], \
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]], \
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup bfloat a[1024],b[1024];q4a_dense_packed<Bits,Reuse>(w,x,y,p,g,tid,a,b); \
}
Q4A_DENSE_PACKED(q4a_mm4_packed,4,1)
Q4A_DENSE_PACKED(q4a_mm8_packed,8,1)
Q4A_DENSE_PACKED(q4a_mm4_reuse,4,4)
Q4A_DENSE_PACKED(q4a_mm8_reuse,8,4)
#undef Q4A_DENSE_PACKED

// One BF16 input conversion is shared by all output tiles. The checkpoint
// already imposes this rounding on every matrix operand; staging changes only
// reuse, not precision. Pad physical rows so a tensor slice never reads OOB.
kernel void q4a_input(device const float* x [[buffer(0)]],device bfloat* out [[buffer(1)]],
    constant uint* p [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    uint padded=(p[2]+31)/32*32;
    if(i<padded*p[0])out[i]=bfloat(i<p[2]*p[0] ? x[ulong(p[6])*p[0]+i] : 0);
}
// BM = 64 (Qwen4 prefill) reads input rows past the 32-row zero padding up
// to the next 64: the caller guarantees they lie inside the workspace. Each
// output row depends on its own input row only, and rows >= M are never
// stored, so stale values there cannot reach a result. Per-element dot
// products are unchanged by the tile shape (qwen4_dense_tiles_are_exact).
template<uint Bits,uint BK,bool GroupLoad=false,uint Pad=0,uint BN=32,uint BM=32>
inline void q4a_dense_device(device const uchar* w,device bfloat* x,device float* y,
    constant uint* p,uint2 g,uint tid,threadgroup bfloat* b) {
    uint K=p[0],N=p[1],M=p[2];
    auto at=tensor(x,dextents<int,2>(K,(M+BM-1)/BM*BM),array<int,2>{1,int(K)});
    auto bt=tensor(b,extents<int,BK,BN>(),array<int,2>{1,BK+Pad});
    constexpr auto desc=matmul2d_descriptor(BM,BN,BK,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<4>> op;
    auto acc=op.template get_destination_cooperative_tensor<decltype(at),decltype(bt),float>();
    for(uint i=0;i<acc.get_capacity();++i)acc[i]=0;
    uint first=g.y*BM;
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(K)*N*Bits/8);
    device const bfloat* biases=scales+ulong(K)*N/(Bits==4 ? Q4_GROUP : 64);
    for(uint base=0;base<K;base+=BK) {
        if(GroupLoad) {
            for(uint i=tid*32;i<BN*BK;i+=128*32) {
                uint col=g.x*BN+i/BK,k=base+i%BK;
                ulong index=ulong(col)*K+k;
                uint4 words=0;float scale=0,bias=0;
                if(col<N) {
                    words=*reinterpret_cast<device const uint4*>(w+index/2);
                    scale=float(scales[index/Q4_GROUP]);bias=float(biases[index/Q4_GROUP]);
                }
                q4a_unpack_group32(words,scale,bias,b+i/BK*(BK+Pad)+i%BK);
            }
        } else for(uint i=tid*4;i<BN*BK;i+=512) {
            uint col=g.x*BN+i/BK,k=base+i%BK;float4 values=0;
            if(col<N) {
                ulong index=ulong(col)*K+k;float4 codes;
                if(Bits==4) {
                    uint code=reinterpret_cast<device const ushort*>(w)[index/4];
                    codes=float4(code&15,(code>>4)&15,(code>>8)&15,code>>12);
                } else {
                    uint code=reinterpret_cast<device const uint*>(w)[index/4];
                    codes=float4(code&255,(code>>8)&255,(code>>16)&255,code>>24);
                }
                ulong group=index/(Bits==4 ? Q4_GROUP : 64);
                values=fma(codes,float4(float(scales[group])),float4(float(biases[group])));
            }
            *reinterpret_cast<threadgroup bfloat4*>(b+i/BK*(BK+Pad)+i%BK)=bfloat4(values);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto input=at.slice<BK,BM>(base,first);op.run(input,bt,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    y+=ulong(p[6])*N;
    for(auto it=acc.begin();it!=acc.end();++it) {
        auto ij=it.get_multidimensional_index();uint col=g.x*BN+ij[0],row=first+ij[1];
        if(it.is_valid_element() && col<N && row<M)y[ulong(row)*N+col]=mlx_bf(*it);
    }
}
#define Q4A_DENSE_DEVICE(Name,Bits,BK,GroupLoad,Pad) \
kernel void Name(device const uchar* w [[buffer(0)]],device bfloat* x [[buffer(1)]],device float* y [[buffer(2)]], \
    constant uint* p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup bfloat b[32*(BK+Pad)];q4a_dense_device<Bits,BK,GroupLoad,Pad>(w,x,y,p,g,tid,b); }
Q4A_DENSE_DEVICE(q4a_mm4_device128,4,128,false,0)
Q4A_DENSE_DEVICE(q4a_mm8_device128,8,128,false,0)
Q4A_DENSE_DEVICE(q4a_mm4_device64,4,64,false,0)
Q4A_DENSE_DEVICE(q4a_mm8_device64,8,64,false,0)
Q4A_DENSE_DEVICE(q4a_mm4_device128_group32,4,128,true,0)
Q4A_DENSE_DEVICE(q4a_mm4_device64_group32,4,64,true,0)
Q4A_DENSE_DEVICE(q4a_mm4_device128_pad8,4,128,true,8)
Q4A_DENSE_DEVICE(q4a_mm4_device64_pad8,4,64,true,8)
Q4A_DENSE_DEVICE(q4a_mm4_device128_pad16,4,128,true,16)
Q4A_DENSE_DEVICE(q4a_mm4_device64_pad16,4,64,true,16)
#undef Q4A_DENSE_DEVICE
// Qwen4 prefill: 64-row output tiles, 1024 rows -9 to -13% per projection
// (k=2048 n=8192 835 -> 723 us, k=4096 n=2048 465 -> 428 us).
kernel void q4a_mm4_device128_m64(device const uchar* w [[buffer(0)]],device bfloat* x [[buffer(1)]],device float* y [[buffer(2)]],
    constant uint* p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat b[32*136];q4a_dense_device<4,128,true,8,32,64>(w,x,y,p,g,tid,b);
}

// Pipelined 64x64 dense tile, four SIMD groups of 16 rows each (structure
// after MLX's qmm_t_nax_staged_impl, MLX, MIT; studied, not copied). Each
// thread dequantizes 32 weights of one row into the idle half of a double-
// buffered BF16 tile, fetching the packed words a K step ahead; each SIMD
// group holds its activation fragments a step ahead too, and the 16-wide K
// slices run in ascending order, so outputs match MLX's quantized_matmul bit
// for bit. Two scheduling details carry ~25% each (M5 Max, k2048 n8192
// m2048: 1645 -> 1196 us, same as MLX's own kernel):
// - the prefetched scale and bias stay BF16 until the store: converting them
//   at the fetch makes the thread wait on the load before the MMAs start;
// - the prefetch and MMAs sit under `rows>0`, which keeps the compiler from
//   moving the activation loads next to their first use.
// Split: grid z is the K partition (span K/p[5]); raw F32 partials go to
// y[(z*M+row)*N+col] for q4a_mm_join, exactly as q4a_mm4_split_device*.
template<bool Split>
__attribute__((always_inline)) inline void q4a_nax_s16_body(device const uchar* w,device const bfloat* x,device float* y,
    constant uint* p,uint3 g,uint sg,uint lane,threadgroup bfloat* ws) {
    constexpr short BK=64,LD=BK+8,TILE=64*LD;
    const uint K=p[0],N=p[1],M=p[2],tid=sg*32+lane,tile=g.x*64,r0=g.y*64+sg*16;
    const uint span=Split ? K/p[5] : K,k0=Split ? g.z*span : 0;
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(K)*N/2);
    device const bfloat* biases=scales+ulong(K)*N/64;
    // Loader: thread tid owns values (tid%2)*32.. of weight row tid/2.
    const uint lr=tid/2,lk=(tid%2)*32;
    const ulong lsrc=ulong(min(tile+lr,N-1))*K+k0+lk;
    device const uint4* wq=reinterpret_cast<device const uint4*>(w+lsrc/2);
    device const bfloat* sq=scales+lsrc/64;
    device const bfloat* bq=biases+lsrc/64;
    uint4 raw=wq[0];bfloat sraw=sq[0],braw=bq[0];
    #define Q4A_S16_STORE(DST) { \
        const float scale=float(sraw),bias=float(braw); \
        Q4A_UNROLL for(short i=0;i<4;++i) { \
            const uint c=raw[i]; \
            float4 lo=float4(c&15,(c>>4)&15,(c>>8)&15,(c>>12)&15); \
            float4 hi=float4((c>>16)&15,(c>>20)&15,(c>>24)&15,c>>28); \
            *reinterpret_cast<threadgroup bfloat4*>((DST)+i*8)=bfloat4(fma(lo,float4(scale),float4(bias))); \
            *reinterpret_cast<threadgroup bfloat4*>((DST)+i*8+4)=bfloat4(fma(hi,float4(scale),float4(bias))); \
        } }
    Q4A_S16_STORE(ws+lr*LD+lk)
    const short2 fc=q4a_frag_coord(ushort(lane));
    const int rows=min(16,int(M)-int(r0));
    device const bfloat* x0=x+ulong(min(r0+fc.y,M-1))*K+k0+fc.x;
    device const bfloat* x1=x+ulong(min(r0+fc.y+8,M-1))*K+k0+fc.x;
    vec<float,8> d0(0),d1(0),d2(0),d3(0);
    vec<bfloat,8> a[4];
    if(rows>0) Q4A_UNROLL for(short s=0;s<4;++s)
        a[s]=vec<bfloat,8>(*reinterpret_cast<device const bfloat4*>(x0+s*16),*reinterpret_cast<device const bfloat4*>(x1+s*16));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=0,it=0;k<span;k+=BK,++it) {
        const bool more=k+BK<span;
        if(more) {raw=wq[(it+1)*2];sraw=sq[it+1];braw=bq[it+1];}
        if(rows>0) {
            const uint kn=more?k+BK:k;
            vec<bfloat,8> an[4];
            Q4A_UNROLL for(short s=0;s<4;++s)
                an[s]=vec<bfloat,8>(*reinterpret_cast<device const bfloat4*>(x0+kn+s*16),*reinterpret_cast<device const bfloat4*>(x1+kn+s*16));
            threadgroup const bfloat* wb=ws+(it&1)*TILE+fc.y*LD+fc.x;
            Q4A_UNROLL for(short s=0;s<4;++s) {
                vec<bfloat,8> b0=vec<bfloat,8>(*reinterpret_cast<threadgroup const bfloat4*>(wb+s*16),*reinterpret_cast<threadgroup const bfloat4*>(wb+8*LD+s*16));
                vec<bfloat,8> b1=vec<bfloat,8>(*reinterpret_cast<threadgroup const bfloat4*>(wb+16*LD+s*16),*reinterpret_cast<threadgroup const bfloat4*>(wb+24*LD+s*16));
                q4a_mma16<true>(d0,d1,a[s],b0,b1);
                vec<bfloat,8> b2=vec<bfloat,8>(*reinterpret_cast<threadgroup const bfloat4*>(wb+32*LD+s*16),*reinterpret_cast<threadgroup const bfloat4*>(wb+40*LD+s*16));
                vec<bfloat,8> b3=vec<bfloat,8>(*reinterpret_cast<threadgroup const bfloat4*>(wb+48*LD+s*16),*reinterpret_cast<threadgroup const bfloat4*>(wb+56*LD+s*16));
                q4a_mma16<true>(d2,d3,a[s],b2,b3);
            }
            Q4A_UNROLL for(short s=0;s<4;++s)a[s]=an[s];
        }
        if(more) Q4A_S16_STORE(ws+((it+1)&1)*TILE+lr*LD+lk)
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #undef Q4A_S16_STORE
    if(rows<=0)return;
    y+=Split ? ulong(g.z)*M*N : ulong(p[6])*N;
    vec<float,8> ds[4]={d0,d1,d2,d3};
    Q4A_UNROLL for(short f=0;f<4;++f)Q4A_UNROLL for(short h=0;h<2;++h) {
        const uint row=r0+fc.y+h*8,col=tile+f*16+fc.x;
        if(row>=M)continue;
        const float4 v=Split ? float4(ds[f][h*4],ds[f][h*4+1],ds[f][h*4+2],ds[f][h*4+3])
            : float4(mlx_bf(ds[f][h*4]),mlx_bf(ds[f][h*4+1]),mlx_bf(ds[f][h*4+2]),mlx_bf(ds[f][h*4+3]));
        if(col+3<N)*reinterpret_cast<device float4*>(y+ulong(row)*N+col)=v;
        else Q4A_UNROLL for(short e=0;e<4;++e)if(col+e<N)y[ulong(row)*N+col+e]=v[e];
    }
}
kernel void q4a_mm4_nax_s16(device const uchar* w [[buffer(0)]],device const bfloat* x [[buffer(1)]],
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat ws[2*64*72];q4a_nax_s16_body<false>(w,x,y,p,uint3(g,0),sg,lane,ws);
}
kernel void q4a_mm4_nax_s16_split(device const uchar* w [[buffer(0)]],device const bfloat* x [[buffer(1)]],
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint3 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat ws[2*64*72];q4a_nax_s16_body<true>(w,x,y,p,g,sg,lane,ws);
}

kernel void q4a_mm4_device128_wide(device const uchar* w [[buffer(0)]],device bfloat* x [[buffer(1)]],device float* y [[buffer(2)]],
    constant uint* p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat b[64*136];q4a_dense_device<4,128,true,8,64>(w,x,y,p,g,tid,b);
}

// A uniform workgroup selects one original packed plane. The matrix shape,
// BF16 operands and K loop are exactly those of the separate dense kernels.
inline uint2 q4a_pair_grid(uint2 g,uint columns,uint rows,uint group) {
    if(group==1)return g;
    uint linear=g.y*columns+g.x,first=(linear/(columns*group))*group;
    uint height=min(group,rows-first),offset=linear%(columns*group);
    return uint2(offset/height,first+offset%height);
}
#define Q4A_PAIR(Name,BN,BM) \
kernel void Name(device const uchar* w0 [[buffer(0)]],device const uchar* w1 [[buffer(1)]], \
    device bfloat* x [[buffer(2)]],device float* y0 [[buffer(3)]],device float* y1 [[buffer(4)]], \
    constant uint* p [[buffer(5)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup bfloat b[BN*136];g=q4a_pair_grid(g,(p[1]+p[8])/BN,(p[2]+BM-1)/BM,p[16]); \
    uint cut=p[1]/BN;bool second=g.x>=cut; \
    if(second)g.x-=cut; \
    q4a_dense_device<4,128,true,8,BN,BM>(second?w1:w0,x,second?y1:y0,second?p+7:p,g,tid,b); }
Q4A_PAIR(q4a_mm4_pair,32,32)
Q4A_PAIR(q4a_mm4_pair_wide,64,32)
Q4A_PAIR(q4a_mm4_pair_m64,32,64)
#undef Q4A_PAIR

#ifdef PADDOCK_KERNEL_DIAGNOSTICS
// Isolated slab gains have not translated into a c=4 whole-model win.
// Keep this experiment out of the production pipeline set.
kernel void q4a_weight_pair_slab(device const uchar* w0 [[buffer(0)]],device const uchar* w1 [[buffer(1)]],
    device bfloat* out [[buffer(2)]],constant uint* p [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    uint K=p[0];if(i>=p[15]*(K/32))return;
    uint col=p[14]+i/(K/32),k=i%(K/32)*32;bool second=col>=p[1];
    uint N=second?p[8]:p[1];if(second)col-=p[1];
    device const uchar* w=second?w1:w0;
    ulong at=ulong(col)*K+k;
    uint4 words=*reinterpret_cast<device const uint4*>(w+at/2);
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(K)*N/2);
    float scale=float(scales[at/Q4_GROUP]),bias=float(scales[ulong(K)*N/Q4_GROUP+at/Q4_GROUP]);
    #pragma unroll
    for(uint word=0;word<4;++word) {
        uint codes=words[word];
        float4 lo=float4(codes&15,(codes>>4)&15,(codes>>8)&15,(codes>>12)&15);
        float4 hi=float4((codes>>16)&15,(codes>>20)&15,(codes>>24)&15,codes>>28);
        *reinterpret_cast<device bfloat4*>(out+ulong(i)*32+word*8)=bfloat4(fma(lo,float4(scale),float4(bias)));
        *reinterpret_cast<device bfloat4*>(out+ulong(i)*32+word*8+4)=bfloat4(fma(hi,float4(scale),float4(bias)));
    }
}
kernel void q4a_mm4_pair_slab(device bfloat* w [[buffer(0)]],device bfloat* x [[buffer(1)]],
    device float* y0 [[buffer(2)]],device float* y1 [[buffer(3)]],constant uint* p [[buffer(4)]],
    uint2 g [[threadgroup_position_in_grid]]) {
    uint K=p[0],M=p[2];g=q4a_pair_grid(g,p[15]/64,(M+63)/64,p[16]);
    uint first=p[14]+g.x*64;bool second=first>=p[1];
    uint N=second?p[8]:p[1];if(second)first-=p[1];
    device float* y=(second?y1:y0)+ulong(p[6])*N;
    auto at=tensor(x,dextents<int,2>(K,(M+31)/32*32),array<int,2>{1,int(K)}).slice(0,g.y*64);
    auto bt=tensor(w,dextents<int,2>(K,p[15]),array<int,2>{1,int(K)}).slice(0,g.x*64);
    constexpr auto desc=matmul2d_descriptor(64,64,dynamic_length_v<int>,false,true,false);
    matmul2d<desc,execution_simdgroups<4>> op;
    auto acc=op.template get_destination_cooperative_tensor<decltype(at),decltype(bt),float>();
    op.run(at,bt,acc);
    for(auto it=acc.begin();it!=acc.end();++it) {
        auto ij=it.get_multidimensional_index();uint col=first+ij[0],row=g.y*64+ij[1];
        if(it.is_valid_element() && col<N && g.x*64+ij[0]<p[15] && row<M)y[ulong(row)*N+col]=mlx_bf(*it);
    }
}
#endif

// Decode a bounded output-column slab once for all physical prompt rows.
// The temporary remains in the model's reusable projection arena; packed
// checkpoint weights are unchanged. Pad columns for guarded tensor slices.
kernel void q4a_weight_slab(device const uchar* w [[buffer(0)]],device bfloat* out [[buffer(1)]],
    constant uint* p [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    uint K=p[0],N=p[1];
    if(i>=p[8]*(K/32))return;
    uint col=p[7]+i/(K/32),k=i%(K/32)*32;
    ulong at=ulong(col)*K+k;
    uint4 words=0;float scale=0,bias=0;
    if(col<N) {
        words=*reinterpret_cast<device const uint4*>(w+at/2);
        device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(K)*N/2);
        scale=float(scales[at/Q4_GROUP]);bias=float(scales[ulong(K)*N/Q4_GROUP+at/Q4_GROUP]);
    }
    #pragma unroll
    for(uint word=0;word<4;++word) {
        uint codes=words[word];
        float4 lo=float4(codes&15,(codes>>4)&15,(codes>>8)&15,(codes>>12)&15);
        float4 hi=float4((codes>>16)&15,(codes>>20)&15,(codes>>24)&15,codes>>28);
        *reinterpret_cast<device bfloat4*>(out+ulong(i)*32+word*8)=bfloat4(fma(lo,float4(scale),float4(bias)));
        *reinterpret_cast<device bfloat4*>(out+ulong(i)*32+word*8+4)=bfloat4(fma(hi,float4(scale),float4(bias)));
    }
}
kernel void q4a_mm4_slab(device bfloat* w [[buffer(0)]],device bfloat* x [[buffer(1)]],device float* y [[buffer(2)]],
    constant uint* p [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]]) {
    uint K=p[0],N=p[1],M=p[2];
    auto at=tensor(x,dextents<int,2>(K,(M+31)/32*32),array<int,2>{1,int(K)}).slice(0,g.y*64);
    auto bt=tensor(w,dextents<int,2>(K,p[8]),array<int,2>{1,int(K)}).slice(0,g.x*64);
    constexpr auto desc=matmul2d_descriptor(64,64,dynamic_length_v<int>,false,true,false);
    matmul2d<desc,execution_simdgroups<4>> op;
    auto acc=op.template get_destination_cooperative_tensor<decltype(at),decltype(bt),float>();
    op.run(at,bt,acc);
    y+=ulong(p[6])*N;
    for(auto it=acc.begin();it!=acc.end();++it) {
        auto ij=it.get_multidimensional_index();uint col=p[7]+g.x*64+ij[0],row=g.y*64+ij[1];
        if(it.is_valid_element() && col<N && col<p[7]+p[8] && row<M)y[ulong(row)*N+col]=mlx_bf(*it);
    }
}

// The same affine group loader for split-K, without changing the immutable
// partition boundaries or the BF16 partial/join contract. Input staging and
// partials occupy disjoint regions of one bounded model-owned workspace.
template<uint BK,uint Pad=0,uint Bits=4>
inline void q4a_split_device(device const uchar* w,device bfloat* x,device q4a_partial* partial,
    constant uint* p,uint3 g,uint tid,threadgroup bfloat* b) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    uint K=p[0],N=p[1],M=p[2],span=K/p[5];
    auto at=tensor(x,dextents<int,2>(K,(M+31)/32*32),array<int,2>{1,int(K)});
    auto bt=tensor(b,extents<int,BK,32>(),array<int,2>{1,BK+Pad});
    constexpr auto desc=matmul2d_descriptor(32,32,BK,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<4>> op;
    auto acc=op.template get_destination_cooperative_tensor<decltype(at),decltype(bt),float>();
    for(uint i=0;i<acc.get_capacity();++i)acc[i]=0;
    device const bfloat* scales=reinterpret_cast<device const bfloat*>(w+ulong(K)*N*Bits/8);
    device const bfloat* biases=scales+ulong(K)*N/(Bits==4 ? Q4_GROUP : 64);
    for(uint base=g.z*span;base<(g.z+1)*span;base+=BK) {
        if(Bits==4)for(uint i=tid*32;i<32*BK;i+=128*32) {
            uint col=g.x*32+i/BK,k=base+i%BK;
            ulong index=ulong(col)*K+k;
            uint4 words=0;float scale=0,bias=0;
            if(col<N) {
                words=*reinterpret_cast<device const uint4*>(w+index/2);
                scale=float(scales[index/Q4_GROUP]);bias=float(biases[index/Q4_GROUP]);
            }
            q4a_unpack_group32(words,scale,bias,b+i/BK*(BK+Pad)+i%BK);
        } else for(uint i=tid*4;i<32*BK;i+=512) {
            uint col=g.x*32+i/BK,k=base+i%BK;float4 values=0;
            if(col<N) {
                ulong index=ulong(col)*K+k;
                uint code=reinterpret_cast<device const uint*>(w)[index/4];
                float4 codes=float4(code&255,(code>>8)&255,(code>>16)&255,code>>24);
                values=fma(codes,float4(float(scales[index/64])),float4(float(biases[index/64])));
            }
            *reinterpret_cast<threadgroup bfloat4*>(b+i/BK*(BK+Pad)+i%BK)=bfloat4(values);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto input=at.slice<BK,32>(base,g.y*32);op.run(input,bt,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(auto it=acc.begin();it!=acc.end();++it) {
        auto ij=it.get_multidimensional_index();uint col=g.x*32+ij[0],row=g.y*32+ij[1];
        if(it.is_valid_element() && col<N && row<M)
            partial[(ulong(g.z)*M+row)*N+col]=q4a_partial(*it);
    }
}
#define Q4A_SPLIT_DEVICE(Name,BK,Pad) \
kernel void Name(device const uchar* w [[buffer(0)]],device bfloat* x [[buffer(1)]],device q4a_partial* partial [[buffer(2)]], \
    constant uint* p [[buffer(3)]],uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup bfloat b[32*(BK+Pad)];q4a_split_device<BK,Pad>(w,x,partial,p,g,tid,b); }
Q4A_SPLIT_DEVICE(q4a_mm4_split_device128_group32,128,0)
Q4A_SPLIT_DEVICE(q4a_mm4_split_device64_group32,64,0)
Q4A_SPLIT_DEVICE(q4a_mm4_split_device32_group32,32,0)
Q4A_SPLIT_DEVICE(q4a_mm4_split_device128_pad8,128,8)
Q4A_SPLIT_DEVICE(q4a_mm4_split_device64_pad8,64,8)
Q4A_SPLIT_DEVICE(q4a_mm4_split_device32_pad8,32,8)
#undef Q4A_SPLIT_DEVICE

#define Q4A_SPLIT8_DEVICE(Name,BK,Pad) \
kernel void Name(device const uchar* w [[buffer(0)]],device bfloat* x [[buffer(1)]],device q4a_partial* partial [[buffer(2)]], \
    constant uint* p [[buffer(3)]],uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup bfloat b[32*(BK+Pad)];q4a_split_device<BK,Pad,8>(w,x,partial,p,g,tid,b); }
Q4A_SPLIT8_DEVICE(q4a_mm8_split_device128,128,0)
Q4A_SPLIT8_DEVICE(q4a_mm8_split_device64,64,0)
Q4A_SPLIT8_DEVICE(q4a_mm8_split_device128_pad8,128,8)
Q4A_SPLIT8_DEVICE(q4a_mm8_split_device64_pad8,64,8)
#undef Q4A_SPLIT8_DEVICE

// Original parallel split-K: one workgroup owns one immutable partition.
// The join below preserves the sequential path's BF16 partials and reduction
// order exactly. Only 1 MiB of model-owned scratch is needed at most.
kernel void q4a_mm_split(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
    device q4a_partial* partial [[buffer(2)]],constant uint* p [[buffer(3)]],
    uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    x+=ulong(p[6])*p[0];
    threadgroup bfloat a[1024],b[1024];
    auto at=tensor(a,extents<int,32,32>(),array<int,2>{1,32});
    auto bt=tensor(b,extents<int,32,32>(),array<int,2>{1,32});
    constexpr auto desc=matmul2d_descriptor(32,32,32,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<4>> op;
    auto acc=op.get_destination_cooperative_tensor<decltype(at),decltype(bt),float>();
    for(uint i=0;i<acc.get_capacity();++i)acc[i]=0;
    uint span=p[0]/p[5];
    for(uint base=g.z*span;base<(g.z+1)*span;base+=32) {
        for(uint i=tid;i<1024;i+=128) {
            uint k=base+i%32,row=g.y*32+i/32,col=g.x*32+i/32;
            a[i]=bfloat(row<p[2] ? x[ulong(row)*p[0]+k] : 0);
            b[i]=bfloat(col<p[1] ? q4a_value(w,p[0],p[1],ulong(col)*p[0]+k,p[3],p[4]) : 0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);op.run(at,bt,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(auto it=acc.begin();it!=acc.end();++it) {
        auto ij=it.get_multidimensional_index();uint col=g.x*32+ij[0],row=g.y*32+ij[1];
        if(it.is_valid_element() && col<p[1] && row<p[2])
            partial[(ulong(g.z)*p[2]+row)*p[1]+col]=q4a_partial(*it);
    }
}

kernel void q4a_mm_join(device const q4a_partial* partial [[buffer(0)]],device float* y [[buffer(1)]],
    constant uint* p [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    y+=ulong(p[6])*p[1];
    ulong size=ulong(p[1])*p[2];if(i>=size)return;
    uint parts=p[5],lanes=parts>=32 ? 32 : min(parts,8u);float total=0;
    for(uint lane=0;lane<lanes;++lane) {
        float subtotal=0;
        for(uint part=lane;part<parts;part+=lanes)
            subtotal=q4a_partial_round(subtotal+float(partial[ulong(part)*size+i]));
        total=parts>=32 ? total+subtotal : q4a_partial_round(total+subtotal);
    }
    y[i]=mlx_bf(total);
}
