// gemm/nvf4_hc_chain.cuh - a decode walk's hyper-connection mix in one launch
// (slots 1212-1214), the combine in front of it included.
// Textually-included segment of the single pack translation unit.
// Not standalone-compilable: include order is defined by ../pack.cu.
//
// Include after qwen4exp.cuh (pd_q4x_sig) and gemm/f16_dense.cuh (pd_f16_mma).
//
// Between two blocks of a decode or verify walk the hc state goes through the
// combine with the next mix's norm (slot 517), the low-rank down with its
// silu, the up and the gated mix. The two 4-bit planes they read are 2.4 MB,
// 10 us at GB10's memory rate, and as launches of their own over the same
// planes they take 35.0 us at four rows, 46.8 at eight (back to back, alone).
// Here it is one launch of 48 blocks, one a SM: a warp of each brings the
// planes' words from memory (PdStream), from the launch's first instruction,
// and eight warps work on what is there.
//
// A task is 1/48 of the hidden dims, in all four streams:
//   add   the block's output goes onto the task's dims of the state, and their
//         squares to the L2. Behind the experts that output is still in parts -
//         a row's picks one by one, and the shared expert's - and the two
//         small launches that would sum them would let this one come up cold:
//         here the sum is thirteen loads where five were.
//   down  its dims times their columns of all 256 low-rank rows and the 4
//         inject rows, on the tensor cores, a stream at a time: the streams'
//         1/rms multiply the products, so that the other tasks' squares have
//         until then to arrive. The parts meet in the L2 as 64-bit fixed point,
//         whose sum does not depend on the order they come in.
//   up    once a row's parts are all in: the silu, the gates of the task's
//         dims, and their mix over the streams.
// A part is its own message: a task's squares are never zero, and a sum counts
// its parts in its top bits. There is no counter to fence and poll.
//
// The tensor cores take eight rows for the time of one, so a mix costs the same
// from one row to eight. A row's values depend on nothing but the row: every
// width runs the same sums (a verify row is the decode tick's, bit for bit).
// More than 32 rows are more than a block holds: two teams of half the blocks
// go over both planes side by side, each for half of the rows.
//
// Both planes are read in the order the products take them, off one buffer
// (PdHcdPlanes, written once at load by slot 1213). An NVFP4 weight times its
// scale has six significant bits: its f16 image is exact.
//
// A block's own task is the one of its number, or, in a launch of half the
// blocks (a stream that shares the device, lanes.cuh), two that lie side by
// side in the planes: it stages both, and then their products go through the
// same places one behind the other, so that the second task's words are on
// their way while it works on the first's. One that has waited a while for the
// others' squares takes the tasks of a block that has not started (another
// launch may hold its SM), so the launch finishes with any number of blocks
// resident.
// Which of the two it was must not show: a task taken over runs through another
// copy of the same code, and the compiler fuses a product and a sum that are
// written as such in each as it sees fit. So every one of them is an fmaf.
// The scratch is left as it was found, all zero: a captured launch replays.

// looks at the squares before a block that waits takes another's task
#define PD_HCD_SPINS 32u
#define PD_HCD_LOOK 1u  // the unit of the down behind which the squares are first looked at
#define PD_HCD_PER 2
// rounds of 512 bytes on their way, a unit of the task (the tasks of two and of
// three end together)
#define PD_HCD_WIN 8
#define PD_HCD_AHEAD 12  // rounds not yet asked for as the next launch is let go

struct PdHcd {
    static constexpr uint32_t H = 2048u, HC = 4u, LR = 256u;
    // units of 16 dims; at most a task
    static constexpr uint32_t NU = H / 16u, TASKS = 48u, MU = (NU + TASKS - 1u) / TASKS;
    // the warps that work; one more brings the words
    static constexpr uint32_t NW = 8u, NTH = NW * 32u;
    static constexpr uint32_t RO = LR + HC;            // rows of the down with the inject's
    static constexpr uint32_t MAXR = 32u, TEAMS = 2u;  // rows a team; at most of a launch
    // of a block's output behind the experts
    static constexpr uint32_t PARTS = 8u;
    __host__ __device__ static constexpr uint32_t unit0(uint32_t t) { return t * NU / TASKS; }
    __host__ __device__ static constexpr uint32_t units(uint32_t t) {
        return unit0(t + 1u) - unit0(t);
    }
    // a row's f16 dims (a task's of the four streams) and then its low-rank
    // rows, eight rows on distinct banks; its squares, and the streams' 1/rms,
    // the scales of their f16 rows and the two's quotients
    // (the scales for each of the tasks a block has)
    static constexpr uint32_t XD = MU * 16u, SQ = HC * 12u + 16u, S_INV = HC * 12u,
                              S_OUT = S_INV + 4u, S_EXP = S_INV + 8u;
    static constexpr uint32_t OWN = 2u;  // at most of a block
    __host__ __device__ static constexpr uint32_t xh(uint32_t own) {
        return (own * HC * XD > LR ? own * HC * XD : LR) + 8u;
    }
    static constexpr uint32_t IB = 192u;  // a step's inject rows and norm weights
    // a round of the stream; those of a task's inject rows and weights
    static constexpr uint32_t RB = 512u, IR = (MU * HC * IB + RB - 1u) / RB;
    __host__ __device__ static constexpr uint32_t ir(uint32_t own) {
        return (own * MU * HC * IB + RB - 1u) / RB;
    }
    // a team's scratch, in u32 words: the tasks' claims, the blocks done with
    // it, [MAXR][4][TASKS] squares, the sums: a row's are 17 lines of 16, the
    // last the inject's 4, PITCH words apart (48 blocks add to each: neighbours
    // in one slice of the L2 would wait for one another)
    static constexpr uint32_t C_CLAIM = 0u, C_LEFT = 64u, SQ_AT = 96u, SQ_ROW = HC * TASKS;
    static constexpr uint32_t PITCH = 128u, LINES = RO / 16u + 1u;
    static constexpr uint32_t SUMS_AT = (SQ_AT + MAXR * SQ_ROW + PITCH - 1u) / PITCH * PITCH,
                              WORDS = SUMS_AT + MAXR * LINES * PITCH;
    // two launches' turns, and a word of PdGate's for each
    static constexpr uint32_t ALL = 2u * TEAMS * WORDS + 32u;
    __host__ __device__ static constexpr uint32_t sum_at(uint32_t r, uint32_t i) {
        return SUMS_AT + (r * LINES + i / 16u) * PITCH + i % 16u * 2u;
    }
    static constexpr uint32_t COUNT = 52u;  // a sum's bits below its count
};
static_assert(PdHcd::SQ_AT % 4u == 0u && PdHcd::LINES == 17u && PdHcd::WORDS % 32u == 0u,
              "the scratch's rows are 16-byte aligned");
static_assert(PdHcd::MU == 3u, "a task's third unit is two warps a tile");

// The two planes in product order, a unit of 16 dims at a time, in pieces of
// 8 KB of words: W::PER of the unit's four streams (the down) or tiles of four
// dims (the up) and their scales in front. A K step of 16 of a tile of 16 rows
// is W::LW bytes a lane and a scale byte a row. The lane (g, t) = (lane / 4,
// lane % 4) of an m16n8k16 product holds rows g and g + 8 at channels 2t, 2t+1,
// 2t+8, 2t+9.
template <class W>
struct PdHcdPlanes {
    using Z = PdHcd;
    // pieces of a unit; at most of a task's down, or its up
    static constexpr uint32_t PU = Z::HC / W::PER, MP = Z::MU * PU;
    // a piece's scales; with its words
    static constexpr uint32_t SC = W::PER * 256u, WB = SC + W::PER * 512u * W::LW;
    static constexpr uint32_t WR = WB / Z::RB;  // rounds of the stream
    // [NU][PU] { u8 [PER streams][16 tiles][16]; words [PER][16][32] }
    static constexpr size_t d = 0;
    // [NU][PU] { u8 [PER tiles][16 K steps][16]; words [PER][16][32] }
    static constexpr size_t u = d + (size_t)Z::NU * PU * WB;
    // [NU][4 streams] { f16 [4 inject rows][16]; f32 [16], the norm's weights }
    static constexpr size_t i = u + (size_t)Z::NU * PU * WB;
    static constexpr size_t bytes = i + (size_t)Z::NU * Z::HC * Z::IB;
    // the words' places in shared memory: the down's pieces and then the up's
    // go round them
    __host__ __device__ static constexpr uint32_t places(uint32_t rows, uint32_t own = 1u) {
        return rows <= 8u && own == 1u ? 4u : MP;
    }
    // half a tile row's products of the up (2 KB a group of eight rows): in the
    // place of the down's last unit, or behind everything where the up needs
    // that too
    __host__ __device__ static constexpr uint32_t halves(uint32_t rows, uint32_t own = 1u) {
        return places(rows, own) > MP ? 0u : (rows + 7u) / 8u * 2048u;
    }
    __host__ __device__ static constexpr uint32_t smem(uint32_t rows, uint32_t own = 1u) {
        return places(rows, own) * WB + Z::ir(own) * Z::RB + rows * (Z::xh(own) * 2u + Z::SQ * 4u) +
               halves(rows, own);
    }
    static_assert(WB % Z::RB == 0u, "a piece is whole rounds");
};

// a lane's eight codes of a K step: which nibble of its word holds value `i`
// (i = 0, 1: row g at 2t, 2t+1; 2, 3: row g + 8; 4 .. 7 the same at + 8), laid
// out for pd_hcd_frag
__host__ __device__ __forceinline__ constexpr uint32_t pd_hcd_nib(uint32_t i) {
    return (0x06754231u >> (i * 4u)) & 15u;
}

struct PdHcdArgs {
    float* h;  // [n][4][2048] the state, updated in place
    // [n][2048] the block's output (null: the state as it is); with `more`
    // [n][PARTS][2048], what adds up to it
    const float* out;
    const float* more;  // [n][2048] and on top of those this, through
    const float* open;  // [n * rs] the sigmoid of a row's logit
    uint32_t rs;
    const float* inj;         // [n][4] the inject logits of the mix before the block
    const unsigned char* pl;  // PdHcdPlanes<W>
    // [n][4] this mix's inject logits (may be `inj`; null: nobody reads them)
    float* inj_out;
    float* bi;          // [n][2048] the mixed output
    uint32_t* ws;       // [teams] PdHcd::WORDS, all zero between launches
    uint32_t* gate;     // PdGate's word of this half, zero between launches too
    float sd, su, eps;  // the planes' global scales times W::GLOBAL
    uint32_t n, n0;     // rows; the first team's
    // a team's share
    __device__ __forceinline__ PdHcdArgs of(uint32_t team) const {
        PdHcdArgs v = *this;
        const size_t r = team * n0;
        v.h += r * PdHcd::HC * PdHcd::H, v.bi += r * PdHcd::H, v.inj += r * PdHcd::HC;
        if (out != nullptr) v.out += r * PdHcd::H * (more != nullptr ? PdHcd::PARTS : 1u);
        if (more != nullptr) v.more += r * PdHcd::H, v.open += r * rs;
        if (inj_out != nullptr) v.inj_out += r * PdHcd::HC;
        v.ws += team * PdHcd::WORDS, v.n = team == 0u ? n0 : n - n0;
        return v;
    }
};

#if PD_GB10_OK

// a K step's product, the lane's right side at x (its row, its channels 2t and
// 2t + 1; the other pair 8 on)
__device__ __forceinline__ void pd_hcd_mma(float c[4], const uint32_t f[4], const __half* x) {
    const uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(x),
                           *reinterpret_cast<const uint32_t*>(x + 8)};
    pd_f16_mma(c, f, b);
}
__device__ __forceinline__ uint32_t pd_hcd_mul2(uint32_t a, uint32_t b) {
    const __half2 v = *reinterpret_cast<const __half2*>(&a) * *reinterpret_cast<const __half2*>(&b);
    return *reinterpret_cast<const uint32_t*>(&v);
}
// Nibbles 1 and 3 of r as an f16 pair: an f16's low byte is zero for every
// NVFP4 value, its high byte one of eight.
__device__ __forceinline__ uint32_t pd_hcd_pair(uint32_t r) {
    return __byte_perm(0x3E3C3800u, 0x46444240u, r & 0x7070u) |
           (__byte_perm(r, 0u, 0x1404u) & 0x80008000u);
}
// A lane's part of a product's left side: its word's codes times the two rows'
// e4m3 scales, 1/256 of the weight (a scale's bits shifted into f16's place are
// 1/256 of it, the subnormal ones too).
__device__ __forceinline__ void pd_hcd_frag(uint32_t w, uint32_t sc, uint32_t a[4]) {
    const uint32_t lo = (sc & 0xFFu) * 0x00800080u, hi = (sc >> 8) * 0x00800080u;
    a[0] = pd_hcd_mul2(pd_hcd_pair(w), lo);
    a[1] = pd_hcd_mul2(pd_hcd_pair(__funnelshift_rc(w, w, 4u)), hi);
    a[2] = pd_hcd_mul2(pd_hcd_pair(__funnelshift_rc(w, w, 16u)), lo);
    a[3] = pd_hcd_mul2(pd_hcd_pair(__funnelshift_rc(w, w, 20u)), hi);
}
#endif  // PD_GB10_OK

// The formats: how many of a unit's streams or tiles a piece holds, a lane's
// bytes of a K step, and how they are the product's left side.
struct PdHcdW4 {  // NVFP4
    static constexpr uint32_t PER = 4u, LW = 4u;
    static constexpr float GLOBAL = 256.0f;
#if PD_GB10_OK
    static __device__ __forceinline__ void left(const unsigned char* w, uint32_t sc,
                                                uint32_t a[4]) {
        pd_hcd_frag(*reinterpret_cast<const uint32_t*>(w), sc, a);
    }
#endif
};
struct PdHcdW8 {  // B8 (gemm/b8.cuh): row g's four codes, row g + 8's
    static constexpr uint32_t PER = 2u, LW = 8u;
    static constexpr float GLOBAL = 1.0f;
#if PD_GB10_OK
    static __device__ __forceinline__ void left(const unsigned char* w, uint32_t sc,
                                                uint32_t a[4]) {
        const uint2 v = *reinterpret_cast<const uint2*>(w);
        const uint32_t lo = PdB8::step2(sc & 0xFFu), hi = PdB8::step2(sc >> 8),
                       ol = PdB8::offset2(lo), oh = PdB8::offset2(hi);
        a[0] = pd_b8_pair<0>(v.x, lo, ol), a[1] = pd_b8_pair<0>(v.y, hi, oh);
        a[2] = pd_b8_pair<2>(v.x, lo, ol), a[3] = pd_b8_pair<2>(v.y, hi, oh);
    }
#endif
};

#if PD_GB10_OK
// An access to what other launches or blocks left in the L2 goes past the L1.
__device__ __forceinline__ float4 pd_hcd_load4(const float4* p) {
    float4 v;
    asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}
__device__ __forceinline__ float pd_hcd_load(const float* p) {
    float v;
    asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
}
// the sums' fixed point: steps of 2^-28, 2^23 either way under the count (the
// products are of normalized rows). A part that is no number, or none that
// fits, counts 64 more: its row's sum is no number, and nobody waits for it
constexpr float PD_HCD_FIX = 268435456.0f, PD_HCD_MOST = 8388608.0f / (float)PdHcd::TASKS;
__device__ __forceinline__ unsigned long long pd_hcd_part(float v) {
    const bool fits = fabsf(v) < PD_HCD_MOST;
    return (unsigned long long)__float2ll_rn(fits ? v * PD_HCD_FIX : 0.0f) +
           ((fits ? 1ull : 65ull) << PdHcd::COUNT);
}
__device__ __forceinline__ long long pd_hcd_value(unsigned long long c) {
    return (long long)(c << (64u - PdHcd::COUNT)) >> (64u - PdHcd::COUNT);
}
__device__ __forceinline__ uint32_t pd_hcd_parts(unsigned long long c) {
    return (uint32_t)((c - (unsigned long long)pd_hcd_value(c)) >> PdHcd::COUNT);
}
__device__ __forceinline__ float pd_hcd_sum(unsigned long long c) {
    return pd_hcd_parts(c) < 64u ? __ll2float_rn(pd_hcd_value(c)) * (1.0f / PD_HCD_FIX) : NAN;
}

// The barriers of the warps that work: the one that brings the words is not at
// them.
__device__ __forceinline__ void pd_hcd_bar() {
    asm volatile("bar.sync 1, %0;" ::"n"(PdHcd::NTH) : "memory");
}
__device__ __forceinline__ bool pd_hcd_bar_and(bool v) {
    uint32_t o;
    asm volatile(
        "{ .reg .pred p, q;\n\tsetp.ne.u32 p, %1, 0;\n\tbar.red.and.pred q, 1, %2, p;\n\tselp.u32 "
        "%0, 1, 0, q; }"
        : "=r"(o)
        : "r"((uint32_t)v), "n"(PdHcd::NTH)
        : "memory");
    return o != 0u;
}

// A stream of weights into a block's shared memory, by a warp of its own: 512
// bytes a round, the next asked for as one lands, so that `win` rounds are on
// their way at a time. The memory's rate grows with them, and so does the wait
// of whatever else goes to the L2.
struct PdStream {
    volatile uint32_t* const landed;  // the rounds in shared memory, for the other warps
    uint32_t asked = 0u, in = 0u;
    uint64_t once = 0u;  // round()'s word about its lines: pd_l2_drop()
    __device__ __forceinline__ explicit PdStream(volatile uint32_t* landed) : landed(landed) {}
    // all but the last K rounds asked for are there
    template <int K>
    __device__ __forceinline__ void all_but() {
        pd_f16_cpa_waitN<K>();
        if (asked <= in + (uint32_t)K) return;
        in = asked - (uint32_t)K;
        __syncwarp();
        // the lanes' landed bytes before the count the other warps read them by
        __threadfence_block();
        if ((threadIdx.x & 31u) == 0u) *landed = in;
    }
    // the next round: `bytes` of it are wanted
    __device__ __forceinline__ void round(unsigned char* to, const unsigned char* from,
                                          uint32_t bytes) {
        const uint32_t o = (threadIdx.x & 31u) * 16u;
        pd_f16_cpa16_l2(to + o, from + o, o < bytes, once);
        pd_f16_cpa_commit();
        ++asked;
    }
};

// Blocks that stay for one another. The next launch's blocks go where there is
// room as the last block of this one lets them: were some gone by then, two of
// those would share an SM, each with half its part of the bus, and leave
// another SM empty. So a block that is done stays until all have let go. `n` is
// a word of the launch's half of the scratch (null: not kept): its low 16 bits
// count the blocks that have let go, in 48ths of a launch, the bits above them
// those that are done staying, and the last of those leaves it zero. So it
// holds alike in every launch, a captured one replayed too, whatever ran before.
#define PD_GATE_STAY 50000u  // cycles a block stays at most: nothing but time hangs on it
struct PdGate {
    static constexpr uint32_t ALL = 48u, DONE = 1u << 16;
    uint32_t* const n;
    __device__ __forceinline__ uint32_t now() const {
        uint32_t v;
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(n) : "memory");
        return v;
    }
    __device__ __forceinline__ explicit PdGate(uint32_t* n) : n(n) {}
    // one thread of a block, once
    __device__ __forceinline__ void let_go() const {
        if (n != nullptr)
            asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(n), "r"(ALL / gridDim.x)
                         : "memory");
        PD_PDL_RELEASE();
    }
    // the thread that let go, once, after that
    __device__ __forceinline__ void stay() const {
        if (n == nullptr || (threadIdx.x & 31u) != 0u) return;
        uint32_t c0, c1;
        asm volatile("mov.u32 %0, %clock;" : "=r"(c0));
        do {
            asm volatile("mov.u32 %0, %clock;" : "=r"(c1));
        } while (now() % DONE < ALL && c1 - c0 < PD_GATE_STAY);
        // (one word, so its adds are in one order: a block's let-go is in
        // before it leaves, and every block's before the last one leaves)
        if (atomicAdd(n, DONE) / DONE == gridDim.x - 1u) atomicExch(n, 0u);
    }
};

// What a block's warps tell one another.
struct PdHcdFlags {
    volatile uint32_t landed;    // rounds of the stream
    volatile uint32_t used[24];  // warps done with a piece of it
    volatile uint32_t gone;      // the launch before this one has ended
    volatile uint32_t quit;      // nothing here needs the stream any more
    volatile uint32_t over;      // it has ended, and all it asked for is there
};

// One block's work. The pieces of shared memory, and what its threads keep. OWN
// tasks side by side in the planes are its own, those of as many of each of the
// TEAMS.
template <uint32_t NG, class W, uint32_t OWN, uint32_t TEAMS = 1u>
struct PdHcdBlock {
    using Z = PdHcd;
    using P = PdHcdPlanes<W>;
    static constexpr uint32_t PU = P::PU, PL = P::places(NG * 8u, OWN), XH = Z::xh(OWN),
                              IR = Z::ir(OWN);
    static_assert(2u * OWN * P::MP <= sizeof(PdHcdFlags::used) / 4u && OWN <= Z::OWN,
                  "a count a piece, scales a task");
    // More rows than one group: the sums of two tiles in all four streams are
    // more than a thread's registers, so the down goes a stream at a time, the
    // squares waited for ahead of it. Every piece of it has a place for itself.
    static constexpr bool WIDE = NG > 1u || OWN > 1u;
    static_assert(!WIDE || PL >= P::MP, "a wide walk's down is in shared memory whole");
    const PdHcdArgs& a;
    PdHcdFlags& f;
    unsigned char* const w;   // [PL][WB] the words, the down's and then the up's
    unsigned char* const ij;  // [MU * 4][IB] the inject rows' K steps and the norm's weights
    __half* const xh;         // [n][XH] the task's dims in f16, [4][XD]; then the low-rank rows
    float* const sq;          // [n][SQ]: [4][12] squares, [4] 1/rms
    const uint32_t tid, lane, warp, g, t;

    __device__ __forceinline__ PdHcdBlock(const PdHcdArgs& a, PdHcdFlags& f, unsigned char* sm,
                                          uint32_t tid)
        : a(a), f(f), w(sm), ij(sm + PL * P::WB), xh(reinterpret_cast<__half*>(ij + IR * Z::RB)),
          sq(reinterpret_cast<float*>(xh + a.n * XH)), tid(tid), lane(tid & 31u), warp(tid >> 5),
          g(lane >> 2), t(lane & 3u) {}

    // The block for another phase. What one works out of a thread's number the
    // next may need too, and the compiler keeps it in registers until then: a
    // wide walk has none to spare, and the stack waits behind the words on
    // their way. So to it this is another thread.
    __device__ __forceinline__ PdHcdBlock anew() const {
        return PdHcdBlock(a, f, w, __shfl_sync(0xffffffffu, tid, lane));
    }

    // where a task's words are: a piece of the down (j < np) or of the up after
    // them
    __device__ __forceinline__ const unsigned char* src(uint32_t task, uint32_t j) const {
        const uint32_t nu = Z::units(task), p0 = Z::unit0(task) * PU, np = nu * PU;
        const uint32_t d = WIDE ? j % nu * PU + j / nu : j;  // (by streams)
        return a.pl +
               (j < np ? P::d + (size_t)(p0 + d) * P::WB : P::u + (size_t)(p0 + j - np) * P::WB);
    }
    // the block's own tasks: the `o`th; the pieces of those ahead of it, of one
    // kind; and all of theirs
    static __device__ __forceinline__ uint32_t own(uint32_t o) {
        return blockIdx.x / TEAMS * OWN + o;
    }
    static __device__ __forceinline__ uint32_t ahead(uint32_t o) {
        return (Z::unit0(own(o)) - Z::unit0(own(0u))) * PU;
    }
    // where in the stream task `o`'s pieces of the down begin, or of the up
    static __device__ __forceinline__ uint32_t downs(uint32_t o) {
        return OWN == 1u ? 0u : ahead(o);
    }
    static __device__ __forceinline__ uint32_t ups(uint32_t task, uint32_t o) {
        return OWN == 1u ? Z::units(task) * PU : ahead(OWN) + ahead(o);
    }
    // the inject rows and norm weights of task `o`
    __device__ __forceinline__ unsigned char* inj(uint32_t o) const {
        return ij +
               (OWN == 1u || o == 0u ? 0u : (Z::unit0(own(o)) - Z::unit0(own(0u))) * Z::HC * Z::IB);
    }
    __device__ __forceinline__ unsigned char* place(uint32_t j) const { return w + j % PL * P::WB; }
    // the warp that brings the words of the block's tasks, in the order they
    // are used: the downs of all of them and then the ups; WIN rounds on their
    // way (GB10 counts no more than 31 groups of copies: a wait for the 47 last
    // of them never ends)
    template <int WIN>
    __device__ __forceinline__ void bring() const {
        const uint32_t all = ahead(OWN);  // pieces of a kind
        const PdGate gate(a.gate);
        PdStream s(&f.landed);
        s.once = pd_l2_drop();
        const unsigned char* p = a.pl + P::i + (size_t)Z::unit0(own(0u)) * Z::HC * Z::IB;
        for (uint32_t r = 0; r < IR; ++r)
            s.round(ij + r * Z::RB, p + r * Z::RB,
                    max(all / PU * Z::HC * Z::IB, r * Z::RB) - r * Z::RB);
        s.template all_but<WIN - 1>();
        // the next launch go: once, however the stream ends (the gate counts
        // blocks)
        bool let = false;
        for (uint32_t j = 0; j < 2u * all; ++j) {
            // piece j of the stream takes the place of piece j - PL, once that
            // is used up (as lane 0 reads it: the warp's lanes keep one count
            // of what is in)
            if (j >= PL && __shfl_sync(0xffffffffu, (uint32_t)f.used[j - PL], 0) != Z::NW) {
                s.template all_but<0>();
                while (f.used[j - PL] != Z::NW && f.quit == 0u) {}
            }
            if (__shfl_sync(0xffffffffu, (uint32_t)f.quit, 0) != 0u) break;
            const uint32_t up = j / all, i = j - up * all, o = OWN > 1u && i >= ahead(1u) ? 1u : 0u,
                           task = own(o);
            p = src(task, i - downs(o) + up * Z::units(task) * PU);
            unsigned char* to = place(j);
            const uint32_t last = j + 1u == 2u * all ? P::WR - PD_HCD_AHEAD : ~0u;
            for (uint32_t r = 0; r < P::WR; r += 2u, p += 2u * Z::RB, to += 2u * Z::RB) {
                if (r >= last && !let) go_on(gate), let = true;
                s.round(to, p, Z::RB);
                if (P::WR % 2u == 0u || r + 1u < P::WR) s.round(to + Z::RB, p + Z::RB, Z::RB);
                s.template all_but<WIN - 2>();
            }
        }
        if (!let) go_on(gate);
        s.template all_but<WIN / 2>();
        s.template all_but<WIN / 4>();
        s.template all_but<0>();
        if (lane == 0u) f.over = 1u;
        gate.stay();
    }
    // the next launch may start on its own weights: this one is about to be
    // done with the bus. No sooner than this one's predecessor has ended: the
    // launch after the next shares this one's scratch
    __device__ __forceinline__ void go_on(const PdGate& gate) const {
        if (lane != 0u) return;
        while (f.gone == 0u) {}
        gate.let_go();
    }
    __device__ __forceinline__ void landed(uint32_t rounds) const {
        while (f.landed < rounds) {}
        asm volatile("" ::: "memory");
        __syncwarp();
    }
    // with piece j in
    static __device__ __forceinline__ uint32_t rounds(uint32_t j) { return IR + (j + 1u) * P::WR; }
    // pieces j0 .. j1 of a task, with FIRST its inject rows and norm weights
    // too, by the warps that work: for a block that took a task over, whose own
    // stream ends at that. What it has of shared memory is the block's first
    // task's
    template <bool FIRST>
    __device__ __forceinline__ void fetch(uint32_t task, uint32_t j0, uint32_t j1) const {
        if (tid == 0u) f.quit = 1u;
        while (f.over == 0u) {}
        pd_hcd_bar();
        if (tid == 0u) f.landed = ~0u;  // nothing more comes by itself
        const unsigned char* const p = a.pl + P::i + (size_t)Z::unit0(task) * Z::HC * Z::IB;
        if (FIRST)
            for (uint32_t i = tid * 16u; i < Z::units(task) * Z::HC * Z::IB; i += Z::NTH * 16u)
                pd_f16_cpa16(ij + i, p + i, true);
        for (uint32_t j = j0; j < j1; ++j)
            for (uint32_t i = tid * 16u; i < P::WB; i += Z::NTH * 16u)
                pd_f16_cpa16(place(j) + i, src(task, j) + i, true);
        pd_f16_cpa_commit();
        pd_f16_cpa_waitN<0>();
        pd_hcd_bar();
    }
    // a thread's fours of a task's dims (or of the squares)
    static constexpr uint32_t MINE = (NG * 8u * 48u + Z::NTH - 1u) / Z::NTH;
    struct Dims {
        float4 x[MINE];
    };
    // the task's dims of the state, with FIRST the block's output added in
    // place and the squares sent to the other tasks; and the power of two that
    // brings a stream's dims to one or less
    // (MORE: a task taken over, while this block's registers hold its own)
    template <bool FIRST, bool MORE = false>
    __device__ __forceinline__ void stage(uint32_t task, Dims& x, uint32_t o) const {
        const uint32_t d0 = Z::unit0(task) * 16u, n4 = Z::units(task) * 4u;
        const bool sum = FIRST && a.out != nullptr, parts = sum && a.more != nullptr;
        // every load on its way before the first is used: each is a trip to the
        // L2 that waits behind the words'
        float4 b[MINE];
        float w[MINE];
        #pragma unroll
        for (uint32_t k = 0; k < MINE; ++k) {
            const uint32_t i = tid + k * Z::NTH, r = i / 48u, s = i / 12u % Z::HC, c = i % 12u;
            x.x[k] = b[k] = make_float4(0.f, 0.f, 0.f, 0.f), w[k] = 0.f;
            if (i >= a.n * 48u || c >= n4) continue;
            x.x[k] = pd_hcd_load4(
                reinterpret_cast<const float4*>(a.h + ((size_t)r * Z::HC + s) * Z::H + d0) + c);
            if (!sum) continue;
            if (!parts)
                b[k] = pd_hcd_load4(reinterpret_cast<const float4*>(a.out + (size_t)r * Z::H + d0) +
                                    c);
            w[k] = pd_hcd_load(a.inj + (size_t)r * Z::HC + s);
        }
        if (parts) whole<MORE>(d0, n4, b);
        #pragma unroll
        for (uint32_t k = 0; k < MINE; ++k) {
            const uint32_t i = tid + k * Z::NTH, r = i / 48u, s = i / 12u % Z::HC, c = i % 12u;
            if (i >= a.n * 48u) continue;
            float4 v = x.x[k];
            if (sum && c < n4) {
                const float wgt = 2.0f * pd_q4x_sig(w[k] / (float)Z::HC);
                v = make_float4(fmaf(b[k].x, wgt, v.x), fmaf(b[k].y, wgt, v.y),
                                fmaf(b[k].z, wgt, v.z), fmaf(b[k].w, wgt, v.w));
                reinterpret_cast<float4*>(a.h + ((size_t)r * Z::HC + s) * Z::H + d0)[c] = v;
                x.x[k] = v;
            }
            sq[r * Z::SQ + s * 12u + c] = fmaf(v.x, v.x, v.y * v.y) + fmaf(v.z, v.z, v.w * v.w);
        }
        pd_hcd_bar();
        if (tid < a.n * Z::HC) {
            const uint32_t r = tid / Z::HC, s = tid % Z::HC;
            const float v = fmaxf(sum12(sq + r * Z::SQ + s * 12u), 1.17549435e-38f);
            if (FIRST)
                asm volatile("st.relaxed.gpu.global.f32 [%0], %1;" ::"l"(
                                 reinterpret_cast<float*>(a.ws + Z::SQ_AT) + tid * Z::TASKS + task),
                             "f"(v)
                             : "memory");
            // v < 2^(e + 1), its root below 2^((e + 2) / 2)
            const int e = (int)(__float_as_uint(v) >> 23) - 127;
            sq[r * Z::SQ + Z::S_EXP + o * Z::HC + s] =
                __uint_as_float((uint32_t)(127 - ((e + 2) >> 1)) << 23);
        }
        pd_hcd_bar();
    }
    // a block's output out of its parts: in the order and with the roundings of
    // the launches that add them elsewhere (pd_moe_slot_combine_init,
    // pd_q4x_add_gated_row), once for the four streams, by way of where the
    // squares will be
    template <bool MORE>
    __device__ __forceinline__ void whole(uint32_t d0, uint32_t n4, float4 (&b)[MINE]) const {
        constexpr uint32_t SUMS = (NG * 8u * 12u + Z::NTH - 1u) / Z::NTH;
        float4 p[SUMS][Z::PARTS], y[SUMS];
        float o[SUMS];
        auto part = [&](uint32_t r, uint32_t c, uint32_t j) {
            return pd_hcd_load4(
                reinterpret_cast<const float4*>(a.out + ((size_t)r * Z::PARTS + j) * Z::H + d0) +
                c);
        };
        #pragma unroll
        for (uint32_t k = 0; k < SUMS; ++k) {
            const uint32_t i = tid + k * Z::NTH, r = i / 12u, c = i % 12u;
            if (i >= a.n * 12u || c >= n4) continue;
            #pragma unroll
            for (uint32_t j = 0; j < Z::PARTS && !MORE; ++j) p[k][j] = part(r, c, j);
            y[k] =
                pd_hcd_load4(reinterpret_cast<const float4*>(a.more + (size_t)r * Z::H + d0) + c);
            o[k] = pd_hcd_load(a.open + (size_t)r * a.rs);
        }
        #pragma unroll
        for (uint32_t k = 0; k < SUMS; ++k) {
            const uint32_t i = tid + k * Z::NTH, r = i / 12u, c = i % 12u;
            if (i >= a.n * 12u || c >= n4) continue;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (uint32_t j = 0; j < Z::PARTS; ++j) {
                const float4 q = MORE ? part(r, c, j) : p[k][j];
                v = make_float4(v.x + q.x, v.y + q.y, v.z + q.z, v.w + q.w);
            }
            const float g = pd_q4x_sig(o[k]);
            reinterpret_cast<float4*>(sq + r * Z::SQ)[c] =
                make_float4(fmaf(y[k].x, g, v.x), fmaf(y[k].y, g, v.y), fmaf(y[k].z, g, v.z),
                            fmaf(y[k].w, g, v.w));
        }
        pd_hcd_bar();
        #pragma unroll
        for (uint32_t k = 0; k < MINE; ++k) {
            const uint32_t i = tid + k * Z::NTH, r = i / 48u, c = i % 12u;
            if (i < a.n * 48u) b[k] = reinterpret_cast<const float4*>(sq + r * Z::SQ)[c];
        }
        pd_hcd_bar();
    }
    static __device__ __forceinline__ float sum12(const float* p) {
        return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7])) +
               ((p[8] + p[9]) + (p[10] + p[11]));
    }
    static __device__ __forceinline__ float sum8(const float* p) {
        return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
    }
    // a look at four tasks' squares
    __device__ __forceinline__ float4 look(uint32_t i) const {
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (i < a.n * 48u) v = pd_hcd_load4(reinterpret_cast<const float4*>(a.ws + Z::SQ_AT) + i);
        return v;
    }
    __device__ __forceinline__ void look(Dims& l) const {
        #pragma unroll
        for (uint32_t k = 0; k < MINE; ++k) l.x[k] = look(tid + k * Z::NTH);
    }
    // all of them, from an early look or `spins` more; or not yet
    __device__ __forceinline__ bool squares(Dims& l, uint32_t spins) const {
        #pragma unroll
        for (uint32_t k = 0; k < MINE; ++k) {
            const uint32_t i = tid + k * Z::NTH;
            if (i >= a.n * 48u) continue;
            float4 v = l.x[k];
            while (!(v.x != 0.f && v.y != 0.f && v.z != 0.f && v.w != 0.f)) {
                if (spins-- == 0u) return false;
                v = look(i);
            }
            l.x[k] = v;
            sq[i / 48u * Z::SQ + i % 48u] = (v.x + v.y) + (v.z + v.w);
        }
        return true;
    }
    __device__ __forceinline__ void norms() const {
        if (tid < a.n * Z::HC) {
            float* const p = sq + tid / Z::HC * Z::SQ;
            p[Z::S_INV + tid % Z::HC] =
                1.0f / sqrtf(sum12(p + tid % Z::HC * 12u) / (float)Z::H + a.eps);
        }
        pd_hcd_bar();
    }
    // what a stream's products are of the normalized row's: its 1/rms over the
    // scale of its f16 row
    __device__ __forceinline__ void shares(uint32_t o) const {
        if (tid < a.n * Z::HC) {
            float* const p = sq + tid / Z::HC * Z::SQ + tid % Z::HC;
            p[Z::S_OUT] = p[Z::S_INV] / p[Z::S_EXP + o * Z::HC];
        }
        pd_hcd_bar();
    }
    // the norm's weight at dim `d` of task `o`, a stream `s`
    __device__ __forceinline__ const float* weight(uint32_t o, uint32_t s, uint32_t d) const {
        return reinterpret_cast<const float*>(inj(o) + (d / 16u * Z::HC + s) * Z::IB + 128u) +
               d % 16u;
    }
    // the staged dims times the norm's weights, scaled, in f16
    __device__ __forceinline__ void put(const Dims& x, uint32_t o) const {
        landed(IR);
        #pragma unroll
        for (uint32_t k = 0; k < sizeof(Dims) / 16u; ++k) {
            const uint32_t i = tid + k * Z::NTH, r = i / 48u, j = i % 48u;
            if (i >= a.n * 48u) break;
            const float4 w = *reinterpret_cast<const float4*>(weight(o, j / 12u, j % 12u * 4u)),
                         v = x.x[k];
            const float e = sq[r * Z::SQ + Z::S_EXP + o * Z::HC + j / 12u];
            uint2 b;
            *reinterpret_cast<__half2*>(&b.x) =
                __floats2half2_rn(fmaf(v.x, w.x, v.x) * e, fmaf(v.y, w.y, v.y) * e);
            *reinterpret_cast<__half2*>(&b.y) =
                __floats2half2_rn(fmaf(v.z, w.z, v.z) * e, fmaf(v.w, w.w, v.w) * e);
            reinterpret_cast<uint2*>(xh + r * XH + o * Z::HC * Z::XD)[j] = b;
        }
        pd_hcd_bar();
    }
    // the f16 row of a lane's right side in group q (past the batch: any row,
    // its products are dropped)
    __device__ __forceinline__ const __half* row(uint32_t q) const {
        return xh + min(q * 8u + g, a.n - 1u) * XH;
    }
    // the task's part of the low-rank rows, two tiles a warp, and of the inject
    // logits
    struct Parts {
        float sum[2][NG][4], ia[NG][4];
    };
    static __device__ __forceinline__ void none(float (&v)[2][NG][4]) {
        #pragma unroll
        for (uint32_t i = 0; i < NG * 8u; ++i) v[i / (NG * 4u)][i / 4u % NG][i % 4u] = 0.f;
    }
    static __device__ __forceinline__ void none(float (&v)[NG][4]) {
        #pragma unroll
        for (uint32_t i = 0; i < NG * 4u; ++i) v[i / 4u][i % 4u] = 0.f;
    }
    // the products of a stream's K step: unit `u` of task `o`, its words the
    // `i`th of the piece at `p`
    __device__ __forceinline__ void step(const unsigned char* p, uint32_t i, uint32_t o, uint32_t s,
                                         uint32_t u, float (&acc)[2][NG][4]) const {
        uint32_t c[2][4];
        #pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t z = i * 16u + warp * 2u + k;
            W::left(p + P::SC + (z * 32u + lane) * W::LW,
                    reinterpret_cast<const uint16_t*>(p + z * 16u)[g], c[k]);
        }
        #pragma unroll
        for (uint32_t q = 0; q < NG; ++q) {
            const __half* const x = row(q) + (o * Z::HC + s) * Z::XD + u * 16u + t * 2u;
            const uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(x),
                                   *reinterpret_cast<const uint32_t*>(x + 8)};
            pd_f16_mma(acc[0][q], c[0], b);
            pd_f16_mma(acc[1][q], c[1], b);
        }
    }
    // the inject rows' step of unit `u` and this warp's stream: warps 0 .. 3
    // those of units 0 and 2, 4 .. 7 of unit 1
    __device__ __forceinline__ void inject(uint32_t o, uint32_t u, float (&ia)[NG][4]) const {
        if ((warp >> 2) != (u & 1u)) return;
        uint32_t c[4] = {0u, 0u, 0u, 0u};
        if (g < Z::HC) {
            const uint32_t* const q =
                reinterpret_cast<const uint32_t*>(inj(o) + (u * Z::HC + (warp & 3u)) * Z::IB) +
                g * 8u + t;
            c[0] = q[0], c[2] = q[4];
        }
        #pragma unroll
        for (uint32_t q = 0; q < NG; ++q)
            pd_hcd_mma(ia[q], c, row(q) + (o * Z::HC + (warp & 3u)) * Z::XD + u * 16u + t * 2u);
    }
    // a stream's products into the sums, by its share of the normalized rows
    __device__ __forceinline__ void fold(uint32_t s, const float (&acc)[2][NG][4], Parts& o) const {
        #pragma unroll
        for (uint32_t q = 0; q < NG; ++q) {
            #pragma unroll
            for (uint32_t c = 0; c < 2u; ++c) {
                const float p = sq[min(q * 8u + t * 2u + c, a.n - 1u) * Z::SQ + Z::S_OUT + s];
                #pragma unroll
                for (uint32_t k = 0; k < 4u; ++k) {
                    float& v = o.sum[k >> 1][q][(k & 1u) * 2u + c];
                    v = s == 0u ? acc[k >> 1][q][(k & 1u) * 2u + c] * p
                                : fmaf(acc[k >> 1][q][(k & 1u) * 2u + c], p, v);
                }
            }
        }
    }
    // one group: unit after unit as the words come, the streams apart, and an
    // early look at the squares
    struct Apart {
        float acc[PdHcd::HC][2][NG][4];
    };
    __device__ __forceinline__ void down(uint32_t task, Apart& o, Parts& to, Dims& l,
                                         bool taken = false) const {
        const uint32_t nu = Z::units(task);
        #pragma unroll
        for (uint32_t s = 0; s < Z::HC; ++s) none(o.acc[s]);
        none(to.ia);
        #pragma unroll
        for (uint32_t u = 0; u < Z::MU; ++u) {
            if (u < nu) {
                if (taken && u != 0u) fetch<false>(task, u * PU, (u + 1u) * PU);
                #pragma unroll
                for (uint32_t s = 0; s < Z::HC; ++s) {
                    const uint32_t j = u * PU + s / W::PER;
                    if (s % W::PER == 0u) { landed(rounds(j)); }
                    step(place(j), s % W::PER, 0u, s, u, o.acc[s]);
                    if (s % W::PER == W::PER - 1u) used(j, 1u);
                }
                inject(0u, u, to.ia);
            }
            if (u == PD_HCD_LOOK && !taken) look(l);
        }
    }
    // more: stream `s` over the task's units; the task has the places of the
    // block's `o`th, its pieces come from `j0` on
    __device__ __forceinline__ void stream(uint32_t task, uint32_t o, uint32_t j0, uint32_t s,
                                           float (&acc)[2][NG][4], Parts& to) const {
        const uint32_t nu = Z::units(task);
        none(acc);
        if (s == 0u) none(to.ia);
        #pragma unroll
        for (uint32_t u = 0; u < Z::MU; ++u) {
            if (u >= nu) break;
            const uint32_t j = j0 + s / W::PER * nu + u;
            if (s % W::PER == 0u) landed(rounds(j));
            step(place(j), s % W::PER, o, s, u, acc);
            if (s % W::PER == W::PER - 1u) used(j, 1u);
            if (s == 0u) inject(o, u, to.ia);
        }
    }
    // a warp is done with a piece of the stream: `n` of the NW its place is
    // free after
    __device__ __forceinline__ void used(uint32_t j, uint32_t n) const {
        __syncwarp();
        if (lane == 0u) atomicAdd(const_cast<uint32_t*>(f.used + j), n);
    }
    // the parts added to the other tasks'
    __device__ __forceinline__ void add(const Parts& o) const {
        const uint32_t n = a.n;
        // the inject rows' parts added up in the block: their four sums are one
        // line of the L2, for all the blocks
        if (g < Z::HC)
            #pragma unroll
            for (uint32_t q = 0; q < NG; ++q)
                #pragma unroll
                for (uint32_t c = 0; c < 2u; ++c) {
                    const uint32_t r = q * 8u + t * 2u + c;
                    if (r < n)
                        sq[r * Z::SQ + g * 12u + warp] =
                            o.ia[q][c] * sq[r * Z::SQ + Z::S_OUT + (warp & 3u)];
                }
        // a tile's row of sums is a line of the L2: a request's 16 side by side
        // in half a warp, two requests an add
        #pragma unroll
        for (uint32_t q = 0; q < NG; ++q) {
            if (q * 8u >= n) break;
            #pragma unroll
            for (uint32_t k = 0; k < 2u; ++k) {
                float v[4];
                #pragma unroll
                for (uint32_t c = 0; c < 4u; ++c) v[c] = o.sum[k][q][c] * a.sd;
                #pragma unroll
                for (uint32_t h = 0; h < 4u; ++h) {
                    if (q * 8u + h * 2u >= n) break;
                    const uint32_t r = q * 8u + h * 2u + (lane >> 4),
                                   c = (lane >> 4) + ((lane >> 3) & 1u) * 2u;
                    float e = 0.f;
                    #pragma unroll
                    for (uint32_t i = 0; i < 4u; ++i) {
                        const float x = __shfl_sync(0xffffffffu, v[i], ((lane & 7u) << 2) + h);
                        if (i == c) e = x;
                    }
                    if (r < n)
                        atomicAdd(reinterpret_cast<unsigned long long*>(
                                      a.ws + Z::sum_at(r, (warp * 2u + k) * 16u + (lane & 15u))),
                                  pd_hcd_part(e));
                }
            }
        }
        pd_hcd_bar();
        if (tid < n * Z::HC)
            atomicAdd(reinterpret_cast<unsigned long long*>(
                          a.ws + Z::sum_at(tid / Z::HC, Z::LR + tid % Z::HC)),
                      pd_hcd_part(sum8(sq + tid / Z::HC * Z::SQ + tid % Z::HC * 12u)));
    }
    static __device__ __forceinline__ void pair(const uint32_t* p, unsigned long long (&c)[2]) {
        asm volatile("ld.relaxed.gpu.global.v2.u64 {%0,%1}, [%2];"
                     : "=l"(c[0]), "=l"(c[1])
                     : "l"(p)
                     : "memory");
    }
    static __device__ __forceinline__ bool whole(const unsigned long long (&c)[2]) {
        return pd_hcd_parts(c[0]) % 64u == Z::TASKS && pd_hcd_parts(c[1]) % 64u == Z::TASKS;
    }
    // the rows' sums, once every part is in: the low-rank rows through the
    // silu; `first` also writes the inject logits
    __device__ __forceinline__ void rows(bool first) const {
        // (a thread's loads on their way together: eight rows' are five)
        constexpr uint32_t PAIRS = Z::RO / 2u, AT_ONCE = 5u;
        // one thread looks until a block's last part is there from all of them:
        // the lines are being added to
        if (tid == 0u) {
            unsigned long long c[2];
            do pair(a.ws + Z::sum_at(0u, Z::LR), c);
            while (!whole(c));
        }
        pd_hcd_bar();
        for (uint32_t i0 = tid; i0 < a.n * PAIRS; i0 += AT_ONCE * Z::NTH) {
            unsigned long long c[AT_ONCE][2];
            #pragma unroll
            for (uint32_t b = 0; b < AT_ONCE; ++b) {
                const uint32_t i = i0 + b * Z::NTH;
                c[b][0] = c[b][1] = 0u;
                if (i < a.n * PAIRS) pair(a.ws + Z::sum_at(i / PAIRS, i % PAIRS * 2u), c[b]);
            }
            #pragma unroll
            for (uint32_t b = 0; b < AT_ONCE; ++b) {
                const uint32_t i = i0 + b * Z::NTH, r = i / PAIRS, j = i % PAIRS;
                if (i >= a.n * PAIRS) continue;
                while (!whole(c[b])) pair(a.ws + Z::sum_at(r, j * 2u), c[b]);
                float v0 = pd_hcd_sum(c[b][0]), v1 = pd_hcd_sum(c[b][1]);
                if (j >= Z::LR / 2u) {
                    if (first && a.inj_out != nullptr) {
                        float* const o = a.inj_out + (size_t)r * Z::HC + (j * 2u - Z::LR);
                        o[0] = v0, o[1] = v1;
                    }
                    continue;
                }
                v0 *= 1.0f / (float)Z::HC, v1 *= 1.0f / (float)Z::HC;
                reinterpret_cast<__half2*>(xh + r * XH)[j] =
                    __floats2half2_rn(v0 * pd_q4x_sig(v0), v1 * pd_q4x_sig(v1));
            }
        }
        pd_hcd_bar();
    }
    // the gates of the task's dims (a tile: 4 dims of the 4 streams) and the
    // streams' mix. Two units are a tile a warp; the third's tiles are two
    // warps', half the low-rank columns each
    __device__ __forceinline__ void up(uint32_t task, uint32_t o, uint32_t j0,
                                       bool taken = false) const {
        const uint32_t nu = Z::units(task), np = nu * PU;
        float acc[NG][4];
        float2 x[NG][2];
        ask(task, warp, x);
        if (taken) fetch<true>(task, np, np + 2u * PU);
        uint32_t j = j0 + (warp >> 2) * PU + (warp & 3u) / W::PER;
        landed(rounds(j));
        gates<16u>(place(j), 0u, acc);
        // the third unit's pieces may be waiting for these places, or the next
        // task's
        if (PL < P::MP || OWN > 1u) used(j, Z::NW / W::PER);
        mix(task, o, warp, acc, x);
        if (nu < 3u) return;
        ask(task, 8u + (warp & 3u), x);
        if (taken) fetch<false>(task, np + 2u * PU, np + 3u * PU);
        j = j0 + 2u * PU + (warp & 3u) / W::PER;
        landed(rounds(j));
        gates<8u>(place(j), (warp >> 2) * 8u, acc);
        if (OWN > 1u) used(j, Z::NW / W::PER / 2u);
        float* const h =
            reinterpret_cast<float*>(
                PL > P::MP ? w + 2u * P::WB : reinterpret_cast<unsigned char*>(sq + a.n * Z::SQ)) +
            (warp & 3u) * NG * 128u + lane;
        if (warp >= 4u)
            #pragma unroll
            for (uint32_t i = 0; i < NG * 4u; ++i) h[i * 32u] = acc[i / 4u][i % 4u];
        pd_hcd_bar();
        if (warp >= 4u) return;
        #pragma unroll
        for (uint32_t i = 0; i < NG * 4u; ++i) acc[i / 4u][i % 4u] += h[i * 32u];
        mix(task, o, 8u + warp, acc, x);
    }
    // the state's dims a lane of tile z mixes: streams s and s + 2 of its two
    // rows, as stage left them
    __device__ __forceinline__ void ask(uint32_t task, uint32_t z, float2 x[NG][2]) const {
        const float* const p =
            a.h + Z::unit0(task) * 16u + z * 4u + (g & 3u) + (size_t)(g >> 2) * Z::H;
        #pragma unroll
        for (uint32_t i = 0; i < NG * 2u; ++i) {
            const uint32_t r = i / 2u * 8u + t * 2u + i % 2u;
            x[i / 2u][i % 2u] = make_float2(0.f, 0.f);
            if (r < a.n)
                x[i / 2u][i % 2u] = make_float2(pd_hcd_load(p + (size_t)r * Z::HC * Z::H),
                                                pd_hcd_load(p + ((size_t)r * Z::HC + 2u) * Z::H));
        }
    }
    // a tile's products with K steps k0 .. k0 + KN, out of its piece
    template <uint32_t KN>
    __device__ __forceinline__ void gates(const unsigned char* p, uint32_t k0,
                                          float acc[NG][4]) const {
        #pragma unroll
        for (uint32_t i = 0; i < NG * 4u; ++i) acc[i / 4u][i % 4u] = 0.f;
        #pragma unroll 4
        for (uint32_t k = k0; k < k0 + KN; ++k) {
            uint32_t c[4];
            const uint32_t i = (warp & 3u) % W::PER * 16u + k;
            W::left(p + P::SC + (i * 32u + lane) * W::LW,
                    reinterpret_cast<const uint16_t*>(p + i * 16u)[g], c);
            #pragma unroll
            for (uint32_t q = 0; q < NG; ++q) pd_hcd_mma(acc[q], c, row(q) + k * 16u + t * 2u);
        }
    }
    __device__ __forceinline__ void mix(uint32_t task, uint32_t o, uint32_t z,
                                        const float acc[NG][4], const float2 x[NG][2]) const {
        const uint32_t s = g >> 2, d = z * 4u + (g & 3u), n = a.n;
        const float w0 = *weight(o, s, d), w1 = *weight(o, s + 2u, d);
        #pragma unroll
        for (uint32_t q = 0; q < NG; ++q) {
            float m[2];
            #pragma unroll
            for (uint32_t c = 0; c < 2u; ++c) {
                const uint32_t r = q * 8u + t * 2u + c;
                float e = 0.0f;
                if (r < n) {
                    const float* const p = sq + r * Z::SQ + Z::S_INV + s;
                    const float2 v = x[q][c];
                    e = fmaf(pd_q4x_sig(acc[q][c] * a.su), fmaf(v.x, w0, v.x) * p[0],
                             pd_q4x_sig(acc[q][c + 2u] * a.su) * (fmaf(v.y, w1, v.y) * p[2]));
                }
                m[c] = e + __shfl_xor_sync(0xffffffffu, e, 16);
            }
            const uint32_t r = q * 8u + t * 2u + s;
            if (r < n) a.bi[(size_t)r * Z::H + Z::unit0(task) * 16u + d] = m[s] / (float)Z::HC;
        }
    }
};
#endif  // PD_GB10_OK

template <uint32_t NG, class W, uint32_t OWN, uint32_t TEAMS>
__global__ void __launch_bounds__(PdHcd::NTH + 32u, NG == 1u && OWN == 1u ? PD_HCD_PER : 1)
    pd_nvf4_hc_chain_kernel(const PdHcdArgs args) {
#if PD_GB10_OK
    using Z = PdHcd;
    using B = PdHcdBlock<NG, W, OWN, TEAMS>;
    const PdHcdArgs a = TEAMS > 1u ? args.of(blockIdx.x % TEAMS) : args;
    // (the memory brings 64 bytes at a time: a place that starts off such a
    // line slows the stream)
    extern __shared__ __align__(128) unsigned char pd_hcd_sm[];
    __shared__ uint32_t word, last, mine[Z::TASKS];
    __shared__ PdHcdFlags flags;
    // (of the team)
    const uint32_t tid = threadIdx.x, b = blockIdx.x / TEAMS, blocks = gridDim.x / TEAMS, n = a.n;
    uint32_t* const claim = a.ws + Z::C_CLAIM;
    if (tid < sizeof(PdHcdFlags) / 4u) reinterpret_cast<volatile uint32_t*>(&flags)[tid] = 0u;
    __syncthreads();
    const B k(a, flags, pd_hcd_sm, tid);
    if (tid >= Z::NTH) {
        if (OWN > 1u || Z::units(b) == Z::MU) k.template bring<3 * PD_HCD_WIN>();
        else k.template bring<2 * PD_HCD_WIN>();
        return;
    }
    if (tid == 0u) word = atomicExch(claim + b, 1u);
    PD_PDL_ARM_WAIT();
    if (tid == 0u) flags.gone = 1u;
    pd_hcd_bar();
    uint32_t have = 0u, left = 0u;  // the tasks this block has
    const bool won = word == 0u;
    typename B::Dims x;
    if (won) {
        #pragma unroll
        for (uint32_t o = 0; o < OWN; ++o) {
            k.anew().template stage<true>(B::own(o), x, o);
            if (tid == 0u) mine[o] = B::own(o);
            k.anew().put(x, o);
        }
        have = OWN;
    } else if (tid == 0u) {
        flags.quit = 1u;
    }
    if (have != 0u) {
        typename B::Parts o;
        typename B::Dims l;
        typename B::Apart all;  // one group's
        float acc[2][NG][4];    // more groups'
        if constexpr (B::WIDE) k.anew().look(l);
        else k.down(b, all, o, l);
        // every task's squares: or those of a block that nobody has begun,
        // whose tasks this one then takes
        while (!pd_hcd_bar_and(k.anew().squares(l, PD_HCD_SPINS))) {
            if (tid == 0u) {
                uint32_t j = 0u;
                #pragma unroll 1
                while (j < blocks && atomicExch(claim + j, 1u) != 0u) ++j;
                word = j;
            }
            pd_hcd_bar();
            const uint32_t j = word;
            pd_hcd_bar();
            if (j == blocks) continue;
            #pragma unroll 1
            for (uint32_t i = 0; i < OWN; ++i) {
                k.anew().template stage<true, true>(j * OWN + i, x, 0u);
                if (tid == 0u) mine[have] = j * OWN + i;
                ++have;
            }
        }
        k.anew().norms();
        bool first = b == 0u;
        for (uint32_t i = 0;;) {  // its own tasks, then those it took
            const uint32_t task = i < OWN ? B::own(i) : mine[i], at = i < OWN ? i : 0u,
                           j0 = i < OWN ? B::downs(i) : 0u;
            if (i >= OWN) {
                first = first || task == 0u;
                k.template fetch<true>(task, 0u, B::WIDE ? Z::units(task) * B::PU : B::PU);
            }
            // its scales, where another task's are now; the squares are those
            // of the sums no more
            if (have > OWN) {
                k.anew().template stage<false>(task, x, at);
                if (i >= OWN) k.anew().put(x, at);
                if constexpr (!B::WIDE)
                    if (i >= OWN) {
                        k.down(task, all, o, l, true);
                        pd_hcd_bar();
                    }
            }
            k.anew().shares(at);
            #pragma unroll
            for (uint32_t s = 0; s < Z::HC; ++s) {
                if constexpr (B::WIDE) {
                    k.anew().stream(task, at, j0, s, acc, o);
                    k.anew().fold(s, acc, o);
                } else {
                    k.anew().fold(s, all.acc[s], o);
                }
            }
            if (i != 0u) pd_hcd_bar();
            k.anew().add(o);
            if (++i == have) break;
            pd_hcd_bar();
        }
        if (have > 1u) pd_hcd_bar();
        k.anew().rows(first);
    }
    // past this block's last read of the sums: whoever is last to get here
    // clears the scratch
    if (tid == 0u) left = atomicAdd(a.ws + Z::C_LEFT, 1u);
    for (uint32_t i = 0; i < have; ++i) {
        const uint32_t task = i < OWN ? B::own(i) : mine[i];
        // (every task's words are fetched then, to where the first one's go)
        const bool taken = have > OWN;
        k.anew().up(task, taken ? 0u : i, taken ? Z::units(task) * B::PU : B::ups(task, i), taken);
        if (have > 1u) pd_hcd_bar();
    }
    // (not in `word`: there is no barrier between that and a block whose tasks
    // another took, and a warp that is slow to read its answer would read this
    // instead, find the tasks its own and wait for the others of the block for
    // ever)
    if (tid == 0u) last = left;
    pd_hcd_bar();
    if (last == blocks - 1u) {
        uint4* const z = reinterpret_cast<uint4*>(a.ws);
        const uint32_t nq = (Z::SQ_AT + n * Z::SQ_ROW) / 4u, ns = n * Z::LINES * 8u;
        for (uint32_t i = tid; i < nq + ns; i += Z::NTH)
            z[i < nq ? i : (Z::SUMS_AT + (i - nq) / 8u * Z::PITCH) / 4u + (i - nq) % 8u] =
                make_uint4(0u, 0u, 0u, 0u);
    }
#else
    (void)args;
#endif
}

// The planes of PdHcdPlanes out of the images of the down [256][8192] and the
// up [8192][256] - NVFP4's (low nibble first, an e4m3 scale byte a 16) or B8's
// - and the 4 inject rows as f16 [4][8192], the grouped norm's weight [4][2048]
// beside them.
template <class W>
__global__ void pd_nvf4_hc_chain_pack_kernel(
    const uint8_t* __restrict__ d, const uint8_t* __restrict__ ds, const __half* __restrict__ inj,
    const uint8_t* __restrict__ u, const uint8_t* __restrict__ us, const float* __restrict__ nw,
    unsigned char* __restrict__ pl) {
    using Z = PdHcd;
    using P = PdHcdPlanes<W>;
    // a K step of a tile, a lane a thread: [plane][unit][4][16]
    const uint32_t i = blockIdx.x * (blockDim.x / 32u) + (threadIdx.x >> 5),
                   lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    if (i >= 2u * Z::NU * 64u) return;
    const bool down = i < Z::NU * 64u;
    const uint32_t unit = i / 64u % Z::NU, y = i / 16u % 4u, z = i % 16u;
    const uint8_t* const codes = down ? d : u;
    const uint8_t* const scales = down ? ds : us;
    const uint32_t in = down ? Z::HC * Z::H : Z::LR;
    // the plane's row of tile row r, and the step's first channel: the down's
    // (stream y, tile z), the up's (tile y, step z)
    const uint32_t k0 = down ? y * Z::H + unit * 16u : z * 16u;
    auto row = [&](uint32_t r) {
        return down ? z * 16u + r : (r >> 2) * Z::H + unit * 16u + y * 4u + (r & 3u);
    };
    constexpr bool FOUR = W::LW == 4u;
    uint32_t w[2] = {0u, 0u};
    for (uint32_t e = 0; e < 8u; ++e) {
        const uint32_t r = row(g + ((e >> 1) & 1u) * 8u),
                       k = k0 + t * 2u + (e & 1u) + (e >> 2) * 8u;
        if (FOUR)
            w[0] |= ((codes[(size_t)r * (in / 2u) + (k >> 1)] >> ((k & 1u) * 4u)) & 15u)
                    << (pd_hcd_nib(e) * 4u);
        else
            w[(e >> 1) & 1u] |= (uint32_t)codes[(size_t)r * in + k]
                                << (((e & 1u) + (e >> 2) * 2u) * 8u);
    }
    // the step's place in its piece
    const uint32_t at = y % W::PER * 16u + z;
    unsigned char* const p =
        pl + (down ? P::d : P::u) + ((size_t)unit * P::PU + y / W::PER) * P::WB;
    for (uint32_t i = 0; i < W::LW / 4u; ++i)
        reinterpret_cast<uint32_t*>(p + P::SC + (at * 32u + lane) * W::LW)[i] = w[i];
    if (lane < 16u) {
        // row g's byte and row g + 8's side by side
        const uint32_t r = row((lane >> 1) + (lane & 1u) * 8u), block = FOUR ? 16u : PdB8::BLOCK;
        p[at * 16u + lane] = scales[(size_t)r * (in / block) + k0 / block];
    }
    if (down && z < Z::HC && lane < 16u)
        reinterpret_cast<__half*>(pl + P::i + ((size_t)unit * Z::HC + y) * Z::IB)[z * 16u + lane] =
            inj == nullptr ? __ushort_as_half(0) : inj[(size_t)z * Z::HC * Z::H + k0 + lane];
    if (down && z == 0u && lane < 16u)
        reinterpret_cast<float*>(pl + P::i + ((size_t)unit * Z::HC + y) * Z::IB + 128u)[lane] =
            nw[k0 + lane];
}

#ifdef PD_BS_HOST
static bool pd_nvf4_hc_chain_takes(uint32_t hc, uint32_t hidden, uint32_t lr, uint32_t rows,
                                   uint32_t bits) {
    static const bool off = [] {
        const char* e = pd_env("PADDOCK_NV4_HC_CHAIN");
        return e != nullptr && e[0] == '0';
    }();
    if (off) return false;
    return pd_pdl_gb10() && hc == PdHcd::HC && hidden == PdHcd::H && lr == PdHcd::LR &&
           rows <= PdHcd::TEAMS * PdHcd::MAXR && (bits == 4u || bits == 8u);
}
// false: the device refused the launch its shared memory, nothing launched
template <uint32_t NG, class W, uint32_t OWN, uint32_t TEAMS>
static bool pd_nvf4_hc_chain_at(const PdHcdArgs& a, cudaStream_t st) {
    using P = PdHcdPlanes<W>;
    static const bool fits = pd_smem_fits(
        (const void*)pd_nvf4_hc_chain_kernel<NG, W, OWN, TEAMS>, P::smem(NG * 8u, OWN));
    if (!fits) return false;
    pd_pdl_go(pd_nvf4_hc_chain_kernel<NG, W, OWN, TEAMS>, dim3(PdHcd::TASKS / OWN * TEAMS),
              dim3(PdHcd::NTH + 32u), P::smem(a.n0, OWN), st, a);
    return true;
}
template <uint32_t NG, class W>
static bool pd_nvf4_hc_chain_go(const PdHcdArgs& a, cudaStream_t st) {
    // beside another walk's launches half the blocks, with two tasks each, are
    // there sooner than all of them. (Past 32 rows the two teams of them take
    // every SM, whatever the stream's share.)
    if constexpr (NG > PdHcd::MAXR / 8u)
        return pd_nvf4_hc_chain_at<NG / PdHcd::TEAMS, W, 2u, PdHcd::TEAMS>(a, st);
    else if (pd_lane_blocks(st, PdHcd::TASKS) < PdHcd::TASKS)
        return pd_nvf4_hc_chain_at<NG, W, 2u, 1u>(a, st);
    else return pd_nvf4_hc_chain_at<NG, W, 1u, 1u>(a, st);
}
template <class W>
static bool pd_nvf4_hc_chain_run(PdHcdArgs a, cudaStream_t st) {
    a.sd *= W::GLOBAL, a.su *= W::GLOBAL;
    if (a.n > PdHcd::MAXR) {
        a.n0 = (a.n + 15u) / 16u * 8u;
        if (a.n0 <= 24u) return pd_nvf4_hc_chain_go<6u, W>(a, st);
        return pd_nvf4_hc_chain_go<8u, W>(a, st);
    }
    switch ((a.n + 7u) / 8u) {
        case 1u:
            return pd_nvf4_hc_chain_go<1u, W>(a, st);
        case 2u:
            return pd_nvf4_hc_chain_go<2u, W>(a, st);
        case 3u:
            return pd_nvf4_hc_chain_go<3u, W>(a, st);
        default:
            return pd_nvf4_hc_chain_go<4u, W>(a, st);
    }
}
#endif

// 1212: what the launch needs: with what = 0 the bytes of a mix's planes, with
// 1 the u32 words of its scratch (zeroed by the caller once; two of them, for
// `turn` 0 and 1), with 2 the rows it takes at most, with 3 the parts of a
// block's output it sums (slot 1214's `more`). bits: 4, images in NVFP4; 8, in
// B8 (gemm/b8.cuh). 0: not this device's, or not this shape.
PD_EXPORT unsigned long long pd_nvf4_hc_chain_size(uint32_t what, uint32_t hc, uint32_t hidden,
                                                   uint32_t lr, uint32_t bits) {
#ifdef PD_BS_HOST
    if (!pd_nvf4_hc_chain_takes(hc, hidden, lr, 1u, bits)) return 0u;
    if (what == 0u) return bits == 4u ? PdHcdPlanes<PdHcdW4>::bytes : PdHcdPlanes<PdHcdW8>::bytes;
    return what == 1u ? PdHcd::ALL : what == 2u ? PdHcd::TEAMS * PdHcd::MAXR : PdHcd::PARTS;
#else
    (void)what;
    (void)hc;
    (void)hidden;
    (void)lr;
    (void)bits;
    return 0u;
#endif
}

// 1213: those planes out of a mix's images (the down [lr][hc * hidden], the up
// [hc * hidden][lr], row-major: `bits` 4, NVFP4, or 8, B8) and its f16 inject
// rows [hc][hc * hidden] (null: a mix that injects nothing), with the
// grouped norm's f32 weight [hc][hidden] of the mix. Once, at load.
PD_EXPORT int pd_nvf4_hc_chain_pack(const void* down, const void* down_scale, const void* inject,
                                    const void* up, const void* up_scale, const void* norm_w,
                                    void* plane, uint32_t hc, uint32_t hidden, uint32_t lr,
                                    uint32_t bits, void* stream) {
#ifdef PD_BS_HOST
    if (!pd_nvf4_hc_chain_takes(hc, hidden, lr, 1u, bits)) return -1;
    auto* const pack =
        bits == 4u ? pd_nvf4_hc_chain_pack_kernel<PdHcdW4> : pd_nvf4_hc_chain_pack_kernel<PdHcdW8>;
    pack<<<2u * PdHcd::NU * 64u / 8u, 256, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)down, (const uint8_t*)down_scale, (const __half*)inject, (const uint8_t*)up,
        (const uint8_t*)up_scale, (const float*)norm_w, (unsigned char*)plane);
    return pd_launch_status();
#else
    (void)down;
    (void)down_scale;
    (void)inject;
    (void)up;
    (void)up_scale;
    (void)norm_w;
    (void)plane;
    (void)hc;
    (void)hidden;
    (void)lr;
    (void)bits;
    (void)stream;
    return -1;
#endif
}

// 1214: the mix. h [rows][hc][hidden] f32 takes the block's output `out`
// [rows][hidden] (null: none is added) weighed by the logits `inj` [rows][hc];
// this mix's go to inj_out (may be `inj`, or null), its output to bi
// [rows][hidden]. With `more` the output is yet to be summed: `out`
// [rows][8][hidden] the parts of it, `more` [rows][hidden] what comes on top of
// them times the sigmoid of open[row * open_stride].
// plane: slot 1213's of `bits`; scale_down, scale_up the images' global scales;
// ws slot 1212's scratch, zero, and `turn` how many launches it has had:
// launches one apart take turns with its halves. Only whether it is odd
// counts, so a captured launch replays as it is. -1: declined, nothing touched.
PD_EXPORT int pd_nvf4_hc_chain(void* h, const void* out, const void* more, const void* open,
                               uint32_t open_stride, const void* inj, const void* plane,
                               float scale_down, float scale_up, void* ws, uint32_t turn,
                               void* inj_out, void* bi, float eps, uint32_t rows, uint32_t hc,
                               uint32_t hidden, uint32_t lr, uint32_t bits, void* stream) {
#ifdef PD_BS_HOST
    if (!pd_nvf4_hc_chain_takes(hc, hidden, lr, rows, bits)) return -1;
    if (rows == 0u) return 0;
    const PdHcdArgs a = {(float*)h,
                         (const float*)out,
                         (const float*)more,
                         (const float*)open,
                         open_stride,
                         (const float*)inj,
                         (const unsigned char*)plane,
                         (float*)inj_out,
                         (float*)bi,
                         (uint32_t*)ws + (turn & 1u) * PdHcd::TEAMS * PdHcd::WORDS,
                         (uint32_t*)ws + 2u * PdHcd::TEAMS * PdHcd::WORDS + (turn & 1u),
                         scale_down,
                         scale_up,
                         eps,
                         rows,
                         rows};
    const bool went = bits == 4u ? pd_nvf4_hc_chain_run<PdHcdW4>(a, (cudaStream_t)stream)
                                 : pd_nvf4_hc_chain_run<PdHcdW8>(a, (cudaStream_t)stream);
    if (!went) return -1;
    return pd_launch_status();
#else
    (void)h;
    (void)out;
    (void)more;
    (void)open;
    (void)open_stride;
    (void)inj;
    (void)plane;
    (void)scale_down;
    (void)scale_up;
    (void)ws;
    (void)turn;
    (void)inj_out;
    (void)bi;
    (void)eps;
    (void)rows;
    (void)hc;
    (void)hidden;
    (void)lr;
    (void)bits;
    (void)stream;
    return -1;
#endif
}
