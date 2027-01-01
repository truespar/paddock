// gemm/f8_lin_state.cuh - what the tile-linear kt lane's launchers keep between
// calls. Textually included by gemm/f8_lin.cuh, after its flag words.

// ktz partial-plane scratch, shared by the strip and rowwise kt launchers
// (grow-only, graph-capture rules - see the allocation site)
static PdDevState<void*> pd_lin_ktz_part_dev{nullptr};
#define pd_lin_ktz_part (pd_lin_ktz_part_dev.v[pd_dev()])
static PdDevState<size_t> pd_lin_ktz_cap_dev{0};
#define pd_lin_ktz_cap (pd_lin_ktz_cap_dev.v[pd_dev()])

// Per-STREAM KT-lane resources. The KF epilogue's flag chain (one word per
// tile index, `pd_lin_ktzf_flag`) and the KS partial plane
// (`pd_lin_ktz_part`) were one copy for the process. The engine's overlap
// scheduler runs this lane on two streams at once - the decode graph's
// W8-layer FFN at batch > 32 (f8d_gemm_mma_ks -> f8_gemm_lin_kt) on the
// decode lane, the prefill span's W8 FFN and DeltaNet projections on the
// main lane - so tile t of one launch read tile t's flag of the other and
// proceeded before its own z0 had stored, and both launches' partials
// interleaved in one plane: wrong GEMM outputs on both lanes (text probe
// under the pump, sm_120: 30-60% of replies wrong once 33+ rows were live;
// exact with the lanes serialized; exact with the decode moved off this
// lane). A stream now owns its flags and plane. The pool is built at load
// (pd_f8_repack_tiles), not on first use: the decode lane reaches this lane
// only inside a graph capture, where nothing may be allocated. Streams
// beyond the pool fall back to the process-wide copies (correct for a
// single stream, as before).
struct PdLinLane { cudaStream_t st; unsigned* flags; void* part; size_t cap; };
#define PD_LIN_LANES 4
static PdLinLane pd_lin_lanes_dev[PD_MAX_DEV][PD_LIN_LANES];
#define pd_lin_lanes (pd_lin_lanes_dev[pd_dev()])
static PdDevState<int> pd_lin_lanes_used_dev{0};
#define pd_lin_lanes_used (pd_lin_lanes_used_dev.v[pd_dev()])
static PdDevState<int> pd_lin_pool_ready_dev{0};
#define pd_lin_pool_ready (pd_lin_pool_ready_dev.v[pd_dev()])
