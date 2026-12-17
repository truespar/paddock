// Paddock CUDA kernel pack - Single translation unit, split into ordered
// include segments under src/ (a pure line-range split; SASS verified
// identical to the monolithic file it came from). This LIST is the ORDER:
// later segments use kernels/helpers from earlier ones, and exports.cuh
// closes with the KernelTableV1 + entry points. Segments are named by op
// domain (they used to be numbered 01_..21_, and the numbers had stopped
// matching the real include order).
// Build: build.sh [arches] compiles only this file.
#include <cstdio>  // host-side route witnesses (puts) only
#include "src/abi.cuh"
#include "src/tma_desc.cuh"
#include "src/part_scratch.cuh"  // per-stream split-K partial planes (grow-by-retain; graph + two-lane safe)      // TMA tensor-map builders + tcgen05 sdesc/idesc constructors; leaf-level, consumed by gemm/f8_lin, attn/decode_tc5, moe/f8, quant/nvf4 (moved out of dense_fp4_w8)
#include "src/elementwise.cuh"
#include "src/attn/decode.cuh"
#include "src/attn/decode_spec.cuh"  // spec-verify attention: GQA walk, FA-lite, spec-FA krs (split from decode.cuh; needs its ldm/mma/cpa helpers)
#include "src/attn/decode_fp8.cuh"   // fp8-native decode lane v8q/v9q/v9q2 + vdim sync + laguna sigmoid router (split from decode.cuh)
#include "src/attn/lagd.cuh"        // hd128 v5-class decode partial (needs decode's ldm/mma/cpa helpers; f32_qkv launches it)
#include "src/attn/dash.cuh"        // Unlimited-OCR-2 SR-SWA: page-2D rope, router summaries + route/select, sparse attention, page guard
#include "src/gemm/f32_mv_staged.cuh"  // the f32 tile matvec with K staged in smem (cc 10, bit-identical); f32_mv_batch's launcher tries it first
#include "src/gemm/f32_qkv.cuh"
#include "src/moe/topk.cuh"        // the MoE router's batched top-k launchers + slot map (needs f32_qkv's pd_launch_status, decode.cuh's kernels)
#include "src/attn/lagd_rows.cuh"   // lagd for a spec verify chunk: R rows of a slot a CTA, the KV tile staged once (slot 1113; needs lagd + f32_qkv's pd_launch_status)
#include "src/l2_prefetch.cuh"  // weight ranges staged into L2 from a stream beside the critical path (slot 1095)
#include "src/gemm/f32_mv_batch.cuh"  // pd_matvec_f32_batch: the batch matvec launcher over f32_qkv.cuh's kernels
#include "src/gemm/f32_kwin.cuh"  // one f32 association at every row count (slot 1090; f32_qkv's K-split kernel + part scratch)
#include "src/gemm/f32_gemm.cuh"     // the f32 GEMM entries over f32_qkv.cuh's tiled kernel (pd_gemm_f32, slot 928)
#include "src/sandwich_norm.cuh"  // sandwich post-norm + next norm (slot 777; elementwise + abi helpers)
#include "src/bres_norm.cuh"      // the sandwich norms over a bf16 residual stream (slot 1114; after sandwich_norm.cuh)
#include "src/attn/rows.cuh"        // split-K decode attention over runs of one slot's rows (spec verify + block drafter); needs decode's cpa/ldm/mma helpers + f32_qkv's pd_launch_status
#include "src/qwen4exp.cuh"   // qwen4_exp (Qwen3.8-Flash-Next) new math: grouped (1+w) norm, hyper-connection mix/combine, PLE gate, dilated conv, GDN sigmoid gated-norm + repeat-interleave split; plain CUDA, needs f32_qkv's pd_launch_status
#include "src/attn/kv_nvf4.cuh"     // the NVFP4 KV class (Qwen4's trained K/V format): head-row layout, exact rounding, the paged writer (1048), the widening the QSA readers use; needs f32_qkv's pd_launch_status
#include "src/attn/qsa.cuh"        // QSA (Flash-Next sparse attention) part 1: indexer query norm, compressed-key pool/store + raw-key ring; plain CUDA, needs f32_qkv's pd_launch_status
#include "src/attn/qsa_pair.cuh"   // QSA prefill attention over the selection on row pairs, raw e4m3 tiles (slot 1055); needs decode's cpa/ldm/mma helpers + qsa.cuh
#include "src/gemm/bf16_dense.cuh"
#include "src/gemm/bf16_inv_tma.cuh" // its wide launches on a TMA-fed tile (needs bf16_dense, tma_desc)
#include "src/gemm/bf16_inv.cuh"     // slot 1182: a prompt walk's bf16 GEMM off narrowed activations, one association at every width
#include "src/gemm/bf16_hc.cuh"      // slot 1188: a prompt walk's hyper-connection pass over an f16 state (needs qwen4exp's PdH, bf16_inv)
#include "src/gemm/bf16_b12.cuh"     // bf16 planes in 12 bits, losslessly: the packer and the decode GEMV over them (needs bf16_dense's staging helpers)
#include "src/gemm/dense_w16.cuh"   // batch-invariant bf16/e4m3 x 16-bit dense GEMM over rows (the W16 decode class's dense half)
#include "src/gemm/exp_lt.cuh"
#include "src/gemm/lowm.cuh"  // bf16 weight planes (mixed UD files); abi.cuh helpers only
#include "src/attn/fmha16.cuh"      // Q16xKv128 tensor-core decode attention, muse hd128/G16 (needs bf16_dense's pd_bf16m_ldm/mma)
#include "src/deltanet/core.cuh"
#include "src/deltanet/seg_blk.cuh"   // the prompt walk in blocks of 16 tokens on tensor cores (slot 1183; needs core.cuh's staging helper)
#include "src/vision_tc5.cuh"  // tcgen05 picture-tower attention (sm_100a, hd 72); abi + tma_desc only, pd_vision_attn_h tries it first
#include "src/vision.cuh"
#include "src/attn/varlen.cuh"     // packed variable-length bidirectional attention (text encoders: ModernBERT / Laya); needs decode_spec's pd_fa_mma16 + f32_qkv's launch helpers
#include "src/gemm/int8_mma.cuh"
#include "src/gemm/int8_decode_mma.cuh"  // the int8 decode class's wide GEMM on tensor cores at 33+ rows, bit for bit (needs int8_mma's PD_MMA_OK; int8_decode's launcher elects it)
#include "src/gemm/int8_decode.cuh"   // int8 dp4a decode class: wide GEMM, slot 1079 rows, K <= 256 half-warp rows, slot 1081 split-K
#include"src/gemm/f16_dense.cuh"   // in-house f16xf16->f32 wmma GEMM (PADDOCK_INHOUSE_F16 cuBLAS-removal); needs int8_mma's PD_MMA_OK
#include "src/gemm/f16_landings.cuh"   // the ring's fused landings as entry points (tower FFN seams, conv3, q|k|v + rope, activations); needs f16_dense.cuh
#include "src/gemm/s8_rows.cuh"    // a prompt walk's rows and dense planes in s8, what pf_tile reads (1243-1244; abi.cuh helpers only)
#include "src/gemm/f16_tower.cuh"  // tower FFN-up landings, exact / quick GELU with a scratch fallback (needs f16_dense's tile election)
#include "src/deltanet/split.cuh"   // split walk/o-pass + shared tf32 mma helpers (needs int8_mma's PD_DNC_* defines; stage2_sample's launcher dispatches it)
#include "src/deltanet/walk_rs.cuh"  // register-state bf16-operand walk (needs split.cuh's pd_dnc_cpa16; stage2_sample's launcher dispatches it)
#include "src/deltanet/walk_tc5.cuh" // the walk on tcgen05, TMEM-resident state (stage2_sample's varlen launcher routes it)
#include "src/deltanet/stage2_sample.cuh"
#include "src/deltanet/argmax_top2.cuh"   // greedy pick + runner-up + confidence readouts (slot 343)
#include "src/deltanet/conv_step_qkvn.cuh" // decode conv step + silu + split + q/k norms + GQA widening in one launch (slot 875)
#include "src/deltanet/chunked_vl.cuh"    // varlen chunked-GDN entries (slots 323/447): stage1 + walk per tick
#include "src/deltanet/stop_mask.cuh"    // reasoning stop mask, run on the logits before the samplers
#include "src/deltanet/spec_rs.cuh"   // canonical spec rejection sampling (sampled drafts + full-q verify)
#include "src/deltanet/slots_runs.cuh"  // row-exact verify GDN walk: slot 564's decode body over a run's rows (needs stage2_sample's slots env + abi's state helpers)
#include "src/deltanet/run_blk.cuh"     // a prompt run's GDN off its projections in f16, sixteen tokens at a time on the tensor cores, the gated norm with it (1235-1236; needs core's staging copies, f16_dense's device test)
#include "src/gemm/q8_rows.cuh"        // row-exact multi-row twins of the batch-1 Q8_0 GEMVs + the K-split Q8_0 GEMV (abi.cuh helpers only)
#include "src/lanes.cuh"                 // what a launch on one stream leaves the other's, of two walks side by side (1211)
#include "src/deltanet/band.cuh"        // a decode walk's GDN from the projections to the out projection's rows in one launch, its state written once in sixteen tokens (1221-1223; needs f16_dense's product and device test)
#include "src/mamba/core.cuh"       // Mamba-2 SSD lane (nemotron_h_moe): conv step w/ bias, seq scan, grouped gated norm, f8r GEMV (needs deltanet core's PD_CONV_K_MAX)
#include"src/mamba/ssd.cuh"        // chunked SSD prefill scan: defines pd_mamba2_ssd_run, elected by core.cuh's seq launchers for long segments
#include "src/gemm/mmq.cuh"
#include "src/gemm/mmq_small.cuh"  // the mmq tile at smaller output footprints for medium row counts, bit-identical to it (needs mmq's PD_MMQ_XK/YK)
#include "src/moe/mmq.cuh"
#include "src/attn/prefill.cuh"
#include "src/attn/prefill_fa2.cuh"  // FA-2 prefill tile, f16 v4, pf7/pf7rp (split from prefill.cuh); also carries the shared CK macro
#include "src/attn/prefill_pf5.cuh"  // tcgen05 prefill pf5/pf6 family (split from prefill.cuh); all PD_TC5_OK-gated, so verify changes here on sm_100
#include "src/attn/prefill_batch_f16.cuh"  // the multi-slot WMMA prefill (split from prefill_pf5.cuh)
#include "src/attn/prefill_tree.cuh"  // a draft tree's verify attention (slot 975) + its KV compaction (976); needs prefill_fa2's pf7rp
#include "src/attn/prefill_tc5.cuh"  // hd256 fp8 varlen prefill with both GEMMs on tcgen05 (slot 872); needs prefill.cuh + f32_qkv maps + vision_tc5 tmem helpers
#include "src/moe/block_scale_quant.cuh"
#include "src/moe/decode_block_scale.cuh"
#include "src/quant/e2m1.cuh"         // pd_e2m1_rn / pd_nvf4_scale: shared by dense_fp4_w8, the tc5 SWQ epilogue and quant/nvf4
#include "src/gemm/dense_fp4_w8.cuh"
#include "src/gemm/tc5_lanes.cuh"       // per-stream tc5q / fold / row-quant scratch (graph + two-lane safe)
#include "src/gemm/dense_tc5.cuh"       // tcgen05 dense GEMM families (split from dense_fp4_w8); needs its mma/tmap helpers
#include "src/gemm/dense_f8_decode.cuh" // e4m3 decode/GEMV lane, mma_ks twins, rowwise prefill; must follow dense_tc5 (uses pd_rowq_*/pd_tc5{p,q}_* from it)
#include "src/gemm/dense_nvf4_tc5.cuh"  // tcgen05 NVFP4 x NVFP4 GEMM (W4A4 on sm_100a) + its load-time scale tiling; abi + tma_desc only
#include "src/gemm/f8_lin.cuh"      // tile-linear f8 weight lane (needs int8_mma ldm helpers + dense_fp4_w8's mma helpers; tmap builders now from tma_desc)
#include "src/gemm/f8_lin_gemv.cuh" // the b=1 GEMV over the lin boxes (f8_lin's layout)
#include "src/gemm/f8_lin_tall.cuh" // kt3t: the kt3 frame on a 256x128 tile (f8_lin forward-declares its try-launch)
#include "src/attn/decode_tc5d.cuh"  // qwen3.8 G6 decode on tcgen05 with a decoupled TMA ring; pd_attn_decode_tc5_paged routes to it
#include"src/attn/decode_tc5.cuh"  // tcgen05 decode attention (needs tma_desc's pd_tc5_sdesc + f32_qkv's pd_attn_tmap_kv_f8s - no longer tied to dense_fp4_w8)
#include "src/quant/nvf4_raster.cuh" // the f4 prefill tiles' L2-sized batch-group raster (f4t / f4t2)
#include "src/quant/nvf4_blocked.cuh" // the blocked W4A4 plane layout: its registry (slot 1111), 4D maps, the tiles' load helpers
#include "src/quant/nvf4.cuh"
#include "src/quant/nvf4_f4tp.cuh"  // the persistent SWQ f4t (opt-in), split from quant/nvf4.cuh
#include "src/quant/nvf4_f4t2.cuh"   // f4t2 (the SWQ tile at two CTAs per SM) + the SWQ launcher (533); needs quant/nvf4.cuh
#include "src/quant/nvf4_f4w.cuh"    // f4w: the warp-specialized 128 x 256 prefill tile (f4t's f32 landing, slot 1105's codes); needs quant/nvf4_f4t2.cuh
#include "src/quant/nvf4_f4tn.cuh" // the f4t tile at decode / verify widths (slots 597, 972), split from quant/nvf4.cuh
#include "src/quant/nvf4_il.cuh"   // swiglu_fused_nvf4_il(_sw), split from quant/nvf4.cuh
#include "src/quant/nvf4_gs.cuh"   // quantize_nvf4_gs (slot 971), split from quant/nvf4.cuh
#include "src/quant/nvf4_pf16.cuh" // the W4A16 prefill route: plane decode (1100) + scaled bf16 prefill tile (1101)
#include "src/quant/nvf4_embed.cuh"  // an NVFP4 table's rows gathered and decoded exactly (slot 1096)
#include "src/moe/nvf4_expert.cuh"   // NVFP4 MoE expert consumers + persistent raw-ring + TM/TF plane twins (split from quant/nvf4.cuh); needs its quantizers/mma helpers
#include "src/moe/nvf4_tcw.cuh"   // the fragment-plane W4A16 tile with the weights as the mma's B operand (slot 1107 elects it); needs nvf4_expert + f16_wide's wait/swizzle helpers
#include "src/moe/nvf4_sorted.cuh"   // NVFP4 MoE over the sorted layout + sm_100 sorted-tile arm + decode expert GEMVs; follows nvf4_expert
#include"src/moe/nvf4_st.cuh"      // tiled-layout MoE consumers (skinny-tile pair; needs nvf4's mma/dot4w helpers)
#include "src/moe/nvf4_w16.cuh"    // W4A16 expert pair on tensor cores over the tiled plane, batch-invariant (needs nvf4_st's layout, decode.cuh's PD_MOE_PAD)
#include "src/moe/nvf4_w16r.cuh"   // the same pair over row-major planes, SwiGLU gate|up (needs nvf4_w16's tile + mma helpers)
#include "src/gemm/nvf4_pf.cuh"    // W4A16 prefill tile: NVFP4 row planes x bf16 rows, dense + MoE (needs decode.cuh's PD_MOE_PAD; helpers its own)
#include "src/gemm/f16_hc_chain.cuh"  // a prompt walk's hyper-connection chain in one launch, its rows a pipeline through the L2 (1230-1231; needs qwen4exp, f16_dense, e2m1)
#include "src/gemm/b8.cuh"            // B8: a dense plane in eight bits a weight, exact in bf16 and f16; read by nvf4_hc_chain and nvf4_stream below
#include "src/gemm/nvf4_hc_chain.cuh"  // a decode walk's hyper-connection mix in one launch, a warp of each block bringing the NVFP4 or B8 planes' words for the others (1212-1214; needs qwen4exp's sigmoid, f16_dense's product)
#include "src/moe/nvf4_flow.cuh"      // a prompt walk's routed experts and their layer's tail in two launches whose blocks stay (1237-1238; needs nvf4_sorted's layout, int8_mma's barriers, f16_dense's hinted copies, lanes)
#include "src/gemm/nvf4_stream.cuh"  // the dense NVFP4 and B8 planes of a decode walk at the rate the memory brings them, 1 to 64 rows a launch (1215-1217; needs nvf4_hc_chain's PdStream)
#include "src/gemm/head_pick.cuh"    // the best tokens of a decode walk's rows: the output head's copy in two bits finds them, the head itself is read for those alone (1227-1228; needs nvf4_stream's rows and products, nvf4_hc_chain's PdStream, stage2_sample's order of logits)
#include "src/moe/band.cuh"           // a decode walk's routed experts, NVFP4 or FP8, in one launch, an expert read once for up to eight picks (1218-1220; needs nvf4_stream's codes and copies, nvf4_hc_chain's PdStream, f16_dense's device election)
#include "src/moe/q8.cuh"
#include "src/moe/q8_pf.cuh"   // the sorted Q8_0 pair's prefill bodies (async-staged gate|up, resident-activation down) and its exported launchers that route wide walks to them; needs moe/q8
#include "src/moe/q8_xm.cuh"   // expert-major twins of the token-batched Q8_0 routed pair (1050-1051): per-pair math verbatim, each expert read once a block (the row-exact verify); needs moe/q8 + decode's PD_MOE_PAD
#include "src/moe/q8_pm.cuh"   // the sorted Q8_0 pair at prefill widths on the dense mmq_pipe tile (1053-1054): 128-row expert blocks gathered from the mmq-layout activations, the pipe's 32x64 warp tiles; needs gemm/mmq + moe/q8 + decode's PD_MOE_PAD
#include "src/moe/f8g.cuh"   // routed experts of a 128x128 block-scaled FP8 checkpoint, W8A8 with per-token 128-wide groups (1056-1058): one e4m3 mma.sync tile at every width (decode / verify / prefill bit-identical per token); needs gemm/mmq (pd_cpa16p) + decode's PD_MOE_PAD
#include "src/attn/qsa_group.cuh"  // a prompt walk's sparse attention by groups of eight positions, the rows' norm, rotary positions and gate in it (1239-1240; needs attn/qsa_pair, nvf4_hc_chain's PdStream, nvf4_sorted's pd_nv4m_ms_sms, f8g's e4m3 pack)
#include "src/attn/qsa_append.cuh" // what a decode walk's rows leave in an attention layer's caches and what their indexer asks with, in one launch off the projections (1224; needs attn/qsa's rounding)
#include "src/attn/qsa_row.cuh"    // a decode walk's sparse attention, a row and a kv head a task, from the q | gate rows to the out projection's (1225-1226; needs decode_spec's tensor-core helpers, f16_dense's copies and lanes)
#include "src/gemm/pf_tile.cuh"    // a prompt walk's dense planes in s8 on both sides, by tiles of 256 rows x 128 tokens (1241-1242; needs tma_desc's maps, int8_mma's barriers, f16_dense's hints to the L2, s8_rows, lanes)
#include "src/norm/add_rmsnorm.cuh"     // fused residual add + RMSNorm rows (pd_add_rmsnorm_batch; moved from moe/q8.cuh)
#include "src/norm/add_norm16.cuh"      // prefill residual tails + next norm with bf16 rows (slot 924; elementwise + abi helpers)
#include "src/moe/q8_relu2.cuh"
#include "src/moe/f8.cuh"           // tcgen05 e4m3 grouped MoE (needs attn/decode + moe/block_scale_quant; its tc5 descriptors now come from tma_desc)
#include "src/moe/f8row.cuh"        // flat per-row-scale e4m3 expert GEMM, sm_89+ mma.sync (needs moe/mmq stage_y + int8_mma's PD_MMA_OK)
#include "src/quant/iq_grids.cuh"   // ggml i-quant codebooks (generated from ggml-common.h)
#include "src/quant/iquant.cuh"     // IQ1/IQ2/IQ3/IQ4_NL on the k-quant streams: repack, dequant, window unpack (needs abi.cuh only)
#include "src/quant/kquant.cuh"     // must precede exports.cuh (which closes the table)
#include "src/quant/kquant_w4a8.cuh"  // stage-2 W4A8 (needs kquant layouts + gemm/mmq constants)
#include "src/quant/kquant_w4a8_ring.cuh"  // Q4_K prefill tile with its activations on the cp.async ring (slot 750; needs kquant_w4a8's pipe2 + cp.async helpers)
#include "src/quant/kquant_w4a8_pipe4.cuh"  // k-quant prefill tile with no unpacked weight tile (slot 851; needs kquant_w4a8's pipe2 + the ldmatrix helpers)
#include "src/quant/kquant_w4a8_sb.cuh"  // k-quant small-batch (b <= 8) decode GEMM on per-warp K slices (slot 852; needs kquant_w4a8's ks launcher + combine)
#include "src/quant/iquant_dense.cuh" // i-quant DENSE lanes: the k-quant exports dispatch IQ types here (needs kquant_w4a8's window unpack)
#include "src/quant/hadamard.cuh"    // blockwise Walsh-Hadamard rotation for rotated-basis checkpoints (Bonsai) + the ternary capability marker (abi.cuh helpers only)
#include "src/quant/ternary.cuh"     // PTQ1_0 batch-1 decode lane (table-decoded, per-128 int8 activations) + its quantizer (needs iquant's loads and iquant_dense's grid)
#include "src/asr/whisper.cuh"      // whisper decode lane (flash-decoding attn + fused decode epilogues)
#include "src/asr/granite_speech.cuh"  // granite-speech conformer tower (macaron FFN, GLU, centered dwconv, Shaw-RPE attention)
#include "src/dense_pred.cuh"     // dense prediction: DINOv3 LayerScale ViT epilogues + conv decoder ops (needs whisper.cuh's staged LayerNorm)
#include "src/encoder.cuh"        // text-encoder seams: ModernBERT embed+norm, the Laya decision head entry / row gather / scorer dot / act head (needs whisper.cuh's staged LayerNorm + f16_dense's exact GELU)
#include "src/dit.cuh"            // diffusion-transformer glue (qwen-image): 3-axis rope, Philox noise, gated residual, row softmax; plain CUDA, abi.cuh helpers only
#include "src/conv/vae.cuh"       // image VAE conv glue: per-pixel channel RMSNorm, stripe/upsample im2row, DupUp shortcut; plain CUDA
#include "src/diffusion/canvas.cuh" // block-diffusion canvas (DiffusionGemma): E^T bf16 plane, row sampler, EB accept/re-noise, label gather; needs dit.cuh's Philox
#include "src/moe/kquant.cuh"       // k-quant MoE expert seats (needs the two kquant segments)
#include "src/moe/offload.cuh"      // MoE expert offload: device-managed LRU slot cache over host-mapped expert planes (needs kquant.cuh layouts; plain CUDA)
#include "src/dflash.cuh"        // DFlash2 drafter grouped dynamic conv (abi.cuh helpers only)
#include "src/tier/xfer.cuh"     // KV tier extent gather/scatter (kv-offload 1a.2; abi.cuh helpers only)
#include "src/kumo.cuh"         // Kumo-Tabular F32 graph: GEMM, norms, head transforms, attention, cell embedding (needs f32_qkv's pd_launch_status)
#include "src/diarization.cuh"  // Nemotron 3 Diarization: log-mel frontend, LayerNorm, rope, conv rows, activations (needs f32_qkv's pd_launch_status)
#include "src/ripple.cuh"  // Ripple-65B: the clamped SwiGLU, the value-residual blend (abi.cuh helpers only)
#include "src/inkling2.cuh"  // Inkling 2 Mini glue: block attention residuals, loop controllers, head prep, short convs, softcapped SwiGLU (slots 977-982; abi.cuh helpers only)
#include "src/moe/inkling2_experts.cuh"  // Inkling 2 Mini experts at decode widths: four-over-six NVFP4 / MXFP8 activation quantize, W4A4 + W8A8 gate|up and down GEMVs (983-985), expert-grouped prompt arms (987-988; needs decode.cuh's PD_MOE_PAD)
#include "src/moe/inkling2_experts_tc.cuh"  // Inkling 2 Mini NVFP4 experts at prompt widths on the block-scale tensor cores (991-992; needs nvf4_sorted's tile geometry, quant/nvf4's MMA)
#include "src/attn/inkling2_attn.cuh"  // Inkling 2 Mini relative-bias attention with per-token sinks over a contiguous history (986), the serving lane's paged / ring K-V store + split attention with its fold (989-990), prompt rows on the tensor cores (993; needs inkling2_experts' e4m3 decode)
#include "src/inkling2_draft.cuh"  // Inkling 2 Mini's DSpark draft: tap mix + norm, q / k norm + RoPE, block attention over the draft stores, the recurrent head's gate and pick, strided row copies (994-999), the short convs' rollback across spec rounds (1000-1001; needs inkling2.cuh and attn/inkling2_attn.cuh)
#include "src/inkling2_vision.cuh"  // Inkling 2 Mini's picture tower: the processor's patches, the embedding (position field + class row + ln_pre), the q / k / v split with the axial rope (slots 1011-1013; needs inkling2.cuh's block sum, the rest of a block rides the half tower interface)
#include "src/attn/kolibri11.cuh"  // Kolibri 1.1 sparse attention: the NVFP4 rounding of its sparse layers' K / V, routing queries and block keys (1015), routing queries, block summaries, the indexer's scores, the top-k select, the gather attention (1016-1020), the prompt passes' row-tiled scores and 4-row key unions (1021-1023)
#include "src/face/pixels.cuh"  // faces lane geometry: OpenCV-exact letterbox resize (top-left or placed: 1037) and 5-point warp, the Umeyama similarity (slots 1024-1026, 1037; needs f32_qkv's pd_launch_status)
#include "src/face/conv.cuh"    // faces lane convs: NHWC f16 implicit-GEMM conv with fused BN / act / residual / next-BN epilogues, grouped on the grid z (1038), depthwise, u8 stems (slots 1027-1029, 1038)
#include "src/face/heads.cuh"   // faces lane heads: RetinaFace anchor decode, score sort + greedy NMS, unit vectors (slots 1030-1032)
#include "src/face/quality.cuh" // faces lane quality statistics: OpenCV gray + 3x3 Laplacian sums over each box crop, exact int64 (slot 1033)
#include "src/face/se.cuh"      // faces lane squeeze-and-excitation gates: sigmoid + residual (MiniFASNet-V1SE), plain scale (MobileNetV3) (slots 1035, 1039)
#include "src/face/pool.cuh"    // faces lane k x k max pooling (torchvision ResNet's stem pool: FairFace) (slot 1036)
#include "src/face/pipnet.cuh"  // faces lane PIPNet landmark decode: score-map argmax, offsets, meanface-neighbour merge (slot 1040)
#include "src/face/seg.cuh"     // faces lane segmentation: torch-exact feature-map resampling with a folded channel affine, logits -> class mask (slots 1041, 1042)
#include "src/face/layout.cuh"  // MRZ read (PP-OCRv6): pooling / nearest-into-slice / depth-to-space, CTC subset log-probs (slots 1045, 1046)
#include "src/video/nv12.cuh"   // decoded video: NVDEC NV12 surfaces to RGB / BGR u8, bilinear chroma (slot 1034) or replicated (the reference frames, slot 1098), the stream's matrix + range, f32-emulation exact
#include "src/diar_bf16.cuh"  // the diarization encoder's projections in the BF16 class (Transcribe's speaker branch): the bf16 twin of the f16 blocked tile with slot 722's epilogues (needs f16_dense's ring helpers, kumo's GELU)
#include "src/clef.cuh"         // Clef's joint schema head: LayerNorm, span/lexical means, varlen F32 attention, option routing, scorer (needs f32_qkv's pd_launch_status)
#include "src/asr/nemotron_asr.cuh"  // Nemotron 3.5 ASR: cache-aware FastConformer subsampler, rel-position chunked attention, causal dwconv, RNN-T greedy walk (needs diarization.cuh's stored-weight GEMM + f32_qkv's pd_launch_status)
#include "src/asr/transcribe.cuh"  // Nemotron 3.5 Transcribe's speech encoder glue: per-feature mel normalization into stacked f16 rows, per-head q/k LayerNorm + half-dim rope, the speaker fusion (needs f32_qkv's pd_launch_status)
#include "src/asr/transcribe_w8a8.cuh"  // Transcribe's speech encoder in the checkpoint's W8A8 class: the e4m3 twin of the f16 blocked tile with its three landings, LayerNorm / f16 -> e4m3 at a static scale (needs f16_dense's ring helpers)
#include "src/asr/cohere_asr.cuh"  // Cohere Transcribe 2: mel normalization, the subsampler's convs, RMSNorm into f16, q/k norm + rope (+ KV append), the conv module's depthwise, the gated landings, cross-K norm, decode attention, greedy pick, the alignment heads' glue, the encoder's FP8 class (needs f16_dense's h-route, f32_qkv's pd_launch_status, transcribe_w8a8's e4m3 mma)
#include "src/clef_vision.cuh"  // Clef's image lane: the processor's uint8 resize + patchify, the vision tower's position embedding, rope, attention (needs clef.cuh's pd_clef_cpa16)
#include "src/doclayout.cuh"    // PP-DocLayoutV3 (PaddleOCR-VL's layout stage): im2row, depthwise conv, stem pool, concat, 2x upsample, adds over NHWC halves (needs f32_qkv's pd_launch_status)
#include "src/sam3/vit.cuh"     // SAM 3's ViT glue: window-major patch stem, q|k|v split + rope with all three biases, window-major -> raster exit (needs f32_qkv's pd_launch_status)
#include "src/sam3/neck.cuh"    // SAM 3's FPN necks: 2x2/s2 convT depth-to-space + bias + GELU (needs f32_qkv's pd_launch_status)
#include "src/sam3/text.cuh"    // SAM 3's text tower: causal self-attention over 32-token CLIP prompts (needs f32_qkv's pd_launch_status)
#include "src/sam3/detector.cuh"  // SAM 3's detector: residual/LN seams, box-biased decoder attention + its tables, box sine/refine, RoIAlign, scorer (needs dense_pred + f32_qkv)
#include "src/sam3/seg.cuh"       // SAM 3's segmentation head: nearest-x2 + skip seam, GroupNorm + ReLU (needs dense_pred's GN reduce/fold)
#include "src/sam3/image.cuh"     // SAM 3's picture in / masks out: torchvision's antialiased resize, mask upsample + threshold, COCO RLE (needs f32_qkv's pd_launch_status)
#include "src/sam3/tracker.cuh"   // SAM 3's tracker heads on one picture (PVS): point features, mask-prompt downscaling, the upscaling seam, small MLP heads, stability count, hole fill (needs f32_qkv's pd_launch_status)
#include "src/sam3/memory.cuh"    // SAM 3's memory encoder: the mask downsampler's small stride-2 convs, depthwise 7x7 + LN2d, the LN2d + GELU seam (needs f32_qkv's pd_launch_status)
#include "src/sam3/memattn.cuh"   // SAM 3's memory attention: the 256-wide rope landing, one-head attention with a 256 score and a 64 / 128 value (needs decode_spec's pd_fa_mma16, f32_qkv's pd_launch_status)
#include "src/sam3/bank.cuh"      // SAM 3's memory bank landing: a memory frame's rows and the object pointers' rows as the memory attention's f16 key input and value (needs f32_qkv's pd_launch_status)
#include "src/sam3/video.cuh"     // SAM 3's video path around the tracker: Pillow's frame resample, mask bitplanes + overlaps, hole/sprinkle fill, the birth and memory chains' resamplings and non-overlap, the output masks (needs tracker's union-find, f32_qkv's pd_launch_status)
#include "src/embedding_gemma2.cuh"  // EmbeddingGemma 2 text encoder: batch-invariant row norms + sandwich seam, q/k/v head transform, bidirectional varlen attention at hd 256/512, pooling (needs decode_spec's pd_fa_mma16, f32_qkv's pd_launch_status)
#include "src/embedding_gemma2_audio.cuh"  // EmbeddingGemma 2 audio tower: log-mel frontend, conv subsampling, the clipped Conformer's seams, chunked rel-pos attention, light conv (needs f32_qkv's pd_launch_status)
#include "src/gemma4v.cuh"  // Gemma 4 vision tower fused glue: device patchify, pos + norm, head norms + 2-D rope (angle table once a picture), post + next norm, GEGLU, pooled tail (bit-identical to the unfused chain; needs abi pd_df + elementwise PD_ACC_*)
#include "src/gemma4u.cuh"  // Gemma 4 12B's encoder-free media embedders: picture patches + LayerNorm, the post-projection norms, audio frames + RMS (needs abi pd_df, f32_qkv's pd_launch_status)
#include "src/nemotron_parse.cuh"  // Nemotron 3.5 Parse: rectangular u8 patch stem, the checkpoint's repetition penalty + greedy pick on device, seen-id bitmaps (needs f32_qkv's pd_launch_status)
#include "src/nemotron_embed.cuh"  // Nemotron 3.5 Embed / Rerank 8B: Pixtral patch stem, RMSNorm into f16, token|picture row gather, in-place rope + q scale, packed GQA attention, mean pool + unit vector / score head (needs decode_spec's pd_fa_mma16, f32_qkv's pd_launch_status)
#include "src/nemotron_vl.cuh"  // Nemotron 3.5 Super VL's picture lane: torch's float antialiased bicubic pass, the normalized (c, ky, kx) patch stem, RADIO's cropped bilinear position field, the projector's relu^2 (needs f32_qkv's pd_launch_status)
#include "src/phonon.cuh"  // Gradium Phonon 31M: FlowLM's fused linears / RoPE / split attention and Mimi's streamed convs, F32 math over the BF16 / F32 checkpoint (needs f32_qkv's pd_launch_status)
#include "src/mistral5.cuh"        // Mistral 5 Nano glue: 3-stream wide residual, embed, clamped relu^2, sigmoid router, MXFP8 fold, LayerNorm, GDP conv / prep / gated norm (slots 1123-1133; needs f32_qkv's pd_launch_status)
#include "src/deltanet/gdp.cuh"     // Mistral 5's Gated DeltaProduct recurrence over carried f32 states (slot 1134; needs f32_qkv's pd_launch_status)
#include "src/attn/m5_dsa.cuh"      // Mistral 5's DSA: fp8 MQA KV rows, lightning indexer keys / queries / scores / top-k, sparse MQA attention on bf16 mma (slots 1135-1140; needs mistral5.cuh's pd_m5_bf)
#include "src/moe/m5_experts.cuh"   // Mistral 5's routed experts: MXFP4 x MXFP8 over the 768 latent, grouped by expert (slots 1141-1145; needs mistral5.cuh's pd_m5_bf)
#include "src/moe/m5_experts_tc.cuh"  // Mistral 5's routed experts on the block-scale tensor cores: split-order repack, MXFP8 codes, expert tiles, the grouped GEMM with the relu^2 + MXFP8 epilogue (slots 1146-1149; needs block_scale_quant's pd_bs_mma)
#include "src/comm/tp_link.cuh"    // a tensor-parallel group's all-reduce and all-gather over peer memory (slots 1178-1179; needs abi only)
#include "src/attn/mla.cuh"         // multi-head latent attention over paged FP8 rows, its per-head projections, the pooled index (slots 1190-1194; needs attn/decode's cp.async helpers, m5_dsa's bf16 mma, f32_qkv's pd_launch_status)
#include "src/hyv4.cuh"             // Hy4.1-flash glue: the four-stream state's turn between sublayers, the Engram's rows and update (slots 1195-1197; needs attn/mla)
#include "src/hyv4_draft.cuh"       // Hy4.1-flash's block drafter: its state, the target rows it starts from, its chain of picks (slots 1203-1208; needs hyv4)
#include "src/exports.cuh"
