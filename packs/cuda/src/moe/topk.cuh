// moe/topk.cuh - the MoE router's batched top-k launchers (slots 539 and the
// plain and strided entries) and the slot map. Textually-included segment of the
// single pack translation unit, right after gemm/f32_qkv.cuh (pd_launch_status);
// the kernels are attn/decode.cuh's (pd_moe_topk_batch_*_kernel_t,
// pd_moe_slot_map_kernel), the GB10 dependent launch abi.cuh's pd_pdl_go_gb10.
// Not standalone-compilable: include order is defined by ../../pack.cu.

static int pd_moe_topk_batch_rs(const void* logits, const void* bias, uint32_t n_expert,
                                uint32_t rs, uint32_t k, void* out_idx, void* out_w,
                                uint32_t batch, void* stream) {
    if (batch == 0) return 0;
    if (k > 16u || n_expert > PD_MOE_TOPK_MAX_EXPERTS) return cudaErrorInvalidValue;
    // > 256 experts needs the wide walk (qwen4_exp routes over 512); the
    // narrow one would silently ignore everything past expert 255.
    // Stage the logits through shared memory with a full block when the row is
    // wide enough that a lone warp's strided global read dominates. Selection
    // is the same routine on the same values in the same order => bit-identical
    // picks and weights; this is a pure schedule change, like the BT tile note
    // above. PADDOCK_MOE_TOPK_WARP=1 returns to the warp-only launch.
    static const bool warp_only = pd_env("PADDOCK_MOE_TOPK_WARP") != nullptr;
    // BLOCK-PARALLEL selection, OPT-IN (PADDOCK_MOE_TOPK_BLK=1). It shortens
    // the dependent chain (k*(VJ+10) steps instead of k*(VJ+7) in a lone warp
    // with 15 idle ones) and its picks are identical -- and it MEASURED A LOSS
    // of 1.2% on the qwen4_exp c1 serve cell (161.37 with the warp selection
    // vs 159.36/159.54 with this one, alternating boots 2026-08-31). The
    // 20 __syncthreads a launch cost more than the chain they save. Kept
    // because it is the right shape for wider routers/batches, not defaulted.
    static const bool blk_on = [] {
        const char* e = pd_env("PADDOCK_MOE_TOPK_BLK");
        return e && e[0] == '1';
    }();
    if (!warp_only && blk_on && n_expert == 512u && k <= 16u) {
        pd_moe_topk_batch_blk_kernel_t<16u, 1u><<<batch, 512, 0, (cudaStream_t)stream>>>(
            (const float*)logits, (const float*)bias, n_expert, rs, k,
            (uint32_t*)out_idx, (float*)out_w);
        return pd_launch_status();
    }
    // On GB10 a programmatic dependent of its stream predecessor (its arm
    // waits for it; it reads the logits after the wait): a plain launch held
    // the die idle ~2 us before every MoE layer's selection there. Other dies
    // launch it plainly, as before.
    if (!warp_only && n_expert >= 128u) {
        const uint32_t nth = n_expert >= 512u ? 512u : 256u;
        const uint32_t shm = n_expert * (uint32_t)sizeof(float);
        if (n_expert > 256u)
            pd_pdl_go_gb10(pd_moe_topk_batch_shm_kernel_t<16u>, dim3(batch), dim3(nth), shm,
                           (cudaStream_t)stream, (const float*)logits, (const float*)bias,
                           n_expert, rs, k, (uint32_t*)out_idx, (float*)out_w);
        else
            pd_pdl_go_gb10(pd_moe_topk_batch_shm_kernel_t<8u>, dim3(batch), dim3(nth), shm,
                           (cudaStream_t)stream, (const float*)logits, (const float*)bias,
                           n_expert, rs, k, (uint32_t*)out_idx, (float*)out_w);
        return pd_launch_status();
    }
    if (n_expert > 256u) {
        pd_moe_topk_batch_kernel_t<16u><<<batch, 32, 0, (cudaStream_t)stream>>>(
            (const float*)logits, (const float*)bias, n_expert, rs, k, (uint32_t*)out_idx, (float*)out_w);
    } else {
        pd_moe_topk_batch_kernel_t<8u><<<batch, 32, 0, (cudaStream_t)stream>>>(
            (const float*)logits, (const float*)bias, n_expert, rs, k, (uint32_t*)out_idx, (float*)out_w);
    }
    return pd_launch_status();
}

PD_EXPORT
int pd_moe_topk_batch(const void* logits, const void* bias, uint32_t n_expert, uint32_t k,
                      void* out_idx, void* out_w, uint32_t batch, void* stream) {
    return pd_moe_topk_batch_rs(logits, bias, n_expert, n_expert, k, out_idx, out_w, batch, stream);
}

// slot 539: strided-logits twin - [n, rs] plane, selection bit-identical.
PD_EXPORT
int pd_moe_topk_batch_s(const void* logits, const void* bias, uint32_t n_expert, uint32_t rs,
                        uint32_t k, void* out_idx, void* out_w, uint32_t batch, void* stream) {
    if (rs < n_expert) return cudaErrorInvalidValue;
    return pd_moe_topk_batch_rs(logits, bias, n_expert, rs, k, out_idx, out_w, batch, stream);
}

PD_EXPORT
int pd_moe_slot_map(const void* idx, void* slot_of, uint32_t n_active, uint32_t n_expert,
                    uint32_t batch, void* stream) {
    if (batch == 0) return 0;
    pd_moe_slot_map_kernel<<<batch, 1, 0, (cudaStream_t)stream>>>(
        (const unsigned int*)idx, (unsigned char*)slot_of, n_active, n_expert, batch);
    return pd_launch_status();
}
