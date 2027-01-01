//! NVFP4 MoE expert planes: their upload (plain and tiled) and the expert
//! consumers - the up / down pair in its decode, multi-token, block-scale,
//! multi-slot and strided-tile arms.

use super::error::*;
use super::*;
use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};

impl GpuExecutor {
    pub fn has_nvf4_moe(&self) -> bool {
        self.kernels.nvf4_moe_up_relu2.is_some() && self.kernels.nvf4_moe_down_acc.is_some()
    }

    /// Upload a per-layer MoE expert residency: the caller has concatenated
    /// all experts' packed/scale bytes in expert order (row of expert `e` at
    /// `e * ff + r`); `scale2` is the per-expert f32 array. Byte-exact, no
    /// repacking - same layout contract as [`Self::nvf4_upload`], validated
    /// against the full concatenated geometry.
    pub fn nvf4_moe_upload(
        &self,
        packed: &[u8],
        scales: &[u8],
        scale2: &[f32],
        n_expert: usize,
        ff: usize,
        in_dim: usize,
    ) -> Result<Nvf4MoePlane, GpuError> {
        let rows = n_expert * ff;
        if !in_dim.is_multiple_of(32)
            || scale2.len() != n_expert
            || packed.len() != rows * (in_dim / 2)
            || scales.len() != rows * (in_dim / 16)
        {
            return Err(GpuError::Unsupported(format!(
                "nvf4 moe geometry mismatch: packed {} scales {} scale2 {} for {}x[{ff}, {in_dim}]",
                packed.len(),
                scales.len(),
                scale2.len(),
                n_expert
            )));
        }
        // stream-ordered upload - see nvf4_upload's note on the 2026-09-08
        // race (alloc_zeros + a raw cuMemcpyHtoD zeroed planes at random)
        let data = self.stream.clone_htod(packed).map_err(drv)?;
        let scale = self.stream.clone_htod(scales).map_err(drv)?;
        let scale2 = self.stream.clone_htod(scale2).map_err(drv)?;
        Ok(Nvf4MoePlane {
            data,
            scale,
            row_scale: None,
            scale2,
            n_expert,
            ff,
            in_dim,
            layout: Nvf4MoeLayout::Row,
        })
    }

    /// Upload a per-layer MoE expert residency repacked to the piece-major
    /// 64x64 TILED layout the `_st`/`_stw`/`_mtt` kernel family reads:
    /// data `[e][rt][ks][piece 2][row 64][16 B]`, scales
    /// `[e][rt][ks][row 64][4 B]`. Same bytes per logical element as
    /// [`Self::nvf4_moe_upload`] - both nemotron planes tile exactly
    /// (`ff % 64 == 0 && in_dim % 64 == 0` is the contract, checked here),
    /// so VRAM and DRAM traffic are unchanged; what changes is that every
    /// K-chunk fetch of a 64-row tile is one contiguous span (512 B-class
    /// warp loads - the marlin transaction class; the row-major pair reads
    /// 128 B rows at ~1.4 KB stride). Callers gate on
    /// [`Self::has_nvf4_moe_st`]: a tiled plane must never exist without
    /// every consumer class able to read it (the lm_head has_nvf4_tm law).
    pub fn nvf4_moe_upload_tiled(
        &self,
        packed: &[u8],
        scales: &[u8],
        scale2: &[f32],
        n_expert: usize,
        ff: usize,
        in_dim: usize,
    ) -> Result<Nvf4MoePlane, GpuError> {
        let rows = n_expert * ff;
        if !ff.is_multiple_of(64)
            || !in_dim.is_multiple_of(64)
            || scale2.len() != n_expert
            || packed.len() != rows * (in_dim / 2)
            || scales.len() != rows * (in_dim / 16)
        {
            return Err(GpuError::Unsupported(format!(
                "nvf4 moe tiled geometry mismatch: packed {} scales {} scale2 {} for {}x[{ff}, {in_dim}]",
                packed.len(),
                scales.len(),
                scale2.len(),
                n_expert
            )));
        }
        let nrt = ff / 64;
        let nks = in_dim / 64;
        let mut ptm = vec![0u8; packed.len()];
        let mut stm = vec![0u8; scales.len()];
        for e in 0..n_expert {
            for rt in 0..nrt {
                for r in 0..64usize {
                    let srcr = e * ff + rt * 64 + r;
                    let drow = &packed[srcr * (in_dim / 2)..][..in_dim / 2];
                    let srow = &scales[srcr * (in_dim / 16)..][..in_dim / 16];
                    for ks in 0..nks {
                        let blk = (e * nrt + rt) * nks + ks;
                        // two 16 B pieces per (row, ks), piece-major in the block
                        ptm[blk * 2048 + r * 16..][..16].copy_from_slice(&drow[ks * 32..][..16]);
                        ptm[blk * 2048 + 1024 + r * 16..][..16]
                            .copy_from_slice(&drow[ks * 32 + 16..][..16]);
                        stm[blk * 256 + r * 4..][..4].copy_from_slice(&srow[ks * 4..][..4]);
                    }
                }
            }
        }
        // stream-ordered upload - see nvf4_upload's note on the 2026-09-08
        // race (alloc_zeros + a raw cuMemcpyHtoD zeroed planes at random)
        let data = self.stream.clone_htod(&ptm).map_err(drv)?;
        let scale = self.stream.clone_htod(&stm).map_err(drv)?;
        let scale2 = self.stream.clone_htod(scale2).map_err(drv)?;
        Ok(Nvf4MoePlane {
            data,
            scale,
            row_scale: None,
            scale2,
            n_expert,
            ff,
            in_dim,
            layout: Nvf4MoeLayout::Tiled64,
        })
    }

    /// Loud layout mismatch for a MoE-plane consumer (the wrappers below all
    /// check; a kernel reading the wrong byte order would be silent garbage).
    pub(super) fn moe_layout_ok(
        w: &Nvf4MoePlane,
        want: Nvf4MoeLayout,
        op: &'static str,
    ) -> Result<(), GpuError> {
        if w.layout != want {
            return Err(GpuError::Unsupported(format!(
                "{op}: MoE plane layout {:?} but this kernel class reads {:?}",
                w.layout, want
            )));
        }
        Ok(())
    }

    /// Token-batched expert up GEMV + fused squared-relu: `idx` [batch*k]
    /// expert picks, `x` [batch, in_dim], `y` [batch*k, ff]. The shared
    /// expert rides k=1 with a constant-zero idx over its 1-expert plane.
    #[allow(clippy::too_many_arguments)]
    pub fn nvf4_moe_up_relu2(
        &self,
        w: &Nvf4MoePlane,
        idx: &CudaSlice<u32>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        k: usize,
        batch: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .nvf4_moe_up_relu2
            .ok_or(GpuError::MissingOp("nvf4_moe_up_relu2"))?;
        Self::moe_layout_ok(w, Nvf4MoeLayout::Row, "nvf4_moe_up_relu2")?;
        debug_assert!(idx.len() >= batch * k);
        debug_assert!(x.len() >= batch * w.in_dim);
        debug_assert!(y.len() >= batch * k * w.ff);
        let (dp, _g1) = w.data.device_ptr(&self.stream);
        let (sp, _g2) = w.scale.device_ptr(&self.stream);
        let (s2p, _g3) = w.scale2.device_ptr(&self.stream);
        let (ip, _g4) = idx.device_ptr(&self.stream);
        let (xp, _g5) = x.device_ptr(&self.stream);
        let (yp, _g6) = y.device_ptr_mut(&self.stream);
        // one grid row per (token, pick): split the batch so batch * k stays
        // inside the grid's 65535 y-extent (Super's 22 picks over a whole
        // picture prompt's rows pass it). Each row's output is its own, so
        // the split changes no bits.
        let per = (65535 / k.max(1)).max(1);
        let mut b0 = 0usize;
        while b0 < batch {
            let n = per.min(batch - b0);
            // SAFETY: ABI contract; sizes checked above, offsets inside them
            check(unsafe {
                f(
                    dp as *const _,
                    sp as *const _,
                    s2p as *const _,
                    (ip + (b0 * k * 4) as u64) as *const _,
                    (xp + (b0 * w.in_dim * 4) as u64) as *const _,
                    (yp + (b0 * k * w.ff * 4) as u64) as *mut _,
                    w.in_dim as u32,
                    w.ff as u32,
                    k as u32,
                    n as u32,
                    self.stream_ptr(),
                )
            })?;
            b0 += n;
        }
        Ok(())
    }

    /// Token-batched expert down GEMV + weighted combine (deterministic
    /// ascending-slot order): `xr` [batch*k, ff] the up outputs, `topk_w`
    /// [batch*k], `y` [batch, embd]. `accumulate` adds onto y (the
    /// shared-expert pass); the routed pass runs with `accumulate = false`.
    #[allow(clippy::too_many_arguments)]
    pub fn nvf4_moe_down_acc(
        &self,
        w: &Nvf4MoePlane,
        idx: &CudaSlice<u32>,
        topk_w: &CudaSlice<f32>,
        xr: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        part: Option<&mut CudaSlice<f32>>,
        k: usize,
        batch: usize,
        accumulate: bool,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .nvf4_moe_down_acc
            .ok_or(GpuError::MissingOp("nvf4_moe_down_acc"))?;
        let row_scales: &CudaSlice<u8> = match (&w.layout, &w.row_scale) {
            (Nvf4MoeLayout::Row, _) => &w.scale,
            (Nvf4MoeLayout::CutBlk, Some(rs)) => rs,
            _ => {
                Self::moe_layout_ok(w, Nvf4MoeLayout::Row, "nvf4_moe_down_acc")?;
                unreachable!()
            }
        };
        debug_assert!(idx.len() >= batch * k);
        debug_assert!(topk_w.len() >= batch * k);
        debug_assert!(xr.len() >= batch * k * w.in_dim);
        debug_assert!(y.len() >= batch * w.ff);
        let (dp, _g1) = w.data.device_ptr(&self.stream);
        let (sp, _g2) = row_scales.device_ptr(&self.stream);
        let (s2p, _g3) = w.scale2.device_ptr(&self.stream);
        let (ip, _g4) = idx.device_ptr(&self.stream);
        let (wp, _g5) = topk_w.device_ptr(&self.stream);
        let (xp, _g6) = xr.device_ptr(&self.stream);
        let (yp, _g7) = y.device_ptr_mut(&self.stream);
        let part_guard = part.map(|m| m.device_ptr_mut(&self.stream));
        let ptp = match &part_guard {
            Some((p, _)) => *p as *mut core::ffi::c_void,
            None => std::ptr::null_mut(),
        };
        // SAFETY: ABI contract; sizes checked above. For a down plane the
        // struct's `ff` is the out dim (embd) and `in_dim` is the expert ff.
        check(unsafe {
            f(
                dp as *const _,
                sp as *const _,
                s2p as *const _,
                ip as *const _,
                wp as *const _,
                xp as *const _,
                yp as *mut _,
                ptp,
                w.in_dim as u32,
                w.ff as u32,
                k as u32,
                batch as u32,
                accumulate as u32,
                self.stream_ptr(),
            )
        })
    }

    // ---- decode multi-task NVFP4 MoE expert GEMVs (decode rung) --

    /// The fused decode MoE chain: the two wave-dense multi-task GEMVs plus
    /// the deterministic slot fold. Absent, decode stays on the 4-launch
    /// GEMV pair above.
    pub fn has_nvf4_moe_mt(&self) -> bool {
        self.kernels.nvf4_moe_up_relu2_mt.is_some()
            && self.kernels.nvf4_moe_down_part.is_some()
            && self.kernels.moe_slot_combine.is_some()
    }

    /// Fused decode expert up + squared-relu: one launch covering all `k`
    /// routed slots of `up` AND the shared expert plane `sh_up`, writing
    /// `act = [k*up.ff | sh_up.ff]` - row-for-row the same values (and
    /// layout) the pair path writes into its two buffers.
    pub fn nvf4_moe_up_relu2_mt(
        &self,
        up: &Nvf4MoePlane,
        sh_up: &Nvf4MoePlane,
        idx: &CudaSlice<u32>,
        x: &CudaSlice<f32>,
        act: &mut CudaSlice<f32>,
        k: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .nvf4_moe_up_relu2_mt
            .ok_or(GpuError::MissingOp("nvf4_moe_up_relu2_mt"))?;
        Self::moe_layout_ok(up, Nvf4MoeLayout::Row, "nvf4_moe_up_relu2_mt")?;
        Self::moe_layout_ok(sh_up, Nvf4MoeLayout::Row, "nvf4_moe_up_relu2_mt")?;
        debug_assert_eq!(up.in_dim, sh_up.in_dim);
        debug_assert!(idx.len() >= k);
        debug_assert!(x.len() >= up.in_dim);
        debug_assert!(act.len() >= k * up.ff + sh_up.ff);
        let (rdp, _g1) = up.data.device_ptr(&self.stream);
        let (rsp, _g2) = up.scale.device_ptr(&self.stream);
        let (rs2, _g3) = up.scale2.device_ptr(&self.stream);
        let (sdp, _g4) = sh_up.data.device_ptr(&self.stream);
        let (ssp, _g5) = sh_up.scale.device_ptr(&self.stream);
        let (ss2, _g6) = sh_up.scale2.device_ptr(&self.stream);
        let (ip, _g7) = idx.device_ptr(&self.stream);
        let (xp, _g8) = x.device_ptr(&self.stream);
        let (ap, _g9) = act.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract; sizes checked above
        check(unsafe {
            f(
                rdp as *const _,
                rsp as *const _,
                rs2 as *const _,
                sdp as *const _,
                ssp as *const _,
                ss2 as *const _,
                ip as *const _,
                xp as *const _,
                ap as *mut _,
                up.in_dim as u32,
                up.ff as u32,
                sh_up.ff as u32,
                k as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Fused decode expert down -> pre-weighted per-slot partials at
    /// `part[slot*embd + r]` (shared expert = slot `k`, weight 1.0 like the
    /// pair path's shared pass); fold with [`Self::moe_slot_combine`] at
    /// `np = k + 1`, `rows = 1`. For down planes `ff` is the out dim (embd)
    /// and `in_dim` the expert ff, same convention as the pair.
    #[allow(clippy::too_many_arguments)]
    pub fn nvf4_moe_down_part(
        &self,
        down: &Nvf4MoePlane,
        sh_down: &Nvf4MoePlane,
        idx: &CudaSlice<u32>,
        topk_w: &CudaSlice<f32>,
        act: &CudaSlice<f32>,
        part: &mut CudaSlice<f32>,
        k: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .nvf4_moe_down_part
            .ok_or(GpuError::MissingOp("nvf4_moe_down_part"))?;
        Self::moe_layout_ok(down, Nvf4MoeLayout::Row, "nvf4_moe_down_part")?;
        Self::moe_layout_ok(sh_down, Nvf4MoeLayout::Row, "nvf4_moe_down_part")?;
        debug_assert_eq!(down.ff, sh_down.ff);
        debug_assert!(idx.len() >= k);
        debug_assert!(topk_w.len() >= k);
        debug_assert!(act.len() >= k * down.in_dim + sh_down.in_dim);
        debug_assert!(part.len() >= (k + 1) * down.ff);
        let (rdp, _g1) = down.data.device_ptr(&self.stream);
        let (rsp, _g2) = down.scale.device_ptr(&self.stream);
        let (rs2, _g3) = down.scale2.device_ptr(&self.stream);
        let (sdp, _g4) = sh_down.data.device_ptr(&self.stream);
        let (ssp, _g5) = sh_down.scale.device_ptr(&self.stream);
        let (ss2, _g6) = sh_down.scale2.device_ptr(&self.stream);
        let (ip, _g7) = idx.device_ptr(&self.stream);
        let (wp, _g8) = topk_w.device_ptr(&self.stream);
        let (ap, _g9) = act.device_ptr(&self.stream);
        let (pp, _g10) = part.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract; sizes checked above
        check(unsafe {
            f(
                rdp as *const _,
                rsp as *const _,
                rs2 as *const _,
                sdp as *const _,
                ssp as *const _,
                ss2 as *const _,
                ip as *const _,
                wp as *const _,
                ap as *const _,
                pp as *mut _,
                down.in_dim as u32,
                sh_down.in_dim as u32,
                down.ff as u32,
                k as u32,
                self.stream_ptr(),
            )
        })
    }

    // ---- sorted-tile NVFP4 MoE expert GEMMs  -------------

    /// The whole prefill MoE MMA chain: quantize + align + the two sorted
    /// GEMM tiles + the deterministic fold. Absent (non-cc12) the arm falls
    /// back to the GEMV pair above.
    pub fn has_nvf4_moe_bs(&self) -> bool {
        self.kernels.nvf4_moe_up_relu2_bs.is_some()
            && self.kernels.nvf4_moe_down_bs.is_some()
            && self.kernels.quantize_nvf4.is_some()
            && self.kernels.moe_align.is_some()
            && self.kernels.moe_slot_combine.is_some()
    }

    /// Sorted-tile expert up + relu^2 over the moe_align BM=32 layout:
    /// `xq`/`xs` are the token nvf4 activation planes (gathered by
    /// `sorted_row`), `fq`/`fs` the sorted-position nvf4 output planes
    /// ([nb*32, ff/2] + [nb*32, ff/16]) - the down kernel's direct input.
    #[allow(clippy::too_many_arguments)]
    /// Whether the pack carries the sorted NVFP4 gate+up+SwiGLU arm (slot 631).
    pub fn has_nvf4_moe_gu_swiglu_bs(&self) -> bool {
        self.kernels.nvf4_moe_gu_swiglu_bs.is_some()
    }

    /// Sorted-tile NVFP4 routed gate+up+SwiGLU (slot 631) - the W4A4 twin of
    /// the W4A16 `q4x_moe_gu_swiglu` GEMV. `fq`/`fs` land sorted-position
    /// indexed, which is [`Self::nvf4_moe_down_bs`]'s direct B input, so the
    /// pair runs without an unsort between halves.
    #[allow(clippy::too_many_arguments)]
    ///
    /// `tok_off`: the sorted rows are local to tokens `[tok_off, ..)` of the
    /// activation pair (a sub-wave of a wider walk, see
    /// [`Self::moe_align_at`]); 0 for a whole wave.
    pub fn nvf4_moe_gu_swiglu_bs(
        &self,
        gate: &Nvf4MoePlane,
        up: &Nvf4MoePlane,
        sorted_row: &CudaSlice<u32>,
        block_expert: &CudaSlice<u32>,
        xq: &CudaSlice<i8>,
        xs: &CudaSlice<u8>,
        fq: &mut CudaSlice<u8>,
        fs: &mut CudaSlice<u8>,
        nb: usize,
        tok_off: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .nvf4_moe_gu_swiglu_bs
            .ok_or(GpuError::MissingOp("nvf4_moe_gu_swiglu_bs"))?;
        self.nvf4_moe_gu_swiglu_with(
            f,
            "nvf4_moe_gu_swiglu_bs",
            32,
            gate,
            up,
            sorted_row,
            block_expert,
            xq,
            xs,
            fq,
            fs,
            nb,
            tok_off,
        )
    }

    /// [`Self::nvf4_moe_gu_swiglu_bs`] over `moe_align_bm(64)` blocks (slot
    /// 830, the ring kernel): `nb` counts 64-row blocks; in_dim a multiple of
    /// 128. Pairs with [`Self::nvf4_moe_down_ms_b16_at`].
    #[allow(clippy::too_many_arguments)]
    pub fn nvf4_moe_gu_swiglu_ms(
        &self,
        gate: &Nvf4MoePlane,
        up: &Nvf4MoePlane,
        sorted_row: &CudaSlice<u32>,
        block_expert: &CudaSlice<u32>,
        xq: &CudaSlice<i8>,
        xs: &CudaSlice<u8>,
        fq: &mut CudaSlice<u8>,
        fs: &mut CudaSlice<u8>,
        nb: usize,
        tok_off: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .nvf4_moe_gu_swiglu_ms
            .ok_or(GpuError::MissingOp("nvf4_moe_gu_swiglu_ms"))?;
        if !gate.in_dim.is_multiple_of(128) {
            return Err(GpuError::Unsupported(format!(
                "nvf4_moe_gu_swiglu_ms: in_dim {} is not a multiple of 128",
                gate.in_dim
            )));
        }
        self.nvf4_moe_gu_swiglu_with(
            f,
            "nvf4_moe_gu_swiglu_ms",
            64,
            gate,
            up,
            sorted_row,
            block_expert,
            xq,
            xs,
            fq,
            fs,
            nb,
            tok_off,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nvf4_moe_gu_swiglu_with(
        &self,
        f: paddock_kernels::abi::Nvf4MoeGuSwigluFn,
        name: &'static str,
        bm: usize,
        gate: &Nvf4MoePlane,
        up: &Nvf4MoePlane,
        sorted_row: &CudaSlice<u32>,
        block_expert: &CudaSlice<u32>,
        xq: &CudaSlice<i8>,
        xs: &CudaSlice<u8>,
        fq: &mut CudaSlice<u8>,
        fs: &mut CudaSlice<u8>,
        nb: usize,
        tok_off: usize,
    ) -> Result<(), GpuError> {
        // both planes are read by ONE kernel, so a mixed layout is not a
        // degraded case - it is garbage. Check each.
        Self::moe_layout_ok(gate, Nvf4MoeLayout::Row, name)?;
        Self::moe_layout_ok(up, Nvf4MoeLayout::Row, name)?;
        if gate.ff != up.ff || gate.in_dim != up.in_dim {
            return Err(GpuError::Unsupported(format!(
                "{name}: gate and up planes differ in shape"
            )));
        }
        debug_assert!(sorted_row.len() >= nb * bm);
        debug_assert!(block_expert.len() >= nb);
        debug_assert!(fq.len() >= nb * bm * (gate.ff / 2));
        debug_assert!(fs.len() >= nb * bm * (gate.ff / 16));
        let (gd, _a1) = gate.data.device_ptr(&self.stream);
        let (gs, _a2) = gate.scale.device_ptr(&self.stream);
        let (g2, _a3) = gate.scale2.device_ptr(&self.stream);
        let (ud, _a4) = up.data.device_ptr(&self.stream);
        let (us, _a5) = up.scale.device_ptr(&self.stream);
        let (u2, _a6) = up.scale2.device_ptr(&self.stream);
        let (rp, _a7) = sorted_row.device_ptr(&self.stream);
        let (bp, _a8) = block_expert.device_ptr(&self.stream);
        // nvfp4 activations: in_dim/2 packed bytes and in_dim/16 scales a row
        if tok_off * (gate.in_dim / 2) > xq.len() || tok_off * (gate.in_dim / 16) > xs.len() {
            return Err(GpuError::Unsupported(format!(
                "{name}: token offset past the activation pair"
            )));
        }
        let (xqp, _a9) = xq.device_ptr(&self.stream);
        let xqp = xqp + (tok_off * (gate.in_dim / 2)) as u64;
        let (xsp, _a10) = xs.device_ptr(&self.stream);
        let xsp = xsp + (tok_off * (gate.in_dim / 16)) as u64;
        let (fqp, _a11) = fq.device_ptr_mut(&self.stream);
        let (fsp, _a12) = fs.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract; shapes and sizes checked above
        check(unsafe {
            f(
                gd as *const _,
                gs as *const _,
                g2 as *const _,
                ud as *const _,
                us as *const _,
                u2 as *const _,
                rp as *const _,
                bp as *const _,
                xqp as *const _,
                xsp as *const _,
                fqp as *mut _,
                fsp as *mut _,
                gate.in_dim as u32,
                gate.ff as u32,
                nb as u32,
                self.stream_ptr(),
            )
        })
    }

    pub fn nvf4_moe_up_relu2_bs(
        &self,
        w: &Nvf4MoePlane,
        sorted_row: &CudaSlice<u32>,
        block_expert: &CudaSlice<u32>,
        xq: &CudaSlice<i8>,
        xs: &CudaSlice<u8>,
        fq: &mut CudaSlice<u8>,
        fs: &mut CudaSlice<u8>,
        nb: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .nvf4_moe_up_relu2_bs
            .ok_or(GpuError::MissingOp("nvf4_moe_up_relu2_bs"))?;
        Self::moe_layout_ok(w, Nvf4MoeLayout::Row, "nvf4_moe_up_relu2_bs")?;
        debug_assert!(sorted_row.len() >= nb * 32);
        debug_assert!(block_expert.len() >= nb);
        debug_assert!(fq.len() >= nb * 32 * (w.ff / 2));
        debug_assert!(fs.len() >= nb * 32 * (w.ff / 16));
        let (dp, _g1) = w.data.device_ptr(&self.stream);
        let (sp, _g2) = w.scale.device_ptr(&self.stream);
        let (s2p, _g3) = w.scale2.device_ptr(&self.stream);
        let (rp, _g4) = sorted_row.device_ptr(&self.stream);
        let (bp, _g5) = block_expert.device_ptr(&self.stream);
        let (xqp, _g6) = xq.device_ptr(&self.stream);
        let (xsp, _g7) = xs.device_ptr(&self.stream);
        let (fqp, _g8) = fq.device_ptr_mut(&self.stream);
        let (fsp, _g9) = fs.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract; sizes checked above
        check(unsafe {
            f(
                dp as *const _,
                sp as *const _,
                s2p as *const _,
                rp as *const _,
                bp as *const _,
                xqp as *const _,
                xsp as *const _,
                fqp as *mut _,
                fsp as *mut _,
                w.in_dim as u32,
                w.ff as u32,
                nb as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Sorted-tile expert down -> weighted per-(token, slot) f32 partials at
    /// `part[(tok*np + slt + slot_off) * embd]`; fold with
    /// [`Self::moe_slot_combine`] (fixed slot order). `topk_w` None means
    /// 1.0 (the shared-expert pass); `kw` is topk_w's row stride. For a down
    /// plane `w.ff` is the out dim (embd) and `w.in_dim` the expert ff.
    #[allow(clippy::too_many_arguments)]
    pub fn nvf4_moe_down_bs(
        &self,
        w: &Nvf4MoePlane,
        sorted_row: &CudaSlice<u32>,
        sorted_slot: &CudaSlice<u32>,
        block_expert: &CudaSlice<u32>,
        topk_w: Option<&CudaSlice<f32>>,
        fq: &CudaSlice<u8>,
        fs: &CudaSlice<u8>,
        part: &mut CudaSlice<f32>,
        kw: usize,
        np: usize,
        slot_off: usize,
        nb: usize,
    ) -> Result<(), GpuError> {
        self.nvf4_moe_down_bs_at(
            w,
            sorted_row,
            sorted_slot,
            block_expert,
            topk_w,
            fq,
            fs,
            part,
            kw,
            np,
            slot_off,
            nb,
            0,
        )
    }

    /// [`Self::nvf4_moe_down_bs`] for a sub-wave whose sorted rows are local to
    /// tokens `[tok_off, ..)` (see [`Self::moe_align_at`]): the routing
    /// weights are read from that range, the partials land local.
    #[allow(clippy::too_many_arguments)]
    pub fn nvf4_moe_down_bs_at(
        &self,
        w: &Nvf4MoePlane,
        sorted_row: &CudaSlice<u32>,
        sorted_slot: &CudaSlice<u32>,
        block_expert: &CudaSlice<u32>,
        topk_w: Option<&CudaSlice<f32>>,
        fq: &CudaSlice<u8>,
        fs: &CudaSlice<u8>,
        part: &mut CudaSlice<f32>,
        kw: usize,
        np: usize,
        slot_off: usize,
        nb: usize,
        tok_off: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .nvf4_moe_down_bs
            .ok_or(GpuError::MissingOp("nvf4_moe_down_bs"))?;
        self.nvf4_moe_down_bs_with(
            f,
            w,
            sorted_row,
            sorted_slot,
            block_expert,
            topk_w,
            fq,
            fs,
            part,
            kw,
            np,
            slot_off,
            nb,
            32,
            tok_off,
        )
    }

    /// The bf16-partials twin of [`Self::nvf4_moe_down_bs_at`] (slot 758):
    /// `part` holds `rows * np * embd` bf16 in the f32 plane's bytes (half
    /// of it), for [`Self::moe_slot_combine_bf16`] to fold onto a residual.
    #[allow(clippy::too_many_arguments)]
    pub fn nvf4_moe_down_bs_b16_at(
        &self,
        w: &Nvf4MoePlane,
        sorted_row: &CudaSlice<u32>,
        sorted_slot: &CudaSlice<u32>,
        block_expert: &CudaSlice<u32>,
        topk_w: Option<&CudaSlice<f32>>,
        fq: &CudaSlice<u8>,
        fs: &CudaSlice<u8>,
        part: &mut CudaSlice<f32>,
        kw: usize,
        np: usize,
        slot_off: usize,
        nb: usize,
        tok_off: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .nvf4_moe_down_bs_b16
            .ok_or(GpuError::MissingOp("nvf4_moe_down_bs_b16"))?;
        self.nvf4_moe_down_bs_with(
            f,
            w,
            sorted_row,
            sorted_slot,
            block_expert,
            topk_w,
            fq,
            fs,
            part,
            kw,
            np,
            slot_off,
            nb,
            32,
            tok_off,
        )
    }

    pub fn has_nvf4_moe_down_bs_b16(&self) -> bool {
        self.kernels.nvf4_moe_down_bs_b16.is_some()
    }

    /// The ring pair over `moe_align_bm(64)` blocks (slots 830 / 831) -
    /// [`Self::nvf4_moe_gu_swiglu_ms`] and [`Self::nvf4_moe_down_ms_b16_at`],
    /// bit-identical to the BM=32 pair per (token, slot).
    pub fn has_nvf4_moe_ms(&self) -> bool {
        self.kernels.nvf4_moe_gu_swiglu_ms.is_some()
            && self.kernels.nvf4_moe_down_ms_b16.is_some()
            && self.kernels.moe_align_bm.is_some()
    }

    /// [`Self::nvf4_moe_down_bs_b16_at`] over `moe_align_bm(64)` blocks (slot
    /// 831): `nb` counts 64-row blocks; down `w.in_dim` (the expert ff) a
    /// multiple of 256, at most 1024.
    #[allow(clippy::too_many_arguments)]
    pub fn nvf4_moe_down_ms_b16_at(
        &self,
        w: &Nvf4MoePlane,
        sorted_row: &CudaSlice<u32>,
        sorted_slot: &CudaSlice<u32>,
        block_expert: &CudaSlice<u32>,
        topk_w: Option<&CudaSlice<f32>>,
        fq: &CudaSlice<u8>,
        fs: &CudaSlice<u8>,
        part: &mut CudaSlice<f32>,
        kw: usize,
        np: usize,
        slot_off: usize,
        nb: usize,
        tok_off: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .nvf4_moe_down_ms_b16
            .ok_or(GpuError::MissingOp("nvf4_moe_down_ms_b16"))?;
        if !w.in_dim.is_multiple_of(256) || w.in_dim > 1024 {
            return Err(GpuError::Unsupported(format!(
                "nvf4_moe_down_ms_b16: expert ff {} is not a multiple of 256 up to 1024",
                w.in_dim
            )));
        }
        self.nvf4_moe_down_bs_with(
            f,
            w,
            sorted_row,
            sorted_slot,
            block_expert,
            topk_w,
            fq,
            fs,
            part,
            kw,
            np,
            slot_off,
            nb,
            64,
            tok_off,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nvf4_moe_down_bs_with(
        &self,
        f: paddock_kernels::abi::Nvf4MoeDownBsFn,
        w: &Nvf4MoePlane,
        sorted_row: &CudaSlice<u32>,
        sorted_slot: &CudaSlice<u32>,
        block_expert: &CudaSlice<u32>,
        topk_w: Option<&CudaSlice<f32>>,
        fq: &CudaSlice<u8>,
        fs: &CudaSlice<u8>,
        part: &mut CudaSlice<f32>,
        kw: usize,
        np: usize,
        slot_off: usize,
        nb: usize,
        bm: usize,
        tok_off: usize,
    ) -> Result<(), GpuError> {
        Self::moe_layout_ok(w, Nvf4MoeLayout::Row, "nvf4_moe_down_bs")?;
        debug_assert!(sorted_row.len() >= nb * bm);
        debug_assert!(sorted_slot.len() >= nb * bm);
        debug_assert!(block_expert.len() >= nb);
        debug_assert!(fq.len() >= nb * bm * (w.in_dim / 2));
        debug_assert!(fs.len() >= nb * bm * (w.in_dim / 16));
        debug_assert!(slot_off < np);
        let (dp, _g1) = w.data.device_ptr(&self.stream);
        let (sp, _g2) = w.scale.device_ptr(&self.stream);
        let (s2p, _g3) = w.scale2.device_ptr(&self.stream);
        let (rp, _g4) = sorted_row.device_ptr(&self.stream);
        let (slp, _g5) = sorted_slot.device_ptr(&self.stream);
        let (bp, _g6) = block_expert.device_ptr(&self.stream);
        let wp = match topk_w {
            Some(w) => {
                if tok_off * kw > w.len() {
                    return Err(GpuError::Unsupported(
                        "nvf4_moe_down_bs_at: token offset past the routing weights".into(),
                    ));
                }
                let (p, _g) = w.device_ptr(&self.stream);
                (p + (tok_off * kw * std::mem::size_of::<f32>()) as u64) as *const core::ffi::c_void
            }
            None => core::ptr::null(),
        };
        let (fqp, _g7) = fq.device_ptr(&self.stream);
        let (fsp, _g8) = fs.device_ptr(&self.stream);
        let (pp, _g9) = part.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract; sizes checked above
        check(unsafe {
            f(
                dp as *const _,
                sp as *const _,
                s2p as *const _,
                rp as *const _,
                slp as *const _,
                bp as *const _,
                wp,
                fqp as *const _,
                fsp as *const _,
                pp as *mut _,
                w.in_dim as u32,
                w.ff as u32,
                kw as u32,
                np as u32,
                slot_off as u32,
                nb as u32,
                self.stream_ptr(),
            )
        })
    }

    // ---- tiled-layout MoE consumers (slots 472-477) -----

    /// The full tiled-layout consumer set: skinny decode pair (`_st`, BM=8),
    /// wide prefill pair (`_stw`, BM=32), r=1 mt-class twins (`_mtt`), plus
    /// the BM-parameterized align. A tiled plane must never be uploaded
    /// unless this is true - every consumer class has to be able to read it
    /// (the lm_head `has_nvf4_tm` law). cc12-only in the pack.
    pub fn has_nvf4_moe_st(&self) -> bool {
        self.kernels.nvf4_moe_up_relu2_st.is_some()
            && self.kernels.nvf4_moe_down_st.is_some()
            && self.kernels.nvf4_moe_up_relu2_stw.is_some()
            && self.kernels.nvf4_moe_down_stw.is_some()
            && self.kernels.nvf4_moe_up_relu2_mtt.is_some()
            && self.kernels.nvf4_moe_down_part_tt.is_some()
            && self.kernels.moe_align_bm.is_some()
    }

    /// Skinny (BM=8) sorted-tile up over a TILED plane - the decode twin of
    /// [`Self::nvf4_moe_up_relu2_bs`]. Blocks come from `moe_align_bm(bm=8)`;
    /// `sorted_row` is `[nb*8]` and fq/fs rows are `nb*8`. Bit-exact vs the
    /// bs pair on identical routing (same kt/k64 accumulate order); `bm`
    /// selects the wide (32) or skinny (8) instantiation.
    #[allow(clippy::too_many_arguments)]
    pub fn nvf4_moe_up_relu2_st(
        &self,
        w: &Nvf4MoePlane,
        sorted_row: &CudaSlice<u32>,
        block_expert: &CudaSlice<u32>,
        xq: &CudaSlice<i8>,
        xs: &CudaSlice<u8>,
        fq: &mut CudaSlice<u8>,
        fs: &mut CudaSlice<u8>,
        nb: usize,
        bm: usize,
    ) -> Result<(), GpuError> {
        let f = match bm {
            8 => self
                .kernels
                .nvf4_moe_up_relu2_st
                .ok_or(GpuError::MissingOp("nvf4_moe_up_relu2_st"))?,
            32 => self
                .kernels
                .nvf4_moe_up_relu2_stw
                .ok_or(GpuError::MissingOp("nvf4_moe_up_relu2_stw"))?,
            _ => {
                return Err(GpuError::Unsupported(format!(
                    "nvf4_moe_up_relu2_st: bm {bm}"
                )));
            }
        };
        Self::moe_layout_ok(w, Nvf4MoeLayout::Tiled64, "nvf4_moe_up_relu2_st")?;
        debug_assert!(sorted_row.len() >= nb * bm);
        debug_assert!(block_expert.len() >= nb);
        debug_assert!(fq.len() >= nb * bm * (w.ff / 2));
        debug_assert!(fs.len() >= nb * bm * (w.ff / 16));
        let (dp, _g1) = w.data.device_ptr(&self.stream);
        let (sp, _g2) = w.scale.device_ptr(&self.stream);
        let (s2p, _g3) = w.scale2.device_ptr(&self.stream);
        let (rp, _g4) = sorted_row.device_ptr(&self.stream);
        let (bp, _g5) = block_expert.device_ptr(&self.stream);
        let (xqp, _g6) = xq.device_ptr(&self.stream);
        let (xsp, _g7) = xs.device_ptr(&self.stream);
        let (fqp, _g8) = fq.device_ptr_mut(&self.stream);
        let (fsp, _g9) = fs.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract; sizes checked above
        check(unsafe {
            f(
                dp as *const _,
                sp as *const _,
                s2p as *const _,
                rp as *const _,
                bp as *const _,
                xqp as *const _,
                xsp as *const _,
                fqp as *mut _,
                fsp as *mut _,
                w.in_dim as u32,
                w.ff as u32,
                nb as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Whether the tiled down twins have their bf16-partial arms (slots
    /// 956-957) - see [`Self::nvf4_moe_down_st_into`].
    pub fn has_nvf4_moe_down_st_bf16(&self) -> bool {
        self.kernels.nvf4_moe_down_st_bf16.is_some()
            && self.kernels.nvf4_moe_down_stw_bf16.is_some()
            && self.kernels.moe_slot_combine_bf16.is_some()
    }

    /// Skinny/wide sorted-tile down over a TILED plane - the twin of
    /// [`Self::nvf4_moe_down_bs`] at the given `bm` block width.
    #[allow(clippy::too_many_arguments)]
    pub fn nvf4_moe_down_st(
        &self,
        w: &Nvf4MoePlane,
        sorted_row: &CudaSlice<u32>,
        sorted_slot: &CudaSlice<u32>,
        block_expert: &CudaSlice<u32>,
        topk_w: Option<&CudaSlice<f32>>,
        fq: &CudaSlice<u8>,
        fs: &CudaSlice<u8>,
        part: &mut CudaSlice<f32>,
        kw: usize,
        np: usize,
        slot_off: usize,
        nb: usize,
        bm: usize,
    ) -> Result<(), GpuError> {
        self.nvf4_moe_down_st_into(
            w,
            sorted_row,
            sorted_slot,
            block_expert,
            topk_w,
            fq,
            fs,
            part,
            kw,
            np,
            slot_off,
            nb,
            bm,
            None,
        )
    }

    /// [`Self::nvf4_moe_down_st`]; with `vf` the token rows from it on round
    /// their partials to bf16 at the store, into a bf16 plane laid from
    /// `part`'s row vf on (slots 956-957; fold with
    /// [`Self::moe_slot_combine_split`]).
    #[allow(clippy::too_many_arguments)]
    pub fn nvf4_moe_down_st_into(
        &self,
        w: &Nvf4MoePlane,
        sorted_row: &CudaSlice<u32>,
        sorted_slot: &CudaSlice<u32>,
        block_expert: &CudaSlice<u32>,
        topk_w: Option<&CudaSlice<f32>>,
        fq: &CudaSlice<u8>,
        fs: &CudaSlice<u8>,
        part: &mut CudaSlice<f32>,
        kw: usize,
        np: usize,
        slot_off: usize,
        nb: usize,
        bm: usize,
        vf: Option<usize>,
    ) -> Result<(), GpuError> {
        let k = &self.kernels;
        let f = match bm {
            8 => k
                .nvf4_moe_down_st
                .ok_or(GpuError::MissingOp("nvf4_moe_down_st"))?,
            32 => k
                .nvf4_moe_down_stw
                .ok_or(GpuError::MissingOp("nvf4_moe_down_stw"))?,
            _ => return Err(GpuError::Unsupported(format!("nvf4_moe_down_st: bm {bm}"))),
        };
        let split = match (bm, vf) {
            (_, None) => None,
            (8, Some(_)) => Some(
                k.nvf4_moe_down_st_bf16
                    .ok_or(GpuError::MissingOp("nvf4_moe_down_st_bf16"))?,
            ),
            (_, Some(_)) => Some(
                k.nvf4_moe_down_stw_bf16
                    .ok_or(GpuError::MissingOp("nvf4_moe_down_stw_bf16"))?,
            ),
        };
        Self::moe_layout_ok(w, Nvf4MoeLayout::Tiled64, "nvf4_moe_down_st")?;
        debug_assert!(sorted_row.len() >= nb * bm);
        debug_assert!(sorted_slot.len() >= nb * bm);
        debug_assert!(block_expert.len() >= nb);
        debug_assert!(fq.len() >= nb * bm * (w.in_dim / 2));
        debug_assert!(fs.len() >= nb * bm * (w.in_dim / 16));
        debug_assert!(slot_off < np);
        let (dp, _g1) = w.data.device_ptr(&self.stream);
        let (sp, _g2) = w.scale.device_ptr(&self.stream);
        let (s2p, _g3) = w.scale2.device_ptr(&self.stream);
        let (rp, _g4) = sorted_row.device_ptr(&self.stream);
        let (slp, _g5) = sorted_slot.device_ptr(&self.stream);
        let (bp, _g6) = block_expert.device_ptr(&self.stream);
        let wp = match topk_w {
            Some(w) => {
                let (p, _g) = w.device_ptr(&self.stream);
                p as *const core::ffi::c_void
            }
            None => core::ptr::null(),
        };
        let (fqp, _g7) = fq.device_ptr(&self.stream);
        let (fsp, _g8) = fs.device_ptr(&self.stream);
        let (pp, _g9) = part.device_ptr_mut(&self.stream);
        if let (Some(g), Some(vf)) = (split, vf) {
            // SAFETY: ABI contract; sizes checked above
            return check(unsafe {
                g(
                    dp as *const _,
                    sp as *const _,
                    s2p as *const _,
                    rp as *const _,
                    slp as *const _,
                    bp as *const _,
                    wp,
                    fqp as *const _,
                    fsp as *const _,
                    pp as *mut _,
                    w.in_dim as u32,
                    w.ff as u32,
                    kw as u32,
                    np as u32,
                    slot_off as u32,
                    nb as u32,
                    vf as u32,
                    self.stream_ptr(),
                )
            });
        }
        // SAFETY: ABI contract; sizes checked above
        check(unsafe {
            f(
                dp as *const _,
                sp as *const _,
                s2p as *const _,
                rp as *const _,
                slp as *const _,
                bp as *const _,
                wp,
                fqp as *const _,
                fsp as *const _,
                pp as *mut _,
                w.in_dim as u32,
                w.ff as u32,
                kw as u32,
                np as u32,
                slot_off as u32,
                nb as u32,
                self.stream_ptr(),
            )
        })
    }

    /// r=1 fused decode up over TILED planes - same numeric class and
    /// argument contract as [`Self::nvf4_moe_up_relu2_mt`], regrouped for the
    /// tiled layout (16-row-group CTAs; gates are rel-to-rms + determinism).
    pub fn nvf4_moe_up_relu2_mtt(
        &self,
        up: &Nvf4MoePlane,
        sh_up: &Nvf4MoePlane,
        idx: &CudaSlice<u32>,
        x: &CudaSlice<f32>,
        act: &mut CudaSlice<f32>,
        k: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .nvf4_moe_up_relu2_mtt
            .ok_or(GpuError::MissingOp("nvf4_moe_up_relu2_mtt"))?;
        Self::moe_layout_ok(up, Nvf4MoeLayout::Tiled64, "nvf4_moe_up_relu2_mtt")?;
        Self::moe_layout_ok(sh_up, Nvf4MoeLayout::Tiled64, "nvf4_moe_up_relu2_mtt")?;
        debug_assert_eq!(up.in_dim, sh_up.in_dim);
        debug_assert!(idx.len() >= k);
        debug_assert!(x.len() >= up.in_dim);
        debug_assert!(act.len() >= k * up.ff + sh_up.ff);
        let (rdp, _g1) = up.data.device_ptr(&self.stream);
        let (rsp, _g2) = up.scale.device_ptr(&self.stream);
        let (rs2, _g3) = up.scale2.device_ptr(&self.stream);
        let (sdp, _g4) = sh_up.data.device_ptr(&self.stream);
        let (ssp, _g5) = sh_up.scale.device_ptr(&self.stream);
        let (ss2, _g6) = sh_up.scale2.device_ptr(&self.stream);
        let (ip, _g7) = idx.device_ptr(&self.stream);
        let (xp, _g8) = x.device_ptr(&self.stream);
        let (ap, _g9) = act.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract; sizes checked above
        check(unsafe {
            f(
                rdp as *const _,
                rsp as *const _,
                rs2 as *const _,
                sdp as *const _,
                ssp as *const _,
                ss2 as *const _,
                ip as *const _,
                xp as *const _,
                ap as *mut _,
                up.in_dim as u32,
                up.ff as u32,
                sh_up.ff as u32,
                k as u32,
                self.stream_ptr(),
            )
        })
    }

    /// [`Self::nvf4_moe_up_relu2_mtt`] without a shared expert: the routed
    /// picks of one row alone, `act` f32 [k * up.ff] (a LatentMoE's shared
    /// expert reads another width; it runs as its own one-pick pass).
    pub fn nvf4_moe_up_relu2_mtt_solo(
        &self,
        up: &Nvf4MoePlane,
        idx: &CudaSlice<u32>,
        x: &CudaSlice<f32>,
        act: &mut CudaSlice<f32>,
        k: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .nvf4_moe_up_relu2_mtt
            .ok_or(GpuError::MissingOp("nvf4_moe_up_relu2_mtt"))?;
        Self::moe_layout_ok(up, Nvf4MoeLayout::Tiled64, "nvf4_moe_up_relu2_mtt_solo")?;
        if idx.len() < k || x.len() < up.in_dim || act.len() < k * up.ff {
            return Err(GpuError::Unsupported(
                "nvf4_moe_up_relu2_mtt_solo: buffers under the pass".into(),
            ));
        }
        let (rdp, _g1) = up.data.device_ptr(&self.stream);
        let (rsp, _g2) = up.scale.device_ptr(&self.stream);
        let (rs2, _g3) = up.scale2.device_ptr(&self.stream);
        let (ip, _g7) = idx.device_ptr(&self.stream);
        let (xp, _g8) = x.device_ptr(&self.stream);
        let (ap, _g9) = act.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract; sizes checked above. ff_s = 0 launches no
        // shared tasks, so the shared plane slots are never read
        check(unsafe {
            f(
                rdp as *const _,
                rsp as *const _,
                rs2 as *const _,
                rdp as *const _,
                rsp as *const _,
                rs2 as *const _,
                ip as *const _,
                xp as *const _,
                ap as *mut _,
                up.in_dim as u32,
                up.ff as u32,
                0,
                k as u32,
                self.stream_ptr(),
            )
        })
    }

    /// [`Self::nvf4_moe_down_part_tt`] without a shared expert: `part`
    /// [k + 1][down.ff], slot k written as zeros (the zero-width shared
    /// slot), so the fold over k + 1 slots is the routed sum exactly.
    pub fn nvf4_moe_down_part_tt_solo(
        &self,
        down: &Nvf4MoePlane,
        idx: &CudaSlice<u32>,
        topk_w: &CudaSlice<f32>,
        act: &CudaSlice<f32>,
        part: &mut CudaSlice<f32>,
        k: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .nvf4_moe_down_part_tt
            .ok_or(GpuError::MissingOp("nvf4_moe_down_part_tt"))?;
        Self::moe_layout_ok(down, Nvf4MoeLayout::Tiled64, "nvf4_moe_down_part_tt_solo")?;
        if idx.len() < k
            || topk_w.len() < k
            || act.len() < k * down.in_dim
            || part.len() < (k + 1) * down.ff
        {
            return Err(GpuError::Unsupported(
                "nvf4_moe_down_part_tt_solo: buffers under the pass".into(),
            ));
        }
        let (rdp, _g1) = down.data.device_ptr(&self.stream);
        let (rsp, _g2) = down.scale.device_ptr(&self.stream);
        let (rs2, _g3) = down.scale2.device_ptr(&self.stream);
        let (ip, _g7) = idx.device_ptr(&self.stream);
        let (wp, _g8) = topk_w.device_ptr(&self.stream);
        let (ap, _g9) = act.device_ptr(&self.stream);
        let (pp, _g10) = part.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract; sizes checked above. ff_s = 0: slot k walks
        // no K and stores zero
        check(unsafe {
            f(
                rdp as *const _,
                rsp as *const _,
                rs2 as *const _,
                rdp as *const _,
                rsp as *const _,
                rs2 as *const _,
                ip as *const _,
                wp as *const _,
                ap as *const _,
                pp as *mut _,
                down.in_dim as u32,
                0,
                down.ff as u32,
                k as u32,
                self.stream_ptr(),
            )
        })
    }

    /// r=1 fused decode down over TILED planes - the
    /// [`Self::nvf4_moe_down_part`] twin, same contract.
    #[allow(clippy::too_many_arguments)]
    pub fn nvf4_moe_down_part_tt(
        &self,
        down: &Nvf4MoePlane,
        sh_down: &Nvf4MoePlane,
        idx: &CudaSlice<u32>,
        topk_w: &CudaSlice<f32>,
        act: &CudaSlice<f32>,
        part: &mut CudaSlice<f32>,
        k: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .nvf4_moe_down_part_tt
            .ok_or(GpuError::MissingOp("nvf4_moe_down_part_tt"))?;
        Self::moe_layout_ok(down, Nvf4MoeLayout::Tiled64, "nvf4_moe_down_part_tt")?;
        Self::moe_layout_ok(sh_down, Nvf4MoeLayout::Tiled64, "nvf4_moe_down_part_tt")?;
        debug_assert_eq!(down.ff, sh_down.ff);
        debug_assert!(idx.len() >= k);
        debug_assert!(topk_w.len() >= k);
        debug_assert!(act.len() >= k * down.in_dim + sh_down.in_dim);
        debug_assert!(part.len() >= (k + 1) * down.ff);
        let (rdp, _g1) = down.data.device_ptr(&self.stream);
        let (rsp, _g2) = down.scale.device_ptr(&self.stream);
        let (rs2, _g3) = down.scale2.device_ptr(&self.stream);
        let (sdp, _g4) = sh_down.data.device_ptr(&self.stream);
        let (ssp, _g5) = sh_down.scale.device_ptr(&self.stream);
        let (ss2, _g6) = sh_down.scale2.device_ptr(&self.stream);
        let (ip, _g7) = idx.device_ptr(&self.stream);
        let (wp, _g8) = topk_w.device_ptr(&self.stream);
        let (ap, _g9) = act.device_ptr(&self.stream);
        let (pp, _g10) = part.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract; sizes checked above
        check(unsafe {
            f(
                rdp as *const _,
                rsp as *const _,
                rs2 as *const _,
                sdp as *const _,
                ssp as *const _,
                ss2 as *const _,
                ip as *const _,
                wp as *const _,
                ap as *const _,
                pp as *mut _,
                down.in_dim as u32,
                sh_down.in_dim as u32,
                down.ff as u32,
                k as u32,
                self.stream_ptr(),
            )
        })
    }
}
