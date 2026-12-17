//! The routed NVFP4 experts of a prompt walk and the tail of their layer, in
//! two launches whose blocks stay (pack slots 1237 and 1238,
//! moe/nvf4_flow.cuh).

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};

use super::error::check;
use super::{GpuError, GpuExecutor, Nvf4MoeLayout, Nvf4MoePlane};

/// The picks of one expert a block of the sorted list holds.
const BLOCK: usize = 64;

/// What [`GpuExecutor::nvf4_moe_walk`] reads of a walk's rows.
pub struct MoeWalkRows<'a> {
    /// `[rows, picks]` a token's experts and what each weighs
    pub picks: (&'a CudaSlice<u32>, &'a CudaSlice<f32>),
    /// `[rows, hidden]` the block input in NVFP4 against the gates' and ups'
    /// input scale ([`GpuExecutor::quantize_nvf4_gs`]): codes, block scales
    pub x: (&'a CudaSlice<i8>, &'a CudaSlice<u8>),
    /// `[rows, hidden]` the shared expert's output
    pub shared: &'a CudaSlice<half::f16>,
    /// its gate's logits: the first row's place, and from row to row
    pub gates: (&'a CudaSlice<f32>, usize, usize),
}

/// What a walk's experts work in: the list of its picks, sorted by expert, the
/// activations between the two launches, and the pack's counts and sums.
pub struct MoeWalkRoom {
    rows: usize,
    /// hidden width, the experts' ff, experts, picks a token
    shape: (usize, usize, usize, usize),
    row: CudaSlice<u32>,
    slot: CudaSlice<u32>,
    expert: CudaSlice<u32>,
    codes: CudaSlice<u8>,
    scales: CudaSlice<u8>,
    sums: CudaSlice<u8>,
}

/// The blocks `rows` tokens' picks may fill: all but the last of an expert's
/// full.
fn blocks(rows: usize, (_, _, n_expert, picks): (usize, usize, usize, usize)) -> usize {
    let pairs = rows * picks;
    (pairs + n_expert * (BLOCK - 1)).div_ceil(BLOCK).min(pairs)
}

impl GpuExecutor {
    fn moe_walk_bytes(
        &self,
        rows: usize,
        (hidden, ff, _, picks): (usize, usize, usize, usize),
    ) -> usize {
        let k = &self.kernels;
        let (Some(_), Some(_), Some(f)) = (k.nvf4_moe_walk, k.moe_align_bm, k.nvf4_moe_walk_room)
        else {
            return 0;
        };
        // SAFETY: ABI contract (slot 1237): a function of its arguments
        (unsafe { f(rows as u32, hidden as u32, ff as u32, picks as u32) }) as usize
    }

    /// Whether [`Self::nvf4_moe_walk`] runs experts of this `shape` (hidden
    /// width, ff, experts, picks a token) on this device.
    pub fn nvf4_moe_walk_takes(&self, shape: (usize, usize, usize, usize)) -> bool {
        self.moe_walk_bytes(1, shape) > 0
    }

    /// Room for walks of up to `rows` tokens; `None` where
    /// [`Self::nvf4_moe_walk`] does not take them.
    pub fn nvf4_moe_walk_room(
        &self,
        rows: usize,
        shape: (usize, usize, usize, usize),
    ) -> Result<Option<MoeWalkRoom>, GpuError> {
        let bytes = self.moe_walk_bytes(rows, shape);
        if bytes == 0 {
            return Ok(None);
        }
        let (nb, ff) = (blocks(rows, shape), shape.1);
        Ok(Some(MoeWalkRoom {
            rows,
            shape,
            row: self.alloc_u32(nb * BLOCK)?,
            slot: self.alloc_u32(nb * BLOCK)?,
            expert: self.alloc_u32(nb)?,
            codes: self.alloc_u8(nb * BLOCK * ff / 2)?,
            scales: self.alloc_u8(nb * BLOCK * ff / 16)?,
            // (zero, as the pack wants it at first)
            sums: self.alloc_u8(bytes)?,
        }))
    }

    /// Half the L2 for lines a kernel reads `evict_last`: a long prompt
    /// walk's rows, 9.4 MB at 8192 of them, which every layer's gate and up
    /// read at eight separate times while 300 MB of weights pass. That is 12
    /// of GB10's 24 MB, more than a context starts with. Call it at load: the
    /// driver ends a graph capture that is under way. The limit is
    /// the context's, which every executor on the device in this process
    /// shares, so it holds for every model the process loads there. A driver
    /// that will not set it is no error, only a slower walk, and a warning says
    /// so.
    pub fn l2_stay_half(&self) {
        use cudarc::driver::sys;
        let most = self
            .ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE)
            .and_then(|most| self.ctx.bind_to_thread().map(|()| most));
        let bytes = match most {
            // (three quarters of the L2 is the most a context may ask for)
            Ok(most) => most as usize / 3 * 2,
            Err(e) => {
                tracing::warn!(error = ?e, "no L2 share for a prompt walk's rows: slower walks");
                return;
            }
        };
        // SAFETY: a limit of the bound context, no memory involved
        let r =
            unsafe { sys::cuCtxSetLimit(sys::CUlimit::CU_LIMIT_PERSISTING_L2_CACHE_SIZE, bytes) };
        if r == sys::CUresult::CUDA_SUCCESS {
            tracing::debug!(bytes, "L2 share for rows that stay");
        } else {
            tracing::warn!(bytes, result = ?r, "no L2 share for a prompt walk's rows: slower walks");
        }
    }

    /// The routed experts of a prompt walk's first `n` rows and the tail of
    /// their layer (slots 1237 and 1238): `out` row = the sum of the row's
    /// picks' outputs + its `shared` row under the sigmoid of its gate.
    /// `experts`: gate, up and down, and their second scales with the input's
    /// folded in; `mid`: what the down's input is quantized against, one an
    /// expert. The activations are [`Self::nvf4_moe_gu_swiglu_bs_gs`]'s byte
    /// for byte, and the picks' outputs [`Self::nvf4_moe_down_bs_cal_at`]'s,
    /// summed on the chip in fixed point: a row's bits depend neither on the
    /// order its blocks come in nor on the rows beside it. Beside another
    /// stream's work the blocks come in turns ([`Self::lane_share`]).
    pub fn nvf4_moe_walk(
        &self,
        experts: [(&Nvf4MoePlane, &CudaSlice<f32>); 3],
        mid: &CudaSlice<f32>,
        rows: &MoeWalkRows<'_>,
        out: &mut CudaSlice<half::f16>,
        room: &mut MoeWalkRoom,
        n: usize,
    ) -> Result<(), GpuError> {
        let name = "nvf4_moe_walk";
        let f = self
            .kernels
            .nvf4_moe_walk
            .ok_or(GpuError::MissingOp(name))?;
        if n == 0 {
            return Ok(());
        }
        let (h, ff, n_expert, picks) = room.shape;
        let [(gate, gate_s2), (up, up_s2), (down, down_s2)] = experts;
        for (w, shape) in [(gate, (h, ff)), (up, (h, ff)), (down, (ff, h))] {
            Self::moe_layout_ok(w, Nvf4MoeLayout::Row, name)?;
            if (w.in_dim, w.ff) != shape || w.n_expert != n_expert {
                return Err(GpuError::Unsupported(format!(
                    "{name}: a plane of {} x {} x {}",
                    w.n_expert, w.ff, w.in_dim
                )));
            }
        }
        let (idx, weight) = rows.picks;
        let (codes, scales) = rows.x;
        let (gates, first, stride) = rows.gates;
        if n > room.rows
            || [gate_s2, up_s2, down_s2, mid]
                .iter()
                .any(|g| g.len() < n_expert)
            || idx.len().min(weight.len()) < n * picks
            || codes.len() < n * h / 2
            || scales.len() < n * h / 16
            || rows.shared.len().min(out.len()) < n * h
            || gates.len() < first + (n - 1) * stride + 1
        {
            return Err(GpuError::Unsupported(format!(
                "{name}: {n} rows against undersized planes"
            )));
        }
        let nb = blocks(n, room.shape);
        self.moe_align_bm(
            idx,
            &mut room.row,
            &mut room.slot,
            &mut room.expert,
            n,
            picks,
            n_expert,
            BLOCK,
            nb,
        )?;
        let st = &self.stream;
        let (gd, _g1) = gate.data.device_ptr(st);
        let (gs, _g2) = gate.scale.device_ptr(st);
        let (g2, _g3) = gate_s2.device_ptr(st);
        let (ud, _g4) = up.data.device_ptr(st);
        let (us, _g5) = up.scale.device_ptr(st);
        let (u2, _g6) = up_s2.device_ptr(st);
        let (mp, _g7) = mid.device_ptr(st);
        let (dd, _g8) = down.data.device_ptr(st);
        let (ds, _g9) = down.scale.device_ptr(st);
        let (d2, _g10) = down_s2.device_ptr(st);
        let (rp, _g11) = room.row.device_ptr(st);
        let (slp, _g12) = room.slot.device_ptr(st);
        let (ep, _g13) = room.expert.device_ptr(st);
        let (xq, _g14) = codes.device_ptr(st);
        let (xs, _g15) = scales.device_ptr(st);
        let (wp, _g16) = weight.device_ptr(st);
        let (fq, _g17) = room.codes.device_ptr_mut(st);
        let (fs, _g18) = room.scales.device_ptr_mut(st);
        let (shp, _g19) = rows.shared.device_ptr(st);
        let (sp, _g20) = gates.device_ptr(st);
        let (op, _g21) = out.device_ptr_mut(st);
        let (wk, _g22) = room.sums.device_ptr_mut(st);
        let sp = sp + (first * std::mem::size_of::<f32>()) as u64;
        // SAFETY: ABI contract (slot 1238); planes sized as checked above
        check(unsafe {
            f(
                gd as *const _,
                gs as *const _,
                g2 as *const _,
                ud as *const _,
                us as *const _,
                u2 as *const _,
                mp as *const _,
                dd as *const _,
                ds as *const _,
                d2 as *const _,
                rp as *const _,
                slp as *const _,
                ep as *const _,
                xq as *const _,
                xs as *const _,
                wp as *const _,
                fq as *mut _,
                fs as *mut _,
                shp as *const _,
                sp as *const _,
                stride as u32,
                op as *mut _,
                wk as *mut _,
                h as u32,
                ff as u32,
                picks as u32,
                n as u32,
                nb as u32,
                self.stream_ptr(),
            )
        })
    }
}
