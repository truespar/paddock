//! Mistral 5 Nano op wrappers - pack slots 1123-1145: the 3-stream wide
//! residual, the embedding, the clamped squared ReLU, the router, the MXFP8
//! fold, the norms, the Gated DeltaProduct (conv, prep, recurrence, gated
//! norm), the DSA (KV / indexer stores, indexer queries, scores, top-k, the
//! sparse MQA attention) and the routed experts (sort, MXFP8 rows, grouped
//! w1 / w2, the weighted sum).
//!
//! Planes are f32 unless named otherwise and hold bf16 values where the
//! reference's tensor is bf16 (the kernels round on read and write). Offsets
//! are in elements of the slice's type.

use cudarc::driver::{
    CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr, SyncOnDrop, ValidAsZeroBits,
};

use super::error::check;
use super::{GpuError, GpuExecutor};

/// f32 of one row's span partials in the sparse MQA's split form (16 spans
/// of 16 x 256 values + 32 stats).
pub const M5_MQA_PART_ROW: usize = 16 * (16 * 256 + 32);

/// u32 words of one row's slice partials in slot 1154 (32 slices x 6).
pub const M5_TOP2_PART_ROW: usize = 32 * 6;

/// A wide-residual gate triple: the release's bf16 logits (the kernels take
/// the sigmoid forms) or a GGUF export's f32 values, where the converter
/// applied them - read sigmoid(l), write 2 sigmoid(l), retention 1 - mf
/// sigmoid(-l).
pub enum M5Gates {
    Logits(CudaSlice<half::bf16>),
    Values(CudaSlice<f32>),
}

impl M5Gates {
    /// The device pointer and the kernels' `values` word.
    fn ptr<'s>(&'s self, stream: &'s CudaStream) -> (u64, SyncOnDrop<'s>, u32) {
        match self {
            M5Gates::Logits(l) => {
                let (p, g) = l.device_ptr(stream);
                (p, g, 0)
            }
            M5Gates::Values(v) => {
                let (p, g) = v.device_ptr(stream);
                (p, g, 1)
            }
        }
    }
}

/// The run tables of a pass: per run its first row, length and slot; per row
/// `(t << 16) | run` (t = the row's index within its run).
pub struct M5Runs<'a> {
    pub run_of: &'a CudaSlice<u32>,
    pub first: &'a CudaSlice<u32>,
    pub len: &'a CudaSlice<u32>,
    pub slot: &'a CudaSlice<u32>,
    pub n_runs: usize,
    /// the pass's longest run (the recurrence sizes its token ring by it)
    pub max_len: usize,
    /// per run: the stash row base of a speculative verify run, `u32::MAX`
    /// for none (None = no run of the pass is stashed)
    pub stash: Option<&'a CudaSlice<u32>>,
    /// per run: a prefix checkpoint's capture (row << 12 | checkpoint),
    /// `u32::MAX` for none (None = no capture in the pass)
    pub cap: Option<&'a CudaSlice<u32>>,
}

fn need(ok: bool, what: &str) -> Result<(), GpuError> {
    if ok {
        Ok(())
    } else {
        Err(GpuError::Unsupported(format!("mistral5: {what}")))
    }
}

macro_rules! op {
    ($self:ident, $slot:ident) => {
        $self
            .kernels
            .$slot
            .ok_or(GpuError::MissingOp(stringify!($slot)))?
    };
}

impl GpuExecutor {
    /// Zero `n` elements of `buf` from `off` (stream-ordered).
    pub fn m5_zero<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        buf: &mut CudaSlice<T>,
        off: usize,
        n: usize,
    ) -> Result<(), GpuError> {
        let mut v = buf
            .try_slice_mut(off..off + n)
            .ok_or_else(|| GpuError::Unsupported("m5_zero: range outside buffer".into()))?;
        self.stream
            .memset_zeros(&mut v)
            .map_err(|e| GpuError::Driver(e.to_string()))
    }

    /// Upload `host` into `dst[off..]` (stream-ordered).
    pub fn m5_htod_at<T: DeviceRepr>(
        &self,
        host: &[T],
        dst: &mut CudaSlice<T>,
        off: usize,
    ) -> Result<(), GpuError> {
        let mut v = dst
            .try_slice_mut(off..off + host.len())
            .ok_or_else(|| GpuError::Unsupported("m5_htod_at: range outside buffer".into()))?;
        self.stream
            .memcpy_htod(host, &mut v)
            .map_err(|e| GpuError::Driver(e.to_string()))
    }

    /// The first `n` elements of `buf` to the host (synchronizes).
    pub fn m5_to_host<T: DeviceRepr + Default + Clone>(
        &self,
        buf: &CudaSlice<T>,
        n: usize,
    ) -> Result<Vec<T>, GpuError> {
        let v = buf
            .try_slice(0..n)
            .ok_or_else(|| GpuError::Unsupported("m5_to_host: range outside buffer".into()))?;
        let mut out = vec![T::default(); n];
        self.stream
            .memcpy_dtoh(&v, &mut out)
            .map_err(|e| GpuError::Driver(e.to_string()))?;
        self.stream
            .synchronize()
            .map_err(|e| GpuError::Driver(e.to_string()))?;
        Ok(out)
    }

    /// Every Mistral 5 slot (1123-1145) is in the pack.
    pub fn has_mistral5(&self) -> bool {
        let k = &self.kernels;
        k.m5_embed.is_some()
            && k.m5_wide_read.is_some()
            && k.m5_wide_write.is_some()
            && k.m5_act.is_some()
            && k.m5_route.is_some()
            && k.m5_mxf8_fold.is_some()
            && k.m5_layernorm.is_some()
            && k.m5_gdp_conv.is_some()
            && k.m5_gdp_prep.is_some()
            && k.m5_gdp_gnorm.is_some()
            && k.m5_rmsnorm.is_some()
            && k.m5_gdp_recur.is_some()
            && k.m5_kv_store.is_some()
            && k.m5_idx_store.is_some()
            && k.m5_idx_query.is_some()
            && k.m5_idx_scores.is_some()
            && k.m5_topk.is_some()
            && k.m5_mqa.is_some()
            && k.m5_moe_sort.is_some()
            && k.m5_mxf8_rows.is_some()
            && k.m5_moe_up.is_some()
            && k.m5_moe_down.is_some()
            && k.m5_moe_combine.is_some()
    }

    /// The NVFP4 GEMV and its batched twin (the draft head's lm-head pair).
    pub fn has_nvf4_gemv(&self) -> bool {
        self.kernels.nvf4_gemv.is_some() && self.has_nvf4_gemv_batch()
    }

    /// Slot 1154: the greedy pick, runner-up and log-probabilities of `rows`
    /// rows of `n` logits, split over each row (`part`: rows x 32 x 6 words).
    /// False without the slot (the caller takes `argmax_top2_rows`).
    #[allow(clippy::too_many_arguments)]
    pub fn m5_top2(
        &self,
        logits: &CudaSlice<f32>,
        out: &mut CudaSlice<u32>,
        alt: &mut CudaSlice<u32>,
        stats: &mut CudaSlice<f32>,
        part: &mut CudaSlice<u32>,
        rows: usize,
        n: usize,
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.m5_top2 else {
            return Ok(false);
        };
        need(
            logits.len() >= rows * n
                && out.len() >= rows
                && alt.len() >= rows
                && stats.len() >= rows * 4
                && part.len() >= rows * M5_TOP2_PART_ROW,
            "top2 planes",
        )?;
        let (lp, _g1) = logits.device_ptr(&self.stream);
        let (op, _g2) = out.device_ptr_mut(&self.stream);
        let (ap, _g3) = alt.device_ptr_mut(&self.stream);
        let (sp, _g4) = stats.device_ptr_mut(&self.stream);
        let (pp, _g5) = part.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1154); planes checked above
        check(unsafe {
            f(
                lp as *const _,
                op as *mut _,
                ap as *mut _,
                sp as *mut _,
                pp as *mut _,
                rows as u32,
                n as u32,
                self.stream_ptr(),
            )
        })?;
        Ok(true)
    }

    /// Slot 1123: `rows` embedding rows (bf16 table `[vocab][width]`) into
    /// the three bf16 streams `[rows][3][width]`.
    pub fn m5_embed(
        &self,
        table: &CudaSlice<half::bf16>,
        ids: &CudaSlice<u32>,
        streams: &mut CudaSlice<half::bf16>,
        rows: usize,
        width: usize,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_embed);
        need(
            ids.len() >= rows && streams.len() >= rows * 3 * width,
            "embed planes",
        )?;
        let (tp, _g1) = table.device_ptr(&self.stream);
        let (ip, _g2) = ids.device_ptr(&self.stream);
        let (sp, _g3) = streams.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1123); planes checked above, ids index the table
        check(unsafe {
            f(
                tp as *const _,
                ip as *const _,
                sp as *mut _,
                rows as u32,
                width as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1124: read(s) of the streams + RMSNorm. `a` = (read logits [3],
    /// norm weight [width], out); `b` likewise, optional.
    #[allow(clippy::type_complexity)]
    pub fn m5_wide_read(
        &self,
        streams: &CudaSlice<half::bf16>,
        a: (&M5Gates, &CudaSlice<half::bf16>, &mut CudaSlice<f32>),
        b: Option<(&M5Gates, &CudaSlice<half::bf16>, &mut CudaSlice<f32>)>,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_wide_read);
        need(
            streams.len() >= rows * 3 * width && a.2.len() >= rows * width,
            "wide_read planes",
        )?;
        let (sp, _g0) = streams.device_ptr(&self.stream);
        let (la, _g1, values) = a.0.ptr(&self.stream);
        let (wa, _g2) = a.1.device_ptr(&self.stream);
        let (oa, _g3) = a.2.device_ptr_mut(&self.stream);
        let gb = b.map(|(l, w, o)| {
            (
                l.ptr(&self.stream),
                w.device_ptr(&self.stream),
                o.device_ptr_mut(&self.stream),
            )
        });
        need(
            gb.as_ref().is_none_or(|g| g.0.2 == values),
            "wide_read: both reads in one gate form",
        )?;
        let (lb, wb, ob) = gb
            .as_ref()
            .map(|(l, w, o)| (l.0, w.0, o.0))
            .unwrap_or((0, 0, 0));
        // SAFETY: ABI contract (slot 1124); planes checked above
        check(unsafe {
            f(
                sp as *const _,
                la as *const _,
                wa as *const _,
                oa as *mut _,
                lb as *const _,
                wb as *const _,
                ob as *mut _,
                rows as u32,
                width as u32,
                eps,
                values,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1125: write one or two f32 updates into the streams.
    #[allow(clippy::too_many_arguments)]
    pub fn m5_wide_write(
        &self,
        streams: &mut CudaSlice<half::bf16>,
        ua: &CudaSlice<f32>,
        ub: Option<&CudaSlice<f32>>,
        write: &M5Gates,
        retention: &M5Gates,
        rows: usize,
        width: usize,
        max_forget: f32,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_wide_write);
        need(
            streams.len() >= rows * 3 * width && ua.len() >= rows * width,
            "wide_write planes",
        )?;
        let (sp, _g0) = streams.device_ptr_mut(&self.stream);
        let (ap, _g1) = ua.device_ptr(&self.stream);
        let gb = ub.map(|u| u.device_ptr(&self.stream));
        let bp = gb.as_ref().map(|g| g.0).unwrap_or(0);
        let (wp, _g2, values) = write.ptr(&self.stream);
        let (rp, _g3, rv) = retention.ptr(&self.stream);
        need(rv == values, "wide_write: both gates in one form")?;
        // SAFETY: ABI contract (slot 1125); planes checked above
        check(unsafe {
            f(
                sp as *mut _,
                ap as *const _,
                bp as *const _,
                wp as *const _,
                rp as *const _,
                rows as u32,
                width as u32,
                max_forget,
                values,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1126: `y[..n] = relu(c tanh(x / c))^2` (bf16 rounding points).
    pub fn m5_act(
        &self,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        n: usize,
        clamp: f32,
        round_clamp: bool,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_act);
        need(x.len() >= n && y.len() >= n, "act planes")?;
        let (xp, _g0) = x.device_ptr(&self.stream);
        let (yp, _g1) = y.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1126)
        check(unsafe {
            f(
                xp as *const _,
                yp as *mut _,
                n as u64,
                clamp,
                round_clamp as i32,
                self.stream_ptr(),
            )
        })
    }

    /// In-place twin of [`Self::m5_act`] (the kernel reads before it writes).
    pub fn m5_act_inplace(
        &self,
        x: &mut CudaSlice<f32>,
        n: usize,
        clamp: f32,
        round_clamp: bool,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_act);
        need(x.len() >= n, "act plane")?;
        let (xp, _g0) = x.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1126); each element is read then written by one thread
        check(unsafe {
            f(
                xp as *const _,
                xp as *mut _,
                n as u64,
                clamp,
                round_clamp as i32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1127: the router - `ids` / `wts` `[rows][k]`.
    #[allow(clippy::too_many_arguments)]
    pub fn m5_route(
        &self,
        logits: &CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        ids: &mut CudaSlice<u32>,
        wts: &mut CudaSlice<f32>,
        rows: usize,
        n_exp: usize,
        k: usize,
        scale: f32,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_route);
        need(
            logits.len() >= rows * n_exp && ids.len() >= rows * k && wts.len() >= rows * k,
            "route planes",
        )?;
        let (lp, _g0) = logits.device_ptr(&self.stream);
        let (bp, _g1) = bias.device_ptr(&self.stream);
        let (ip, _g2) = ids.device_ptr_mut(&self.stream);
        let (wp, _g3) = wts.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1127)
        check(unsafe {
            f(
                lp as *const _,
                bp as *const _,
                ip as *mut _,
                wp as *mut _,
                rows as u32,
                n_exp as u32,
                k as u32,
                scale,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1128: bf16 `[n][k]` + f32 qscale `[n][k/32]` -> MXFP8 codes +
    /// E8M0 bytes. `bad` (one u32, zeroed by the caller) is set if a scale is
    /// not a positive normal power of two.
    pub fn m5_mxf8_fold(
        &self,
        w: &CudaSlice<half::bf16>,
        qs: &CudaSlice<f32>,
        data: &mut CudaSlice<u8>,
        scale: &mut CudaSlice<u8>,
        bad: &mut CudaSlice<u32>,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_mxf8_fold);
        let n_blocks = qs.len();
        need(
            w.len() == n_blocks * 32 && data.len() >= n_blocks * 32 && scale.len() >= n_blocks,
            "mxf8_fold planes",
        )?;
        let (wp, _g0) = w.device_ptr(&self.stream);
        let (qp, _g1) = qs.device_ptr(&self.stream);
        let (dp, _g2) = data.device_ptr_mut(&self.stream);
        let (sp, _g3) = scale.device_ptr_mut(&self.stream);
        let (bp, _g4) = bad.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1128); planes checked above
        check(unsafe {
            f(
                wp as *const _,
                qp as *const _,
                dp as *mut _,
                sp as *mut _,
                n_blocks as u64,
                bp as *mut _,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1129: LayerNorm (bf16 weight + bias) over f32 rows.
    #[allow(clippy::too_many_arguments)]
    pub fn m5_layernorm(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<half::bf16>,
        b: &CudaSlice<half::bf16>,
        y: &mut CudaSlice<f32>,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_layernorm);
        need(
            x.len() >= rows * width && y.len() >= rows * width,
            "layernorm planes",
        )?;
        let (xp, _g0) = x.device_ptr(&self.stream);
        let (wp, _g1) = w.device_ptr(&self.stream);
        let (bp, _g2) = b.device_ptr(&self.stream);
        let (yp, _g3) = y.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1129)
        check(unsafe {
            f(
                xp as *const _,
                wp as *const _,
                bp as *const _,
                yp as *mut _,
                rows as u32,
                width as u32,
                eps,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1130: the GDP conv + SiLU of the first `ch` columns of `x`
    /// (stride `x_stride`) over the pass's runs, carried inputs in `state`
    /// (bf16 `[slot][3][ch]`), then the carry update.
    #[allow(clippy::too_many_arguments)]
    pub fn m5_gdp_conv(
        &self,
        x: &CudaSlice<f32>,
        x_stride: usize,
        w: &CudaSlice<half::bf16>,
        state: &mut CudaSlice<half::bf16>,
        runs: &M5Runs<'_>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        ch: usize,
        stash: Option<&mut CudaSlice<half::bf16>>,
        cap: Option<&mut CudaSlice<half::bf16>>,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_gdp_conv);
        need(
            x.len() >= rows * x_stride && out.len() >= rows * ch && w.len() >= ch * 4,
            "gdp_conv planes",
        )?;
        let (xp, _g0) = x.device_ptr(&self.stream);
        let (wp, _g1) = w.device_ptr(&self.stream);
        let (sp, _g2) = state.device_ptr_mut(&self.stream);
        let (ro, _g3) = runs.run_of.device_ptr(&self.stream);
        let (rf, _g4) = runs.first.device_ptr(&self.stream);
        let (rl, _g5) = runs.len.device_ptr(&self.stream);
        let (rs, _g6) = runs.slot.device_ptr(&self.stream);
        let (op, _g7) = out.device_ptr_mut(&self.stream);
        let (stp, _g8) = match (stash, runs.stash) {
            (Some(p), Some(_)) => {
                let (d, g) = p.device_ptr_mut(&self.stream);
                (d as *mut std::ffi::c_void, Some(g))
            }
            _ => (std::ptr::null_mut(), None),
        };
        let (rsp, _g9) = match runs.stash {
            Some(t) => {
                let (d, g) = t.device_ptr(&self.stream);
                (d as *const std::ffi::c_void, Some(g))
            }
            None => (std::ptr::null(), None),
        };
        let (cpp, _g10) = match (cap, runs.cap) {
            (Some(p), Some(_)) => {
                let (d, g) = p.device_ptr_mut(&self.stream);
                (d as *mut std::ffi::c_void, Some(g))
            }
            _ => (std::ptr::null_mut(), None),
        };
        let (rcp, _g11) = match runs.cap {
            Some(t) => {
                let (d, g) = t.device_ptr(&self.stream);
                (d as *const std::ffi::c_void, Some(g))
            }
            None => (std::ptr::null(), None),
        };
        // SAFETY: ABI contract (slot 1130); the run tables cover rows / n_runs,
        // a stash holds every stashed run's rows, a capture names a checkpoint
        // of `cap`
        check(unsafe {
            f(
                xp as *const _,
                x_stride as u32,
                wp as *const _,
                sp as *mut _,
                ro as *const _,
                rf as *const _,
                rl as *const _,
                rs as *const _,
                op as *mut _,
                rows as u32,
                runs.n_runs as u32,
                ch as u32,
                stp,
                rsp,
                cpp,
                rcp,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1131: GDP prep in place over the conv rows + beta / log decay
    /// from the projection landing `pr` (stride, beta col, decay col). `a`:
    /// the per-head A_log, or A = -exp(A_log) itself when `.1`.
    #[allow(clippy::too_many_arguments)]
    pub fn m5_gdp_prep(
        &self,
        qkv: &mut CudaSlice<f32>,
        pr: (&CudaSlice<f32>, usize, usize, usize),
        a: (&CudaSlice<f32>, bool),
        dt_bias: &CudaSlice<f32>,
        beta: &mut CudaSlice<f32>,
        g: &mut CudaSlice<f32>,
        rows: usize,
        ch: usize,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_gdp_prep);
        need(
            qkv.len() >= rows * ch && beta.len() >= rows * 72 && g.len() >= rows * 24,
            "gdp_prep planes",
        )?;
        let (qp, _g0) = qkv.device_ptr_mut(&self.stream);
        let (pp, _g1) = pr.0.device_ptr(&self.stream);
        let (ap, _g2) = a.0.device_ptr(&self.stream);
        let (dp, _g3) = dt_bias.device_ptr(&self.stream);
        let (bp, _g4) = beta.device_ptr_mut(&self.stream);
        let (gp, _g5) = g.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1131)
        check(unsafe {
            f(
                qp as *mut _,
                pp as *const _,
                pr.1 as u32,
                pr.2 as u32,
                pr.3 as u32,
                ap as *const _,
                dp as *const _,
                bp as *mut _,
                gp as *mut _,
                rows as u32,
                ch as u32,
                u32::from(a.1),
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1132: the GDP gated RMSNorm: `y [rows][1536]` from `o` and the
    /// gate columns of the landing `z` (stride, col).
    pub fn m5_gdp_gnorm(
        &self,
        o: &CudaSlice<f32>,
        z: (&CudaSlice<f32>, usize, usize),
        w: &CudaSlice<half::bf16>,
        y: &mut CudaSlice<f32>,
        rows: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_gdp_gnorm);
        need(
            o.len() >= rows * 1536 && y.len() >= rows * 1536,
            "gdp_gnorm planes",
        )?;
        let (op, _g0) = o.device_ptr(&self.stream);
        let (zp, _g1) = z.0.device_ptr(&self.stream);
        let (wp, _g2) = w.device_ptr(&self.stream);
        let (yp, _g3) = y.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1132)
        check(unsafe {
            f(
                op as *const _,
                zp as *const _,
                z.1 as u32,
                z.2 as u32,
                wp as *const _,
                yp as *mut _,
                rows as u32,
                eps,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1133: bf16-rounding RMSNorm (bf16 weight) over f32 rows.
    pub fn m5_rmsnorm(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<half::bf16>,
        y: &mut CudaSlice<f32>,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_rmsnorm);
        need(
            x.len() >= rows * width && y.len() >= rows * width,
            "rmsnorm planes",
        )?;
        let (xp, _g0) = x.device_ptr(&self.stream);
        let (wp, _g1) = w.device_ptr(&self.stream);
        let (yp, _g2) = y.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1133)
        check(unsafe {
            f(
                xp as *const _,
                wp as *const _,
                yp as *mut _,
                rows as u32,
                width as u32,
                eps,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1134: the DeltaProduct recurrence over the pass's runs; `state`
    /// is the layer's f32 states `[slot][24][64][128]`.
    #[allow(clippy::too_many_arguments)]
    pub fn m5_gdp_recur(
        &self,
        qkv: &CudaSlice<f32>,
        ch: usize,
        beta: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        runs: &M5Runs<'_>,
        o: &mut CudaSlice<f32>,
        stash: Option<&mut CudaSlice<f32>>,
        cap: Option<&mut CudaSlice<f32>>,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_gdp_recur);
        let (qp, _g0) = qkv.device_ptr(&self.stream);
        let (bp, _g1) = beta.device_ptr(&self.stream);
        let (gp, _g2) = g.device_ptr(&self.stream);
        let (sp, _g3) = state.device_ptr_mut(&self.stream);
        let (rf, _g4) = runs.first.device_ptr(&self.stream);
        let (rl, _g5) = runs.len.device_ptr(&self.stream);
        let (rs, _g6) = runs.slot.device_ptr(&self.stream);
        let (op, _g7) = o.device_ptr_mut(&self.stream);
        let (stp, _g8) = match (stash, runs.stash) {
            (Some(p), Some(_)) => {
                let (d, g) = p.device_ptr_mut(&self.stream);
                (d as *mut std::ffi::c_void, Some(g))
            }
            _ => (std::ptr::null_mut(), None),
        };
        let (rsp, _g9) = match runs.stash {
            Some(t) => {
                let (d, g) = t.device_ptr(&self.stream);
                (d as *const std::ffi::c_void, Some(g))
            }
            None => (std::ptr::null(), None),
        };
        let (cpp, _g10) = match (cap, runs.cap) {
            (Some(p), Some(_)) => {
                let (d, g) = p.device_ptr_mut(&self.stream);
                (d as *mut std::ffi::c_void, Some(g))
            }
            _ => (std::ptr::null_mut(), None),
        };
        let (rcp, _g11) = match runs.cap {
            Some(t) => {
                let (d, g) = t.device_ptr(&self.stream);
                (d as *const std::ffi::c_void, Some(g))
            }
            None => (std::ptr::null(), None),
        };
        // SAFETY: ABI contract (slot 1134); the caller sized every plane to the
        // pass, a stash holds every stashed run's rows, a capture names a
        // checkpoint of `cap`
        check(unsafe {
            f(
                qp as *const _,
                ch as u32,
                bp as *const _,
                gp as *const _,
                sp as *mut _,
                (24 * 64 * 128) as u64,
                rf as *const _,
                rl as *const _,
                rs as *const _,
                op as *mut _,
                runs.n_runs as u32,
                stp,
                rsp,
                cpp,
                rcp,
                runs.max_len as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1135: K / V of the q|k|v landing into the layer's paged fp8 rows.
    #[allow(clippy::too_many_arguments)]
    pub fn m5_kv_store(
        &self,
        x: &CudaSlice<f32>,
        x_stride: usize,
        koff: usize,
        voff: usize,
        row_sp: &CudaSlice<u32>,
        bt: &CudaSlice<u32>,
        bt_stride: usize,
        pool: (&mut CudaSlice<u8>, usize),
        rows: usize,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_kv_store);
        let (xp, _g0) = x.device_ptr(&self.stream);
        let (sp, _g1) = row_sp.device_ptr(&self.stream);
        let (bp, _g2) = bt.device_ptr(&self.stream);
        let (pp, _g3) = pool.0.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1135); the block tables map into the pool
        check(unsafe {
            f(
                xp as *const _,
                x_stride as u32,
                koff as u32,
                voff as u32,
                sp as *const _,
                bp as *const _,
                bt_stride as u32,
                (pp + pool.1 as u64) as *mut _,
                rows as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1136: indexer keys into the layer's paged fp8 key store.
    #[allow(clippy::too_many_arguments)]
    pub fn m5_idx_store(
        &self,
        k: &CudaSlice<f32>,
        row_sp: &CudaSlice<u32>,
        bt: &CudaSlice<u32>,
        bt_stride: usize,
        codes: (&mut CudaSlice<u8>, usize),
        scales: (&mut CudaSlice<f32>, usize),
        rows: usize,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_idx_store);
        let (kp, _g0) = k.device_ptr(&self.stream);
        let (sp, _g1) = row_sp.device_ptr(&self.stream);
        let (bp, _g2) = bt.device_ptr(&self.stream);
        let (cp, _g3) = codes.0.device_ptr_mut(&self.stream);
        let (scp, _g4) = scales.0.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1136)
        check(unsafe {
            f(
                kp as *const _,
                sp as *const _,
                bp as *const _,
                bt_stride as u32,
                (cp + codes.1 as u64) as *mut _,
                (scp + (scales.1 * 4) as u64) as *mut _,
                rows as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1137: indexer queries -> fp8 codes `[rows][512]` + folded head
    /// weights `[rows][4]`; `w` = weights_proj's landing (stride, col).
    #[allow(clippy::too_many_arguments)]
    pub fn m5_idx_query(
        &self,
        q: &CudaSlice<f32>,
        w: (&CudaSlice<f32>, usize, usize),
        q8: &mut CudaSlice<u8>,
        wq: &mut CudaSlice<f32>,
        rows: usize,
        wscale: f32,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_idx_query);
        need(
            q.len() >= rows * 512 && q8.len() >= rows * 512 && wq.len() >= rows * 4,
            "idx_query planes",
        )?;
        let (qp, _g0) = q.device_ptr(&self.stream);
        let (wp, _g1) = w.0.device_ptr(&self.stream);
        let (cp, _g2) = q8.device_ptr_mut(&self.stream);
        let (op, _g3) = wq.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1137)
        check(unsafe {
            f(
                qp as *const _,
                (wp + (w.2 * 4) as u64) as *const _,
                w.1 as u32,
                cp as *mut _,
                op as *mut _,
                rows as u32,
                wscale,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1138: indexer scores over each row group's slot, group `g`'s rows
    /// landing at score rows `gout[g]..` of `out` (`[..][lmax]`).
    #[allow(clippy::too_many_arguments)]
    pub fn m5_idx_scores(
        &self,
        q8: &CudaSlice<u8>,
        wq: &CudaSlice<f32>,
        row_sp: &CudaSlice<u32>,
        bt: &CudaSlice<u32>,
        bt_stride: usize,
        codes: (&CudaSlice<u8>, usize),
        scales: (&CudaSlice<f32>, usize),
        out: &mut CudaSlice<f32>,
        lmax: usize,
        groups: (&CudaSlice<u32>, &CudaSlice<u32>),
        n_groups: usize,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_idx_scores);
        let (qp, _g0) = q8.device_ptr(&self.stream);
        let (wp, _g1) = wq.device_ptr(&self.stream);
        let (sp, _g2) = row_sp.device_ptr(&self.stream);
        let (bp, _g3) = bt.device_ptr(&self.stream);
        let (cp, _g4) = codes.0.device_ptr(&self.stream);
        let (scp, _g5) = scales.0.device_ptr(&self.stream);
        let (op, _g6) = out.device_ptr_mut(&self.stream);
        let (gp, _g7) = groups.0.device_ptr(&self.stream);
        let (gop, _g8) = groups.1.device_ptr(&self.stream);
        // SAFETY: ABI contract (slot 1138); out holds every group row x lmax
        check(unsafe {
            f(
                qp as *const _,
                wp as *const _,
                sp as *const _,
                bp as *const _,
                bt_stride as u32,
                (cp + codes.1 as u64) as *const _,
                (scp + (scales.1 * 4) as u64) as *const _,
                op as *mut _,
                lmax as u32,
                gp as *const _,
                gop as *const _,
                n_groups as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1139: top-k positions per row (ascending, -1 padded) + counts:
    /// score row `c` serves pass row `rows_list[c]`.
    #[allow(clippy::too_many_arguments)]
    pub fn m5_topk(
        &self,
        scores: &CudaSlice<f32>,
        lmax: usize,
        row_sp: &CudaSlice<u32>,
        rows_list: &CudaSlice<u32>,
        idx: &mut CudaSlice<i32>,
        count: &mut CudaSlice<u32>,
        rows: usize,
        k: usize,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_topk);
        need(rows_list.len() >= rows, "topk rows")?;
        let (sp, _g0) = scores.device_ptr(&self.stream);
        let (rp, _g1) = row_sp.device_ptr(&self.stream);
        let (lp, _g4) = rows_list.device_ptr(&self.stream);
        let (ip, _g2) = idx.device_ptr_mut(&self.stream);
        let (cp, _g3) = count.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1139)
        check(unsafe {
            f(
                sp as *const _,
                lmax as u32,
                rp as *const _,
                lp as *const _,
                ip as *mut _,
                cp as *mut _,
                rows as u32,
                k as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1140: the sparse MQA attention - dense causal `groups` (first
    /// row << 8 | rows) and per-row key lists for `sparse_rows` (idx/count;
    /// idx None = 0..pos).
    #[allow(clippy::too_many_arguments)]
    pub fn m5_mqa(
        &self,
        q: (&CudaSlice<f32>, usize),
        groups: (&CudaSlice<u32>, usize),
        sparse_rows: (&CudaSlice<u32>, usize),
        row_sp: &CudaSlice<u32>,
        keys: Option<(&CudaSlice<i32>, usize, &CudaSlice<u32>)>,
        bt: (&CudaSlice<u32>, usize),
        pool: (&CudaSlice<u8>, usize),
        out: &mut CudaSlice<f32>,
        scale: f32,
        part: Option<&mut CudaSlice<f32>>,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_mqa);
        // the split form's partials: rows of 16 spans x 4128 f32
        let part_rows = part.as_ref().map_or(0, |p| p.len() / M5_MQA_PART_ROW);
        let gpart = part.map(|p| p.device_ptr_mut(&self.stream));
        let partp = gpart.as_ref().map_or(0, |g| g.0);
        let (qp, _g0) = q.0.device_ptr(&self.stream);
        let (gp, _g1) = groups.0.device_ptr(&self.stream);
        let (srp, _g2) = sparse_rows.0.device_ptr(&self.stream);
        let (sp, _g3) = row_sp.device_ptr(&self.stream);
        let kg = keys.map(|(i, s, c)| (i.device_ptr(&self.stream), s, c.device_ptr(&self.stream)));
        let (ip, istride, cp) = kg
            .as_ref()
            .map(|(i, s, c)| (i.0, *s, c.0))
            .unwrap_or((0, 0, 0));
        let (bp, _g4) = bt.0.device_ptr(&self.stream);
        let (pp, _g5) = pool.0.device_ptr(&self.stream);
        let (op, _g6) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1140); every listed row's keys exist in the pool
        check(unsafe {
            f(
                qp as *const _,
                q.1 as u32,
                gp as *const _,
                groups.1 as u32,
                srp as *const _,
                sparse_rows.1 as u32,
                sp as *const _,
                ip as *const _,
                istride as u32,
                cp as *const _,
                bp as *const _,
                bt.1 as u32,
                (pp + pool.1 as u64) as *const _,
                op as *mut _,
                scale,
                partp as *mut _,
                part_rows as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1141: group `pairs` routed ids by expert.
    #[allow(clippy::too_many_arguments)]
    pub fn m5_moe_sort(
        &self,
        ids: &CudaSlice<u32>,
        pairs: usize,
        n_exp: usize,
        off: &mut CudaSlice<u32>,
        list: &mut CudaSlice<u32>,
        active: &mut CudaSlice<u32>,
        n_active: &mut CudaSlice<u32>,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_moe_sort);
        need(
            ids.len() >= pairs && list.len() >= pairs && off.len() > n_exp && active.len() >= n_exp,
            "moe_sort planes",
        )?;
        let (ip, _g0) = ids.device_ptr(&self.stream);
        let (op, _g1) = off.device_ptr_mut(&self.stream);
        let (lp, _g2) = list.device_ptr_mut(&self.stream);
        let (ap, _g3) = active.device_ptr_mut(&self.stream);
        let (np, _g4) = n_active.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1141)
        check(unsafe {
            f(
                ip as *const _,
                pairs as u32,
                n_exp as u32,
                op as *mut _,
                lp as *mut _,
                ap as *mut _,
                np as *mut _,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1142: dynamic MXFP8 over the first `n` values of `x` (n % 32 == 0).
    pub fn m5_mxf8_rows(&self, x: &mut CudaSlice<f32>, n: usize) -> Result<(), GpuError> {
        let f = op!(self, m5_mxf8_rows);
        need(n.is_multiple_of(32) && x.len() >= n, "mxf8_rows plane")?;
        let (xp, _g0) = x.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1142)
        check(unsafe { f(xp as *mut _, (n / 32) as u64, self.stream_ptr()) })
    }

    /// Slot 1143: grouped w1 + activation into `h` `[pairs][4096]`.
    #[allow(clippy::too_many_arguments)]
    pub fn m5_moe_up(
        &self,
        x8: &CudaSlice<f32>,
        sort: (
            &CudaSlice<u32>,
            &CudaSlice<u32>,
            &CudaSlice<u32>,
            &CudaSlice<u32>,
        ),
        max_active: usize,
        w1: (&CudaSlice<u8>, &CudaSlice<u8>),
        h: &mut CudaSlice<f32>,
        topk: usize,
        clamp: f32,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_moe_up);
        let (xp, _g0) = x8.device_ptr(&self.stream);
        let (lp, _g1) = sort.0.device_ptr(&self.stream);
        let (op, _g2) = sort.1.device_ptr(&self.stream);
        let (ap, _g3) = sort.2.device_ptr(&self.stream);
        let (np, _g4) = sort.3.device_ptr(&self.stream);
        let (wp, _g5) = w1.0.device_ptr(&self.stream);
        let (sp, _g6) = w1.1.device_ptr(&self.stream);
        let (hp, _g7) = h.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1143); h holds every pair
        check(unsafe {
            f(
                xp as *const _,
                lp as *const _,
                op as *const _,
                ap as *const _,
                np as *const _,
                max_active as u32,
                wp as *const _,
                sp as *const _,
                hp as *mut _,
                topk as u32,
                clamp,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1144: grouped w2 into `y` `[pairs][768]`.
    pub fn m5_moe_down(
        &self,
        h8: &CudaSlice<f32>,
        sort: (
            &CudaSlice<u32>,
            &CudaSlice<u32>,
            &CudaSlice<u32>,
            &CudaSlice<u32>,
        ),
        max_active: usize,
        w2: (&CudaSlice<u8>, &CudaSlice<u8>),
        y: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_moe_down);
        let (hp, _g0) = h8.device_ptr(&self.stream);
        let (lp, _g1) = sort.0.device_ptr(&self.stream);
        let (op, _g2) = sort.1.device_ptr(&self.stream);
        let (ap, _g3) = sort.2.device_ptr(&self.stream);
        let (np, _g4) = sort.3.device_ptr(&self.stream);
        let (wp, _g5) = w2.0.device_ptr(&self.stream);
        let (sp, _g6) = w2.1.device_ptr(&self.stream);
        let (yp, _g7) = y.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1144)
        check(unsafe {
            f(
                hp as *const _,
                lp as *const _,
                op as *const _,
                ap as *const _,
                np as *const _,
                max_active as u32,
                wp as *const _,
                sp as *const _,
                yp as *mut _,
                self.stream_ptr(),
            )
        })
    }

    /// Slots 1146-1149 (the experts on the block-scale tensor cores) are in
    /// the pack.
    pub fn has_mistral5_tc(&self) -> bool {
        let k = &self.kernels;
        k.m5_fp4_split.is_some()
            && k.m5_mxf8_quant.is_some()
            && k.m5_moe_tiles.is_some()
            && k.m5_moe_tc.is_some()
    }

    /// Slot 1146: MXFP4 codes from the interleaved to the split nibble order,
    /// in place (16 bytes a 32-block).
    pub fn m5_fp4_split(&self, w: &mut CudaSlice<u8>) -> Result<(), GpuError> {
        let f = op!(self, m5_fp4_split);
        need(w.len().is_multiple_of(16), "fp4_split plane")?;
        let blocks = (w.len() / 16) as u64;
        let (wp, _g0) = w.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1146); the plane is whole blocks
        check(unsafe { f(wp as *mut _, blocks, self.stream_ptr()) })
    }

    /// Slot 1147: the first `n` values of `x` (n % 32 == 0) to MXFP8 codes
    /// `q` + E8M0 bytes `s`.
    pub fn m5_mxf8_quant(
        &self,
        x: &CudaSlice<f32>,
        q: &mut CudaSlice<u8>,
        s: &mut CudaSlice<u8>,
        n: usize,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_mxf8_quant);
        need(
            n.is_multiple_of(32) && x.len() >= n && q.len() >= n && s.len() >= n / 32,
            "mxf8_quant planes",
        )?;
        let (xp, _g0) = x.device_ptr(&self.stream);
        let (qp, _g1) = q.device_ptr_mut(&self.stream);
        let (sp, _g2) = s.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1147)
        check(unsafe {
            f(
                xp as *const _,
                qp as *mut _,
                sp as *mut _,
                (n / 32) as u64,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1155: a small pass's routing plan in one block - slot 1127's
    /// picks and weights, slot 1141's grouping and slot 1148's tiles. False
    /// (nothing launched) without the slot or past its 1024 pairs / 512
    /// experts.
    #[allow(clippy::too_many_arguments)]
    pub fn m5_moe_plan(
        &self,
        logits: &CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        ids: &mut CudaSlice<u32>,
        wts: &mut CudaSlice<f32>,
        rows: usize,
        n_exp: usize,
        k: usize,
        scale: f32,
        sort: (
            &mut CudaSlice<u32>,
            &mut CudaSlice<u32>,
            &mut CudaSlice<u32>,
            &mut CudaSlice<u32>,
        ),
        tiles: (&mut CudaSlice<u32>, &mut CudaSlice<u32>),
    ) -> Result<bool, GpuError> {
        let Some(f) = self.kernels.m5_moe_plan else {
            return Ok(false);
        };
        let pairs = rows * k;
        if pairs > 1024 || n_exp > 512 || k > 32 {
            return Ok(false);
        }
        let (off, list, active, n_active) = sort;
        need(
            logits.len() >= rows * n_exp
                && ids.len() >= pairs
                && wts.len() >= pairs
                && off.len() > n_exp
                && list.len() >= pairs
                && active.len() >= n_exp.min(pairs)
                && !n_active.is_empty()
                && !tiles.1.is_empty(),
            "moe_plan planes",
        )?;
        let cap = tiles.0.len() as u32;
        let (lp, _g0) = logits.device_ptr(&self.stream);
        let (bp, _g1) = bias.device_ptr(&self.stream);
        let (ip, _g2) = ids.device_ptr_mut(&self.stream);
        let (wp, _g3) = wts.device_ptr_mut(&self.stream);
        let (op, _g4) = off.device_ptr_mut(&self.stream);
        let (lsp, _g5) = list.device_ptr_mut(&self.stream);
        let (ap, _g6) = active.device_ptr_mut(&self.stream);
        let (nap, _g7) = n_active.device_ptr_mut(&self.stream);
        let (tp, _g8) = tiles.0.device_ptr_mut(&self.stream);
        let (ntp, _g9) = tiles.1.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1155); planes checked above, tiles capped
        check(unsafe {
            f(
                lp as *const _,
                bp as *const _,
                ip as *mut _,
                wp as *mut _,
                rows as u32,
                n_exp as u32,
                k as u32,
                scale,
                op as *mut _,
                lsp as *mut _,
                ap as *mut _,
                nap as *mut _,
                tp as *mut _,
                ntp as *mut _,
                cap,
                self.stream_ptr(),
            )
        })?;
        Ok(true)
    }

    /// Slot 1148: the 64-pair expert tiles of slot 1141's grouping.
    pub fn m5_moe_tiles(
        &self,
        off: &CudaSlice<u32>,
        active: &CudaSlice<u32>,
        n_active: &CudaSlice<u32>,
        tiles: &mut CudaSlice<u32>,
        n_tiles: &mut CudaSlice<u32>,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_moe_tiles);
        let cap = tiles.len() as u32;
        let (op, _g0) = off.device_ptr(&self.stream);
        let (ap, _g1) = active.device_ptr(&self.stream);
        let (np, _g2) = n_active.device_ptr(&self.stream);
        let (tp, _g3) = tiles.device_ptr_mut(&self.stream);
        let (ntp, _g4) = n_tiles.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1148); tiles are capped at the plane
        check(unsafe {
            f(
                op as *const _,
                ap as *const _,
                np as *const _,
                tp as *mut _,
                ntp as *mut _,
                cap,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1149: the grouped expert GEMM. `up`: w1 over the latent codes
    /// (token rows), landing the activation's MXFP8 codes `hq` / scales `hs`;
    /// else w2 over `hq` / `hs` (pair rows), landing bf16 `y`.
    #[allow(clippy::too_many_arguments)]
    pub fn m5_moe_tc(
        &self,
        up: bool,
        w: (&CudaSlice<u8>, &CudaSlice<u8>),
        x: (&CudaSlice<u8>, &CudaSlice<u8>),
        sort: (
            &CudaSlice<u32>,
            &CudaSlice<u32>,
            &CudaSlice<u32>,
            &CudaSlice<u32>,
        ),
        max_tiles: usize,
        h: (&mut CudaSlice<u8>, &mut CudaSlice<u8>),
        y: &mut CudaSlice<f32>,
        topk: usize,
        clamp: f32,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_moe_tc);
        let (wq, _g0) = w.0.device_ptr(&self.stream);
        let (ws, _g1) = w.1.device_ptr(&self.stream);
        // DN reads the codes it lands in UP: x is h there, passed separately
        let (xq, _g2) = x.0.device_ptr(&self.stream);
        let (xs, _g3) = x.1.device_ptr(&self.stream);
        let (lp, _g4) = sort.0.device_ptr(&self.stream);
        let (op, _g5) = sort.1.device_ptr(&self.stream);
        let (tp, _g6) = sort.2.device_ptr(&self.stream);
        let (ntp, _g7) = sort.3.device_ptr(&self.stream);
        let (hq, _g8) = h.0.device_ptr_mut(&self.stream);
        let (hs, _g9) = h.1.device_ptr_mut(&self.stream);
        let (yp, _g10) = y.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1149); every plane holds the pass's pairs
        check(unsafe {
            f(
                if up { 0 } else { 1 },
                wq as *const _,
                ws as *const _,
                xq as *const _,
                xs as *const _,
                lp as *const _,
                op as *const _,
                tp as *const _,
                ntp as *const _,
                max_tiles as u32,
                hq as *mut _,
                hs as *mut _,
                yp as *mut _,
                topk as u32,
                clamp,
                self.stream_ptr(),
            )
        })
    }

    /// Slots 1150 / 1151 (the MTP head's helpers) are in the pack.
    pub fn has_mistral5_mtp(&self) -> bool {
        self.kernels.m5_mtp_in.is_some() && self.kernels.m5_add3.is_some()
    }

    /// Slot 1150: `out[r] = [rmsnorm(embed[ids[r]]) | rmsnorm(h[r])]` (6144 wide).
    #[allow(clippy::too_many_arguments)]
    pub fn m5_mtp_in(
        &self,
        embed: &CudaSlice<half::bf16>,
        ids: &CudaSlice<u32>,
        h: &CudaSlice<f32>,
        norm_e: &CudaSlice<half::bf16>,
        norm_h: &CudaSlice<half::bf16>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_mtp_in);
        need(
            ids.len() >= rows && h.len() >= rows * 3072 && out.len() >= rows * 6144,
            "mtp_in planes",
        )?;
        let (ep, _g0) = embed.device_ptr(&self.stream);
        let (ip, _g1) = ids.device_ptr(&self.stream);
        let (hp, _g2) = h.device_ptr(&self.stream);
        let (ne, _g3) = norm_e.device_ptr(&self.stream);
        let (nh, _g4) = norm_h.device_ptr(&self.stream);
        let (op, _g5) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1150); ids index the embedding table
        check(unsafe {
            f(
                ep as *const _,
                ip as *const _,
                hp as *const _,
                ne as *const _,
                nh as *const _,
                op as *mut _,
                rows as u32,
                eps,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1151: `y = bf16((bf16(a) + bf16(b)) + bf16(c))` over `n` values.
    pub fn m5_add3(
        &self,
        a: &CudaSlice<f32>,
        b: Option<&CudaSlice<f32>>,
        c: Option<&CudaSlice<f32>>,
        y: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_add3);
        need(a.len() >= n && y.len() >= n, "add3 planes")?;
        let (ap, _g0) = a.device_ptr(&self.stream);
        let (bp, _g1) = match b {
            Some(b) => {
                let (d, g) = b.device_ptr(&self.stream);
                (d as *const std::ffi::c_void, Some(g))
            }
            None => (std::ptr::null(), None),
        };
        let (cp, _g2) = match c {
            Some(c) => {
                let (d, g) = c.device_ptr(&self.stream);
                (d as *const std::ffi::c_void, Some(g))
            }
            None => (std::ptr::null(), None),
        };
        let (yp, _g3) = y.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1151); every operand holds n values
        check(unsafe {
            f(
                ap as *const _,
                bp,
                cp,
                yp as *mut _,
                n as u64,
                self.stream_ptr(),
            )
        })
    }

    /// Slots 1152 / 1153 (the picture processor and the row overlay) are in
    /// the pack.
    pub fn has_mistral5_vision(&self) -> bool {
        self.kernels.m5_img_prep.is_some() && self.kernels.m5_img_rows.is_some()
    }

    /// Slot 1152: one picture (RGB8 `sw` x `sh` at the head of `src`) through
    /// mistral_common's processor to `dw` x `dh`, its f16 patch rows
    /// (`[patches][592]`) from row `row0` of `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn m5_img_prep(
        &self,
        src: &CudaSlice<u8>,
        (sw, sh): (usize, usize),
        (dw, dh): (usize, usize),
        mean: &[f32; 3],
        std: &[f32; 3],
        out: &mut CudaSlice<half::f16>,
        row0: usize,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_img_prep);
        need(
            src.len() >= sw * sh * 3 && out.len() >= (row0 + (dw / 14) * (dh / 14)) * 592,
            "img_prep planes",
        )?;
        let (sp, _g0) = src.device_ptr(&self.stream);
        let (op, _g1) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1152); mean / std are 3 floats each
        check(unsafe {
            f(
                sp as *const _,
                sw as u32,
                sh as u32,
                dw as u32,
                dh as u32,
                mean.as_ptr(),
                std.as_ptr(),
                op as *mut _,
                row0 as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1153: rows `rows[j]` of the embedded streams take `feats[j]`.
    pub fn m5_img_rows(
        &self,
        streams: &mut CudaSlice<half::bf16>,
        rows: &CudaSlice<u32>,
        feats: &CudaSlice<f32>,
        n: usize,
        width: usize,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_img_rows);
        need(
            rows.len() >= n && feats.len() >= n * width,
            "img_rows planes",
        )?;
        let (sp, _g0) = streams.device_ptr_mut(&self.stream);
        let (rp, _g1) = rows.device_ptr(&self.stream);
        let (fp, _g2) = feats.device_ptr(&self.stream);
        // SAFETY: ABI contract (slot 1153); every row index lies in the pass
        check(unsafe {
            f(
                sp as *mut _,
                rp as *const _,
                fp as *const _,
                n as u32,
                width as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1145: `out[r] = bf16(sum_k w[r][k] y[r k + k])`.
    pub fn m5_moe_combine(
        &self,
        y: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        topk: usize,
        width: usize,
    ) -> Result<(), GpuError> {
        let f = op!(self, m5_moe_combine);
        need(
            y.len() >= rows * topk * width && w.len() >= rows * topk && out.len() >= rows * width,
            "moe_combine planes",
        )?;
        let (yp, _g0) = y.device_ptr(&self.stream);
        let (wp, _g1) = w.device_ptr(&self.stream);
        let (op, _g2) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1145)
        check(unsafe {
            f(
                yp as *const _,
                wp as *const _,
                op as *mut _,
                rows as u32,
                topk as u32,
                width as u32,
                self.stream_ptr(),
            )
        })
    }
}
