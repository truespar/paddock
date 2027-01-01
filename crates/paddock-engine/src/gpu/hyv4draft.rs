//! Hy4.1-flash's block drafter - pack slots 1203-1208 (hyv4_draft.cuh has the
//! shapes): its state between sublayers, the target's rows a block starts
//! from, and the chain that picks a block's tokens.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use half::bf16;

use super::error::check;
use super::hyv4flash::HY4_WIDTH;
use super::{GpuError, GpuExecutor, Land};

/// The inner width of the chain's correction, and its rank.
pub const HY4D_CHAIN: (usize, usize) = (3072, 128);
/// Floats a pick is: a u64 that orders as (value, then the lower id).
pub const HY4D_PICK: usize = 2;
/// Of a row kept from a pass that picked no groups.
pub const HY4D_NEAR: u32 = 1 << 31;

/// The token a pick names.
pub fn hy4d_token(pick: u64) -> u32 {
    !(pick as u32)
}

/// Target rows blocks start from, a seat each: `[seats][3072]`, and by layer
/// the groups they picked, `[layers][seats][k]`.
pub struct Hy4dKept {
    pub x: CudaSlice<bf16>,
    pub sel: CudaSlice<i32>,
    pub seats: usize,
    pub layers: usize,
    pub k: usize,
}

/// The chain's planes, all bf16.
pub struct Hy4dChain {
    pub norm: CudaSlice<bf16>,
    /// `[2 F][3072]`: gate, then up, over the last token's embedding
    pub gu: CudaSlice<bf16>,
    /// `[rank][F]`
    pub down: CudaSlice<bf16>,
    /// this rank's rows of the vocabulary, `[vocab][rank]`, from `v0` on
    pub up: CudaSlice<bf16>,
    pub vocab: usize,
    pub v0: usize,
    /// the confidence over `[3072 | rank]`
    pub conf: CudaSlice<bf16>,
    pub conf_bias: f32,
    /// a step's own scale
    pub scale: Vec<f32>,
}

/// Blocks on their way through the chain, `q` rows each.
pub struct Hy4dRows<'a> {
    pub blocks: usize,
    pub q: usize,
    /// `[blocks]`: the tokens they start with
    pub ids: &'a CudaSlice<u32>,
    /// `[blocks q][2 F]`: gate and up over the rows' own hidden
    pub pre: &'a CudaSlice<f32>,
    /// `[blocks q][vocab]`
    pub logits: &'a CudaSlice<f32>,
    /// `[blocks q][3072]`
    pub x: &'a CudaSlice<f32>,
}

fn need(ok: bool, what: &str) -> Result<(), GpuError> {
    if ok {
        Ok(())
    } else {
        Err(GpuError::Unsupported(format!("hy_v4_flash draft: {what}")))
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
    pub fn has_hy4_draft(&self) -> bool {
        self.kernels.hy4d_seed.is_some()
            && self.kernels.hy4d_open.is_some()
            && self.kernels.hy4d_turn.is_some()
            && self.kernels.hy4d_keep.is_some()
            && self.kernels.hy4d_sel.is_some()
            && self.kernels.hy4d_step.is_some()
    }

    /// Slot 1203: `[blocks][6144]`, block b's next token `ids[b]` and the kept
    /// row at `seat[b]`, each through its norm.
    #[allow(clippy::too_many_arguments)]
    pub fn hy4d_seed(
        &self,
        embed: &CudaSlice<u8>,
        ids: &CudaSlice<u32>,
        (kept, seat): (&Hy4dKept, &CudaSlice<u32>),
        (enorm, hnorm, eps): (&CudaSlice<bf16>, &CudaSlice<bf16>, f32),
        out: Land<'_>,
        blocks: usize,
    ) -> Result<(), GpuError> {
        let f = op!(self, hy4d_seed);
        let w = HY4_WIDTH;
        need(
            ids.len() >= blocks
                && seat.len() >= blocks
                && enorm.len() >= w
                && hnorm.len() >= w
                && out.holds(blocks * 2 * w),
            "fusion planes",
        )?;
        let st = &self.stream;
        let (ep, _g0) = embed.device_ptr(st);
        let (ip, _g1) = ids.device_ptr(st);
        let (kp, _g2) = kept.x.device_ptr(st);
        let (sp, _g3) = seat.device_ptr(st);
        let (np, _g4) = enorm.device_ptr(st);
        let (hp, _g5) = hnorm.device_ptr(st);
        let x = out.f.map(|y| y.device_ptr_mut(st));
        let b = out.b.map(|y| y.device_ptr_mut(st));
        // SAFETY: ABI contract (slot 1203); `ids` and `seat` name rows
        check(unsafe {
            f(
                ep as *const _,
                ip as *const _,
                kp as *const _,
                sp as *const _,
                np as *const _,
                hp as *const _,
                eps,
                x.as_ref().map_or(0, |p| p.0) as *mut _,
                b.as_ref().map_or(0, |p| p.0) as *mut _,
                blocks as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1204: blocks of `ids[b]` and then `mask`s, the first three rows
    /// with their gates' share of `fused [blocks][3072]`.
    #[allow(clippy::too_many_arguments)]
    pub fn hy4d_open(
        &self,
        embed: &CudaSlice<u8>,
        (ids, mask): (&CudaSlice<u32>, u32),
        (fused, gates): (&CudaSlice<f32>, &CudaSlice<bf16>),
        h: &mut CudaSlice<f32>,
        (blocks, q): (usize, usize),
    ) -> Result<(), GpuError> {
        let f = op!(self, hy4d_open);
        let w = HY4_WIDTH;
        need(
            ids.len() >= blocks
                && fused.len() >= blocks * w
                && gates.len() >= 3 * w
                && h.len() >= blocks * q * w,
            "state planes",
        )?;
        let st = &self.stream;
        let (ep, _g0) = embed.device_ptr(st);
        let (ip, _g1) = ids.device_ptr(st);
        let (fp, _g2) = fused.device_ptr(st);
        let (gp, _g3) = gates.device_ptr(st);
        let (hp, _g4) = h.device_ptr_mut(st);
        // SAFETY: ABI contract (slot 1204)
        check(unsafe {
            f(
                ep as *const _,
                ip as *const _,
                mask,
                fp as *const _,
                gp as *const _,
                q as u32,
                hp as *mut _,
                blocks as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1205: `h += y`, through the norm `post` if there is one, and the
    /// next input `w * rms(h)`.
    pub fn hy4d_turn(
        &self,
        h: &mut CudaSlice<f32>,
        y: Option<(&CudaSlice<f32>, Option<&CudaSlice<bf16>>)>,
        (w, eps): (&CudaSlice<bf16>, f32),
        out: Land<'_>,
        rows: usize,
    ) -> Result<(), GpuError> {
        let f = op!(self, hy4d_turn);
        let n = rows * HY4_WIDTH;
        need(
            h.len() >= n
                && y.is_none_or(|(y, p)| y.len() >= n && p.is_none_or(|p| p.len() >= HY4_WIDTH))
                && w.len() >= HY4_WIDTH
                && out.holds(n),
            "turn planes",
        )?;
        let st = &self.stream;
        let (hp, _g0) = h.device_ptr_mut(st);
        let (wp, _g1) = w.device_ptr(st);
        let yp = y.map(|(y, _)| y.device_ptr(st));
        let pp = y.and_then(|(_, p)| p).map(|p| p.device_ptr(st));
        let x = out.f.map(|y| y.device_ptr_mut(st));
        let b = out.b.map(|y| y.device_ptr_mut(st));
        // SAFETY: ABI contract (slot 1205)
        check(unsafe {
            f(
                hp as *mut _,
                yp.as_ref().map_or(0, |p| p.0) as *const _,
                pp.as_ref().map_or(0, |p| p.0) as *const _,
                wp as *const _,
                eps,
                x.as_ref().map_or(0, |p| p.0) as *mut _,
                b.as_ref().map_or(0, |p| p.0) as *mut _,
                rows as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1206: pass rows `src[..n]` (with [`HY4D_NEAR`] where one picked
    /// nothing) to `seat[..n]`. Their final hidden is in `x` (f32, or bf16),
    /// their picks in `sel [layers][sel_rows][k]`.
    pub fn hy4d_keep(
        &self,
        x: (Option<&CudaSlice<f32>>, Option<&CudaSlice<bf16>>),
        (sel, sel_rows): (&CudaSlice<i32>, usize),
        (src, seat): (&CudaSlice<u32>, &CudaSlice<u32>),
        kept: &mut Hy4dKept,
        n: usize,
    ) -> Result<(), GpuError> {
        let f = op!(self, hy4d_keep);
        need(
            (x.0.is_some() != x.1.is_some())
                && sel.len() >= kept.layers * sel_rows * kept.k
                && src.len() >= n
                && seat.len() >= n,
            "kept rows",
        )?;
        let st = &self.stream;
        let xp = x.0.map(|x| x.device_ptr(st));
        let bp = x.1.map(|x| x.device_ptr(st));
        let (sp, _g0) = sel.device_ptr(st);
        let (rp, _g1) = src.device_ptr(st);
        let (tp, _g2) = seat.device_ptr(st);
        let (kp, _g3) = kept.x.device_ptr_mut(st);
        let (lp, _g4) = kept.sel.device_ptr_mut(st);
        // SAFETY: ABI contract (slot 1206); `src` and `seat` name rows
        check(unsafe {
            f(
                xp.as_ref().map_or(0, |p| p.0) as *const _,
                bp.as_ref().map_or(0, |p| p.0) as *const _,
                sp as *const _,
                sel_rows as u32,
                kept.layers as u32,
                kept.k as u32,
                rp as *const _,
                tp as *const _,
                kp as *mut _,
                lp as *mut _,
                kept.seats as u32,
                n as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1207: `[layers][blocks q][k + more]`, the picks of the kept row at
    /// `seat[b]` and then the groups `from[b]`, `from[b] + 1`, ...
    pub fn hy4d_sel(
        &self,
        kept: &Hy4dKept,
        (seat, from): (&CudaSlice<u32>, &CudaSlice<u32>),
        more: usize,
        out: &mut CudaSlice<i32>,
        (blocks, q): (usize, usize),
    ) -> Result<(), GpuError> {
        let f = op!(self, hy4d_sel);
        need(
            seat.len() >= blocks
                && from.len() >= blocks
                && out.len() >= kept.layers * blocks * q * (kept.k + more),
            "picked groups",
        )?;
        let st = &self.stream;
        let (kp, _g0) = kept.sel.device_ptr(st);
        let (sp, _g1) = seat.device_ptr(st);
        let (fp, _g2) = from.device_ptr(st);
        let (op, _g3) = out.device_ptr_mut(st);
        // SAFETY: ABI contract (slot 1207)
        check(unsafe {
            f(
                kp as *const _,
                kept.seats as u32,
                kept.layers as u32,
                kept.k as u32,
                more as u32,
                q as u32,
                sp as *const _,
                fp as *const _,
                op as *mut _,
                blocks as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Slot 1208: row `step` of every block takes its token. `prev` holds the
    /// picks of the step before, every rank's side by side, and is not read at
    /// step 0; this rank's own land in `top` ([`HY4D_PICK`] floats a block),
    /// the rows' confidences in `conf [blocks q]`. `work`: the two widths of
    /// [`HY4D_CHAIN`] a block.
    #[allow(clippy::too_many_arguments)]
    pub fn hy4d_step(
        &self,
        embed: &CudaSlice<u8>,
        c: &Hy4dChain,
        r: &Hy4dRows<'_>,
        (prev, ranks): (&CudaSlice<f32>, usize),
        (step, eps): (usize, f32),
        work: &mut CudaSlice<f32>,
        conf: &mut CudaSlice<f32>,
        top: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        let f = op!(self, hy4d_step);
        let (w, (ff, rank), n) = (HY4_WIDTH, HY4D_CHAIN, r.blocks * r.q);
        need(
            step < r.q
                && step < c.scale.len()
                && c.norm.len() >= w
                && c.gu.len() >= 2 * ff * w
                && c.down.len() >= rank * ff
                && c.up.len() >= c.vocab * rank
                && c.conf.len() >= w + rank
                && r.ids.len() >= r.blocks
                && r.pre.len() >= n * 2 * ff
                && r.logits.len() >= n * c.vocab
                && r.x.len() >= n * w
                && (step == 0 || prev.len() >= r.blocks * ranks * HY4D_PICK)
                && work.len() >= r.blocks * (ff + rank)
                && conf.len() >= n
                && top.len() >= r.blocks * HY4D_PICK,
            "chain planes",
        )?;
        let st = &self.stream;
        let (ep, _g0) = embed.device_ptr(st);
        let (ip, _g1) = r.ids.device_ptr(st);
        let (pp, _g2) = prev.device_ptr(st);
        let (np, _g3) = c.norm.device_ptr(st);
        let (gp, _g4) = c.gu.device_ptr(st);
        let (hp, _g5) = r.pre.device_ptr(st);
        let (dp, _g6) = c.down.device_ptr(st);
        let (lp, _g7) = r.logits.device_ptr(st);
        let (up, _g8) = c.up.device_ptr(st);
        let (xp, _g9) = r.x.device_ptr(st);
        let (cp, _g10) = c.conf.device_ptr(st);
        let (wp, _g11) = work.device_ptr_mut(st);
        let (op, _g12) = conf.device_ptr_mut(st);
        let (tp, _g13) = top.device_ptr_mut(st);
        // SAFETY: ABI contract (slot 1208)
        check(unsafe {
            f(
                ep as *const _,
                ip as *const _,
                if step == 0 { 0 } else { pp } as *const _,
                ranks as u32,
                np as *const _,
                eps,
                gp as *const _,
                hp as *const _,
                dp as *const _,
                c.scale[step],
                lp as *const _,
                up as *const _,
                c.vocab as u32,
                c.v0 as u32,
                xp as *const _,
                cp as *const _,
                c.conf_bias,
                r.q as u32,
                step as u32,
                r.blocks as u32,
                wp as *mut _,
                op as *mut _,
                tp as *mut _,
                self.stream_ptr(),
            )
        })
    }
}
