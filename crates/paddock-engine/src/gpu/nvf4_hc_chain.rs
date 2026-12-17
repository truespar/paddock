//! A decode walk's hyper-connection mix in one launch (pack slots 1181 -
//! 1183, gemm/nvf4_hc_chain.cuh): the combine in front of the mix, its
//! grouped norm, the down, the silu, and the up with the gated mix, off the
//! mix's NVFP4 or B8 images.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};

use super::error::check;
use super::{GpuError, GpuExecutor, PlaneWords};

/// A mix's planes in the order the launch reads them: its two images, its
/// inject rows and its grouped norm's weight.
pub struct Nvf4HcMix {
    plane: CudaSlice<u8>,
    bits: u32,
    scale_down: f32,
    scale_up: f32,
}

/// What the launches of one stream share: the words a launch's blocks meet
/// in, zero between launches, and the count that gives them out in turns - a
/// launch may start while the one before it runs.
pub struct Nvf4HcWords {
    words: CudaSlice<u32>,
    turn: u32,
    /// rows a launch takes at most
    rows: usize,
    /// parts of a block's output it sums ([`HcBlock::Experts`])
    parts: usize,
}

impl Nvf4HcWords {
    /// Rows a launch takes at most.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Whether one launch over `rows` rows takes a block's output in `picks`
    /// parts a row and the shared expert's ([`HcBlock::Experts`]).
    pub fn sums(&self, rows: usize, picks: usize) -> bool {
        rows <= self.rows && picks == self.parts
    }

    /// Gates only: the words as the launches before left them, all zero once
    /// they are done - the gate's in which a launch's blocks stay for one
    /// another too (gemm/nvf4_hc_chain.cuh).
    #[doc(hidden)]
    pub fn scratch(&self, e: &GpuExecutor) -> Result<Vec<u32>, GpuError> {
        e.to_host_u32(&self.words)
    }
}

/// What the block before a mix put out, which the mix adds to the state by the
/// logits in its `inject`.
pub enum HcBlock<'a> {
    /// `[rows, hidden]`
    Rows(&'a CudaSlice<f32>),
    /// A MoE layer's, in the parts its launches leave: `picks` `[rows, parts,
    /// hidden]` in order, and on top of them `shared` `[rows, hidden]` times
    /// the sigmoid of the row's logit, which lies in `gate.0` from `gate.1`
    /// on, `gate.2` from row to row.
    Experts {
        picks: &'a CudaSlice<f32>,
        shared: &'a CudaSlice<f32>,
        gate: (&'a CudaSlice<f32>, usize, usize),
    },
}

/// A mix over a walk's rows, for [`GpuExecutor::nvf4_hc_chain`].
pub struct Nvf4HcChain<'a> {
    pub mix: &'a Nvf4HcMix,
    pub words: &'a mut Nvf4HcWords,
    /// `[rows, hc, hidden]` the walk's state, updated in place
    pub state: &'a mut CudaSlice<f32>,
    /// what the block before the mix put out; `None` where the state is
    /// complete
    pub block: Option<HcBlock<'a>>,
    /// `[rows, hc]` the inject logits that weigh it, and then this mix's own
    pub inject: &'a mut CudaSlice<f32>,
    /// `[rows, hidden]` the mixed rows
    pub out: &'a mut CudaSlice<f32>,
}

/// The shape of a mix: `hc` streams of `hidden` through `lr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HcShape {
    pub hc: usize,
    pub hidden: usize,
    pub lr: usize,
}

impl GpuExecutor {
    /// One of slot 1181's sizes; 0 where the pack lacks the chain or the
    /// device or the shape is not its own.
    fn nvf4_hc_chain_size(&self, what: u32, s: HcShape, bits: u32) -> usize {
        let k = &self.kernels;
        match (k.nvf4_hc_chain, k.nvf4_hc_chain_pack, k.nvf4_hc_chain_size) {
            // SAFETY: ABI contract (slot 1181): a pure function of its arguments
            (Some(_), Some(_), Some(f)) => {
                (unsafe { f(what, s.hc as u32, s.hidden as u32, s.lr as u32, bits) }) as usize
            }
            _ => 0,
        }
    }

    /// Whether the chain reads mixes of shape `s` off images of `bits` bits a
    /// weight (4: NVFP4, 8: B8).
    pub fn hc_chain_takes(&self, s: HcShape, bits: u32) -> bool {
        self.nvf4_hc_chain_size(0, s, bits) > 0
    }

    /// The scratch of a stream's chains, `None` where they do not run.
    pub fn nvf4_hc_chain_words(&self, s: HcShape) -> Result<Option<Nvf4HcWords>, GpuError> {
        // (one scratch for images of either format)
        Ok(match self.nvf4_hc_chain_size(1, s, 4) {
            0 => None,
            n => Some(Nvf4HcWords {
                words: self.alloc_u32(n)?,
                turn: 0,
                rows: self.nvf4_hc_chain_size(2, s, 4),
                parts: self.nvf4_hc_chain_size(3, s, 4),
            }),
        })
    }

    /// A mix's planes for the chain (slot 1182) out of its images, both of one
    /// format, its inject rows `[hc, hc * hidden]` (`None`: it injects nothing)
    /// and its grouped norm's weight. `Ok(None)` where the chain does not run.
    pub fn nvf4_hc_chain_pack(
        &self,
        down: PlaneWords<'_>,
        inject: Option<&CudaSlice<half::f16>>,
        up: PlaneWords<'_>,
        norm_w: &CudaSlice<f32>,
        s: HcShape,
    ) -> Result<Option<Nvf4HcMix>, GpuError> {
        let bytes = self.nvf4_hc_chain_size(0, s, down.bits);
        let Some(f) = self.kernels.nvf4_hc_chain_pack.filter(|_| bytes > 0) else {
            return Ok(None);
        };
        let hw = s.hc * s.hidden;
        if (down.out_dim, down.in_dim) != (s.lr, hw)
            || (up.out_dim, up.in_dim, up.bits) != (hw, s.lr, down.bits)
            || norm_w.len() < hw
            || inject.is_some_and(|p| p.len() < s.hc * hw)
        {
            return Err(GpuError::Unsupported(format!(
                "nvf4_hc_chain_pack: {s:?} out of a [{}, {}] down, a [{}, {}] up and a norm of {}",
                down.out_dim,
                down.in_dim,
                up.out_dim,
                up.in_dim,
                norm_w.len()
            )));
        }
        let mut plane = self.alloc_u8(bytes)?;
        let rc = {
            let st = &self.stream;
            let (dp, _g1) = down.data.device_ptr(st);
            let (ds, _g2) = down.scale.device_ptr(st);
            let (up_p, _g3) = up.data.device_ptr(st);
            let (us, _g4) = up.scale.device_ptr(st);
            let (np, _g5) = norm_w.device_ptr(st);
            let inject = inject.map(|p| p.device_ptr(st));
            let ip = inject.as_ref().map_or(0, |(p, _)| *p);
            let (pp, _g6) = plane.device_ptr_mut(st);
            // SAFETY: ABI contract (slot 1182); every plane checked against
            // the shape above, the output slot 1181's size
            unsafe {
                f(
                    dp as *const _,
                    ds as *const _,
                    ip as *const _,
                    up_p as *const _,
                    us as *const _,
                    np as *const _,
                    pp as *mut _,
                    s.hc as u32,
                    s.hidden as u32,
                    s.lr as u32,
                    down.bits,
                    self.stream_ptr(),
                )
            }
        };
        check(rc)?;
        Ok(Some(Nvf4HcMix {
            plane,
            bits: down.bits,
            scale_down: down.scale2,
            scale_up: up.scale2,
        }))
    }

    /// The mix `p` over `rows` rows (slot 1183), a launch per
    /// [`Nvf4HcWords::rows`] of them. A row's bits are the same whatever rows
    /// run beside it.
    pub fn nvf4_hc_chain(
        &self,
        p: Nvf4HcChain<'_>,
        rows: usize,
        s: HcShape,
        eps: f32,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .nvf4_hc_chain
            .ok_or(GpuError::MissingOp("nvf4_hc_chain"))?;
        let Nvf4HcChain {
            mix,
            words,
            state,
            block,
            inject,
            out,
        } = p;
        let hw = s.hc * s.hidden;
        // the output's rows, or its parts, what comes on top of them and the
        // logits that weigh that; and how much of each a row is
        let (block, picks) = match block {
            None => (None, 0),
            Some(HcBlock::Rows(b)) => (Some((b, None)), 1),
            Some(HcBlock::Experts {
                picks,
                shared,
                gate,
            }) => (Some((picks, Some((shared, gate)))), words.parts),
        };
        if state.len() < rows * hw
            || block.is_some_and(|(b, more)| {
                b.len() < rows * picks * s.hidden
                    || more.is_some_and(|(shared, (open, at, rs))| {
                        picks == 0
                            || shared.len() < rows * s.hidden
                            || open.len() <= at + rows.saturating_sub(1) * rs
                    })
            })
            || inject.len() < rows * s.hc
            || out.len() < rows * s.hidden
            || mix.plane.len() < self.nvf4_hc_chain_size(0, s, mix.bits)
            || words.words.len() < self.nvf4_hc_chain_size(1, s, mix.bits)
            || words.rows == 0
        {
            return Err(GpuError::Unsupported(format!(
                "nvf4_hc_chain: {rows} rows of {s:?} against undersized planes"
            )));
        }
        let st = &self.stream;
        let (hp, _g1) = state.device_ptr_mut(st);
        let block = block.map(|(b, more)| {
            let more = more.map(|(shared, (open, at, rs))| {
                (shared.device_ptr(st), open.device_ptr(st), at, rs)
            });
            (b.device_ptr(st), more)
        });
        let (ip, _g2) = inject.device_ptr_mut(st);
        let (pp, _g3) = mix.plane.device_ptr(st);
        let (wp, _g4) = words.words.device_ptr_mut(st);
        let (bp, _g5) = out.device_ptr_mut(st);
        for r0 in (0..rows).step_by(words.rows) {
            let at = |p: u64, width: usize| p + (r0 * width * 4) as u64;
            let (mut op, mut mp, mut gp, mut gs) = (0, 0, 0, 0);
            if let Some(((p, _), more)) = &block {
                op = at(*p, picks * s.hidden);
                if let Some(((shared, _), (open, _), first, rs)) = more {
                    (mp, gp, gs) = (at(*shared, s.hidden), at(*open, *rs), *rs as u32);
                    gp += (first * 4) as u64;
                }
            }
            // SAFETY: ABI contract (slot 1183); the planes hold `rows` rows
            // of the shape (checked above) and these lie inside
            let rc = unsafe {
                f(
                    at(hp, hw) as *mut _,
                    op as *const _,
                    mp as *const _,
                    gp as *const _,
                    gs,
                    at(ip, s.hc) as *const _,
                    pp as *const _,
                    mix.scale_down,
                    mix.scale_up,
                    wp as *mut _,
                    words.turn,
                    at(ip, s.hc) as *mut _,
                    at(bp, s.hidden) as *mut _,
                    eps,
                    (rows - r0).min(words.rows) as u32,
                    s.hc as u32,
                    s.hidden as u32,
                    s.lr as u32,
                    mix.bits,
                    self.stream_ptr(),
                )
            };
            check(rc)?;
            words.turn = words.turn.wrapping_add(1);
        }
        Ok(())
    }
}
