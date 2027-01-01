//! The dense NVFP4 and B8 planes of a decode walk at the rate the memory brings them
//! (pack slots 1215, 1216 and 1217, gemm/nvf4_stream.cuh): up to three planes
//! over the same rows a launch, a row's bits the same whatever rows run beside
//! it.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};

use super::error::check;
use super::{GpuError, GpuExecutor, PlaneWords};

/// What the launches of an executor's two streams work in, a room each: a
/// launch's tickets, the tiles half summed. They are zero between launches.
pub struct StreamRooms {
    rooms: CudaSlice<u8>,
    /// launches so far, the side stream's the second: one that starts while
    /// the one before it ends has tickets of its own
    turns: [u32; 2],
}

impl StreamRooms {
    /// Those of a walk that streams no plane: a launch refuses them.
    pub fn none(e: &GpuExecutor) -> Result<Self, GpuError> {
        Ok(StreamRooms {
            rooms: e.alloc_u8(1)?,
            turns: [0; 2],
        })
    }
}

/// A plane of [`GpuExecutor::nvf4_gemm_stream`]: its first `rows` rows, and
/// where `[batch, rows]` of them land.
pub struct StreamPlane<'a> {
    pub plane: PlaneWords<'a>,
    pub rows: usize,
    pub y: &'a mut CudaSlice<f32>,
}

impl<'a> StreamPlane<'a> {
    /// All of the plane's rows.
    pub fn whole(plane: PlaneWords<'a>, y: &'a mut CudaSlice<f32>) -> Self {
        let rows = plane.out_dim;
        StreamPlane { plane, rows, y }
    }
}

impl GpuExecutor {
    /// The rooms of [`Self::nvf4_gemm_stream`]'s launches: those of one walk
    /// at a time.
    pub fn stream_rooms(&self) -> Result<StreamRooms, GpuError> {
        Ok(StreamRooms {
            rooms: self.alloc_u8((2 * self.stream_room()).max(1))?,
            turns: [0; 2],
        })
    }

    /// The bytes of a stream's.
    fn stream_room(&self) -> usize {
        // SAFETY: ABI contract (slot 1217): a constant
        self.kernels
            .nvf4_gemm_stream_room
            .map_or(0, |f| (unsafe { f() }) as usize)
    }

    /// Whether the pack has [`Self::nvf4_gemm_stream`].
    pub fn has_gemm_stream(&self) -> bool {
        let k = &self.kernels;
        k.nvf4_gemm_stream.is_some()
            && k.nvf4_gemm_stream_takes.is_some()
            && k.nvf4_gemm_stream_room.is_some()
    }

    /// Whether `p` is read by [`Self::nvf4_gemm_stream`]: a property of the
    /// plane, at every row count.
    pub fn nvf4_gemm_stream_takes(&self, p: PlaneWords<'_>) -> bool {
        self.gemm_stream_takes(p.in_dim, p.out_dim)
    }

    /// The same of a `[out_dim, in_dim]` plane that is yet to be made.
    pub fn gemm_stream_takes(&self, in_dim: usize, out_dim: usize) -> bool {
        self.nvf4_stream_rows(in_dim, out_dim) > 0
    }

    /// Whether one launch takes all of `planes`: of one format, over rows of
    /// one width.
    pub fn nvf4_gemm_stream_takes_all(&self, planes: &[StreamPlane<'_>]) -> bool {
        let of = |p: &StreamPlane<'_>| (p.plane.in_dim, p.plane.bits);
        planes.first().is_some_and(|first| {
            planes.len() <= 3
                && planes.iter().all(|p| of(p) == of(first))
                && self.gemm_stream_takes(of(first).0, planes.iter().map(|p| p.rows).sum())
        })
    }

    /// The rows a launch takes over a plane `[out, in]`, 0 where it takes none.
    fn nvf4_stream_rows(&self, in_dim: usize, out_dim: usize) -> usize {
        match (
            self.kernels.nvf4_gemm_stream,
            self.kernels.nvf4_gemm_stream_takes,
        ) {
            // SAFETY: ABI contract (slot 1215): a pure function of its arguments
            (Some(_), Some(f)) => (unsafe { f(in_dim as u32, out_dim as u32) }) as usize,
            _ => 0,
        }
    }

    /// `y = x W^T` over one to three planes of one format that share `x`
    /// `[batch, in]` (slot 1216), a launch per `Self::nvf4_stream_rows` of
    /// them. Each row of each plane is the same bits at every `batch` and
    /// beside any other plane.
    pub fn nvf4_gemm_stream(
        &self,
        planes: &mut [StreamPlane<'_>],
        x: &CudaSlice<f32>,
        batch: usize,
        rooms: &mut StreamRooms,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .nvf4_gemm_stream
            .ok_or(GpuError::MissingOp("nvf4_gemm_stream"))?;
        let (in_dim, bits) = planes
            .first()
            .map_or((0, 4), |p| (p.plane.in_dim, p.plane.bits));
        let out: usize = planes.iter().map(|p| p.rows).sum();
        let step = self.nvf4_stream_rows(in_dim, out);
        let room = self.stream_room();
        if step == 0
            || planes.len() > 3
            || rooms.rooms.len() < 2 * room
            || x.len() < batch * in_dim
            || planes.iter().any(|p| {
                (p.plane.in_dim, p.plane.bits) != (in_dim, bits)
                    || p.rows > p.plane.out_dim
                    || p.y.len() < batch * p.rows
            })
        {
            return Err(GpuError::Unsupported(format!(
                "nvf4_gemm_stream: {} planes of {out} rows over x {} for {batch} x {in_dim}",
                planes.len(),
                x.len()
            )));
        }
        let side = self.side_armed.load(std::sync::atomic::Ordering::Relaxed);
        let st = &self.stream;
        let null = core::ptr::null::<core::ffi::c_void>();
        let (mut d, mut s, mut ys) = ([null; 3], [null; 3], [0u64; 3]);
        let (mut fs, mut ns) = ([0.0f32; 3], [0usize; 3]);
        let mut guards = Vec::with_capacity(planes.len());
        for (i, p) in planes.iter_mut().enumerate() {
            let (dp, g1) = p.plane.data.device_ptr(st);
            let (sp, g2) = p.plane.scale.device_ptr(st);
            let (yp, g3) = p.y.device_ptr_mut(st);
            (d[i], s[i], ys[i]) = (dp as *const _, sp as *const _, yp);
            (fs[i], ns[i]) = (p.plane.scale2, p.rows);
            guards.push((g1, g2, g3));
        }
        let (xp, _gx) = x.device_ptr(st);
        let (rp, _gr) = rooms.rooms.device_ptr_mut(st);
        let room = rp + if side { room as u64 } else { 0 };
        let turn = &mut rooms.turns[usize::from(side)];
        for r0 in (0..batch).step_by(step) {
            let y = |i: usize| (ys[i] + (r0 * ns[i] * 4) as u64) as *mut core::ffi::c_void;
            // SAFETY: ABI contract (slot 1216); every plane, its output and x
            // sized above, the rows of this launch inside them
            let rc = unsafe {
                f(
                    d[0],
                    s[0],
                    fs[0],
                    y(0),
                    ns[0] as u32,
                    d[1],
                    s[1],
                    fs[1],
                    y(1),
                    ns[1] as u32,
                    d[2],
                    s[2],
                    fs[2],
                    y(2),
                    ns[2] as u32,
                    (xp + (r0 * in_dim * 4) as u64) as *const _,
                    in_dim as u32,
                    (batch - r0).min(step) as u32,
                    bits,
                    room as *mut _,
                    *turn,
                    self.stream_ptr(),
                )
            };
            check(rc)?;
            *turn = turn.wrapping_add(1);
        }
        drop(guards);
        Ok(())
    }
}
