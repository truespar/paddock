//! An exact face-search index on the device: a collection's unit embeddings
//! as rows of one f32 plane, queried in one pass of the implicit-GEMM conv as
//! a GEMV (a 1 x 1 "image" of 512 channels against `rows` output channels)
//! in the F32 class - cosines to f32 grade, every row, no approximation.
//!
//! Rows are swap-removed (the last row moves into the hole), the plane grows
//! by doubling, and rows past the live count stay zero, so the GEMV may run
//! over an even count (the conv's pairwise epilogue) with the padding row
//! scoring 0 and ignored. Interim: the scores come back whole for the caller
//! to rank; a device-side per-person max + top-k is the target once
//! galleries outgrow a host pass over their scores.

use std::sync::Arc;

use cudarc::driver::CudaSlice;

use super::{EMBED, GpuModelError};
use crate::gpu::{FPlane, FPlaneMut, FaceAct, FaceClass, FaceConvOp, FaceIn, GpuExecutor, Nhwc};

pub struct FaceIndex {
    exec: Arc<GpuExecutor>,
    rows: CudaSlice<f32>,
    cap: usize,
    ids: Vec<u64>,
}

fn drv(e: cudarc::driver::DriverError) -> GpuModelError {
    GpuModelError::Unsupported(format!("face index: {e}"))
}

impl FaceIndex {
    pub fn new(exec: Arc<GpuExecutor>) -> Result<Self, GpuModelError> {
        let cap = 64;
        let rows = exec.alloc(cap * EMBED)?;
        Ok(Self {
            exec,
            rows,
            cap,
            ids: Vec::new(),
        })
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Append rows (ids the caller's, each vector 512 floats).
    pub fn push(&mut self, items: &[(u64, &[f32])]) -> Result<(), GpuModelError> {
        if items.is_empty() {
            return Ok(());
        }
        let need = self.ids.len() + items.len() + 1;
        if need > self.cap {
            let mut cap = self.cap;
            while cap < need {
                cap *= 2;
            }
            let mut rows = self.exec.alloc(cap * EMBED)?;
            if !self.ids.is_empty() {
                let mut dst = rows.slice_mut(0..self.ids.len() * EMBED);
                let src = self.rows.slice(0..self.ids.len() * EMBED);
                self.exec.stream.memcpy_dtod(&src, &mut dst).map_err(drv)?;
            }
            self.rows = rows;
            self.cap = cap;
        }
        let mut host = Vec::with_capacity(items.len() * EMBED);
        for (_, v) in items {
            if v.len() != EMBED {
                return Err(GpuModelError::Unsupported(
                    "face index: a vector is not 512 wide".into(),
                ));
            }
            host.extend_from_slice(v);
        }
        let at = self.ids.len() * EMBED;
        let mut dst = self.rows.slice_mut(at..at + host.len());
        self.exec.stream.memcpy_htod(&host, &mut dst).map_err(drv)?;
        self.ids.extend(items.iter().map(|(id, _)| *id));
        Ok(())
    }

    /// Remove the row of `id` (the last row takes its place). False when the
    /// id is not indexed.
    pub fn remove(&mut self, id: u64) -> Result<bool, GpuModelError> {
        let Some(i) = self.ids.iter().position(|x| *x == id) else {
            return Ok(false);
        };
        let last = self.ids.len() - 1;
        if i != last {
            let (mut head, tail) = self.rows.split_at_mut(last * EMBED);
            let src = tail.slice(0..EMBED);
            let mut dst = head.slice_mut(i * EMBED..(i + 1) * EMBED);
            self.exec.stream.memcpy_dtod(&src, &mut dst).map_err(drv)?;
            self.ids[i] = self.ids[last];
        }
        // the vacated row returns to zero: padding rows must score 0
        let mut gone = self.rows.slice_mut(last * EMBED..(last + 1) * EMBED);
        self.exec.stream.memset_zeros(&mut gone).map_err(drv)?;
        self.ids.pop();
        Ok(true)
    }

    /// Every row's cosine to each unit query: one pass, the queries as the
    /// GEMM's M rows. `out[i]` pairs query i's scores with the row ids.
    pub fn scores_many(&self, queries: &[&[f32]]) -> Result<Vec<Vec<f32>>, GpuModelError> {
        let n = self.ids.len();
        if n == 0 || queries.is_empty() {
            return Ok(vec![Vec::new(); queries.len()]);
        }
        let q = queries.len();
        let mut host = Vec::with_capacity(q * EMBED);
        for v in queries {
            if v.len() != EMBED {
                return Err(GpuModelError::Unsupported(
                    "face index: a query is not 512 wide".into(),
                ));
            }
            host.extend_from_slice(v);
        }
        let even = n + (n & 1);
        let query = self.exec.to_device(&host)?;
        let mut out = self.exec.alloc(q * even)?;
        self.exec.face_conv(FaceConvOp::new(
            FaceClass::F32,
            FaceIn::Plane(FPlane::F32(&query), Nhwc::dense(q, 1, 1, EMBED)),
            EMBED,
            FPlane::F32(&self.rows),
            even,
            1,
            1,
            None,
            FaceAct::None,
            (FPlaneMut::F32(&mut out), Nhwc::dense(q, 1, 1, even)),
        ))?;
        let s = self.exec.to_host(&out)?;
        Ok(s.chunks(even).map(|r| r[..n].to_vec()).collect())
    }

    /// The row ids, in the order [`Self::scores_many`] scores them.
    pub fn ids(&self) -> &[u64] {
        &self.ids
    }

    /// Every row's cosine to the unit query `q`: (id, similarity).
    pub fn scores(&self, q: &[f32]) -> Result<Vec<(u64, f32)>, GpuModelError> {
        let n = self.ids.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if q.len() != EMBED {
            return Err(GpuModelError::Unsupported(
                "face index: the query is not 512 wide".into(),
            ));
        }
        let even = n + (n & 1);
        let query = self.exec.to_device(q)?;
        let mut out = self.exec.alloc(even)?;
        self.exec.face_conv(FaceConvOp::new(
            FaceClass::F32,
            FaceIn::Plane(FPlane::F32(&query), Nhwc::dense(1, 1, 1, EMBED)),
            EMBED,
            FPlane::F32(&self.rows),
            even,
            1,
            1,
            None,
            FaceAct::None,
            (FPlaneMut::F32(&mut out), Nhwc::dense(1, 1, 1, even)),
        ))?;
        let s = self.exec.to_host(&out)?;
        Ok(self.ids.iter().copied().zip(s).collect())
    }
}
