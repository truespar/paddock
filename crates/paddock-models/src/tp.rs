//! Tensor parallelism's view of a checkpoint: which part of which tensor one
//! rank of a group holds.
//!
//! A rank serves a smaller model of the same shape - fewer heads, narrower
//! feed-forwards - whose sublayer outputs are summed with its peers'. So a
//! family needs two things here and no second loader: a config for the rank,
//! and a [`Cut`] for each tensor that is not held whole. The loader then
//! reads [`ShardedSafetensors::cut_view`] as if it were the checkpoint.

use std::ops::Range;

use crate::safetensors::{StDtype, StError, StTensor};

/// One rank of a tensor-parallel group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TpRank {
    pub rank: usize,
    pub ranks: usize,
}

impl TpRank {
    /// This rank's share of `n` equal things; `what` names them in a refusal.
    pub fn part(&self, n: usize, what: &str) -> Result<Range<usize>, StError> {
        if self.ranks == 0 || self.rank >= self.ranks || !n.is_multiple_of(self.ranks) {
            return Err(StError::Header(format!(
                "tensor parallelism: {n} {what} do not split over {} GPUs",
                self.ranks
            )));
        }
        let w = n / self.ranks;
        Ok(self.rank * w..(self.rank + 1) * w)
    }

    /// This rank's key/value heads: its share, or - with more ranks than
    /// heads - the one head its query heads read, held by several ranks.
    pub fn kv_part(&self, n: usize) -> Result<Range<usize>, StError> {
        if n > 0 && self.ranks.is_multiple_of(n) {
            let at = self.rank * n / self.ranks;
            return Ok(at..at + 1);
        }
        self.part(n, "key/value heads")
    }
}

/// The ranges of one axis a rank keeps, side by side in the order given.
///
/// `extent` is the axis as the MATH counts it (matrix rows, input columns);
/// the stored axis may be coarser - two NVFP4 codes a byte, one scale a
/// 16-wide block - and is cut in proportion. A tensor that does not have the
/// axis, or has it at length 1 (a scalar, a scale a row), is held whole.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cut {
    pub axis: usize,
    pub extent: usize,
    pub keep: Vec<Range<usize>>,
}

impl Cut {
    pub fn new(axis: usize, extent: usize, keep: Vec<Range<usize>>) -> Self {
        Self { axis, extent, keep }
    }

    /// One range of it.
    pub fn one(axis: usize, extent: usize, keep: Range<usize>) -> Self {
        Self::new(axis, extent, vec![keep])
    }

    /// The cut tensor, or `None` when `t` is held whole.
    pub fn apply(
        &self,
        name: &str,
        t: &StTensor,
        bytes: &[u8],
    ) -> Result<Option<(StTensor, Vec<u8>)>, StError> {
        let stored = match t.shape.get(self.axis) {
            None | Some(1) => return Ok(None),
            Some(&n) => n,
        };
        let bad = |why: &str| {
            Err(StError::Header(format!(
                "{name}: {:?} {:?} does not cut on axis {} of {} at {:?}: {why}",
                t.dtype, t.shape, self.axis, self.extent, self.keep
            )))
        };
        if stored == 0 || !self.extent.is_multiple_of(stored) {
            return bad("the stored axis is not a whole fraction of it");
        }
        if t.dtype == StDtype::Other {
            return bad("unknown element type");
        }
        let step = self.extent / stored;
        let outer: usize = t.shape[..self.axis].iter().product();
        let inner: usize = t.shape[self.axis + 1..].iter().product::<usize>() * t.dtype.bytes();
        if bytes.len() != outer * stored * inner {
            return bad("the bytes do not match the shape");
        }
        let mut kept = 0usize;
        for r in &self.keep {
            if !r.start.is_multiple_of(step) || !r.end.is_multiple_of(step) {
                return bad("the cut falls inside a stored block");
            }
            if r.start > r.end || r.end > self.extent {
                return bad("out of range");
            }
            kept += (r.end - r.start) / step;
        }
        let mut out = Vec::with_capacity(outer * kept * inner);
        for o in 0..outer {
            for r in &self.keep {
                let at = o * stored * inner;
                out.extend_from_slice(
                    &bytes[at + r.start / step * inner..at + r.end / step * inner],
                );
            }
        }
        let mut shape = t.shape.clone();
        shape[self.axis] = kept;
        let end = out.len();
        Ok(Some((
            StTensor {
                dtype: t.dtype,
                shape,
                begin: 0,
                end,
            },
            out,
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(dtype: StDtype, shape: &[usize]) -> (StTensor, Vec<u8>) {
        let n = shape.iter().product::<usize>() * dtype.bytes();
        (
            StTensor {
                dtype,
                shape: shape.to_vec(),
                begin: 0,
                end: n,
            },
            (0..n).map(|i| (i % 251) as u8).collect(),
        )
    }

    #[test]
    fn rows_and_columns_of_an_nvfp4_module() {
        // [4 rows, 64 columns]: 32 bytes of codes and 4 block scales a row
        let (w, wb) = t(StDtype::U8, &[4, 32]);
        let (s, sb) = t(StDtype::F8E4m3, &[4, 4]);
        let rows = Cut::one(0, 4, 2..4);
        let (rw, rb) = rows.apply("w", &w, &wb).unwrap().unwrap();
        assert_eq!((rw.shape, rb), (vec![2, 32], wb[64..].to_vec()));
        let cols = Cut::one(1, 64, 32..64);
        let (cw, cb) = cols.apply("w", &w, &wb).unwrap().unwrap();
        assert_eq!(cw.shape, [4, 16]);
        assert_eq!(cb[..16], wb[16..32]);
        assert_eq!(cb[48..], wb[112..128]);
        let (cs, cbs) = cols.apply("s", &s, &sb).unwrap().unwrap();
        assert_eq!(
            (cs.shape, cbs),
            (vec![4, 2], vec![2, 3, 6, 7, 10, 11, 14, 15])
        );
        // inside a 16-wide block: refused, never rounded
        assert!(Cut::one(1, 64, 0..24).apply("s", &s, &sb).is_err());
        assert!(Cut::one(1, 60, 0..30).apply("w", &w, &wb).is_err());
        // a scalar and a per-row scale have no columns to cut
        let (g, gb) = t(StDtype::F32, &[]);
        assert!(cols.apply("g", &g, &gb).unwrap().is_none());
        let (r, rb) = t(StDtype::F32, &[4, 1]);
        assert!(cols.apply("r", &r, &rb).unwrap().is_none());
    }

    #[test]
    fn several_planes_in_one_axis_and_a_middle_axis() {
        // q | gate, 4 rows each: rank 1 keeps the second half of both
        let (w, wb) = t(StDtype::Bf16, &[8, 3]);
        let (c, cb) = Cut::new(0, 8, vec![2..4, 6..8])
            .apply("q", &w, &wb)
            .unwrap()
            .unwrap();
        assert_eq!(c.shape, [4, 3]);
        assert_eq!(cb, [&wb[12..24], &wb[36..48]].concat());
        let (w, wb) = t(StDtype::U8, &[2, 4, 3]);
        let (c, cb) = Cut::one(1, 4, 0..2).apply("x", &w, &wb).unwrap().unwrap();
        assert_eq!(c.shape, [2, 2, 3]);
        assert_eq!(cb, [&wb[0..6], &wb[12..18]].concat());
    }

    #[test]
    fn shares() {
        let r = |rank, ranks| TpRank { rank, ranks };
        assert_eq!(r(1, 2).part(16, "heads").unwrap(), 8..16);
        assert!(r(0, 3).part(16, "heads").is_err());
        assert_eq!(r(1, 2).kv_part(2).unwrap(), 1..2);
        assert_eq!(r(1, 2).kv_part(8).unwrap(), 4..8);
        // four ranks over two heads: ranks 2 and 3 both read head 1
        assert_eq!(r(2, 4).kv_part(2).unwrap(), 1..2);
        assert_eq!(r(3, 4).kv_part(2).unwrap(), 1..2);
    }
}
