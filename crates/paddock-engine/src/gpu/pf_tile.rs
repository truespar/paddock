//! The dense planes of a prompt walk in eight bits on both sides (pack slots
//! 1210 - 1213, gemm/pf_tile.cuh, gemm/s8_rows.cuh).

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut, SyncOnDrop};

use super::error::check;
use super::{GpuError, GpuExecutor};

/// A tile's rows of a plane (the pack's `PdPft::BM`).
const TILE_ROWS: usize = 256;

/// The fewest columns that share a unit (the pack's `PdS8::seg`).
const LEAST_SEG: usize = 128;

/// Slot 1212's `top` for rows whose own largest value gives it.
const OWN_TOP: i32 = 1000;

/// A plane `[out_dim, in_dim]` in s8, each output row over the scale that
/// brings its largest weight to 127, filled up with zeros to a whole tile's
/// rows.
pub struct S8Plane {
    pub codes: CudaSlice<i8>,
    pub scale: CudaSlice<f32>,
    pub out_dim: usize,
    pub in_dim: usize,
}

impl S8Plane {
    /// The values a token where the plane lands its rows: `out_dim`, and what
    /// fills them up to a whole 8, which is undefined.
    pub fn stride(&self) -> usize {
        self.out_dim.next_multiple_of(8)
    }

    fn whole_tiles(&self) -> bool {
        self.out_dim.is_multiple_of(TILE_ROWS)
    }
}

/// Rows of a walk in s8, each stretch of a row's columns over a power of two.
pub struct S8Rows {
    /// `[rows, in]`
    pub codes: CudaSlice<i8>,
    /// the exponents, `[in / stretch][rows to a whole 16]`
    pub units: CudaSlice<i8>,
}

impl S8Rows {
    /// Whether they hold `rows` rows of `width`, whatever its stretches.
    pub(super) fn holds(&self, rows: usize, width: usize) -> bool {
        self.codes.len() >= rows * width && self.units.len() >= units(rows, width)
    }
}

/// The most units `rows` rows of `width` have.
fn units(rows: usize, width: usize) -> usize {
    width.div_ceil(LEAST_SEG) * rows.next_multiple_of(16)
}

/// The exponent of the least power of two of which no value of magnitude up
/// to `most` passes 127 times.
pub fn s8_top(most: f32) -> i32 {
    (most / 127.0).log2().ceil() as i32
}

/// A plane in a launch of [`GpuExecutor::pf_tile`] and where its rows land,
/// `[rows, stride]`.
pub enum S8Land<'a> {
    F32(&'a S8Plane, &'a mut CudaSlice<f32>),
    F16(&'a S8Plane, &'a mut CudaSlice<half::f16>),
    /// `silu(x G^T) * (x U^T)` of two planes of one shape, `G` and then `U`
    Gated(&'a S8Plane, &'a S8Plane, &'a mut CudaSlice<half::f16>),
}

/// A plane's weights, scales, landing and rows as slot 1211 takes them.
type Seat = (u64, u64, u64, u32);

impl GpuExecutor {
    /// Where [`Self::pf_tile`] reads planes over `in_dim` columns on this
    /// device, the columns of a stretch that shares a unit in its rows.
    pub fn pf_tile_seg(&self, in_dim: usize) -> Option<usize> {
        let k = &self.kernels;
        if k.pf_tile.is_none() || k.f16_to_s8_rows.is_none() || k.f16_to_s8_plane.is_none() {
            return None;
        }
        // SAFETY: ABI contract (slot 1210): a pure function of its argument
        let seg = unsafe { k.pf_tile_seg?(in_dim as u32) };
        (seg > 0).then_some(seg as usize)
    }

    /// Whether [`Self::pf_tile`] takes a plane `[out_dim, in_dim]` in any of
    /// its places: a narrow one of other rows goes beside two such alone.
    pub fn pf_tile_takes(&self, (out_dim, in_dim): (usize, usize)) -> bool {
        out_dim.is_multiple_of(TILE_ROWS) && self.pf_tile_seg(in_dim).is_some()
    }

    /// Room for `rows` rows of up to `width` in s8.
    pub fn s8_rows(&self, rows: usize, width: usize) -> Result<S8Rows, GpuError> {
        Ok(S8Rows {
            codes: self.alloc_i8(rows * width)?,
            units: self.alloc_i8(units(rows, width))?,
        })
    }

    /// A plane `[out_dim, in_dim]` of halves in s8 (slot 1213).
    pub fn f16_to_s8_plane(
        &self,
        w16: &CudaSlice<half::f16>,
        (out_dim, in_dim): (usize, usize),
    ) -> Result<S8Plane, GpuError> {
        let f = self
            .kernels
            .f16_to_s8_plane
            .ok_or(GpuError::MissingOp("f16_to_s8_plane"))?;
        if w16.len() < out_dim * in_dim {
            return Err(GpuError::Unsupported(format!(
                "f16_to_s8_plane: [{out_dim}, {in_dim}] of {} halves",
                w16.len()
            )));
        }
        // (the rows that fill a plane are zeros over a scale of zero)
        let rows = out_dim.next_multiple_of(TILE_ROWS);
        let mut plane = S8Plane {
            codes: self.alloc_i8(rows * in_dim)?,
            scale: self.alloc(rows)?,
            out_dim,
            in_dim,
        };
        {
            let (wp, _g1) = w16.device_ptr(&self.stream);
            let (cp, _g2) = plane.codes.device_ptr_mut(&self.stream);
            let (sp, _g3) = plane.scale.device_ptr_mut(&self.stream);
            // SAFETY: ABI contract (slot 1213); sized above
            check(unsafe {
                f(
                    wp as *const _,
                    cp as *mut _,
                    sp as *mut _,
                    in_dim as u32,
                    out_dim as u32,
                    self.stream_ptr(),
                )
            })?;
        }
        Ok(plane)
    }

    /// `x16` `[rows, width]` in s8: each stretch of a row over the least power
    /// of two that holds its largest value, but none further under the row's
    /// top than its sums have room for (slot 1212). The top is `2^top`, which
    /// no value of any row passes 127 times of ([`s8_top`]), or where nobody
    /// knows one ahead the row's own.
    pub fn f16_to_s8_rows(
        &self,
        x16: &CudaSlice<half::f16>,
        out: &mut S8Rows,
        rows: usize,
        width: usize,
        top: Option<i32>,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .f16_to_s8_rows
            .ok_or(GpuError::MissingOp("f16_to_s8_rows"))?;
        if x16.len() < rows * width || !out.holds(rows, width) {
            return Err(GpuError::Unsupported(format!(
                "f16_to_s8_rows: [{rows}, {width}] of {} halves into {} codes, {} units",
                x16.len(),
                out.codes.len(),
                out.units.len()
            )));
        }
        let (xp, _g1) = x16.device_ptr(&self.stream);
        let (cp, _g2) = out.codes.device_ptr_mut(&self.stream);
        let (up, _g3) = out.units.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1212); sizes checked above
        check(unsafe {
            f(
                xp as *const _,
                cp as *mut _,
                up as *mut _,
                width as u32,
                rows as u32,
                top.unwrap_or(OWN_TOP),
                self.stream_ptr(),
            )
        })
    }

    /// `y = x W^T` of each of `planes` over the same `rows` rows in one launch
    /// (slot 1211). Two of them have whole 256s of output rows (or the one
    /// pair that is gated) and land in one format; a third has any number and
    /// lands in f32.
    pub fn pf_tile<'a>(
        &self,
        x: &S8Rows,
        planes: impl IntoIterator<Item = S8Land<'a>>,
        rows: usize,
    ) -> Result<(), GpuError> {
        let f = self.kernels.pf_tile.ok_or(GpuError::MissingOp("pf_tile"))?;
        let no = |why: String| Err(GpuError::Unsupported(format!("pf_tile: {why}")));
        let st = &self.stream;
        let mut guards: Vec<SyncOnDrop<'_>> = Vec::new();
        let mut seats = [Seat::default(); 3];
        // what the first two land in: f32 until a plane says halves
        let (mut h16, mut in_dim) = (0u32, None);
        for land in planes {
            let (plane, second, y, format) = match land {
                S8Land::F32(p, y) if y.len() >= rows * p.stride() => {
                    (p, None, y.device_ptr_mut(st), 0)
                }
                S8Land::F16(p, y) if y.len() >= rows * p.stride() => {
                    (p, None, y.device_ptr_mut(st), 1)
                }
                S8Land::Gated(p, u, y) if y.len() >= rows * p.stride() => {
                    (p, Some(u), y.device_ptr_mut(st), 2)
                }
                _ => return no(format!("no room for {rows} rows of a plane")),
            };
            let first_free = seats[..2].iter().position(|s| s.3 == 0);
            let at = match (format, first_free) {
                (2, Some(0)) => 0,
                (1, Some(i)) if i == 0 || h16 == 1 => i,
                (0, Some(i)) if h16 == 0 && plane.whole_tiles() => i,
                (0, _) if seats[2].3 == 0 => 2,
                _ => return no("planes that do not go together".into()),
            };
            if at < 2 {
                h16 = format;
            }
            if format > 0 && !plane.whole_tiles() {
                return no(format!("halves of {} rows, no whole tiles", plane.out_dim));
            }
            guards.push(y.1);
            for (seat, p, y) in [(at, Some(plane), y.0), (1, second, 0)] {
                let Some(p) = p else { continue };
                if *in_dim.get_or_insert(p.in_dim) != p.in_dim
                    || second.is_some_and(|u| u.out_dim != p.out_dim)
                {
                    return no("planes of other shapes".into());
                }
                let (w, g1) = p.codes.device_ptr(st);
                let (s, g2) = p.scale.device_ptr(st);
                guards.extend([g1, g2]);
                seats[seat] = (w, s, y, p.out_dim as u32);
            }
        }
        let Some(in_dim) = in_dim else { return Ok(()) };
        if !x.holds(rows, in_dim) {
            let (codes, units) = (x.codes.len(), x.units.len());
            return no(format!(
                "{rows} rows of {in_dim} in {codes} codes, {units} units"
            ));
        }
        let (xp, _g1) = x.codes.device_ptr(st);
        let (up, _g2) = x.units.device_ptr(st);
        let [(w0, ws0, y0, o0), (w1, ws1, y1, o1), (w2, ws2, y2, o2)] = seats;
        // SAFETY: ABI contract (slot 1211); the planes hold whole tiles by
        // construction, the rows and the landings were checked above
        check(unsafe {
            f(
                w0 as *const _,
                ws0 as *const _,
                y0 as *mut _,
                o0,
                w1 as *const _,
                ws1 as *const _,
                y1 as *mut _,
                o1,
                w2 as *const _,
                ws2 as *const _,
                y2 as *mut _,
                o2,
                xp as *const _,
                up as *const _,
                in_dim as u32,
                rows as u32,
                h16,
                self.stream_ptr(),
            )
        })
    }
}
