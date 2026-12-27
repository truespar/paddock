//! What the device writes for the host lands in pinned pages first, on a die
//! whose GPU works through the host's own page tables (GB10).
//!
//! There the driver does not stage a copy into ordinary memory: the GPU
//! writes the pages itself, through the table entries the CPU uses, and the
//! pages of a heap go wrong in two ways.
//!
//! - A page the kernel has aged or taken since is a fault the GPU waits
//!   out: in a server short of memory, 11 - 19 ms each for 36 bytes of
//!   token ids.
//! - Sixteen pages of 4 KB can stand in the tables as one block of 64 KB: what
//!   is left of a huge page that has lost a piece, so most of a heap whose
//!   allocator asks for huge pages. Where the kernel has cleared such a
//!   block's accessed marks (it ages pages when memory runs short) and the CPU
//!   has been at the second of a copy's pages since, the part of the copy
//!   behind that page's start is written to the START of the block as well.
//!   The copy arrives whole; the bytes at the block's start were somebody
//!   else's. `tests/gpu_landing.rs` builds that state: 71 and 78 of 80 short
//!   copies also wrote where nobody asked, in two runs (kernel
//!   7.0.0-1025-nvidia, driver 580.178.04). In a server they land in
//!   whatever the allocator keeps there: one fell with SIGSEGV in an
//!   allocation, seconds to minutes into its load.
//!
//! Memory of `cuMemHostRegister` is reached the same way and is no safer;
//! memory of `cuMemHostAlloc` is the driver's own and is. So a read lands
//! there and the host carries it on. A small read costs what it did (4 KB: 7
//! to 10 us either way); a long one pays for the host's copy out of the
//! landing, 1 MB 0.14 ms where the driver's own copy took 0.03 and 16 MB 1.0
//! ms against 0.3. Two things need none of this: an upload (a page that
//! faults is read again), and a read whose host address lies on a page, as
//! the KV tier's extents do.
//!
//! cudarc's own reads are closed to the rest of the tree (clippy.toml,
//! `disallowed-methods`): a read on a stream that is not of this type - a
//! `&Arc<CudaStream>` parameter, a slice's own `stream()` - compiles, passes
//! on every other board and is this fault on GB10.

use super::error::drv;
use super::*;
use cudarc::driver::{DevicePtr, DeviceRepr, DriverError, result, sys};
use std::ops::Deref;
use std::sync::{Mutex, PoisonError};

/// The bytes of one landing buffer; a longer read takes several turns.
const PIECE: usize = 4 << 20;

/// One of an executor's streams. Its [`Self::clone_dtoh`] and
/// [`Self::memcpy_dtoh`] stand in front of cudarc's and land as this module
/// says; all else is the `CudaStream`'s own.
#[derive(Clone)]
pub struct Stream {
    raw: Arc<CudaStream>,
    /// `None`: the driver stages a read itself, so it goes straight there.
    landings: Option<Arc<Landings>>,
}

impl Deref for Stream {
    type Target = Arc<CudaStream>;
    fn deref(&self) -> &Arc<CudaStream> {
        &self.raw
    }
}

impl Stream {
    /// `raw` with landing buffers of its own, where the die needs them. An
    /// executor makes its own; this is for a gate or a tool that drives the
    /// pack on a stream it opened itself.
    pub fn new(raw: Arc<CudaStream>) -> Result<Self, GpuError> {
        use sys::CUdevice_attribute as Attr;
        let host_tables = raw
            .context()
            .attribute(Attr::CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES)
            .map_err(drv)?
            != 0;
        let landings = if host_tables {
            Some(Arc::new(Landings::new(raw.context()).map_err(drv)?))
        } else {
            None
        };
        Ok(Self { raw, landings })
    }

    /// `raw`, another stream of the same context, landing in the same buffers.
    pub(super) fn beside(&self, raw: Arc<CudaStream>) -> Self {
        Self {
            raw,
            landings: self.landings.clone(),
        }
    }

    /// `src` in a fresh Vec, in stream order; returns with the bytes there.
    // cudarc's own read, where the driver stages it: this and `memcpy_dtoh`
    // are the two places the tree may call it (clippy.toml)
    #[allow(clippy::disallowed_methods)]
    pub fn clone_dtoh<T: DeviceRepr, S: DevicePtr<T>>(
        &self,
        src: &S,
    ) -> Result<Vec<T>, DriverError> {
        let Some(l) = &self.landings else {
            return self.raw.clone_dtoh(src);
        };
        let n = src.len();
        let mut out = Vec::with_capacity(n);
        // SAFETY: room for n elements, all of them written before set_len; a
        // DeviceRepr type is plain bytes.
        unsafe {
            l.read(&self.raw, src, out.as_mut_ptr())?;
            out.set_len(n);
        }
        Ok(out)
    }

    /// `src` into the first elements of `dst`, in stream order; returns with
    /// the bytes there.
    #[allow(clippy::disallowed_methods)]
    pub fn memcpy_dtoh<T: DeviceRepr, S: DevicePtr<T>>(
        &self,
        src: &S,
        dst: &mut [T],
    ) -> Result<(), DriverError> {
        let Some(l) = &self.landings else {
            return self.raw.memcpy_dtoh(src, dst);
        };
        assert!(dst.len() >= src.len(), "memcpy_dtoh: no room for the read");
        // SAFETY: dst holds src.len() elements.
        unsafe { l.read(&self.raw, src, dst.as_mut_ptr()) }
    }
}

/// The buffers of a context that no read holds. As many are made as reads
/// ever ran at once, and they are kept.
struct Landings {
    idle: Mutex<Vec<Landing>>,
    // behind the buffers: they are freed in it
    ctx: Arc<CudaContext>,
}

/// [`PIECE`] bytes of cached pinned memory.
struct Landing(*mut u8);

// SAFETY: a driver allocation that one thread at a time holds.
unsafe impl Send for Landing {}

impl Landing {
    /// PORTABLE, never write-combined (see `kv_tier/host.rs`).
    fn new() -> Result<Self, DriverError> {
        // SAFETY: PIECE > 0; the pointer is owned here until `Landings` drops.
        unsafe { result::malloc_host(PIECE, sys::CU_MEMHOSTALLOC_PORTABLE) }.map(|p| Self(p.cast()))
    }
}

impl Landings {
    /// The first buffer is taken here: what cannot have one fails at its start.
    fn new(ctx: &Arc<CudaContext>) -> Result<Self, DriverError> {
        ctx.bind_to_thread()?;
        Ok(Self {
            idle: Mutex::new(vec![Landing::new()?]),
            ctx: ctx.clone(),
        })
    }

    fn idle(&self) -> std::sync::MutexGuard<'_, Vec<Landing>> {
        self.idle.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// # Safety
    /// `dst` has room for the elements of `src`.
    unsafe fn read<T, S: DevicePtr<T>>(
        &self,
        stream: &Arc<CudaStream>,
        src: &S,
        dst: *mut T,
    ) -> Result<(), DriverError> {
        self.ctx.bind_to_thread()?;
        let (at, _read) = src.device_ptr(stream);
        let (n, dst) = (src.num_bytes(), dst.cast::<u8>());
        let free = self.idle().pop();
        let buf = free.map_or_else(Landing::new, Ok)?;
        for off in (0..n).step_by(PIECE) {
            let k = PIECE.min(n - off);
            // SAFETY: k <= PIECE bytes of a buffer nothing else holds, out of
            // src's n.
            let queued = unsafe {
                let landing = std::slice::from_raw_parts_mut(buf.0, k);
                result::memcpy_dtoh_async(landing, at + off as u64, stream.cu_stream())
            };
            if let Err(e) = queued {
                // nothing was queued, so nothing will write the buffer
                self.idle().push(buf);
                return Err(e);
            }
            if let Err(e) = stream.synchronize() {
                // the copy may still come: the buffer is never freed and
                // never used again, and says so
                tracing::warn!(
                    bytes = PIECE,
                    err = %e,
                    "a read's copy was queued and its stream did not come to rest: \
                     the pinned buffer it lands in is given up"
                );
                return Err(e);
            }
            // SAFETY: the stream has run the copy, and dst has room for src's n.
            unsafe { std::ptr::copy_nonoverlapping(buf.0, dst.add(off), k) };
        }
        self.idle().push(buf);
        Ok(())
    }
}

impl Drop for Landings {
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        for b in self.idle().drain(..) {
            // SAFETY: from malloc_host, freed once, and no read holds it.
            let _ = unsafe { result::free_host(b.0.cast()) };
        }
    }
}
