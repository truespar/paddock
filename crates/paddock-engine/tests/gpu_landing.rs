//! A read from the device writes its own bytes on the host and no others
//! (`gpu/landing.rs`), also into the state of memory where GB10's own copy
//! does not keep to that. That part runs where the GPU works through the
//! host's page tables, and holds the engine's read against the driver's own
//! in the same memory: where the driver's goes right too, the gate has shown
//! nothing and says so.
#![cfg(target_os = "linux")]
#![allow(clippy::unwrap_used)]

mod common;

use cudarc::driver::{CudaStream, CudaView};
use std::io::Write;
use std::sync::Arc;

const HUGE: usize = 2 << 20;
const PAGE: usize = 4096;
const FILL: u8 = 0x5a;

/// 2 MB of host memory as a heap under memory pressure has it: a huge page
/// that has lost a piece, so the rest is mapped in blocks of sixteen pages,
/// and whose accessed marks the kernel has cleared. Whether the kernel gave
/// the huge page is not seen from here (the advice is only that); the test
/// reads it off the driver's own copy.
struct Worn {
    map: *mut libc::c_void,
    at: *mut u8,
}

impl Worn {
    fn new() -> Self {
        // SAFETY: a fresh private mapping, every access inside it.
        unsafe {
            let map = libc::mmap(
                std::ptr::null_mut(),
                2 * HUGE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            assert_ne!(map, libc::MAP_FAILED);
            let at = map.cast::<u8>();
            let at = at.add(at.align_offset(HUGE));
            let last = at.add(HUGE - PAGE);
            libc::madvise(at.cast(), HUGE, libc::MADV_HUGEPAGE);
            at.write_bytes(FILL, HUGE);
            libc::madvise(last.cast(), PAGE, libc::MADV_DONTNEED);
            last.write_bytes(FILL, PAGE);
            std::fs::write("/proc/self/clear_refs", "1").unwrap();
            Self { map, at }
        }
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: HUGE bytes of the mapping, borrowed as `self` is.
        unsafe { std::slice::from_raw_parts_mut(self.at, HUGE) }
    }
}

impl Drop for Worn {
    fn drop(&mut self) {
        // SAFETY: the mapping of `new`, unmapped once.
        unsafe { libc::munmap(self.map, 2 * HUGE) };
    }
}

/// Reads of several lengths that begin shortly before a page's start, each
/// into worn memory whose second page the CPU has been at since: how many
/// wrote beside their own bytes, of how many. All must have arrived.
fn beside(
    exec: &paddock_engine::gpu::GpuExecutor,
    read: impl Fn(&CudaView<u8>, &mut [u8]),
) -> (usize, usize) {
    let src: Vec<u8> = (0..20_000usize).map(|i| (i % 89) as u8).collect();
    let d = exec.to_device_u8(&src).unwrap();
    let (mut stray, mut all) = (0, 0);
    for (n, before) in [(8, 4), (36, 16), (1024, 512), (4096, 100), (20_000, 1000)] {
        for round in 0..16 {
            let mut worn = Worn::new();
            // the sixth block, its page 1 - 15
            let second = 5 * 16 * PAGE + (1 + round % 15) * PAGE;
            std::hint::black_box(unsafe { worn.at.add(second + 99).read_volatile() });
            let to = second - before..second - before + n;
            read(&d.slice(0..n), &mut worn.bytes()[to.clone()]);
            exec.stream.synchronize().unwrap();
            let b = worn.bytes();
            assert!(
                b[to.clone()] == src[..n],
                "a read of {n} bytes arrived wrong"
            );
            let own = |i: usize| to.contains(&i);
            stray += usize::from((0..HUGE).any(|i| !own(i) && b[i] != FILL));
            all += 1;
        }
    }
    (stray, all)
}

#[test]
fn a_read_writes_nothing_beside_it() {
    let Some(exec) = common::gpu() else { return };
    // Where the driver stages a read into ordinary memory, the engine's read
    // is the driver's: there is nothing to hold it against.
    use cudarc::driver::sys::CUdevice_attribute as Attr;
    let host_tables = exec
        .stream
        .context()
        .attribute(Attr::CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES)
        .unwrap()
        != 0;
    if !host_tables {
        common::not_on_this_device("a read through the host's page tables");
        return;
    }
    // `Worn` clears the accessed marks, which a read-only /proc (a container's)
    // does not allow
    if let Err(e) = std::fs::write("/proc/self/clear_refs", "1") {
        common::missing(&format!("/proc/self/clear_refs to write ({e})"));
        return;
    }
    let raw: &Arc<CudaStream> = &exec.stream;
    // the driver's own copy: the one that goes astray
    #[allow(clippy::disallowed_methods)]
    let (theirs, all) = beside(&exec, |d, to| raw.memcpy_dtoh(d, to).unwrap());
    let (ours, _) = beside(&exec, |d, to| exec.stream.memcpy_dtoh(d, to).unwrap());
    assert_eq!(
        ours, 0,
        "of {all} reads wrote beside their own bytes (the driver's own copy: {theirs})"
    );
    if theirs == 0 {
        // The engine's read was held against nothing: the memory was not in
        // the state (no huge page: see `Worn`), or this driver's copy is
        // right, and then the landing can go.
        common::missing(
            "memory in which the driver's own copy writes beside its target \
             (transparent huge pages off, or a driver without the fault)",
        );
        return;
    }
    // straight to fd 2, as `common`'s notices: libtest drops what a passing
    // test printed
    let _ = writeln!(
        std::io::stderr(),
        "gpu_landing: of {all} reads the driver's own copy wrote beside its target in {theirs}, \
         the engine's in none"
    );
}

#[test]
fn a_read_longer_than_a_buffer_arrives_whole() {
    let Some(exec) = common::gpu() else { return };
    // words: a buffer holds 1 << 20 of them
    let n = (9 << 20) / 4 + 3;
    let src: Vec<u32> = (0..n as u32)
        .map(|i| i.wrapping_mul(2_654_435_761))
        .collect();
    let d = exec.to_device_u32(&src).unwrap();
    // four readers at once, each with a buffer of its own
    std::thread::scope(|s| {
        for t in 0..4usize {
            let (exec, d, src) = (&exec, &d, &src);
            s.spawn(move || {
                for len in [0, 1, 9, (1 << 20) - 1, 1 << 20, (1 << 20) + 1, n - t] {
                    let from = t.min(n - len);
                    let view = d.slice(from..from + len);
                    let got = exec.stream.clone_dtoh(&view).unwrap();
                    assert!(got == src[from..from + len], "{len} words from {from}");
                    let mut room = vec![7u32; len + 5];
                    exec.stream.memcpy_dtoh(&view, &mut room).unwrap();
                    assert!(room[..len] == got[..], "{len} words into a longer slice");
                    assert_eq!(room[len..], [7; 5], "past the end of {len} words");
                }
            });
        }
    });
}
