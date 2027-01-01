//! The Engram tables: 165 million rows of 96 bf16 a layer, 127 GB over the
//! four. They stay a file mapping. A pass's tokens hash to 16 rows a layer,
//! the host copies those into one plane, and only that plane goes to the
//! device.
//!
//! Where the host has room for them, a thread reads the tables into memory
//! once the model is up ([`Tables::warm`]). A 2,048-token pass names 131K rows
//! on nearly as many pages: 303 ms with all of them on the disk, 90 ms with
//! them cached but not mapped, and 1.6 ms once every page is mapped.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use cudarc::driver::CudaSlice;
use half::bf16;
use paddock_models::ggml_type::GgmlType;
use paddock_models::hyv4flash::{HyV4EngramHash, HyV4FlashConfig};
use paddock_models::mapped::MapAccess;
use paddock_models::safetensors::{ShardedSafetensors, StDtype};

use super::load::bad;
use crate::gpu::GpuExecutor;
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::gpu_model::qwen4exp::{PleHostTable, PleSource};

/// Host memory left free beside warmed tables.
const SPARE: u64 = 16 << 30;
/// A warming thread's bite, how many threads bite, and the bytes a hint asks
/// for: the kernel reads no more of one than its readahead window (128 KB
/// unless set otherwise), whatever the range.
const PIECE: usize = 16 << 20;
const HINT: usize = 128 << 10;
const WARMERS: usize = 8;

pub(crate) struct Tables {
    src: Arc<PleSource>,
    hash: HyV4EngramHash,
    /// by Engram layer
    tables: Vec<PleHostTable>,
    cols: usize,
    /// a pass's staged rows, a plane a layer
    staged: Vec<Vec<bf16>>,
}

fn name(il: usize) -> String {
    format!("model.layers.{il}.engram_layer.multi_head_embedding.embedding.weight")
}

impl Tables {
    pub(super) fn open(st: ShardedSafetensors, c: &HyV4FlashConfig) -> Result<Self, GpuModelError> {
        let g = &c.engram;
        let mut lookup: Option<Vec<i32>> = None;
        let mut tables = Vec::new();
        for (i, &il) in g.layers.iter().enumerate() {
            let map = format!("model.layers.{il}.engram_layer.lookup_table");
            let ids: Vec<i32> = match st.bytes(&map) {
                Some((t, b)) if t.dtype == StDtype::I32 => {
                    let (words, _) = b.as_chunks::<4>();
                    words.iter().map(|w| i32::from_le_bytes(*w)).collect()
                }
                _ => return Err(bad(format!("{map}: missing, or not I32"))),
            };
            // one token map serves every layer
            if lookup.get_or_insert_with(|| ids.clone()) != &ids {
                return Err(bad(format!("{map} differs from the first Engram layer's")));
            }
            let (table, rows) = (name(il), g.rows(i));
            match st.bytes(&table) {
                Some((t, _)) if t.dtype == StDtype::Bf16 && t.shape == [rows, g.dim] => {}
                _ => return Err(bad(format!("{table}: want bf16 [{rows}, {}]", g.dim))),
            }
            // a miss reads its page, not the window around it
            st.advise_tensor(&table, MapAccess::Random, &[(0, rows * g.dim * 2)]);
            tables.push(PleHostTable::of_tensor(
                &table,
                GgmlType::Bf16,
                g.dim * 2,
                rows,
                g.dim,
            )?);
        }
        let hash =
            HyV4EngramHash::new(c, &lookup.unwrap_or_default()).map_err(|e| bad(e.to_string()))?;
        Ok(Self {
            staged: vec![Vec::new(); tables.len()],
            src: Arc::new(PleSource::St(st)),
            hash,
            tables,
            cols: g.cols(),
        })
    }

    /// Everything but the tables leaves the page cache this process mapped.
    pub(super) fn release_the_rest(&self) -> u64 {
        match &*self.src {
            PleSource::St(st) => st.release_except(|n| n.contains(".multi_head_embedding.")),
            PleSource::Gguf { .. } => 0,
        }
    }

    /// Read the tables into memory and map every page, in the background, if
    /// the host has room for them; until then, and without, a gather reads
    /// what it misses. The ranks of a group start at different tables: what
    /// one has read, the other only maps. Stops when the model goes.
    pub(super) fn warm(&self, layers: &[usize], (rank, ranks): (usize, usize)) {
        let PleSource::St(st) = &*self.src else {
            return;
        };
        let n = layers.len();
        let names: Vec<String> = (0..n)
            .map(|i| name(layers[(i + rank * n / ranks) % n]))
            .collect();
        let len = |t: &String| st.bytes(t).map_or(0, |(_, b)| b.len());
        let pieces: Vec<(usize, usize, usize)> = names
            .iter()
            .enumerate()
            .flat_map(|(t, name)| {
                let len = len(name);
                (0..len)
                    .step_by(PIECE)
                    .map(move |at| (t, at, PIECE.min(len - at)))
            })
            .collect();
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let total = names.iter().map(len).sum::<usize>() as u64;
        let free = crate::host_memory::sample().map_or(0, |s| s.available);
        if free < total + SPARE {
            if rank == 0 {
                eprintln!(
                    "[hy4] the {:.0} GiB of Engram tables stay on disk ({:.0} GiB of memory \
                     available): prompts wait for their rows",
                    gib(total),
                    gib(free)
                );
            }
            return;
        }
        let src = Arc::downgrade(&self.src);
        let work = move || {
            let t0 = std::time::Instant::now();
            let next = AtomicUsize::new(0);
            let whole = std::thread::scope(|s| {
                let threads: Vec<_> = (0..WARMERS)
                    .map(|_| {
                        s.spawn(|| {
                            while let Some(&(t, at, n)) =
                                pieces.get(next.fetch_add(1, Ordering::Relaxed))
                            {
                                let Some(src) = src.upgrade() else {
                                    return false;
                                };
                                let PleSource::St(st) = &*src else {
                                    return false;
                                };
                                let hints: Vec<_> = (0..n)
                                    .step_by(HINT)
                                    .map(|o| (at + o, HINT.min(n - o)))
                                    .collect();
                                st.advise_tensor(&names[t], MapAccess::WillNeed, &hints);
                                let Some((_, b)) = st.bytes(&names[t]) else {
                                    return false;
                                };
                                for page in b[at..at + n].chunks(4096) {
                                    std::hint::black_box(page[0]);
                                }
                            }
                            true
                        })
                    })
                    .collect();
                threads.into_iter().all(|t| t.join().unwrap_or(false))
            });
            if whole && rank == 0 {
                eprintln!(
                    "[hy4] {:.0} GiB of Engram tables in memory after {:.0} s",
                    gib(total),
                    t0.elapsed().as_secs_f64()
                );
            }
        };
        // without the thread the gathers read for themselves
        let _ = std::thread::Builder::new()
            .name("engram-warm".into())
            .spawn(work);
    }

    /// Stage the table rows of the pass rows `mine`, and of those from `lead`
    /// on: `runs` are (a slot's tokens, its first pass row's place among them,
    /// rows), in pass-row order. Returns where the state of each that reads any
    /// is: `mine` are at its front, the others at their own rows.
    pub(super) fn stage(
        &mut self,
        runs: &[(&[u32], usize, usize)],
        mine: std::ops::Range<usize>,
        lead: usize,
    ) -> Result<Vec<u32>, GpuModelError> {
        let mut at = Vec::new();
        for (l, table) in self.tables.iter().enumerate() {
            at.clear();
            let mut ids = Vec::new();
            let mut row = 0;
            let mut out = vec![0u32; self.cols];
            for &(toks, first, n) in runs {
                for i in first..first + n {
                    let place = if row >= lead {
                        Some(row)
                    } else {
                        mine.contains(&row).then(|| row - mine.start)
                    };
                    if let Some(place) = place.filter(|_| self.hash.rows(l, toks, i, &mut out)) {
                        at.push(place as u32);
                        ids.extend_from_slice(&out);
                    }
                    row += 1;
                }
            }
            let plane = &mut self.staged[l];
            plane.resize(ids.len() * table.row_bytes() / 2, bf16::ZERO);
            let n = std::mem::size_of_val(plane.as_slice());
            // SAFETY: the plane's own bytes; any two of them are a bf16
            let bytes = unsafe { std::slice::from_raw_parts_mut(plane.as_mut_ptr().cast(), n) };
            table.gather(&self.src, &ids, bytes)?;
        }
        Ok(at)
    }

    /// Layer `at`'s staged rows onto the device.
    pub(super) fn upload(
        &self,
        e: &GpuExecutor,
        at: usize,
        to: &mut CudaSlice<bf16>,
    ) -> Result<(), GpuModelError> {
        Ok(e.m5_htod_at(&self.staged[at], to, 0)?)
    }
}
