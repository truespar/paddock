//! Triage instruments of the walk: the prefill phase clock
//! (`PADDOCK_Q4X_PHASE_MS`) and the per-op dump sink (`PADDOCK_Q38FN_DUMP`).
//! Both sync or read back, so neither ever arms on a captured decode walk.

use super::*;

/// Per-op dump sink, armed by `PADDOCK_Q38FN_DUMP=<dir>`. Writes the same tag
/// names `examples/q38fn_host_forward.rs --dump` writes, so the two trees diff
/// directly and a deviation localizes to one op of one layer instead of to
/// "the logits". Readback is capture-illegal, so this is a triage path only -
/// nothing reads the env var on the serving walk.
/// Per-pass wall clock for a PREFILL walk (`PADDOCK_Q4X_PHASE_MS`). Syncs
/// between passes, so what it reports is a SERIALIZED attribution - it exists
/// to say which pass owns a prefill's wall, not to price a pipelined one. It
/// never arms on a decode walk: a sync inside graph capture is illegal.
pub(super) struct PhaseMs {
    pub(super) on: bool,
    t: std::time::Instant,
    acc: Vec<(&'static str, f64, u32)>,
}

thread_local! {
    /// The armed walk's timer, so a pass nested below `device_walk` can lap
    /// into the same map without threading a &mut through every signature.
    pub(super) static PHASE_MS: std::cell::RefCell<Option<PhaseMs>> = const { std::cell::RefCell::new(None) };
}

/// `PADDOCK_Q4X_PHASE_MS`: the prefill phase profile, and the host lane's
/// PLE staging line (forward/ple.rs).
pub(super) fn phase_ms_on() -> bool {
    std::env::var_os("PADDOCK_Q4X_PHASE_MS").is_some()
}

/// Lap the armed walk timer, if any (inert when `PADDOCK_Q4X_PHASE_MS` is not
/// set or the walk is a decode - see `PhaseMs::arm`).
pub(crate) fn pm_lap(e: &GpuExecutor, tag: &'static str) {
    PHASE_MS.with(|p| {
        if let Some(pm) = p.borrow_mut().as_mut() {
            pm.lap(e, tag);
        }
    });
}

impl PhaseMs {
    pub(super) fn arm(phase: Phase) -> Self {
        Self {
            // decode walks only with graph capture off: a sync inside stream
            // capture is illegal, so `PADDOCK_Q38FN_NO_GRAPH=1` is what makes
            // a decode tick measurable here (its absolute numbers carry the
            // eager-launch cost the graph exists to remove - read the SHARES).
            on: (matches!(phase, Phase::Prefill | Phase::PrefillRuns) || !capture_wanted())
                && phase_ms_on(),
            t: std::time::Instant::now(),
            acc: Vec::new(),
        }
    }

    pub(super) fn lap(&mut self, e: &GpuExecutor, tag: &'static str) {
        if !self.on {
            return;
        }
        // `PADDOCK_Q4X_PHASE_MS=host`: no sync - the laps are the host's own
        // launch clock, and the report's drain lap is the wait for the device
        if std::env::var("PADDOCK_Q4X_PHASE_MS").as_deref() != Ok("host") {
            let _ = e.synchronize();
        }
        let ms = self.t.elapsed().as_secs_f64() * 1e3;
        match self.acc.iter_mut().find(|(k, _, _)| *k == tag) {
            Some(slot) => {
                slot.1 += ms;
                slot.2 += 1;
            }
            None => self.acc.push((tag, ms, 1)),
        }
        self.t = std::time::Instant::now();
    }

    pub(super) fn report(&mut self, e: &GpuExecutor, n: usize) {
        // host mode: the wait for the device is the last lap
        if self.on && std::env::var("PADDOCK_Q4X_PHASE_MS").as_deref() == Ok("host") {
            let _ = e.synchronize();
            self.lap(e, "drain");
        }
        self.report_as(n, "walk");
    }

    pub(super) fn report_as(&self, n: usize, what: &str) {
        if !self.on || self.acc.is_empty() {
            return;
        }
        if std::env::var("PADDOCK_Q4X_PHASE_MS").as_deref() == Ok("host") {
            let drain = self
                .acc
                .iter()
                .find(|r| r.0 == "drain")
                .map_or(0.0, |r| r.1);
            let host: f64 = self
                .acc
                .iter()
                .filter(|r| r.0 != "drain")
                .map(|r| r.1)
                .sum();
            let mut rows: Vec<_> = self.acc.iter().filter(|r| r.0 != "drain").collect();
            rows.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top: Vec<String> = rows
                .iter()
                .take(4)
                .map(|r| format!("{} {:.1}/{}", r.0, r.1, r.2))
                .collect();
            eprintln!(
                "[q4x-host] {what} n={n} launch {host:.1} ms, drain {drain:.1} ms; top {top:?}"
            );
            return;
        }
        let tot: f64 = self.acc.iter().map(|(_, ms, _)| ms).sum();
        let mut rows = self.acc.clone();
        rows.sort_by(|a, b| b.1.total_cmp(&a.1));
        eprintln!("[q4x-phase] {what} n={n} total {tot:.2} ms");
        for (tag, ms, cnt) in rows {
            eprintln!(
                "[q4x-phase]   {tag:10} {ms:8.2} ms  ({:5.1}%)  {cnt:4} calls  {:6.3} ms/call",
                100.0 * ms / tot,
                ms / cnt as f64
            );
        }
    }
}

/// `PADDOCK_Q38FN_DUMP_N=<rows>` arms the sink only on walks of that width
/// (every later walk and decode tick writes the same file names, so a
/// prefill's own tree is gone by the end of a run otherwise), and
/// `PADDOCK_Q38FN_DUMP_TAGS=a,b,..` keeps just those tags - a whole 992-row
/// Flash-Next walk is ~12 GB - and `PADDOCK_Q38FN_DUMP_LAYERS=3,7,..` just
/// those layers (the QSA gate reads one attention layer's output, not 48).
/// `{n}` in the directory stands for the walk's width, so the walks of one run
/// keep a tree each.
///
/// `PADDOCK_Q38FN_FEED=<dir>` with it: [`Dump::feed`] reads that run's tree.
pub(super) struct Dump(
    Option<std::path::PathBuf>,
    Option<Vec<String>>,
    Option<Vec<usize>>,
    Option<std::path::PathBuf>,
);

fn at_width(dir: &std::ffi::OsStr, n: usize) -> std::path::PathBuf {
    dir.to_string_lossy().replace("{n}", &n.to_string()).into()
}

impl Dump {
    pub(super) fn arm(n: usize) -> Self {
        let width_ok = std::env::var("PADDOCK_Q38FN_DUMP_N")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .is_none_or(|w| w == n);
        let tags = std::env::var("PADDOCK_Q38FN_DUMP_TAGS")
            .ok()
            .map(|s| s.split(',').map(str::to_owned).collect());
        let layers = std::env::var("PADDOCK_Q38FN_DUMP_LAYERS")
            .ok()
            .map(|s| s.split(',').filter_map(|l| l.trim().parse().ok()).collect());
        Self(
            std::env::var_os("PADDOCK_Q38FN_DUMP")
                .filter(|_| width_ok)
                .map(|d| {
                    let p = at_width(&d, n);
                    let _ = std::fs::create_dir_all(&p);
                    p
                }),
            tags,
            layers,
            std::env::var_os("PADDOCK_Q38FN_FEED").map(|d| at_width(&d, n)),
        )
    }
    pub(super) fn on(&self) -> bool {
        self.0.is_some()
    }
    /// The dump dir, when `tag` of layer `li` is one the sink keeps
    /// (`li == usize::MAX`: not a layer's tag, kept by the tag filter alone).
    pub(super) fn dir_for(&self, li: usize, tag: &str) -> Option<&std::path::Path> {
        let dir = self.0.as_deref()?;
        let layer_ok = li == usize::MAX || self.2.as_ref().is_none_or(|l| l.contains(&li));
        (layer_ok && self.1.as_ref().is_none_or(|t| t.iter().any(|x| x == tag))).then_some(dir)
    }
    /// Write host-side values already read back.
    pub(super) fn put_host(&self, li: usize, tag: &str, v: &[f32]) -> Result<(), GpuModelError> {
        let Some(dir) = self.dir_for(li, tag) else {
            return Ok(());
        };
        let mut b = Vec::with_capacity(v.len() * 4);
        for x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }
        std::fs::write(dir.join(format!("L{li}.{tag}.bin")), b)
            .map_err(|err| GpuModelError::Unsupported(format!("dump write: {err}")))?;
        Ok(())
    }

    /// `buf` becomes what another run dumped under this name, so that a
    /// sublayer's output is held against that run's on the same input and not
    /// on inputs already apart. The layers and tags the sink keeps.
    pub(super) fn feed(
        &self,
        e: &GpuExecutor,
        li: usize,
        tag: &str,
        buf: &mut CudaSlice<f32>,
        len: usize,
    ) -> Result<(), GpuModelError> {
        let (Some(dir), Some(_)) = (self.3.as_deref(), self.dir_for(li, tag)) else {
            return Ok(());
        };
        let f = dir.join(format!("L{li}.{tag}.bin"));
        let b = std::fs::read(&f)
            .map_err(|x| GpuModelError::Unsupported(format!("{}: {x}", f.display())))?;
        if b.len() != len * 4 {
            return Err(GpuModelError::Unsupported(format!(
                "{}: {} bytes for {len} values",
                f.display(),
                b.len()
            )));
        }
        let v: Vec<f32> = b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        Ok(e.upload_f32(&v, buf)?)
    }

    /// Read `len` elements back and write them as raw little-endian f32.
    pub(super) fn put(
        &self,
        e: &GpuExecutor,
        li: usize,
        tag: &str,
        buf: &CudaSlice<f32>,
        len: usize,
    ) -> Result<(), GpuModelError> {
        let Some(dir) = self.dir_for(li, tag) else {
            return Ok(());
        };
        let v = e.to_host_len(buf, len)?;
        let mut b = Vec::with_capacity(len * 4);
        for x in &v {
            b.extend_from_slice(&x.to_le_bytes());
        }
        let name = if li == usize::MAX {
            format!("{tag}.bin")
        } else {
            format!("L{li}.{tag}.bin")
        };
        std::fs::write(dir.join(name), b)
            .map_err(|err| GpuModelError::Unsupported(format!("dump write: {err}")))?;
        Ok(())
    }
}
